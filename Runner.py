import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
from tqdm import tqdm
import scipy.sparse as sp
from training_schedule import ThreePhaseOneCycleLR
from transformers import AdamW, get_cosine_schedule_with_warmup
from torch.cuda.amp import GradScaler
from dense_clustering import cluster_dense_embs
import math
import gc
import time
from torch.nn.utils import rnn
import logging

class Runner:
    def __init__(self, dataloaders, inv_prop, train_order, train_bs, cluster_mat, params, top_k=5):
        self.train_dl = dataloaders[0]
        self.test_dl = dataloaders[1]
        self.label_dl = dataloaders[2]
        self.doc_dl = dataloaders[3]
        self.num_train, self.num_test = len(self.train_dl.dataset), len(self.test_dl.dataset)
        self.top_k = top_k
        self.DEVICE = torch.cuda.current_device()
        self.inv_prop = torch.from_numpy(inv_prop).to(self.DEVICE)
        self.update_count = params.update_count
        self.stage = params.stage
        self.qc_batch = train_order is not None
        if self.qc_batch:
            self.train_order = train_order
            self.train_bs = train_bs
            self.cluster_mat = cluster_mat
        if hasattr(self.test_dl.dataset, 'filter_test'):
            self.filter_test = self.test_dl.dataset.filter_test
        self.cnt_scale = params.cnt_scale
        self.ance = params.ance
        self.latest_anns_ep = 0

        self.logger = logging.basicConfig(level=logging.INFO, filename=f"./out/{params.model_name}.log", filemode="w")

        self.tree_depth = int(math.log(self.num_train/params.batch_size, 2))

    def save_model(self, model, epoch, name):
        checkpoint = {
            'state_dict': model.state_dict(),
            'scaler': self.scaler.state_dict(),
            'dense_optimizer': self.dense_optimizer.state_dict(),
            'epoch': epoch,
            'rand_state': np.random.get_state()
        }
        # if self.stage == 1:
        #      checkpoint['sparse_optimizer'] = self.sparse_optimizer.state_dict()
        torch.save(checkpoint, name)

    def load_model(self, model, name):
        checkpoint = torch.load(name)
        try:
            model.load_state_dict(checkpoint['state_dict']) # Going to give an error when we load stage 0 model for stage 1. Put strict = False. Why the try except?
        except RuntimeError:
            model.state_dict()['ext_classif_embed.weight'][:-1] = checkpoint['state_dict']['ext_classif_embed.weight']
            model.state_dict()['ext_classif_embed.weight'][-1].data.fill_(0)

        self.dense_optimizer.load_state_dict(checkpoint['dense_optimizer'])
        # if self.stage == 1:
        #     self.sparse_optimizer.load_state_dict(checkpoint['sparse_optimizer'])
        self.scaler.load_state_dict(checkpoint['scaler'])
        init = checkpoint['epoch']
        np.random.set_state(checkpoint['rand_state'])
        return model, init
    
    def predict_cluster(self, preds, y_true):
        for pred, yt in zip(preds, y_true):
            tr = torch.nonzero(yt, as_tuple=True)[0]
            match = (pred[..., None] == tr.to(self.DEVICE)).any(-1)
            self.group_count += torch.cumsum(match, dim=0)

    def predict(self, preds, y_true, ext=None):
        ext = self.extreme_count if ext is None else ext
        for pred, tr in zip(preds, y_true):
            match = (pred[..., None] == tr.to(self.DEVICE)).any(-1)
            ext += torch.cumsum(match, dim=0)
        
    def psp(self, preds, y_true, num=None, den=None):
        num = self.num if num is None else num
        den = self.den if den is None else den
        for pred, tr in zip(preds, y_true):
            match = (pred[..., None] == tr.to(self.DEVICE)).any(-1).double()
            match[match > 0] = self.inv_prop[pred[match > 0]]
            num += torch.cumsum(match, dim=0)

            inv_prop_sample = torch.sort(self.inv_prop[tr], descending=True)[0]

            match = torch.zeros(self.top_k).to(self.DEVICE)
            match_size = min(tr.shape[0], self.top_k)
            match[:match_size] = inv_prop_sample[:match_size]
            den += torch.cumsum(match, dim=0)

    def create_anns(self, model, epoch):
        lbl_embs = model.get_cluster_embeddings(self.label_dl)
        model.anns.build_index(lbl_embs)
        self.latest_anns_ep = epoch

    def create_hard_negatives(self, model, epoch):
        if self.latest_anns_ep != epoch:
            self.create_anns(model, epoch)
        doc_embs = model.get_cluster_embeddings(self.doc_dl)
        num_negs = 30
        all_preds = model.anns.search(doc_embs.float(), k = num_negs) # NOTE: removed positives in dataset
        all_preds = all_preds[0].cpu().numpy()
        np.save(self.model_dir + '/hard_negatives.npy', all_preds)
        self.train_dl.dataset.reload_negatives()
        return doc_embs

    def update_clustered_batches(self, model, epoch, model_dir, cl_start, cl_update, embs = None):
        if epoch >= cl_start:
            if (epoch - cl_start) % cl_update == 0:
                if embs is None:
                    print(f'Started creating updated label text embeddings at {time.ctime()}')            
                    embs = model.get_cluster_embeddings(self.doc_dl)
                    print(f'Query embeddings created at {time.ctime()}')
                
                self.cluster_mat = cluster_dense_embs(embs, embs.device, tree_depth=self.tree_depth).tocsr()
                sp.save_npz(f'{model_dir}/cluster_mat.npz', self.cluster_mat)
                embs = embs.detach().cpu().numpy()
                del embs
                gc.collect()

            print('Updating clustered train order...')
            cmat = self.cluster_mat[np.random.permutation(self.cluster_mat.shape[0])]
            self.train_bs[:] = np.array([b.nnz for b in cmat])
            self.train_order[:] = cmat.indices
        else:
            print('Shuffling train order...')
            self.train_order[:] = np.random.permutation(len(self.train_dl.dataset))

    def send_to_cuda(self, batch):
        for k1 in batch:
            if isinstance(batch[k1], dict):
                for k2 in batch[k1]:
                    if torch.is_tensor(batch[k1][k2]):
                        batch[k1][k2] = batch[k1][k2].to(self.DEVICE)
            elif torch.is_tensor(batch[k1]):
                batch[k1] = batch[k1].to(self.DEVICE)
        return batch

    def fit_one_epoch(self, model, epoch, negs='top-k'):
        train_loss_classif, train_loss_cnstst = 0.0, 0.0
        self.extreme_count = torch.zeros(self.top_k, dtype=torch.int32).to(self.DEVICE)
        self.group_count = torch.zeros(self.top_k, dtype=torch.int32).to(self.DEVICE)

        model.train()
        lf, df = 0., 0.

        pbar = tqdm(self.train_dl, desc=f"Epoch {epoch}")
        for step, batch in enumerate(pbar):
            batch = self.send_to_cuda(batch)
            self.dense_optimizer.zero_grad()
            if self.stage == 1:
                self.sparse_optimizer.zero_grad()
                
            with torch.cuda.amp.autocast():
                loss_classif, loss_cntst, probs, group_probs, candidates, stats = model(**batch, epoch = epoch, negs = negs)
                if self.cnt_scale != -1:
                    loss_cntst *= self.cnt_scale
                    loss_classif *= (1 - self.cnt_scale)

            lf += stats[0]
            df += stats[1]

            if self.stage == 0:
                self.scaler.scale(loss_cntst).backward()
            else:
                self.scaler.scale(loss_cntst).backward(retain_graph = True)
                self.scaler.scale(loss_classif).backward()
            
            if (step + 1) % self.update_count == 0:
                self.scaler.step(self.dense_optimizer)
                self.dense_cycle_scheduler.step()
                if self.stage == 1:
                    self.scaler.step(self.sparse_optimizer)
                    self.dense_cycle_scheduler.step()
                self.scaler.update()
            
            train_loss_classif += loss_classif.item()
            train_loss_cnstst += loss_cntst.item()
            
            if self.stage == 1:
                preds = torch.topk(probs, self.top_k)[1]
                if negs == 'pool':
                    preds = candidates[preds]
                else:
                    preds = candidates[np.arange(preds.shape[0]).reshape(-1, 1), preds]
                group_preds = torch.topk(group_probs, self.top_k)[1]
                self.predict_cluster(group_preds, batch['clf']['meta_lbls'])
                self.predict(preds, batch['clf']['lbls'])
            
            pbar.set_postfix({'Cont Loss': loss_cntst.item(), 'Temp': model.temp.item()})
            
        train_loss_classif /= len(self.train_dl)
        train_loss_cnstst /= len(self.train_dl)

        print(f"Epoch: {epoch}, LR: {[round(x, 6) for x in self.dense_cycle_scheduler.get_last_lr()]},  Classif Loss: {train_loss_classif}, Contr Loss:  {train_loss_cnstst:.4f}")
        print(f'Avg. Labels/Doc: {(lf/len(self.train_dl)):.2f}, Avg. Labels/batch: {(df/len(self.train_dl)):.2f}\n')
        logging.info(f"Epoch: {epoch}, Contr Loss:  {train_loss_cnstst:.4f}, Avg. Labels/Doc: {(lf/len(self.train_dl)):.2f}, Avg. Labels/batch: {(df/len(self.train_dl)):.2f}\n")

        if self.stage == 1:
            prec = self.extreme_count.detach().cpu().numpy() * 100.0 / (self.num_train * np.arange(1, self.top_k+1))
            group_prec = self.group_count.detach().cpu().numpy() * 100.0 / (self.num_train * np.arange(1, self.top_k+1)) 
            print(f'Extreme Training Scores: P@1: {prec[0]:.2f}, P@3: {prec[2]:.2f}, P@5: {prec[4]:.2f}')
            print(f'Group   Training Scores: P@1: {group_prec[0]:.2f}, P@3: {group_prec[2]:.2f}, P@5: {group_prec[4]:.2f}')

    def train(self, model, params, shortlist=False):
        self.best_train_Loss = float('Inf')
        self.best_test_acc = 0
        self.model_dir = params.model_dir
        model = model.to(self.DEVICE)

        lr = params.lr

        self.dense_optimizer = AdamW(model.dense_grouped_params, lr=lr)
        if self.stage == 1:
            if params.sparse:
                self.sparse_optimizer = optim.SparseAdam(model.sparse_grouped_params , lr=lr)
            else:
                self.sparse_optimizer = AdamW(model.sparse_grouped_params , lr=lr)

        self.scaler = GradScaler()

        init = 0
        last_batch = -1
        steps_per_epoch = math.ceil(len(self.train_dl)/self.update_count)

        if len(params.load_model):
            params.load_model = os.path.join(params.model_dir, params.load_model)
            print(f'loading model from {params.load_model}')
            logging.info(f'loading model from {params.load_model}')
            model, init = self.load_model(model, params.load_model)
            last_batch = init*steps_per_epoch

            # self.create_anns(model, init)
            
            # if params.test:
            #     self.test(model, params, init, 'anns')

            # if params.ance:
            #     doc_embs = self.create_hard_negatives(model, init)
            
            # if self.qc_batch:
            #     self.update_clustered_batches(model, init, params.model_dir, params.cl_start, params.eval_step, doc_embs)

        elif params.test:
            self.test(model, params, init, 'anns')
            if self.stage == 1:
                self.test(model, params, init, 'meta')
            return

        torch.cuda.empty_cache()

        self.dense_cycle_scheduler = get_cosine_schedule_with_warmup(
                                        self.dense_optimizer, num_warmup_steps=5*steps_per_epoch, 
                                        num_training_steps=params.num_epochs*steps_per_epoch, last_epoch=last_batch)

        # TODO: Change wamrup values
        # if self.stage == 1:
        #     self.sparse_cycle_scheduler = ThreePhaseOneCycleLR(
        #         optimizer=self.sparse_optimizer, max_lr=[lr*20], epochs=params.num_epochs,
        #         steps_per_epoch=steps_per_epoch, pct_epoch=[5, 50],
        #         div_factor=10, final_div_factor=100, last_epoch=last_batch, three_phase=True)
        
        doc_embs = None

        for epoch in range(init + 1, params.num_epochs + 1):
            self.fit_one_epoch(model, epoch, params.negs)
            torch.cuda.empty_cache()

            self.save_model(model, epoch, params.model_dir + f'/model_latest.pth')

            if epoch == 5 or epoch == 70:
                self.save_model(model, epoch, params.model_dir + f'/model_ep{epoch}.pth')

            if (epoch - 5) % params.eval_step == 0:
                # if inference == 'anns':
                print('Evaluating with anns')
                logging.info('Evaluating with anns')
                
                self.create_anns(model, epoch)
                
                self.test(model, params, epoch, 'anns')

                torch.cuda.empty_cache()

                if self.stage == 1:
                    self.test(model, params, epoch, 'meta')

                if params.ance:
                    doc_embs = self.create_hard_negatives(model, epoch)

            if self.qc_batch:
                self.update_clustered_batches(model, epoch, params.model_dir, params.cl_start, params.eval_step, doc_embs)


    def test(self, model, params, epoch=0, inference = 'meta'):
        model.eval()
        with torch.no_grad():
            testLoss = 0.0
            self.extreme_count = torch.zeros(self.top_k, dtype=torch.int32).to(self.DEVICE)
            self.num = torch.zeros(self.top_k).to(self.DEVICE)
            self.den = torch.zeros(self.top_k).to(self.DEVICE)

            pbar = tqdm(self.test_dl, desc=f"Epoch {epoch}")
            for i, batch in enumerate(pbar):
                clf = batch.pop('clf')
                batch = self.send_to_cuda(batch)
                with torch.cuda.amp.autocast():
                    candidates, probs, comb_probs = model(**batch, inference = inference, k=200)

                if hasattr(self, 'filter_test'): # Filtering LF test labels
                    logits = torch.zeros((candidates.shape[0], params.num_labels+1)).to(self.DEVICE)
                    logits[torch.repeat_interleave(torch.arange(candidates.shape[0]), candidates.shape[1]), torch.flatten(candidates)] = torch.flatten(probs)
                    
                    filter_idx = torch.where((self.filter_test[:, 0] < (i+1)*params.batch_size) & (self.filter_test[:, 0] >= i*params.batch_size))[0]
                    logits[self.filter_test[filter_idx, 0] - i*params.batch_size, self.filter_test[filter_idx, 1]] = 0.
                    
                    # if params.reweigh_logits: # Graph reweighing
                    #     breakpoint()                    
                    #     new_logits = model.label_graph.mm(logits.T).T
                    #     logits = new_logits + logits
                    
                    preds = torch.topk(logits, self.top_k)[1]
                else:
                    preds = torch.topk(probs, self.top_k)[1]
                    preds = candidates[np.arange(preds.shape[0]).reshape(-1, 1), preds]
                
                self.predict(preds, clf['lbls'])
                self.psp(preds, clf['lbls'])

            prec = self.extreme_count.detach().cpu().numpy() * 100.0 / (self.num_test * np.arange(1, self.top_k+1))
            psp = (self.num * 100 / self.den).detach().cpu().numpy()

            print(f"Test with {inference} scores: P@1: {prec[0]:.2f}, P@3: {prec[2]:.2f}, P@5: {prec[4]:.2f}, PSP@1: {psp[0]:.2f}, PSP@3: {psp[2]:.2f}, PSP@5: {psp[4]:.2f}\n")
            logging.info(f"Test with {inference} scores: P@1: {prec[0]:.2f}, P@3: {prec[2]:.2f}, P@5: {prec[4]:.2f}, PSP@1: {psp[0]:.2f}, PSP@3: {psp[2]:.2f}, PSP@5: {psp[4]:.2f}\n")

        if(prec[0]+prec[2]+prec[4]+psp[0]+psp[2]+psp[4] > self.best_test_acc and not params.test):
            self.best_test_acc = prec[0]+prec[2]+prec[4]+psp[0]+psp[2]+psp[4]
            self.save_model(model, epoch, params.model_dir + "/model_best_test.pth")
        
    # def create_anns(self, model, epoch):
    #     lbl_embs = model.get_cluster_embeddings(self.label_dl)
    #     model.anns.build_index(lbl_embs)
    #     if self.ance and epoch % 5 == 0:
    #         doc_embs = model.get_cluster_embeddings(self.doc_dl)
    #         num_negs = 20
    #         all_preds = model.anns.search(doc_embs.float(), k = num_negs) # NOTE: removed positives in dataset
    #         all_preds = all_preds[0].cpu().numpy()
    #         # self.train_dl.shuffle = False
    #         # pbar = tqdm(self.train_dl, desc=f"Populating Negatives")
    #         # num_negs = 20
    #         # all_preds = np.zeros((len(self.train_dl.dataset), num_negs))
    #         # with torch.no_grad():
    #         #     for i, batch in enumerate(pbar):
    #         #         clf = batch.pop('clf')
    #         #         lbls = rnn.pad_sequence(clf['lbls'], batch_first = True, padding_value = -1).numpy()
    #         #         batch = self.send_to_cuda(batch)
    #         #         with torch.cuda.amp.autocast(): 
    #         #             candidates, probs, comb_probs = model(**batch, inference = 'anns', k = num_negs)
    #         #             candidates = candidates.cpu().numpy()
    #         #         # Ref: https://stackoverflow.com/questions/67870579/rowwise-numpy-isin-for-2d-arrays
    #         #         pos_lbls = (candidates[:,:,None] == lbls[:,None,:]).any(-1)
    #         #         candidates[pos_lbls] = -1
    #         #         all_preds[i * candidates.shape[0] : (i + 1) * candidates.shape[0]] = candidates
    #         #     self.train_dl.shuffle = True
    #         np.save(self.model_dir + '/hard_negatives.npy', all_preds)
    #         self.train_dl.dataset.reload_negatives()
