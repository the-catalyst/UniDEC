import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import os
from tqdm import tqdm
import scipy.sparse as sp
from transformers import AdamW, get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup
from torch.cuda.amp import GradScaler
from dense_clustering import cluster_dense_embs
import math
import gc
import time
from torch.nn.utils import rnn
import logging
from torch_sparse_adamw import SparseAdamW
import numba as nb

class Runner:
    def __init__(self, dataloaders, inv_prop, train_order, train_bs, cluster_mat, params, top_k=5):
        self.train_dl = dataloaders[0]
        self.test_dl = dataloaders[1]
        self.label_dl = dataloaders[2]
        self.doc_dl = dataloaders[3]
        self.num_train, self.num_test = len(self.train_dl.dataset), len(self.test_dl.dataset)
        self.top_k = top_k
        self.DEVICE = torch.cuda.current_device()
        self.inv_prop = torch.from_numpy(inv_prop.astype(np.float64))#.to(self.DEVICE)
        self.update_count = params.update_count
        self.model_dir = params.model_dir
        self.shortlist_size = params.shortlist_size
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
            # 'sparse_optimizer': self.sparse_optimizer.state_dict(),
            'epoch': epoch,
            'rand_state': np.random.get_state()
        }
        torch.save(checkpoint, name)

    def load_model(self, model, model_path):
        print(f'loading model from {model_path}')
        logging.info(f'loading model from {model_path}')

        checkpoint = torch.load(model_path)
        model.load_state_dict(checkpoint['state_dict'])
        # self.sprase_optimizer.load_state_dict(checkpoint['sparse_optimizer'])
        self.dense_optimizer.load_state_dict(checkpoint['dense_optimizer'])
        self.scaler.load_state_dict(checkpoint['scaler'])
        init = checkpoint['epoch']
        np.random.set_state(checkpoint['rand_state'])
        return model, init


    def create_hard_negatives(self, model, epoch):
        print("Updating Hard Negatives")
        torch.cuda.empty_cache()
        if self.latest_anns_ep != epoch:
            lbl_enc_embs = model.get_dataset_embeddings(self.label_dl)
            model.anns.build_index(lbl_enc_embs)
            torch.cuda.empty_cache()
        doc_embs = model.get_dataset_embeddings(self.doc_dl)
        np.save(self.model_dir + '/doc_embs.npy', doc_embs.detach().cpu().numpy())
        all_preds = model.anns.search(doc_embs.float(), k = self.shortlist_size) 
        hard_negs = all_preds[0].cpu().numpy()
        np.save(self.model_dir + '/hard_negatives.npy', hard_negs)
        self.train_dl.dataset.reload_negatives()
        return doc_embs


    def update_clustered_batches(self, model, epoch, model_dir, cl_start, cl_update, embs = None):
        if epoch >= cl_start:
            if (epoch - cl_start) % cl_update == 0:
                if embs is None:
                    print(f'Started creating updated label text embeddings at {time.ctime()}')
                    torch.cuda.empty_cache()
                    embs = model.get_dataset_embeddings(self.doc_dl)
                    print(f'Query embeddings created at {time.ctime()}')
                
                self.cluster_mat = cluster_dense_embs(embs, embs.device, tree_depth=self.tree_depth).tocsr()
                sp.save_npz(f'{model_dir}/cluster_mat.npz', self.cluster_mat)
                embs = embs.detach().cpu().numpy()
                del embs
                gc.collect()

            print('Updating clustered train order...\n')
            cmat = self.cluster_mat[np.random.permutation(self.cluster_mat.shape[0])]
            try:
                self.train_bs[:] = np.array([b.nnz for b in cmat])
            except:
                new_bs = np.array([b.nnz for b in cmat])
                self.train_bs = np.memmap(f"{model_dir}/train_batch_size.dat", dtype=np.int32, mode='w+', shape=(len(new_bs),)) 
                self.train_bs[:] = new_bs

            self.train_order[:] = cmat.indices
        else:
            print('Shuffling train order...\n')
            self.train_order[:] = np.random.permutation(len(self.train_dl.dataset))


    def send_to_cuda(self, batch):
        for k1 in batch:
            if isinstance(batch[k1], dict):
                for k2 in batch[k1]:
                    if torch.is_tensor(batch[k1][k2]):
                        batch[k1][k2] = batch[k1][k2].to(self.DEVICE)
            if torch.is_tensor(batch[k1]):
                batch[k1] = batch[k1].to(self.DEVICE)
        return batch


    def fit_one_epoch(self, model, epoch, negs='top-k'):
        torch.cuda.empty_cache()
        train_loss_clf, train_loss_cnst = 0.0, 0.0
        self.cos_score = torch.zeros(self.top_k, dtype=torch.int32)
        self.dot_score = torch.zeros(self.top_k, dtype=torch.int32)

        model.train()
        lf, df = 0., 0.

        pbar = tqdm(self.train_dl, desc=f"Epoch {epoch}")
        for step, batch in enumerate(pbar):
            batch = self.send_to_cuda(batch)
            self.dense_optimizer.zero_grad()

            with torch.cuda.amp.autocast():
                loss_cnst, probs_cos, loss_clf, candidates, probs_dot, stats = model(**batch, epoch = epoch, step=step)
                
                if loss_clf is not None and self.cnt_scale != -1:
                    loss_cnst = loss_cnst * self.cnt_scale
                    loss_clf = loss_clf * (1 - self.cnt_scale)
            
            if loss_clf is not None:
                self.scaler.scale(loss_cnst).backward(retain_graph = True)
                train_loss_cnst += loss_cnst.item()
                self.scaler.scale(loss_clf).backward()
                train_loss_clf += loss_clf.item()
                pbar.set_postfix({'ContL': loss_cnst.item(), 'ClfL': loss_clf.item()})
            else:
                self.scaler.scale(loss_cnst).backward()
                train_loss_cnst += loss_cnst.item()
                pbar.set_postfix({'ContL': loss_cnst.item()})
            
            if (step + 1) % self.update_count == 0:
                self.scaler.step(self.dense_optimizer)
                self.dense_scheduler.step()
                self.scaler.update()
            
            if probs_cos is not None:
                preds_cos = torch.topk(probs_cos, self.top_k)[1]
                preds_cos = batch['target']['batch_labels'][preds_cos].detach().cpu()
                self.predict(preds_cos, batch['clf']['lbls'], self.cos_score)

            if probs_dot is not None:
                preds_dot = torch.topk(probs_dot, self.top_k)[1]
                preds_dot = candidates[preds_dot].detach().cpu()
                self.predict(preds_dot, batch['clf']['lbls'], self.dot_score)
            
            lf += stats[0]
            df += stats[1]

        # print(f'Avg. Labels/Doc: {(lf/len(self.train_dl)):.2f}, Avg. Labels/batch: {(df/len(self.train_dl)):.2f}')

        train_loss_clf /= len(self.train_dl)
        train_loss_cnst /= len(self.train_dl)

        print(f"Epoch: {epoch}, LR: {[round(x, 6) for x in self.dense_scheduler.get_last_lr()]},  Classif Loss: {train_loss_clf:.4f}, Contr Loss:  {train_loss_cnst:.4f}")
        print(f'Avg. Labels/Doc: {(lf/len(self.train_dl)):.2f}, Avg. Labels/batch: {(df/len(self.train_dl)):.2f}')
        logging.info(f"Epoch: {epoch}, Contr Loss:  {train_loss_cnst:.4f}, Avg. Labels/Doc: {(lf/len(self.train_dl)):.2f}, Avg. Labels/batch: {(df/len(self.train_dl)):.2f}")

        prec = self.cos_score.detach().cpu().numpy() * 100.0 / (self.num_train * np.arange(1, self.top_k+1))
        print(f'ANNS Training Scores: P@1: {prec[0]:.2f}, P@3: {prec[2]:.2f}, P@5: {prec[4]:.2f}')
        logging.info(f'ANNS Training Scores: P@1: {prec[0]:.2f}, P@3: {prec[2]:.2f}, P@5: {prec[4]:.2f}')

        if hasattr(model, 'ext_classif_embed'):
            prec = self.dot_score.detach().cpu().numpy() * 100.0 / (self.num_train * np.arange(1, self.top_k+1))
            print(f'CLFS Training Scores: P@1: {prec[0]:.2f}, P@3: {prec[2]:.2f}, P@5: {prec[4]:.2f}\n')
            logging.info(f'CLFS Training Scores: P@1: {prec[0]:.2f}, P@3: {prec[2]:.2f}, P@5: {prec[4]:.2f}\n')

    def initialize_model(self, model, params):
        model, init = self.load_model(model, os.path.join(params.model_dir, params.load_model))

        if params.test:
            self.evaluate_SupCon(model, params, init)
            # if params.model == 'SupConXML':
            #     self.evaluate_SupCon(model, params, init)
            # else:
            #     self.evaluate_BCE(model, params, init)
        
        doc_embs = None
        # if params.ance and init >= params.cl_start and init % 5 == 0:
        #     doc_embs = self.create_hard_negatives(model, init)

        print("Loading train doc embeddings")
        doc_embs = torch.from_numpy(np.load(self.model_dir + '/doc_embs.npy')).to(self.DEVICE)

        if self.qc_batch  and init % 5 == 0:
            self.update_clustered_batches(model, init, params.model_dir, params.cl_start, params.cl_update, doc_embs)
        
        del doc_embs
        return model, init

    def train(self, model, params, shortlist=False):

        pattern = "%"*100 + '\n'
        print(model)
        logging.info(model)
        print(pattern + str(params) + '\n' + pattern)
        logging.info(pattern + str(params) + '\n' + pattern)
        model = model.to(self.DEVICE)

        lr = params.lr

        self.dense_optimizer = AdamW(model.dense_grouped_params, lr=lr)
        self.scaler = GradScaler()

        init = 0
        last_batch = -1
        steps_per_epoch = math.ceil(len(self.train_dl)/self.update_count)

        if len(params.load_model):
            model, init = self.initialize_model(model, params)

        elif params.test:
            self.evaluate(model, params)
            return

        torch.cuda.empty_cache()

        self.dense_scheduler = get_linear_schedule_with_warmup(
                                self.dense_optimizer, num_warmup_steps = 5*steps_per_epoch, 
                                num_training_steps=params.num_epochs*steps_per_epoch, last_epoch=last_batch)

        doc_embs = None
        if hasattr(model, 'ext_classif_embed'):
            self.model_clf = True

        for epoch in range(init + 1, params.num_epochs + 1):            
            self.fit_one_epoch(model, epoch, params.negs)

            self.save_model(model, epoch, params.model_dir + f'/model_latest.pth')
            if epoch == 10:
                self.save_model(model, epoch, params.model_dir + f'/model_10.pth')
            
            if (epoch - 5) % params.eval_step == 0:
                self.evaluate_SupCon(model, params, epoch)
                # if params.model == 'SupConXML':
                #     self.evaluate_SupCon(model, params, epoch)
                # else:
                #     self.evaluate_BCE(model, params, epoch)
            
                if self.ance and epoch >= params.cl_start:
                    doc_embs = self.create_hard_negatives(model, epoch)
                
            if self.qc_batch:
                self.update_clustered_batches(model, epoch, params.model_dir, params.cl_start, params.cl_update, doc_embs)


    def evaluate_SupCon(self, model, params, epoch):    
        
        torch.cuda.empty_cache()

        ##Get Document Embeddings
        print("Creating Test Document Embeddings")
        test_enc_embs, test_clf_embs = model.get_dataset_embeddings(self.test_dl, is_doc=True)
        # np.save('test_0.npy', test_enc_embs.detach().cpu().numpy())
        # np.save('test_1.npy', test_clf_embs.detach().cpu().numpy())
        # test_enc_embs = torch.from_numpy(np.load('test_0.npy')).to(self.DEVICE)
        # test_clf_embs = torch.from_numpy(np.load('test_1.npy')).to(self.DEVICE)

        ##Get Encoder Label Embeddings
        lbl_enc_embs = model.get_dataset_embeddings(self.label_dl)        

        ##Get Classifier Label Embeddings
        if test_clf_embs is not None:
            lbl_clf_embs = F.normalize(model.ext_classif_embed.weight[:-1].data.detach())
        
            ##Concat Embeddings
            lbl_embs = torch.hstack((lbl_enc_embs, lbl_clf_embs))
            test_doc_embs = torch.hstack((test_enc_embs, test_clf_embs))
            model.anns.build_index(lbl_embs)
            self.test(model, test_doc_embs, params, epoch, 'COMB')
        
            torch.cuda.empty_cache()

            model.anns.build_index(lbl_clf_embs)
            self.test(model, test_clf_embs, params, epoch, 'CLFS')

            torch.cuda.empty_cache()

        model.anns.build_index(lbl_enc_embs)
        self.test(model, test_enc_embs, params, epoch, 'ANNS')

        self.latest_anns_ep = epoch


    def evaluate_BCE(self, model, params, epoch):
        self.create_anns(model, epoch)
        self.test(model, params, epoch, 'anns')
        self.test(model, params, epoch, 'clf')

    def predict(self, preds, y_true, ext=None):
        for pred, tr in zip(preds, y_true):
            ext += torch.cumsum(torch.isin(pred, tr), dim=0)
        
    def psp(self, preds, y_true, num=None, den=None):
        num = self.num if num is None else num
        den = self.den if den is None else den
        for pred, tr in zip(preds, y_true):
            match = torch.isin(pred, tr).double()
            match[match > 0] = self.inv_prop[pred[match > 0]]
            num += torch.cumsum(match, dim=0)

            inv_prop_sample = torch.sort(self.inv_prop[tr], descending=True)[0]

            match = torch.zeros(self.top_k) 
            match_size = min(tr.shape[0], self.top_k)
            match[:match_size] = inv_prop_sample[:match_size]
            den += np.cumsum(match)

    def test(self, model, doc_cache_embs, params, epoch=0, inference = 'anns', label_cache = None):
        model.eval()
        with torch.no_grad():
            self.extreme_count = torch.zeros(self.top_k, dtype=torch.int32)
            self.num = torch.zeros(self.top_k)
            self.den = torch.zeros(self.top_k)

            # print(f"Creating ANNS for inference.")
            candidates, probs = model.anns.search(doc_cache_embs.float(), k=50)
            candidates, probs = candidates.detach().cpu(), probs.detach().cpu()

            if hasattr(self, 'filter_test'): # Filtering LF test labels
                for i in self.filter_test.keys():
                    probs[i, torch.isin(candidates[i], self.filter_test[i])] = 0.

            preds = torch.topk(probs, self.top_k)[1]
            preds = candidates[np.arange(preds.shape[0]).reshape(-1, 1), preds]

            Y = self.test_dl.dataset.Y_lbls
            test_labels = [torch.from_numpy(x) for x in np.split(Y.indices, Y.indptr[1:-1])]
            self.predict(preds, test_labels, self.extreme_count)
            self.psp(preds, test_labels)

            prec = self.extreme_count * 100.0 / (self.num_test * torch.arange(1, self.top_k+1))
            psp = (self.num * 100 / self.den)

            # pbar = tqdm(self.test_dl, desc=f"Epoch {epoch}")
            # for i, batch in enumerate(pbar):
            #     clf = batch.pop('clf')
            #     batch = self.send_to_cuda(batch)
            #     with torch.cuda.amp.autocast():
            #         candidates, probs = model(**batch, doc_embs = doc_cache_embs, inference = inference, k=30) # lbl_emb_cache = label_cache)

            #     if hasattr(self, 'filter_test'): # Filtering LF test labels
            #         logits = torch.zeros((candidates.shape[0], params.num_labels+1)).to(self.DEVICE)
            #         logits[torch.repeat_interleave(torch.arange(candidates.shape[0]), candidates.shape[1]), torch.flatten(candidates)] = torch.flatten(probs)
                    
            #         filter_idx = torch.where((self.filter_test[:, 0] < (i+1)*params.batch_size) & (self.filter_test[:, 0] >= i*params.batch_size))[0]
            #         logits[self.filter_test[filter_idx, 0] - i*params.batch_size, self.filter_test[filter_idx, 1]] = 0.
                    
            #         # if params.reweigh_logits: # Graph reweighing
            #         #     breakpoint()                    
            #         #     new_logits = model.label_graph.mm(logits.T).T
            #         #     logits = new_logits + logits
                    
            #         preds = torch.topk(logits, self.top_k)[1]
            #     else:
            #         preds = torch.topk(probs, self.top_k)[1]
            #         preds = candidates[np.arange(preds.shape[0]).reshape(-1, 1), preds]
                
            #     self.predict(preds, clf['lbls'])
            #     self.psp(preds, clf['lbls'])

            # prec = self.extreme_count.detach().cpu().numpy() * 100.0 / (self.num_test * np.arange(1, self.top_k+1))
            # psp = (self.num * 100 / self.den).detach().cpu().numpy()

            print(f"Test with {inference} scores: P@1: {prec[0]:.2f}, P@3: {prec[2]:.2f}, P@5: {prec[4]:.2f}, PSP@1: {psp[0]:.2f}, PSP@3: {psp[2]:.2f}, PSP@5: {psp[4]:.2f}\n")
            logging.info(f"Test with {inference} scores: P@1: {prec[0]:.2f}, P@3: {prec[2]:.2f}, P@5: {prec[4]:.2f}, PSP@1: {psp[0]:.2f}, PSP@3: {psp[2]:.2f}, PSP@5: {psp[4]:.2f}\n")
        
# Ref: https://stackoverflow.com/questions/67870579/rowwise-numpy-isin-for-2d-arrays
    