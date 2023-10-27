import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
from tqdm import tqdm
from scipy import sparse
from training_schedule import ThreePhaseOneCycleLR
from transformers import AdamW
from torch.cuda.amp import GradScaler
import math

class Runner:
    def __init__(self, train_dl, test_dl, inv_prop, top_k=5, update_count=1):
        self.train_dl = train_dl
        self.test_dl = test_dl
        self.num_train, self.num_test = len(train_dl.dataset), len(test_dl.dataset)
        self.top_k = top_k
        self.inv_prop = torch.from_numpy(inv_prop).cuda()
        self.update_count = update_count

    def save_model(self, model, epoch, name):
        checkpoint = {
            'state_dict': model.state_dict(),
            'scaler': self.scaler.state_dict(),
            'dense_optimizer': self.dense_optimizer.state_dict(),
            'sparse_optimizer': self.sparse_optimizer.state_dict(),
            'epoch': epoch
        }
        torch.save(checkpoint, name)

    def load_model(self, model, name):
        # model_name = name.split('/')[-2]
        # print("Loading model: " + model_name)

        checkpoint = torch.load(name)
        try:
            model.load_state_dict(checkpoint['state_dict'])
        except RuntimeError:
            model.state_dict()['ext_classif_embed.weight'][:-1] = checkpoint['state_dict']['ext_classif_embed.weight']
            model.state_dict()['ext_classif_embed.weight'][-1].data.fill_(0)

        self.dense_optimizer.load_state_dict(checkpoint['dense_optimizer'])
        self.sparse_optimizer.load_state_dict(checkpoint['sparse_optimizer'])
        self.scaler.load_state_dict(checkpoint['scaler'])
        init = checkpoint['epoch']
        return model, init
    
    def predict_cluster(self, preds, y_true):
        for pred, yt in zip(preds, y_true):
            tr = torch.nonzero(yt, as_tuple=True)[0]
            match = (pred[..., None] == tr.cuda()).any(-1)
            self.group_count += torch.cumsum(match, dim=0)

    def predict(self, preds, y_true, ext=None):
        ext = self.extreme_count if ext is None else ext
        for pred, tr in zip(preds, y_true):
            match = (pred[..., None] == tr.cuda()).any(-1)
            ext += torch.cumsum(match, dim=0)
        
    def psp(self, preds, y_true, num=None, den=None):
        num = self.num if num is None else num
        den = self.den if den is None else den
        for pred, tr in zip(preds, y_true):
            match = (pred[..., None] == tr.cuda()).any(-1).double()
            match[match > 0] = self.inv_prop[pred[match > 0]]
            num += torch.cumsum(match, dim=0)

            inv_prop_sample = torch.sort(self.inv_prop[tr], descending=True)[0]

            match = torch.zeros(self.top_k).cuda()
            match_size = min(tr.shape[0], self.top_k)
            match[:match_size] = inv_prop_sample[:match_size]
            den += torch.cumsum(match, dim=0)

    def get_clustered_batches(self, params, epoch, ):
        if epoch >= params.cl_start:
            if (epoch - params.cl_start) % params.cl_update == 0:
                accelerator.print(f'Started creating updated label text embeddings at {time.ctime()}')            
                embs = get_updated_embeddings(accelerator, tokenization_folder, "lbl", trn_X_Y.shape[1], snet, params.max_length, 64)

                if accelerator.is_main_process:
                    embs = embs[train_dataset.valid_labels]
                    embs = torch.FloatTensor(embs).to(DEVICE)
                    print(f'Label embeddings created at {time.ctime()}')
    #                tree_depth = int(np.ceil(np.log(embs.shape[0] / params.cl_size) / np.log(2))) + 1
    #                print(f"Updating cluster matrix with tree depth = {tree_depth}")
                    cluster_mat = cluster_dense_embs(embs, DEVICE, tree_depth=16).tocsr()
                    save_npz(f'{MODEL_DIR}/cluster_mat.npz', cluster_mat)
                    embs = embs.detach().cpu().numpy()

                del embs
                gc.collect()
            
            if accelerator.is_main_process:    
                print('Updating clustered train order...')
                cmat = cluster_mat[np.random.permutation(cluster_mat.shape[0])]
                train_bs[:] = np.array([b.nnz for b in cmat])
                train_order[:] = cmat.indices
        
        elif accelerator.is_main_process:
            print('Shuffling train order...')
            train_order[:] = np.random.permutation(len(train_dataset))


    def send_to_cuda(self, batch):
        for k1 in batch:
            for k2 in batch[k1]:
                if torch.is_tensor(batch[k1][k2]):
                    batch[k1][k2] = batch[k1][k2].cuda()
        return batch

    def fit_one_epoch(self, model, params, epoch):
        train_loss = 0.0
        self.extreme_count = torch.zeros(self.top_k, dtype=np.int).cuda()
        self.group_count = torch.zeros(self.top_k, dtype=np.int).cuda()

        model.train()
        
        pbar = tqdm(self.train_dl, desc=f"Epoch {epoch}")
        for step, batch in enumerate(pbar):
            batch = self.send_to_cuda(batch)
            self.dense_optimizer.zero_grad()
            self.sparse_optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                # from fvcore.nn import FlopCountAnalysis
                # inputs = (x_batch, extreme_labels, group_labels, epoch)
                # flops = FlopCountAnalysis(model, inputs)
                # print(flops.total())
                # exit()
                loss, probs, group_probs, candidates = model(**batch, epoch = epoch)
            self.scaler.scale(loss).backward()
            if (step + 1) % self.update_count == 0:
                self.scaler.step(self.dense_optimizer)
                self.scaler.step(self.sparse_optimizer)
                self.scaler.update()

                self.sparse_cycle_scheduler.step()
                self.dense_cycle_scheduler.step()

            train_loss += loss.item()
            
            if probs is not None:
                preds = torch.topk(probs, self.top_k)[1]
                if params.negatives == 'pool':
                    preds = candidates[preds]
                else:
                    preds = candidates[np.arange(preds.shape[0]).reshape(-1, 1), preds]
                self.predict(preds, batch['clf']['lbls'])
            
            group_preds = torch.topk(group_probs, self.top_k)[1]
            self.predict_cluster(group_preds, batch['clf']['meta_lbls'])
            # pbar.set_postfix({'group_count': self.group_count})
            
        train_loss /= self.num_train

        print(f"Epoch: {epoch}, LR: {self.dense_cycle_scheduler.get_last_lr()},  Train Loss: {train_loss}")
        prec = self.extreme_count.detach().cpu().numpy() * 100.0 / (self.num_train * np.arange(1, self.top_k+1))
        group_prec = self.group_count.detach().cpu().numpy() * 100.0 / (self.num_train * np.arange(1, self.top_k+1))

        print(f'Extreme Training Scores: P@1: {prec[0]:.2f}, P@3: {prec[2]:.2f}, P@5: {prec[4]:.2f}')
        print(f'Group   Training Scores: P@1: {group_prec[0]:.2f}, P@3: {group_prec[2]:.2f}, P@5: {group_prec[4]:.2f}')

        # if train_loss < self.best_train_Loss:
        #     self.best_train_Loss = train_loss
        #     self.save_model(model, epoch, params.model_name + "/model_best_epoch.pth")
        if epoch == params.num_epochs - 3 or epoch == 25:
            self.save_model(model, epoch, params.model_name + f'/model_{epoch}.pth')

        # if epoch % 5 == 0 or epoch >= params.num_epochs-10:
        self.test(model, params, epoch)

    def train(self, model, params, shortlist=False):
        self.best_train_Loss = float('Inf')
        self.best_test_acc = 0
        lr = params.lr

        model = model.cuda()

        # self.optimizer = optim.Adam(model.parameters(), lr=lr)
        if 'BERTEncoder' in params.model:
            lr = params.lr
            no_decay = ['LayerNorm.weight']
            wd = 0.05
            dense_grouped_params = [
                {'params': [p for n, p in [*model.bert.named_parameters()] if not any(nd in n for nd in no_decay)], 'weight_decay': wd, 'lr': lr},
                {'params': [p for n, p in [*model.bert.named_parameters()] if any(nd in n for nd in no_decay)], 'weight_decay': 0.0, 'lr': lr},
                {'params': [*model.meta_clf.parameters(), *model.ext_hidden.parameters()], 'weight_decay': wd/10, 'lr': lr*30},
            ]
            sparse_grouped_params = [
                {'params': [*model.ext_classif_embed.parameters()], 'weight_decay': wd/10, 'lr': lr*30}
            ]

        opt = optim.Adam if 'BERTEncoder' not in params.model else AdamW
        self.dense_optimizer = opt(dense_grouped_params, lr=lr)
        if params.sparse:
            self.sparse_optimizer = optim.SparseAdam(sparse_grouped_params , lr=lr)
        else:
            self.sparse_optimizer = opt(sparse_grouped_params , lr=lr)

        self.scaler = GradScaler()

        init = 0
        last_batch = -1
        steps_per_epoch = math.ceil(len(self.train_dl)/self.update_count)

        if len(params.load_model) or shortlist:
            model, init = self.load_model(model, params.load_model)
            last_batch = (init-1)*steps_per_epoch

        if params.test:
            self.test(model, params, init)
            return
        # if 'BERTEncoder' not in params.model:
        #     self.sparse_cycle_scheduler = optim.lr_scheduler.OneCycleLR(
        #     optimizer=self.sparse_optimizer, max_lr=params.lr,
        #     epochs=params.num_epochs, steps_per_epoch=steps_per_epoch, pct_start=0.33,
        #     div_factor=10, final_div_factor=1e4, last_epoch=last_batch)

        #     self.dense_cycle_scheduler = optim.lr_scheduler.OneCycleLR(
        #     optimizer=self.dense_optimizer, max_lr=params.lr,
        #     epochs=params.num_epochs, steps_per_epoch=steps_per_epoch, pct_start=0.33,
        #     div_factor=10, final_div_factor=1e4, last_epoch=last_batch)
        # else:
        self.dense_cycle_scheduler = ThreePhaseOneCycleLR(
            optimizer=self.dense_optimizer, max_lr=[lr, lr, lr*10], epochs=params.num_epochs,
            steps_per_epoch=steps_per_epoch, pct_epoch=[2, params.num_epochs-3],
            div_factor=10, final_div_factor=100, last_epoch=last_batch, three_phase=True)
        
        self.sparse_cycle_scheduler = ThreePhaseOneCycleLR(
            optimizer=self.sparse_optimizer, max_lr=[lr*10], epochs=params.num_epochs,
            steps_per_epoch=steps_per_epoch, pct_epoch=[2, params.num_epochs-3],
            div_factor=10, final_div_factor=100, last_epoch=last_batch, three_phase=True)

        for epoch in range(init, params.num_epochs):
            self.fit_one_epoch(model, params, epoch+1)


    def test(self, model, params, epoch=0):
        model.eval()
        with torch.no_grad():
            testLoss = 0.0
            self.extreme_count = torch.zeros(self.top_k, dtype=torch.int32).cuda()
            self.num = torch.zeros(self.top_k).cuda()
            self.den = torch.zeros(self.top_k).cuda()
            # if params.model != "InceptionXML":
            #     self.comb_extreme_count = torch.zeros(self.top_k, dtype=torch.int32).cuda()
            #     self.comb_num = torch.zeros(self.top_k).cuda()
            #     self.comb_den = torch.zeros(self.top_k).cuda()
            
            pbar = tqdm(self.test_dl, desc=f"Epoch {epoch}")
            for batch in pbar:
                clf = batch.pop('clf')
                batch = self.send_to_cuda(batch)
                with torch.cuda.amp.autocast():
                    candidates, probs, comb_probs = model(**batch)

                # logits = torch.zeros((candidates.shape[0], params.num_labels+1)).cuda()
                # logits[torch.repeat_interleave(torch.arange(candidates.shape[0]), candidates.shape[1]), torch.flatten(candidates)] = torch.flatten(probs)

                # Graph reweighing
                # new_logits = model.label_graph.mm(logits.T).T
                # logits = new_logits + logits
                # preds = torch.topk(logits, self.top_k)[1]

                preds = torch.topk(probs, self.top_k)[1]
                preds = candidates[np.arange(preds.shape[0]).reshape(-1, 1), preds]
                
                self.predict(preds, clf['lbls'])
                self.psp(preds, clf['lbls'])
                
                if params.model != "InceptionXML":
                    comb_preds = torch.topk(comb_probs, self.top_k)[1]
                    comb_preds = candidates[np.arange(comb_preds.shape[0]).reshape(-1, 1), comb_preds]
                    self.predict(comb_preds, clf['lbls'], self.comb_extreme_count)
                    self.psp(comb_preds, clf['lbls'], self.comb_num, self.comb_den)
                # pbar.set_postfix({'EC': self.extreme_count})

            # testLoss /= self.num_test
            # print(f"Test Loss: {testLoss}")
            prec = self.extreme_count.detach().cpu().numpy() * 100.0 / (self.num_test * np.arange(1, self.top_k+1))
            psp = (self.num * 100 / self.den).detach().cpu().numpy()
            if params.model != "InceptionXML":
                comb_prec = self.comb_extreme_count.detach().cpu().numpy() * 100.0 / (self.num_test * np.arange(1, self.top_k+1))
                comb_psp = (self.comb_num * 100 / self.comb_den).detach().cpu().numpy()

            print(f"Test scores: P@1: {prec[0]:.2f}, P@3: {prec[2]:.2f}, P@5: {prec[4]:.2f}, PSP@1: {psp[0]:.2f}, PSP@3: {psp[2]:.2f}, PSP@5: {psp[4]:.2f}")
            if params.model != "InceptionXML":
                print(f"Comb Test scores: P@1: {comb_prec[0]:.2f}, P@3: {comb_prec[2]:.2f}, P@5: {comb_prec[4]:.2f}, PSP@1: {comb_psp[0]:.2f}, PSP@3: {comb_psp[2]:.2f}, PSP@5: {comb_psp[4]:.2f}\n")

        if(prec[0]+prec[2]+prec[4]+psp[0]+psp[2]+psp[4] > self.best_test_acc and not params.test):
            # print("Best Accuracy Model Epoch {}".format(epoch))
            # best_test_loss = testLoss
            self.best_test_acc = prec[0]+prec[2]+prec[4]+psp[0]+psp[2]+psp[4]
            self.save_model(model, epoch, params.model_name + "/model_best_test.pth")
