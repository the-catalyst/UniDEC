import os
import gc
import math
import time
# import logging
import numpy as np
from tqdm import tqdm
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.optim as optim
from accelerate.utils import broadcast, send_to_device
from transformers import AdamW, get_linear_schedule_with_warmup
from dense_clustering import cluster_dense_embs
from accelerate.logging import get_logger

class Runner:
    def __init__(self, dataloaders, accelerator, inv_prop, query_clustering, params, top_k=5):
        self.train_dl = dataloaders[0]
        self.test_dl = dataloaders[1]
        self.label_dl = dataloaders[2]
        self.doc_dl = dataloaders[3]
        self.accelerator = accelerator
        self.num_train, self.num_test = len(self.train_dl.dataset), len(self.test_dl.dataset)
        self.top_k = top_k
        self.num_proc = params.num_proc
        self.dataset = params.dataset
        self.DEVICE = accelerator.device
        self.proc_id = int(str(accelerator.device)[-1])
        self.inv_prop = torch.from_numpy(inv_prop.astype(np.float64))
        self.model_dir = params.model_dir
        self.shortlist_size = params.shortlist_size
        self.train_order = query_clustering[0]
        self.train_bs = query_clustering[1]
        self.cluster_mat = query_clustering[2]
        if hasattr(self.test_dl.dataset, 'filter_test'):
            self.filter_test = self.test_dl.dataset.filter_test
        self.loss_lambda = params.loss_lambda
        self.hard_min_negs = params.num_negs > 0
        self.latest_anns_ep = 0
        self.add_all_pos = params.add_all_pos
        self.update_pos = params.update_pos
        self.max_batch_size = params.max_batch_size

        # self.logger = self.logger.basicConfig(level=self.logger.INFO, filename=f"{params.model_dir}.log", filemode="a+", main_process_only=True)
        self.logger = get_logger(name=f"{params.model_dir}.log", log_level="INFO")
        print(f"{params.model_dir}.log")
    
        self.tree_depth = int(math.log(self.num_train/params.batch_size, 2))
        

    def create_hard_negatives(self, model, epoch, doc_embs=None):
        self.accelerator.print("Updating Hard Negatives")
        torch.cuda.empty_cache()
        
        if self.latest_anns_ep != epoch:
            lbl_enc_embs = model.get_dataset_embeddings(self.label_dl, tqdm_disable = not self.accelerator.is_main_process)
            if self.accelerator.is_main_process:
                model.anns.build_index(lbl_enc_embs)
            
            torch.cuda.empty_cache()
            self.accelerator.wait_for_everyone()
        
        if doc_embs == None:
            doc_embs = model.get_dataset_embeddings(self.doc_dl, tqdm_disable = not self.accelerator.is_main_process)
            if self.accelerator.is_main_process:
                np.save(self.model_dir + '/doc_embs.npy', doc_embs.detach().cpu().numpy())
            
            self.accelerator.wait_for_everyone()
        
        if self.accelerator.is_main_process:
            all_preds = model.anns.search(doc_embs.float(), k = self.shortlist_size) 
            del model.anns.anns
            hard_negs = all_preds[0].cpu().numpy()
            np.save(self.model_dir + '/hard_negatives.npy', hard_negs)
            del all_preds
        
        torch.cuda.empty_cache()
        self.accelerator.wait_for_everyone()
        self.train_dl.dataset.reload_negatives()
        
        return doc_embs


    def update_clustered_batches(self, model, epoch, model_dir, cl_start, cl_update, embs = None):
        if epoch >= cl_start:
            if (epoch - cl_start) % cl_update == 0:
                if embs is None:
                    print(f'Started creating updated label text embeddings at {time.ctime()}')
                    torch.cuda.empty_cache()
                    embs = model.get_dataset_embeddings(self.doc_dl, tqdm_disable = not self.accelerator.is_main_process)
                    print(f'Query embeddings created at {time.ctime()}')
                
                if self.accelerator.is_main_process:
                    self.cluster_mat = cluster_dense_embs(embs, embs.device, tree_depth=self.tree_depth).tocsr()
                    sp.save_npz(f'{model_dir}/cluster_mat.npz', self.cluster_mat)
                
                embs = embs.detach().cpu().numpy()
                del embs
                gc.collect()

            self.accelerator.wait_for_everyone()

            if self.accelerator.is_main_process:
                print('Updating clustered train order...\n')
                cmat = self.cluster_mat[np.random.permutation(self.cluster_mat.shape[0])]
                self.train_order[:] = cmat.indices
                self.train_bs[:] = np.array([b.nnz for b in cmat])
        
        elif self.accelerator.is_main_process:
            print('Shuffling train order...\n')
            self.train_order[:] = np.random.permutation(len(self.train_dl.dataset))

        self.accelerator.wait_for_everyone()

    def process_batch_for_multi_GPU_train(self, batch):

        def split_batch(x):
            batch_size = (x['input_ids'].shape[0]//self.num_proc)
            if x['input_ids'].shape[0] % batch_size > 0:
                batch_size += 1
            x['input_ids'] = x['input_ids'][batch_size * self.proc_id : batch_size * (self.proc_id + 1)]
            x['attention_mask'] = x['attention_mask'][batch_size * self.proc_id : batch_size * (self.proc_id + 1)]
            return x, batch_size

        num_lbls = torch.ones(1).to(self.DEVICE) * batch['lbls']['input_ids'].shape[0]
        num_lbls = broadcast(num_lbls)
        num_lbls = int(num_lbls.item())

        batch['docs'] = {k: v.to(self.DEVICE) for k, v in batch['docs'].items()}
        batch['docs'], batch['doc_batch_size'] = split_batch(batch['docs'])
        # print(self.DEVICE, batch['docs']['input_ids'].shape, batch['doc_batch_size'])
        
        batch['lbls'] = {k: v[:num_lbls].to(self.DEVICE) for k, v in batch['lbls'].items()}
        batch['lbls'] = self.accelerator.pad_across_processes(batch['lbls'])
        batch['lbls'] = broadcast(batch['lbls'])
        batch['lbls'], batch['lbl_batch_size'] = split_batch(batch['lbls'])
        # print(self.DEVICE, batch['lbls']['input_ids'].shape, batch['lbl_batch_size'])

        batch['target']['target_cnst'] = send_to_device(batch['target']['target_cnst'], self.DEVICE)
        batch['target']['target_cnst'] = self.accelerator.pad_across_processes(batch['target']['target_cnst'], dim=1)
        batch['target']['target_cnst'] = broadcast(batch['target']['target_cnst'])
        batch['target']['target_cnst'] = batch['target']['target_cnst'][:, :num_lbls]

        return batch

    def fit_one_epoch(self, model, epoch):
        torch.cuda.empty_cache()
        self.accelerator.wait_for_everyone()
        train_loss_clf, train_loss_cnst = 0.0, 0.0
        self.cos_score = torch.zeros(self.top_k, dtype=torch.int32)
        self.dot_score = torch.zeros(self.top_k, dtype=torch.int32)

        model.train()
        lf, df, clf = 0., 0., 0.
        loss_cnst, loss_clf = torch.tensor([0.]), torch.tensor([0.])

        pbar = tqdm(self.train_dl, desc=f"Epoch {epoch}", disable=not self.accelerator.is_main_process)
        for step, batch in enumerate(pbar):
            self.optimizer.zero_grad()

            if self.num_proc > 1:
                batch = self.process_batch_for_multi_GPU_train(batch)
            else:
                batch['docs'] = send_to_device(batch['docs'], self.DEVICE)
                batch['lbls'] = send_to_device(batch['lbls'], self.DEVICE)
                batch['target']['target_cnst'] = batch['target']['target_cnst'].to(self.DEVICE)

            if batch['target']['target_cnst'].shape[1] > self.max_batch_size:
                continue 

            if self.accelerator.is_main_process:
                target = batch['target']

                lf += torch.mean(torch.sum(target['target_cnst'], axis=1))
                df += target['target_cnst'].shape[1]
                if self.add_all_pos:
                    clf += torch.mean(torch.sum(target['target_clf'], axis=1))

                pbar.set_postfix({'DF': target['target_cnst'].shape[1], 'ContL': loss_cnst.item(), 'ClfL': loss_clf.item()})

            loss_cnst, probs_cos, loss_clf, probs_dot, candidates = model(**batch, step=step)
            
            if self.loss_lambda != -1:
                loss_cnst = loss_cnst * self.loss_lambda
                loss_clf = loss_clf * (1 - self.loss_lambda)
            
            loss = loss_cnst + loss_clf            
            self.accelerator.backward(loss)
            self.optimizer.step()
            self.scheduler.step()
            
            # pbar.set_postfix({'ContL': loss_cnst.item(), 'ClfL': loss_clf.item()})

            if self.accelerator.is_main_process:
                train_loss_cnst += loss_cnst.detach()
                train_loss_clf += loss_clf.detach()

                if probs_cos is not None and probs_cos.shape[1] >= self.top_k:
                    preds_cos = torch.topk(probs_cos, self.top_k)[1].to('cpu')
                    preds_cos = target['cnst_labels'][preds_cos]
                    # preds_cos = target['cnst_labels'][preds_cos].detach().cpu()
                    self.predict(preds_cos, target['lbls'], self.cos_score)

                if probs_dot is not None:
                    preds_dot = torch.topk(probs_dot, self.top_k)[1]
                    preds_dot = candidates[preds_dot].detach().cpu()
                    self.predict(preds_dot, target['lbls'], self.dot_score)

            self.accelerator.wait_for_everyone()

        if self.accelerator.is_main_process:
            train_loss_clf /= self.num_train_dl
            train_loss_cnst /= self.num_train_dl

            print(f"Epoch: {epoch}, LR: {[round(x, 6) for x in self.scheduler.get_last_lr()]},  Contr Loss:  {train_loss_cnst:.4f}, Classif Loss: {train_loss_clf:.4f}")
            print(f'Labels/Doc: {(lf/self.num_train_dl):.2f}, Labels/Batch: {(df//self.num_train_dl)}, Clf_Labels/Doc: {(clf//self.num_train_dl)}')
            self.logger.info(f"Epoch: {epoch}, Contr Loss:  {train_loss_cnst:.4f}, Avg. Labels/Doc: {(lf/self.num_train_dl):.2f}, Avg. Labels/batch: {(df/self.num_train_dl):.2f}", main_process_only=True)

            prec = self.cos_score.detach().cpu().numpy() * 100.0 / (self.num_train * np.arange(1, self.top_k+1))
            print(f'ANNS Training Scores: P@1: {prec[0]:.2f}, P@3: {prec[2]:.2f}, P@5: {prec[4]:.2f}')
            self.logger.info(f'ANNS Training Scores: P@1: {prec[0]:.2f}, P@3: {prec[2]:.2f}, P@5: {prec[4]:.2f}\n', main_process_only=True)

            if hasattr(model, 'ext_classif_embed'):
                prec = self.dot_score.detach().cpu().numpy() * 100.0 / (self.num_train * np.arange(1, self.top_k+1))
                print(f'CLFS Training Scores: P@1: {prec[0]:.2f}, P@3: {prec[2]:.2f}, P@5: {prec[4]:.2f}\n')
                self.logger.info(f'CLFS Training Scores: P@1: {prec[0]:.2f}, P@3: {prec[2]:.2f}, P@5: {prec[4]:.2f}\n', main_process_only=True)
        
        self.accelerator.wait_for_everyone()


    def initialize_model(self, model, params, steps_per_epoch):
        model_path = os.path.join(params.model_dir, params.load_model)
        self.accelerator.print(f'loading model from {model_path}')
        self.logger.info(f'loading model from {model_path}', main_process_only=True)

        self.accelerator.load_state(model_path)
        # init = math.ceil(self.scheduler.state_dict()['last_epoch']/steps_per_epoch)
        init = 10

        if params.test:
            self.evaluate(model.module, params, init)

        if self.update_pos != -1 and init >= params.cl_start:
            self.accelerator.print(f"\nUpdating number of sampled positive to {self.update_pos}.\n")
            self.train_dl.dataset.num_pos = self.update_pos

        self.accelerator.wait_for_everyone()

        doc_embs = None

        # print("Loading train doc embeddings")
        # doc_embs = torch.from_numpy(np.load(self.model_dir + '/doc_embs.npy')).to(self.DEVICE)

        if params.rebatch:
            if self.hard_min_negs and init >= params.cl_start:
                doc_embs = self.create_hard_negatives(model.module, init, doc_embs)

            self.update_clustered_batches(model.module, init, params.model_dir, params.cl_start, params.cl_update, doc_embs)

            del doc_embs

        return init


    def train(self, model, params):

        pattern = "%"*100 + '\n'
        self.accelerator.print(model)
        self.logger.info(model, main_process_only=True)
        self.accelerator.print(pattern + str(params) + '\n' + pattern)
        self.logger.info(pattern + str(params) + '\n' + pattern, main_process_only=True)
        
        model = model.to(self.DEVICE)
        self.optimizer = AdamW(model.dense_grouped_params, lr=params.lr)
        self.steps_per_epoch = len(self.train_dl)

        # model, self.optimizer, self.train_dl = self.accelerator.prepare(model, self.optimizer, self.train_dl)
        model, self.optimizer = self.accelerator.prepare(model, self.optimizer)
        self.num_train_dl = len(self.train_dl)
        
        init, last_batch = 0, -1        

        self.scheduler = get_linear_schedule_with_warmup(self.optimizer, 
                                                num_warmup_steps = 3*self.steps_per_epoch, last_epoch=last_batch,
                                                num_training_steps=params.num_epochs*self.steps_per_epoch)
        
        # self.test_dl, self.doc_dl, self.label_dl, self.scheduler = self.accelerator.prepare(self.test_dl, self.doc_dl, self.label_dl, self.scheduler)
        self.test_dl, self.doc_dl, self.label_dl = self.accelerator.prepare(self.test_dl, self.doc_dl, self.label_dl)

        cl_start, cl_update = params.cl_start, params.cl_update

        if len(params.load_model):
            init = self.initialize_model(model, params, self.steps_per_epoch)

        if params.score_fusion:
            self.evaluate_decision_treeself.evaluate(model.module, params)
            return

        doc_embs = None

        for epoch in range(init + 1, params.num_epochs + 1):            
            self.fit_one_epoch(model.module, epoch)

            self.accelerator.save_state(params.model_dir + f'/model_latest.pth')

            if epoch == cl_start:
                self.accelerator.save_state(params.model_dir + f'/model_{cl_start}.pth')
                if self.update_pos != -1:
                    self.accelerator.print(f"\nUpdating number of sampled positive to {self.update_pos}.\n")
                    self.train_dl.dataset.num_pos = self.update_pos
            
            if (epoch - cl_start) % params.eval_step == 0:
                self.evaluate(model.module, params, epoch)

                if self.hard_min_negs and epoch >= cl_start and (epoch - cl_start) % cl_update == 0:
                    doc_embs = self.create_hard_negatives(model.module, epoch)
                else:
                    doc_embs = None       
                    if self.accelerator.is_main_process:          
                        del model.module.anns.anns
                
                self.update_clustered_batches(model.module, epoch, params.model_dir, cl_start, cl_update, doc_embs)                
                del doc_embs            
            else:
                self.update_clustered_batches(model.module, epoch, params.model_dir, cl_start, cl_update)
            



    # def evaluate_decision_tree(self, model, params):    
        
    #     torch.cuda.empty_cache()

    #     self.accelerator.print("Creating Train Document Embeddings")
    #     train_enc_embs, train_clf_embs = model.get_dataset_embeddings(self.doc_dl, is_doc=True, tqdm_disable = not self.accelerator.is_main_process)

    #     ##Get Encoder Label Embeddings
    #     lbl_enc_embs = model.get_dataset_embeddings(self.label_dl, tqdm_disable = not self.accelerator.is_main_process)

    #     lbl_clf_embs = F.normalize(model.ext_classif_embed.weight[:-1].data.detach())

    #     model.anns.build_index(lbl_clf_embs)
    #     clf_cands, clf_probs = model.anns.search(train_clf_embs.float(), k=100)

    #     torch.cuda.empty_cache()

    #     model.anns.build_index(lbl_enc_embs)
    #     enc_cands, enc_probs = model.anns.search(train_clf_embs.float(), k=200)

    #     breakpoint()
        
    #     self.accelerator.print("Creating Test Document Embeddings")
    #     test_enc_embs, test_clf_embs = model.get_dataset_embeddings(self.test_dl, is_doc=True, tqdm_disable = not self.accelerator.is_main_process)
        

    #     # self.latest_anns_ep = epoch
        
    #     self.accelerator.wait_for_everyone()


    def evaluate(self, model, params, epoch):    
        
        torch.cuda.empty_cache()

        ##Get Document Embeddings
        self.accelerator.print("Creating Test Document Embeddings")
        test_enc_embs, test_clf_embs = model.get_dataset_embeddings(self.test_dl, is_doc=True, tqdm_disable = not self.accelerator.is_main_process)
        
        ##Get Encoder Label Embeddings
        lbl_enc_embs = model.get_dataset_embeddings(self.label_dl, tqdm_disable = not self.accelerator.is_main_process)

        if self.accelerator.is_main_process:
            ##Get Classifier Label Embeddings
            if test_clf_embs is not None:
                lbl_clf_embs = F.normalize(model.ext_classif_embed.weight[:-1].data.detach())
                # lbl_clf_embs = model.ext_classif_embed.weight[:-1].data.detach()
            
                ##Concat Embeddings
                lbl_embs = torch.hstack((lbl_enc_embs, lbl_clf_embs))
                test_doc_embs = torch.hstack((test_enc_embs, test_clf_embs))
                model.anns.build_index(lbl_embs)
                self.test(model, test_doc_embs, 'COMB')
            
                torch.cuda.empty_cache()

                model.anns.build_index(lbl_clf_embs)
                self.test(model, test_clf_embs, 'CLFS')

                del lbl_clf_embs
                torch.cuda.empty_cache()

            model.anns.build_index(lbl_enc_embs)
            self.test(model, test_enc_embs, 'ANNS')
        
        del test_enc_embs, test_clf_embs, lbl_enc_embs
        torch.cuda.empty_cache()
        self.latest_anns_ep = epoch
        self.accelerator.wait_for_everyone()
        
        
    def predict(self, preds, y_true, ext, num=None, den=None):
        for pred, tr in zip(preds, y_true):
            match = torch.isin(pred, tr.cpu())
            ext += torch.cumsum(match, dim=0)
            if num != None:
                match = match.double() 
                match[match > 0] = self.inv_prop[pred[match > 0]]

                num += torch.cumsum(match, dim=0)
                inv_prop_sample = torch.sort(self.inv_prop[tr], descending=True)[0]

                match = torch.zeros(self.top_k) 
                match_size = min(tr.shape[0], self.top_k)
                match[:match_size] = inv_prop_sample[:match_size]
                den += np.cumsum(match)


    def test(self, model, doc_cache_embs, inference = 'ANNS'):
        model.eval()
        with torch.no_grad():
            self.extreme_count = torch.zeros(self.top_k, dtype=torch.int32)
            self.num = torch.zeros(self.top_k)
            self.den = torch.zeros(self.top_k)

            candidates, probs = model.anns.search(doc_cache_embs.float(), k=100)   
            candidates, probs = candidates.detach().cpu(), probs.detach().cpu()

            if hasattr(self, 'filter_test'): # Filtering LF test labels
                for i in self.filter_test.keys():
                    probs[i, torch.isin(candidates[i], self.filter_test[i])] = 0.
            
            preds = torch.topk(probs, self.top_k)[1]
            preds = candidates[np.arange(preds.shape[0]).reshape(-1, 1), preds]

            # https://stackoverflow.com/questions/67870579/rowwise-numpy-isin-for-2d-arrays
            Y = self.test_dl.dataset.Y_lbls
            test_labels = [torch.from_numpy(x) for x in np.split(Y.indices, Y.indptr[1:-1])]
            self.predict(preds, test_labels, self.extreme_count, self.num, self.den)

            prec = self.extreme_count * 100.0 / (self.num_test * torch.arange(1, self.top_k+1))
            psp = (self.num * 100 / self.den)

            self.accelerator.print(f"Test with {inference} scores: P@1: {prec[0]:.2f}, P@3: {prec[2]:.2f}, P@5: {prec[4]:.2f}, PSP@1: {psp[0]:.2f}, PSP@3: {psp[2]:.2f}, PSP@5: {psp[4]:.2f}\n")
            self.logger.info(f"Test with {inference} scores: P@1: {prec[0]:.2f}, P@3: {prec[2]:.2f}, P@5: {prec[4]:.2f}, PSP@1: {psp[0]:.2f}, PSP@3: {psp[2]:.2f}, PSP@5: {psp[4]:.2f}\n", main_process_only=True)
        
# Ref: https://stackoverflow.com/questions/67870579/rowwise-numpy-isin-for-2d-arrays
    
            # if self.num_proc > 1:
        #     df = torch.tensor(df).to(self.DEVICE)
        #     self.cos_score = self.cos_score.to(self.DEVICE)
        #     self.dot_score = self.dot_score.to(self.DEVICE)
        #     dist.all_reduce(train_loss_cnst, op=dist.ReduceOp.AVG)
        #     dist.all_reduce(train_loss_clf, op=dist.ReduceOp.AVG)
        #     dist.all_reduce(lf, op=dist.ReduceOp.AVG)
        #     dist.all_reduce(df, op=dist.ReduceOp.AVG)
        #     dist.all_reduce(self.cos_score, op=dist.ReduceOp.SUM)
        #     dist.all_reduce(self.dot_score, op=dist.ReduceOp.SUM)

