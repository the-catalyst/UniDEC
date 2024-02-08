import sys
sys.path.append('src/data')

import os
import tqdm
import torch
import numpy as np
import torch.sparse
import torch.nn as nn
from torch.utils.data import Dataset, Sampler
from xclib.data import data_utils as du
import scipy.sparse as sp
from sklearn.preprocessing import normalize
from xclib.utils.graph import normalize_graph
from eclare_tree import build_tree as EclareTree
from random_walks import PrunedWalk
from xclib.utils.sparse import retain_topk
import pickle as pkl
from torch.nn.utils.rnn import pad_sequence
from itertools import chain
from typing import Union, Iterable, Sized, List, Iterator

class MySampler(Sampler[int]):
    data_source: Sized

    def __init__(self, data_source, fname):
        self.data_source = data_source
        self.order = np.memmap(fname, dtype=np.int32, mode='r', shape=(len(data_source),))
        assert len(self.order) == len(self.data_source)

    def __iter__(self):
        return iter(self.order)

    def __len__(self) -> int:
        return len(self.data_source)


class BatchSampler(Sampler[List[int]]):
    def __init__(self, sampler: Union[Sampler[int], Iterable[int]], batch_size: str, drop_last: bool) -> None:
        if not isinstance(drop_last, bool):
            raise ValueError("drop_last should be a boolean value, but got "
                             "drop_last={}".format(drop_last))
        self.sampler = sampler
        self.batch_sizes = np.memmap(batch_size, dtype=np.int32, mode='r')
        self.drop_last = drop_last

    def __iter__(self) -> Iterator[List[int]]:
        if self.drop_last:
            sampler_iter = iter(self.sampler)
            while True:
                try:
                    batch = [next(sampler_iter) for _ in range(self.batch_sizes)]
                    yield batch
                except StopIteration:
                    break
        else:
            b_i = 0
            batch = [0] * self.batch_sizes[b_i]
            idx_in_batch = 0
            for idx in self.sampler:
                batch[idx_in_batch] = idx
                idx_in_batch += 1
                if idx_in_batch == self.batch_sizes[b_i]:
                    yield batch
                    idx_in_batch = 0
                    b_i += 1
                    if b_i != len(self.batch_sizes):
                        batch = [0] * self.batch_sizes[b_i]
            if idx_in_batch > 0:
                yield batch[:idx_in_batch]

    def __len__(self) -> int:
        return len(self.batch_sizes)


class DocDataset(Dataset):
    def __init__(self, docs):
        self.docs = docs
    
    def __len__(self):
        return len(self.docs['input_ids'])
    
    def __getitem__(self, idx):
        out = {'input_ids': self.docs['input_ids'][idx], 'attention_mask': self.docs['attention_mask'][idx], 'idx': idx}
        return out
    
    @classmethod
    def collate_fn(self, batch):
        collated = {}
        ids = torch.stack([x['input_ids'] for x in batch])
        att_mask = torch.stack([x['attention_mask'] for x in batch])
        collated['docs'] = {'input_ids': ids, 'attention_mask': att_mask}
        collated['indices'] = np.array([x['idx'] for x in batch])
        
        return collated


class XMLData(Dataset):
    def __init__(self, X_docs, X_lbls, Y, params, mode = 'train'):
        self.batch_on_labels = params.batch_on_labels and mode == 'train'
        self.num_labels = params.num_labels
        self.mode = mode
        self.X_docs, self.X_lbls, self.Y_lbls, self.Y_docs = X_docs, X_lbls, Y, Y.transpose().tocsr()
        self.freq = np.sum(Y, axis=1).A.squeeze()

        if mode == 'test':
            filter_test = np.loadtxt(os.path.join(params.data_path, 'filter_labels_test.txt')).astype(np.int64)
            # self.filter_test = torch.from_numpy(filter_test.astype(np.int64)) 
            rows, cols = filter_test[:, 0], filter_test[:, 1]
            data = [1]*filter_test.shape[0]
            filter_test = sp.csr_matrix((data, (rows, cols)), shape=(self.Y_lbls.shape[0], self.num_labels))

            self.filter_test = {}
            for i in range(filter_test.shape[0]):
                if len(filter_test[i].indices):
                    self.filter_test[i] = torch.from_numpy(filter_test[i].indices)

    def collate_fn(self, batch):
        random_pos_indices = None
        collated = {'docs': None, 'clf': {'lbls': None, 'meta_lbls': None}}
        
        for i, b in enumerate(zip(*batch)):
            if i == 2 and self.mode == 'test':
                collated['indices'] = torch.tensor(b)

            elif i in [0, 2]:
                key = 'docs' if i == 0 else 'lbls'
                if key not in collated:
                    collated[key] = {}
                ids, att_mask = [], []
                for x in b:
                    ids.append(x['input_ids'].squeeze())
                    att_mask.append(x['attention_mask'].squeeze())
                att_mask = torch.stack(att_mask)
                ids = torch.stack(ids)
                collated[key] = {'input_ids': ids, 'attention_mask': att_mask}
                truncate = torch.sum(collated[key]['attention_mask'], dim = 1).max()
                collated[key]['attention_mask'] = collated[key]['attention_mask'][:, :truncate]
                collated[key]['input_ids'] = collated[key]['input_ids'][:, :truncate]
            
            elif i == 1:
                collated['clf']['lbls'] = b
            
            elif i == 3:
                collated['clf']['meta_lbls'] = torch.stack(b)

            elif i == 4:
                if 'batch_indices' not in collated:
                    collated['batch_indices'] = {}
                random_pos_indices = np.array([x for x in b]).flatten()
                _, rand_pidx, redo_unq = np.unique(random_pos_indices, return_index = True, return_inverse = True)
                random_pos_indices = random_pos_indices[rand_pidx]
            
                key = 'docs' if self.batch_on_labels else 'lbls'
                collated[key]['input_ids'], collated[key]['attention_mask'] = collated[key]['input_ids'][rand_pidx], collated[key]['attention_mask'][rand_pidx]
                collated['batch_indices']['inverse_index'] = redo_unq
            
                if self.batch_on_labels:
                    collated['clf']['meta_lbls'] = collated['clf']['meta_lbls'][rand_pidx]
                    collated['clf']['lbls'] = [collated['clf']['lbls'][i] for i in rand_pidx]
            
            elif i == 5:
                batch_selection = torch.from_numpy(np.stack([np.isin(random_pos_indices, x).astype(np.float32) for x in b]))
                # collated['batch_indices']['batch_selection'] = batch_selection[:, redo_unq]
                collated['batch_indices']['batch_selection'] = batch_selection
            
            elif i == 6:
                collated['batch_indices']['batch_index'] = torch.tensor(b)
        return collated

    def __getitem__(self, idx):
        """Get a label at index"""
        batch = [] # X_doc, lbl_indices, X_lbl, clusters
        if self.mode == 'train':
            if self.batch_on_labels:
                pos_docs = self.Y_docs[idx].indices
                weight = self.freq[pos_docs]
                pos_doc = np.random.choice(pos_docs, p=weight/np.sum(weight))
                labels = self.Y_lbls[pos_doc].indices
                batch.append({'input_ids': self.X_docs['input_ids'][pos_doc], 'attention_mask': self.X_docs['attention_mask'][pos_doc]})
                batch.append(torch.from_numpy(labels).long())
                batch.append({'input_ids': self.X_lbls['input_ids'][idx], 'attention_mask': self.X_lbls['attention_mask'][idx]})
            else:
                pos_lbls = self.Y_lbls[idx].indices
                pos_lbl = np.random.choice(pos_lbls) #, p=weight/np.sum(weight))
                labels = pos_lbls
                batch.append({'input_ids': self.X_docs['input_ids'][idx], 'attention_mask': self.X_docs['attention_mask'][idx]})
                batch.append(torch.from_numpy(labels).long())
                batch.append({'input_ids': self.X_lbls['input_ids'][pos_lbl], 'attention_mask': self.X_lbls['attention_mask'][pos_lbl]})
            
            cluster_ids = np.unique(self.label_to_cluster_ids[labels])
            if cluster_ids[0] == -1:
                cluster_ids = cluster_ids[1:]
            cluster_binarized = self.cluster_space.scatter(0, torch.tensor(cluster_ids), 1.0)
            batch.append(cluster_binarized)
            if self.batch_on_labels:
                batch.append(pos_doc)
                batch.append(pos_docs)
                batch.append(idx)
            else:
                batch.append(pos_lbl)
                batch.append(pos_lbls)
                batch.append(idx)
        else:
            batch.append({'input_ids': self.X_docs['input_ids'][idx], 'attention_mask': self.X_docs['attention_mask'][idx]})
            batch.append(torch.from_numpy(self.Y_lbls[idx].indices).long())
            batch.append(idx)
        
        return batch
    
    def __len__(self):
        if self.mode == 'train':
            return len(self.X_lbls['input_ids']) if self.batch_on_labels else len(self.X_docs['input_ids'])
        else:
            return len(self.X_docs['input_ids'])

class QCDataset(XMLData):
    def __init__(self, docs, lbls, XY, params, mode = 'train'):
        super().__init__(docs, lbls, XY, params, mode)
        self.docs = docs
        self.lbls = lbls
        self.XY = XY
        self.bs = params.batch_size
        self.max_len = self.docs['input_ids'].shape[1]
        self.max_lbl_len = self.lbls['input_ids'].shape[1]
        if params.num_negs > 0:
            self.negatives_file = params.model_dir + '/hard_negatives.npy'
            if os.path.exists(self.negatives_file):
                print("Loading existing hard negatives")
                self.reload_negatives()
        self.num_negs = params.num_negs
        self.num_pos = params.num_pos
        self.freq = np.power(np.sum(XY, axis=1).A.squeeze(), -0.5)
        self.max_batch_size = params.max_batch_size
        self.neg_pool_size = (params.num_negs * params.cl_update)
        # self.with_clf = params.encoder == "SupConXML"
        self.add_all_pos = params.add_all_pos
    
    def __len__(self):
        return self.XY.shape[0]
    
    def __getitem__(self, idx):
        doc_idx = idx
        labels = self.XY[doc_idx].indices
        lbl_idxs = np.random.choice(labels, self.num_pos) #, p=self.freq[labels]/np.sum(self.freq[labels]))

        if hasattr(self, 'negatives'):
            neg_mask = ~np.isin(self.negatives[doc_idx], labels)
            neg_pool = self.negatives[doc_idx][neg_mask][:self.neg_pool_size]
            
            neg_lbl_idxs = np.random.choice(neg_pool, self.num_negs, replace=False) #, p=self.freq[neg_pool]/np.sum(self.freq[neg_pool])) 
            lbl_idxs = np.concatenate((lbl_idxs, neg_lbl_idxs))
        else:
            neg_pool = []
            neg_lbl_idxs = []

        out = {
                'docs': {'input_ids': self.docs['input_ids'][doc_idx], 'attention_mask': self.docs['attention_mask'][doc_idx]}, 
                'lbls': {'input_ids': self.lbls['input_ids'][lbl_idxs], 'attention_mask': self.lbls['attention_mask'][lbl_idxs]},
                'target':  {'pos_lbls': list(labels), 'neg_lbls': list(neg_lbl_idxs), 'batch_lbls': lbl_idxs} #, 'neg_pool': list(neg_pool)} 
              }
        return out
    

    def reload_negatives(self):
        self.negatives = np.load(self.negatives_file).astype(np.int32)
    
    def collate_fn(self, batch):
        batch_size = len(batch)
        doc_am = torch.zeros(batch_size, self.max_len, dtype = torch.int32)
        doc_ii = torch.zeros(batch_size, self.max_len, dtype = torch.int32)
        num_lbls = len(batch[0]['lbls']['input_ids'])

        lbl_ii = torch.zeros(num_lbls*batch_size, self.max_lbl_len, dtype = torch.int32)
        lbl_am = torch.zeros(num_lbls*batch_size, self.max_lbl_len, dtype = torch.int32)

        lbl_ii = torch.zeros(num_lbls*batch_size, self.max_lbl_len, dtype = torch.int32)
        lbl_am = torch.zeros(num_lbls*batch_size, self.max_lbl_len, dtype = torch.int32)
        
        batch_labels = np.array([x['target']['batch_lbls'] for x in batch]).flatten()
        _, unq_labels = np.unique(batch_labels, return_index = True)
        batch_labels = batch_labels[unq_labels]
        target_cnst = np.zeros((batch_size, len(batch_labels)), dtype=np.float32)

        if self.add_all_pos:
            extra_positives = np.array([y for x in batch for y in x['target']['pos_lbls']]).flatten()
            # extra_positives = np.array([y for x in batch for y in np.random.choice(x['target']['pos_lbls'], 6)]).flatten()
            batch_cands = np.concatenate((batch_labels, extra_positives))
            _, unq_cands = np.unique(batch_cands, return_index = True)
            batch_cands = batch_cands[unq_cands]
            target_clf = np.zeros((batch_size, len(batch_cands)), dtype=np.float32)

        collated = {'target': {'lbls': []}}
        for i, b in enumerate(batch):
            doc_ii[i] = b['docs']['input_ids'] #[:self.max_len]
            doc_am[i] = b['docs']['attention_mask'] #[:self.max_len]
            
            lbl_ii[num_lbls*i: num_lbls*(i+1)] = b['lbls']['input_ids'] #[:, :self.max_lbl_len]
            lbl_am[num_lbls*i: num_lbls*(i+1)] = b['lbls']['attention_mask'] #[:, :self.max_lbl_len]
            
            collated['target']['lbls'].append(torch.tensor(b['target']['pos_lbls']))

            target_cnst[i] = np.isin(batch_labels, b['target']['pos_lbls']).astype(np.float32)
            if self.add_all_pos:
                target_clf[i] = np.isin(batch_cands, b['target']['pos_lbls']).astype(np.float32)

        target_cnst = torch.from_numpy(target_cnst) 

        lbl_freq = target_cnst.sum(0)
        pos_lbls = lbl_freq.nonzero(as_tuple=True)[0]
        hard_negs = torch.where(lbl_freq == 0.)[0]

        if target_cnst.shape[1] > self.max_batch_size:
            offset = target_cnst.shape[1] - self.max_batch_size
            rand_hard_negs = torch.randperm(hard_negs.shape[0])[:-offset]
            hard_negs = hard_negs[rand_hard_negs]

        # elif self.max_batch_size - target_cnst.shape[1] > 500:
        #     offset = self.max_batch_size - target_cnst.shape[1]
        #     all_pos = np.array([y for x in batch for y in x['target']['pos_lbls']]).flatten()


        candidates = torch.cat((pos_lbls, hard_negs))
        lbl_ii, lbl_am = lbl_ii[unq_labels][candidates], lbl_am[unq_labels][candidates]

        collated['target']['num_pos_labs'] = len(pos_lbls) 
        collated['target']['target_cnst'] = target_cnst[:, candidates]
        collated['target']['cnst_labels'] = torch.from_numpy(batch_labels)[candidates]
        
        if self.add_all_pos:
            collated['target']['target_clf'] = torch.from_numpy(target_clf)
            collated['target']['clf_cands'] = torch.from_numpy(batch_cands)

        max_doc, max_lbl = torch.max(torch.sum(doc_am, dim=1)), torch.max(torch.sum(lbl_am, dim=1))

        collated['docs'] = {'input_ids': doc_ii[:, :max_doc], 'attention_mask': doc_am[:, :max_doc]}
        collated['lbls'] = {'input_ids': lbl_ii[:, :max_lbl], 'attention_mask': lbl_am[:, :max_lbl]}

        return collated

#     def __len__(self):
#         return self.xy_pairs.shape[0]
    
#     def __getitem__(self, idx):
#         doc_idx, lbl_idx = self.xy_pairs[idx]
#         labels = self.XY[doc_idx].indices
#         sel_kwds = np.random.choice(labels, self.num_pos) #, p=self.freq[labels]/np.sum(self.freq[labels]))
#         lbl_2_idx = sel_kwds[0] if sel_kwds[0] != lbl_idx else sel_kwds[1]

#         lbl_idxs = np.array([lbl_idx, lbl_2_idx])
#         if hasattr(self, 'negatives'):
#             neg_mask = ~np.isin(self.negatives[doc_idx], labels)
#             neg_pool = self.negatives[doc_idx][neg_mask]
            
#             neg_lbl_idxs = np.random.choice(neg_pool, self.num_negs, replace=False) #, p=self.freq[neg_pool]/np.sum(self.freq[neg_pool]))
#             lbl_idxs = np.concatenate((lbl_idxs, neg_lbl_idxs))

#         out = {
#                 'docs': {'input_ids': self.docs['input_ids'][doc_idx], 'attention_mask': self.docs['attention_mask'][doc_idx]}, 
#                 'lbls': {'input_ids': self.lbls['input_ids'][lbl_idxs], 'attention_mask': self.lbls['attention_mask'][lbl_idxs]},
#                 'target': {'sel_lbl': lbl_idxs, 'pos_lbls': labels}
#               }
#         return out
