import os
import torch
import numpy as np
import torch.sparse
from torch.utils.data import Dataset, Sampler
from xclib.data import data_utils as du
import scipy.sparse as sp
from xclib.utils.sparse import retain_topk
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
    def __init__(self, X_docs, X_lbls, Y, params):
        self.num_labels = Y.shape[1]
        self.X_docs, self.X_lbls, self.Y_lbls, self.Y_docs = X_docs, X_lbls, Y, Y.transpose().tocsr()
        self.freq = np.sum(Y, axis=1).A.squeeze()
        filter_file = os.path.join(params.data_path, 'filter_labels_test.txt')

        if os.path.exists(filter_file):
            filter_test = np.loadtxt(filter_file).astype(np.int64)
            # self.filter_test = torch.from_numpy(filter_test.astype(np.int64)) 
            rows, cols = filter_test[:, 0], filter_test[:, 1]
            data = [1]*filter_test.shape[0]
            filter_test = sp.csr_matrix((data, (rows, cols)), shape=(self.Y_lbls.shape[0], self.num_labels))

            self.filter_test = {}
            for i in range(filter_test.shape[0]):
                if len(filter_test[i].indices):
                    self.filter_test[i] = torch.from_numpy(filter_test[i].indices)
            print("Loaded filter test file.")
        else:
            print("Filter test file not found in the dataset folder.")

    def collate_fn(self, batch):
        collated = {'docs': None, 'clf': {'lbls': None}}
        
        for i, b in enumerate(zip(*batch)):
            if i == 0:
                key = 'docs' 
                ids = torch.stack([x['input_ids'].squeeze() for x in b])
                att_mask = torch.stack([x['attention_mask'].squeeze() for x in b])

                truncate = torch.sum(att_mask, dim = 1).max()
                ids, att_mask = ids[:, :truncate], att_mask[:, :truncate]

                collated[key] = {'input_ids': ids, 'attention_mask': att_mask}
            
            elif i == 1:
                collated['clf']['lbls'] = b

            elif i == 2:
                collated['indices'] = torch.tensor(b)
            
        return collated

    def __getitem__(self, idx):
        """Get a label at index"""
        batch = [] # X_doc, lbl_indices, X_lbl, clusters
        
        batch.append({'input_ids': self.X_docs['input_ids'][idx], 'attention_mask': self.X_docs['attention_mask'][idx]})
        batch.append(torch.from_numpy(self.Y_lbls[idx].indices).long())
        batch.append(idx)
        
        return batch
    
    def __len__(self):
        return len(self.X_docs['input_ids'])


class QCDataset(Dataset):
    def __init__(self, docs, lbls, XY, params):
        self.docs = docs
        self.lbls = lbls
        self.XY = XY
        self.num_labels = self.XY.shape[1]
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
        self.add_all_pos = params.add_all_pos
        self.fill_batch = params.fill_batch
    
    def __len__(self):
        return self.XY.shape[0]
    
    def __getitem__(self, idx):
        doc_idx = idx
        labels = self.XY[doc_idx].indices
        lbl_idxs = np.random.choice(labels, self.num_pos) #, p=self.freq[labels]/np.sum(self.freq[labels]))

        if hasattr(self, 'negatives'):
            neg_mask = ~np.isin(self.negatives[doc_idx], labels)
            neg_pool = self.negatives[doc_idx][neg_mask][:self.neg_pool_size]
            
            try:
                neg_lbl_idxs = np.random.choice(neg_pool, self.num_negs, replace=False) #, p=self.freq[neg_pool]/np.sum(self.freq[neg_pool])) 
            except: 
                neg_lbl_idxs = np.random.choice(neg_pool, self.num_negs)

            lbl_idxs = np.concatenate((lbl_idxs, neg_lbl_idxs))
        else:
            neg_pool = []
            neg_lbl_idxs = []

        out = {'doc_idx': doc_idx, 'pos_lbls': list(labels), 'batch_lbls': lbl_idxs}
        
        return out

    def reload_negatives(self):
        self.negatives = np.load(self.negatives_file).astype(np.int32)
    
    def collate_fn(self, batch):
        batch_docs = np.array([x['doc_idx'] for x in batch])
        doc_ii = self.docs['input_ids'][batch_docs]
        doc_am = self.docs['attention_mask'][batch_docs]
        
        batch_labels = np.unique(np.array([x['batch_lbls'] for x in batch]).flatten())

        target_cnst = np.zeros((len(batch_docs), len(batch_labels)), dtype=np.float32)

        if self.add_all_pos:
            extra_positives = np.array([y for x in batch for y in x['pos_lbls']]).flatten()
            # extra_positives = np.array([y for x in batch for y in np.random.choice(x['target']['pos_lbls'], 6)]).flatten()
            batch_cands = np.unique(np.concatenate((batch_labels, extra_positives)))
            target_clf = np.zeros((len(batch_docs), len(batch_cands)), dtype=np.float32)

        positive_labels = []
        
        for i, b in enumerate(batch):
            positive_labels.append(torch.tensor(b['pos_lbls']))
            target_cnst[i] = np.isin(batch_labels, b['pos_lbls']).astype(np.float32)
            
            if self.add_all_pos:
                target_clf[i] = np.isin(batch_cands, b['pos_lbls']).astype(np.float32)

        target_cnst = torch.from_numpy(target_cnst) 

        if target_cnst.shape[1] > self.max_batch_size:
            lbl_freq = target_cnst.sum(0)
            pos_lbls = lbl_freq.nonzero(as_tuple=True)[0]
            hard_negs = torch.where(lbl_freq == 0.)[0]

            offset = target_cnst.shape[1] - self.max_batch_size
            rand_hard_negs = torch.randperm(hard_negs.shape[0])[:-offset]
            hard_negs = hard_negs[rand_hard_negs]

            candidates = torch.cat((pos_lbls, hard_negs))
            batch_labels = batch_labels[candidates]
            target_cnst = target_cnst[:, candidates]

        elif self.fill_batch and ((self.max_batch_size - target_cnst.shape[1]) > 200):
            offset = self.max_batch_size - target_cnst.shape[1]
            rand_negs = np.random.choice(self.num_labels, offset-200)
            pos_pool = np.array([y for x in batch for y in x['pos_lbls']]).flatten()
            rand_negs = np.setdiff1d(rand_negs, pos_pool)
            batch_labels = np.concatenate((batch_labels, rand_negs))
            target_cnst = torch.hstack((target_cnst, torch.zeros(len(batch_docs), len(rand_negs))))
        
        lbl_ii = self.lbls['input_ids'][batch_labels]
        lbl_am = self.lbls['attention_mask'][batch_labels]

        collated = {'target': {'target_cnst': target_cnst, 'lbls': positive_labels, 'cnst_labels': torch.from_numpy(batch_labels)}}
        
        if self.add_all_pos:
            collated['target']['target_clf'] = torch.from_numpy(target_clf)
            collated['target']['clf_cands'] = torch.from_numpy(batch_cands)

        collated['docs'] = {'input_ids': doc_ii, 'attention_mask': doc_am}
        collated['lbls'] = {'input_ids': lbl_ii, 'attention_mask': lbl_am}

        # max_doc, max_lbl = torch.max(torch.sum(doc_am, dim=1)), torch.max(torch.sum(lbl_am, dim=1))

        # collated['docs'] = {'input_ids': doc_ii[:, :max_doc], 'attention_mask': doc_am[:, :max_doc]}
        # collated['lbls'] = {'input_ids': lbl_ii[:, :max_lbl], 'attention_mask': lbl_am[:, :max_lbl]}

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
