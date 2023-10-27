import sys
sys.path.append('src/utils')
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
from decaf_tree import build_tree as DecafTree
from random_walks import PrunedWalk
from xclib.utils.sparse import retain_topk
import pickle as pkl
from torch.nn.utils.rnn import pad_sequence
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
        out = {'input_ids': self.docs['input_ids'][idx], 'attention_mask': self.docs['attention_mask'][idx]}
        return out, idx
    
    @classmethod
    def collate_fn(self, batch):
        collated = {}
        for i, b in enumerate(zip(*batch)):
            if i == 0:
                ids, att_mask = [], []
                for x in b:
                    ids.append(x['input_ids'].squeeze())
                    att_mask.append(x['attention_mask'].squeeze())
                att_mask = pad_sequence(att_mask, batch_first = True, padding_value = 0)
                ids = pad_sequence(ids, batch_first = True, padding_value = 0)
                collated['x'] = {'input_ids': ids, 'attention_mask': att_mask}
            else:
                collated['indices'] = np.array(b)
        return collated

class XMLData(Dataset):
    def __init__(self, X_docs, X_lbls, Y, params, mode = 'train'):
        self.batch_on_labels = params.batch_on_labels and mode == 'train'
        self.num_labels = params.num_labels
        self.seq_len = params.seq_len
        self.mode = mode
        self.X_docs, self.X_lbls, self.Y_lbls, self.Y_docs = X_docs, X_lbls, Y, Y.transpose().tocsr()
        self.freq = np.sum(Y, axis=1).A.squeeze()

        if mode == 'test':
            filter_test = np.loadtxt(os.path.join(params.data_path, 'filter_labels_test.txt'))
            self.filter_test = torch.from_numpy(filter_test.astype(np.int64)) 

        if 'Titles' in params.dataset:
            self.TreeX = du.read_sparse_file(os.path.join(params.data_path, f'trn_X_Xf.txt'), dtype=np.float32)
        
        if 'eclare' in params.cluster_name:
            self.tree = EclareTree(b_factors=params.b_factors, method=params.cluster_method, 
                                leaf_size=params.num_labels, force_shallow=True)
            self.build_eclare(params)
        elif 'decaf' in params.cluster_name or 'astec' in params.cluster_name:
            self.tree = DecafTree(b_factors=params.b_factors, method='parabel', force_shallow=True)
            self.build_astec(params)
        else:
            raise ValueError("Clustering type not implemented")        

    def _init_clusters_(self, label_clusters):
        self.label_clusters = label_clusters
        self.num_clusters = len(label_clusters)
        self.cluster_space = torch.zeros(self.num_clusters)
        self.label_to_cluster_ids = np.zeros(self.num_labels, dtype=np.int64) - 1
        for idx, labels in enumerate(self.label_clusters):
            self.label_to_cluster_ids[labels] = idx

    def build_astec(self, params, label_repr=None):
        print(f"Loading clusters from {params.cluster_name}")
        if not os.path.exists(os.path.join(params.data_path, params.cluster_name)):
            label_repr = self.create_label_fts_vec() if label_repr is None else label_repr
            if 'decaf' in params.cluster_name:
                self.tree.fit(label_repr)
            elif 'astec' in params.cluster_name:
                self.tree.fit(label_repr, self.Y_lbls, params.dataset)
            self.tree.save(os.path.join(params.data_path, params.cluster_name))
        else:
            self.tree.load(os.path.join(params.data_path, params.cluster_name))
        clusters = self.tree._get_cluster_depth(0)
        self._init_clusters_(clusters)
        return clusters

    def create_label_fts_vec(self):
        _labels = self.Y_lbls.transpose()
        _features = self.TreeX
        lbl_cnt = _labels.dot(_features).tocsr()
        lbl_cnt = retain_topk(lbl_cnt, k=1000)
        return lbl_cnt
    
    def load_graph(self, params, word_embeds=None):
        print(os.path.join(params.data_path, params.graph_name))
        if not os.path.exists(os.path.join(
                params.data_path, params.graph_name)):
            # trn_y = du.read_sparse_file(os.path.join(params.data_path, 'trn_X_Y.txt'))
            # valid_lbs = np.loadtxt(params.label_indices, dtype=int)
            # trn_y = trn_y.tocsc()[:, valid_lbs]
            trn_y = self.Y_lbls
            n_lbs = trn_y.shape[1]
            diag = np.ones(n_lbs, dtype=np.int)

            if params.verbose_lbs > 0:
                verbose_labels = np.where(
                    np.ravel(trn_y.sum(axis=0) > params.verbose_lbs))[0]
                print("Verbose_labels:", verbose_labels.size)
                diag[verbose_labels] = 0
            else:
                verbose_labels = np.asarray([])
            diag = sp.diags(diag, shape=(n_lbs, n_lbs))
            print("Avg: labels", trn_y.nnz/trn_y.shape[0])
            trn_y = trn_y.dot(diag).tocsr()
            trn_y.eliminate_zeros()
            yf = None
            if word_embeds is not None:
                print("Using label features for PrunedWalk")
                emb = word_embeds.detach().cpu().numpy()
                yf = normalize(self.Yf.dot(emb)[:-1])
            graph = PrunedWalk(trn_y, yf=yf).simulate(
                params.walk_len, params.p_reset,
                params.graph_topk, max_dist=params.prune_max_dist)
            if verbose_labels.size > 0:
                graph = graph.tolil()
                graph[verbose_labels, verbose_labels] = 1
                graph = graph.tocsr()
            sp.save_npz(os.path.join(
                params.data_path, params.graph_name), graph)
        else:
            graph = sp.load_npz(os.path.join(
                params.data_path, params.graph_name))
        return graph

    def build_eclare(self, params, label_repr=None, word_embeds=None):
        print(f"Loading clusters from {params.cluster_name}")
        if not os.path.exists(os.path.join(params.data_path, params.cluster_name)):
            lbl_cnt = self.create_label_fts_vec() if label_repr is None else label_repr
            freq_y = np.ravel(self.Y_lbls.sum(axis=0))
            
            verb_lbs, norm_lbs = np.asarray([]), np.arange(freq_y.size)
            if params.verbose_lbs > 0:
                verb_lbs = np.where(freq_y > params.verbose_lbs)[0]
                norm_lbs = np.where(freq_y <= params.verbose_lbs)[0]

            label_graph = self.load_graph(params, word_embeds)
            n_gph = normalize_graph(label_graph)

            if params.cluster_method == 'AugParabel':
                print("Augmenting graphs")
                if isinstance(lbl_cnt, np.ndarray):
                    print("Using Dense Features")
                    lbl_cnt = n_gph.dot(normalize(lbl_cnt))
                elif sp.issparse(lbl_cnt):
                    print("Using Sparse Features")
                    print("Avg features", lbl_cnt.nnz / lbl_cnt.shape[0])
                    lbl_cnt = n_gph.dot(lbl_cnt).tocsr()
                    lbl_cnt = retain_topk(lbl_cnt.tocsr(), k=1000).tocsr()
                    print("Avg features", lbl_cnt.nnz / lbl_cnt.shape[0])
                else:
                    print("Do not understand the type")
                    exit(0)
            self.tree.fit(norm_lbs, verb_lbs, lbl_cnt)
            self.tree.save(os.path.join(params.data_path, params.cluster_name))
        else:
            self.tree.load(os.path.join(params.data_path, params.cluster_name))
        clusters = self.tree._get_cluster_depth(0)
        self._init_clusters_(clusters)
        return clusters
    
    def collate_fn(self, batch):
        # X_doc, X_lbl, lbl_indices, clusters, pos_ind, pos_inds, idx
        random_pos_indices = None
        collated = {'docs': None, 'clf': {'lbls': None, 'meta_lbls': None}}
        
        for i, b in enumerate(zip(*batch)):
            if i in [0, 2]:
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
        
        return batch
    
    def __len__(self):
        if self.mode == 'train':
            return len(self.X_lbls['input_ids']) if self.batch_on_labels else len(self.X_docs['input_ids'])
        else:
            return len(self.X_docs['input_ids'])

class ANCEDataset(XMLData):
    def __init__(self, docs, lbls, XY, XY_Pairs, params, mode = 'train'):
        super().__init__(docs, lbls, XY, params, mode)
        self.docs = docs
        self.lbls = lbls
        self.XY = XY
        self.xy_pairs = XY_Pairs
        self.batch_shape = (params.batch_size, params.seq_len)
        self.bs = params.batch_size
        self.max_len = params.seq_len
        if params.ance:
            self.negatives_file = params.model_dir + '/hard_negatives.npy'
            if os.path.exists(self.negatives_file):
                print("Loading existing hard negatives")
                self.reload_negatives()
        self.num_negs = params.num_negs
        self.num_pos = params.num_pos
        self.freq = np.power(np.sum(XY, axis=1).A.squeeze(), 0.45)
    
    def __len__(self):
        return self.xy_pairs.shape[0]
    
    def __getitem__(self, idx):
        doc_idx, lbl_idx = self.xy_pairs[idx]
        labels = self.XY[doc_idx].indices
        sel_kwds = np.random.choice(labels, self.num_pos) #, p=self.freq[labels]/np.sum(self.freq[labels]))
        lbl_2_idx = sel_kwds[0] if sel_kwds[0] != lbl_idx else sel_kwds[1]

        lbl_idxs = np.array([lbl_idx, lbl_2_idx])
        if hasattr(self, 'negatives'):
            # neg_pool = self.negatives[idx][self.negatives[idx] != -1].astype(np.int32)
            
            neg_mask = ~np.isin(self.negatives[doc_idx], labels)
            neg_pool = self.negatives[doc_idx][neg_mask]
            
            neg_lbl_idxs = np.random.choice(neg_pool, self.num_negs, replace=False) #, p=self.freq[neg_pool]/np.sum(self.freq[neg_pool]))
            lbl_idxs = np.concatenate((lbl_idxs, neg_lbl_idxs))

        cluster_ids = np.unique(self.label_to_cluster_ids[labels])
        if cluster_ids[0] == -1:
            cluster_ids = cluster_ids[1:]
        cluster_binarized = self.cluster_space.scatter(0, torch.tensor(cluster_ids), 1.0)

        out = {
                'docs': {'input_ids': self.docs['input_ids'][doc_idx], 'attention_mask': self.docs['attention_mask'][doc_idx]}, 
                'lbls': {'input_ids': self.lbls['input_ids'][lbl_idxs], 'attention_mask': self.lbls['attention_mask'][lbl_idxs]},
                'clf':  {'lbls': torch.from_numpy(labels).long(), 'meta_lbls': cluster_binarized},
                'target': {'sel_lbl': lbl_idxs, 'pos_lbls': labels}
              }
        return out
    
    def reload_negatives(self):
        self.negatives = np.load(self.negatives_file).astype(np.int32)
    
    def collate_fn(self, batch):
        batch_size = len(batch)
        doc_am = torch.zeros(batch_size, self.max_len, dtype = torch.int32)
        doc_ii = torch.zeros(batch_size, self.max_len, dtype = torch.int32)
        num_lbls = len(batch[0]['lbls']['input_ids'])

        lbl_ii = torch.zeros(num_lbls*batch_size, self.max_len, dtype = torch.int32)
        lbl_am = torch.zeros(num_lbls*batch_size, self.max_len, dtype = torch.int32)
        
        batch_labels = np.array([x['target']['sel_lbl'] for x in batch]).flatten()
        _, unq_labels = np.unique(batch_labels, return_index = True)
        batch_labels = batch_labels[unq_labels]

        batch_yy = np.zeros((batch_size, len(batch_labels)), dtype=np.float32)

        collated = {
                    'clf': {'lbls': [], 'meta_lbls': torch.zeros(batch_size, self.num_clusters)}
                   }        
        for i, b in enumerate(batch):
            doc_ii[i] = b['docs']['input_ids'][:self.max_len]
            doc_am[i] = b['docs']['attention_mask'][:self.max_len]
            
            lbl_ii[num_lbls*i: num_lbls*(i+1)] = b['lbls']['input_ids'][:, :self.max_len]
            lbl_am[num_lbls*i: num_lbls*(i+1)] = b['lbls']['attention_mask'][:, :self.max_len]

            collated['clf']['lbls'].append(b['clf']['lbls'])
            collated['clf']['meta_lbls'][i] = b['clf']['meta_lbls']

            batch_yy[i] = np.isin(batch_labels, b['target']['pos_lbls']).astype(np.float32)

        max_doc, max_lbl = torch.max(torch.sum(doc_am, dim=1)), torch.max(torch.sum(lbl_am, dim=1))

        collated['target'] = torch.from_numpy(batch_yy) 

        collated['docs'] = {'input_ids': doc_ii[:, :max_doc], 'attention_mask': doc_am[:, :max_doc]}
        collated['lbls'] = {'input_ids': lbl_ii[unq_labels, :max_lbl], 'attention_mask': lbl_am[unq_labels, :max_lbl]}

        return collated

class QCDataset(ANCEDataset):
    def __init__(self, docs, lbls, XY, params, mode = 'train'):
        super().__init__(docs, lbls, XY, None, params, mode)
    
    def __len__(self):
        return self.XY.shape[0]
    
    def __getitem__(self, idx):
        doc_idx = idx
        labels = self.XY[doc_idx].indices
        lbl_idxs = np.random.choice(labels, self.num_pos) #, p=self.freq[labels]/np.sum(self.freq[labels]))

        if hasattr(self, 'negatives'):
            neg_mask = ~np.isin(self.negatives[doc_idx], labels)
            neg_pool = self.negatives[doc_idx][neg_mask]
            
            neg_lbl_idxs = np.random.choice(neg_pool, self.num_negs, replace=False) #, p=self.freq[neg_pool]/np.sum(self.freq[neg_pool]))
            lbl_idxs = np.concatenate((lbl_idxs, neg_lbl_idxs))

        cluster_ids = np.unique(self.label_to_cluster_ids[labels])
        if cluster_ids[0] == -1:
            cluster_ids = cluster_ids[1:]
        cluster_binarized = self.cluster_space.scatter(0, torch.tensor(cluster_ids), 1.0)

        out = {
                'docs': {'input_ids': self.docs['input_ids'][doc_idx], 'attention_mask': self.docs['attention_mask'][doc_idx]}, 
                'lbls': {'input_ids': self.lbls['input_ids'][lbl_idxs], 'attention_mask': self.lbls['attention_mask'][lbl_idxs]},
                'clf':  {'lbls': torch.from_numpy(labels).long(), 'meta_lbls': cluster_binarized},
                'target': {'sel_lbl': lbl_idxs, 'pos_lbls': labels}
              }
        return out

# class ShortXMLDataOld(Dataset):
#     def __init__(self, X, y, params, use_clusters, mode='train'):
#         assert mode in ["train", "eval", "test"]
#         self.mode = mode
#         self.X = torch.from_numpy(X) if isinstance(X, np.ndarray) else X
#         if 'Titles' in params.dataset:
#             pre = 'trn' if mode == 'train' else 'tst'
#             self.Y = du.read_sparse_file(os.path.join(params.data_path, f'{pre}_X_Y.txt'), dtype=np.float32)
#         else:
#             pre = mode
#             self.Y = make_csr_labels(params.num_labels, os.path.join(params.data_path, f'{pre}_labels.npz'))
#         self.num_labels = params.num_labels
#         self.model = params.model
#         self.label_to_cluster_ids = None
#         self.label_space = torch.zeros(self.num_labels)

#         if use_clusters:
#             # clusters = np.load(os.path.join(params.data_path, params.cluster_name), allow_pickle=True)
#             # clusters = [list(map(int, group)) for group in clusters]
#             # self._init_clusters_(clusters)
#             if mode == 'train' or mode == 'test':
#                 if 'Titles' in params.dataset:
#                     try:
#                         features = du.read_sparse_file(os.path.join(params.data_path, f'trn_X_Xf.txt'), dtype=np.float32)
#                     except:
#                         features = sp.load_npz(os.path.join(params.data_path, params.embed_type, 'trn_X_Xf.npz')) 
#                     if self.model == 'Astec':
#                         test_features = du.read_sparse_file(os.path.join(params.data_path, 'tst_X_Xf.txt'), dtype=np.float32) 
#                         self.TreeX_test = normalize(test_features, norm='l2')
#                 else:
#                     features = make_csr_tfidf(params.data_path)[1:]
#                 self.TreeX = normalize(features, norm='l2')
#             # self.label_graph = self.load_graph(params)
#             if 'eclare' in params.cluster_name:
#                 self.tree = EclareTree(b_factors=params.b_factors, method=params.cluster_method, 
#                                     leaf_size=params.num_labels, force_shallow=True)
#                 self.build_eclare(params)
#             elif 'decaf' in params.cluster_name or 'astec' in params.cluster_name:
#                 self.tree = DecafTree(b_factors=params.b_factors, method='parabel', force_shallow=True)
#                 self.build_astec(params)
#             else:
#                 raise ValueError("Clustering type not implemented")
    
#     def _init_clusters_(self, label_clusters):
#         self.label_clusters = label_clusters
#         self.num_clusters = len(label_clusters)
#         self.cluster_space = torch.zeros(self.num_clusters)
#         self.label_to_cluster_ids = np.zeros(self.num_labels, dtype=np.int64) - 1
#         for idx, labels in enumerate(self.label_clusters):
#             self.label_to_cluster_ids[labels] = idx

#     def build_astec(self, params, label_repr=None):
#         print(f"Loading clusters from {params.cluster_name}")
#         if not os.path.exists(os.path.join(params.data_path, params.cluster_name)):
#             label_repr = self.create_label_fts_vec() if label_repr is None else label_repr
#             if 'decaf' in params.cluster_name:
#                 self.tree.fit(label_repr)
#             elif 'astec' in params.cluster_name:
#                 self.tree.fit(label_repr, self.Y, params.dataset)
#             self.tree.save(os.path.join(params.data_path, params.cluster_name))
#         else:
#             self.tree.load(os.path.join(params.data_path, params.cluster_name))
#         clusters = self.tree._get_cluster_depth(0)
#         self._init_clusters_(clusters)
#         return clusters

#     def create_label_fts_vec(self):
#         _labels = self.Y.transpose()
#         _features = self.TreeX
#         lbl_cnt = _labels.dot(_features).tocsr()
#         lbl_cnt = retain_topk(lbl_cnt, k=1000)
#         return lbl_cnt
    
#     def load_graph(self, params, word_embeds=None):
#         print(os.path.join(params.data_path, params.graph_name))
#         if not os.path.exists(os.path.join(
#                 params.data_path, params.graph_name)):
#             # trn_y = du.read_sparse_file(os.path.join(params.data_path, 'trn_X_Y.txt'))
#             # valid_lbs = np.loadtxt(params.label_indices, dtype=int)
#             # trn_y = trn_y.tocsc()[:, valid_lbs]
#             trn_y = self.Y
#             n_lbs = trn_y.shape[1]
#             diag = np.ones(n_lbs, dtype=np.int)

#             if params.verbose_lbs > 0:
#                 verbose_labels = np.where(
#                     np.ravel(trn_y.sum(axis=0) > params.verbose_lbs))[0]
#                 print("Verbose_labels:", verbose_labels.size)
#                 diag[verbose_labels] = 0
#             else:
#                 verbose_labels = np.asarray([])
#             diag = sp.diags(diag, shape=(n_lbs, n_lbs))
#             print("Avg: labels", trn_y.nnz/trn_y.shape[0])
#             trn_y = trn_y.dot(diag).tocsr()
#             trn_y.eliminate_zeros()
#             yf = None
#             if word_embeds is not None:
#                 print("Using label features for PrunedWalk")
#                 emb = word_embeds.detach().cpu().numpy()
#                 yf = normalize(self.Yf.dot(emb)[:-1])
#             graph = PrunedWalk(trn_y, yf=yf).simulate(
#                 params.walk_len, params.p_reset,
#                 params.graph_topk, max_dist=params.prune_max_dist)
#             if verbose_labels.size > 0:
#                 graph = graph.tolil()
#                 graph[verbose_labels, verbose_labels] = 1
#                 graph = graph.tocsr()
#             sp.save_npz(os.path.join(
#                 params.data_path, params.graph_name), graph)
#         else:
#             graph = sp.load_npz(os.path.join(
#                 params.data_path, params.graph_name))
#         return graph

#     def build_eclare(self, params, label_repr=None, word_embeds=None):
#         print(f"Loading clusters from {params.cluster_name}")
#         if not os.path.exists(os.path.join(params.data_path, params.cluster_name)):
#             lbl_cnt = self.create_label_fts_vec() if label_repr is None else label_repr
#             freq_y = np.ravel(self.Y.sum(axis=0))
            
#             verb_lbs, norm_lbs = np.asarray([]), np.arange(freq_y.size)
#             if params.verbose_lbs > 0:
#                 verb_lbs = np.where(freq_y > params.verbose_lbs)[0]
#                 norm_lbs = np.where(freq_y <= params.verbose_lbs)[0]

#             label_graph = self.load_graph(params, word_embeds)
#             n_gph = normalize_graph(label_graph)

#             if params.cluster_method == 'AugParabel':
#                 print("Augmenting graphs")
#                 if isinstance(lbl_cnt, np.ndarray):
#                     print("Using Dense Features")
#                     lbl_cnt = n_gph.dot(normalize(lbl_cnt))
#                 elif sp.issparse(lbl_cnt):
#                     print("Using Sparse Features")
#                     print("Avg features", lbl_cnt.nnz / lbl_cnt.shape[0])
#                     lbl_cnt = n_gph.dot(lbl_cnt).tocsr()
#                     lbl_cnt = retain_topk(lbl_cnt.tocsr(), k=1000).tocsr()
#                     print("Avg features", lbl_cnt.nnz / lbl_cnt.shape[0])
#                 else:
#                     print("Do not understand the type")
#                     exit(0)
#             self.tree.fit(norm_lbs, verb_lbs, lbl_cnt)
#             self.tree.save(os.path.join(params.data_path, params.cluster_name))
#         else:
#             self.tree.load(os.path.join(params.data_path, params.cluster_name))
#         clusters = self.tree._get_cluster_depth(0)
#         self._init_clusters_(clusters)
#         return clusters

#     def __len__(self):
#         try:
#             length = len(self.X)
#         except:
#             length = self.X.shape[0]
#         return length

#     def __getitem__(self, idx):
#         labels = torch.LongTensor(self.Y[idx].indices)        
#         if self.label_to_cluster_ids is not None: 
#             if self.mode=='train':            
#                 cluster_ids = np.unique(self.label_to_cluster_ids[labels])
#                 if cluster_ids[0] == -1:
#                     cluster_ids = cluster_ids[1:]
#                 cluster_binarized = self.cluster_space.scatter(0, torch.tensor(cluster_ids), 1.0)
#                 if self.model == 'Astec':
#                     return torch.from_numpy(self.TreeX[idx].indices), torch.from_numpy(self.TreeX[idx].data), labels, cluster_binarized
#                 else:
#                     return self.X[idx], torch.from_numpy(self.TreeX[idx].data), labels, cluster_binarized
#             else:
#                 # new_x = self.X[idx].copy()
#                 # try:
#                 #     zind = np.where(new_x == 0)[0][0]
#                 #     new_x[:zind] = np.random.permutation(new_x[:zind])
#                 # except:
#                 #     new_x = np.random.permutation(new_x)
#                 # return torch.LongTensor(new_x), labels
#                 if self.model == 'Astec':
#                     return torch.from_numpy(self.TreeX_test[idx].indices), torch.from_numpy(self.TreeX_test[idx].data), labels
#                 else:
#                     return self.X[idx], torch.from_numpy(self.TreeX[idx].data), labels
#         else:
#             label_binarized = self.label_space.scatter(0, labels, 1.0)
#             if self.model == 'Astec':
#                 return torch.from_numpy(self.TreeX[idx].indices), torch.from_numpy(self.TreeX[idx].data), label_binarized
#             else:
#                 return self.X[idx], torch.from_numpy(self.TreeX[idx].data), label_binarized

# # class WordRepDataset(ShortXMLData):
# #     def __init__(self, X, y, params, use_clusters, mode='train'):
# #         super().__init__(X, y, params, use_clusters, mode)
# #         with open('aug_tok.pkl', 'rb') as f:
# #             self.aug_data = pkl.load(f)
# #         self.aug_prob = params.perturb_prob

# #     def __getitem__(self, idx):
# #         batch = super().__getitem__(idx)
# #         if self.aug_data[idx] != '-':        
# # 	    prob = torch.rand([])
# #             if prob <= self.aug_prob:
# #                 ch = random.choice(range(len(self.aug_data[idx])))
# #                 batch[0] = torch.LongTensor(self.aug_data[idx][ch])
# #         return **batch
