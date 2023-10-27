import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pdb
from SimpleSelfAttention import SimpleSelfAttention
from torch.nn.utils import spectral_norm, rnn
from xclib.utils.graph import normalize_graph
import scipy.sparse as sp

class PooledNegativeMining(nn.Module):
    def __init__(self, params, embedding_weights, train_dataset):
        super(PooledNegativeMining, self).__init__()

        self.params = params
        self.dataset = params.dataset
        self.num_labels = params.num_labels
        self.label_clusters = train_dataset.label_clusters
        self.meta_scale = params.meta_scale
        # self.label_graph = train_dataset.label_graph
        self.shortlist_size = params.shortlist_size
        self.train_topK = params.train_topK
        self.test_topK = params.test_topK

        self._init_label_clusters()
        # self._sparse_matrix(params)

    def _init_label_clusters(self):
        max_labels = max([len(g) for g in self.label_clusters])
        num_clusters = len(self.label_clusters)
        for i in range(num_clusters):
            if len(self.label_clusters[i]) < max_labels:
                self.label_clusters[i] = np.pad(self.label_clusters[i], 
                                                (0, max_labels-len(self.label_clusters[i])), 
                                                constant_values=self.num_labels)
        self.label_clusters = torch.LongTensor(np.array(self.label_clusters)).cuda()

    def _BSMat(self, mat):
        mat = mat.tocsr()
        mat.sort_indices()
        mat = mat.tocoo()
        values = torch.FloatTensor(mat.data)
        index = torch.LongTensor(np.vstack([mat.row, mat.col]))
        shape = torch.Size(mat.shape)
        mat = torch.sparse_coo_tensor(index, values, shape)
        mat._coalesced_(True)
        return mat

    def _padded(self, mat, new_shape):
        mat = mat.tocoo()
        mat = sp.csr_matrix((mat.data, (mat.row, mat.col)), shape=new_shape)
        mat.sort_indices()
        return mat

    def _sparse_matrix(self, params):
        sh = self.label_graph.shape
        self.label_graph = self._padded(normalize_graph(self.label_graph), (sh[0]+1, sh[1]+1)) 
        self.label_graph.sort_indices()
        self.label_graph = self._BSMat(self.label_graph.tocsr()).cuda()

    def get_candidates(self, meta_logits, meta_gd=None):
        meta_scores = meta_logits.sigmoid().detach()
        TF_scores = meta_scores + meta_gd if meta_gd is not None else meta_scores

        candidates_topk = self.train_topK if meta_gd is not None else self.test_topK
        scores, indices = torch.topk(TF_scores, k=candidates_topk)
        
        if self.is_training:
            scores = meta_scores[torch.arange(meta_scores.shape[0]).view(-1,1).cuda(), indices]
        candidates = self.label_clusters[indices] 
        candidates_scores = torch.ones_like(candidates) * scores[...,None] 
        return candidates.flatten(1), candidates_scores.flatten(1)
        
    def forward(self, x, extreme_labels=None, group_labels=None, meta_logits=None, ep=None):
        candidates, group_candidates_scores = self.get_candidates(meta_logits, meta_gd=group_labels)

        if self.is_training:
            candidates = torch.unique(candidates)[:-1] #excluding the padding label

        label_binarized, new_cands, new_group_cands = [], [], []
        bs = x.shape[0] if torch.is_tensor(x) else x['input_ids'].shape[0]
        for i in range(bs):
            if self.is_training:
                ext = extreme_labels[i].cuda()
                lab_bin = (candidates[..., None] == ext).any(-1).float()
                label_binarized.append(lab_bin)
            else:
                idxs = torch.where(candidates[i] != self.num_labels)[0]
                new_cands.append(candidates[i][idxs])
                new_group_cands.append(group_candidates_scores[i][idxs])
                
        if self.is_training:
            labels = torch.stack(label_binarized)
            # labels = rnn.pad_sequence(label_binarized, True, 0).cuda()
            return candidates, group_candidates_scores, labels
        else:
            candidates = rnn.pad_sequence(new_cands, True, self.num_labels)
            group_candidates_scores = rnn.pad_sequence(new_group_cands, True, 0.)
            return candidates, group_candidates_scores

class EfficientDNHM(PooledNegativeMining):
    def __init__(self, params, embedding_weights, train_dataset):
        super().__init__(params, embedding_weights, train_dataset)
    
    def forward(self, x, extreme_labels=None, group_labels=None, meta_logits=None, ep=None):
        candidates, group_candidates_scores = self.get_candidates(meta_logits, meta_gd=group_labels)

        label_binarized, new_cands, new_group_cands = [], [], []
        bs = x.shape[0] if torch.is_tensor(x) else x['input_ids'].shape[0]
        for i in range(bs):
            idxs = torch.where(candidates[i] != self.num_labels)[0]
            new_cands.append(candidates[i][idxs])
            new_group_cands.append(group_candidates_scores[i][idxs])
            if self.is_training:
                ext = extreme_labels[i].cuda()
                lab_bin = (new_cands[-1][..., None] == ext).any(-1).float()
                label_binarized.append(lab_bin)
        
        candidates = rnn.pad_sequence(new_cands, True, self.num_labels)
        group_candidates_scores = rnn.pad_sequence(new_group_cands, True, 0.)

        if self.is_training:
            labels = rnn.pad_sequence(label_binarized, True, 0).cuda()
            return candidates, group_candidates_scores, labels
        else:
            return candidates, group_candidates_scores

