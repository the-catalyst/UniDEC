import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pdb
from SimpleSelfAttention import SimpleSelfAttention
from torch.nn.utils import spectral_norm, rnn
from xclib.utils.graph import normalize_graph
import scipy.sparse as sp

class Residual(nn.Module):
    """Implementation of a Residual block
    Parameters:
    ----------
    input_size: int
        input dimension
    output_size: int
        output dimension
    dropout: float
        dropout probability
    init: str, default='eye'
        initialization strategy
    """

    def __init__(self, input_size, output_size, init='eye'):
        super(Residual, self).__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.init = init
        self.padding_size = self.output_size - self.input_size
        self.hidden_layer = nn.Sequential(
                    nn.utils.spectral_norm(nn.Linear(self.input_size, self.output_size)),
                    nn.ReLU()
            )
        self.initialize(self.init)

    def forward(self, embed):
        """Forward pass for Residual
        Parameters:
        ----------
        embed: torch.Tensor
            dense document embedding

        Returns
        -------
        out: torch.Tensor
            dense document embeddings transformed via residual block
        """
        temp = F.pad(embed, (0, self.padding_size), 'constant', 0)
        embed = self.hidden_layer(embed) + temp
        return embed

    def initialize(self, init_type):
        """Initialize units
        Parameters:
        -----------
        init_type: str
            Initialize hidden layer with 'random' or 'eye'
        """
        if init_type == 'random':
            nn.init.xavier_uniform_(
                self.hidden_layer[0].weight,
                gain=nn.init.calculate_gain('relu'))
            nn.init.constant_(self.hidden_layer[0].bias, 0.0)
        else:
            nn.init.eye_(self.hidden_layer[0].weight)
            nn.init.constant_(self.hidden_layer[0].bias, 0.0)

class Astec(nn.Module):
    def __init__(self, params, embedding_weights, train_dataset):
        super(Astec, self).__init__()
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

        self.meta_epoch = params.meta_epoch
        self.hidden_dims = params.hidden_dims
        self.loss_fn = nn.BCEWithLogitsLoss()
        self.embed_dim = 300
        self.negatives = params.negatives
        self.init_classifiers(params, self.embed_dim)
        self.init_weights()
        embedding_weights = torch.cat((torch.zeros(1, embedding_weights.shape[1]), torch.from_numpy(embedding_weights)), dim = 0)
        self.lookup = nn.Embedding.from_pretrained(
            embedding_weights, freeze=False, padding_idx=0, sparse = params.sparse
        )
        self.model = Residual(self.embed_dim, self.hidden_dims)
        self.ext_avg_pool = nn.AdaptiveAvgPool1d(self.embed_dim)
        self.meta_avg_pool = nn.AdaptiveAvgPool1d(self.embed_dim)
        # self.bert_drop = nn.Dropout(0.4)
    
    def _init_label_clusters(self):
        max_labels = max([len(g) for g in self.label_clusters])
        num_clusters = len(self.label_clusters)
        for i in range(num_clusters):
            if len(self.label_clusters[i]) < max_labels:
                self.label_clusters[i] = np.pad(self.label_clusters[i], 
                                                (0, max_labels-len(self.label_clusters[i])), 
                                                constant_values=self.num_labels)
        self.label_clusters = torch.LongTensor(np.array(self.label_clusters)).cuda()
    
    def init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

        nn.init.xavier_uniform_(self.ext_classif_embed.weight[:-1])
        self.ext_classif_embed.weight[-1].data.fill_(0)
    
    def init_classifiers(self, params, feat_size):
        # drop_ext = {'WikiSeeAlsoTitles-350K': 0.5, 'AmazonTitles-670K': 0.5, 'AmazonTitles-3M': 0.4, 'WikiTitles-500K': 0.4}
        if self.dataset == 'AmazonTitles-3M':
            self.hidden_dims = emb_dim
            self.meta_avg_pool = nn.AdaptiveAvgPool1d(emb_dim)
            self.ext_avg_pool = nn.AdaptiveAvgPool1d(emb_dim)
        
        num_meta_labels = self.label_clusters.shape[0] if self.label_clusters is not None else self.num_labels
        print(f'Number of Meta-labels: {num_meta_labels}; train_topk: {self.train_topK}; test_topk: {self.test_topK}; shortlist_size: {self.shortlist_size} meta-epochs: {self.meta_epoch}')

        self.meta_hidden = nn.Sequential(
                              nn.Dropout(0.3),
                              nn.Linear(self.hidden_dims, self.embed_dim),
                        )
        self.meta_clf = nn.Sequential(
                            nn.Dropout(0.3),
                            nn.Linear(self.embed_dim, num_meta_labels)
        )

        self.ext_hidden = nn.Sequential(
                              nn.Dropout(0.3),
                              nn.Linear(self.hidden_dims, self.embed_dim),
                              nn.Dropout(0.4) 
                        )
        
        self.ext_classif_embed = nn.Embedding(self.num_labels+1, self.embed_dim, padding_idx=-1, sparse=params.sparse)

    def encode(self, x, w_x):
        x = torch.sum(w_x.unsqueeze(-1) * self.lookup(x), dim = 1)
        h_f = self.model(x)
        h_m = self.meta_hidden(h_f) + self.meta_avg_pool(h_f)
        meta_logits = self.meta_clf(h_m)
        return meta_logits, h_f
    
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
    
    def forward(self, x, w_x, extreme_labels=None, group_labels=None, ep=None):
        self.is_training = extreme_labels is not None
        meta_logits, h_f = self.encode(x, w_x)

        candidates, group_candidates_scores = self.get_candidates(meta_logits, meta_gd=group_labels)

        label_binarized, new_cands, new_group_cands = [], [], []
        for i in range(x.shape[0]):
            idxs = torch.where(candidates[i] != self.num_labels)[0]
            new_cands.append(candidates[i][idxs])
            new_group_cands.append(group_candidates_scores[i][idxs])
            if self.is_training:
                ext = extreme_labels[i].cuda()
                lab_bin = (new_cands[-1][..., None] == ext).any(-1).float()
                label_binarized.append(lab_bin)
        
        if self.is_training:
            labels = rnn.pad_sequence(label_binarized, True, 0).cuda()
        candidates = rnn.pad_sequence(new_cands, True, self.num_labels)
        group_candidates_scores = rnn.pad_sequence(new_group_cands, True, 0.)
        
        if self.is_training and ep <= self.meta_epoch:
            h_f = h_f.detach()

        h_c = self.ext_hidden(h_f) + self.ext_avg_pool(h_f)
        embed_weights = self.ext_classif_embed(candidates)
        classif_logits = torch.bmm(embed_weights, h_c.unsqueeze(-1)).squeeze(-1)
        candidates_scores = torch.where(classif_logits == 0., -np.inf, classif_logits.double()).float().sigmoid() # To remove padding label from top k
        
        if self.is_training:            
            loss = self.loss_fn(classif_logits, labels) + self.meta_scale*self.loss_fn(meta_logits, group_labels)
            return loss, candidates_scores, meta_logits.sigmoid(), candidates
        else:
            return candidates, candidates_scores, candidates_scores * group_candidates_scores
