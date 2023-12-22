import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pdb
from negative_mining import PooledNegativeMining
from SimpleSelfAttention import SimpleSelfAttention
from torch.nn.utils import spectral_norm, rnn
from xclib.utils.graph import normalize_graph
import scipy.sparse as sp

class SelfAttentionModule(nn.Module):
   def __init__(self, seq_len, emb_dim, drop = 0.25):
       super().__init__()
       self.dropout = nn.Dropout(drop)
       self.sa_x = SimpleSelfAttention(seq_len)
       self.sa_cross = SimpleSelfAttention(emb_dim)
    
   def forward(self, x):
       x = self.dropout(x)
       h_x = self.sa_x(x).permute(0, 2, 1)
       h_sa = self.sa_cross(h_x, x.permute(0,2,1)).permute(0, 2, 1)

       return h_sa

class InceptionPlus(PooledNegativeMining):
    def __init__(self, params, embedding_weights, train_dataset):
        super().__init__(params, embedding_weights, train_dataset)

        conv_stride = 4
        emb_dim = embedding_weights.shape[1]
        self.hidden_dims = params.hidden_dims
        seq_len = params.seq_len
        filter_channels = params.num_filters
        self.loss_fn = nn.BCEWithLogitsLoss() 
        
        self.filter_sizes = params.filter_sizes
        self.lookup = nn.Embedding.from_pretrained(
            torch.from_numpy(embedding_weights), freeze=False, padding_idx=0, sparse = params.sparse
        )
        
        self.conv_layers = nn.ModuleList()
        self.meta_epoch = params.meta_epoch
        self.conv_layer0 = nn.Sequential(
                                nn.Conv1d(seq_len, filter_channels, 1, stride=1),
                                nn.GELU(),
                                nn.BatchNorm1d(filter_channels)
        )
        
        for fsz in self.filter_sizes:
            conv_n = nn.Conv1d(filter_channels, filter_channels, fsz, padding=2*(fsz//conv_stride - 1), 
                                         padding_mode='circular', stride=conv_stride)
            self.conv_layers.append(conv_n)

        self.post_conv_layer1 = nn.Sequential(
                                nn.GELU(),
                                nn.BatchNorm1d(3*filter_channels),
                                nn.Dropout(0.25)
        )

        self.conv_layer2 = nn.Sequential(
                                nn.Conv1d(3*filter_channels, filter_channels, 16, stride=conv_stride),
                                nn.GELU(),
                                nn.BatchNorm1d(filter_channels)
        )
        self.init_classifiers(params)
        self.init_weights()

        self.attn = SelfAttentionModule(params.seq_len, emb_dim, drop = 0.25)
    
    def init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

        nn.init.xavier_uniform_(self.ext_classif_embed.weight[:-1])
        self.ext_classif_embed.weight[-1].data.fill_(0)
    
    def init_classifiers(self, params, feat_size = 480):
        drop_meta = {'WikiSeeAlsoTitles-350K': 0.5, 'AmazonTitles-670K': 0.3, 'AmazonTitles-3M': 0.3, 'WikiTitles-500K': 0.4}
        drop_ext = {'WikiSeeAlsoTitles-350K': 0.5, 'AmazonTitles-670K': 0.5, 'AmazonTitles-3M': 0.4, 'WikiTitles-500K': 0.4}
        if self.dataset == 'AmazonTitles-3M':
            self.hidden_dims = emb_dim
            self.meta_avg_pool = nn.AdaptiveAvgPool1d(emb_dim)
            self.ext_avg_pool = nn.AdaptiveAvgPool1d(emb_dim)

        self.meta_hidden = nn.Sequential(
                           nn.Dropout(0.25),
                           spectral_norm(nn.Linear(feat_size, self.hidden_dims)),
                           nn.GELU()
        )

        self.ext_hidden = nn.Sequential(
                           nn.Dropout(0.25),
                           spectral_norm(nn.Linear(feat_size, self.hidden_dims)),
                           nn.GELU()
        )
        self.ext_drop = nn.Dropout(drop_ext[self.dataset])

        num_meta_labels = self.label_clusters.shape[0] if self.label_clusters is not None else self.num_labels
        print(f'Number of Meta-labels: {num_meta_labels}; train_topk: {self.train_topK}; test_topk: {self.test_topK}; shortlist_size: {self.shortlist_size} meta-epochs: {self.meta_epoch}')

        self.meta_classifiers = nn.Sequential(
                            nn.Dropout(drop_meta[self.dataset]),
                            nn.Linear(self.hidden_dims, num_meta_labels)
        )
        
        self.ext_classif_embed = nn.Embedding(self.num_labels+1, self.hidden_dims, padding_idx=self.num_labels, sparse = params.sparse)
    
    def encode(self, x):
        self.is_training = extreme_labels is not None
        
        h_sa = self.attn(self.lookup(x))
        h0 = self.conv_layer0(h_sa)

        h_list = []

        for i in range(len(self.filter_sizes)):
            h_n = self.conv_layers[i](h0)
            h_list.append(h_n)

        h1 = self.post_conv_layer1(torch.cat(h_list, 1))

        h2 = self.conv_layer2(h1)
        h_f = torch.flatten(h2, 1)
        
        h_m = self.meta_hidden(h_f)
        if hasattr(self, 'meta_avg_pool'):
            meta_logits = self.meta_classifiers(h_m + self.meta_avg_pool(h_f))
        else:
            meta_logits = self.meta_classifiers(h_m + h_f)

        # NOTE: Always use clusters
        # if self.label_clusters is None:
        #     classif_logits = meta_logits
        #     if self.is_training:
        #         loss = self.loss_fn(classif_logits, extreme_labels)
        #         return classif_logits, loss
        #     else:
        #         return classif_logits
        
        return meta_logits, h_f
    
    def forward(self, x, extreme_labels=None, group_labels=None, ep=None):
        self.is_training = extreme_labels is not None

        meta_logits, h_f = self.encode(x)

        if self.is_training:
            candidates, group_candidate_scores, labels = super().forward(self, x, extreme_labels, group_labels, meta_logits, ep)
        else:
            candidates, group_candidate_scores = super().forward(self, x, extreme_labels, group_labels, meta_logits, ep)
        if self.is_training and ep <= self.meta_epoch:
            h_f = h_f.detach()
        
        h_c = self.ext_hidden(h_f)
        if hasattr(self, 'ext_avg_pool'):
            h_c = self.ext_drop(h_c + self.ext_avg_pool(h_f))
        else:
            h_c = self.ext_drop(h_c + h_f)

        embed_weights = self.ext_classif_embed(candidates)
        
        if self.is_training:
            classif_logits = torch.matmul(h_c, embed_weights.T)
            _, shortlist = torch.topk(classif_logits, k=self.shortlist_size, sorted=False)
            shortlist = (torch.arange(classif_logits.shape[0]).view(-1,1).cuda(), shortlist)
            
            #Selecting topK hard negatives to calculate loss
            loss_scores = torch.zeros_like(classif_logits)
            loss_scores[shortlist] = classif_logits[shortlist]

            #Teacher forcing true positives
            gt_labels = labels.nonzero(as_tuple=True)
            loss_scores[gt_labels] = classif_logits[gt_labels]
            
            loss = self.loss_fn(loss_scores, labels) + self.meta_scale*self.loss_fn(meta_logits, group_labels)
            return loss, loss_scores, meta_logits.sigmoid(), candidates
        else:
            classif_logits = torch.bmm(embed_weights, h_c.unsqueeze(-1)).squeeze(-1)
            
            candidates_scores = torch.where(classif_logits == 0., -np.inf, classif_logits.double()).float().sigmoid()
            return candidates, candidates_scores, candidates_scores * group_candidate_scores
