import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pdb
from SimpleSelfAttention import SimpleSelfAttention
from torch.nn.utils import spectral_norm, rnn
from xclib.utils.graph import normalize_graph
import scipy.sparse as sp
from transformers import DistilBertModel
from negative_mining import *
from InceptionPlus_shortlist_new import InceptionPlus

class BERTEncoder(EfficientDNHM): # PooledNegativeMining
    def __init__(self, params, embedding_weights, train_dataset):
        super().__init__(params, embedding_weights, train_dataset)
        self.meta_epoch = params.meta_epoch
        self.hidden_dims = params.hidden_dims
        self.loss_fn = nn.BCEWithLogitsLoss()
        self.feature_layers = 2
        self.embed_dim = 768
        self.negatives = params.negatives
        self.init_classifiers(params, self.feature_layers * self.embed_dim)
        self.init_weights()
        self.bert = DistilBertModel.from_pretrained("distilbert-base-uncased", cache_dir = '/scratch/project_2001083/devaansh/hunggingface_extra_cache')
        # self.bert_drop = nn.Dropout(0.4)
    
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
                              nn.Linear(self.feature_layers * self.embed_dim, self.embed_dim),
                        )
        self.meta_clf = nn.Sequential(
                            nn.Dropout(0.3),
                            nn.Linear(self.embed_dim, num_meta_labels)
        )

        self.ext_hidden = nn.Sequential(
                              nn.Dropout(0.3),
                              nn.Linear(self.feature_layers * self.embed_dim, self.embed_dim),
                              nn.Dropout(0.4) 
                        )
        self.ext_avg_pool = nn.AdaptiveAvgPool1d(self.embed_dim)
        self.meta_avg_pool = nn.AdaptiveAvgPool1d(self.embed_dim)
        self.ext_classif_embed = nn.Embedding(self.num_labels+1, self.embed_dim, padding_idx=-1, sparse=params.sparse)

    def encode(self, x):
        x['output_hidden_states'] = True
        outs = self.bert(**x) # TODO: Try 1CLS in meta and 3CLS in ext
        outs = outs.hidden_states
        h_f = torch.cat([outs[-i][:, 0] for i in range(1, self.feature_layers+1)], dim=-1)
        h_m = self.meta_hidden(h_f) + self.meta_avg_pool(h_f)
        meta_logits = self.meta_clf(h_m)
        return meta_logits, h_f

    def forward(self, x, extreme_labels=None, group_labels=None, ep=None):
        self.is_training = extreme_labels is not None

        meta_logits, h_f = self.encode(x)

        if self.is_training:
            candidates, group_candidate_scores, labels = super().forward(x, extreme_labels, group_labels, meta_logits, ep)
        else:
            candidates, group_candidate_scores = super().forward(x, extreme_labels, group_labels, meta_logits, ep)
        
        h_c = self.ext_hidden(h_f) + self.ext_avg_pool(h_f)
        embed_weights = self.ext_classif_embed(candidates)
        
        if self.is_training:
            if self.negatives == 'pool':
                classif_logits = torch.matmul(h_c, embed_weights.T)
                _, shortlist = torch.topk(classif_logits, k=self.shortlist_size, sorted=False)
            else:
                torch.cuda.synchronize()
                classif_logits = torch.bmm(embed_weights, h_c.unsqueeze(-1)).squeeze(-1)
                torch.cuda.synchronize() 
                candidates_scores = torch.where(classif_logits == 0., -np.inf, classif_logits.double()).float()
                _, shortlist = torch.topk(candidates_scores, k=self.shortlist_size, sorted=False)

            # shortlist = torch.repeat_interleave(torch.arange(classif_logits.shape[1]).unsqueeze(0), classif_logits.shape[0], dim = 0)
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