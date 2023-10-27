import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Union, Tuple
from torch.nn.utils import spectral_norm, rnn
from xclib.utils.graph import normalize_graph
import scipy.sparse as sp
from SimpleSelfAttention import SimpleSelfAttention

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

class SqueezeExcitation(nn.Module):
    def __init__(self, input_channels, squeeze_channels):
        super().__init__()
        
        self.avgpool = torch.nn.AdaptiveAvgPool1d(1)
        self.transform = nn.Sequential(
                    nn.Linear(input_channels, squeeze_channels),
                    nn.GELU(),
                    nn.Linear(squeeze_channels, input_channels),
                    nn.Sigmoid()
        )

    def forward(self, input):
        scale = self.avgpool(input).squeeze(-1)
        scale = self.transform(scale)[..., None]
        trans_input = scale * input
        return trans_input

class SqeIncXML(nn.Module):
    def __init__(self, params, embedding_weights, train_dataset):
        super(SqeIncXML, self).__init__()

        self.params = params
        self.candidates_topk = params.topK
        self.dataset = params.dataset
        self.num_labels = params.num_labels
        self.label_clusters = train_dataset.label_clusters
        self.meta_scale = params.meta_scale
        # self.label_graph = train_dataset.label_graph

        self._init_label_clusters()
        # self._sparse_matrix(params)

        conv_stride = 4
        emb_dim = embedding_weights.shape[1]
        hidden_dims = params.hidden_dims
        sequence_length = params.sequence_length
        nc = params.num_filters
        
        self.filter_sizes = params.filter_sizes
        self.lookup = nn.Embedding.from_pretrained(
            torch.from_numpy(embedding_weights), freeze=False, padding_idx=0, sparse = params.sparse
        )
        self.loss_fn = nn.BCEWithLogitsLoss() 
        self.conv_layers = nn.ModuleList()
        self.meta_epoch = params.meta_epoch

        drop_meta = {'WikiSeeAlsoTitles-350K': 0.5, 'AmazonTitles-670K': 0.3, 'AmazonTitles-3M': 0.3, 'WikiTitles-500K': 0.4}
        drop_ext = {'WikiSeeAlsoTitles-350K': 0.5, 'AmazonTitles-670K': 0.5, 'AmazonTitles-3M': 0.4, 'WikiTitles-500K': 0.4}

        self.proj_layer = nn.Sequential(
                                nn.Conv1d(sequence_length, nc, 1, stride=1),
                                nn.GELU(),
                                nn.BatchNorm1d(nc)
        )

        self.conv_layers = nn.ModuleList()
        for f in params.filter_sizes:
            conv_n = nn.Conv1d(nc, nc, f, padding=2*(f//4 - 1), stride=4, padding_mode='circular')
            self.conv_layers.append(conv_n)

        # self.conv_layer1 = CondEmbedConv()

        self.avg_pool = nn.AdaptiveAvgPool1d(emb_dim//4)
        self.alpha = nn.Parameter(torch.tensor([0.]))
        self.beta = nn.Parameter(torch.tensor([0.]))
        
        # self.SQE = SqueezeExcitation(3*nc, nc)
        
        # self.post_conv_layer1 = nn.Sequential(
        #                         nn.GELU(),
        #                         nn.BatchNorm1d(nc),
        #                         nn.Dropout(0.25)
        # )

        self.post_conv_layer1 = nn.Sequential(
                                nn.GELU(),
                                nn.BatchNorm1d(3*nc),
                                # SqueezeExcitation(3*nc, nc),
                                nn.Dropout(0.25),
                                nn.Conv1d(3*nc, nc, 1),
                                nn.GELU(),
                                nn.BatchNorm1d(nc)
        )
        self.post_drop = nn.Dropout(0.25)

        self.conv_layer2 = nn.Sequential(
                                nn.Conv1d(nc, nc, 16, stride=conv_stride),
                                nn.GELU(),
                                nn.BatchNorm1d(nc)
        )

        self.meta_hidden = nn.Sequential(
                           nn.Dropout(0.25),
                           spectral_norm(nn.Linear(hidden_dims, hidden_dims)),
                           nn.GELU()
        )

        self.ext_hidden = nn.Sequential(
                           nn.Dropout(0.25),
                           spectral_norm(nn.Linear(hidden_dims, hidden_dims)),
                           nn.GELU()
        )
        self.ext_drop = nn.Dropout(drop_ext[self.dataset])

        num_meta_labels = self.label_clusters.shape[0] if self.label_clusters is not None else self.num_labels
        print(f'Number of Meta-labels: {num_meta_labels}; top_k: {self.candidates_topk}; meta-epochs: {self.meta_epoch}')

        self.meta_classifiers = nn.Sequential(
                            nn.Dropout(drop_meta[self.dataset]),
                            nn.Linear(hidden_dims, num_meta_labels)
        )
        
        self.ext_classif_embed = nn.Embedding(self.num_labels+1, hidden_dims, padding_idx=self.num_labels, sparse = params.sparse)

        self.init_weights()

        self.attn = SelfAttentionModule(params.sequence_length, emb_dim, drop = 0.25)

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

        nn.init.xavier_uniform_(self.ext_classif_embed.weight[:-1])
        self.ext_classif_embed.weight[-1].data.fill_(0)

    def _init_label_clusters(self):
        max_labels = max([len(g) for g in self.label_clusters])
        num_clusters = len(self.label_clusters)
        for i in range(num_clusters):
            if len(self.label_clusters[i]) < max_labels:
                self.label_clusters[i] = np.pad(self.label_clusters[i], 
                                                (0, max_labels-len(self.label_clusters[i])), 
                                                constant_values=self.num_labels)
        self.label_clusters = torch.LongTensor(np.array(self.label_clusters)).cuda()

    def get_candidates(self, group_logits, group_gd=None):
        group_logits = torch.sigmoid(group_logits.detach())
        TF_logits = group_logits.clone()
        if group_gd is not None:
            TF_logits += group_gd
        scores, indices = torch.topk(TF_logits, k=self.candidates_topk)
        if self.is_training:
            scores = group_logits[torch.arange(group_logits.shape[0]).view(-1,1).cuda(), indices]
        candidates = self.label_clusters[indices] 
        candidates_scores = torch.ones_like(candidates) * scores[...,None] 
        
        return candidates.flatten(1), candidates_scores.flatten(1)
        
    def forward(self, 
            x: torch.Tensor, 
            ext_labels: Union[Tuple[torch.LongTensor, ...], None] = None,
            meta_labels: Union[torch.FloatTensor, None] = None, 
            ep: int = 1):
        
        self.is_training = ext_labels is not None

        h_sa = self.attn(self.lookup(x))
        h_p = self.proj_layer(h_sa)

        inc_maps = []
        for conv in self.conv_layers:
            inc_maps.append(conv(h_p))
        h_inc = torch.cat(inc_maps, dim=1)

        # h_sqe = self.SQE(h_inc)
        # h_sqe = torch.sum(h_sqe.view(x.shape[0], 3, x.shape[1], -1), dim=1)
        # h_inc = self.alpha.sigmoid()*h_sqe + self.beta.sigmoid()*self.avg_pool(h_p)

        h1 = self.post_conv_layer1(h_inc)

        h1 = self.post_drop(self.alpha.sigmoid()*h1 + self.beta.sigmoid()*self.avg_pool(h_p)) #added

        h2 = self.conv_layer2(h1)
        h_f = torch.flatten(h2, 1)

        h_m = self.meta_hidden(h_f)
        meta_logits = self.meta_classifiers(h_m + h_f)

        if self.label_clusters is None:
            classif_logits = meta_logits
            if self.is_training:
                loss = self.loss_fn(classif_logits, ext_labels)
                return classif_logits, loss
            else:
                return classif_logits

        candidates, candidates_group_scores = self.get_candidates(meta_logits, group_gd=meta_labels)

        new_labels, new_cands, new_group_cands = [], [], []
        for i in range(x.shape[0]):
            indx = torch.where(candidates[i] != self.num_labels)[0]
            new_cands.append(candidates[i][indx])
            new_group_cands.append(candidates_group_scores[i][indx])
            
            if self.is_training: 
                ext = ext_labels[i].cuda()
                lab_match = (new_cands[-1][..., None] == ext)
                new_lab = lab_match.any(-1).float()
                new_labels.append(new_lab)
        
        if self.is_training:
            labels = rnn.pad_sequence(new_labels, True, 0).cuda()
        candidates = rnn.pad_sequence(new_cands, True, self.num_labels)
        candidates_group_scores = rnn.pad_sequence(new_group_cands, True, 0.)

        if self.is_training and ep <= self.meta_epoch:
            h_f = h_f.detach()
        
        h_e = self.ext_hidden(h_f)
        h_e = self.ext_drop(h_e + h_f).unsqueeze(-1)

        embed_weights = self.ext_classif_embed(candidates)
        classif_logits = torch.bmm(embed_weights, h_e).squeeze(-1)
        
        candidates_scores = torch.where(classif_logits == 0., -np.inf, classif_logits.double()).float().sigmoid()
        
        if self.is_training:
            loss = self.loss_fn(classif_logits, labels) + self.meta_scale*self.loss_fn(meta_logits, meta_labels)
            return loss, candidates_scores, meta_logits.sigmoid(), candidates
        else:
            return candidates, candidates_scores, candidates_scores * candidates_group_scores