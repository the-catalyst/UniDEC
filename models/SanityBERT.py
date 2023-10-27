import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pdb
from tqdm import tqdm
from SimpleSelfAttention import SimpleSelfAttention
from torch.nn.utils import spectral_norm, rnn
from xclib.utils.graph import normalize_graph
import scipy.sparse as sp
from transformers import DistilBertModel, AutoModel
from negative_mining import *
from InceptionPlus_shortlist_new import InceptionPlus
from anns import FaissMIPSIndex
from sentence_transformers import SentenceTransformer

class SanityBERT(nn.Module):
    def __init__(self, params, train_dataset):
        super(SanityBERT, self).__init__()
        self.params = params
        self.stage = params.stage
        self.dataset = params.dataset
        self.num_labels = params.num_labels
        self.label_clusters = train_dataset.label_clusters
        self.meta_scale = params.meta_scale
        self.shortlist_size = params.shortlist_size
        self.train_topK = params.train_topK
        self.test_topK = params.test_topK
        self.anns = FaissMIPSIndex(top_k = 1000)
        self.batch_on_labels = params.batch_on_labels
        self.cnt_scale = params.cnt_scale

        self._init_label_clusters()

        self.meta_epoch = params.meta_epoch
        self.hidden_dims = params.hidden_dims
        self.contrastive_dims = params.contrastive_dims
        self.loss_fn = nn.BCEWithLogitsLoss()
        self.feature_layers = 1
        self.embed_dim = 768
        self.contrastive_loss = nn.CrossEntropyLoss()
        self.temp = nn.Parameter(torch.tensor([0.05]))
        # self.temp = 0.05
        self.init_classifiers(params, self.feature_layers * self.embed_dim)
        self.init_weights()

        #https://www.sbert.net/examples/applications/computing-embeddings/README.html
        # MODEL STUFF
        # self.bert = DistilBertModel.from_pretrained("distilbert-base-uncased")
        # self.bert = SentenceTransformer('msmarco-distilbert-base-v4')
        self.bert = AutoModel.from_pretrained("sentence-transformers/msmarco-distilbert-base-v4")
        # self.bert.embeddings.word_embeddings.weight.data[0].fill_(0.)
        self.reattach_clf = params.reattach_clf

        BS = params.batch_size
        lr = params.lr
        no_decay = ['LayerNorm.weight']
        wd = 0.05
        self.dense_grouped_params = [
            {'params': [p for n, p in [*self.bert.named_parameters()] if not any(nd in n for nd in no_decay)], 'weight_decay': wd, 'lr': lr},
            {'params': [p for n, p in [*self.bert.named_parameters()] if any(nd in n for nd in no_decay)], 'weight_decay': 0.0, 'lr': lr},
            # {'params': [*self.hidden_cnst[1].parameters()], 'weight_decay': wd/10, 'lr': lr*10},
            {'params': [self.temp] + [*self.hidden_cnst[1].parameters()], 'weight_decay': wd/10, 'lr': lr*10},
        ]
        if self.stage == 1:
            self.dense_grouped_params += [
                {'params': [*self.hidden_clf[1].parameters(), *self.meta_clf[1].parameters()], 'weight_decay': wd/10, 'lr': lr*20},
            ]
            self.sparse_grouped_params = [
                {'params': [*self.ext_classif_embed.parameters()], 'weight_decay': wd/10, 'lr': lr*20}
            ]
        # self.target = torch.zeros(BS, 2*BS)
        # self.target[torch.arange(BS).repeat_interleave(2), torch.arange(2*BS)] = torch.ones(2*BS)
        # self.target = self.target.to('cuda:0')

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
            if isinstance(m, nn.Sequential):
                nn.init.xavier_uniform_(m[1].weight)
                nn.init.zeros_(m[1].bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

        if self.stage == 1:
            nn.init.xavier_uniform_(self.ext_classif_embed.weight[:-1])
            self.ext_classif_embed.weight[-1].data.fill_(0)
    
    def init_classifiers(self, params, feat_size):
        # drop_ext = {'WikiSeeAlsoTitles-350K': 0.5, 'AmazonTitles-670K': 0.5, 'AmazonTitles-3M': 0.4, 'WikiTitles-500K': 0.4}
        # if self.dataset == 'AmazonTitles-3M':
        #     self.hidden_dims = self.embed_dim
        #     self.meta_avg_pool = nn.AdaptiveAvgPool1d(self.embed_dim)
        
        num_meta_labels = self.label_clusters.shape[0] if self.label_clusters is not None else self.num_labels
        print(f'Number of Meta-labels: {num_meta_labels}; train_topk: {self.train_topK}; test_topk: {self.test_topK}; shortlist_size: {self.shortlist_size} meta-epochs: {self.meta_epoch}')

        self.hidden_cnst = nn.Sequential(
                              nn.Dropout(0.1),
                              nn.Linear(self.embed_dim, self.contrastive_dims),
                              nn.Tanh()
                        )
        if self.stage == 1: # TODO: Bring this back
            self.hidden_clf = nn.Sequential(
                                nn.Dropout(0.2),
                                nn.Linear(self.embed_dim, self.hidden_dims)
                            )

            
            self.avg_pool_clf = nn.AdaptiveAvgPool1d(self.hidden_dims)
            # self.avg_pool_cnst = nn.AdaptiveAvgPool1d(self.hidden_dims)
            
            self.meta_clf = nn.Sequential(
                                nn.Dropout(0.3),
                                nn.Linear(self.hidden_dims, num_meta_labels)
                            )
            
            self.ext_drop = nn.Dropout(0.4)
            self.ext_classif_embed = nn.Embedding(self.num_labels+1, self.hidden_dims, padding_idx=-1, sparse=params.sparse)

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
    
    def get_norm_embeddings(self, x):
        output = self.bert(**x)
        token_emb = output['last_hidden_state']

        # cls_emb = token_emb..clone().detach()
        # cls_emb = token_emb[:, 0]

        div = torch.sum(x['attention_mask'], dim=-1)
        mean_emb = torch.sum(token_emb*x['attention_mask'].unsqueeze(-1), dim=1) / div.unsqueeze(1)

        det_mean_emb = mean_emb.clone().detach()

        mean_emb = self.hidden_cnst(mean_emb)
        norm_mean_emb = F.normalize(mean_emb)
        
        return norm_mean_emb, det_mean_emb

    def get_cluster_embeddings(self, lbl_loader):
        embeddings = torch.zeros((len(lbl_loader.dataset), self.contrastive_dims)).float().cuda()
        self.bert.eval()
        with torch.no_grad():
            for batch in tqdm(lbl_loader):
                x = {k: v.cuda() for k, v in batch['x'].items()}
                output, _ = self.get_norm_embeddings(x)
                embeddings[batch["indices"]] = output
            
        self.bert.train()
        return embeddings

    def forward(self, docs, lbls = None, clf = None, target = None, epoch = None, negs = 'top-k', inference = 'meta'):
        self.is_training = clf is not None
        breakpoint()
        doc_embs, doc_cls_emb = self.get_norm_embeddings(docs)
        
        lf, df = 1, 1
        if self.is_training and self.cnt_scale != 0:
            lbl_embs, lbl_cls_emb = self.get_norm_embeddings(lbls)
            
            # lf, df = torch.mean(torch.sum(target, axis=1)), 1.
            cos_sim = (doc_embs @ lbl_embs.T)/self.temp
            
            exp_sim = F.log_softmax(cos_sim, dim=1)
            soft_logits = (target * exp_sim).sum(dim=1)
            loss_cnst = - (soft_logits/target.sum(dim=1)).mean()
        else:
            loss_cnst = torch.tensor([0.]).cuda()

        if self.stage == 1:
            # if self.is_training and epoch <= self.reattach_clf:
            #     doc_cls_emb = doc_cls_emb.clone().detach()
            doc_clf_emb = self.avg_pool_clf(doc_cls_emb) + self.hidden_clf(doc_cls_emb)
            
            if self.is_training or (not self.is_training and inference == 'meta'): # Ya toh train kar rahe ho, ya inference mein meta use horaha hain
                meta_logits = self.meta_clf(doc_clf_emb)
                candidates, group_candidates_scores = self.get_candidates(meta_logits, meta_gd = clf['meta_lbls'] if self.is_training else None)
            else:
                candidates, group_candidates_scores = self.anns.search(doc_embs)

            if negs == 'pool':
                candidates = torch.unique(candidates)[:-1]

            label_binarized, new_cands, new_group_cands = [], [], []

            for i in range(docs['input_ids'].shape[0]):
                if negs == 'top-k':
                    idxs = torch.where(candidates[i] != self.num_labels)[0]
                    new_cands.append(candidates[i][idxs])
                    new_group_cands.append(group_candidates_scores[i][idxs])
                if self.is_training:
                    ext = clf['lbls'][i].cuda()
                    if negs == 'top-k':
                        lab_bin = (new_cands[-1][..., None] == ext).any(-1).float()
                    else:
                        lab_bin = (candidates[..., None] == ext).any(-1).float()
                    label_binarized.append(lab_bin)
    
            if self.is_training:
                if negs == 'pool':
                    labels = torch.stack(label_binarized)
                else:
                    labels = rnn.pad_sequence(label_binarized, True, 0).cuda()
            
            if negs == 'top-k':
                candidates = rnn.pad_sequence(new_cands, True, self.num_labels)
                group_candidates_scores = rnn.pad_sequence(new_group_cands, True, 0.)

            embed_weights = self.ext_classif_embed(candidates)
            
            if negs == 'top-k':
                classif_logits = torch.bmm(embed_weights, self.ext_drop(doc_clf_emb.unsqueeze(-1))).squeeze(-1)
            else:
                classif_logits = torch.matmul(self.ext_drop(doc_clf_emb), embed_weights.T)
                _, shortlist = torch.topk(classif_logits, k=self.shortlist_size, sorted=False)
                shortlist = (torch.arange(classif_logits.shape[0]).view(-1,1).cuda(), shortlist)
                masked_scores = torch.zeros_like(classif_logits)
                masked_scores[shortlist] = classif_logits[shortlist]
                gt_labels = labels.nonzero(as_tuple=True)
                masked_scores[gt_labels] = classif_logits[gt_labels]
                classif_logits = masked_scores
            
            candidates_scores = torch.where(classif_logits == 0., -np.inf, classif_logits.double()).float().sigmoid()

            if self.is_training:
                loss_ext = self.loss_fn(classif_logits, labels)
                loss_meta = self.meta_scale*self.loss_fn(meta_logits, clf['meta_lbls'])
                loss_classif = loss_ext + loss_meta
                meta_logits = meta_logits.sigmoid() # Is this inplace??
        else:
            if self.is_training:
                candidates, candidates_scores = None, None
            else:
                candidates, candidates_scores = self.anns.search(doc_embs)
            loss_classif = torch.tensor([0.]).cuda()
            meta_logits, group_candidates_scores = None, 0
            
        if self.is_training:
            return loss_classif, loss_cnst, candidates_scores, meta_logits, candidates, (lf, df)
        else:
            return candidates, candidates_scores, candidates_scores * group_candidates_scores
