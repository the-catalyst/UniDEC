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

class _Loss(nn.Module):
    def __init__(self, size_average=None, reduce=True,
                 reduction='mean'):
        super(_Loss, self).__init__()
        self.reduce = reduce
        if size_average is not None or reduce is not None:
            self.reduction = torch.nn._reduction.legacy_get_string(
                size_average, reduce)
        else:
            self.reduction = reduction

    def _reduce(self, loss):
        if not self.reduce:
            return loss
        elif self.reduction == 'mean':
            return loss.mean()
        else:
            return loss.sum()


class TripletMarginLossOpt(_Loss):
    def __init__(self, margin=1.0, eps=1.0e-6, reduction='mean', size_average=None, reduce=None):
        super(TripletMarginLossOpt, self).__init__(size_average, reduce, reduction)
        self._eps = eps
        self.margin = margin
        self._reduction = reduction

    def forward(self, sim_p, sim_n):
        loss = torch.max(torch.zeros_like(sim_p), sim_n - sim_p + self.margin)

        if (self._reduction == "mean"):
            reduced_loss = loss.mean()
        else:
            reduced_loss = loss.sum()

        return reduced_loss

class NormLinear(nn.Module):
    def __init__(self, in_feat, out_feat, drop=0.2):
        super(NormLinear, self).__init__()
        self.dropout = nn.Dropout(drop)
        self.W = nn.Parameter(torch.rand(out_feat, in_feat))
        nn.init.xavier_uniform_(self.W)
    
    def forward(self, inputs):
        x, W = self.dropout(inputs), F.normalize(self.W, dim = 0)
        return F.linear(x, W)

class BERTEncoderOrg(nn.Module):
    def __init__(self, params, train_dataset):
        super(BERTEncoderOrg, self).__init__()
        self.params = params
        self.dataset = params.dataset
        self.num_labels = params.num_labels
        self.label_clusters = train_dataset.label_clusters
        self.meta_scale = params.meta_scale
        self.shortlist_size = params.shortlist_size
        self.train_topK = params.train_topK
        self.test_topK = params.test_topK
        self.anns = FaissMIPSIndex(top_k = params.test_topK)
        self.batch_on_labels = params.batch_on_labels

        self._init_label_clusters()

        self.meta_epoch = params.meta_epoch
        self.hidden_dims = params.hidden_dims
        self.loss_fn = nn.BCEWithLogitsLoss()
        self.feature_layers = 1
        self.embed_dim = 768
        # self.contrastive_loss = TripletMarginLossOpt(margin=params.margin)
        self.contrastive_loss = nn.CrossEntropyLoss()
        self.init_classifiers(params, self.feature_layers * self.embed_dim)
        self.init_weights()

        #https://www.sbert.net/examples/applications/computing-embeddings/README.html
        # MODEL STUFF
        # self.bert = DistilBertModel.from_pretrained("distilbert-base-uncased")
        # self.bert = SentenceTransformer('msmarco-distilbert-base-v4')
        self.bert = AutoModel.from_pretrained("sentence-transformers/msmarco-distilbert-base-v4")
        self.bert.embeddings.word_embeddings.weight.data[0].fill_(0.)
        self.ext_avg_pool = nn.AdaptiveAvgPool1d(self.hidden_dims)
        self.reattach_clf = params.reattach_clf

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
            elif isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

        nn.init.xavier_uniform_(self.ext_classif_embed.weight[:-1])
        self.ext_classif_embed.weight[-1].data.fill_(0)
    
    def init_classifiers(self, params, feat_size):
        # drop_ext = {'WikiSeeAlsoTitles-350K': 0.5, 'AmazonTitles-670K': 0.5, 'AmazonTitles-3M': 0.4, 'WikiTitles-500K': 0.4}
        # if self.dataset == 'AmazonTitles-3M':
        #     self.hidden_dims = self.embed_dim
        #     self.meta_avg_pool = nn.AdaptiveAvgPool1d(self.embed_dim)
        #     self.ext_avg_pool = nn.AdaptiveAvgPool1d(self.embed_dim)
        
        num_meta_labels = self.label_clusters.shape[0] if self.label_clusters is not None else self.num_labels
        print(f'Number of Meta-labels: {num_meta_labels}; train_topk: {self.train_topK}; test_topk: {self.test_topK}; shortlist_size: {self.shortlist_size} meta-epochs: {self.meta_epoch}')

        self.hidden_clf = nn.Sequential(
                              nn.Dropout(0.2),
                              nn.Linear(self.embed_dim, self.hidden_dims)
                        )

        self.hidden_cnst = nn.Sequential(
                              nn.Linear(self.embed_dim, self.hidden_dims),
                              nn.Tanh()
                        )
        
        self.avg_pool_clf = nn.AdaptiveAvgPool1d(self.hidden_dims)
        # self.avg_pool_cnst = nn.AdaptiveAvgPool1d(self.hidden_dims)
        
        self.meta_clf = nn.Sequential(
                            nn.Dropout(0.3),
                            nn.Linear(self.hidden_dims, num_meta_labels)
                        )
        
        # NormLinear(self.embed_dim, num_meta_labels)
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
        
        div = torch.sum(x['attention_mask'], dim=-1)
        mean_emb = torch.sum(token_emb*x['attention_mask'].unsqueeze(-1), dim=1) / div.unsqueeze(1)
        mean_emb = self.hidden_cnst(mean_emb)
        mean_emb = F.normalize(mean_emb)

        return mean_emb, token_emb[:, 0]

    def get_cluster_embeddings(self, lbl_loader):
        embeddings = torch.zeros((len(lbl_loader.dataset), self.hidden_dims)).float().cuda()
        self.bert.eval()
        with torch.no_grad():
            for batch in tqdm(lbl_loader):
                x = {k: v.cuda() for k, v in batch['x'].items()}
                output, _ = self.get_norm_embeddings(x)
                embeddings[batch["indices"]] = output
            
        self.bert.train()
        return embeddings

    def forward(self, docs, lbls = None, clf = None, batch_indices = None, epoch = None, negatives = 'top-k', inference = 'meta'):
        self.is_training = clf is not None
        doc_embs, doc_cls_emb = self.get_norm_embeddings(docs)
        if self.is_training:
            lbl_embs, lbl_cls_emb = self.get_norm_embeddings(lbls)
            
            if self.batch_on_labels:
                cos_sim = lbl_embs @ doc_embs.T
            else:
                cos_sim = doc_embs @ lbl_embs.T
            
            sel_yy = nn.arange(lbl_embs.shape[0])

            # sel_yy = batch_indices['batch_selection']
            # lf = torch.sum(sel_yy, dim = 1).mean().item()
            # df = torch.sum(sel_yy, dim = 0).mean().item()

            # sel_yy = sel_yy[:, batch_indices['inverse_index']]

            # cos_sim = cos_sim[:, batch_indices['inverse_index']] # Bring back the indices to their original and choose the diagonal element as the single positive
            # pos_sim = cos_sim.diagonal()
            # neg_sim = cos_sim * (1 - sel_yy).cuda()

            # neg_sim_lbl, _ = torch.topk(neg_sim, sorted=False, dim=1, k=1)
            # neg_sim_doc, _ = torch.topk(neg_sim, sorted=False, dim=0, k=1)

            # loss_lbl = self.contrastive_loss(pos_sim, neg_sim_lbl.squeeze())
            # loss_doc = self.contrastive_loss(pos_sim, neg_sim_doc.squeeze())

            # loss_cnst = loss_lbl + loss_doc
        
        # loss_cnst = torch.zeros([1])
        # lf, df = 1, 1

        if self.is_training and epoch <= self.reattach_clf:
            doc_cls_emb = doc_cls_emb.detach()
        
        doc_clf_emb = self.avg_pool_clf(doc_cls_emb) + self.hidden_clf(doc_cls_emb)
        if self.is_training or (not self.is_training and inference == 'meta'): # Ya toh train kar rahe ho, ya inference mein meta use horaha hain
            meta_logits = self.meta_clf(doc_clf_emb)
            candidates, group_candidates_scores = self.get_candidates(meta_logits, meta_gd = clf['meta_lbls'] if self.is_training else None)
        else:
            candidates, group_candidates_scores = self.anns.search(doc_embs)
        
        if negatives == 'pool':
            candidates = torch.unique(candidates)[:-1]

        label_binarized, new_cands, new_group_cands = [], [], []

        for i in range(docs['input_ids'].shape[0]):
            if negatives == 'top-k':
                idxs = torch.where(candidates[i] != self.num_labels)[0]
                new_cands.append(candidates[i][idxs])
                new_group_cands.append(group_candidates_scores[i][idxs])
            if self.is_training:
                ext = clf['lbls'][i].cuda()
                if negatives == 'top-k':
                    lab_bin = (new_cands[-1][..., None] == ext).any(-1).float()
                else:
                    lab_bin = (candidates[..., None] == ext).any(-1).float()
                label_binarized.append(lab_bin)
    
        if self.is_training:
            if negatives == 'pool':
                labels = torch.stack(label_binarized)
            else:
                labels = rnn.pad_sequence(label_binarized, True, 0).cuda()
        
        if negatives == 'top-k':
            candidates = rnn.pad_sequence(new_cands, True, self.num_labels)
            group_candidates_scores = rnn.pad_sequence(new_group_cands, True, 0.)
        
        embed_weights = self.ext_classif_embed(candidates)
        if negatives == 'top-k':
            classif_logits = torch.bmm(embed_weights, self.ext_drop(doc_clf_emb.unsqueeze(-1))).squeeze(-1)
        else:
            classif_logits = torch.matmul(self.ext_drop(doc_clf_emb), embed_weights.T)
            _, shortlist = torch.topk(classif_logits, k=self.shortlist_size, sorted=False)
            shortlist = (torch.arange(classif_logits.shape[0]).view(-1,1).cuda(), shortlist)
            loss_scores = torch.zeros_like(classif_logits)
            loss_scores[shortlist] = classif_logits[shortlist]
            gt_labels = labels.nonzero(as_tuple=True)
            loss_scores[gt_labels] = classif_logits[gt_labels]
            classif_logits = loss_scores
        candidates_scores = torch.where(classif_logits == 0., -np.inf, classif_logits.double()).float().sigmoid()
        
        if self.is_training:
            loss_ext = self.loss_fn(classif_logits, labels)
            loss_meta = self.meta_scale*self.loss_fn(meta_logits, clf['meta_lbls'])
            loss_classif = loss_ext + loss_meta
            return loss_classif, loss_cnst, candidates_scores, meta_logits.sigmoid(), candidates, (lf, df)
        else:
            return candidates, candidates_scores, candidates_scores * group_candidates_scores
