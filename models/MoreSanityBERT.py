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

class MoreSanityBERT(nn.Module):
    def __init__(self, params, train_dataset):
        super(MoreSanityBERT, self).__init__()
        self.params = params
        self.stage = params.stage
        self.dataset = params.dataset
        self.num_labels = params.num_labels
        self.label_clusters = train_dataset.label_clusters
        self.meta_scale = params.meta_scale
        self.shortlist_size = params.shortlist_size
        self.train_topK = params.train_topK
        self.test_topK = params.test_topK
        self.anns = FaissMIPSIndex(torch.cuda.current_device())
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
        self.temp = nn.Parameter(torch.tensor(20.)) 
        self.init_classifiers(params, self.feature_layers * self.embed_dim)
        self.init_weights()

        #https://www.sbert.net/examples/applications/computing-embeddings/README.html
        # MODEL STUFF
        # self.bert = AutoModel.from_pretrained("bert-base-uncased")
        # self.bert = AutoModel.from_pretrained("Luyu/condenser")
        # self.bert = AutoModel.from_pretrained("Luyu/co-condenser-wiki")
        # self.bert = AutoModel.from_pretrained("Luyu/co-condenser-marco")
        self.bert = SentenceTransformer("msmarco-distilbert-base-v4")
        self.reattach_clf = params.reattach_clf

        BS = params.batch_size
        lr = params.lr
        no_decay = ['LayerNorm.weight']
        wd = 0.
        
        self.dense_grouped_params = [
            {'params': [p for n, p in [*self.bert.named_parameters()] if not any(nd in n for nd in no_decay)], 'weight_decay': wd, 'lr': lr},
            {'params': [p for n, p in [*self.bert.named_parameters()] if any(nd in n for nd in no_decay)], 'weight_decay': 0.0, 'lr': lr},
            # {'params': [*self.cnst_head[1].parameters()], 'weight_decay': wd/10, 'lr': lr*10},
        ]

        if self.stage == 1:
            self.dense_grouped_params += [
                {'params': [*self.hidden[1].parameters()] + [*self.meta_clf[1].parameters()], 'weight_decay': wd/10, 'lr': lr*10},
            ]
            self.sparse_grouped_params = [
                {'params': [*self.ext_classif_embed.parameters()], 'weight_decay': wd/10, 'lr': lr*10}
            ]
        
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
        # nn.init.xavier_uniform_(self.cnst_head[1].weight)
        # nn.init.zeros_(self.cnst_head[1].bias)

        if self.stage == 1:
            nn.init.zeros_(self.hidden[1].bias)
            nn.init.xavier_uniform_(self.hidden[1].weight)
            nn.init.zeros_(self.meta_clf[1].bias)
            nn.init.xavier_uniform_(self.meta_clf[1].weight)
            nn.init.xavier_uniform_(self.ext_classif_embed.weight[:-1])
            self.ext_classif_embed.weight[-1].data.fill_(0)
    
    def init_classifiers(self, params, feat_size):
        # drop_ext = {'WikiSeeAlsoTitles-350K': 0.5, 'AmazonTitles-670K': 0.5, 'AmazonTitles-3M': 0.4, 'WikiTitles-500K': 0.4}
        # if self.dataset == 'AmazonTitles-3M':
        #     self.hidden_dims = self.embed_dim
        #     self.meta_avg_pool = nn.AdaptiveAvgPool1d(self.embed_dim)
        
        num_meta_labels = self.label_clusters.shape[0] if self.label_clusters is not None else self.num_labels
        print(f'Number of Meta-labels: {num_meta_labels}; train_topk: {self.train_topK}; test_topk: {self.test_topK}; shortlist_size: {self.shortlist_size} meta-epochs: {self.meta_epoch}')
        
        # self.cnst_head = nn.Sequential(nn.Dropout(0.25),
        #                                 nn.Linear(self.embed_dim, self.contrastive_dims)) #, bias=False))
        
        # self.pool = nn.Sequential(nn.Dropout(0.5), nn.AdaptiveAvgPool1d(self.contrastive_dims))
        
        self.doc_drop = nn.Dropout(0.3)

        if self.stage == 1: # TODO: Change this to 1

            self.hidden = nn.Sequential(nn.Dropout(0.3), nn.Linear(self.embed_dim, self.hidden_dims))
            self.meta_clf = nn.Sequential(nn.Dropout(0.3), nn.Linear(self.hidden_dims, num_meta_labels))
            
            self.ext_drop = nn.Dropout(0.3)
            self.ext_classif_embed = nn.Embedding(self.num_labels+1, self.hidden_dims, padding_idx=-1, sparse=params.sparse)

            self.ext_classif_embed.weight[-1].data.fill_(0)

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


    def get_embeddings(self, x, doc_drop=False):
        mean_emb = self.bert({'input_ids': x['input_ids'], 'attention_mask': x['attention_mask']})['sentence_embedding']
        
        #MEAN POOLING
        # token_emb = self.bert(x['input_ids'], x['attention_mask'])['last_hidden_state']
        # div = torch.sum(x['attention_mask'], dim=-1)
        # mean_emb = torch.sum(token_emb*x['attention_mask'].unsqueeze(-1), dim=1) / div.unsqueeze(1)
        
        # mean_emb = token_emb[:, 0, :] #CLS
    
        if doc_drop:
            cnst_emb = F.normalize(self.doc_drop(mean_emb))
            hid_emb = mean_emb.detach().clone()
            return cnst_emb, hid_emb
        else:
            cnst_emb = F.normalize(mean_emb)
            return cnst_emb, None

    #-----------------------------------------
        # cnst_emb = self.cnst_head(mean_emb)
    #-----------------------------------------
        # cnst_emb = self.cnst_head(mean_emb) + self.pool(mean_emb)
    
        # if do_drop:
        #     cnst_emb = self.doc_drop(cnst_emb)
    #-----------------------------------------
        # if do_drop:
        #     cnst_emb = cnst_emb + self.pool(self.doc_drop(mean_emb))
        # else:
        #     cnst_emb = cnst_emb + self.pool(mean_emb)
    #-----------------------------------------

        # cnst_emb = F.normalize(cnst_emb)
        
        # return cnst_emb, None

    def get_cluster_embeddings(self, lbl_loader):
        embeddings = torch.zeros((len(lbl_loader.dataset), self.contrastive_dims)).float().cuda()
        self.bert.eval()
        with torch.no_grad():
            for batch in tqdm(lbl_loader):
                x = {k: v.cuda() for k, v in batch['x'].items()}
                output, _ = self.get_embeddings(x)
                embeddings[batch["indices"]] = output.detach()
        self.bert.train()
        return embeddings

    def compute_supcon_loss(self, cos_sim, target):
        exp_sim = F.log_softmax(cos_sim, dim=1) 
        soft_logits = (target * exp_sim).sum(dim=1) 
        loss = - (soft_logits/target.sum(dim=1)).mean()
        return loss

    def forward(self, docs, lbls = None, clf = None, target = None, epoch = None, negs = 'top-k', inference = 'meta', k = 1000):
        self.is_training = clf is not None

        doc_embs, doc_hid_embs = self.get_embeddings(docs, True)
        
        if self.is_training and self.cnt_scale != 0:
            lf, df = torch.mean(torch.sum(target, axis=1)), lbls['input_ids'].shape[0]
            pos_labs = target.sum(0).nonzero().squeeze()
                        
            lbl_embs, lbl_hid_embs = self.get_embeddings(lbls)

            cos_sim = (doc_embs @ lbl_embs.T)*self.temp
            
            #-----------DENOISING-----------#
            # neg_sim = (1-target)*cos_sim
            # mask = torch.where(neg_sim >= 0.8, -1e12, 0)

            # # pos_sim = torch.topk(target_lab*cos_sim_lab, k=1)[0]            
            # # neg_sim = torch.where(neg_sim >= pos_sim, neg_sim, 0.)
            
            # # ranked_neg = torch.topk(neg_sim, 4)[0][:, -1].unsqueeze(1)
            # # mask = torch.where((neg_sim - ranked_neg) > 0, -1e12, 0)
            
            # cos_sim = (cos_sim + mask)*self.temp
            # # cos_sim[:, pos_labs] = cos_sim[:, pos_labs] + mask.T
            #-----------DENOISING-----------#
            
            # cos_sim = cos_sim * self.temp
            
            loss_doc = self.compute_supcon_loss(cos_sim, target)
            loss_lbl = self.compute_supcon_loss(cos_sim.T[pos_labs], target.T[pos_labs])

            loss_cnst = (loss_doc + loss_lbl)/2
        else:
            loss_cnst = torch.tensor([0.]).cuda()

        if self.stage == 1:
            # if epoch <= self.reattach_clf:
            #     doc_hid_emb = doc_hid_emb.detach()
            
            doc_clf_emb = self.hidden(doc_hid_embs)

            if self.is_training or (not self.is_training and inference == 'meta'): # Ya toh train kar rahe ho, ya inference mein meta use horaha hain
                meta_logits = self.meta_clf(doc_clf_emb)
                candidates, group_candidates_scores = self.get_candidates(meta_logits, meta_gd = clf['meta_lbls'] if self.is_training else None)
            else:
                candidates, group_candidates_scores = self.anns.search(doc_embs.float(), k)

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
                meta_logits = meta_logits.sigmoid()
        else:
            if self.is_training:
                candidates, candidates_scores = None, None
            else:
                candidates, candidates_scores = self.anns.search(doc_embs.float(), k)
            loss_classif = torch.tensor([0.]).cuda()
            meta_logits, group_candidates_scores = None, 0
        
        if self.is_training:
            return loss_classif, loss_cnst, candidates_scores, meta_logits, candidates, (lf, df)
        else:
            return candidates, candidates_scores
