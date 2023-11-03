import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pdb
from tqdm import tqdm
import scipy.sparse as sp
from transformers import DistilBertModel, AutoModel
from anns import FaissMIPSIndex
from sentence_transformers import SentenceTransformer

class SupConXML(nn.Module):
    def __init__(self, params, train_dataset):
        super(SupConXML, self).__init__()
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

        self.meta_epoch = params.meta_epoch
        self.hidden_dims = params.hidden_dims
        self.contrastive_dims = params.contrastive_dims
        self.loss_fn = nn.BCEWithLogitsLoss()
        self.feature_layers = 1
        self.embed_dim = 768
        self.temp = nn.Parameter(torch.tensor(20.)) 
        self.init_classifiers(params.sparse)
        self.init_weights()

        #https://www.sbert.net/examples/applications/computing-embeddings/README.html
        # MODEL STUFF
        # self.bert = AutoModel.from_pretrained("bert-base-uncased")
        # self.bert = AutoModel.from_pretrained("Luyu/condenser")
        # self.bert = AutoModel.from_pretrained("Luyu/co-condenser-wiki")
        # self.bert = AutoModel.from_pretrained("Luyu/co-condenser-marco")
        self.bert = SentenceTransformer("msmarco-distilbert-base-v4")
        self.reattach_clf = params.reattach_clf

        lr = params.lr
        no_decay = ['LayerNorm.weight']
        wd = 0.
        
        self.dense_grouped_params = [
            {'params': [p for n, p in [*self.bert.named_parameters()] if not any(nd in n for nd in no_decay)], 'weight_decay': wd, 'lr': lr},
            {'params': [p for n, p in [*self.bert.named_parameters()] if any(nd in n for nd in no_decay)], 'weight_decay': 0.0, 'lr': lr},
            {'params': [*self.cnst_head[1].parameters()], 'weight_decay': wd/10, 'lr': lr*10},
            {'params': [*self.clf_head[1].parameters()] + [*self.ext_classif_embed.parameters()], 'weight_decay': wd/10, 'lr': lr*10},
        ]
    
    def init_weights(self):
        nn.init.xavier_uniform_(self.cnst_head[1].weight)
        nn.init.xavier_uniform_(self.clf_head[1].weight)
        nn.init.zeros_(self.clf_head[1].bias)
        nn.init.xavier_uniform_(self.ext_classif_embed.weight[:-1])
        self.ext_classif_embed.weight[-1].data.fill_(0)
    
    def init_classifiers(self, sparse):
        
        self.cnst_head = nn.Sequential(nn.Dropout(0.25),
                                    nn.Linear(self.embed_dim, self.contrastive_dims, bias=False))

        self.clf_head = nn.Sequential(nn.Dropout(0.25),
                                    nn.Linear(self.embed_dim, self.hidden_dims))
        
        self.doc_drop = nn.Dropout(0.3)

        self.cnst_pool = nn.AdaptiveAvgPool1d(self.contrastive_dims)
        self.clf_pool = nn.AdaptiveAvgPool1d(self.hidden_dims)
        
        self.ext_drop = nn.Dropout(0.3)
        self.ext_classif_embed = nn.Embedding(self.num_labels+1, self.hidden_dims, padding_idx=-1, sparse=sparse)
        self.ext_classif_embed.weight[-1].data.fill_(0)

    def get_embeddings(self, x, is_doc=False, test=False):
        bert_out = self.bert({'input_ids': x['input_ids'], 'attention_mask': x['attention_mask']})
        # cls_emb, mean_emb = bert_out['token_embeddings'][:, 0, :], bert_out['sentence_embedding']
        
        cls_emb, mean_emb = bert_out['sentence_embedding'].clone(), bert_out['sentence_embedding']

        clf_emb = self.clf_head(cls_emb) 
        cnst_emb = self.cnst_head(mean_emb) + self.cnst_pool(mean_emb)

        if is_doc:
            cnst_emb = self.doc_drop(cnst_emb)
            clf_emb = self.ext_drop(clf_emb + self.clf_pool(cls_emb))

        cnst_emb = F.normalize(cnst_emb)
        
        return cnst_emb, clf_emb

    def get_cluster_embeddings(self, lbl_loader):
        cnst_embeddings = torch.zeros((len(lbl_loader.dataset), self.contrastive_dims)).float().cuda()
        clf_embeddings = torch.zeros((len(lbl_loader.dataset), self.contrastive_dims)).float().cuda()
        self.bert.eval()
        with torch.no_grad():
            for batch in tqdm(lbl_loader):
                x = {k: v.cuda() for k, v in batch['x'].items()}
                cnst_emb, clf_emb = self.get_embeddings(x)
                cnst_embeddings[batch["indices"]] = cnst_emb.detach()
                clf_embeddings[batch["indices"]] = clf_emb.detach()
        self.bert.train()
        return cnst_embeddings, clf_embeddings

    def compute_supcon_loss(self, cos_sim, target):
        exp_sim = F.log_softmax(cos_sim, dim=1) 
        soft_logits = (target * exp_sim).sum(dim=1) 
        loss = - (soft_logits/target.sum(dim=1)).mean()
        return loss

    def forward(self, docs, lbls = None, clf = None, target = None, 
                epoch = None, batch_labels = None, lbl_emb_cache = None, 
                inference = 'anns', k = 100):
        
        self.is_training = clf is not None

        doc_embs, doc_clf_embs = self.get_embeddings(docs, is_doc = True)
        
        if self.is_training:
            lbl_embs, lbl_clf_embs = self.get_embeddings(lbls)
            lf, df = torch.mean(torch.sum(target, axis=1)), lbls['input_ids'].shape[0]
            pos_labs = target.sum(0).nonzero().squeeze()
            candidates = batch_labels
            
            cos_sim = (doc_embs @ lbl_embs.T)*self.temp
            loss_doc = self.compute_supcon_loss(cos_sim, target)
            loss_lbl = self.compute_supcon_loss(cos_sim.T[pos_labs], target.T[pos_labs])
            loss_cnst = (loss_doc + loss_lbl)/2

            embed_weights = self.ext_classif_embed(candidates) + lbl_clf_embs
            classif_logits = torch.mm(self.ext_drop(doc_clf_embs), embed_weights.T)

            loss_classif = self.loss_fn(classif_logits, target)
            return loss_classif, loss_cnst, candidates, classif_logits.sigmoid(), (lf, df)
        
        else:
            candidates, candidates_scores = self.anns.search(doc_embs.float(), k)
            if inference == 'anns':
                return candidates, candidates_scores
            
            embed_weights = self.ext_classif_embed(candidates) + lbl_emb_cache[candidates]
            candidates_scores = torch.bmm(embed_weights, doc_clf_embs.unsqueeze(-1)).squeeze(-1).float().sigmoid()
        
            return candidates, candidates_scores
