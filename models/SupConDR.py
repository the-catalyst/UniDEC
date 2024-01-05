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

class SupConDR(nn.Module):
    def __init__(self, params, train_dataset):
        super(SupConDR, self).__init__()
        self.params = params
        self.dataset = params.dataset
        self.num_labels = params.num_labels
        self.shortlist_size = params.shortlist_size
        self.anns = FaissMIPSIndex(torch.cuda.current_device())
        self.max_batch_size = 4500

        self.hidden_dims = params.hidden_dims
        self.contrastive_dims = params.contrastive_dims
        self.embed_dim = 768
        self.temp = nn.Parameter(torch.tensor(params.temp)) 
        self.init_classifiers(params.sparse)

        print(f"Using temp = {self.temp.item()} for this model training.")

        #https://www.sbert.net/examples/applications/computing-embeddings/README.html
        # if "Wiki" in params.dataset:
        #     self.bert = SentenceTransformer("msmarco-distilroberta-base-v2")
        # else:
        self.bert = SentenceTransformer("msmarco-distilbert-base-v4")
        
        lr = params.lr
        no_decay = ['LayerNorm.weight']
        wd = 0.05
        
        self.dense_grouped_params = [
            {'params': [p for n, p in [*self.bert.named_parameters()] if not any(nd in n for nd in no_decay)], 'weight_decay': wd, 'lr': lr},
            {'params': [p for n, p in [*self.bert.named_parameters()] if any(nd in n for nd in no_decay)], 'weight_decay': 0.0, 'lr': lr},
            {'params': [*self.cnst_head[0].parameters()], 'weight_decay': wd, 'lr': lr*2},
        ]

    def init_classifiers(self, sparse):
        self.cnst_head = nn.Sequential(nn.Linear(self.embed_dim, self.contrastive_dims), nn.Tanh(), nn.Dropout(0.1))
        nn.init.xavier_uniform_(self.cnst_head[0].weight)
        nn.init.zeros_(self.cnst_head[0].bias)

    def encode(self, x, is_doc=False):
        bert_out = self.bert({'input_ids': x['input_ids'], 'attention_mask': x['attention_mask']})
        cnst_emb = F.normalize(self.cnst_head(bert_out['sentence_embedding']))
        return cnst_emb

    def get_dataset_embeddings(self, dataloader, is_doc=False, tqdm_disable=False):
        cnst_embeddings = torch.zeros((len(dataloader.dataset), self.contrastive_dims)).float().cuda()
        self.bert.eval()
        with torch.no_grad():
            for batch in tqdm(dataloader, disable=tqdm_disable):
                x = {k: v.cuda() for k, v in batch['docs'].items()}
                cnst_emb = self.encode(x)
                cnst_embeddings[batch["indices"]] = cnst_emb.detach()
        self.bert.train()
        if is_doc:
            return cnst_embeddings, None    
        return cnst_embeddings 

    def compute_supcon_loss(self, cos_sim, target):
        exp_sim = F.log_softmax(cos_sim, dim=-1) 
        soft_logits = (target * exp_sim).sum(dim=-1) 
        # loss = - soft_logits.mean()
        loss = - (soft_logits/target.sum(dim=-1)).mean()
        return loss

    def forward(self, docs, lbls = None, clf = None, target = None, 
                inference = 'anns', k = 100, step=100):

        # target = target['lbls']

        # lbl_freq = target.sum(0)
        # pos_lab_idx = lbl_freq.nonzero().squeeze()    

        # # print(docs['input_ids'].shape, lbls['input_ids'].shape)
        # doc_embs = self.encode(docs)        
        # lbl_embs = self.encode(lbls)
        
        # #SupCon - Cosine Similarity - Model outputs
        # cos_sim = (doc_embs @ lbl_embs.T)*self.temp
        # loss_doc = self.compute_supcon_loss(cos_sim, target)
        # loss_lbl = self.compute_supcon_loss(cos_sim.T[pos_lab_idx], target.T[pos_lab_idx])
        # # loss_cnst = (loss_doc + loss_lbl)/2
        
        # return loss_doc, cos_sim.sigmoid(), loss_lbl, None, None, (lf, df)

        num_pos_labs = target['num_pos_labs']
        target = target['target_cnst']

        # print(docs['input_ids'].shape, lbls['input_ids'].shape)
        doc_embs = self.encode(docs)        
        lbl_embs = self.encode(lbls)
        
        #SupCon - Cosine Similarity - Model outputs
        cos_sim = (doc_embs @ lbl_embs.T)*self.temp
        loss_doc = self.compute_supcon_loss(cos_sim, target)
        loss_lbl = self.compute_supcon_loss(cos_sim.T[:num_pos_labs], target.T[:num_pos_labs])
        # loss_cnst = (loss_doc + loss_lbl)/2
        
        return loss_doc, cos_sim.sigmoid(), loss_lbl, None, None