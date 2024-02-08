import pdb
import torch
import numpy as np
from tqdm import tqdm
import torch.nn as nn
import torch.distributed as dist
from anns import FaissMIPSIndex
import torch.nn.functional as F
from transformers import AutoModel
from sentence_transformers import SentenceTransformer

class SupConDR(nn.Module):
    def __init__(self, params, train_dataset):
        super(SupConDR, self).__init__()
        self.embed_dim = 768
        self.dataset = params.dataset
        self.num_proc = params.num_proc
        self.num_labels = params.num_labels
        self.shortlist_size = params.shortlist_size
        self.anns = FaissMIPSIndex(torch.cuda.current_device())

        self.hidden_dims = params.hidden_dims
        self.contrastive_dims = params.contrastive_dims
        self.temp = nn.Parameter(torch.tensor(params.temp)) 
        self.init_classifiers()
        self.pal = params.pal

        print(f"Using temp = {self.temp.item()} for this model training.")

        #https://www.sbert.net/examples/applications/computing-embeddings/README.html
        self.bert = SentenceTransformer("msmarco-distilbert-base-v4")
        
        lr = params.lr
        no_decay = ['LayerNorm.weight']
        wd = 0.05
        
        self.dense_grouped_params = [
            {'params': [p for n, p in [*self.bert.named_parameters()] if not any(nd in n for nd in no_decay)], 'weight_decay': wd, 'lr': lr},
            {'params': [p for n, p in [*self.bert.named_parameters()] if any(nd in n for nd in no_decay)], 'weight_decay': 0.0, 'lr': lr},
            {'params': [*self.cnst_head[0].parameters()], 'weight_decay': wd, 'lr': lr*2},
        ]

    def init_classifiers(self):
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

        if self.num_proc > 1:
            dist.all_reduce(cnst_embeddings, op=dist.ReduceOp.SUM)

        if is_doc:
            return cnst_embeddings, None    
        return cnst_embeddings 

    def compute_supcon_loss(self, cos_sim, target, is_clf=False):
        if self.pal:
            exp_sim = torch.exp(cos_sim)
            target_sum = target.sum(-1)
            target_mask_pos = target/target_sum[..., None]
            target_mask = torch.where(target_mask_pos == 0., 1., target_mask_pos)
            exp_sim_p = (exp_sim*target_mask).sum(-1)

            probs = exp_sim/exp_sim_p[..., None]
            log_probs = torch.log(probs)

            soft_logits = (target * log_probs).sum(dim=-1) 
            loss = - (soft_logits/target_sum).mean()

        else:
            exp_sim = F.log_softmax(cos_sim, dim=-1) 
            soft_logits = (target * exp_sim).sum(dim=-1)             
            loss = - (soft_logits/target.sum(dim=-1)).mean()
        
        return loss

    def forward(self, docs, lbls = None, target = None, step=100):
        
        target, num_pos_labs = target['target_cnst'], target['num_pos_labs']

        doc_embs = self.encode(docs)        
        lbl_embs = self.encode(lbls)
        
        cos_sim = (doc_embs @ lbl_embs.T)*self.temp
        loss_doc = self.compute_supcon_loss(cos_sim, target)
        loss_lbl = self.compute_supcon_loss(cos_sim.T[:num_pos_labs], target.T[:num_pos_labs])
        
        return loss_doc, cos_sim.sigmoid(), loss_lbl, None, None