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


class SupConXML(nn.Module):
    def __init__(self, params, train_dataset):
        super(SupConXML, self).__init__()
        self.embed_dim = 768
        self.dataset = params.dataset
        self.num_proc = params.num_proc
        self.pal = params.pal
        self.num_labels = params.num_labels
        self.add_all_pos = params.add_all_pos
        self.shortlist_size = params.shortlist_size
        self.anns = FaissMIPSIndex(torch.cuda.current_device())

        self.hidden_dims = params.hidden_dims
        self.contrastive_dims = params.contrastive_dims
        self.temp = nn.Parameter(torch.tensor(params.temp)) 
        self.init_classifiers()

        print(f"Using temp = {self.temp.item()} for this model training.")

        #https://www.sbert.net/examples/applications/computing-embeddings/README.html
        self.bert = SentenceTransformer("msmarco-distilbert-base-v4")
        # self.bert = AutoModel.from_pretrained("bert-base-uncased")
        # self.bert = AutoModel.from_pretrained("Luyu/condenser")
        # self.bert = AutoModel.from_pretrained("Luyu/co-condenser-wiki")
        # self.bert = AutoModel.from_pretrained("Luyu/co-condenser-marco")
        
        lr = params.lr
        no_decay = ['LayerNorm.weight']
        wd = 0.05
        
        self.dense_grouped_params = [
            {'params': [p for n, p in [*self.bert.named_parameters()] if not any(nd in n for nd in no_decay)], 'weight_decay': wd, 'lr': lr},
            {'params': [p for n, p in [*self.bert.named_parameters()] if any(nd in n for nd in no_decay)], 'weight_decay': 0.0, 'lr': lr},
            {'params': [*self.cnst_head[0].parameters()] + [*self.clf_head[0].parameters()], 'weight_decay': wd, 'lr': lr*2},
            {'params': [*self.ext_classif_embed.parameters()], 'weight_decay': wd, 'lr': 1e-3}
        ]

    def init_classifiers(self):
        self.cnst_head = nn.Sequential(nn.Linear(self.embed_dim, self.contrastive_dims), nn.Tanh(), nn.Dropout(0.1))
        nn.init.xavier_uniform_(self.cnst_head[0].weight)
        nn.init.zeros_(self.cnst_head[0].bias)

        ext_drop = {"LF-WikiSeeAlso-320K": 0.2, "LF-Amazon-131K": 0.1, "LF-AmazonTitles-131K": 0.1, "LF-AmazonTitles-1.3M": 0.1}

        self.ext_drop = nn.Dropout(ext_drop[self.dataset])

        self.clf_head = nn.Sequential(nn.Linear(self.embed_dim, self.hidden_dims), nn.Dropout(0.1))
        nn.init.xavier_uniform_(self.clf_head[0].weight)
        nn.init.zeros_(self.clf_head[0].bias)
        
        self.ext_classif_embed = nn.Embedding(self.num_labels+1, self.hidden_dims, padding_idx=-1)
        self.ext_classif_embed.weight[-1].data.fill_(0)
        nn.init.xavier_uniform_(self.ext_classif_embed.weight[:-1])

    def encode(self, x, is_doc=False):
        bert_out = self.bert({'input_ids': x['input_ids'], 'attention_mask': x['attention_mask']})
        cls_emb, mean_emb = bert_out['sentence_embedding'].clone(), bert_out['sentence_embedding']

        cnst_emb = F.normalize(self.cnst_head(mean_emb))

        if is_doc:
            clf_emb = self.clf_head(cls_emb)
            return cnst_emb, clf_emb
        
        return cnst_emb

    def get_dataset_embeddings(self, dataloader, is_doc=False, tqdm_disable=False):
        cnst_embeddings = torch.zeros((len(dataloader.dataset), self.contrastive_dims)).float().cuda()
        if is_doc:
            clf_embeddings = torch.zeros((len(dataloader.dataset), self.hidden_dims)).float().cuda()
        self.bert.eval()
        with torch.no_grad():
            for batch in tqdm(dataloader, disable=tqdm_disable):
                x = {k: v.cuda() for k, v in batch['docs'].items()}
                if is_doc:
                    cnst_emb, clf_emb = self.encode(x, True)
                    clf_embeddings[batch["indices"]] = F.normalize(clf_emb.detach())
                else:
                    cnst_emb = self.encode(x)                
                cnst_embeddings[batch["indices"]] = cnst_emb.detach()
        self.bert.train()

        if self.num_proc > 1:
            dist.all_reduce(cnst_embeddings, op=dist.ReduceOp.SUM)
            
        if is_doc:
            if self.num_proc > 1:
                dist.all_reduce(clf_embeddings, op=dist.ReduceOp.SUM)
            return cnst_embeddings, clf_embeddings
        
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

    # def compute_supcon_loss(self, cos_sim, target, is_clf=False):
    #     exp_sim = F.log_softmax(cos_sim, dim=-1) 
    #     soft_logits = (target * exp_sim).sum(dim=-1) 
    #     if self.pal:
    #         loss = - (soft_logits).mean()
    #     else:
    #         loss = - (soft_logits/target.sum(dim=-1)).mean()
    #     return loss

    def forward(self, docs, lbls = None, target = None, step=100):
        
        target_cnst = target['target_cnst']
        num_pos_labs = target['num_pos_labs']

        if self.add_all_pos:
            target_clf = target['target_clf']
            candidates = target['clf_cands']
            pos_cand_idx = target_clf.sum(0).nonzero().squeeze()
        else:    
            candidates = target['cnst_labels']

        # print(docs['input_ids'].shape, lbls['input_ids'].shape)

        doc_embs, doc_clf_embs = self.encode(docs, is_doc = True)
        lbl_embs = self.encode(lbls)

        #SupCon - Cosine Similarity - Model outputs
        cos_sim = (doc_embs @ lbl_embs.T)*self.temp
        loss_doc = self.compute_supcon_loss(cos_sim, target_cnst)
        loss_lbl = self.compute_supcon_loss(cos_sim.T[:num_pos_labs], target_cnst.T[:num_pos_labs])
        loss_cnst = (loss_doc + loss_lbl)/2

        #SupCon - Dot Product - Doc Model Outputs vs Label Free Weights
        lbl_clf_embs = self.ext_drop(self.ext_classif_embed(candidates))
        dot_sim = (doc_clf_embs @ lbl_clf_embs.T)*self.temp

        if self.add_all_pos:
            loss_dot_doc = self.compute_supcon_loss(dot_sim, target_clf)
            loss_dot_lbl = self.compute_supcon_loss(dot_sim.T[pos_cand_idx], target_clf.T[pos_cand_idx])
        else:
            loss_dot_doc = self.compute_supcon_loss(dot_sim, target_cnst)
            loss_dot_lbl = self.compute_supcon_loss(dot_sim.T[:num_pos_labs], target_cnst.T[:num_pos_labs])

        loss_clf = (loss_dot_doc + loss_dot_lbl)/2
        
        return loss_cnst, cos_sim.sigmoid(), loss_clf, dot_sim.sigmoid(), candidates