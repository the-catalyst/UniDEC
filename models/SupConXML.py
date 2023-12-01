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
        self.cnt_scale = params.cnt_scale
        self.label_set = np.arange(self.num_labels)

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
        
        clf_lambda = (1-params.cnt_scale)
        self.dense_grouped_params = [
            {'params': [p for n, p in [*self.bert.named_parameters()] if not any(nd in n for nd in no_decay)], 'weight_decay': wd, 'lr': lr},
            {'params': [p for n, p in [*self.bert.named_parameters()] if any(nd in n for nd in no_decay)], 'weight_decay': 0.0, 'lr': lr},
            {'params': [*self.cnst_head[0].parameters()], 'weight_decay': wd/10, 'lr': lr*10},
            {'params': [*self.clf_head[1].parameters()] + [*self.ext_classif_embed.parameters()], 'weight_decay': wd/10, 'lr': lr*(10)/clf_lambda},
        ]
    
    def init_weights(self):
        nn.init.xavier_uniform_(self.cnst_head[0].weight)

        nn.init.xavier_uniform_(self.clf_head[1].weight)
        nn.init.zeros_(self.clf_head[1].bias)
        
        nn.init.xavier_uniform_(self.ext_classif_embed.weight[:-1])
        self.ext_classif_embed.weight[-1].data.fill_(0)
    
    def init_classifiers(self, sparse):
        self.cnst_head = nn.Sequential(nn.Linear(self.embed_dim, self.contrastive_dims), nn.Tanh())
        
        self.clf_head = nn.Sequential(nn.Dropout(0.40), nn.Linear(self.embed_dim, self.hidden_dims), nn.Dropout(0.40))
        
        self.ext_classif_embed = nn.Embedding(self.num_labels+1, self.hidden_dims, padding_idx=-1, sparse=sparse)
        self.ext_classif_embed.weight[-1].data.fill_(0)

    def encode(self, x, is_doc=False):
        bert_out = self.bert({'input_ids': x['input_ids'], 'attention_mask': x['attention_mask']})
        cls_emb, mean_emb = bert_out['sentence_embedding'].clone(), bert_out['sentence_embedding']

        cnst_emb = self.cnst_head(mean_emb)

        if is_doc:
            clf_emb = self.clf_head(cls_emb)
            return F.normalize(cnst_emb), clf_emb
        else:
            return F.normalize(cnst_emb)

    def get_dataset_embeddings(self, lbl_loader):
        cnst_embeddings = torch.zeros((len(lbl_loader.dataset), self.contrastive_dims)).float().cuda()
        # clf_embeddings = torch.zeros((len(lbl_loader.dataset), self.hidden_dims)).float().cuda()
        self.bert.eval()
        with torch.no_grad():
            for batch in tqdm(lbl_loader):
                x = {k: v.cuda() for k, v in batch['x'].items()}
                # cnst_emb, clf_emb = self.encode(x)
                cnst_emb = self.encode(x)
                cnst_embeddings[batch["indices"]] = cnst_emb.detach()
                # clf_embeddings[batch["indices"]] = clf_emb.detach()
        self.bert.train()
        return cnst_embeddings

    def compute_supcon_loss(self, cos_sim, target):
        exp_sim = F.log_softmax(cos_sim, dim=1) 
        soft_logits = (target * exp_sim).sum(dim=1) 
        loss = - (soft_logits/target.sum(dim=1)).mean()
        return loss

    def forward(self, docs, lbls = None, clf = None, target = None, 
                epoch = None, lbl_emb_cache = None, inference = 'anns', k = 100):
        
        self.is_training = clf is not None

        doc_embs, doc_clf_embs = self.encode(docs, is_doc = True)
        
        if self.is_training:
            target = target['lbls']
            lf, df = torch.mean(torch.sum(target, axis=1)), lbls['input_ids'].shape[0]
            pos_lab_idx = target.sum(0).nonzero().squeeze()
            ext_target = clf['bin_lbls']
            candidates = clf['cands']

            lbl_embs = self.encode(lbls)
            cos_sim = (doc_embs @ lbl_embs.T)*self.temp
            loss_doc = self.compute_supcon_loss(cos_sim, target)
            loss_lbl = self.compute_supcon_loss(cos_sim.T[pos_lab_idx], target.T[pos_lab_idx])
            loss_cnst = (loss_doc + loss_lbl)/2
            
            embed_weights = self.ext_classif_embed(candidates)
            classif_logits = torch.mm(doc_clf_embs, embed_weights.T)

            loss_classif = self.loss_fn(classif_logits, ext_target)
            return loss_classif, loss_cnst, candidates, classif_logits.sigmoid(), (lf, df)
        
        else:
            candidates, candidates_scores = self.anns.search(doc_embs.float(), k)
            if inference == 'anns':
                return candidates, candidates_scores
            
            embed_weights = self.ext_classif_embed(candidates)
            candidates_scores = torch.bmm(embed_weights, doc_clf_embs.unsqueeze(-1)).squeeze(-1).float().sigmoid()
        
            return candidates, candidates_scores
