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

class SupConBERT(nn.Module):
    def __init__(self, params, train_dataset):
        super(SupConBERT, self).__init__()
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
        self.cnt_scale = params.cnt_scale

        self._init_label_clusters()

        self.meta_epoch = params.meta_epoch
        self.hidden_dims = params.hidden_dims
        self.contrastive_dims = params.contrastive_dims
        self.loss_fn = nn.BCEWithLogitsLoss()
        self.feature_layers = 1
        self.embed_dim = 768
        self.contrastive_loss = nn.CrossEntropyLoss()

        #https://www.sbert.net/examples/applications/computing-embeddings/README.html
        # MODEL STUFF
        # self.bert = DistilBertModel.from_pretrained("distilbert-base-uncased")
        # self.bert = SentenceTransformer('msmarco-distilbert-base-v4')
        self.bert = AutoModel.from_pretrained("sentence-transformers/msmarco-distilbert-base-v4")
        self.ext_avg_pool = nn.AdaptiveAvgPool1d(self.hidden_dims)

        BS = params.batch_size
        self.target = torch.zeros(BS, 2*BS)
        self.target[torch.arange(BS).repeat_interleave(2), torch.arange(2*BS)] = torch.ones(2*BS)
        self.target = self.target.to('cuda:0')

        self.hidden_cnst = nn.Sequential(
                              nn.Dropout(0.1),
                              nn.Linear(self.embed_dim, self.contrastive_dims),
                              nn.Tanh()
                        )
        
        self.avg_pool_cnst = nn.AdaptiveAvgPool1d(self.hidden_dims)
    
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
    
    def get_norm_embeddings(self, x):
        output = self.bert(**x)
        token_emb = output['last_hidden_state']
        
        div = torch.sum(x['attention_mask'], dim=-1)
        mean_emb = torch.sum(token_emb*x['attention_mask'].unsqueeze(-1), dim=1) / div.unsqueeze(1)
        mean_emb = self.hidden_cnst(mean_emb)
        mean_emb = F.normalize(mean_emb)

        return mean_emb, token_emb[:, 0]

    def forward(self, docs, lbls = None, clf = None, epoch = None, negatives = 'top-k', inference = 'meta'):
        self.is_training = clf is not None
        doc_embs, doc_cls_emb = self.get_norm_embeddings(docs)
        temp = 0.05
        
        if self.is_training:
            lbl_embs, lbl_cls_emb = self.get_norm_embeddings(lbls)
             
            cos_sim = (doc_embs @ lbl_embs.T)/temp
            exp_sim = F.log_softmax(cos_sim, dim=1)

            soft_logits = (self.target * exp_sim).sum(dim=1)
            loss_cnst = - (soft_logits/self.target.sum(dim=1)).mean()
        
        # loss_cnst = torch.zeros([1])
        lf, df = 1, 1
        
        if self.is_training:
            return loss_cnst, candidates_scores, meta_logits.sigmoid(), candidates, (lf, df)
        else:
            return candidates, candidates_scores, candidates_scores * group_candidates_scores
