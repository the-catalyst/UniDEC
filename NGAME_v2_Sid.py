'''
Sample usage: CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 accelerate launch --config_file=config.yaml BertXMLM1TrainingMemmap.py -b 800 -e 20 -m 0.3 --save-model 1 --data-dir /data/desaini/NativeAds/U2A/coview/v0/ --version 0 --max-length 32 --tokenizer-type bert-base-uncased --transform-dim 64 --eval-interval -1 --cl-size 128 --cl-start 2 --cl-update 2
Note: CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 - Note that we give one device more than mentioned in config, first 6 GPUs will be used for training, the last one is used for clustering
'''
import os
import argparse
import numpy as np
import math
import time
from datetime import timedelta
from scipy.sparse import save_npz, load_npz
from tqdm import tqdm
import sys
import logging
from typing import Union, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Sampler, DataLoader
import torch.distributed as dist
from tqdm.autonotebook import tqdm
import transformers
from transformers import BertModel, BertConfig
import torch.nn.functional as F
from accelerate import Accelerator, DistributedDataParallelKwargs, InitProcessGroupKwargs

from xclib.data import data_utils
from loss import TripletMarginLoss, SquaredTripletMarginLoss, SqrtTripletMarginLoss, TripletMarginLossOpt, TripletMarginLossOHNM
from dense_clustering import *

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning) 
warnings.simplefilter('ignore')

# ====================== Arguments/Params ======================

parser = argparse.ArgumentParser()

parser.add_argument("-e", "--epochs", type=int, help="The number of epochs to run for", default=600)
parser.add_argument("-b", "--batch-size", type=int, help="The batch size", default=1024)
parser.add_argument("-m", "--margin", type=float, help="Margin below which negative labels are not penalized", default=1.0)
parser.add_argument("-A", type=float, help="The propensity factor A" , default=0.55)
parser.add_argument("-B", type=float, help="The propensity factor B", default=1.5)

parser.add_argument("--save-model", type=int, help="Should the model be saved", default=1)
parser.add_argument("--data-dir", type=str, required=True, help="Data directory path - with {trn,tst}_X.txt, {trn,tst}_X_Y.txt and Y.txt")
parser.add_argument("--file-type", type=str, required=False, help="File type txt/npz", default="txt")
parser.add_argument("--version", type=str, help="Version of the run", default="0")
parser.add_argument("--filter-labels-test", type=int, help="Whether to filter labels at validation time", default=0)
parser.add_argument("--eval-interval", type=int, help="The numbers of epochs between acc evalulation", default=30)
parser.add_argument("--loss-type", type=str, help="Squared or sqrt", default='vanilla')
parser.add_argument("--max-length", type=int, help="Max length for tokenizer", default=12)
parser.add_argument("--vocab-size", type=int, help="Size of tokenizer vocab", default=105879)
parser.add_argument("--num-negs", type=int, help="Number of negatives to use", default=1)
parser.add_argument("--tokenizer-type", type=str, help="Tokenizer to use", default="bert-base-uncased")
parser.add_argument("--SP_tok", action='store_true', help="Pass this flag if the tokenizer is an instance of SentencePiece")
# parser.add_argument("--encoder-name", type=str, help="Encoder to use", default="msmarco-distilbert-base-v3")
parser.add_argument("--transform-dim", type=int, help="Transform bert embeddings to size", default=-1)

parser.add_argument("--query_loss", action='store_true', help="Include loss with query as anchor")
parser.add_argument("--cl-size", type=int, help="cluster size", default=1024)
parser.add_argument("--cl-start", type=int, help="", default=2)
parser.add_argument("--cl-update", type=int, help="", default=3)
parser.add_argument("--load_model", action='store_true', help="Load existing model from model_state_latest.pt")
parser.add_argument("--create_train_order", action='store_true', help="Load existing model from model_state_latest.pt")

# parser.add_argument("-g", "--gpu", type=str, help="The GPU", default="cuda:0")
# parser.add_argument("-l", "--learningrate", type=float, help="The initial lr", default=0.001)
# parser.add_argument("-w", "--weight", type=float, help="Positive weight in BCE loss", default=2)
# parser.add_argument("--decay_factor", type=float, help="The factor to decay the LR by", default=0.9)
# parser.add_argument("--decay_interval", type=int, help="The number of epochs passed before decaying lr", default=20)
# parser.add_argument("--num_threads", type=int, help="The number of threads to use during ANN training", default=6)

def clean_intermediate_files(dir, prefix):
    for f in os.listdir(dir):
        if(f[:len(prefix)] == prefix):
            os.remove(f"{dir}/{f}")


# ====================== Dataset, DataSampler, CollateFunction, DataLoader ======================

class BatchSampler(Sampler[List[int]]):
    def __init__(self, sampler: Union[Sampler[int], Iterable[int]], batch_size: str, drop_last: bool) -> None:
        if not isinstance(drop_last, bool):
            raise ValueError("drop_last should be a boolean value, but got "
                             "drop_last={}".format(drop_last))
        self.sampler = sampler
        self.batch_sizes = np.memmap(batch_size, dtype=np.int32, mode='r')
        self.drop_last = drop_last

    def __iter__(self) -> Iterator[List[int]]:
        if self.drop_last:
            sampler_iter = iter(self.sampler)
            while True:
                try:
                    batch = [next(sampler_iter) for _ in range(self.batch_sizes)]
                    yield batch
                except StopIteration:
                    break
        else:
            b_i = 0
            batch = [0] * self.batch_sizes[b_i]
            idx_in_batch = 0
            for idx in self.sampler:
                batch[idx_in_batch] = idx
                idx_in_batch += 1
                if idx_in_batch == self.batch_sizes[b_i]:
                    yield batch
                    idx_in_batch = 0
                    b_i += 1
                    if b_i != len(self.batch_sizes):
                        batch = [0] * self.batch_sizes[b_i]
            if idx_in_batch > 0:
                yield batch[:idx_in_batch]

    def __len__(self) -> int:
        # if self.drop_last:
        #     return len(self.sampler) // self.batch_size  # type: ignore[arg-type]
        # else:
        #     return (len(self.sampler) + self.batch_size - 1) // self.batch_size  # type: ignore[arg-type]
        return len(self.batch_sizes)


class Dataset(torch.utils.data.Dataset):
    def __init__(self, tokenization_folder, X_Y, tokenizer, max_len):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.labels = X_Y
        
        self.valid_labels = np.where(np.ravel(np.sum(self.labels.astype(np.bool), axis=0)) > 0)[0]
        print("#valid labels is: {}".format(len(self.valid_labels))) 
        
        self.X_input_ids = np.memmap(f"{tokenization_folder}/trn_doc_input_ids.dat", mode='r', shape=(X_Y.shape[0], max_len), dtype=np.int32)
        self.X_attention_mask = np.memmap(f"{tokenization_folder}/trn_doc_attention_mask.dat", mode='r', shape=(X_Y.shape[0], max_len), dtype=np.int32)
        
        self.Y_input_ids = np.memmap(f"{tokenization_folder}/lbl_input_ids.dat", mode='r', shape=(X_Y.shape[1], max_len), dtype=np.int32)
        self.Y_attention_mask = np.memmap(f"{tokenization_folder}/lbl_attention_mask.dat", mode='r', shape=(X_Y.shape[1], max_len), dtype=np.int32)
        
        self._labels = self.labels[:, self.valid_labels].T.tocsr()
#        self.freq = np.power(np.ravel(np.sum(self._labels, axis=0)), 0.45)
 
    def __getitem__(self, index):
        """Get a label at index"""
        # Get a randomly sampled positive data point
        pos_indices = self._labels[index].indices
#        weight = self.freq[pos_indices]
        pos_ind = np.random.choice(pos_indices, 2) #, p=weight/np.sum(weight))
        
        return (self.Y_input_ids[self.valid_labels[index]], self.Y_attention_mask[self.valid_labels[index]], 
                pos_indices, pos_ind, self.X_input_ids[pos_ind], self.X_attention_mask[pos_ind], index)
   
    def __len__(self):
        return len(self.valid_labels)

def _collate_fn(batch, max_len):
    batch_size = len(batch)
    random_pos_indices = np.array([x[3] for x in batch]).flatten()
    _, rand_pidx = np.unique(random_pos_indices, return_index=True)
    random_pos_indices = random_pos_indices[rand_pidx]

    batch_lbl_ii = np.zeros((batch_size, max_len), dtype=np.int32)
    batch_lbl_am = np.zeros((batch_size, max_len), dtype=np.int32)
    batch_doc_ii = np.zeros((2*batch_size, max_len), dtype=np.int32)
    batch_doc_am = np.zeros((2*batch_size, max_len), dtype=np.int32)
    batch_index = np.zeros((batch_size,), dtype=np.int32)
    batch_selection = np.zeros((batch_size, len(random_pos_indices)), dtype=np.float32)
    
    for i, item in enumerate(batch):
        batch_lbl_ii[i] = item[0]        
        batch_lbl_am[i] = item[1]
        batch_doc_ii[2*i: 2*i+2] = item[4]
        batch_doc_am[2*i: 2*i+2] = item[5]
        batch_index[i] = item[6]
        batch_selection[i] = np.isin(random_pos_indices, item[2]).astype(np.float32)

    batch_doc_ii, batch_doc_am = batch_doc_ii[rand_pidx], batch_doc_am[rand_pidx]
    return batch_lbl_ii, batch_lbl_am, batch_doc_ii, batch_doc_am, batch_selection, batch_index

def collate_fn(batch):
    batch_data = {}
    batch_size = len(batch)
    batch_data['batch_size'] = batch_size
    
    batch_lbl_ii, batch_lbl_am, batch_doc_ii, batch_doc_am, batch_selection, batch_index = _collate_fn(batch, args.max_length)

    # vector storing the indices of words in this document
    batch_data['lbl_ii'] = torch.from_numpy(batch_lbl_ii)
    batch_data['lbl_am'] = torch.from_numpy(batch_lbl_am)
    batch_data['doc_ii'] = torch.from_numpy(batch_doc_ii)
    batch_data['doc_am'] = torch.from_numpy(batch_doc_am)
    batch_data['selection'] = torch.from_numpy(batch_selection)
    batch_data['batch_index'] = torch.from_numpy(batch_index)

    return batch_data


class MySampler(Sampler[int]):
    data_source: Sized

    def __init__(self, data_source, fname):
        self.data_source = data_source
        self.order = np.memmap(fname, dtype=np.int32, mode='r', shape=(len(data_source),))
        assert len(self.order) == len(self.data_source)

    def __iter__(self):
        return iter(self.order)

    def __len__(self) -> int:
        return len(self.data_source)

class LabelDataset(torch.utils.data.Dataset):
    def __init__(self, tokenization_folder, prefix, num_Z, max_len):
        self.num_Z = num_Z
        self.input_ids = np.memmap(f"{tokenization_folder}/{prefix}_input_ids.dat", mode='r', shape=(num_Z, max_len), dtype=np.int32)
        self.attention_mask = np.memmap(f"{tokenization_folder}/{prefix}_attention_mask.dat", mode='r', shape=(num_Z, max_len), dtype=np.int32)
    
    def __getitem__(self, index):
        return (index, torch.from_numpy(self.input_ids[index]), torch.from_numpy(self.attention_mask[index]))
    
    def __len__(self):
        return self.num_Z

@timeit
def get_updated_embeddings(accelerator, tokenization_folder, prefix, num_Z, model, max_len, transform_dim, bsz=4096):

    data_loader = DataLoader(
        dataset=LabelDataset(tokenization_folder, prefix, num_Z, max_len),
        batch_size=bsz,
        collate_fn = collate_fn_label,
        shuffle=False,
        drop_last=True)

    if transform_dim!=-1:
        embeddings = np.zeros((num_Z, transform_dim), dtype=np.float32)
    else:
        embeddings = np.zeros((num_Z, 768), dtype=np.float32)
        
    data_loader = accelerator.prepare(data_loader)
    pbar = tqdm(data_loader, disable=not accelerator.is_main_process)

    with evaluating(model), torch.no_grad():
        for batch in pbar:
            output = model.module.encode_label(batch["ii"], batch["am"])
            output = accelerator.gather(output)
            indices = accelerator.gather(batch["indices"])
            
            out = output.cpu().numpy()
            embeddings[indices.cpu().numpy()] = out 
       
    return embeddings


def collate_fn_label(batch):
    batch_data = {}
    batch_size = len(batch)
    batch_data['batch_size'] = torch.tensor(batch_size, dtype=torch.int32)
    
    batch_data['indices'] = torch.LongTensor([item[0] for item in batch])
    batch_data['ii'] = torch.vstack([item[1] for item in batch])
    batch_data['am'] = torch.vstack([item[2] for item in batch])

    return batch_data

# ====================== Network ======================

class STransformerInputLayer(nn.Module):
    def __init__(self, tok_vocab_size, SP_tok, max_len):
        super(STransformerInputLayer, self).__init__()
        pad_tok = 1 if SP_tok else 0
        configuration = BertConfig(vocab_size=tok_vocab_size, num_hidden_layers=4, num_attention_heads=8, hidden_size=512, intermediate_size=2048, max_position_embeddings=max_len, pad_token_id = 1) #105879
        self.transformer = BertModel(configuration)
        self.transformer.embeddings.position_embeddings.weight.data = torch.zeros(max_len, 512)
        self.transformer.embeddings.position_embeddings.weight.requires_grad = False
    
    def forward(self, data):
        output = self.transformer(data["input_ids"], data["attention_mask"])
        token_emb = output["last_hidden_state"]
        division = torch.sum(data["attention_mask"], dim=-1)
        vec = torch.sum(token_emb * data["attention_mask"].unsqueeze(-1), dim=1) / division.unsqueeze(1)
        return vec

class CustomEmbedding(torch.nn.Module):
    def __init__(self, transform_dim, max_seq_len, tok_vocab_size, SP_tok):
        super(CustomEmbedding, self).__init__()
        self.encoder = STransformerInputLayer(tok_vocab_size, SP_tok, max_seq_len)
        self.transform_dim = transform_dim
        if(self.transform_dim != -1):
            self.transform = nn.Linear(self.encoder.transformer.config.hidden_size, self.transform_dim)
    
    def forward(self, input_ids, attention_mask):
        if(self.transform_dim != -1):
            return self.transform(self.encoder({'input_ids': input_ids, 'attention_mask': attention_mask}))
        else:
            return self.encoder({'input_ids': input_ids, 'attention_mask': attention_mask})

class SiameseNetwork(torch.nn.Module):
    def __init__(self, transform_dim, max_seq_len, tok_vocab_size, SP_tok, device):
        super(SiameseNetwork, self).__init__()
        self.embedding_layer = CustomEmbedding(transform_dim, max_seq_len, tok_vocab_size, SP_tok)
        self.device = device
    
    def bert_fts_batch_to_tensor(input_ids, attention_mask, device):
        maxlen = attention_mask.sum(axis=1).max()
        return {'input_ids': torch.LongTensor(input_ids[:, :maxlen]).to(device), 
                'attention_mask': torch.LongTensor(attention_mask[:, :maxlen]).to(device)}

    def encode_document(self, doc_input_ids, doc_attention_mask):
        return F.normalize(self.embedding_layer(doc_input_ids.to(self.device), doc_attention_mask.to(self.device)))

    def encode_label(self, lbl_input_ids, lbl_attention_mask):
        return F.normalize(self.embedding_layer(lbl_input_ids.to(self.device), lbl_attention_mask.to(self.device)))
    
    def forward(self, doc_input_ids, doc_attention_mask, lbl_input_ids, lbl_attention_mask):
        if(doc_input_ids is None):
            return self.encode_label(lbl_input_ids, lbl_attention_mask)
        elif(lbl_input_ids is None):
            return self.encode_document(doc_input_ids, doc_attention_mask)
        document_embeddings = self.encode_document(doc_input_ids, doc_attention_mask)
        label_embeddings = self.encode_label(lbl_input_ids, lbl_attention_mask)
        return document_embeddings, label_embeddings

from contextlib import contextmanager
@contextmanager
def evaluating(net):
    '''Temporarily switch to evaluation mode.'''
    istrain = net.training
    try:
        net.eval()
        yield net
    finally:
        if istrain:
            net.train()


def get_trip_loss(sel, doc_embs, label_embs, criterion, ep, pair=False):

    cos_sim = label_embs @ doc_embs.T

    #make anchor for triplet loss
    freq = torch.minimum(torch.sum(sel, dim=1), torch.tensor(args.num_negs)).type(torch.int)
    anchor = torch.repeat_interleave(torch.arange(sel.shape[0]).to(DEVICE), freq)

    #make hard negatives for triplet loss
    hneg = torch.concatenate([torch.arange(h) for h in freq]).to(DEVICE)
    neg_sim = torch.min(cos_sim, (1-sel).to(DEVICE))

    #Avoiding the Collapse problem
    if ep == 1:
        neg_sim = torch.where(neg_sim > 0.99, 0.0, neg_sim)
    #Denoising hard negatives i.e. removing false negatives
    elif ep > 20:
        neg_sim = torch.where(neg_sim > 0.9, 0.0, neg_sim)
    _, indices = torch.topk(neg_sim, sorted=False, dim=1, k=args.num_negs)
    hard_negs = indices[anchor, hneg]
    sim_n = neg_sim[anchor, hard_negs]

    #get multiple positives
#    if ep > 29:
#        pos_sim = cos_sim * sel
#        pos_sim = torch.where(pos_sim == 0., 2., pos_sim)
#        pos = torch.topk(pos_sim, dim = 1, k=args.num_negs, largest = False, sorted = True)
#        pos_0 = pos[0].detach()
#        pos_0 = torch.where(pos_0 == 2., 0., pos_0)
#    else:
    pos = torch.topk(sel, sorted=False, dim=1, k=args.num_negs)
    pos_0 = pos[0]
    pos_x, pos_y = pos_0.nonzero(as_tuple=True)
    pos_pt = pos[1][pos_x, pos_y]
    sim_p = cos_sim[anchor, pos_pt]

    loss = criterion(sim_p, sim_n)

    if pair:
        pair_sim = doc_embs @ doc_embs.T
        pair_neg = pair_sim[pos_pt, hard_negs]
        loss_pair = criterion(sim_p, pair_neg)
        return (loss, loss_pair)

    return loss

# ====================== Main ======================
    
args = parser.parse_args()

dist.init_process_group(backend="nccl", timeout=timedelta(seconds=36000))

ddp_handler = DistributedDataParallelKwargs(find_unused_parameters=True)
torch_dist = InitProcessGroupKwargs(timeout=timedelta(seconds=36000))
accelerator = Accelerator(kwargs_handlers=[ddp_handler, torch_dist], even_batches=False)
DEVICE = accelerator.device

A = args.A
B = args.B
MODEL_DIR = os.path.join(args.data_dir, args.version)

accelerator.print(args)
if accelerator.is_main_process:
    os.makedirs(MODEL_DIR, exist_ok=True)
#    logging.basicConfig(filename=f'{MODEL_DIR}/training_log.txt', level=logging.INFO)

if(args.file_type == "txt"):
    trn_X_Y = data_utils.read_sparse_file(f'{args.data_dir}/trn_X_Y.txt')
elif(args.file_type == "npz"):
    trn_X_Y = load_npz(f'{args.data_dir}/trn_X_Y.npz')

# tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_type, do_lower_case=True)
tokenizer = None  # tokenizer is not used in case folder containing pre tokenized files in provided 

tokenization_folder = os.path.join(args.data_dir, f"{args.tokenizer_type}-{args.max_length}")
if(not(os.path.exists(tokenization_folder))):
    accelerator.print("Please create tokenization memmaps for this dataset using CreateTokenizedFiles.py as a one time effort")
    sys.exit(0)

accelerator.print("==> Creating Dataloader...")
train_dataset = Dataset(
    tokenization_folder,
    trn_X_Y,
    tokenizer, 
    args.max_length
    )

train_order_fname = f"{MODEL_DIR}/train_order.dat"
train_bs_fname = f"{MODEL_DIR}/train_batch_size.dat"
if accelerator.is_main_process:
    if os.path.exists(train_order_fname):
        print("Loading existing training order")
        train_order = np.memmap(train_order_fname, dtype=np.int32, mode='r+', shape=(len(train_dataset),))
    else: 
        print("Creating random training order")
        train_order = np.memmap(train_order_fname, dtype=np.int32, mode='w+', shape=(len(train_dataset),))
        train_order[:] = np.random.permutation(len(train_dataset))

    train_bs = np.memmap(train_bs_fname, dtype=np.int32, mode='r+')
    if os.path.exists(f"{MODEL_DIR}/cluster_mat.npz"):
        cluster_mat = load_npz(f"{MODEL_DIR}/cluster_mat.npz")

accelerator.wait_for_everyone()

train_loader = DataLoader(
    train_dataset,
    num_workers=6,
    collate_fn=collate_fn,
    batch_sampler=BatchSampler(MySampler(train_dataset, train_order_fname), train_bs_fname, False))
#    batch_sampler=torch.utils.data.sampler.BatchSampler(MySampler(train_dataset, train_order_fname), args.batch_size, False))

accelerator.print("==> Creating model, optimizer...")
#tok_vocab_dict = {'bert-base-multilingual-uncased': 105879, 'ads-tokenizer': 100002, 'ads-tokenizer-cls': 100002}
#snet = SiameseNetwork(args.transform_dim, args.max_length, tok_vocab_dict[args.tokenizer_type], DEVICE)
snet = SiameseNetwork(args.transform_dim, args.max_length, args.vocab_size, args.SP_tok, DEVICE)
snet.to(DEVICE)

criterion = TripletMarginLossOpt(margin=args.margin)
optimizer = transformers.AdamW([param for _, param in snet.named_parameters()], **{'lr': 4e-4, 'eps': 1e-06, 'weight_decay': 0.01})

t_total = len(train_loader) * args.epochs
if accelerator.is_main_process:
    print(f"Total training steps = {t_total}")
# scheduler = transformers.get_linear_schedule_with_warmup(optimizer, num_warmup_steps=100, num_training_steps=t_total)
scheduler = transformers.get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=2000, num_training_steps=t_total)

snet, optimizer, train_loader, scheduler = accelerator.prepare(snet, optimizer, train_loader, scheduler)


init_ep = 1
if args.load_model:
    accelerator.print("Loading latest model")
    accelerator.load_state(f"{MODEL_DIR}/model_state_latest.pt")
    init_ep = int(scheduler.state_dict()['last_epoch']/t_total * args.epochs) + 1

if args.create_train_order:
    accelerator.print(f'Started creating updated label text embeddings at {time.ctime()}')            
    embs = get_updated_embeddings(accelerator, tokenization_folder, "lbl", trn_X_Y.shape[1], snet, args.max_length, 64)

    if accelerator.is_main_process:
        embs = embs[train_dataset.valid_labels]
        embs = torch.FloatTensor(embs).to(DEVICE)
        print(f'Label embeddings created at {time.ctime()}')
        cluster_mat = cluster_dense_embs(embs, DEVICE, tree_depth=16).tocsr()
        save_npz(f'{MODEL_DIR}/cluster_mat.npz', cluster_mat)
        embs = embs.detach().cpu().numpy()

    del embs
    gc.collect()

    if accelerator.is_main_process:
        print('Updating clustered train order...')
        cmat = cluster_mat[np.random.permutation(cluster_mat.shape[0])]
        train_bs[:] = np.array([b.nnz for b in cmat])
        train_order[:] = cmat.indices

accelerator.wait_for_everyone()

for epoch in range(init_ep, args.epochs+1):
    start_time = time.time()
    total_loss, lf = 0., 0.
    snet.train()
    torch.set_grad_enabled(True)
    accelerator.print(f"Started epoch {epoch} at {time.ctime(start_time)}")
    pbar = tqdm(train_loader, disable=not accelerator.is_main_process)
    
    for data in pbar: #train_loader:
        optimizer.zero_grad()
        batch_size = data['batch_size']
        doc_embs, label_embs = snet(data['doc_ii'], data['doc_am'], data['lbl_ii'], data['lbl_am'])
        batch_yy = data["selection"]
        
        lf += torch.mean(torch.sum(batch_yy, dim=1))
        
        if args.query_loss:
            loss_l = get_trip_loss(batch_yy, doc_embs, label_embs, criterion, epoch)
            shuf = torch.randperm(label_embs.shape[0])
            loss_q = get_trip_loss(batch_yy[shuf].T, label_embs[shuf], doc_embs, criterion, epoch)
            loss = loss_l + loss_q
        else:
            loss = get_trip_loss(batch_yy, doc_embs, label_embs, criterion, epoch)
        
        pbar.set_description(f"Epoch: {epoch}, LL: {loss_l.item():.6f}, QL: {loss_q.item():.6f}")
#        pbar.set_description(f"Epoch: {epoch}, LL: {loss_l.item():.6f}, QL: {loss_q.item():.6f}, PL: {loss_p.item():.6f}")
        
        accelerator.backward(loss)
        optimizer.step()
        scheduler.step()    
        total_loss += loss.detach()
        
    dist.all_reduce(total_loss, op=dist.ReduceOp.AVG)    
    dist.all_reduce(lf, op=dist.ReduceOp.AVG)    
    
    accelerator.save_state(f"{MODEL_DIR}/model_state_latest.pt")
    accelerator.print(f"Latest model state saved.")
    accelerator.print(f"Epoch {epoch} took {(time.time() - start_time):.2f} seconds.")
    accelerator.print(f"Epoch loss = {total_loss.item()/len(train_loader)}, Avg Pos Lbl: {lf/len(train_loader)}")

    if epoch >= args.cl_start:
        if (epoch - args.cl_start) % args.cl_update == 0:
            accelerator.print(f'Started creating updated label text embeddings at {time.ctime()}')            
            embs = get_updated_embeddings(accelerator, tokenization_folder, "lbl", trn_X_Y.shape[1], snet, args.max_length, 64)

            if accelerator.is_main_process:
                embs = embs[train_dataset.valid_labels]
                embs = torch.FloatTensor(embs).to(DEVICE)
                print(f'Label embeddings created at {time.ctime()}')
#                tree_depth = int(np.ceil(np.log(embs.shape[0] / args.cl_size) / np.log(2))) + 1
#                print(f"Updating cluster matrix with tree depth = {tree_depth}")
                cluster_mat = cluster_dense_embs(embs, DEVICE, tree_depth=16).tocsr()
                save_npz(f'{MODEL_DIR}/cluster_mat.npz', cluster_mat)
                embs = embs.detach().cpu().numpy()

            del embs
            gc.collect()
        
        if accelerator.is_main_process:    
            print('Updating clustered train order...')
            cmat = cluster_mat[np.random.permutation(cluster_mat.shape[0])]
            train_bs[:] = np.array([b.nnz for b in cmat])
            train_order[:] = cmat.indices
    
    elif accelerator.is_main_process:
        print('Shuffling train order...')
        train_order[:] = np.random.permutation(len(train_dataset))

    accelerator.wait_for_everyone()
    
if(args.save_model == 1):
    accelerator.wait_for_everyone()
    unwrapped_snet = accelerator.unwrap_model(snet)
    accelerator.save(unwrapped_snet.state_dict(), f"{MODEL_DIR}/state_dict.pt")
    print(f"Saved model state_dict after {epoch} epochs.")

if accelerator.is_main_process:
    clean_intermediate_files(MODEL_DIR, "done")


