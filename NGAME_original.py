

"""
Insert example useage here
"""

import os
import argparse
import numpy as np
import math
import random
import time
from scipy.sparse import csr_matrix, save_npz, load_npz
from tqdm import tqdm
import functools
from collections import defaultdict
import sys
import pandas as pd
import numba as nb

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data
from torch.utils.data import Sampler
import torch.multiprocessing as mp
from torch.autograd import Function
from sklearn.preprocessing import normalize
from torch.optim import Optimizer
from tqdm.autonotebook import tqdm, trange
import transformers
import torch.nn.functional as F
import sentence_transformers
from transformers import AutoTokenizer, BertModel, BertConfig
from accelerate import Accelerator, DistributedDataParallelKwargs
import inspect
#import apex
from multiprocessing import Process
import wandb

from loss import *
from utils import *
from xclib.data import data_utils

pd.options.display.float_format = "{:,.2f}".format

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning) 
warnings.simplefilter('ignore')

parser = argparse.ArgumentParser()

parser.add_argument("-e", "--epochs", type=int, help="The number of epochs to run for", default=600)
parser.add_argument("-b", "--batch-size", type=int, help="The batch size", default=4096)
parser.add_argument("-m", "--margin", type=float, help="Margin below which negative labels are not penalized", default=1.0)
parser.add_argument("-lr", type=float, help="Learning rate", default=0.0002)
parser.add_argument("-A", type=float, help="The propensity factor A" , default=0.55)
parser.add_argument("-B", type=float, help="The propensity factor B", default=1.5)
parser.add_argument("--save-model", type=int, help="Should the model be saved", default=0)
parser.add_argument("--save-interval", type=int, help="model be saved after this interval", default=5000)
parser.add_argument("--data-dir", type=str, required=True, help="Data directory path - with {trn,tst}_X.txt, {trn,tst}_X_Y.txt and Y.txt")
parser.add_argument("--file-type", type=str, required=False, help="File type txt/npz", default="txt")
parser.add_argument("--version", type=str, help="Version of the run", default="0")
parser.add_argument("--filter-labels-test", type=int, help="Whether to filter labels at validation time", default=0)
parser.add_argument("--eval-interval", type=int, help="The numbers of epochs between acc evalulation", default=30)
parser.add_argument("--num_violators", type=str2bool, help="Should average number of violators be printed", default=True)
parser.add_argument("--loss-type", type=str, help="Squared or sqrt", default='vanilla')
parser.add_argument("--max-length", type=int, help="Max length for tokenizer", default=64)
parser.add_argument("--num-negatives", type=int, help="Number of negatives to use", default=1)
parser.add_argument("--tokenizer-type", type=str, help="Tokenizer to use", default="bert-base-uncased")
parser.add_argument("--encoder-name", type=str, help="Encoder to use", default="msmarco-distilbert-base-v3")
parser.add_argument("--transform-dim", type=int, help="Transform bert embeddings to size", default=-1)
parser.add_argument("--cl-size", type=int, help="cluster size", default=32)
parser.add_argument("--cl-start", type=int, help="epoch at which clustering starts", default=999999)
parser.add_argument("--cl-update", type=int, help="epoch interval after which clusters are updated", default=5)
parser.add_argument("--stale-epoch", type=int, help="epoch interval to wait for clustering to happen", default=1)
parser.add_argument("--resume-training", type=str2bool, help="whether to resume training from checkpoint", default=True)
parser.add_argument("--saved-checkpoint", type=str, help="Saved checkpoint path", default="Null")
parser.add_argument("--project", type=str, help="project name", default="NGAME")
parser.add_argument("--double-clsize-at", type=str, help="comma separated epochs at which cluster size is doubled",default="50,100,150,200")

"""
==================Dataset, DataSampler, CollateFunction, DataLoader========================
"""

def _collate_fn(batch, max_len):
    batch_size = len(batch)
    random_pos_indices = np.array([x[3] for x in batch]).flatten()
    _, rand_pidx = np.unique(random_pos_indices, return_index=True)
    random_pos_indices = random_pos_indices[rand_pidx]

    batch_lbl_ii = np.zeros((batch_size, max_len), dtype=np.int32)
    batch_lbl_am = np.zeros((batch_size, max_len), dtype=np.int32)
    batch_doc_ii = np.zeros((batch_size, max_len), dtype=np.int32)
    batch_doc_am = np.zeros((batch_size, max_len), dtype=np.int32)
    batch_index = np.zeros((batch_size,), dtype=np.int32)
    batch_selection = np.zeros((batch_size, len(random_pos_indices)), dtype=np.float32)
    
    for i, item in enumerate(batch):
        batch_lbl_ii[i] = item[0]        
        batch_lbl_am[i] = item[1]
        batch_doc_ii[i] = item[4]
        batch_doc_am[i] = item[5]
        batch_index[i] = item[6]
        batch_selection[i] = np.isin(random_pos_indices, item[2]).astype(np.float32)

    batch_doc_ii, batch_doc_am = batch_doc_ii[rand_pidx], batch_doc_am[rand_pidx]
    return batch_lbl_ii, batch_lbl_am, batch_doc_ii, batch_doc_am, batch_selection, batch_index

def collate_fn(batch):
    batch_data = {}
    batch_size = len(batch)
    batch_data['batch_size'] = torch.tensor(batch_size, dtype=torch.int32)
    
    batch_lbl_ii, batch_lbl_am, batch_doc_ii, batch_doc_am, batch_selection, batch_index = _collate_fn(batch, args.max_length)
    batch_lbl_max_len = np.max(np.sum(batch_lbl_am, axis=1))
    batch_lbl_ii, batch_lbl_am = batch_lbl_ii[:, :batch_lbl_max_len], batch_lbl_am[:, :batch_lbl_max_len]
    batch_doc_max_len = np.max(np.sum(batch_doc_am, axis=1))
    batch_doc_ii, batch_doc_am = batch_doc_ii[:, :batch_doc_max_len], batch_doc_am[:, :batch_doc_max_len]

    # vector storing the indices of words in this document
    batch_data['lbl_ii'] = torch.from_numpy(batch_lbl_ii)
    batch_data['lbl_am'] = torch.from_numpy(batch_lbl_am)
    batch_data['doc_ii'] = torch.from_numpy(batch_doc_ii)
    batch_data['doc_am'] = torch.from_numpy(batch_doc_am)
    batch_data['selection'] = torch.from_numpy(batch_selection)
    batch_data['batch_index'] = torch.squeeze(torch.from_numpy(batch_index))
    
    return batch_data


class Dataset(torch.utils.data.Dataset):
    def __init__(self, tokenization_folder, X_Y, tokenizer, max_len):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.labels = X_Y
        
        self.valid_labels = np.where(np.ravel(np.sum(self.labels.astype(np.bool), axis=0)) > 0)[0]
        print("==> #valid labels is: {}".format(len(self.valid_labels))) 
        
        self.X_input_ids = np.memmap(f"{tokenization_folder}/trn_doc_input_ids.dat", mode='r', shape=(X_Y.shape[0], max_len), dtype=np.int64)
        self.X_attention_mask = np.memmap(f"{tokenization_folder}/trn_doc_attention_mask.dat", mode='r', shape=(X_Y.shape[0], max_len), dtype=np.int64)
        
        self.Y_input_ids = np.memmap(f"{tokenization_folder}/lbl_input_ids.dat", mode='r', shape=(X_Y.shape[1], max_len), dtype=np.int64)
        self.Y_attention_mask = np.memmap(f"{tokenization_folder}/lbl_attention_mask.dat", mode='r', shape=(X_Y.shape[1], max_len), dtype=np.int64)
        
        self._labels = self.labels[:, self.valid_labels].T.tocsr()
        
    def __getitem__(self, index):
        """Get a label at index"""
        # Get a randomly sampled positive data point
        pos_indices = self._labels[index].indices
        pos_ind = np.random.choice(pos_indices)
        
        return (self.Y_input_ids[self.valid_labels[index]], self.Y_attention_mask[self.valid_labels[index]], 
                pos_indices, pos_ind, self.X_input_ids[pos_ind], self.X_attention_mask[pos_ind], index)
   
    def __len__(self):
        return len(self.valid_labels)

class MySampler(Sampler[int]):
    data_source: Sized

    def __init__(self, data_source, fname):
        self.data_source = data_source
        self.order = np.memmap(fname, dtype='int32', mode='r', shape=(len(data_source),))
        assert len(self.order) == len(self.data_source)

    def __iter__(self):
        return iter(self.order)

    def __len__(self) -> int:
        return len(self.data_source)

class LabelDataset(torch.utils.data.Dataset):
    def __init__(self, tokenization_folder, prefix, num_Z, max_len):
        self.num_Z = num_Z
        self.input_ids = np.memmap(f"{tokenization_folder}/{prefix}_input_ids.dat", mode='r', shape=(num_Z, max_len), dtype=np.int64)
        self.attention_mask = np.memmap(f"{tokenization_folder}/{prefix}_attention_mask.dat", mode='r', shape=(num_Z, max_len), dtype=np.int64)
    
    def __getitem__(self, index):
        return (index, torch.from_numpy(self.input_ids[index]), torch.from_numpy(self.attention_mask[index]))
    
    def __len__(self):
        return self.num_Z

def collate_fn_label(batch):
    batch_data = {}
    batch_size = len(batch)
    batch_data['batch_size'] = torch.tensor(batch_size, dtype=torch.int32)
    
    batch_data['indices'] = torch.LongTensor([item[0] for item in batch])
    batch_data['ii'] = torch.vstack([item[1] for item in batch])
    batch_data['am'] = torch.vstack([item[2] for item in batch])

    return batch_data

"""=============================================Network====================================="""
class STransformerInputLayer(nn.Module):
    def __init__(self, transformer='roberta-base'):
        super(STransformerInputLayer, self).__init__()
        if isinstance(transformer, str):
            self.transformer = sentence_transformers.SentenceTransformer(transformer)
        else:
            self.transformer = transformer

    def forward(self, data):
        sentence_embedding = self.transformer(data)['sentence_embedding']
        return sentence_embedding

class CustomEmbedding(torch.nn.Module):
    def __init__(self, encoder_name, transform_dim):
        super(CustomEmbedding, self).__init__()
        self.encoder = STransformerInputLayer(sentence_transformers.SentenceTransformer(encoder_name))
        self.transform_dim = transform_dim
        if(self.transform_dim != -1):
            self.transform = nn.Linear(self.encoder.transformer[1].word_embedding_dimension, self.transform_dim)
    
    def forward(self, input_ids, attention_mask):
        if(self.transform_dim != -1):
            return self.transform(self.encoder({'input_ids': input_ids, 'attention_mask': attention_mask}))
        else:
            return self.encoder({'input_ids': input_ids, 'attention_mask': attention_mask})

class SiameseNetwork(torch.nn.Module):
    def __init__(self, encoder_name, transform_dim, device):
        super(SiameseNetwork, self).__init__()
        self.embedding_labels = CustomEmbedding(encoder_name, transform_dim)
        self.device = device
    
    def bert_fts_batch_to_tensor(input_ids, attention_mask, device):
        maxlen = attention_mask.sum(axis=1).max()
        return {'input_ids': torch.LongTensor(input_ids[:, :maxlen]).to(device), 
                'attention_mask': torch.LongTensor(attention_mask[:, :maxlen]).to(device)}

    def encode_document(self, doc_input_ids, doc_attention_mask):
        return F.normalize(self.embedding_labels(doc_input_ids.to(self.device), doc_attention_mask.to(self.device)))

    def encode_label(self, lbl_input_ids, lbl_attention_mask):
        return F.normalize(self.embedding_labels(lbl_input_ids.to(self.device), lbl_attention_mask.to(self.device)))
    
    def forward(self, doc_input_ids, doc_attention_mask, lbl_input_ids, lbl_attention_mask):
        if(doc_input_ids is None):
            return self.encode_label(lbl_input_ids, lbl_attention_mask)
        elif(lbl_input_ids is None):
            return self.encode_document(doc_input_ids, doc_attention_mask)
        document_embeddings = self.encode_document(doc_input_ids, doc_attention_mask)
        label_embeddings = self.encode_label(lbl_input_ids, lbl_attention_mask)
        total_embeddings = torch.cat([document_embeddings, label_embeddings], dim=0)
        return total_embeddings 

@timeit
def get_embeddings_updated(accelerator, tokenization_folder, prefix, num_Z, model, tokenizer, max_len, transform_dim, bsz=2000):
    input_ids = np.memmap(f"{tokenization_folder}/{prefix}_input_ids.dat", mode='r', shape=(num_Z, max_len), dtype=np.int64)
    attention_mask = np.memmap(f"{tokenization_folder}/{prefix}_attention_mask.dat", mode='r', shape=(num_Z, max_len), dtype=np.int64)
    
    data_loader = torch.utils.data.DataLoader(
        dataset=LabelDataset(tokenization_folder, prefix, num_Z, max_len),
        batch_size=bsz,
        collate_fn = collate_fn_label,
        shuffle=False
        )
    if transform_dim!=-1:
        embeddings = np.zeros((num_Z, transform_dim), dtype=np.float32)
    else:
        embeddings = np.zeros((num_Z, 768), dtype=np.float32)
        
    data_loader = accelerator.prepare(data_loader)
    pbar = tqdm(enumerate(data_loader, 0), disable=not accelerator.is_main_process, total=len(data_loader))

    with evaluating(model), torch.no_grad():
        for i, batch in pbar:
            output = model(batch["ii"], batch["am"], None, None)
            output = accelerator.gather(output)
            indices = accelerator.gather(batch["indices"])
            
            out = output.cpu().numpy()
            embeddings[indices.cpu().numpy()] = out 
        
    return embeddings

"""==========================================Main============================================="""

args = parser.parse_args()

MODEL_DIR = os.path.join(args.data_dir, "BXC", args.version)
os.makedirs(MODEL_DIR, exist_ok=True)
A = args.A
B = args.B
change_cluster_size_at = set([int(v) for v in (args.double_clsize_at).split(',')])

run = wandb.init(
        project=args.project + "_" + args.version,
        group="DDP",  # all runs for the experiment in one group
    )

ddp_handler = DistributedDataParallelKwargs(find_unused_parameters=True)
accelerator = Accelerator(kwargs_handlers=[ddp_handler])
DEVICE = accelerator.device

accelerator.print(f"==> data_dir = {args.data_dir}")
last_cuda_device = f"cuda:{torch.cuda.device_count()-1}"
accelerator.print("==> Loading Training Files ...")

if(args.file_type == "txt"):
    trn_X_Y = data_utils.read_sparse_file(f'{args.data_dir}/trn_X_Y.txt')
elif(args.file_type == "npz"):
    trn_X_Y = load_npz(f'{args.data_dir}/trn_X_Y.npz')

if(args.eval_interval != -1):
    if(args.file_type == "txt"):
        tst_X_Y = data_utils.read_sparse_file(f'{args.data_dir}/tst_X_Y.txt')
    elif(args.file_type == "npz"):
        tst_X_Y = load_npz(f'{args.data_dir}/tst_X_Y.npz')

if(args.eval_interval != -1 and args.filter_labels_test == 1):
    # create filter data
    temp = [line.strip().split() for line in open("{}/filter_labels_test.txt".format(args.data_dir), "r").readlines()]
    removed = defaultdict(list)
    for x in temp:
        removed[int(float(x[0]))].append(int(float(x[1])))
    removed = dict(removed)
    del(temp)

    tst_exact_remove = {i: removed.get(i, []) for i in range(trn_X_Y.shape[0])}
    accelerator.print("==> len(tst_exact_remove) =", len(tst_exact_remove))
else:
    tst_exact_remove = {i: [] for i in range(trn_X_Y.shape[0])}


tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_type, do_lower_case=True)

tokenization_folder = os.path.join(args.data_dir, f"{args.tokenizer_type}-{args.max_length}")

if(not(os.path.exists(tokenization_folder))):
    accelerator.print("Please create tokenization memmaps for this dataset using CreateTokenizedFiles.py as a one time effort")
    sys.exit(0)

accelerator.print("==> Creating Dataloader ...")

train_dataset = Dataset(
    tokenization_folder,
    trn_X_Y,
    tokenizer, 
    args.max_length
    )

train_order_fname = f"{tokenization_folder}/train_order.dat"
if accelerator.is_main_process:
    train_order = np.memmap(train_order_fname, dtype='int32', mode='w+', shape=(len(train_dataset),))
    train_order[:] = np.random.permutation(len(train_dataset))

accelerator.wait_for_everyone()

train_loader = torch.utils.data.DataLoader(
    train_dataset,
    num_workers=6,
    collate_fn=collate_fn,
    batch_sampler=torch.utils.data.sampler.BatchSampler(MySampler(train_dataset, train_order_fname), args.batch_size, False))

label_loader = torch.utils.data.DataLoader(
    LabelDataset,
    num_workers=6,
    collate_fn=collate_fn_label,
    shuffle=False,
)

accelerator.print("==> Creating Model, Optimizer, Scheduler ...")

snet = SiameseNetwork(args.encoder_name, args.transform_dim, DEVICE)
snet.to(DEVICE)

if args.loss_type == 'squared':
    criterion = SquaredTripletMarginLoss(margin=args.margin, num_violators=args.num_violators)
elif args.loss_type == 'sqrt':
    criterion = SqrtTripletMarginLoss(margin=args.margin)
elif args.loss_type == 'ohnm':
    criterion = TripletMarginLossOHNM(margin=args.margin, k=args.num_negatives, num_violators=args.num_violators)
elif args.loss_type == "vanilla":
    if(args.num_negatives == 1):
        criterion = TripletMarginLoss(margin=args.margin, num_violators=args.num_violators)
    else:
        criterion = TripletMarginLossMultNeg(margin=args.margin, num_negatives=args.num_negatives, num_violators=args.num_violators)

optimizer = transformers.AdamW([param for name, param in snet.named_parameters()], **{'lr': args.lr, 'eps': 1e-06, 'weight_decay': 0.01})

#optimizer =  apex.optimizers.FusedAdam([param for name, param in snet.named_parameters()], **{'lr': args.lr, 'eps': 1e-06, 'weight_decay': 0.01})

t_total = len(train_loader) * args.epochs
completed_epoch = -1
scheduler = transformers.get_linear_schedule_with_warmup(optimizer, num_warmup_steps=100, num_training_steps=t_total)

if args.resume_training:
    ckpoint = torch.load(MODEL_DIR + "/" + args.saved_checkpoint)
    snet.load_state_dict(ckpoint['model'])
    optimizer.load_state_dict(ckpoint['optimizer'])
    scheduler.load_state_dict(ckpoint['scheduler'])
    completed_epoch = ckpoint['epoch']
    accelerator.print(ckpoint['optimizer'])
    accelerator.print("Resuming training from checkpoint {} at epoch {}".format(args.saved_checkpoint, completed_epoch))

snet, optimizer, train_loader, label_loader, scheduler = accelerator.prepare(snet, optimizer, train_loader, label_loader, scheduler)

"""=========================================Training Loop======================================"""

start_time = time.time()
val_time = 0
n_iter = 0
stale_epoch = args.stale_epoch
checkpoints = Checkpoints(MODEL_DIR)


for epoch in range(completed_epoch + 1, args.epochs):
    epoch_start_time = time.time()    
    snet.train()
    torch.set_grad_enabled(True)
    pbar = tqdm(enumerate(train_loader, 0), disable=not accelerator.is_main_process)
    total_violators = 0
    batch_iters = 0
    total_loss = 0

    for i, data in pbar:
        snet.zero_grad()
        batch_size = data['batch_size'].item()

        total_embeddings = snet(data['doc_ii'], data['doc_am'], data['lbl_ii'], data['lbl_am'])
        doc_embeddings, label_embeddings = torch.chunk(total_embeddings, 2, dim=0)
             
        selection = (1 - data["selection"])
        similarities = torch.min(label_embeddings @ doc_embeddings.T, selection.to(DEVICE))
        _, indices = torch.topk(similarities, largest=True, dim=1, k=args.num_negatives)
        indices = indices.transpose(0, 1).flatten()
        hard_negative_embeddings = doc_embeddings[indices]

        if args.num_violators:
            loss, violators = criterion(label_embeddings, doc_embeddings, hard_negative_embeddings) 
            total_violators += violators           
            pbar.set_description("epoch: {}, loss: {:5e}, viol: {}".format(epoch, loss.item(), violators))
            wandb.log({'loss': loss.item(), 'violators': violators})
        else:
            loss = criterion(label_embeddings, doc_embeddings, hard_negative_embeddings) 
            pbar.set_description(f"epoch: {epoch}, loss: {loss.item()}")
            wandb.log({'loss': loss.item()})

        total_loss += loss
        accelerator.backward(loss)
        optimizer.step()
        scheduler.step()
        n_iter += 1       

        if n_iter % args.save_interval == 0:
            if args.save_model == 1:
                checkpoints.ModelCheckpointSave(accelerator, snet, optimizer, scheduler, loss, epoch, n_iter)


    if epoch >= args.cl_start:
        if epoch in change_cluster_size_at:
            args.cl_size *= 2
            accelerator.print(f"==> Will use a cluster size of: {args.cl_size}")


    if ((((completed_epoch - args.cl_start + stale_epoch) % args.cl_update < (completed_epoch - args.cl_start) % args.cl_update) and epoch == completed_epoch + 1) or ((epoch - args.cl_start + stale_epoch) % args.cl_update == 0)):
        embs = get_embeddings_updated(accelerator, tokenization_folder, "lbl", tst_X_Y.shape[1], snet, tokenizer, args.max_length, args.transform_dim)
        embs = embs[train_dataset.valid_labels]

        if accelerator.is_main_process:
            tree_depth = int(np.ceil(np.log(embs.shape[0] / args.cl_size) / np.log(2))) + 1
            pool = ThreadPool(processes=1)
            async_result = pool.apply_async(cluster_dense_embs,(embs, 'cpu', tree_depth) )
    
    accelerator.wait_for_everyone()

    if  (epoch - args.cl_start) % args.cl_update == 0:
        if accelerator.is_main_process:
            cluster_mat = async_result.get()
            pool.close()
            accelerator.print('==> Updating cluster mat ...')
            del embs
            gc.collect()

    if epoch > math.floor((completed_epoch + 1 - args.cl_start)/args.cl_update + 1) * args.cl_update + args.cl_start:
        if accelerator.is_main_process:                      
            accelerator.print('==> Updating train order ...')
            cmat = cluster_mat[np.random.permutation(cluster_mat.shape[0])]
            train_order[:] = cmat.indices
    else:
        if accelerator.is_main_process:
            train_order[:] = np.random.permutation(len(train_dataset))

    accelerator.wait_for_everyone()
       
    if (args.eval_interval != -1 and ((epoch % args.eval_interval == 0) or (epoch == args.epochs - 1) or (epoch == completed_epoch + 1))):

        label_embeddings = get_embeddings_updated(accelerator, tokenization_folder, "lbl", tst_X_Y.shape[1], snet, tokenizer, args.max_length, args.transform_dim)
        tst_doc_embeddings = get_embeddings(tokenization_folder, "tst_doc", tst_X_Y.shape[0], snet, tokenizer, args.max_length)

        if accelerator.is_main_process:
            accelerator.print("==> Doing ANNS prediction ...")

            predictions_emb, valid_indices = get_mips_predictions_exact(label_embeddings, tst_doc_embeddings, 200, last_cuda_device)

            if(args.filter_labels_test == 1):
                acc_emb = evaluate_with_filter(
                    trn_X_Y[:, valid_indices], tst_X_Y[:, valid_indices], predictions_emb, tst_exact_remove, valid_indices, 100, A, B)
                acc_df, r = get_df(acc_emb)
                accelerator.print(acc_df, "\n(Embedding) Epoch {}: & recall: {:.2f}".format(epoch, r))
                wandb.log({'Recall': r})
                wandb.log({'Precision': wandb.Table(dataframe=acc_df)})
            else:
                acc_emb = evaluate(trn_X_Y[:, valid_indices], tst_X_Y[:, valid_indices], predictions_emb, 100, A, B)
                acc_df, r = get_df(acc_emb)
                accelerator.print(acc_df, "\n(Embedding) Epoch {}: & recall: {:.2f}".format(epoch, r))
                wandb.log({'Recall': r})
                wandb.log({'Precision': wandb.Table(dataframe=acc_df)})
            
        accelerator.wait_for_everyone()
                
    epoch_end_time = time.time()
    accelerator.print("==> Total time for epoch {} : {:.4f}".format(epoch, epoch_end_time - epoch_start_time))
    avg_loss = total_loss / len(train_loader)
    avg_violators = total_violators / len(train_loader)
    accelerator.print("==> Epoch {} : avg_loss = {}, avg_violators = {}".format(epoch, avg_loss, avg_violators))
    wandb.log({'avg_loss': avg_loss, 'avg_violators': avg_violators})
    if args.save_model == 1:
        checkpoints.ModelCheckpointSave(accelerator, snet, optimizer, scheduler, loss, epoch, n_iter)

if accelerator.is_main_process:
    pool.close()
end_time = time.time()
wandb.finish()

accelerator.print("==> Total time for all epochs", end_time - start_time)
if(args.save_model == 1):
    accelerator.wait_for_everyone()
    unwrapped_snet = accelerator.unwrap_model(snet)
    accelerator.save(unwrapped_snet.state_dict(), f"{MODEL_DIR}/state_dict.pt")

    with open(f"{MODEL_DIR}/executed_script.py", "w") as fout:
        print(inspect.getsource(sys.modules[__name__]), file=fout)
    with open(f"{MODEL_DIR}/executed_script_args.txt", "w") as fout:
        print(args, file=fout)

