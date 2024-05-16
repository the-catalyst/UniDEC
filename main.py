import os
import math
import torch
import random
import argparse
import numpy as np
import scipy.sparse as sp
from torch.utils.data import DataLoader
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import set_seed, ProjectConfiguration

from data.data_utils import *
from data.XMLDataset import *
import Runner
import Runner_multiGPU 
from models.SupConDR import SupConDR
from models.UniDEC import UniDEC
from models.llm import LLM
from dense_clustering import cluster_dense_embs
import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')

def main(params):

    ddp_handler = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(kwargs_handlers=[ddp_handler], even_batches=False, mixed_precision='bf16')
    
    params.model_dir = os.path.join(os.getcwd(), 'models', params.encoder, params.dataset, params.version)
    if not os.path.exists(params.model_dir):
        os.makedirs(params.model_dir)
    accelerator.print(f'Saving Model to: {params.model_dir}')
    params.device = accelerator.device

    set_seed(params.seed)

    accelerator.print(f"Initialized seed to {params.seed}")
    params.num_proc = accelerator.num_processes

    params.data_path = os.path.join(params.data_dir, params.dataset)
    accelerator.print(f"Loading {params.pre_trained_model} tokenized data")
    X_trn, Y_trn, X_tst, Y_tst, X_lbl, inv_prop = create_data(params) if params.create_data else load_data(params)
    params.num_labels = Y_trn.shape[1]

    train_dataset = QCDataset(X_trn, X_lbl, Y_trn, params)
    train_order_fname = f"{params.model_dir}/train_order.dat"
    train_bs_fname = f"{params.model_dir}/train_batch_size.dat"

    if accelerator.is_main_process:
        if os.path.exists(train_order_fname) and len(params.load_model) != 0:
            # If loading model, then it is either to continue training or do inference. Regardless, load the previous train_order
            accelerator.print("Loading existing training order")
            train_order = np.memmap(train_order_fname, dtype=np.int32, mode='r+', shape=(len(train_dataset),))
            train_bs = np.memmap(train_bs_fname, dtype=np.int32, mode='r+')
            try:
                cluster_mat = sp.load_npz(f"{params.model_dir}/cluster_mat.npz")
            except:
                cluster_mat = None
        
        else:
            # Only create a new one if you are not loading a model
            accelerator.print("Creating new training order")
            embs = torch.rand(Y_trn.shape[0], 64).to(params.device)
            # embs = torch.from_numpy(np.load(params.model_dir + '/doc_embs.npy')) #.to(DEVICE)
            cluster_mat = cluster_dense_embs(embs, device=params.device, tree_depth=int(math.log(Y_trn.shape[0]/params.batch_size, 2)))
            embs = embs.detach().cpu().numpy()
            del embs
            cmat = cluster_mat[np.random.permutation(cluster_mat.shape[0])]
            batch_size = [batch.nnz for batch in cmat]  
            train_bs = np.memmap(train_bs_fname, dtype=np.int32, mode='w+', shape=(len(batch_size),))
            train_bs[:] = batch_size
            train_order = np.memmap(train_order_fname, dtype=np.int32, mode='w+', shape=(len(train_dataset),))
            train_order[:] = cmat.indices
    else:
        train_order, train_bs, cluster_mat = None, None, None

    accelerator.wait_for_everyone()

    train_dl = DataLoader(dataset = train_dataset, num_workers=4, collate_fn=train_dataset.collate_fn, pin_memory=True, 
                                batch_sampler=BatchSampler(MySampler(train_dataset, train_order_fname), train_bs_fname, False))

    test_ds, label_ds, doc_ds = XMLTestDataset(X_tst, Y_tst, params.data_path), DocDataset(X_lbl), DocDataset(X_trn)
    
    test_dl = DataLoader(dataset = test_ds, batch_size=4*params.batch_size, shuffle=False, 
                                num_workers=4, collate_fn=test_ds.collate_fn, pin_memory=True)

    label_bs = 8192 if params.pre_trained_model != "phi3" else 512
    label_dl = DataLoader(dataset = label_ds, batch_size=label_bs, shuffle=False, 
                                num_workers=4, collate_fn=label_ds.collate_fn, pin_memory=True)
    
    doc_dl = DataLoader(dataset = doc_ds, batch_size=4*params.batch_size, shuffle=False, 
                                num_workers=4, collate_fn=doc_ds.collate_fn, pin_memory=True)

    model = globals()[params.encoder](params)

    if params.num_proc > 1:
        runner = Runner_multiGPU.Runner([train_dl, test_dl, label_dl, doc_dl], accelerator, inv_prop, [train_order, train_bs, cluster_mat], params)    
    else:
        runner = Runner.Runner([train_dl, test_dl, label_dl, doc_dl], accelerator, inv_prop, [train_order, train_bs, cluster_mat], params)
    runner.train(model, params) 
    # accelerator.terminate_process


if __name__ == '__main__':
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    # ------------------------ Params -------------------------------------------------------------------------------
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--data-dir', type=str, default="/nfs/data/skharbanda/", help='data directory')
    parser.add_argument('--ds', dest='dataset', type=str, default="LF-AmazonTitles-131K", help='dataset name')
    parser.add_argument('--version', type=str, default='', help='model name')
    parser.add_argument('--lm', dest='load_model', type=str, default="", help='model to load')
    parser.add_argument('--test', action='store_true', help='Testing mode or training mode')
    parser.add_argument('--seed', type=int, default=29)

    parser.add_argument('--encoder', type=str, default='UniDEC') 
    parser.add_argument('--pre-trained-model', type=str, default='distilbert')
    parser.add_argument('--hd', dest='hidden_dims', type=int, default=384, help='hidden layer dimension')
    parser.add_argument('--cd', dest='contrastive_dims', type=int, default=384, help='contrastive dimension')
    parser.add_argument('--loss-lambda', type=float, default=0.5)
    parser.add_argument('--bs', dest='batch_size', type=int, default=1024, help='Size of minibatch, changing might result in latent layer variance overflow')
    parser.add_argument('--lr', dest='lr', type=float, default=1e-4, help='Learning Rate')
    parser.add_argument('--ep', dest='num_epochs', type=int, default=150, help='Number of epochs for training')
    parser.add_argument('--eval-step', type=int, default=5, help='Evaluate after this many epochs')
    parser.add_argument('--temp', type=float, default = 18.)

    parser.add_argument('--score-fusion', action='store_true')
    parser.add_argument('--fill-batch', action='store_true')
    parser.add_argument('--DE-loss', default='supcon')
    parser.add_argument('--CLF-loss', default=None)
    parser.add_argument('--add-dual-loss', action='store_true')
    parser.add_argument('--add-dual-clf-loss', action='store_true')
    parser.add_argument('--create-data', action='store_true', help='Create Data or load data')
    parser.add_argument('--shortlist-size', type=int, default = 100, help = 'ANNS Shortlist Size')

    #In-batch Clustering params
    parser.add_argument('--num-pos', type=int, default = 3)
    parser.add_argument('--update-pos', type=int, default = -1)
    parser.add_argument('--num-negs', type=int, default = 6)
    parser.add_argument('--rebatch', action = 'store_true')
    parser.add_argument('--re-hnm', action = 'store_true')
    parser.add_argument('--add-bce-loss', action = 'store_true')
    parser.add_argument('--label-pool-size', type=int, default=4000, help='Learning Rate')
    parser.add_argument('--fill-batch-gap', type=int, default=100, help='Learning Rate')

    parser.add_argument('--cl-start', type=int, default=5, help='Epoch to start using in-batch clustering')
    parser.add_argument('--cl-update', type=int, default=5, help='Num epochs between in-batch reclustering')

    params = parser.parse_args()
    main(params)

# python
