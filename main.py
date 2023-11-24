import sys
sys.path.append('src/utils')
sys.path.append('src/data')
sys.path.append('src/models')

import torch
import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')
from torch.utils.data import DataLoader
import numpy as np
import os
import argparse
import random
import scipy.sparse as sp
from data_utils import *
from ShortXMLData import *
import Runner
from SupConXML import SupConXML
from GandalfXML import GandalfXML
from MoreSanityBERT import MoreSanityBERT
import transformers
from dense_clustering import cluster_dense_embs
import math

NUM_LABELS = {'LF-AmazonTitles-1.3M': 1305265, 'LF-WikiSeeAlsoTitles-320K': 312330, 'LF-AmazonTitles-131K': 131073, 'LF-WikiTitles-500K': 501070, 'AmazonTitles-670K': 670091}

def seed_everything(seed=29):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False

def main(params):

    seed_everything(params.seed)
    print(f"Initialized seed to {params.seed}")

    print("%"*100)
    print(params)
    print("%"*100)

    DEVICE = torch.cuda.current_device()

    params.model_dir = os.path.join(os.getcwd(), 'models', params.model_name, params.dataset)
    if not os.path.exists(params.model_dir):
        os.makedirs(params.model_dir)
    print(f'Saving Model to: {params.model_dir}')

    params.num_labels = NUM_LABELS[params.dataset]

    params.data_path = os.path.join(params.data_dir, params.dataset)
    x_train, trn_xy, x_test, tst_xy, x_label, trn_xy_pairs, inv_prop = create_data(params) if params.create_data else load_data(params)

    # train_dataset = XMLData(x_train, x_label, trn_xy, params)
    test_dataset = XMLData(x_test, x_label, tst_xy, params, mode='test')

    if params.qc_batch:
        train_dataset = QCDataset(x_train, x_label, trn_xy, params)
        train_order_fname = f"{params.model_dir}/train_order.dat"
        train_bs_fname = f"{params.model_dir}/train_batch_size.dat"

        if os.path.exists(train_order_fname) and len(params.load_model) != 0:
            # If loading model, then it is either to continue training or do inference. Regardless, load the previous train_order
            print("Loading existing training order")
            train_order = np.memmap(train_order_fname, dtype=np.int32, mode='r+', shape=(len(train_dataset),))
            train_bs = np.memmap(train_bs_fname, dtype=np.int32, mode='r+')
            try:
                cluster_mat = sp.load_npz(f"{params.model_dir}/cluster_mat.npz")
            except:
                cluster_mat = None
        else:
            # Only create a new one if you are not loading a model
            print("Creating new training order")
            embs = torch.rand(trn_xy.shape[0], 64).to(DEVICE)
            cluster_mat = cluster_dense_embs(embs, device=DEVICE, tree_depth=int(math.log(trn_xy.shape[0]/params.batch_size, 2)))
            embs = embs.detach().cpu().numpy()
            del embs
            cmat = cluster_mat[np.random.permutation(cluster_mat.shape[0])]
            batch_size = [batch.nnz for batch in cmat]  
            train_bs = np.memmap(train_bs_fname, dtype=np.int32, mode='w+', shape=(len(batch_size),))
            train_bs[:] = batch_size
            train_order = np.memmap(train_order_fname, dtype=np.int32, mode='w+', shape=(len(train_dataset),))
            train_order[:] = cmat.indices
        
        train_dl = DataLoader(dataset = train_dataset, num_workers=0, collate_fn=train_dataset.collate_fn, pin_memory=True, 
                                    batch_sampler=BatchSampler(MySampler(train_dataset, train_order_fname), train_bs_fname, False))

    else:
        train_dataset = ANCEDataset(x_train, x_label, trn_xy, trn_xy_pairs, params)
        train_order, train_bs, cluster_mat = None, None, None
        train_dl = DataLoader(dataset = train_dataset, batch_size = params.batch_size, shuffle = True, 
                                num_workers=4, collate_fn=train_dataset.collate_fn, pin_memory=True, drop_last=True)
    
    test_dl = DataLoader(dataset = test_dataset, batch_size=params.batch_size, shuffle=False, 
                                num_workers=4, collate_fn=test_dataset.collate_fn, pin_memory=True)

    label_dl = DataLoader(dataset = DocDataset(x_label), batch_size=params.batch_size, shuffle=False, 
                                num_workers=4, collate_fn=DocDataset.collate_fn, pin_memory=True)
    
    doc_dl = DataLoader(dataset = DocDataset(x_train), batch_size=params.batch_size, shuffle=False, 
                                num_workers=4, collate_fn=DocDataset.collate_fn, pin_memory=True)

    model = globals()[params.model](params, train_dl.dataset)
    
    print(model)
    print("%"*100, '\n')

    runner = Runner.Runner([train_dl, test_dl, label_dl, doc_dl], inv_prop, train_order, train_bs, cluster_mat, params)
    runner.train(model, params)    

if __name__ == '__main__':
    warnings.filterwarnings("ignore", category=FutureWarning)
    # ------------------------ Params -------------------------------------------------------------------------------
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--data-dir', type=str, default="./../Datasets/", help='data directory')
    parser.add_argument('--ds', dest='dataset', type=str, default="LF-AmazonTitles-131K", help='dataset name')
    parser.add_argument('--model-name', type=str, default='', help='model name')
    parser.add_argument('--lm', dest='load_model', type=str, default="", help='model to load')
    parser.add_argument('--test', action='store_true', help='Testing mode or training mode')
    
    parser.add_argument('--mb', dest='batch_size', type=int, default=512, help='Size of minibatch, changing might result in latent layer variance overflow')
    parser.add_argument('--lr', dest='lr', type=float, default=1e-4, help='Learning Rate')
    parser.add_argument('--ep', dest='num_epochs', type=int, default=150, help='Number of epochs for training')
    parser.add_argument('--eval-step', type=int, default=5, help='Evaluate after this many epochs')
    parser.add_argument('--meta-ep', dest='meta_epoch', type=int, default=10, help='Number of epochs for classic detach training')
    parser.add_argument('--meta-scale', type=int, default=2, help='Scaling factor for meta loss')

    parser.add_argument('--embed-type', type=str, default='msmarco-distilbert')
    parser.add_argument('--hd', dest='hidden_dims', type=int, default=384, help='hidden layer dimension')
    parser.add_argument('--cd', dest='contrastive_dims', type=int, default=128, help='contrastive dimension')
    parser.add_argument('--seq-len', type=int, default=20, help='max sequence length of a document')

    parser.add_argument('--topK', type=int, default = 800, help = 'Max clusters to be taken at test time')
    parser.add_argument('--train-topK', type=int, default = 20, help = 'Max clusters to be taken at train time')
    parser.add_argument('--test-topK', type=int, default = 1000, help = 'Max clusters to be taken at test time')
    parser.add_argument('--shortlist-size', type=int, default = 1000, help = 'Labels to consider for loss')
    parser.add_argument('--model', type=str, default='BERTEncoderOrg') #, choices=['InceptionXML', 'InceptionPlus', 'CondIncXML', 'SqeIncXML', 'BERTEncoder', 'BERTEncoderOrg', 'Astec'])
    parser.add_argument('--batch-on-labels', action='store_true')
    parser.add_argument('--qc-batch', action='store_true')
    
    # parser.add_argument('--filter_sizes', default=[4, 8, 16], nargs='+', help='number of filter sizes (could be a list of integer)', type=int)
    # parser.add_argument('--num_filters', help='number of filters (i.e. kernels) in CNN model', type=int, default=32)
    
    parser.add_argument('--embedding-dim', type=int, default=300)
    parser.add_argument('--cnt-scale', type=float, default=-1)
    parser.add_argument('--create-data', action='store_true', help='Create Data or load data')
    parser.add_argument('--seed', type=int, default=29)
    parser.add_argument('--sparse', action='store_true', help='Make embedding layers sparse')

    #In-batch Clustering params
    parser.add_argument('--cl-start', type=int, default=5, help='Epoch to start using in-batch clustering')
    parser.add_argument('--cl-update', type=int, default=5, help='Num epochs between in-batch reclustering')

    #Parabel Cluster params
    parser.add_argument('--cluster-name', default='clusters_eclare_sanity.pkl')
    parser.add_argument('--b-factors', default=[16], type=int, nargs='+')
    parser.add_argument('--cluster-method', default='AugParabel')
    parser.add_argument('--verbose-lbs', type=int, default=500)

    #Graph params
    parser.add_argument('--graph-name', default='graph_sanity.npz')
    parser.add_argument('--prune-max-dist', type=float, default=1.0)
    parser.add_argument('--p-reset', type=float, default=0.8)
    parser.add_argument('--walk-len', type=int, default=400)
    parser.add_argument('--graph-topk', type=int, default=10)

    parser.add_argument('--num-pos', type=int, default = 2)
    parser.add_argument('--num-negs', type=int, default = 3)
    parser.add_argument('--negs', type=str, choices = ['pool', 'top-k'], default = 'top-k')
    parser.add_argument('--margin', type=float, default = 0.3)
    parser.add_argument('--update-count', type=int, default = 1)
    parser.add_argument('--reattach-clf', type=int, default = 25)
    parser.add_argument('--stage', type=int, choices = [0, 1], help = '0 - only contrastive, 1 - both', default = 1)
    parser.add_argument('--ance', action = 'store_true')
    parser.add_argument('--random-ext-negs', action = 'store_true')
    parser.add_argument('--ance-ext-negs', action = 'store_true')
    parser.add_argument('--add-all-y', action = 'store_true')
    params = parser.parse_args()
    main(params)

# python
