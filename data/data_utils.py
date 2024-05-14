# from glove_utils import *  
# from torch.distributions import Beta
# import torch
# import torch.nn.functional as F
# from multiprocessing import Pool, cpu_count
# from tqdm.contrib.concurrent import process_map

import warnings
from transformers import DistilBertTokenizer, AutoTokenizer
import pickle as pkl
from scipy import sparse as sp
from xclib.data import data_utils as du
import os
from tqdm import tqdm
import json
import numpy as np
import re
import torch
# from nltk.corpus import stopwords
# cachedStopWords = stopwords.words("english")
tokenizers = {'distilbert': "sentence-transformers/msmarco-distilbert-base-v4", 'phi3': "microsoft/Phi-3-mini-128k-instruct"}
def encode(sent, params):
    if isinstance(sent, list):
        sent = ' '.join(sent)
    tokens = tokenizer(sent, truncation = True, padding = 'max_length', max_length = params.seq_len)
    return tokens

def create_data(args):
    trn_sents, tst_sents, lbl_feats, inv_prop = load_short_data_raw(args) if 'Titles' in args.dataset else load_long_data_raw(args)
    global tokenizer
    # tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased", cache_dir = '/scratch/project_2001083/devaansh/hunggingface_extra_cache')
    tokenizer = AutoTokenizer.from_pretrained(tokenizers[args.pre_trained_model], cache_dir = '/scratch/project_2001083/devaansh/hunggingface_extra_cache')
    X_trn, X_tst, X_lbl = {'input_ids': [], 'attention_mask': []}, {'input_ids': [], 'attention_mask': []}, {'input_ids': [], 'attention_mask': []}
    for i, sent in enumerate(tqdm(trn_sents, desc = 'Tokenizing train data')):
        encoded = encode(sent, args)
        X_trn['input_ids'].append(encoded['input_ids'])
        X_trn['attention_mask'].append(encoded['attention_mask'])
    
    for i, sent in enumerate(tqdm(tst_sents, desc = 'Tokenizing test data')):
        encoded = encode(sent, args)
        X_tst['input_ids'].append(encoded['input_ids'])
        X_tst['attention_mask'].append(encoded['attention_mask'])

    for i, sent in enumerate(tqdm(lbl_feats, desc = 'Tokenizing label data')):
        encoded = encode(sent, args)
        X_lbl['input_ids'].append(encoded['input_ids'])
        X_lbl['attention_mask'].append(encoded['attention_mask'])

    # with Pool(cpu_count() - 1) as p:
    #     X_trn = process_map(encode, trn_sents, max_workers=cpu_count()-1, chunksize=100)

    # with Pool(cpu_count() - 1) as p:
    #     X_tst = process_map(encode, tst_sents, max_workers=cpu_count()-1, chunksize=100)

    os.makedirs(os.path.join(args.data_path, args.pre_trained_model), exist_ok = True)
    for key in list(X_trn.keys()):
        X_trn[key] = np.stack(X_trn[key])
        X_tst[key] = np.stack(X_tst[key])
        X_lbl[key] = np.stack(X_lbl[key])
    
    np.save(os.path.join(args.data_path, args.pre_trained_model, 'x_train_ids.npy'), X_trn['input_ids'])
    np.save(os.path.join(args.data_path, args.pre_trained_model, 'x_train_att.npy'), X_trn['attention_mask'])
    np.save(os.path.join(args.data_path, args.pre_trained_model, 'x_test_ids.npy'), X_tst['input_ids'])
    np.save(os.path.join(args.data_path, args.pre_trained_model, 'x_test_att.npy'), X_tst['attention_mask'])
    np.save(os.path.join(args.data_path, args.pre_trained_model, 'x_lbl_ids.npy'), X_lbl['input_ids'])
    np.save(os.path.join(args.data_path, args.pre_trained_model, 'x_lbl_att.npy'), X_lbl['attention_mask'])
    
    for key in list(X_trn.keys()):
        X_trn[key] = torch.from_numpy(X_trn[key])
        X_tst[key] = torch.from_numpy(X_tst[key])
        X_lbl[key] = torch.from_numpy(X_lbl[key])

    Y_trn = du.read_sparse_file(os.path.join(args.data_path, 'trn_X_Y.txt'))
    Y_tst = du.read_sparse_file(os.path.join(args.data_path, 'tst_X_Y.txt'))

    return X_trn, Y_trn, X_tst, Y_tst, X_lbl, inv_prop

def load_data(args):
    if os.path.exists(os.path.join(args.data_path, 'trn_X_Y.npz')):
        Y_trn = sp.load_npz(os.path.join(args.data_path, 'trn_X_Y.npz'))
        Y_tst = sp.load_npz(os.path.join(args.data_path, 'tst_X_Y.npz'))
    else:
        Y_trn = du.read_sparse_file(os.path.join(args.data_path, 'trn_X_Y.txt'))
        Y_tst = du.read_sparse_file(os.path.join(args.data_path, 'tst_X_Y.txt'))
        sp.save_npz(os.path.join(args.data_path, 'trn_X_Y.npz'), Y_trn)
        sp.save_npz(os.path.join(args.data_path, 'tst_X_Y.npz'), Y_tst)
    
    X_trn, X_tst, X_lbl = {'input_ids': None, 'attention_mask': None}, {'input_ids': None, 'attention_mask': None}, {'input_ids': None, 'attention_mask': None}
    X_trn['input_ids'] = torch.from_numpy(np.load(os.path.join(args.data_path, args.pre_trained_model, 'trn_doc_input_ids.npy')))
    X_tst['input_ids'] = torch.from_numpy(np.load(os.path.join(args.data_path, args.pre_trained_model, 'tst_doc_input_ids.npy')))
    X_lbl['input_ids'] = torch.from_numpy(np.load(os.path.join(args.data_path, args.pre_trained_model, 'lbl_input_ids.npy')))
    X_trn['attention_mask'] = torch.from_numpy(np.load(os.path.join(args.data_path, args.pre_trained_model, 'trn_doc_attention_mask.npy')))
    X_tst['attention_mask'] = torch.from_numpy(np.load(os.path.join(args.data_path, args.pre_trained_model, 'tst_doc_attention_mask.npy')))
    X_lbl['attention_mask'] = torch.from_numpy(np.load(os.path.join(args.data_path, args.pre_trained_model, 'lbl_attention_mask.npy')))

    if os.path.exists(os.path.join(args.data_path, 'inv_prop.npy')):
        inv_prop = np.load(os.path.join(args.data_path, 'inv_prop.npy'))
    else:
        inv_prop = get_inv_prop(Y_trn, args)
        np.save(os.path.join(args.data_path, 'inv_prop.npy'), inv_prop)

    return X_trn, Y_trn, X_tst, Y_tst, X_lbl, inv_prop

def load_short_data_raw(args):
    trn_data, trn_labels = [], []
    tst_data, tst_labels = [], []
    lbl_data = []
    raw_data_path = os.path.join(args.data_path, 'raw')
    with open(os.path.join(raw_data_path, 'trn.json')) as fin:
        for info in tqdm(fin.readlines(), desc='Reading training data'):
            info = json.loads(info)
            trn_data.append(info['title'])
            trn_labels.append(np.array(info['target_ind']))

    with open(os.path.join(raw_data_path, 'tst.json'), 'r') as fin:
        for info in tqdm(fin.readlines(), desc='Reading testing data'):
            info = json.loads(info)
            tst_data.append(info['title'])

    with open(os.path.join(raw_data_path, 'lbl.json'), 'r') as fin:
        for info in tqdm(fin.readlines(), desc='Reading labels data'):
            info = json.loads(info)
            lbl_data.append(info['title'])

    assert len(trn_data) == len(trn_labels)

    trn_sents, tst_sents, lbl_data = data_cleaner(trn_data), data_cleaner(tst_data), data_cleaner(lbl_data)

    inv_prop = get_inv_prop(trn_labels, args)
    return trn_sents, tst_sents, lbl_data, inv_prop

def load_long_data_raw(args):
    trn_data, trn_labels = [], []
    tst_data, tst_labels = [], []
    lbl_data = []
    with open(os.path.join(args.data_path, 'trn.json')) as fin:
        for info in tqdm(fin.readlines(), desc='Reading training data'):
            info = json.loads(info)
            trn_data.append(info['content'])
            trn_labels.append(np.array(info['target_ind']))

    with open(os.path.join(args.data_path, 'tst.json'), 'r') as fin:
        for info in tqdm(fin.readlines(), desc='Reading testing data'):
            info = json.loads(info)
            tst_data.append(info['content'])

    with open(os.path.join(args.data_path, 'lbl.json'), 'r') as fin:
        for info in tqdm(fin.readlines(), desc='Reading labels data'):
            info = json.loads(info)
            lbl_data.append(info['title'])

    assert len(trn_data) == len(trn_labels)

    trn_sents, tst_sents, lbl_data = data_cleaner(trn_data), data_cleaner(tst_data), data_cleaner(lbl_data)

    inv_prop = get_inv_prop(trn_labels, args)
    return trn_sents, tst_sents, lbl_data, inv_prop

def get_inv_prop(Y, args):
    print("Creating inv_prop file")

    if not os.path.exists(os.path.join(args.data_path, 'inv_prop.npy')):
        A = {'AmazonTitles-670K': 0.6, 'AmazonTitles-3M': 0.6, 'WikiSeeAlsoTitles-350K': 0.55, 'LF-WikiSeeAlso-320K': 0.55, 'WikiTitles-500K' : 0.5, 'LF-WikiTitles-500K': 0.55, 'LF-AmazonTitles-1.3M': 0.6}
        B = {'AmazonTitles-670K': 2.6, 'AmazonTitles-3M': 2.6, 'WikiSeeAlsoTitles-350K': 1.5, 'LF-WikiSeeAlso-320K': 1.5, 'WikiTitles-500K': 0.4, 'LF-WikiTitles-500K': 0.55, 'LF-AmazonTitles-1.3M': 2.6}

        a, b = A[args.dataset], B[args.dataset]

        # row_idx, col_idx, val_idx = [], [], []
        # for i in range(len(labels)):
        #     l_list = labels[i]
        #     for y in l_list:
        #         row_idx.append(i)
        #         col_idx.append(y)
        #         val_idx.append(1)
        # m = max(row_idx) + 1
        # n = args.num_labels
        # Y = sp.csr_matrix((val_idx, (row_idx, col_idx)), shape=(m, n))

        num_labels = Y.shape[1]
        num_samples = Y.shape[0]
        inv_prop = np.array(Y.sum(axis=0)).ravel()
        
        c = (np.log(num_samples) - 1) * np.power(b+1, a)
        inv_prop = 1 + c * np.power(inv_prop + b, -a)
    else:
        inv_prop = np.load(os.path.join(args.data_path, 'inv_prop.npy'))
    
    return inv_prop

def data_cleaner(data):
    for i, t in enumerate(data):
        data[i] = clean_str(t)
        if len(data[i]) == 0:
            data[i] = t.split()

    return data

def clean_str(string):
    string = re.sub(r"_", " ", string)
    # string = ' '.join([word for word in string.split() if word not in cachedStopWords])
    string = re.sub('(?<=[A-Za-z]),', ' ', string)
    string = re.sub(r"(),!?", "", string)
    string = re.sub(r"[^A-Za-z0-9\.\'\`]", " ", string)
    string = re.sub('(?<=[A-Za-z])\.', '', string)
    # string = re.sub(r'([\d]+)([A-Za-z]+)', '\g<1> \g<2>', string)
    string = re.sub(r"\'s ", " ", string)
    string = re.sub(r"s\' ", " ", string)
    string = re.sub(r"\s{2,}", " ", string)
    string = string.strip().lower()
    return string.split()
