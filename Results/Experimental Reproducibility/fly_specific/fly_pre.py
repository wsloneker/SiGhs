# https://pmc.ncbi.nlm.nih.gov/articles/PMC11785003/ --> fly head data

import pandas as pd
import numpy as np
import scanpy as sc
import multiprocessing
from sklearn.feature_selection import SelectKBest, chi2, f_classif, f_regression,mutual_info_classif, mutual_info_regression
from sklearn.svm import SVR
import random
from sklearn.preprocessing import StandardScaler, Normalizer
import gzip
import shutil
from joblib import Parallel, delayed
import pickle as pkl
import PyWGCNA
from arboreto.utils import load_tf_names
from arboreto.algo import grnboost2, genie3
from tqdm import tqdm
from os import listdir
from os.path import isfile, join
import os
import torch
import random
from distributed import LocalCluster, Client
import sys
def get_adjacency_df(geneExpfile, ty, tf_names, seed=777):
    if ty == 'GRNBoost2':
        df = get_adjacency_df_grnboost(geneExpfile, tf_names, seed=seed)
    elif ty == 'GENIE3':
        df = get_adjacency_df_genie3(geneExpfile, tf_names, seed=seed)
    else:
        df = []
    return df
def get_adjacency_df_genie3(arr, tf_names, seed=777):
    nw = 25
    local_cluster = LocalCluster(
        n_workers=nw,
        threads_per_worker=1,   # avoid GIL contention in scikit-learn
        memory_limit='4GB'       # per worker
    )
    custom_client = Client(local_cluster)
    network = genie3(expression_data=arr, gene_names=tf_names,
                        tf_names='all', seed=seed, client_or_address=custom_client)
    custom_client.shutdown()
    df = network.rename({'TF': 'P1', 'target': 'P2', 'importance': 'Weight'}, axis=1)
    return df
def get_adjacency_df_grnboost(arr, tf_names, seed=777):
    nw = 25
    local_cluster = LocalCluster(
        n_workers=nw,
        threads_per_worker=1,   # avoid GIL contention in scikit-learn
        memory_limit='4GB'       # per worker
    )
    custom_client = Client(local_cluster)
    network = grnboost2(expression_data=arr, gene_names=tf_names,
                        tf_names='all', seed=seed, client_or_address=custom_client)
    custom_client.shutdown()
    df = network.rename({'TF': 'P1', 'target': 'P2', 'importance': 'Weight'}, axis=1)
    return df
def df2ei_per(curr, amt):
    a = np.array(list(curr['Weight']))
    q = np.quantile(a, amt)
    df = curr[curr['Weight'] >= q]
    p1 = list(df['P1'])
    p2 = list(df['P2'])
    ei = []
    # print(p1[0:5], p2[0:5])
    s = set()
    for i in range(0, len(p1)):
        a = p1[i]
        b = p2[i]
        if (a, b) not in s:
            ei.append([a, b])
            s.add((a, b))
            s.add((b, a))
    return np.array(ei)
def df2ei_amt(df, amt):
    curr = df.sort_values(by="Weight", ascending=False)
    # print(curr)
    p1 = list(curr['P1'])
    p2 = list(curr['P2'])
    ei = []
    s = set()
    i = 0
    while len(ei) < amt:
        a = p1[i]
        b = p2[i]
        if (a, b) not in s:
            ei.append([a, b])
            s.add((a, b))
            s.add((b, a))
        i += 1
    return np.array(ei)
def ei2file(og, g2n, name):
    print(name)
    ei = []
    for i in range(0, og.shape[0]):
        p1 = g2n[og[i, 0]]
        p2 = g2n[og[i, 1]]
        ei.append([p1, p2])
    ei = np.array(ei)
    np.save(f'{name}EdgeIndex.npy', ei)
    print(f'{name} # Edges: {len(ei)}, {np.max(ei)}, {np.min(ei)}, {np.unique(ei).shape}')
    return ei
def featSelect(subset_dct, class_dct, k):
    print('feat select')
    lst = []
    for key in list(subset_dct.keys()):
        curr = subset_dct[key]
        ng = curr.shape[1]
        curr['target'] = class_dct[key]
        lst.append(curr)
    X = pd.concat(lst, axis=0)
    x = X.iloc[:,:ng]
    y = X.iloc[:,ng]
    print(X.shape, ng)
    selector = SelectKBest(f_classif, k=k)
    selector.fit(x, y)
    cols_anova = np.array(selector.get_support(indices=True))
    cols = np.array(list(X.columns))
    out = cols[cols_anova].tolist()
    out.sort()
    return out
def randomSelect(genes, k):
    print('random select')
    g = np.array(genes)
    ng = g.shape[0]
    idx = [i for i in range(0, ng)]
    random.shuffle(idx)
    idxs = np.array(idx[0:k])
    out = g[idxs].tolist()
    out.sort()
    return out
def standardize_data(data, scale_mode):
    curr = data.copy()
    genes = list(data.columns)
    curr = curr.T
    if scale_mode == 'standardization':
        scaler = StandardScaler()
        curr = pd.DataFrame(scaler.fit_transform(curr).T, columns=genes)
    elif scale_mode == 'normalization':
        scaler = Normalizer()
        curr = pd.DataFrame(scaler.fit_transform(curr).T, columns=genes)
    else:
        curr = pd.DataFrame(curr.T, columns=genes)
    return curr.to_numpy()
def get_subset(adata, cat):
    curr = adata[adata.obs['sex_age'] == cat].to_df()
    a = np.unique(adata.obs['afca_annotation'])
    b = np.unique(adata.obs['fca_annotation'])
    print(a, b)
    return curr
def get_df_frac(df, frac, rs=1):
    df_subset = df.copy().sample(frac=frac, replace=False, random_state=rs)
    return df_subset
def initial_data(mypath, f, rs=1, frac=0.5):
    adata = sc.read_h5ad(mypath + f)
    # lst = ['16-cell germline cyst in germarium region 2a and 2b', 'seminal vesicle & testis epithelia', 'oviduct', 
    #         'adult Malpighian tubule principal cell', 'adult Malpighian tubule stellate cell of main segment', 'anterior ejaculatory duct',
    #         'male accessory gland secondary cell', 'enteroendocrine cell', 'adult Malpighian tubule principal cell of lower segment', 
    #         'female reproductive system', 'ejaculatory bulb', 'spermatocyte', 'enteroblast', 'adult Malpighian tubule principal cell of lower ureter', 
    #         'young germ cell', 'spermatid', 'germline cell', 'adult Malpighian tubule principal cell of initial segment', 'ejaculatory bulb epithelium', 
    #         'intestinal stem cell', 'escort cell', 'male accessory gland main cell'] 
    # flag = any(x == 'unannotated' for x in lst)
    # print(flag)
    # adata = adata[adata.obs['afca_annotation'].isin(lst)]
    print(adata)
    # ['female_30' 'female_5' 'female_50' 'female_70' 'male_30' 'male_5' 'male_50' 'male_70' 'mix_5']
    sexes = np.unique(adata.obs['sex']).tolist()
    sexes.sort()
    ag = np.unique(adata.obs['age']).tolist()
    ages = []
    for idx in ag:
        ages.append(int(idx))
    ages.sort()
    sex_ages = []
    for sex in sexes:
        if sex != 'mix':
            for age in ages:
                sex_ages.append(f'{sex}_{age}')
    sxas = np.unique(adata.obs['sex_age']).tolist()
    print(sxas, sex_ages)
    df = adata.to_df()
    genes = list(df.columns)
    sex_ages_class = dict()
    for i in range(0, len(sex_ages)):
        sex_ages_class[sex_ages[i]] = i
    df_dct = dict()
    df_subset_dct = dict()
    for el in sex_ages:
        curr = get_subset(adata, el)
        df_dct[el] = curr
        curr_sub = get_df_frac(curr, frac, rs=rs)
        df_subset_dct[el] = curr_sub
    return df_dct, df_subset_dct, sex_ages_class, genes
def get_gene_dct(dct, folder):
    genes = []
    for key in list(dct.keys()):
        genes = list(set(genes) | set(np.unique(dct[key])))
    genes = np.unique(genes)
    genes.sort()
    g2n = dict(zip(genes, range(len(genes))))
    with open(f'{folder}gene2num{edge_ty}_k{k}_{edge_handle}{edge_amt}_{scale_mode}_{selection}.pkl', 'wb') as f:
        pkl.dump(g2n, f)
    return g2n
if __name__ == '__main__':
    mypath = 'NormLap/fly/'
    f = 'adata_body_S_v1.0.h5ad'
    rs = 1
    frac = 0.5
    df_dct, df_subset_dct, class_dct, genes = initial_data(mypath, f, rs=rs, frac=frac)
    k = 500
    selections = ['top', 'random']
    scale_mode = ''
    edge_ty = 'GRNBoost2'
    edge_handle = 'amt'
    edge_amt = 1500
    seed = 777
    for selection in selections:
        if selection == 'random':
            tf_names = randomSelect(genes, k)
        else:
            tf_names = featSelect(df_subset_dct, class_dct, k)
        eis_dct = dict()
        for key in list(df_dct.keys()):
            curr = df_dct[key].copy()[tf_names]
            curr = standardize_data(curr, scale_mode)
            print(curr, curr.shape, len(tf_names))
            pd.DataFrame(curr, columns=tf_names).to_csv(f'{mypath}{key}_{k}_{scale_mode}_{selection}.csv', index=False)
            df_ei = get_adjacency_df_grnboost(curr, tf_names, seed=777)
            if edge_handle == 'amt':
                ei = df2ei_amt(df_ei, edge_amt)
            else:
                ei = df2ei_per(df_ei, edge_amt)
            eis_dct[key] = ei
            print(ei.shape)
        g2n = get_gene_dct(eis_dct, mypath)
        for name in list(eis_dct.keys()):
            ei2file(eis_dct[name], g2n, f'{mypath}{name}{edge_ty}_k{k}_{edge_handle}{edge_amt}_{scale_mode}_{selection}')