import gzip
import shutil
import pandas as pd
import numpy as np
from joblib import Parallel, delayed
import pickle as pkl
import PyWGCNA
from arboreto.utils import load_tf_names
from arboreto.algo import grnboost2, genie3
from tqdm import tqdm
import random
import panclassif as pc 
from os import listdir
from os.path import isfile, join
import bz2
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import Normalizer
import sys
import torch
import os
from distributed import LocalCluster, Client
def set_seed(seed: int = 42) -> None:
    '''This function allows us to set the seed for the notebook across different seeds.'''
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    # When running on the CuDNN backend, two further options must be set
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Set a fixed value for the hash seed
    os.environ["PYTHONHASHSEED"] = str(seed)
    # print(f"Random seed set as {seed}")
set_seed(42)
def gzip_unzip(file, infolder, outfolder):
    with gzip.open(infolder + file + '.gz', 'rb') as f_in:
        with open(outfolder + file, 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)
def get_var(arr1, arr2, i):
    m1 = np.mean(arr1[:, i])
    m2 = np.mean(arr2[:, i])
    d = abs(m1 - m2)
    return d, i
def get_adjacency_df(geneExpfile, ty, tf_names):
    if ty == 'GRNBoost2':
        df = get_adjacency_df_grnboost(geneExpfile, tf_names)
    elif ty == 'GENIE3':
        df = get_adjacency_df_genie3(geneExpfile, tf_names)
    else:
        df = []
    return df
def get_adjacency_df_genie3(arr, tf_names, seed=777):
    local_cluster = LocalCluster(n_workers=3,
                                 threads_per_worker=1)
    custom_client = Client(local_cluster)
    network = genie3(expression_data=arr, gene_names=tf_names,
                        tf_names='all', seed=seed, client_or_address=custom_client)
    df = network.rename({'TF': 'P1', 'target': 'P2', 'importance': 'Weight'}, axis=1)
    print(df.head())
    return df
def get_adjacency_df_grnboost(arr, tf_names, seed=777):
    network = grnboost2(expression_data=arr, gene_names=tf_names,
                        tf_names='all', seed=seed)
    df = network.rename({'TF': 'P1', 'target': 'P2', 'importance': 'Weight'}, axis=1)
    print(df.head())
    return df
def df2ei(curr, amt):
    a = np.array(list(curr['Weight']))
    q = np.quantile(a, amt)
    df = curr[curr['Weight'] >= q]
    p1 = list(df['P1'])
    p2 = list(df['P2'])
    ei = []
    print(p1[0:5], p2[0:5])
    s = set()
    for i in range(0, len(p1)):
        a = p1[i]
        b = p2[i]
        if (a, b) not in s:
            ei.append([a, b])
            s.add((a, b))
            s.add((b, a))
    return np.array(ei)
def fix_df(df):
    df.columns = df.iloc[0]
    df = df[1:]
    return df
def get_og_df(ty):
    cancer = pd.read_csv(f'NormLap/cancer/{ty}.csv')
    normal = pd.read_csv(f'NormLap/cancer/{ty}.norm.csv')
    cancer = fix_df(cancer.T)
    normal = fix_df(normal.T)
    idx_h = [i for i in range(0, normal.shape[0])]
    idx_c = [i for i in range(0, cancer.shape[0])]
    random.shuffle(idx_h)
    random.shuffle(idx_c)
    n = int(normal.shape[0] * 0.5)
    idx_h1 = idx_h[0:n]
    idx_h2 = idx_h[n:]
    n = int(cancer.shape[0] * 0.5)
    idx_c1 = idx_c[0:n]
    idx_c2 = idx_c[n:]
    return cancer, normal, idx_h1, idx_h2, idx_c1, idx_c2
def preprocess_files(cancer1, normal1, scale_mode, genes, idx_h1, idx_h2, idx_c1, idx_c2):
    cancer = cancer1[genes]
    normal = normal1[genes]
    print(cancer.shape)
    print(normal.shape)
    cancer = cancer.T
    normal = normal.T
    if(scale_mode == 0):
        std_scaler_can = StandardScaler()
        std_scaler_norm = StandardScaler()
        cancer = pd.DataFrame(std_scaler_can.fit_transform(cancer).T, columns=genes)
        normal = pd.DataFrame(std_scaler_norm.fit_transform(normal).T, columns=genes)
        print(cancer.shape, normal.shape, cancer.head(), normal.head())
    elif(scale_mode == 1):
        norm_scaler_can = Normalizer()
        norm_scaler_norm = Normalizer()
        cancer = pd.DataFrame(norm_scaler_can.fit_transform(cancer).T, columns=genes)
        normal = pd.DataFrame(norm_scaler_norm.fit_transform(normal).T, columns=genes)
        print(cancer.shape, normal.shape, cancer.head(), normal.head())
    health1 = normal.to_numpy()[idx_h1, :]
    health2 = normal.to_numpy()[idx_h2, :]
    cancer1 = cancer.to_numpy()[idx_c1, :]
    cancer2 = cancer.to_numpy()[idx_c2, :]
    return health1, health2, cancer1, cancer2
def ei2file(og, g2n, name):
    print(name)
    ei = []
    for i in range(0, og.shape[0]):
        p1 = g2n[og[i, 0]]
        p2 = g2n[og[i, 1]]
        ei.append([p1, p2])
    ei = np.array(ei)
    np.save(f'NormLap/cancer/{name}EdgeIndex.npy', ei)
    print(f'{name} # Edges: {len(ei)}, {np.max(ei)}, {np.min(ei)}, {np.unique(ei).shape}')
    return ei
if __name__ == '__main__':
    
    homepath = 'NormLap/cancer'
    cancerpath = homepath + '/cancer/'
    normalpath = homepath + '/normal/'
    smoothed_cancer = homepath + '/Cancer_smoothed'
    smoothed_normal = homepath + '/Normal_smoothed'
    homepath1 = f'{homepath}/'
    # files = [f[0:-3] for f in listdir(cancerpath) if isfile(join(cancerpath, f))]
    # for file in files:
    #     gzip_unzip(file, cancerpath, homepath1)
    # files = [f[0:-3] for f in listdir(normalpath) if isfile(join(normalpath, f))]
    # for file in files:
    #     gzip_unzip(file, normalpath, homepath1)
    # print('gzip unzip complete')
    
    
    ty = 'BRCA'
    edge_amts = [.975, .98]
    ks = [15, 20, 25, 30, 35]
    norm_d = {0: 'standardization', 1: 'normalization'}
    norm = 0
    norm_ty = norm_d[norm]
    print(f'k: {ks}')
    for k in ks:
        print(k)
        names = pc.featSelect(homepath,cancerpath,normalpath, k=k)
        pc.dataProcess(homepath,names,cancerpath,smoothed_cancer,smoothed_normal,norm)
        arr = np.load(homepath + '/std_npy/selected_genes.npy')
        print(arr, arr.shape)
        np.save(f'NormLap/cancer/{k}_{norm_d[norm]}FeatSelect.npy', arr)
    edge_ty = 'GENIE3'
    print(f'k: {ks}')
    cancer, normal, idx_h1, idx_h2, idx_c1, idx_c2 = get_og_df(ty)
    for k in ks:
        arr = np.load(f'NormLap/cancer/{k}_{norm_ty}FeatSelect.npy')
        print(arr, arr.shape)
        print(f'# of Genes Associated w/ k = {k}: {arr.shape[0]}')
        health1, health2, cancer1, cancer2 = preprocess_files(cancer, normal, norm, arr, idx_h1, idx_h2, idx_c1, idx_c2)
        pd.DataFrame(health1, columns=arr).to_csv(f'NormLap/cancer/Healthy1_{k}_{norm_ty}_Feats.csv', index=False)
        pd.DataFrame(health2, columns=arr).to_csv(f'NormLap/cancer/Healthy2_{k}_{norm_ty}_Feats.csv', index=False)
        pd.DataFrame(cancer1, columns=arr).to_csv(f'NormLap/cancer/Cancer1_{k}_{norm_ty}_Feats.csv', index=False)
        pd.DataFrame(cancer2, columns=arr).to_csv(f'NormLap/cancer/Cancer2_{k}_{norm_ty}_Feats.csv', index=False)
        ei_dct = dict()
        names_dct = dict()
        df_c1 = get_adjacency_df(cancer1, edge_ty, arr)
        df_c1.to_csv(f'NormLap/cancer/FullCancer1GeneGenes_{k}_{norm_ty}.csv')
        df_c2 = get_adjacency_df(cancer2, edge_ty, arr)
        df_c2.to_csv(f'NormLap/cancer/FullCancer2GeneGenes_{k}_{norm_ty}.csv')
        df_h1 = get_adjacency_df(health1, edge_ty, arr)
        df_h1.to_csv(f'NormLap/cancer/FullHealthy1GeneGenes_{k}_{norm_ty}.csv')
        df_h2 = get_adjacency_df(health2, edge_ty, arr)
        df_h2.to_csv(f'NormLap/cancer/FullHealthy2GeneGenes_{k}_{norm_ty}.csv')
        names = [f'{ty}Cancer1{edge_ty}', f'{ty}Cancer2{edge_ty}', f'{ty}Healthy1{edge_ty}', f'{ty}Healthy2{edge_ty}']
        for edge_amt in edge_amts:
            genes = []
            
            ei_c1 = df2ei(df_c1, edge_amt)
            gr = np.unique(ei_c1)
            lst = gr.flatten().tolist()
            genes = list(set(lst) | set(genes))
            
            ei_c2 = df2ei(df_c2, edge_amt)
            gr = np.unique(ei_c2)
            lst = gr.flatten().tolist()
            genes = list(set(lst) | set(genes))
            
            ei_h1 = df2ei(df_h1, edge_amt)
            gr = np.unique(ei_h1)
            lst = gr.flatten().tolist()
            genes = list(set(lst) | set(genes))
            
            ei_h2 = df2ei(df_h2, edge_amt)
            gr = np.unique(ei_h2)
            lst = gr.flatten().tolist()
            genes = list(set(lst) | set(genes))
            
            genes = np.unique(genes)
            genes.sort()
            g2n = dict(zip(genes, range(len(genes))))
            with open(f'NormLap/cancer/gene2num{ty}_k{k}_per{edge_amt}_{norm_ty}.pkl', 'wb') as f:
                pkl.dump(g2n, f)
            name = names[0]
            ei2file(ei_c1, g2n, f'{name}_k{k}_per{edge_amt}_{norm_ty}')
            name = names[1]
            ei2file(ei_c2, g2n, f'{name}_k{k}_per{edge_amt}_{norm_ty}')
            name = names[2]
            ei2file(ei_h1, g2n, f'{name}_k{k}_per{edge_amt}_{norm_ty}')
            name = names[3]
            ei2file(ei_h2, g2n, f'{name}_k{k}_per{edge_amt}_{norm_ty}')