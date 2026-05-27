import numpy as np
import pandas as pd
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
def set_seed(seed: int = 42) -> None:
    '''This function allows us to set the seed for the notebook across different seeds.'''
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
def get_adjacency_df(geneExpfile, ty, tf_names, seed=777):
    if ty == 'GRNBoost2':
        df = get_adjacency_df_grnboost(geneExpfile, tf_names, seed=seed)
    elif ty == 'GENIE3':
        df = get_adjacency_df_genie3(geneExpfile, tf_names, seed=seed)
    else:
        df = []
    return df
import multiprocessing

def get_adjacency_df_genie3(arr, tf_names, seed=777):
    nw = 50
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
    nw = 50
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
    # print(p1[0:5], p2[0:5], list(curr['Weight'])[0:5])
    ei = []
    # print(p1[0:5], p2[0:5])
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
def featSelect(c, n, k):
    '''
        sample by gene; x = cancer, y = normal
    '''
    print('feat select!!')
    cancer = c.copy()
    normal = n.copy()
    ng = cancer.shape[1]
    cancer['target'] = 1.0
    normal['target'] = 0.0
    X = pd.concat((cancer, normal),axis=0)
    x = X.iloc[:,:ng]
    y = X.iloc[:,ng]
    selector = SelectKBest(f_classif, k=k)
    selector.fit(x, y)
    cols_anova = np.array(selector.get_support(indices=True))
    cols = np.array(list(c.columns))
    out = cols[cols_anova].tolist()
    out.sort()
    print(out[0:5])
    return out
def randomSelect(c, n, k):
    print('random select!!')
    cancer = c.copy()
    normal = n.copy()
    ng = cancer.shape[1]
    X = pd.concat((cancer, normal),axis=0)
    cols = list(X.columns)
    idx = [i for i in range(0, ng)]
    random.shuffle(idx)
    idxs = np.array(idx[0:k])
    out = np.array(cols)[idxs].tolist()
    out.sort()
    print(out[0:5])
    return out
def standardize_data(data, genes, scale_mode):
    '''
        assumes sample by gene
    '''
    curr = data.copy()[genes]
    curr = curr.T
    if scale_mode == 'standardization':
        scaler = StandardScaler()
    else:
        scaler = Normalizer()
    curr = pd.DataFrame(scaler.fit_transform(curr).T, columns=genes)
    return curr.to_numpy()
def get_subsets(Cancer, Healthy, selection, k, scale_mode, split):
    cancer = Cancer.copy().to_numpy()
    normal = Healthy.copy().to_numpy()
    n = normal.shape[0]
    idx_h = [i for i in range(0, n)]
    c = cancer.shape[0]
    idx_c = [i for i in range(0, c)]
    random.shuffle(idx_h)
    random.shuffle(idx_c)
    a = int(split * n)
    h1 = idx_h[0:a]
    h2 = idx_h[a:]
    a = int(split * c)
    c1 = idx_c[0:a]
    c2 = idx_c[a:]
    print(h1[0:5], h2[0:5], c1[0:5], c2[0:5])
    norm1 = pd.DataFrame(normal[h1, :], columns=list(Healthy.columns))
    norm2 = pd.DataFrame(normal[h2, :], columns=list(Healthy.columns))
    canc1 = pd.DataFrame(cancer[c1, :], columns=list(Cancer.columns))
    canc2 = pd.DataFrame(cancer[c2, :], columns=list(Cancer.columns))
    if selection.lower() == 'random':
        print('Random Selection!')
        genes = randomSelect(canc1, norm1, k)
    else:
        print('Feature Selection!')
        genes = featSelect(canc1, norm1, k)
    cancer1 = standardize_data(canc1, genes, scale_mode)
    cancer2 = standardize_data(canc2, genes, scale_mode)
    normal1 = standardize_data(norm1, genes, scale_mode)
    normal2 = standardize_data(norm2, genes, scale_mode)
    return normal1, normal2, cancer1, cancer2, genes
def ei2file(og, g2n, name):
    print(name)
    ei = []
    for i in range(0, og.shape[0]):
        p1 = g2n[og[i, 0]]
        p2 = g2n[og[i, 1]]
        ei.append([p1, p2])
    ei = np.array(ei)
    np.save(f'NormLap/cancer_specific/{name}EdgeIndex.npy', ei)
    print(f'{name} # Edges: {len(ei)}, {np.max(ei)}, {np.min(ei)}, {np.unique(ei).shape}')
    return ei
def fix_df(df):
    df.columns = df.iloc[0]
    df = df[1:]
    return df
def get_feature_data(dataset_name):
    if dataset_name == 'BRCA':
        cancer = pd.read_csv(f'NormLap/cancer/{dataset_name}.csv')
        healthy = pd.read_csv(f'NormLap/cancer/{dataset_name}.norm.csv')
        cancer = fix_df(cancer.T)
        healthy = fix_df(healthy.T)
    else:
        df = pd.read_csv('NormLap/cancer/denseDataOnlyDownload.tsv', sep='\t')
        curr = df[df['_primary_site'] == dataset_name]
        c = pd.read_csv('NormLap/cancer/TcgaTargetGtex_gene_expected_count.csv', sep='\t')
        cols = list(c.columns)
        print(cols[0:5])
        samp = list(c['sample'])
        c = c.set_index('sample')
        print(c.head())
        cancer_samp = curr[curr['_sample_type'] == 'Primary Tumor']
        cancer_samp = list(set(list(cancer_samp['sample'])) & set(cols))
        healthy_samp = curr[curr['_sample_type'] == 'Normal Tissue']
        healthy_samp = list(set(list(healthy_samp['sample'])) & set(cols))
        cancer = c[cancer_samp].T
        # cancer.columns = samp
        healthy = c[healthy_samp].T
        # healthy.columns = samp
    return cancer, healthy
def process_data(dataset_nm, k, scale_mode, split, edge_tys, seed, edge_handle, edge_amt):
    set_seed(seed)
    selections = ['random', 'top']
    Cancer, Healthy = get_feature_data(dataset_nm)
    print(list(Cancer.columns)[0:5], list(Healthy.columns)[0:5])
    print(Cancer.head())
    print(Healthy.head())
    print(f'{k * 100 / Cancer.shape[1]:.4f}% of Genes Used')
    for gene_selection in selections:
        n1, n2, c1, c2, tf_names = get_subsets(Cancer, Healthy, gene_selection, k, scale_mode, split)
        print(n1.shape, n2.shape, c1.shape, c2.shape)
        folder = 'NormLap/cancer_specific/'
        pd.DataFrame(n1, columns=tf_names).to_csv(f'NormLap/cancer_specific/Healthy1_{k}_{scale_mode}_{gene_selection}.csv', index=False)
        pd.DataFrame(n2, columns=tf_names).to_csv(f'NormLap/cancer_specific/Healthy2_{k}_{scale_mode}_{gene_selection}.csv', index=False)
        pd.DataFrame(c1, columns=tf_names).to_csv(f'NormLap/cancer_specific/Cancer1_{k}_{scale_mode}_{gene_selection}.csv', index=False)
        pd.DataFrame(c2, columns=tf_names).to_csv(f'NormLap/cancer_specific/Cancer2_{k}_{scale_mode}_{gene_selection}.csv', index=False)
        print(f'# Genes: {len(tf_names)}')
        for edge_ty in edge_tys:
            df_h1 = get_adjacency_df(n1, edge_ty, tf_names, seed=seed)
            df_h2 = get_adjacency_df(n2, edge_ty, tf_names, seed=seed)
            df_c1 = get_adjacency_df(c1, edge_ty, tf_names, seed=seed)
            df_c2 = get_adjacency_df(c2, edge_ty, tf_names, seed=seed)
            if edge_handle == 'percentile':
                ei_c1 = df2ei_per(df_c1, edge_amt)
                ei_c2 = df2ei_per(df_c2, edge_amt)
                ei_h1 = df2ei_per(df_h1, edge_amt)
                ei_h2 = df2ei_per(df_h2, edge_amt)
            else:
                ei_c1 = df2ei_amt(df_c1, edge_amt)
                ei_c2 = df2ei_amt(df_c2, edge_amt)
                ei_h1 = df2ei_amt(df_h1, edge_amt)
                ei_h2 = df2ei_amt(df_h2, edge_amt)
            u1 = np.unique(ei_c1)
            u2 = np.unique(ei_c2)
            u3 = np.unique(ei_h1)
            u4 = np.unique(ei_h2)
            genes = list(set(u1) | set(u2) | set(u3) | set(u4))
            genes = np.unique(genes)
            genes.sort()
            g2n = dict(zip(genes, range(len(genes))))
            with open(f'NormLap/cancer_specific/gene2num{dataset_nm}{edge_ty}_k{k}_{edge_handle}{edge_amt}_{scale_mode}_{gene_selection}.pkl', 'wb') as f:
                pkl.dump(g2n, f)
            names = [f'{dataset_nm}Cancer1{edge_ty}', f'{dataset_nm}Cancer2{edge_ty}', f'{dataset_nm}Healthy1{edge_ty}', f'{dataset_nm}Healthy2{edge_ty}']
            name = names[0]
            ei2file(ei_c1, g2n, f'{name}_k{k}_{edge_handle}{edge_amt}_{scale_mode}_{gene_selection}')
            name = names[1]
            ei2file(ei_c2, g2n, f'{name}_k{k}_{edge_handle}{edge_amt}_{scale_mode}_{gene_selection}')
            name = names[2]
            ei2file(ei_h1, g2n, f'{name}_k{k}_{edge_handle}{edge_amt}_{scale_mode}_{gene_selection}')
            name = names[3]
            ei2file(ei_h2, g2n, f'{name}_k{k}_{edge_handle}{edge_amt}_{scale_mode}_{gene_selection}')
if __name__ == '__main__':
    set_seed(42)
    edge_tys = ['GRNBoost2', 'GENIE3']
    dataset_nm = 'BRCA'
    seed = 777
    
    ks = [275]
    scale_modes = ['standardization']
    # splits = [0.35]
    splits = [0.5]
    edge_handles = ['amt']
    edge_amts = [775]
    for idx in range(0, len(ks)):
        k = ks[idx]
        scale_mode = scale_modes[idx]
        split = splits[idx]
        edge_handle = edge_handles[idx]
        edge_amt = edge_amts[idx]
        process_data(dataset_nm, k, scale_mode, split, edge_tys, seed, edge_handle, edge_amt)