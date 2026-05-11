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
def get_adjacency_df(geneExpfile, ty, tf_names):
    if ty == 'GRNBoost2':
        df = get_adjacency_df_grnboost(geneExpfile, tf_names)
    elif ty == 'GENIE3':
        df = get_adjacency_df_genie3(geneExpfile, tf_names)
    else:
        df = []
    return df
import multiprocessing

def get_adjacency_df_genie3(arr, tf_names, seed=777):
    nw = 5
    # local_cluster = LocalCluster(n_workers=nw,
    #                              threads_per_worker=1)
    local_cluster = LocalCluster(n_workers=nw,
                                 threads_per_worker=1)
    custom_client = Client(local_cluster)
    network = genie3(expression_data=arr, gene_names=tf_names,
                        tf_names='all', seed=seed, client_or_address=custom_client)
    df = network.rename({'TF': 'P1', 'target': 'P2', 'importance': 'Weight'}, axis=1)
    print(df.head())
    return df
def get_adjacency_df_grnboost(arr, tf_names, seed=777):
    nw = 5
    local_cluster = LocalCluster(n_workers=nw,
                                 threads_per_worker=1)
    custom_client = Client(local_cluster)
    network = grnboost2(expression_data=arr, gene_names=tf_names,
                        tf_names='all', seed=seed, client_or_address=custom_client)
    df = network.rename({'TF': 'P1', 'target': 'P2', 'importance': 'Weight'}, axis=1)
    print(df.head())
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
    # print(cols_anova)
    out = cols[cols_anova].tolist()
    out.sort()
    print(out[0:5])
    return out
def randomSelect(c, n, k):
    print('random select!')
    cancer = c.copy()
    normal = n.copy()
    ng = cancer.shape[1]
    X = pd.concat((cancer, normal),axis=0)
    cols = list(X.columns)
    idx = [i for i in range(0, len(cols))]
    random.shuffle(idx)
    idxs = np.array(idx[0:k])
    out = np.array(cols)[idxs]
    out = out.tolist()
    out.sort()
    print(out[0:5])
    return out
def standardize_data(Cancer, Normal, genes, scale_mode):
    '''
        assumes sample by gene
    '''
    cancer = Cancer.copy()[genes]
    normal = Normal.copy()[genes]
    cancer = cancer.T
    normal = normal.T
    if scale_mode == 'standardization':
        std_scaler_can = StandardScaler()
        std_scaler_norm = StandardScaler()
        cancer = pd.DataFrame(std_scaler_can.fit_transform(cancer).T, columns=genes)
        normal = pd.DataFrame(std_scaler_norm.fit_transform(normal).T, columns=genes)
    else:
        norm_scaler_can = Normalizer()
        norm_scaler_norm = Normalizer()
        cancer = pd.DataFrame(norm_scaler_can.fit_transform(cancer).T, columns=genes)
        normal = pd.DataFrame(norm_scaler_norm.fit_transform(normal).T, columns=genes)
    return cancer.to_numpy(), normal.to_numpy()
def preprocess_data(Cancer, Healthy, k, scale_mode):
    genes = featSelect(Cancer, Healthy, k)
    cancer, normal = standardize_data(Cancer, Healthy, genes, scale_mode)
    n = normal.shape[0]
    idx_h = [i for i in range(0, n)]
    c = cancer.shape[0]
    idx_c = [i for i in range(0, c)]
    a = int(0.5 * n)
    random.shuffle(idx_h)
    random.shuffle(idx_c)
    h1 = idx_h[0:a]
    h2 = idx_h[a:]
    a = int(0.5 * c)
    c1 = idx_c[0:a]
    c2 = idx_c[a:]
    print(h1[0:5], h2[0:5], c1[0:5], c2[0:5])
    return normal[h1, :], normal[h2, :], cancer[c1, :], cancer[c2, :], genes
def random_data(Cancer, Healthy, scale_mode, genes):
    cancer, normal = standardize_data(Cancer, Healthy, genes, scale_mode)
    n = normal.shape[0]
    idx_h = [i for i in range(0, n)]
    c = cancer.shape[0]
    idx_c = [i for i in range(0, c)]
    a = int(0.5 * n)
    random.shuffle(idx_h)
    random.shuffle(idx_c)
    h1 = idx_h[0:a]
    h2 = idx_h[a:]
    a = int(0.5 * c)
    c1 = idx_c[0:a]
    c2 = idx_c[a:]
    print(h1[0:5], h2[0:5], c1[0:5], c2[0:5])
    return normal[h1, :], normal[h2, :], cancer[c1, :], cancer[c2, :], genes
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
if __name__ == '__main__':
    set_seed(42)
    edge_tys = ['GRNBoost2', 'GENIE3']
    edge_amts = [500, 750, 1000, 1250, 1500, 1750, 2000]
    edge_pers = [0.97, 0.98, 0.99]
    ks = [500]
    ks = [300]
    ks = [125]
    scale_modes = ['standardization', 'normalization']
    # scale_modes = ['standardization']
    dataset_nms = ['BRCA']
    for dataset_nm in dataset_nms:
        Cancer, Healthy = get_feature_data(dataset_nm)
        print(list(Cancer.columns)[0:5], list(Healthy.columns)[0:5])
        print(Cancer.head())
        print(Healthy.head())
        for k in ks:
            print(f'{k * 100 / Cancer.shape[1]}% of Genes Used')
            if sys.argv[1] == 'random':
                # Get Randomly Selected
                genes = randomSelect(Cancer, Healthy, k)
                for scale in scale_modes:
                    n1, n2, c1, c2, tf_names = random_data(Cancer, Healthy, scale, genes)
                    print(n1.shape, n2.shape, c1.shape, c2.shape)
                    folder = 'NormLap/cancer_specific/'
                    
                    pd.DataFrame(n1, columns=tf_names).to_csv(f'NormLap/cancer_specific/Healthy1_{k}_{scale}_Random.csv', index=False)
                    pd.DataFrame(n2, columns=tf_names).to_csv(f'NormLap/cancer_specific/Healthy2_{k}_{scale}_Random.csv', index=False)
                    pd.DataFrame(c1, columns=tf_names).to_csv(f'NormLap/cancer_specific/Cancer1_{k}_{scale}_Random.csv', index=False)
                    pd.DataFrame(c2, columns=tf_names).to_csv(f'NormLap/cancer_specific/Cancer2_{k}_{scale}_Random.csv', index=False)
                    for edge_ty in edge_tys:
                        print(f'# Genes: {len(tf_names)}')
                        df_h1 = get_adjacency_df(n1, edge_ty, tf_names)
                        df_h2 = get_adjacency_df(n2, edge_ty, tf_names)
                        df_c1 = get_adjacency_df(c1, edge_ty, tf_names)
                        df_c2 = get_adjacency_df(c2, edge_ty, tf_names)
                        for edge_per in edge_pers:
                            ei_c1 = df2ei_per(df_c1, edge_per)
                            ei_c2 = df2ei_per(df_c2, edge_per)
                            ei_h1 = df2ei_per(df_h1, edge_per)
                            ei_h2 = df2ei_per(df_h2, edge_per)
                            u1 = np.unique(ei_c1)
                            u2 = np.unique(ei_c2)
                            u3 = np.unique(ei_h1)
                            u4 = np.unique(ei_h2)
                            genes = list(set(u1) | set(u2) | set(u3) | set(u4))
                            genes = np.unique(genes)
                            genes.sort()
                            g2n = dict(zip(genes, range(len(genes))))
                            with open(f'NormLap/cancer_specific/gene2num{dataset_nm}{edge_ty}_k{k}_per{edge_per}_{scale}_Random.pkl', 'wb') as f:
                                pkl.dump(g2n, f)
                            names = [f'{dataset_nm}Cancer1{edge_ty}', f'{dataset_nm}Cancer2{edge_ty}', f'{dataset_nm}Healthy1{edge_ty}', f'{dataset_nm}Healthy2{edge_ty}']
                            name = names[0]
                            ei2file(ei_c1, g2n, f'{name}_k{k}_per{edge_per}_{scale}_Random')
                            name = names[1]
                            ei2file(ei_c2, g2n, f'{name}_k{k}_per{edge_per}_{scale}_Random')
                            name = names[2]
                            ei2file(ei_h1, g2n, f'{name}_k{k}_per{edge_per}_{scale}_Random')
                            name = names[3]
                            ei2file(ei_h2, g2n, f'{name}_k{k}_per{edge_per}_{scale}_Random')
                        
                        for edge_amt in edge_amts:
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
                            with open(f'NormLap/cancer_specific/gene2num{dataset_nm}{edge_ty}_k{k}_amt{edge_amt}_{scale}_Random.pkl', 'wb') as f:
                                pkl.dump(g2n, f)
                            names = [f'{dataset_nm}Cancer1{edge_ty}', f'{dataset_nm}Cancer2{edge_ty}', f'{dataset_nm}Healthy1{edge_ty}', f'{dataset_nm}Healthy2{edge_ty}']
                            name = names[0]
                            ei2file(ei_c1, g2n, f'{name}_k{k}_amt{edge_amt}_{scale}_Random')
                            name = names[1]
                            ei2file(ei_c2, g2n, f'{name}_k{k}_amt{edge_amt}_{scale}_Random')
                            name = names[2]
                            ei2file(ei_h1, g2n, f'{name}_k{k}_amt{edge_amt}_{scale}_Random')
                            name = names[3]
                            ei2file(ei_h2, g2n, f'{name}_k{k}_amt{edge_amt}_{scale}_Random')
            else:
                
                # Get Real Genes
                for scale in scale_modes:
                    n1, n2, c1, c2, tf_names = preprocess_data(Cancer, Healthy, k, scale)
                    print(n1.shape, n2.shape, c1.shape, c2.shape)
                    folder = 'NormLap/cancer_specific/'
                    pd.DataFrame(n1, columns=tf_names).to_csv(f'NormLap/cancer_specific/Healthy1_{k}_{scale}_SpecificGenes.csv', index=False)
                    pd.DataFrame(n2, columns=tf_names).to_csv(f'NormLap/cancer_specific/Healthy2_{k}_{scale}_SpecificGenes.csv', index=False)
                    pd.DataFrame(c1, columns=tf_names).to_csv(f'NormLap/cancer_specific/Cancer1_{k}_{scale}_SpecificGenes.csv', index=False)
                    pd.DataFrame(c2, columns=tf_names).to_csv(f'NormLap/cancer_specific/Cancer2_{k}_{scale}_SpecificGenes.csv', index=False)
                    for edge_ty in edge_tys:
                        print(f'# Genes: {len(tf_names)}')
                        df_h1 = get_adjacency_df(n1, edge_ty, tf_names)
                        df_h2 = get_adjacency_df(n2, edge_ty, tf_names)
                        df_c1 = get_adjacency_df(c1, edge_ty, tf_names)
                        df_c2 = get_adjacency_df(c2, edge_ty, tf_names)
                        for edge_per in edge_pers:
                            ei_c1 = df2ei_per(df_c1, edge_per)
                            ei_c2 = df2ei_per(df_c2, edge_per)
                            ei_h1 = df2ei_per(df_h1, edge_per)
                            ei_h2 = df2ei_per(df_h2, edge_per)
                            u1 = np.unique(ei_c1)
                            u2 = np.unique(ei_c2)
                            u3 = np.unique(ei_h1)
                            u4 = np.unique(ei_h2)
                            genes = list(set(u1) | set(u2) | set(u3) | set(u4))
                            genes = np.unique(genes)
                            genes.sort()
                            g2n = dict(zip(genes, range(len(genes))))
                            with open(f'NormLap/cancer_specific/gene2num{dataset_nm}{edge_ty}_k{k}_per{edge_per}_{scale}_FeatSelect.pkl', 'wb') as f:
                                pkl.dump(g2n, f)
                            names = [f'{dataset_nm}Cancer1{edge_ty}', f'{dataset_nm}Cancer2{edge_ty}', f'{dataset_nm}Healthy1{edge_ty}', f'{dataset_nm}Healthy2{edge_ty}']
                            name = names[0]
                            ei2file(ei_c1, g2n, f'{name}_k{k}_per{edge_per}_{scale}_FeatSelect')
                            name = names[1]
                            ei2file(ei_c2, g2n, f'{name}_k{k}_per{edge_per}_{scale}_FeatSelect')
                            name = names[2]
                            ei2file(ei_h1, g2n, f'{name}_k{k}_per{edge_per}_{scale}_FeatSelect')
                            name = names[3]
                            ei2file(ei_h2, g2n, f'{name}_k{k}_per{edge_per}_{scale}_FeatSelect')
                        
                        for edge_amt in edge_amts:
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
                            with open(f'NormLap/cancer_specific/gene2num{dataset_nm}{edge_ty}_k{k}_amt{edge_amt}_{scale}_FeatSelect.pkl', 'wb') as f:
                                pkl.dump(g2n, f)
                            names = [f'{dataset_nm}Cancer1{edge_ty}', f'{dataset_nm}Cancer2{edge_ty}', f'{dataset_nm}Healthy1{edge_ty}', f'{dataset_nm}Healthy2{edge_ty}']
                            name = names[0]
                            ei2file(ei_c1, g2n, f'{name}_k{k}_amt{edge_amt}_{scale}_FeatSelect')
                            name = names[1]
                            ei2file(ei_c2, g2n, f'{name}_k{k}_amt{edge_amt}_{scale}_FeatSelect')
                            name = names[2]
                            ei2file(ei_h1, g2n, f'{name}_k{k}_amt{edge_amt}_{scale}_FeatSelect')
                            name = names[3]
                            ei2file(ei_h2, g2n, f'{name}_k{k}_amt{edge_amt}_{scale}_FeatSelect')