# https://maayanlab.cloud/archs4/download.html

import archs4py as a4
import pandas as pd
import numpy as np
import scanpy as sc
import multiprocessing
from sklearn.feature_selection import SelectKBest, chi2, f_classif, f_regression,mutual_info_classif, mutual_info_regression
from sklearn.svm import SVR
import random
from sklearn.preprocessing import StandardScaler, Normalizer
import gzip
import h5py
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
from distributed import LocalCluster, Client
from gprofiler import GProfiler
from scipy import stats
import pingouin as pg
from joblib import Parallel, delayed
from itertools import combinations
def get_genes_that_map(N=1500, rt=50, st=0.02, det=True, agg=True, ver='1.11'):
    species = 'mouse'
    if ver == 'latest':
        fn = f'{species}_gene_v2.{ver}.h5'
    elif ver == '1.11':
        fn = f'{species}_matrix_v11.h5'
    else:
        fn = f'{species}_gene_v{ver}.h5'
    if not os.path.isfile(fn):
        file_path = a4.download.counts('mouse', path="", version=ver)
    counts = a4.data.rand(fn, N, remove_sc=True)
    filtered_exp = a4.utils.filter_genes(counts, readThreshold=rt, sampleThreshold=st, deterministic=det, aggregate=agg)
    filtered_exp = a4.utils.aggregate_duplicate_genes(filtered_exp)
    print(filtered_exp, type(filtered_exp))
    mouse_idx = list(filtered_exp.columns)
    feat = filtered_exp.T
    print(feat, type(feat))
    genes = list(feat.columns)
    dct = convert_dict(genes, 'mmusculus')
    mappable = list(dct.keys())
    mapped2 = []
    for m in mappable:
        mapped2.append(dct[m])
    print(f'# Mappable: {len(mappable)}')
    os.remove(fn)
    species = 'human'
    if ver == 'latest':
        fn = f'{species}_gene_v2.{ver}.h5'
    elif ver == '1.11':
        fn = f'{species}_matrix_v11.h5'
    else:
        fn = f'{species}_gene_v{ver}.h5'
    if not os.path.isfile(fn):
        file_path = a4.download.counts('human', path="", version=ver)
    counts = a4.data.rand(fn, N, remove_sc=True)
    filtered_exp = a4.utils.filter_genes(counts, readThreshold=rt, sampleThreshold=st, deterministic=det, aggregate=agg)
    human_idx = list(filtered_exp.columns)
    feat = filtered_exp.T
    genes = list(feat.columns)
    os.remove(fn)
    mle = []
    mp2 = []
    for m in mappable:
        m1 = dct[m]
        if m1 in genes:
            mle.append(m)
            mp2.append(m1)
    print(f'# Mappable: {len(mle)}')
    return mle, mp2, mouse_idx, human_idx, dct
def handle_download(species, mappable, mapped2, mouse_idx, human_idx, dct, ver='latest', rt=50, st=0.02, det=True, agg=True, dw=True, frac=0.5):
    # file_path = a4.download.counts(species, path="", version="latest")
    if ver == 'latest':
        fn = f'{species}_gene_v2.{ver}.h5'
    elif ver == '1.11':
        fn = f'{species}_matrix_v11.h5'
    else:
        fn = f'{species}_gene_v{ver}.h5'
    if dw == True and not os.path.isfile(fn):
        file_path = a4.download.counts(species, path="", version=ver)
    if species == 'human':
        idx = human_idx
    else:
        idx = mouse_idx
    counts = a4.data.samples(fn, idx)
    filtered_exp = a4.utils.filter_genes(counts, readThreshold=rt, sampleThreshold=st, deterministic=det, aggregate=agg)
    feat = filtered_exp.T
    if species == 'human':
        feat = feat[mapped2]
    else:
        feat = feat[mappable]
        feat = feat.rename(columns=dct)
    if dw == True:
        os.remove(fn)
    feat = feat.loc[:,~feat.columns.duplicated()].copy()
    feat = feat.loc[~feat.index.duplicated(),:].copy()
    feat1 = feat.sample(frac = frac)
    feat2 = feat.drop(feat1.index)
    return feat1, feat2
def get_all_genes(df):
    l1 = df['from'].unique().tolist()
    l2 = df['to'].unique().tolist()
    genes = list(set(l1) | set(l2))
    genes = [str(g) for g in genes]
    genes.sort()
    return genes
def convert_dict(genes, species):
    gp = GProfiler(return_dataframe=True)
    df = gp.orth(organism=species,
                query=genes,
                target='hsapiens')
    inc = list(df['incoming'])
    conv = list(df['name'])
    d = dict()
    for i in range(0, len(inc)):
        if conv[i] != 'N/A':
            d[inc[i]] = conv[i]
    return d
def df2ei_amt(df, amt):
    curr = df.sort_values(by="Weight", ascending=False)
    # print(curr)
    p1 = list(curr['P1'])
    p2 = list(curr['P2'])
    ei = []
    s = set()
    i = 0
    while len(ei) < amt:
        a1 = p1[i]
        b1 = p2[i]
        if a1 < b1:
            a = a1
            b = b1
        else:
            a = b1
            b = a1
        if (a, b) not in s:
            ei.append([a, b])
            s.add((a, b))
            s.add((b, a))
        i += 1
    return np.array(ei)
def ei2file(og, g2n, name):
    print(name)
    ei = []
    df = []
    for i in range(0, og.shape[0]):
        p1 = g2n[og[i, 0]]
        p2 = g2n[og[i, 1]]
        if p1 < p2:
            ei.append([p1, p2])
            df.append([og[i, 0], og[i, 1]])
        else:
            ei.append([p2, p1])
            df.append([og[i, 1], og[i, 0]])
    ei = np.array(ei)
    np.save(f'{name}EdgeIndex.npy', ei)
    df = pd.DataFrame(df, columns=['P1', 'P2'])
    df.to_csv(f'{name}GeneNameEdgeIndex.csv', index=False)
    print(f'{name} # Edges: {len(ei)}, {np.max(ei)}, {np.min(ei)}, {np.unique(ei).shape}')
    return ei
def get_gene_dct(dct, folder, name):
    genes = []
    for key in list(dct.keys()):
        genes = list(set(genes) | set(np.unique(dct[key])))
    genes = np.unique(genes)
    genes.sort()
    g2n = dict(zip(genes, range(len(genes))))
    with open(f'{folder}gene2num{name}.pkl', 'wb') as f:
        pkl.dump(g2n, f)
    return g2n
def read_dct(file):
    with open(file, 'rb') as file:
        data = pkl.load(file)
    return data
def dct2edges(file, species):
    dct = read_dct(file)
    cols = list(dct.columns)
    s = set()
    df = []
    arr = dct.to_numpy()
    s = list(combinations([i for i in range(0, len(cols))],2))
    print(s[0:5], len(s))
    df = pd.DataFrame(Parallel(n_jobs=-1)(delayed(get_weights)(arr, idxs, cols) for idxs in s), columns=['P1', 'P2', 'Weight'])
    if species == 'mouse':
        genes = list(set(df['P1']) | set(df['P2']))
        dct = convert_dict(genes, 'mmusculus')
        keys = list(dct.keys())
        df = df[(df['P1'].isin(keys)) & (df['P2'].isin(keys))]
        df['P1'] = df['P1'].map(dct)
        df['P2'] = df['P2'].map(dct)
    return df
def get_adjacency_df(feat, ty, seed=777):
    if ty == 'GRNBoost2':
        df = get_adjacency_df_grnboost(feat, seed=seed)
    elif ty == 'GENIE3':
        df = get_adjacency_df_genie3(feat, seed=seed)
    elif ty == 'WGCNA':
        df = get_adjacency_df_wgcna(feat)
    elif ty == 'Correlation':
        df = get_adjacency_df_correlation(feat)
    else:
        df = []
    # if species == 'mouse':
    #     genes = list(set(df['P1']) | set(df['P2']))
    #     dct = convert_dict(genes, 'mmusculus')
    #     keys = list(dct.keys())
    #     df = df[(df['P1'].isin(keys)) & (df['P2'].isin(keys))]
    #     df['P1'] = df['P1'].map(dct)
    #     df['P2'] = df['P2'].map(dct)
    return df
def get_weights(adj, idx, tf_names):
    i = tf_names[idx[0]]
    j = tf_names[idx[1]]
    w1 = abs(adj[idx[0], idx[1]])
    w2 = abs(adj[idx[1], idx[0]])
    if i < j:
        p1 = i
        p2 = j
    else:
        p1 = j
        p2 = i
    return p1, p2, max(w1, w2)
def get_adjacency_df_wgcna(feat):
    adj = PyWGCNA.WGCNA.adjacency(feat)
    tf_names = list(feat.columns)
    s = list(combinations([i for i in range(0, len(tf_names))],2))
    df = pd.DataFrame(Parallel(n_jobs=-1)(delayed(get_weights)(adj, idxs, tf_names) for idxs in s), columns=['P1', 'P2', 'Weight'])
    return df
def get_adjacency_df_genie3(feat, seed=777):
    arr = feat.to_numpy()
    tf_names = list(feat.columns)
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
def get_adjacency_df_grnboost(feat, seed=777):
    arr = feat.to_numpy()
    tf_names = list(feat.columns)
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
def get_corr(arr, idx, tf_names):
    i = tf_names[idx[0]]
    j = tf_names[idx[1]]
    corr = stats.pearsonr(arr[:, idx[0]], arr[:, idx[1]])[0]
    weight = abs(corr)
    if i < j:
        p1 = i
        p2 = j
    else:
        p1 = j
        p2 = i
    return p1, p2, weight
def get_adjacency_df_correlation(feat):
    # cols = list(feat.columns)
    # print(cols[0:5])
    # df = pg.pairwise_corr(feat, method='pearson')
    # df = df[['X','Y','r']]
    # df['r'] = abs(df['r'])
    # df = df.rename({'X': 'P1', 'Y': 'P2', 'r': 'Weight'}, axis=1)
    arr = feat.to_numpy()
    tf_names = list(feat.columns)
    s = list(combinations([i for i in range(0, len(tf_names))],2))
    df = pd.DataFrame(Parallel(n_jobs=-1)(delayed(get_corr)(arr, idxs, tf_names) for idxs in s), columns=['P1', 'P2', 'Weight'])
    return df
def featSelect(subset_dct, class_dct, k):
    print('feat select')
    lst = []
    for key in list(subset_dct.keys()):
        curr = subset_dct[key]
        ng = curr.shape[1]
        curr['target'] = class_dct[key]
        lst.append(curr)
    X = pd.concat(lst, axis=0)
    print(X)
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
def get_genes(selection, k, subset_dct, class_dct, genes):
    if selection == 'random':
        tf_names = randomSelect(genes, k)
    else:
        tf_names = featSelect(subset_dct, class_dct, k)
    return tf_names
def standardization(df, method):
    if method == 'standardization':
        st = StandardScaler() # Standardization
        scaled = st.fit_transform(df)
        res = pd.DataFrame(scaled, columns=df.columns)
    elif method == 'normalization':
        st = Normalizer()
        scaled = st.fit_transform(df)
        res = pd.DataFrame(scaled, columns=df.columns)
    else:
        res = df.copy()
    print(res.head(), method)
    return res
def handle_experiment(k, edge_tys, edge_handle, edge_amt, mypath, df_dct, subset_dct, class_dct, genes, standard, seed=777):
    for selection in ['top', 'random']:
        tf_names = get_genes(selection, k, subset_dct, class_dct, genes)
        print(tf_names[0:5])
        curr_dct = dict()
        for key in list(df_dct.keys()):
            curr = standardization(df_dct[key].copy()[tf_names], standard)
            print(k, curr.shape, len(tf_names))
            curr_dct[key] = curr
            curr.to_csv(f'{mypath}{key}_{k}_{selection}_{standard}.csv', index=False)
            print(curr)
        for edge_ty in edge_tys:
            eis_dct = dict()
            for key in list(curr_dct.keys()):
                curr = curr_dct[key]
                print(curr)
                df_ei = get_adjacency_df(curr, edge_ty, seed=seed)
                print(df_ei.head())
                if edge_handle == 'amt':
                    ei = df2ei_amt(df_ei, edge_amt)
                else:
                    ei = df2ei_per(df_ei, edge_amt)
                eis_dct[key] = ei
                print(ei.shape, ei[0:5, :])
            print(eis_dct)
            g2n = get_gene_dct(eis_dct, mypath, f'{edge_ty}_k{k}_{edge_handle}{edge_amt}_{selection}_{standard}')
            for name in list(eis_dct.keys()):
                ei = ei2file(eis_dct[name], g2n, f'{mypath}{name}{edge_ty}_k{k}_{edge_handle}{edge_amt}_{selection}_{standard}')
                print(ei.shape)
if __name__ == '__main__':
    N = 15000
    df_dct = dict()
    frac = 0.5
    mypath = 'NormLap/archs4_exp/'
    rt = 50
    st = 0.02
    det = True
    agg = True
    dw = True
    ver = 'latest'
    ver = '2.5'
    # mappable, mapped2, mouseidx, humanidx, dct = get_genes_that_map(N=N, rt=rt, st=st, det=det, agg=agg, ver=ver)
    species = ['human', 'mouse']
    seed = 777
    # vers = list(a4.versions())
    # vers = ['1.11', '2.1.2', '2.2', '2.3', '2.4', '2.5', 'latest']
    # vers = ['1.11']
    # vers = 'latest'
    # ver = '1.11'
    df_dct = dict()
    subset_dct = dict()
    class_dct = dict()
    ct = 0
    for spec in species:
        # feat1, feat2 = handle_download(spec, mappable, mapped2, mouseidx, humanidx, dct, ver=ver, rt=rt, st=st, det=det, agg=agg, dw=dw, frac=frac)
        # feat1.to_csv(mypath + f'Feat1{spec}.csv', index=False)
        # feat2.to_csv(mypath + f'Feat2{spec}.csv', index=False)
        feat1 = pd.read_csv(mypath + f'Feat1{spec}.csv')
        feat2 = pd.read_csv(mypath + f'Feat2{spec}.csv')
        df_dct[f'Feat1{spec}'] = feat1
        df_dct[f'Feat2{spec}'] = feat2
        print(spec, feat1.shape, feat2.shape)
        subset_dct[f'Feat1{spec}'] = feat1
        class_dct[f'Feat1{spec}'] = ct
        ct += 1
    shared = []
    ct = 0
    for feat in list(df_dct.keys()):
        curr = list(df_dct[feat].columns)
        if ct == 0:
            shared = curr
            ct += 1
        else:
            shared = list(set(shared) & set(curr))
    shared = np.unique(shared)
    for feat in list(df_dct.keys()):
        df_dct[feat] = df_dct[feat][shared]
        print(df_dct[feat].shape, list(df_dct[feat].columns)[0:5])
    for feat in list(subset_dct.keys()):
        subset_dct[feat] = subset_dct[feat][shared]
        print(subset_dct[feat].shape, list(subset_dct[feat].columns)[0:5])
    print(df_dct)
    print(subset_dct)
    print(class_dct)
    genes = shared
    k = 150
    edge_handle = 'amt'
    edge_amt = 825
    standard = 'normalization'
    edge_tys = ['WGCNA']
    handle_experiment(k, edge_tys, edge_handle, edge_amt, mypath, df_dct, subset_dct, class_dct, genes, standard, seed=seed)
    print('exp 1')
    
    N = 15000
    df_dct = dict()
    frac = 0.5
    mypath = 'NormLap/archs4_exp/'
    rt = 50
    st = 0.02
    det = True
    agg = True
    dw = True
    ver = 'latest'
    ver = '2.5'
    # mappable, mapped2, mouseidx, humanidx, dct = get_genes_that_map(N=N, rt=rt, st=st, det=det, agg=agg, ver=ver)
    species = ['human', 'mouse']
    seed = 777
    # vers = list(a4.versions())
    # vers = ['1.11', '2.1.2', '2.2', '2.3', '2.4', '2.5', 'latest']
    # vers = ['1.11']
    # vers = 'latest'
    # ver = '1.11'
    df_dct = dict()
    subset_dct = dict()
    class_dct = dict()
    ct = 0
    for spec in species:
        # feat1, feat2 = handle_download(spec, mappable, mapped2, mouseidx, humanidx, dct, ver=ver, rt=rt, st=st, det=det, agg=agg, dw=dw, frac=frac)
        # feat1.to_csv(mypath + f'Feat1{spec}.csv', index=False)
        # feat2.to_csv(mypath + f'Feat2{spec}.csv', index=False)
        feat1 = pd.read_csv(mypath + f'Feat1{spec}.csv')
        feat2 = pd.read_csv(mypath + f'Feat2{spec}.csv')
        df_dct[f'Feat1{spec}'] = feat1
        df_dct[f'Feat2{spec}'] = feat2
        print(spec, feat1.shape, feat2.shape)
        subset_dct[f'Feat1{spec}'] = feat1
        class_dct[f'Feat1{spec}'] = ct
        ct += 1
    shared = []
    ct = 0
    for feat in list(df_dct.keys()):
        curr = list(df_dct[feat].columns)
        if ct == 0:
            shared = curr
            ct += 1
        else:
            shared = list(set(shared) & set(curr))
    shared = np.unique(shared)
    for feat in list(df_dct.keys()):
        df_dct[feat] = df_dct[feat][shared]
        print(df_dct[feat].shape, list(df_dct[feat].columns)[0:5])
    for feat in list(subset_dct.keys()):
        subset_dct[feat] = subset_dct[feat][shared]
        print(subset_dct[feat].shape, list(subset_dct[feat].columns)[0:5])
    print(df_dct)
    print(subset_dct)
    print(class_dct)
    k = 1300
    edge_handle = 'amt'
    edge_amt = 1875
    standard = 'standardization'
    edge_tys = ['WGCNA']
    handle_experiment(k, edge_tys, edge_handle, edge_amt, mypath, df_dct, subset_dct, class_dct, genes, standard, seed=seed)
    print('exp 4')