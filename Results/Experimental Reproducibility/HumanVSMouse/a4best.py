# https://maayanlab.cloud/archs4/download.html
from SiGhS.stat_functions import draw_bootstrap_sample, snlaplacian_spectral_difference, laplacian_spectral_difference, basic_spectral_difference, canberra_adjacency_difference, jaccard_adjacency_difference, manhattan_adjacency_difference, averagepath_difference, clustering_difference, deltacon_difference, nlsd_difference, network_portrait_divergence, diameter_difference, euclidean_adjacency_difference
import archs4py as a4
from SiGhS import SiGhs
import pandas as pd
import numpy as np
import scanpy as sc
import networkx as nx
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
import optuna
import optunahub
import torch.optim as optim
from tqdm import tqdm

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
    mouse_idx = list(filtered_exp.columns)
    feat = filtered_exp.T
    genes = list(feat.columns)
    dct = convert_dict(genes, 'mmusculus')
    mappable = list(dct.keys())
    mapped2 = []
    for m in mappable:
        mapped2.append(dct[m])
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
    arr = feat.to_numpy()
    tf_names = list(feat.columns)
    s = list(combinations([i for i in range(0, len(tf_names))],2))
    df = pd.DataFrame(Parallel(n_jobs=-1)(delayed(get_corr)(arr, idxs, tf_names) for idxs in s), columns=['P1', 'P2', 'Weight'])
    return df
def featSelect(subset_dct, class_dct, k):
    lst = []
    for key in list(subset_dct.keys()):
        curr = subset_dct[key]
        ng = curr.shape[1]
        curr['target'] = class_dct[key]
        lst.append(curr)
    X = pd.concat(lst, axis=0)
    x = X.iloc[:,:ng]
    y = X.iloc[:,ng]
    selector = SelectKBest(f_classif, k=k)
    selector.fit(x, y)
    cols_anova = np.array(selector.get_support(indices=True))
    cols = np.array(list(X.columns))
    out = cols[cols_anova].tolist()
    out.sort()
    return out
def randomSelect(genes, k):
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
        res = df
    return res
def get_graph(subset, nn):
    g = nx.Graph()
    g.add_nodes_from([i for i in range(0, nn)])
    g.add_edges_from(subset.tolist())
    return g
def get_res(g1, g2):
    nds = SiGhs(g1, g2, aligned_nodes=True, compart_model='ChungLu', sim=100, return_graphs=False)
    res = nds.results()[0]
    return res
def shared_edges(G1, G2):
    e1 = [e for e in G1.edges]
    e2 = [e for e in G2.edges]
    ne1 = G1.number_of_edges()
    ne2 = G2.number_of_edges()
    ct = 0
    if ne1 < ne2:
        for e in e1:
            if e in e2 or (e[1], e[0]) in e2:
                ct += 1
    else:
        for e in e2:
            if e in e1 or (e[1], e[0]) in e1:
                ct += 1
    per = 100 * ct / (ne1 + ne2 - ct)
    return per
def handle_experiment(k, edge_ty, edge_handle, edge_amt, standard, seed=777):
    
    mypath = 'NormLap/archs4_exp/'
    df_dct = dict()
    subset_dct = dict()
    class_dct = dict()
    ct = 0
    species = ['human', 'mouse']
    for spec in species:
        feat1 = pd.read_csv(mypath + f'Feat1{spec}.csv')
        feat2 = pd.read_csv(mypath + f'Feat2{spec}.csv')
        df_dct[f'Feat1{spec}'] = feat1
        df_dct[f'Feat2{spec}'] = feat2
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
    for feat in list(subset_dct.keys()):
        subset_dct[feat] = subset_dct[feat][shared]
    genes = shared
    selection = 'top'
    tf_names = get_genes(selection, k, subset_dct, class_dct, genes)
    curr_dct = dict()
    for key in list(df_dct.keys()):
        curr = standardization(df_dct[key].copy()[tf_names], standard)
        curr_dct[key] = curr
    eis_dct = dict()
    gs = []
    for key in list(curr_dct.keys()):
        curr = curr_dct[key]
        df_ei = get_adjacency_df(curr, edge_ty, seed=seed)
        if edge_handle == 'amt':
            ei = df2ei_amt(df_ei, edge_amt)
        else:
            ei = df2ei_per(df_ei, edge_amt)
        eis_dct[key] = ei
        new = np.unique(ei).tolist()
        gs = list(set(gs) | set(new))
    nn = len(gs)
    mouse1 = get_graph(eis_dct['Feat1mouse'], nn)
    mouse2 = get_graph(eis_dct['Feat2mouse'], nn)
    human1 = get_graph(eis_dct['Feat1human'], nn)
    human2 = get_graph(eis_dct['Feat2human'], nn)
    # m = network_portrait_divergence().graph_difference(mouse1, mouse2)
    # h = network_portrait_divergence().graph_difference(human1, human2)
    # mh1 = network_portrait_divergence().graph_difference(mouse1, human1)
    # mh2 = network_portrait_divergence().graph_difference(mouse1, human2)
    m = get_res(mouse1, mouse2)
    h = get_res(human1, human2)
    mh1 = get_res(mouse1, human1)
    mh2 = get_res(mouse1, human2)
    mh3 = get_res(mouse2, human1)
    mh4 = get_res(mouse2, human2)
    return m, h, mh1, mh2, mh3, mh4
def objective(trial):
    # k = trial.suggest_categorical('k', [i for i in range(100, 2000)])
    k = trial.suggest_categorical('k', [i for i in range(100, 1500, 50)])
    edge_ty = trial.suggest_categorical('edge_ty', ['GRNBoost2', 'WGCNA', 'Correlation'])
    # edge_ty = 'WGCNA'
    edge_handle = 'amt'
    edge_amt = trial.suggest_categorical('edge_amt', [i for i in range(100, 1500, 25)])
    standard = trial.suggest_categorical('standard', ['standardization', 'normalization', 'nostandardization'])
    m, h, mh1, mh2, mh3, mh4 = handle_experiment(k, edge_ty, edge_handle, edge_amt, standard, seed=777)
    return m, h, mh1, mh2, mh3, mh4
if __name__ == '__main__':
    n_trials = 500
    pruner = optuna.pruners.HyperbandPruner()
    mod = optunahub.load_module("samplers/auto_sampler")
    sampler = mod.AutoSampler()
    study = optuna.create_study(directions=['maximize', 'maximize', 'minimize', 'minimize', 'minimize', 'minimize'], sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=n_trials, n_jobs=1)
    print(study.best_params)