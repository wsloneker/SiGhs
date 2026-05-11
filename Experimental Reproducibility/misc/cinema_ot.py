import numpy as np
import pandas as pd
import scanpy as sc
import cinemaot as co
import anndata
import pickle
import PyWGCNA
from arboreto.utils import load_tf_names
from arboreto.algo import grnboost2
import pertpy as pt

def get_adjacency_df(geneExpfile, name, ty, tf_names):
    if ty == 'GRNBoost2':
        df = get_adjacency_df_grnboost(geneExpfile, name, tf_names)
    else:
        df = get_adjacency_df_wgcna(geneExpfile, name)
    lst = list(df['Weight'])
    avg = np.mean(lst)
    print(f'avg weight {avg}')
    return df
def get_adjacency_df_grnboost(geneExpfile, name, tf_names):
    df = pd.read_csv(geneExpfile)
    network = grnboost2(expression_data=df,
                        tf_names=tf_names)
    df = network.rename({'TF': 'P1', 'target': 'P2', 'importance': 'Weight'}, axis=1)
    print(df.head())
    df.to_csv(f'perturb/{name}EdgeIndexDataFrameGRN.csv', index=False)
    return df
def get_adjacency_df_wgcna(geneExpfile, name):
    # print(geneExpfile)
    print(pd.read_csv(geneExpfile).head())
    pyWGCNA = PyWGCNA.WGCNA(name=name, species='homo sapiens', geneExpPath=geneExpfile, outputPath='NormLap/perturb/', save=True, TPMcutoff=-1)
    pyWGCNA.preprocess()
    dat = pd.read_csv(geneExpfile)
    adj = PyWGCNA.WGCNA.adjacency(datExpr=dat)
    print(type(adj), adj[0, 0], adj[0, 0] > 0)
    mx = 0
    print(adj.shape)
    ei = []
    for i in range(0, adj.shape[0]):
        for j in range(0, adj.shape[1]):
            if i != j:
                ei.append([cols[i], cols[j], adj[i, j]])
    df = pd.DataFrame(ei, columns=['P1', 'P2', 'Weight'])
    print(df.head())
    df.to_csv(f'perturb/{name}EdgeIndexDataFrame.csv', index=False)
    return df
def df2ei(df, name, weight_amt):
    # df = df[df['Retain'] == True]
    df = df.sort_values('Weight', ascending=False)
    print(df.head(), df.shape)
    # df = df[df['Weight'] >= weight_amt]
    p1 = list(df['P1'])
    p2 = list(df['P2'])
    ei = []
    print(p1[0:5], p2[0:5])
    s = set()
    i = 0
    while len(ei) < amt:
        a = p1[i]
        b = p2[i]
        # print(a, b)
        if (a, b) not in s:
            ei.append([a, b])
            s.add((a, b))
            s.add((b, a))
        i += 1
    # np.save(f'NormLap/perturb/{name}EdgeIndex.npy', ei)
    return ei
def process_file(file_name, amt, ty, tf_names):
    print(dataset_name)
    name - f'{file_name}{ty}'
    name = name.replace(' ', '')
    df = get_adjacency_df(file_name, name, ty, tf_names)
    ei = df2ei(df, dataset_name, amt)
    # print(f'{dataset_name} # Edges: {len(ei)}, {np.max(ei)}, {np.min(ei)}, {np.unique(ei).shape}')
    return ei
def ei2file(genes, g2n, name):
    print(name)
    ei = []
    for i in range(0, genes.shape[0]):
        p1 = g2n[genes[i, 0]]
        p2 = g2n[genes[i, 1]]
        ei.append([p1, p2])
    ei = np.array(ei)
    np.save(f'perturb/{name}EdgeIndex.npy', ei)
    print(f'{name} # Edges: {len(ei)}, {np.max(ei)}, {np.min(ei)}, {np.unique(ei).shape}')
    return ei

ad = pt.dt.cinemaot_example()
print(ad)
d = {'obs': ['perturbation', 'n_genes', 'n_genes_by_counts', 'total_counts', 'total_counts_mt', 'pct_counts_mt', 'batch', 'leiden', 'cell_type0528'],
    'var': ['highly_variable', 'means', 'dispersions', 'dispersions_norm', 'mean', 'std'],
    'uns': ['batch_colors', 'cell_type0528_colors', 'hvg', 'leiden', 'leiden_colors', 'log1p', 'neighbors', 'pca', 'perturbation_colors', 'umap'],
    'obsm': ['X_pca', 'X_umap', 'cf'],
    'varm': ['PCs'],
    'obsp': ['connectivities', 'distances']
    }
for el in d['obs']:
    print(el, ad.obs[el].shape)
for el in d['var']:
    print(el, ad.var[el].shape)
# for el in d['uns']:
#     print(el, ad.uns[el].shape)
for el in d['obsm']:
    print(el, ad.obsm[el].shape)
for el in d['varm']:
    print(el, ad.varm[el].shape)
for el in d['obsp']:
    print(el, ad.obsp[el].shape)
perturbs = np.unique(ad.obs['perturbation'])
cell_types = np.unique(ad.obs['cell_type0528'])
genes = list(ad.obs['perturbation'].to_frame().columns)
print(genes[0:5], len(genes))
g2n = dict()
for i in range(0, len(genes)):
    g2n[genes[i]] = i
with open('perturb/interferon_perturb_gene2num.pickle', 'wb') as handle:
        pickle.dump(g2n, handle, protocol=pickle.HIGHEST_PROTOCOL)
tf_names = list(g2n.keys())
amt = 1000
for ty in tys:
    for perturb in perturbs:
        # curr_pseudo = adata_pb[adata_pb['perturbation'] == perturb]
        # print(curr_pseudo)
        # x = curr_pseudo.obs['perturbation']
        # df = pd.DataFrame(x, columns=tf_names)
        # name = f'perturb/{perturb}PseudoBulk.csv'
        # dataset_name = f'perturb/{perturb}PseudoBulk{ty}'
        # df.to_csv(name)
        # ei = process_file(name, dataset_name, amt, ty, tf_names)
        # ei = ei2file(ei, g2n, name)
        for cell in cell_types:
            data = ad[ad['perturbation'] == perturb & ad['cell_type0528'] == cell]
            print(data)
            x = data.obs['perturbation']
            df = pd.DataFrame(x, columns=tf_names)
            name = f'perturb/{perturb}{cell}SC{ty}.csv'
            dataset_name = f'perturb/{perturb}{cell}SC{ty}'
            df.to_csv(name)
            ei = process_file(name, dataset_name, amt, ty, tf_names)
            ei = ei2file(ei, g2n, name)