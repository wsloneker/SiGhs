from SiGhS import SiGhs
import pandas as pd
import networkx as nx
import time
import numpy as np
import matplotlib.pyplot as plt
import random
import torch
import os
import sys
from joblib import Parallel, delayed
import geckodriver_autoinstaller
from tqdm import tqdm
import pickle as pkl
import optuna
import pydot
import graphviz
geckodriver_autoinstaller.install()
from SiGhS.stat_functions import draw_bootstrap_sample, snlaplacian_spectral_difference, laplacian_spectral_difference, basic_spectral_difference, canberra_adjacency_difference, jaccard_adjacency_difference, manhattan_adjacency_difference, averagepath_difference, clustering_difference, deltacon_difference, nlsd_difference, network_portrait_divergence, diameter_difference, euclidean_adjacency_difference
from collections import Counter
import igraph as ig
from math import sqrt
import netlsd
import numba
from numpy import concatenate, square, trace, amax
import random
from scipy.sparse import csc_matrix, identity, diags
from scipy.stats import entropy
import warnings
import json
from datasets import load_dataset
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
import biographs as bg
import urllib.request
from urllib.request import urlopen
from urllib.error import *
from os import listdir
from os.path import isfile, join
warnings.filterwarnings('ignore')
warnings.simplefilter('ignore')
def get_met_calc(metric):
    if metric == 'NPD':
        metric_calc = network_portrait_divergence(weighted=True)
    elif metric == 'averagepath':
        metric_calc = averagepath_difference()
    elif metric == 'clustering':
        metric_calc = clustering_difference()
    elif metric == 'diameter':
        metric_calc = diameter_difference()
    elif metric == 'euclidean_adjacency':
        metric_calc = euclidean_adjacency_difference()
    elif metric == 'manhattan_adjacency':
        metric_calc = manhattan_adjacency_difference()
    elif metric == 'jaccard_adjacency':
        metric_calc = jaccard_adjacency_difference()
    elif metric == 'canberra_adjacency':
        metric_calc = canberra_adjacency_difference()
    # elif metric == 'gcd':
    #     metric_calc = 
    elif metric == 'laplacian_spectral':
        metric_calc = laplacian_spectral_difference()
    elif metric == 'symmetric_normalized_laplacian_spectral':
        metric_calc = snlaplacian_spectral_difference()
    elif metric == 'basic_spectral':
        metric_calc = basic_spectral_difference()
    elif metric == 'deltacon':
        metric_calc = deltacon_difference()
    elif metric == 'nlsd':
        metric_calc = nlsd_difference()
    else:
        metric_calc = 'NotImplemented'
    return metric_calc
def networkx2ei(g):
    ei = [e for e in g.edges]
    l1 = []
    l2 = []
    w = []
    mx = 0
    for i in range(0, len(ei)):
        p1 = ei[i][0]
        p2 = ei[i][1]
        l1.append(p1)
        l2.append(p2)
    return np.array([l1, l2])
def networkx2adjuw(g):
    arr = networkx2ei(g)
    adj = np.zeros((g.number_of_nodes(), g.number_of_nodes()))
    for i in range(0, arr.shape[1]):
        p1 = int(arr[0, i])
        p2 = int(arr[1, i])
        adj[p1][p2] = 1
    return adj
def visualizaton(graph1, graph2, name, exp1, exp2):
    el1 = networkx2adjuw(graph1) # Convert the graph to an unweighted adjacency matrix for easy subtraction
    # Values only take value zero or one 
    el2 = networkx2adjuw(graph2) # Convert the graph to an unweighted adjacency matrix for easy subtraction
    res = el2 - el1 # Subtract adjacency matrices
    u1_1 = []
    u1_2 = []
    u2_1 = []
    u2_2 = []
    s1 = []
    s2 = []
    shared = set()
    for i in range(0, el1.shape[0]):
        for j in range(el1.shape[1]):
            if res[i][j] == 0:
                if el1[i][j] == 1:
                    s1.append(i)
                    s2.append(j)
                    shared.add((i, j))
            elif res[i][j] == -1:
                u1_1.append(i)
                u1_2.append(j)
            else:
                u2_1.append(i)
                u2_2.append(j)
    shared_ei = np.array([s1, s2]) # edge index of edges in both graphs
    uniq1_ei = np.array([u1_1, u1_2]) # edge index of edges in graph 1
    uniq2_ei = np.array([u2_1, u2_2]) # edge index of edges in graph 2
    el1 = networkx2ei(graph1) # convert graph1 to edge index for each of analysis
    el2 = networkx2ei(graph2) # convert graph1 to edge index for each of analysis
    g1 = nx.Graph() # create graphs --> we convert back to a networkx with specific features
    b1 = el1[0, :].tolist()
    b2 = el1[1, :].tolist()
    # ws = el1[2, :].tolist()
    for n in range(0, graph1.number_of_nodes()): # add nodes to graph
        g1.add_node(n, color='black')
    if len(b1) > 0:
        for i in range(0, len(b1)):
            w = 1
            if (b1[i], b2[i]) in shared: # denote shared edges with color green; unique edges are denoted with color purple
                col = '#008000' # green
            else:
                col = '#4c0199' # purple
            g1.add_edge(b1[i], b2[i], width=w, color=col)
    edges = g1.edges()
    colors = [g1[u][v]['color'] for u,v in edges]
    weights = [g1[u][v]['width'] for u,v in edges]
    # pos = nx.spring_layout(g1, k=0.2, iterations=200)
    pos = nx.nx_pydot.pydot_layout(g1)
    nx.draw_networkx(g1, pos, edge_color=colors, width=weights, with_labels=False, node_size=5)
    plt.savefig(f'{name}{exp1}vs{exp2}Graph1.png') 
    plt.clf()
    # repeat for graph 2
    g2 = nx.Graph()
    b1 = el2[0, :].tolist()
    b2 = el2[1, :].tolist()
    # ws = el2[2, :].tolist()
    n = []
    c = []
    n = [i for i in range(0, graph2.number_of_nodes())]
    c = ['black' for i in range(0, graph2.number_of_nodes())]
    for n in range(0, graph2.number_of_nodes()):
        g2.add_node(n, color='black')
    if len(b1) > 0:
        for i in range(0, len(b1)):
            w = 1
            if (b1[i], b2[i]) in shared:
                col = '#008000' # green
            else:
                col = '#4c0199' # purple
            g2.add_edge(b1[i], b2[i], width=w, color=col)
    edges = g2.edges()
    colors = [g2[u][v]['color'] for u,v in edges]
    weights = [g2[u][v]['width'] for u,v in edges]
    # pos = nx.spring_layout(g2, k=0.2, iterations=200)
    pos = nx.nx_pydot.pydot_layout(g2)
    nx.draw_networkx(g2, pos, edge_color=colors, width=weights, with_labels=False, node_size=5)
    plt.savefig(f'{name}{exp1}vs{exp2}Graph2.png') 
    plt.clf()
def get_graph(subset, nn):
    '''
        Get graph in networkx given an edge index
    '''
    print(subset[0:5, :], subset.shape)
    g = nx.Graph()
    g.add_nodes_from([i for i in range(0, nn)])
    g.add_edges_from(subset.tolist())
    return g
def get_data(num1, num2, nn):
    '''
        Get both graphs needed for an experiment
    '''
    subset1 = np.load(f'NormLap/cancer_specific/{num1}EdgeIndex.npy', allow_pickle=True) # load 1st edge index
    subset2 = np.load(f'NormLap/cancer_specific/{num2}EdgeIndex.npy', allow_pickle=True) # load 2nd edge index
    g1 = get_graph(subset1, nn) # convert edge index 1 to networkx graph
    g2 = get_graph(subset2, nn) # convert edge index 2 to networkx graph
    return g1, g2
compart_models = ['MaximumEntropy', 'LRA', 'ChungLu', 'Stubmatching', 'Curveball']
compart_models = ['MaximumEntropy', 'ChungLu', 'Stubmatching']
exp_typ_dct = dict()

num_sims = 100
folder1 = 'scratch/real_world/'
weighted = False
return_graphs = False
ty = 'bokeh'
df = []
runs = 1
ct = 0
metrics = ['NPD', 'averagepath', 'clustering', 'diameter', 'euclidean_adjacency', 
        'manhattan_adjacency', 'jaccard_adjacency', 'canberra_adjacency', 'laplacian_spectral', 
        'symmetric_normalized_laplacian_spectral', 'basic_spectral', 'deltacon', 'nlsd']
df1 = []
st = set()
metric = metrics[int(sys.argv[1])]
metric_calc = get_met_calc(metric)
name = 'CancerGeneSpecific'
samples = ['BRCA']
# df = pd.read_csv('NormLap/cancer/denseDataOnlyDownload.tsv', sep='\t')
# sites = df['_primary_site'].unique()
# dataset_nms = ['BRCA']
# for site in sites:
#     if site != 'Brain':
#         curr = df[df['_primary_site'] == site]
#         cancer = curr[curr['_sample_type'] == 'Primary Tumor']
#         healthy = curr[curr['_sample_type'] == 'Normal Tissue']
#         cs = cancer.shape[0]
#         hs = healthy.shape[0]
#         if cs >= 100 and hs >= 100:
#             print(f'{site}: # Cancer -- {cs}, # Healthy -- {hs}')
#             samples.append(site)
# basics = [f'Healthy1GRNBoost2', f'Healthy2GRNBoost2', f'Cancer1GRNBoost2', f'Cancer2GRNBoost2',
#         f'Healthy1GENIE3', f'Healthy2GENIE3', f'Cancer1GENIE3', f'Cancer2GENIE3']
basics = ['Healthy1', 'Healthy2', 'Cancer1', 'Cancer2']
def get_exp_info(data1):
    info1 = data1.split('_')
    k1 = info1[1]
    per1 = info1[2]
    norm1 = info1[3]
    xty1 = info1[4]
    if 'GENIE3' in data1:
        grn1 = 'GENIE3'
    else:
        grn1 = 'GRNBoost2'
    if 'Healthy1' in data1:
        hc1 = 'Healthy1'
    elif 'Healthy2' in data1:
        hc1 = 'Healthy2'
    elif 'Cancer1' in data1:
        hc1 = 'Cancer1'
    else:
        hc1 = 'Cancer2'
    return k1, per1, norm1, grn1, hc1, xty1
edge_tys = ['GRNBoost2', 'GENIE3']
ks = [500]
ks = [300]
ks = [125]
ks = [126]
scale_modes = ['standardization']
exp_types = ['Random', 'FeatSelect']
edge_amts = [0.97, 0.98, 0.99]
print(ks, edge_amts)
for sample in samples:
    for k in ks:
        for edge in edge_amts:
            for norm in scale_modes:
                for edge_ty in edge_tys:
                    for exp_ty in exp_types:
                        to_add = f'{edge_ty}_k{k}_per{edge}_{norm}_{exp_ty}'
                        if norm == 'normalization' and edge_ty == 'GENIE3':
                            continue
                        else:
                            exp_typ_dct[f'{sample}{to_add}'] = []
                            for basic in basics:
                                exp_typ_dct[f'{sample}{to_add}'].append(f'{sample}{basic}{to_add}')
keys = list(exp_typ_dct.keys())
print(keys)
# print(exp_typ_dct)
denom = 0
for key in keys:
    labels = exp_typ_dct[key]
    s = 0
    for i in range(0, len(labels) + 1):
        s += i
    denom += 3 * s
ct = 0
print(f'{denom} experiments')
for key in keys:
    labels = exp_typ_dct[key]
    with open(f"NormLap/cancer_specific/gene2num{key}.pkl", "rb") as f:
        dt = pkl.load(f)
    nn = len(dt.keys())
    for data1 in labels:
        k1, per1, norm1, grn1, hc1, xty1 = get_exp_info(data1)
        for data2 in labels:
            k2, per2, norm2, grn2, hc2, xty2 = get_exp_info(data2)
            g1, g2 = get_data(data1, data2, nn)
            for compart_model in compart_models:
                if (data1, data2, compart_model) not in st:
                    if metric == 'NPD' and compart_model == 'Stubmatching':
                        visualizaton(g1, g2, name, data1, data2)
                    start = time.time()
                    nds = SiGhs(g1, g2, aligned_nodes=True, compart_model=compart_model, 
                        metric_calculation=metric_calc, sim=num_sims, file_name=folder1, ty=ty, 
                        weight1=weighted, weight2=weighted, return_graphs=return_graphs
                    )
                    res = nds.results()
                    end = time.time()
                    p_val = res[0]
                    diff = res[1]
                    nn1 = g1.number_of_nodes()
                    ne1 = g1.number_of_edges()
                    nn2 = g2.number_of_nodes()
                    ne2 = g2.number_of_edges()
                    den1 = nx.density(g1)
                    den2 = nx.density(g2)
                    
                    df1.append([p_val, diff, nn1, nn2, ne1, ne2, end - start, den1, den2, compart_model, metric, data1, data2, key, k1, per1, norm1, grn1, hc1, k2, per2, norm2, grn2, hc2, xty1, xty2])
                    if data1 != data2:
                        df1.append([p_val, diff, nn1, nn2, ne1, ne2, end - start, den1, den2, compart_model, metric, data2, data1, key, k2, per2, norm2, grn2, hc2, k1, per1, norm1, grn1, hc1, xty2, xty1])
                    st.add((data1, data2, compart_model))
                    st.add((data2, data1, compart_model))
                    ct += 1
                    print(f'{ct * 100 / denom}% Done')
cols = ['P-Value', 'Difference', 'Num Nodes 1', 'Num Nodes 2', 'Num Edges 1', 'Num Edges 2', 
        'Runtime (seconds)', 'Density 1', 'Density 2', 'Compartment Model', 'Metric', 'GRN 1',
        'GRN 2', 'Experiment', 'K 1', 'Percentile 1', 'Normalization 1', 'GRN Reconstruction 1',
        'Healthy or Cancerous Dataset 1', 'K 2', 'Percentile 2', 'Normalization 2', 'GRN Reconstruction 2',
        'Healthy or Cancerous Dataset 2', 'Feature Selection 1', 'Feature Selection 2'
        ]
df1 = pd.DataFrame(df1, columns=cols)
df1['Runtime (minutes)'] = df1['Runtime (seconds)'] / 60
df1.to_csv(f'CancerSpecific{metric}Percentile.csv', index=False)

edge_amts = [500, 750, 1000, 1250, 1500, 1750, 2000]
edge_amts = [50, 100, 150, 200, 250, 300, 400, 500, 600, 750]
print(ks, edge_amts)
for sample in samples:
    for k in ks:
        for edge in edge_amts:
            for norm in scale_modes:
                for edge_ty in edge_tys:
                        for exp_type in exp_types:
                            if norm == 'normalization' and edge_ty == 'GENIE3':
                                continue
                            else:
                                to_add = f'{edge_ty}_k{k}_amt{edge}_{norm}_{exp_type}'
                                exp_typ_dct[f'{sample}{to_add}'] = []
                                for basic in basics:
                                    exp_typ_dct[f'{sample}{to_add}'].append(f'{sample}{basic}{to_add}')
keys = list(exp_typ_dct.keys())
print(keys)
# print(exp_typ_dct)
denom = 0
for key in keys:
    labels = exp_typ_dct[key]
    s = 0
    for i in range(0, len(labels) + 1):
        s += i
    denom += 3 * s
ct = 0
print(f'{denom} experiments')
df1 = []
for key in keys:
    labels = exp_typ_dct[key]
    with open(f"NormLap/cancer_specific/gene2num{key}.pkl", "rb") as f:
        dt = pkl.load(f)
    nn = len(dt.keys())
    for data1 in labels:
        k1, per1, norm1, grn1, hc1, xty1 = get_exp_info(data1)
        for data2 in labels:
            k2, per2, norm2, grn2, hc2, xty2 = get_exp_info(data2)
            g1, g2 = get_data(data1, data2, nn)
            for compart_model in compart_models:
                if (data1, data2, compart_model) not in st:
                    if metric == 'NPD' and compart_model == 'Stubmatching':
                        visualizaton(g1, g2, name, data1, data2)
                    start = time.time()
                    nds = SiGhs(g1, g2, aligned_nodes=True, compart_model=compart_model, 
                        metric_calculation=metric_calc, sim=num_sims, file_name=folder1, ty=ty, 
                        weight1=weighted, weight2=weighted, return_graphs=return_graphs
                    )
                    res = nds.results()
                    end = time.time()
                    p_val = res[0]
                    diff = res[1]
                    nn1 = g1.number_of_nodes()
                    ne1 = g1.number_of_edges()
                    nn2 = g2.number_of_nodes()
                    ne2 = g2.number_of_edges()
                    den1 = nx.density(g1)
                    den2 = nx.density(g2)
                    
                    df1.append([p_val, diff, nn1, nn2, ne1, ne2, end - start, den1, den2, compart_model, metric, data1, data2, key, k1, per1, norm1, grn1, hc1, k2, per2, norm2, grn2, hc2, xty1, xty2])
                    if data1 != data2:
                        df1.append([p_val, diff, nn1, nn2, ne1, ne2, end - start, den1, den2, compart_model, metric, data2, data1, key, k2, per2, norm2, grn2, hc2, k1, per1, norm1, grn1, hc1, xty2, xty1])
                    st.add((data1, data2, compart_model))
                    st.add((data2, data1, compart_model))
                    print(df)
                    ct += 1
                    print(f'{ct * 100 / denom}% Done')
cols = ['P-Value', 'Difference', 'Num Nodes 1', 'Num Nodes 2', 'Num Edges 1', 'Num Edges 2', 
        'Runtime (seconds)', 'Density 1', 'Density 2', 'Compartment Model', 'Metric', 'GRN 1',
        'GRN 2', 'Experiment', 'K 1', 'Amt 1', 'Normalization 1', 'GRN Reconstruction 1',
        'Healthy or Cancerous Dataset 1', 'K 2', 'Amt 2', 'Normalization 2', 'GRN Reconstruction 2',
        'Healthy or Cancerous Dataset 2', 'Feature Selection 1', 'Feature Selection 2'
        ]
df1 = pd.DataFrame(df1, columns=cols)
df1['Runtime (minutes)'] = df1['Runtime (seconds)'] / 60
df1.to_csv(f'CancerSpecific{metric}EdgeAmt.csv', index=False)