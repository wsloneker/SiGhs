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
def vis1(g, g2, exp1, exp2, name, exp):
    colors = []
    for edge in g.edges():
        if edge in g2.edges():
            colors.append('#008000') # green
        else:
            colors.append('#4c0199') # purple
    df = pd.DataFrame(index=g.nodes(), columns=g.nodes())
    for row, data in nx.shortest_path_length(g):
        for col, dist in data.items():
            df.loc[row,col] = dist
    df = df.fillna(df.max().max())
    pos = nx.kamada_kawai_layout(g, dist=df.to_dict())
    nx.draw_networkx(g, pos, edge_color=colors, with_labels=False, node_size=5)
    plt.savefig(f'{name}{exp1}vs{exp2}Graph_{exp}.png') 
    plt.clf()
def visualization(g1, g2, name, exp1, exp2):
    vis1(g1, g2, exp1, exp2, name, 'G1')
    vis1(g2, g1, exp1, exp2, name, 'G2')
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
    subset1 = np.load(f'NormLap/archs4_exp/{num1}EdgeIndex.npy', allow_pickle=True) # load 1st edge index
    subset2 = np.load(f'NormLap/archs4_exp/{num2}EdgeIndex.npy', allow_pickle=True) # load 2nd edge index
    g1 = get_graph(subset1, nn) # convert edge index 1 to networkx graph
    g2 = get_graph(subset2, nn) # convert edge index 2 to networkx graph
    return g1, g2
compart_models = ['MaximumEntropy', 'LRA', 'ChungLu', 'Stubmatching', 'Curveball']
compart_models = ['MaximumEntropy', 'ChungLu', 'Stubmatching']
exp_typ_dct = dict()

folder1 = ''
weighted = False
return_graphs = False
# if int(sys.argv[1]) == 0:
#     return_graphs = True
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
ct = 0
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
    print(per, ct, ne1, ne2)
    return per
num_sims = 100
denom = 0

name = 'arches4'
mypath = 'NormLap/archs4_exp/'
files = [f for f in listdir(mypath) if isfile(join(mypath, f))]
names = [f.split('.')[0] for f in files]
labels = []
species = ['human', 'mouse']
selections = ['top', 'random']
denom = 0
def get_info(data1):
    if 'Feat1human' in data1:
        res = 'Feat1human'
    elif 'Feat2human' in data1:
        res = 'Feat2human'
    elif 'Feat1mouse' in data1:
        res = 'Feat1mouse'
    elif 'Feat2mouse' in data1:
        res = 'Feat2mouse'
    else:
        res = ''
    return res
    
k = 150
edge_handle = 'amt'
edge_amt = 825
standard = 'normalization'
graph_ty = 'WGCNA'
for selection in selections:
    with open(f'NormLap/archs4_exp/gene2num{graph_ty}_k{k}_{edge_handle}{edge_amt}_{selection}_{standard}.pkl', "rb") as f:
        dt = pkl.load(f)
    nn = len(list(dt.keys()))
    labels = []
    for spec in species:
        labels.append(f'Feat1{spec}{graph_ty}_k{k}_{edge_handle}{edge_amt}_{selection}_{standard}')
        labels.append(f'Feat2{spec}{graph_ty}_k{k}_{edge_handle}{edge_amt}_{selection}_{standard}')
    for data1 in labels:
        for data2 in labels:
            g1, g2 = get_data(data1, data2, nn)
            res1 = get_info(data1)
            res2 = get_info(data2)
            sh = shared_edges(g1, g2)
            for compart_model in compart_models:
                if (data1, data2, compart_model) not in st:
                    if metric == 'NPD' and compart_model == 'Stubmatching':
                        visualization(g1, g2, name, data1, data2)
                    start = time.time()
                    nds = SiGhs(g1, g2, aligned_nodes=True, compart_model=compart_model, 
                        metric_calculation=metric_calc, sim=num_sims, file_name=f'{name}{data1}vs{data2}{compart_model}', ty=ty, 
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
                    df1.append([p_val, diff, nn1, nn2, ne1, ne2, end - start, sh, den1, den2, compart_model, metric, data1, data2, graph_ty, selection, res1, res2])
                    if data1 != data2:
                        df1.append([p_val, diff, nn2, nn1, ne2, ne1, end - start, sh, den2, den1, compart_model, metric, data2, data1, graph_ty, selection, res2, res1])
                    st.add((data1, data2, compart_model))
                    st.add((data2, data1, compart_model))
    
                    
                
k = 1300
edge_handle = 'amt'
edge_amt = 1875
standard = 'standardization'
graph_ty = 'WGCNA'
for selection in selections:
    with open(f'NormLap/archs4_exp/gene2num{graph_ty}_k{k}_{edge_handle}{edge_amt}_{selection}_{standard}.pkl', "rb") as f:
        dt = pkl.load(f)
    nn = len(list(dt.keys()))
    labels = []
    for spec in species:
        labels.append(f'Feat1{spec}{graph_ty}_k{k}_{edge_handle}{edge_amt}_{selection}_{standard}')
        labels.append(f'Feat2{spec}{graph_ty}_k{k}_{edge_handle}{edge_amt}_{selection}_{standard}')
    for data1 in labels:
        for data2 in labels:
            g1, g2 = get_data(data1, data2, nn)
            res1 = get_info(data1)
            res2 = get_info(data2)
            sh = shared_edges(g1, g2)
            for compart_model in compart_models:
                if (data1, data2, compart_model) not in st:
                    if metric == 'NPD' and compart_model == 'Stubmatching':
                        visualization(g1, g2, name, data1, data2)
                    start = time.time()
                    nds = SiGhs(g1, g2, aligned_nodes=True, compart_model=compart_model, 
                        metric_calculation=metric_calc, sim=num_sims, file_name=f'{name}{data1}vs{data2}{compart_model}', ty=ty, 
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
                    df1.append([p_val, diff, nn1, nn2, ne1, ne2, end - start, sh, den1, den2, compart_model, metric, data1, data2, graph_ty, selection, res1, res2])
                    if data1 != data2:
                        df1.append([p_val, diff, nn2, nn1, ne2, ne1, end - start, sh, den2, den1, compart_model, metric, data2, data1, graph_ty, selection, res2, res1])
                    st.add((data1, data2, compart_model))
                    st.add((data2, data1, compart_model))
                    
                
cols = ['P-Value', 'Difference', 'Num Nodes 1', 'Num Nodes 2', 'Num Edges 1', 'Num Edges 2', 
        'Runtime (seconds)', 'Shared Edges %', 'Density 1', 'Density 2', 'Compartment Model', 
        'Metric', 'Data1', 'Data2', 'GRN Reconstruction', 'Gene Selection', 'Data 1 Category', 'Data 2 Category']
df1 = pd.DataFrame(df1, columns=cols)
df1['Runtime (minutes)'] = df1['Runtime (seconds)'] / 60
df1.to_csv(f'archs4{metric}.csv', index=False)
