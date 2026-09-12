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
import optuna
# geckodriver_autoinstaller.install()
from SiGhS.stat_functions import draw_bootstrap_sample, snlaplacian_spectral_difference, laplacian_spectral_difference, basic_spectral_difference, canberra_adjacency_difference, jaccard_adjacency_difference, manhattan_adjacency_difference, averagepath_difference, clustering_difference, deltacon_difference, nlsd_difference, network_portrait_divergence, diameter_difference, euclidean_adjacency_difference
from collections import Counter
import igraph as ig
from math import sqrt
import netlsd
import networkx as nx
import numba
from numpy import concatenate, square, trace, amax
import numpy as np
import random
from scipy.sparse import csc_matrix, identity, diags
from scipy.stats import entropy
import warnings
warnings.filterwarnings('ignore')
warnings.simplefilter('ignore')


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
    print(f"Random seed set as {seed}")
    
def get_ei(graph):
    l1 = []
    l2 = []
    s = set()
    for (u, v) in graph.edges():
        if (u, v) not in s:
            l1.append(u)
            l2.append(v)
            s.add((u, v))
            if graph.is_directed():
                s.add((v, u))
    return np.array([l1, l2])
def graph_perturb_adddrop(g, nums):
    graph = g.copy()
    for i in range(0, nums):
        s = get_ei(graph)
        lst = [i for i in range(0, s.shape[1])]
        idx = random.sample(lst, 1)[0]
        a = s[0, idx]
        b = s[1, idx]
        graph.remove_edge(a, b)
    lst = [i for i in range(0, g.number_of_nodes())]
    while graph.number_of_edges() < g.number_of_edges():
        idx = random.sample(lst, 2)
        i = idx[0]
        j = idx[1]
        if (i, j) not in graph.edges() and i != j:
            graph.add_edge(i, j)
    return graph
def graph_perturb_perturb(g, nums):
    graph = g.copy()
    for i in range(0, nums):
        s = get_ei(graph)
        lst = [i for i in range(0, s.shape[1])]
        idx = random.sample(lst, 2)
        a1 = s[0, idx[0]]
        a2 = s[1, idx[0]]
        b1 = s[0, idx[1]]
        b2 = s[1, idx[1]]
        if (a1, b2) not in graph.edges() and (b1, a2) not in graph.edges and a1 != b2 and b1 != a2:
            graph.remove_edge(a1, a2)
            graph.remove_edge(b1, b2)
            graph.add_edge(a1, b2)
            graph.add_edge(b1, a2)
    return graph
def graph_drop(g, nums):
    graph = g.copy()
    for i in range(0, nums):
        s = get_ei(graph)
        lst = [i for i in range(0, s.shape[1])]
        idx = random.sample(lst, 1)[0]
        a = s[0, idx]
        b = s[1, idx]
        graph.remove_edge(a, b)
    return graph
def graph_perturb(g, nums, ty):
    ne = 0
    tne = g.number_of_edges()
    if ty in ['Perturb', 'Add-Drop']:
        while ne != tne:
            if ty == 'Perturb':
                graph = graph_perturb_perturb(g, nums)
            elif ty == 'Add-Drop':
                graph = graph_perturb_adddrop(g, nums)
            else:
                graph = g
            ne = graph.number_of_edges()
    else:
        graph = graph_drop(g, nums)
    return graph
def get_results(compart_model, metric_calc, runs, n, p, pty, metric, num_sims=10**3, folder1='test_results/', ty='bokeh', err=0.015):
    set_seed(np.random.randint(0, 1000001))
    for run in range(1, runs + 1):
        g1 = nx.erdos_renyi_graph(n, p)
        while nx.density(g1) > p + err or nx.density(g1) < p - err: 
            g1 = nx.erdos_renyi_graph(n, p)
        og_graph = g1
        df = []
        ct = og_graph.number_of_edges()
        ct1 = int(ct * 0.25)
        print(ct1)
        weighted = False
        num_edges = og_graph.number_of_edges()
        g1 = og_graph
        new5 = graph_perturb(og_graph.copy(), ct1, pty)
        new10 = graph_perturb(new5.copy(), ct1, pty)
        print(g1.number_of_edges(), new5.number_of_edges(), new10.number_of_edges())
        return_graphs = run == 1
        return_graphs = True
        return_graphs = False
        
        if run == 1 and metric == 'NPD' and compart_model == 'ChungLu':
            nx.draw(og_graph, node_size=2.5)
            plt.savefig(f'OG_Graph_ER{num_node}{p}{pty}{metric}.png') 
            plt.clf()
            nx.draw(new5, node_size=2.5)
            plt.savefig(f'Drop0.25_Graph_ER{num_node}{p}{pty}{metric}.png') 
            plt.clf()
            nx.draw(new10, node_size=2.5)
            plt.savefig(f'Drop0.5_Graph_ER{num_node}{p}{pty}{metric}.png') 
            plt.clf()
        fn = f'DiffFeatIdenticalGraphRun{run}'
        g2 = og_graph
        start = time.time()
        nds = SiGhs(g1, g2, aligned_nodes=False, compart_model=compart_model, metric_calculation=metric_calc, sim=num_sims, file_name=folder1 + '_' + fn, ty=ty, weight1=weighted, weight2=weighted, return_graphs=return_graphs)
        print(nds.compart_model)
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
        df.append([p_val, diff, fn, nn1, ne1, nn2, ne2, end - start, den1, den2])
        
        
        fn = f'25PerturbedRun{run}'
        g2 = new5
        start = time.time()
        nds = SiGhs(g1, g2, aligned_nodes=False, compart_model=compart_model, metric_calculation=metric_calc, sim=num_sims, file_name=folder1 + '_' + fn, ty=ty, weight1=weighted, weight2=weighted, return_graphs=return_graphs)
        print(nds.compart_model)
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
        df.append([p_val, diff, fn, nn1, ne1, nn2, ne2, end - start, den1, den2])
        
        
        fn = f'50PerturbedRun{run}'
        g2 = new10
        start = time.time()
        nds = SiGhs(g1, g2, aligned_nodes=False, compart_model=compart_model, metric_calculation=metric_calc, sim=num_sims, file_name=folder1 + '_' + fn, ty=ty, weight1=weighted, weight2=weighted, return_graphs=return_graphs)
        print(nds.compart_model)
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
        df.append([p_val, diff, fn, nn1, ne1, nn2, ne2, end - start, den1, den2])
        
    return df
num_sims = 100
w = 'Unweighted'
if w == 'Unweighted':
    weight = False
else:
    weight = True
runs = 50
metrics = ['NPD', 'averagepath', 'clustering', 'diameter', 'euclidean_adjacency', 
            'manhattan_adjacency', 'jaccard_adjacency', 'canberra_adjacency', 
            'laplacian_spectral', 'symmetric_normalized_laplacian_spectral', 
            'basic_spectral', 'deltacon', 'nlsd']
def get_metric(metric):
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
pos = int(sys.argv[1])
metrics = [metrics[pos]]
compart_models = ['MaximumEntropy', 'LRA', 'ChungLu', 'Stubmatching', 'Curveball']
runs = 50
df_lst = []
num_nodes = [100, 200, 300]
ps = [0.1, 0.2, 0.3]
tys = ['Drop']
for metric in metrics:
    metric_calc = get_metric(metric)
    for num_node in num_nodes:
        for p in ps:
            for pty in tys:
                for compart_model in compart_models:
                    print(compart_model, metric_calc)
                    res = get_results(compart_model, metric_calc, runs, num_node, p, pty, metric, 
                                    num_sims=num_sims, folder1=f'scratch/Aim2/ER{num_node}{p}', ty='bokeh', err=1e-7)
                    df = pd.DataFrame(res, columns=['P-Value', 'Difference', 'Test Type', 'G1 Num Nodes', 'G1 Num Edges', 'G2 Num Nodes', 'G2 Num Edges', 'Runtime (seconds)', 'Density OG', 'Density New'])
                    print(df)
                    df['Method'] = compart_model
                    df['Metric'] = metric
                    df['Num Node Generation'] = num_node
                    df['P Gen'] = p
                    df['Perturbation Methods to Get Hypotheses'] = pty
                    df_lst.append(df)
    df = pd.concat(df_lst, axis=0)
    df['Runtime (minutes)'] = df['Runtime (seconds)'] / 60
    df['Metric + Method'] = df['Metric'] + ' + ' + df['Method']
    df.to_csv(f'SimulationResults_{metric}_ER.csv', index=False)