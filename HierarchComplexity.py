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
import psutil
import tracemalloc
import os
import sys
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
        if (i, j) not in graph.edges():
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
        if (a1, b2) not in graph.edges() and (b1, a2) not in graph.edges:
            graph.remove_edge(a1, a2)
            graph.remove_edge(b1, b2)
            graph.add_edge(a1, b2)
            graph.add_edge(b1, a2)
    return graph
def graph_perturb(g, nums, ty):
    ne = 0
    tne = g.number_of_edges()
    while ne != tne:
        if ty == 'Perturb':
            graph = graph_perturb_perturb(g, nums)
        else:
            graph = graph_perturb_adddrop(g, nums)
        ne = graph.number_of_edges()
    return graph
def get_results(compart_model, metric_calc, runs, pty, metric, n, m, k, man_type, num_sims=10**3, folder1='test_results/', ty='bokeh', err=0.015):
    set_seed(np.random.randint(0, 1000001))
    cpuCount = os.cpu_count()
    df = []
    method = compart_model
    for run in range(1, runs + 1):
        og_graph = synthetic_network_build(n, m, k, man_type)
        ct = og_graph.number_of_edges()
        ct1 = int(ct * 0.25)
        print(ct, ct1)
        weighted = False
        num_edges = og_graph.number_of_edges()
        g1 = og_graph
        new5 = graph_perturb(og_graph.copy(), ct1, pty)
        new10 = graph_perturb(new5.copy(), ct1, pty)
        
        print(g1.number_of_edges(), new5.number_of_edges(), new10.number_of_edges())
        return_graphs = run == 1
        return_graphs = True
        return_graphs = False
        
        g2 = og_graph
        start = time.time()
        tracemalloc.start()
        s = SiGhs(
            g1, g2, aligned_nodes=aligned_node, sim=num_sim, 
            file_name=folder1, ty=ty, weight1=weight, weight2=weight,
            compart_model=method, metric_calculation=metric_calc,
                 )
        res = s.results()
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        end = time.time()
        runtime = end - start
        current *= 0.001
        peak *= 0.001
        print("Memory:", peak, 'KB.')
        print("Runtime: ", runtime, 'seconds')
        df.append([pty, num_sim, n, m, k, man_type, weight, runtime, current, peak, cpuCount, method, metric])
        
        g2 = new5
        start = time.time()
        tracemalloc.start()
        s = SiGhs(
            g1, g2, aligned_nodes=aligned_node, sim=num_sim, 
            file_name=folder1, ty=ty, weight1=weight, weight2=weight,
            compart_model=method, metric_calculation=metric_calc,
                 )
        res = s.results()
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        end = time.time()
        runtime = end - start
        current *= 0.001
        peak *= 0.001
        print("Memory:", peak, 'KB.')
        print("Runtime: ", runtime, 'seconds')
        df.append([pty, num_sim, n, m, k, man_type, weight, runtime, current, peak, cpuCount, method, metric])
        
        g2 = new10
        start = time.time()
        tracemalloc.start()
        s = SiGhs(
            g1, g2, aligned_nodes=aligned_node, sim=num_sim, 
            file_name=folder1, ty=ty, weight1=weight, weight2=weight,
            compart_model=method, metric_calculation=metric_calc,
                 )
        res = s.results()
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        end = time.time()
        runtime = end - start
        current *= 0.001
        peak *= 0.001
        print("Memory:", peak, 'KB.')
        print("Runtime: ", runtime, 'seconds')
        df.append([pty, num_sim, n, m, k, man_type, weight, runtime, current, peak, cpuCount, method, metric])
    return df
num_sims = 100
w = 'Unweighted'
if w == 'Unweighted':
    weight = False
else:
    weight = True
runs = 5
metric = sys.argv[1]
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
# compart_models = ['MaximumEntropy', 'LRA', 'ChengLu', 'Stubmatching', 'Curveball']
def synthetic_network_build(n, m, k, man_type):
    # n = base layer size
    # m = partitions and manager nodes to add
    # k = average degree desired on each layer
    # man_type = way to get managers
    done=False
    while done==False:
        network = nx.random_geometric_graph(n, radius=(k/(n*3.14159))**(1/2))
        if nx.is_connected(network):
            done=True
    for nodes in network:
        network.nodes()[nodes]['level'] = 1
    parts = list(nx.algorithms.community.asyn_fluidc(network,int(m)))
    if man_type == 'rgg':
        managers = nx.random_geometric_graph(len(parts), radius=(k/(m*3.14159))**(1/2))
    elif man_type == 'fc':
        managers = nx.complete_graph(len(parts))
    elif man_type == 'er':
        managers = nx.erdos_renyi_graph(len(parts), k/m)
    elif man_type == 'ba':
        managers=nx.barabasi_albert_graph(len(parts),k/2)
    elif man_type == 'nc':
        managers = nx.empty_graph(len(parts))
    for nodes in managers:
        managers.nodes()[nodes]['level'] = 2
    network = nx.disjoint_union(network,managers)
    index = 0
    for nodes in network:
        if(network.nodes()[nodes]['level'] == 2): 
            index = nodes
            break
    for group in parts:
        current = list(group)
        for nodes in current:
            network.add_edge(nodes, index)
        index += 1
    return network 
compart_models = ['MaximumEntropy', 'ChengLu', 'Stubmatching']
runs = 5
df_lst = []
# num_nodes = [100, 400, 1200]
tys = ['Perturb', 'Add-Drop']
# ns = [100, 400]
ns = [int(sys.argv[2])]
ms = [5, 10]
ks = [20]
# man_types = ['rgg', 'fc', 'er', 'ba', 'nc']
man_types = ['rgg', 'fc', 'er', 'ba']
man_types = ['rgg']
# n = base layer size
# m = partitions and manager nodes to add
# k = average degree desired on each layer
# man_type = way to get managers
aligned_node = True
num_sim = 100
for pty in tys:
    for n in ns:
        for m in ms:
            for k in ks:
                for man_type in man_types:
                    for compart_model in compart_models:
                        print(compart_model, metric_calc)
                        res = get_results(compart_model, metric_calc, runs, pty, metric, n, m, k, man_type, num_sims=num_sims, folder1=f'Complexity/', ty='bokeh', err=1e-7)
                        df = pd.DataFrame(res, columns=['Test Type', 'Num Sims', 'N', 'M', 'K', 'Man Type', 'Weighted?', 
                                                        'Runtime', 'Current', 'Peak', 'cpuCount', 'Method', 'Metric'
                                                       ])
                        print(df)
                        df['Method'] = compart_model
                        df['Metric'] = metric
                        # df['Num Node Generation'] = num_node
                        df['Perturbation Methods to Get Hypotheses'] = pty
                        df['Base Layer Size'] = n
                        df['Manager Nodes Added'] = m
                        df['Average Degrees Desired on Each Layer'] = k
                        df['Manager Method'] = man_type
                        df_lst.append(df)
df = pd.concat(df_lst, axis=0)
df['Runtime (minutes)'] = df['Runtime (s)'] / 60
df.to_csv(f'Results/Complexity/ExperimentalComplexity{metric}{sys.argv[3]}.csv')
df.head()