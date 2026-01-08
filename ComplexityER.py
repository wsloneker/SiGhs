import networkx as nx
import numpy as np
import pandas as pd
from SiGhS import SiGhs
from SiGhS.stat_functions import draw_bootstrap_sample, snlaplacian_spectral_difference, laplacian_spectral_difference, basic_spectral_difference, canberra_adjacency_difference, jaccard_adjacency_difference, manhattan_adjacency_difference, averagepath_difference, clustering_difference, deltacon_difference, nlsd_difference, network_portrait_divergence, diameter_difference, euclidean_adjacency_difference
import seaborn as sns
import time
import psutil
import tracemalloc
import os
import sys
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

def get_graph(weighted, n_nodes, p_edge, err=1e-7):
    og_graph = nx.erdos_renyi_graph(n_nodes, p_edge)
    while nx.density(og_graph) >= p_edge + err or nx.density(og_graph) < p_edge - err:
        og_graph = nx.erdos_renyi_graph(n_nodes, p_edge)
    l1 = []
    l2 = []
    idx = []
    ct = 0
    if weighted:
        wts = []
        mx_wt = 0
        mx_wt_idx = set()
    mu = 0
    sigma = 1
    for (u, v) in og_graph.edges():
        if weighted:
            weight = mu + np.abs(np.random.normal(0, sigma))
            while weight == 0:
                weight = mu + np.abs(np.random.normal(0, sigma))
            og_graph[u][v]["weight"] = weight
            wts.append(weight)
            if weight > mx_wt:
                mx_wt_idx = ct
                mx_wt = weight
    return og_graph

lst = []
n_nodes = [100, 200, 300]
p_edge = float(sys.argv[1])
metric = sys.argv[2]
weight = False
aligned_nodes = [True]
methods = []
runs = 10
folder1 = 'Complexity/'
ty = 'sns'
cpuCount = os.cpu_count()
print(cpuCount)
num_sims = [100]
methods = ['MaximumEntropy', 'LRA', 'ChengLu', 'Stubmatching', 'Curveball']
num_exp = len(n_nodes) * 1 * 1 * len(aligned_nodes) * len(methods) * runs * len(num_sims)
print(num_exp)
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
ct = 1
for n_node in n_nodes:
    g1 = get_graph(weight, n_node, p_edge)
    g2 = get_graph(weight, n_node, p_edge)
    nn1 = g1.number_of_nodes()
    nn2 = g2.number_of_nodes()
    ne1 = g1.number_of_edges()
    ne2 = g2.number_of_edges()
    nd1 = nx.density(g1)
    nd2 = nx.density(g2)
    for num_sim in num_sims:
        for aligned_node in aligned_nodes:
            for method in methods:
                for run in range(1, runs + 1):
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
                    lst.append([ty, num_sim, n_node, p_edge, weight, runtime, current, peak, nn1, nn2, ne1, ne2, nd1, nd2, cpuCount, method, metric])
                    print(f'{100 * ct / num_exp}% of Experiments Complete')
                    ct += 1
cols = ['Visualization Type', 'Num Sim', 'Number of Initial Nodes', 'Approximate Initial Density', 
     'Weighted?', 'Runtime (s)', 'Current Memory (KB)', 'Peak Memory (KB)', '# Nodes 1', '# Nodes 2', '# Edges 1', '# Edges 2', 
      '# Density 1', '# Density 2', 'CPU Count', 'Method', 'Metric']
df = pd.DataFrame(lst, columns=cols)
df['Runtime (minutes)'] = df['Runtime (s)'] / 60
df.to_csv(f'Results/Complexity/ExperimentalComplexity{metric}{sys.argv[3]}.csv')
df.head()