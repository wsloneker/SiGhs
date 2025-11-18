import networkx as nx
import numpy as np
import pandas as pd
from SiGhS import SiGhs
import seaborn as sns
import time
import psutil
import tracemalloc
import os
import sys
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

def get_graph(weighted, n_nodes, p_edge, err=1e-3):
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
# n_nodes = [25, 50]
# p_edges = [0.1, 0.2]
n_nodes = [int(sys.argv[1])]
p_edges = [float(sys.argv[2])]
weights = [False, True]
aligned_nodes = [True, False]
runs = 5
folder1 = 'Complexity/'
ty = 'bokeh'
cpuCount = os.cpu_count()
print(cpuCount)
num_sims = [100]
num_exp = len(n_nodes) * len(p_edges) * len(weights) * len(aligned_nodes) * runs * len(num_sims)
print(num_exp)

ct = 1
for n_node in n_nodes:
    for p_edge in p_edges:
        for weight in weights:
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
                    for run in range(1, runs + 1):
                        start = time.time()
                        tracemalloc.start()
                        s = SiGhs(g1, g2, aligned_nodes=aligned_node, sim=num_sim, 
                                                              file_name=folder1, ty=ty, 
                                                              weight1=weight, weight2=weight)
                        res = s.results()
                        current, peak = tracemalloc.get_traced_memory()
                        tracemalloc.stop()
                        end = time.time()
                        runtime = end - start
                        current *= 0.001
                        peak *= 0.001
                        print("Memory:", peak, 'KB.')
                        print("Runtime: ", runtime, 'seconds')
                        lst.append([ty, num_sim, n_node, p_edge, weight, runtime, current, peak, nn1, nn2, ne1, ne2, nd1, nd2, cpuCount])
                        print(f'{100 * ct / num_exp}% of Experiments Complete')
                        ct += 1
cols = ['Visualization Type', 'Num Sim', 'Number of Initial Nodes', 'Approximate Initial Density', 
     'Weighted?', 'Runtime (s)', 'Current Memory (KB)', 'Peak Memory (KB)', '# Nodes 1', '# Nodes 2', '# Edges 1', '# Edges 2', 
      '# Density 1', '# Density 2', 'CPU Count']
df = pd.DataFrame(lst, columns=cols)
df['Runtime (minutes)'] = df['Runtime (s)'] / 60
df.to_csv(f'Results/Complexity/ExperimentalComplexity{sys.argv[3]}.csv')
df.head()