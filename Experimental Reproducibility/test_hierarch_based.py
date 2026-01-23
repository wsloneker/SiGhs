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
def get_hierarchical(n, c):
    g = ig.Graph.Tree(n=n, children=c)
    G = g.to_networkx()
    return G
def get_results(compart_model, metric_calc, runs, pty, metric, n, child, num_sims=10**3, folder1='test_results/', ty='bokeh', err=0.015):
    set_seed(np.random.randint(0, 1000001))
    df = []
    for run in range(1, runs + 1):
        og_graph = get_hierarchical(n, child)
        ct = og_graph.number_of_edges()
        # ct1 = int(ct * .05)
        ct1 = int(ct * 0.25)
        print(ct, ct1)
        weighted = False
        num_edges = og_graph.number_of_edges()
        g1 = og_graph
        # new1 = graph_perturb(og_graph.copy(), ct1, pty) # .05
        # new2 = graph_perturb(new1.copy(), ct1, pty) # 0.1
        # new3 = graph_perturb(new2.copy(), ct1, pty) # 0.15
        # new4 = graph_perturb(new3.copy(), ct1, pty) # 0.2
        # new5 = graph_perturb(new4.copy(), ct1, pty) # 0.25
        new5 = graph_perturb(og_graph.copy(), ct1, pty)
        # new6 = graph_perturb(new5.copy(), ct1, pty) # 0.3
        # new7 = graph_perturb(new6.copy(), ct1, pty) # 0.35
        # new8 = graph_perturb(new7.copy(), ct1, pty) # 0.4
        # new9 = graph_perturb(new8.copy(), ct1, pty) # 0.45
        # new10 = graph_perturb(new9.copy(), ct1, pty) # 0.5
        new10 = graph_perturb(new5.copy(), ct1, pty)
        
        # print(g1.number_of_edges(), new1.number_of_edges(), new2.number_of_edges(), new3.number_of_edges(), new4.number_of_edges(), new5.number_of_edges(), new6.number_of_edges(), new7.number_of_edges(), new8.number_of_edges(), new9.number_of_edges(), new10.number_of_edges())
        print(g1.number_of_edges(), new5.number_of_edges(), new10.number_of_edges())
        return_graphs = run == 1
        return_graphs = True
        return_graphs = False
        
        if run == 1 and sys.argv[1] == 'NPD' and compart_model == 'ChengLu':
            nx.draw(og_graph, node_size=2.5)
            plt.savefig(f'OG_Graph_BioPerturb_Hierarchical{n}_{m}_{k}_{pty}_{man_type}_{metric}.png') 
            plt.clf()
            # nx.draw(new1, node_size=2.5)
            # plt.savefig(f'Drop0.05_Graph_BioPerturb_Hierarchical{n}_{m}_{k}_{pty}{metric}.png') 
            # plt.clf()
            # nx.draw(new2, node_size=2.5)
            # plt.savefig(f'Drop0.1_Graph_BioPerturb_Hierarchical{n}_{m}_{k}_{pty}{metric}.png') 
            # plt.clf()
            # nx.draw(new3, node_size=2.5)
            # plt.savefig(f'Drop0.15_Graph_BioPerturb_Hierarchical{n}_{m}_{k}_{pty}{metric}.png') 
            # plt.clf()
            # nx.draw(new4, node_size=2.5)
            # plt.savefig(f'Drop0.2_Graph_BioPerturb_Hierarchical{n}_{m}_{k}_{pty}{metric}.png') 
            # plt.clf()
            nx.draw(new5, node_size=2.5)
            plt.savefig(f'Drop0.25_Graph_BioPerturb_Hierarchical{n}_{m}_{k}_{pty}_{man_type}_{metric}.png') 
            plt.clf()
            # nx.draw(new6, node_size=2.5)
            # plt.savefig(f'Drop0.3_Graph_BioPerturb_Hierarchical{n}_{m}_{k}_{pty}{metric}.png') 
            # plt.clf()
            # nx.draw(new7, node_size=2.5)
            # plt.savefig(f'Drop0.35_Graph_BioPerturb_Hierarchical{n}_{m}_{k}_{pty}{metric}.png') 
            # plt.clf()
            # nx.draw(new8, node_size=2.5)
            # plt.savefig(f'Drop0.4_Graph_BioPerturb_Hierarchical{n}_{m}_{k}_{pty}{metric}.png') 
            # plt.clf()
            # nx.draw(new9, node_size=2.5)
            # plt.savefig(f'Drop0.45_Graph_BioPerturb_Hierarchical{n}_{m}_{k}_{pty}{metric}.png') 
            # plt.clf()
            nx.draw(new10, node_size=2.5)
            plt.savefig(f'Drop0.5_Graph_BioPerturb_Hierarchical{n}_{m}_{k}_{pty}_{man_type}_{metric}.png') 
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
        
        # fn = f'5PerturbedRun{run}'
        # g2 = new1
        # start = time.time()
        # nds = SiGhs(g1, g2, aligned_nodes=False, compart_model=compart_model, metric_calculation=metric_calc, sim=num_sims, file_name=folder1 + '_' + fn, ty=ty, weight1=weighted, weight2=weighted, return_graphs=return_graphs)
        # print(nds.compart_model)
        # res = nds.results()
        # end = time.time()
        # p_val = res[0]
        # diff = res[1]
        # nn1 = g1.number_of_nodes()
        # ne1 = g1.number_of_edges()
        # nn2 = g2.number_of_nodes()
        # ne2 = g2.number_of_edges()
        # den1 = nx.density(g1)
        # den2 = nx.density(g2)
        # df.append([p_val, diff, fn, nn1, ne1, nn2, ne2, end - start, den1, den2])
        
        # fn = f'10PerturbedRun{run}'
        # g2 = new2
        # start = time.time()
        # nds = SiGhs(g1, g2, aligned_nodes=False, compart_model=compart_model, metric_calculation=metric_calc, sim=num_sims, file_name=folder1 + '_' + fn, ty=ty, weight1=weighted, weight2=weighted, return_graphs=return_graphs)
        # print(nds.compart_model)
        # res = nds.results()
        # end = time.time()
        # p_val = res[0]
        # diff = res[1]
        # nn1 = g1.number_of_nodes()
        # ne1 = g1.number_of_edges()
        # nn2 = g2.number_of_nodes()
        # ne2 = g2.number_of_edges()
        # den1 = nx.density(g1)
        # den2 = nx.density(g2)
        # df.append([p_val, diff, fn, nn1, ne1, nn2, ne2, end - start, den1, den2])
        
        # fn = f'15PerturbedRun{run}'
        # g2 = new3
        # start = time.time()
        # nds = SiGhs(g1, g2, aligned_nodes=False, compart_model=compart_model, metric_calculation=metric_calc, sim=num_sims, file_name=folder1 + '_' + fn, ty=ty, weight1=weighted, weight2=weighted, return_graphs=return_graphs)
        # print(nds.compart_model)
        # res = nds.results()
        # end = time.time()
        # p_val = res[0]
        # diff = res[1]
        # nn1 = g1.number_of_nodes()
        # ne1 = g1.number_of_edges()
        # nn2 = g2.number_of_nodes()
        # ne2 = g2.number_of_edges()
        # den1 = nx.density(g1)
        # den2 = nx.density(g2)
        # df.append([p_val, diff, fn, nn1, ne1, nn2, ne2, end - start, den1, den2])
        
        # fn = f'20PerturbedRun{run}'
        # g2 = new4
        # start = time.time()
        # nds = SiGhs(g1, g2, aligned_nodes=False, compart_model=compart_model, metric_calculation=metric_calc, sim=num_sims, file_name=folder1 + '_' + fn, ty=ty, weight1=weighted, weight2=weighted, return_graphs=return_graphs)
        # print(nds.compart_model)
        # res = nds.results()
        # end = time.time()
        # p_val = res[0]
        # diff = res[1]
        # nn1 = g1.number_of_nodes()
        # ne1 = g1.number_of_edges()
        # nn2 = g2.number_of_nodes()
        # ne2 = g2.number_of_edges()
        # den1 = nx.density(g1)
        # den2 = nx.density(g2)
        # df.append([p_val, diff, fn, nn1, ne1, nn2, ne2, end - start, den1, den2])
        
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
        
        # fn = f'30PerturbedRun{run}'
        # g2 = new6
        # start = time.time()
        # nds = SiGhs(g1, g2, aligned_nodes=False, compart_model=compart_model, metric_calculation=metric_calc, sim=num_sims, file_name=folder1 + '_' + fn, ty=ty, weight1=weighted, weight2=weighted, return_graphs=return_graphs)
        # print(nds.compart_model)
        # res = nds.results()
        # end = time.time()
        # p_val = res[0]
        # diff = res[1]
        # nn1 = g1.number_of_nodes()
        # ne1 = g1.number_of_edges()
        # nn2 = g2.number_of_nodes()
        # ne2 = g2.number_of_edges()
        # den1 = nx.density(g1)
        # den2 = nx.density(g2)
        # df.append([p_val, diff, fn, nn1, ne1, nn2, ne2, end - start, den1, den2])
        
        # fn = f'35PerturbedRun{run}'
        # g2 = new7
        # start = time.time()
        # nds = SiGhs(g1, g2, aligned_nodes=False, compart_model=compart_model, metric_calculation=metric_calc, sim=num_sims, file_name=folder1 + '_' + fn, ty=ty, weight1=weighted, weight2=weighted, return_graphs=return_graphs)
        # print(nds.compart_model)
        # res = nds.results()
        # end = time.time()
        # p_val = res[0]
        # diff = res[1]
        # nn1 = g1.number_of_nodes()
        # ne1 = g1.number_of_edges()
        # nn2 = g2.number_of_nodes()
        # ne2 = g2.number_of_edges()
        # den1 = nx.density(g1)
        # den2 = nx.density(g2)
        # df.append([p_val, diff, fn, nn1, ne1, nn2, ne2, end - start, den1, den2])
        
        # fn = f'40PerturbedRun{run}'
        # g2 = new8
        # start = time.time()
        # nds = SiGhs(g1, g2, aligned_nodes=False, compart_model=compart_model, metric_calculation=metric_calc, sim=num_sims, file_name=folder1 + '_' + fn, ty=ty, weight1=weighted, weight2=weighted, return_graphs=return_graphs)
        # print(nds.compart_model)
        # res = nds.results()
        # end = time.time()
        # p_val = res[0]
        # diff = res[1]
        # nn1 = g1.number_of_nodes()
        # ne1 = g1.number_of_edges()
        # nn2 = g2.number_of_nodes()
        # ne2 = g2.number_of_edges()
        # den1 = nx.density(g1)
        # den2 = nx.density(g2)
        # df.append([p_val, diff, fn, nn1, ne1, nn2, ne2, end - start, den1, den2])
        
        # fn = f'45PerturbedRun{run}'
        # g2 = new9
        # start = time.time()
        # nds = SiGhs(g1, g2, aligned_nodes=False, compart_model=compart_model, metric_calculation=metric_calc, sim=num_sims, file_name=folder1 + '_' + fn, ty=ty, weight1=weighted, weight2=weighted, return_graphs=return_graphs)
        # print(nds.compart_model)
        # res = nds.results()
        # end = time.time()
        # p_val = res[0]
        # diff = res[1]
        # nn1 = g1.number_of_nodes()
        # ne1 = g1.number_of_edges()
        # nn2 = g2.number_of_nodes()
        # ne2 = g2.number_of_edges()
        # den1 = nx.density(g1)
        # den2 = nx.density(g2)
        # df.append([p_val, diff, fn, nn1, ne1, nn2, ne2, end - start, den1, den2])
        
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
# def synthetic_network_build(n, m, k, man_type):
#     # n = base layer size
#     # m = partitions and manager nodes to add
#     # k = average degree desired on each layer
#     # man_type = way to get managers
#     done=False
#     while done==False:
#         network = nx.random_geometric_graph(n, radius=(k/(n*3.14159))**(1/2))
#         if nx.is_connected(network):
#             done=True
#     for nodes in network:
#         network.nodes()[nodes]['level'] = 1
#     parts = list(nx.algorithms.community.asyn_fluidc(network,int(m)))
#     if man_type == 'rgg':
#         managers = nx.random_geometric_graph(len(parts), radius=(k/(m*3.14159))**(1/2))
#     elif man_type == 'fc':
#         managers = nx.complete_graph(len(parts))
#     elif man_type == 'er':
#         managers = nx.erdos_renyi_graph(len(parts), k/m)
#     elif man_type == 'ba':
#         managers=nx.barabasi_albert_graph(len(parts),k/2)
#     elif man_type == 'nc':
#         managers = nx.empty_graph(len(parts))
#     for nodes in managers:
#         managers.nodes()[nodes]['level'] = 2
#     network = nx.disjoint_union(network,managers)
#     index = 0
#     for nodes in network:
#         if(network.nodes()[nodes]['level'] == 2): 
#             index = nodes
#             break
#     for group in parts:
#         current = list(group)
#         for nodes in current:
#             network.add_edge(nodes, index)
#         index += 1
#     return network 
compart_models = ['MaximumEntropy', 'ChengLu', 'Stubmatching']
runs = 50
df_lst = []
# num_nodes = [100, 400, 1200]
tys = ['Perturb', 'Add-Drop']
ns = [100, 400, 1200]
kids = [3, 5, 10]
for pty in tys:
    for n in ns:
        for child in kids:
            for compart_model in compart_models:
                print(compart_model, metric_calc)
                res = get_results(compart_model, metric_calc, runs, pty, metric, n, child, num_sims=num_sims, folder1=f'scratch/Aim2/Hierarch', ty='bokeh', err=1e-7)
                df = pd.DataFrame(res, columns=['P-Value', 'Difference', 'Test Type', 'G1 Num Nodes', 'G1 Num Edges', 'G2 Num Nodes', 'G2 Num Edges', 'Runtime (seconds)', 'Density OG', 'Density New'])
                print(df)
                df['Method'] = compart_model
                df['Metric'] = metric
                df['Num Node Generation'] = n
                df['Perturbation Methods to Get Hypotheses'] = pty
                df['Children for Tree Generation'] = child
                df_lst.append(df)
df = pd.concat(df_lst, axis=0)
df['Runtime (minutes)'] = df['Runtime (seconds)'] / 60
df['Metric + Method'] = df['Metric'] + ' + ' + df['Method']
df.to_csv(f'SimulationResults_{metric}_HierarchicalGraph.csv', index=False)