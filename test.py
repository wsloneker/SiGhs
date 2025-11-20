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
from SiGhS.stat_functions import draw_bootstrap_sample, deltacon_difference, network_portrait_divergence, nsld_difference, gcm_difference, gdda_difference, rgfd_difference, averagepath_difference, clustering_difference, diameter_difference, adjacency_difference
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

def get_results(n_nodes, p_edge, runs, weighted, compart_model, metric_calc, num_sims=10**3, folder1='test_results/', ty='bokeh', err=0.015):
    set_seed(np.random.randint(0, 1000001))
    ct1 = 0
    ct2 = 0
    ct3 = 0
    ct4 = 0
    ct5 = 0
    df = []
    # mu = 0
    # sigma = 1
    # nu = 4
    for run in range(1, runs + 1):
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
            mx_wt_idx = 0
        wts = []
        for (u, v) in og_graph.edges():
            if weighted:
                e1 = len([n for n in og_graph.neighbors(u)])
                e2 = len([n for n in og_graph.neighbors(v)])
                weight = random.sample([e1, e2], 1)[0]
                # # weight = mu + np.abs(np.random.normal(0, sigma))
                # weight =  np.random.chisquare(nu)
                # while weight == 0:
                #     # weight = mu + np.abs(np.random.normal(0, sigma))
                #     weight =  np.random.chisquare(nu)
                # # low = 1
                # # high = 10
                # # weight = np.random.randint(low, high + 1)
                og_graph[u][v]["weight"] = weight
                wts.append(weight)
                if weight > mx_wt:
                    mx_wt_idx = ct
                    mx_wt = weight
            l1.append(u)
            l2.append(v)
            idx.append(ct)
            ct += 1
        if weighted:
            print(mx_wt_idx, mx_wt)
        np.random.shuffle(idx)
        print(weighted)
        if weighted:
            print(wts[0:5])
        # print(idx)
        c1 = int(ct * .25)
        c2 = int(ct * .5)
        idx1 = idx[0:c1]
        idx2 = idx[0:c2]
        # print(c1, c2)
        lst = []
        for i in range(0, len(idx)):
            u = l1[idx[i]]
            v = l2[idx[i]]
            if idx[i] in idx1:
                in_25 = False
            else:
                in_25 = True
            if idx[i] in idx2:
                in_50 = False
            else:
                in_50 = True
            if weighted:
                if idx[i] == mx_wt_idx:
                    in_half = True
                    in_full = True
                else:
                    in_half = False
                    in_full = False
            else:
                in_half = False
                in_full = False
            lst.append([u, v, in_full, in_25, in_50, in_half, in_full])
            in_full = True
            lst.append([u, v, in_full, in_25, in_50])
        curr = pd.DataFrame(lst, columns=['P1', 'P2', 'Edge in Full?', 'Edge in 25% Density Dropped?', 'Edge in 50% Density Dropped?', 'Max Edge Dropped by Half?', 'Max Edge Dropped by Full?'])
        # curr = pd.DataFrame(lst, columns=['P1', 'P2', 'Edge in Full?', 'Edge in 25% Density Dropped?', 'Edge in 50% Density Dropped?'])
        curr.to_csv(folder1 + f'{run}EdgesDropped.csv', index=False)
        density_dropped_fourth_graph = og_graph.copy()
        ebunch = []
        for i in idx1:
            p1 = l1[i]
            p2 = l2[i]
            ebunch.append((p1, p2))
        density_dropped_fourth_graph.remove_edges_from(ebunch)
        density_dropped_half_graph = og_graph.copy()
        ebunch = []
        for i in idx2:
            p1 = l1[i]
            p2 = l2[i]
            ebunch.append((p1, p2))
        density_dropped_half_graph.remove_edges_from(ebunch)
        print(og_graph.number_of_edges(), density_dropped_fourth_graph.number_of_edges(), density_dropped_half_graph.number_of_edges())
        # return_graphs = run == 1
        return_graphs = True
        return_graphs = False
        g1 = og_graph
        
        fn = f'DiffFeatIdenticalGraphRun{run}'
        g2 = og_graph
        hyp = 'H0'
        start = time.time()
        nds = SiGhs(g1, g2, aligned_nodes=False, compart_model=compart_model, metric_calculation=metric_calc, sim=num_sims, file_name=folder1, ty=ty, weight1=weighted, weight2=weighted, return_graphs=return_graphs)
        res = nds.results()
        end = time.time()
        p_val = res[0]
        diff = res[1]
        ct1 += p_val
        nn1 = g1.number_of_nodes()
        ne1 = g1.number_of_edges()
        nn2 = g2.number_of_nodes()
        ne2 = g2.number_of_edges()
        den1 = nx.density(g1)
        den2 = nx.density(g2)
        df.append([p_val, diff, fn, hyp, nn1, ne1, nn2, ne2, end - start, den1, den2])
        
        fn = f'DensityLowered25Run{run}'
        g2 = density_dropped_fourth_graph
        hyp = 'H1'
        start = time.time()
        nds = SiGhs(g1, g2, aligned_nodes=False, compart_model=compart_model, metric_calculation=metric_calc, sim=num_sims, file_name=folder1, ty=ty, weight1=weighted, weight2=weighted, return_graphs=return_graphs)
        res = nds.results()
        end = time.time()
        p_val = res[0]
        diff = res[1]
        ct4 += p_val
        nn1 = g1.number_of_nodes()
        ne1 = g1.number_of_edges()
        nn2 = g2.number_of_nodes()
        ne2 = g2.number_of_edges()
        den1 = nx.density(g1)
        den2 = nx.density(g2)
        df.append([p_val, diff, fn, hyp, nn1, ne1, nn2, ne2, end - start, den1, den2])
        
        fn = f'DensityLowered50Run{run}'
        g2 = density_dropped_half_graph
        hyp = 'H2'
        start = time.time()
        nds = SiGhs(g1, g2, aligned_nodes=False, compart_model=compart_model, metric_calculation=metric_calc, sim=num_sims, file_name=folder1, ty=ty, weight1=weighted, weight2=weighted, return_graphs=return_graphs)
        res = nds.results()
        end = time.time()
        p_val = res[0]
        diff = res[1]
        ct += p_val
        nn1 = g1.number_of_nodes()
        ne1 = g1.number_of_edges()
        nn2 = g2.number_of_nodes()
        ne2 = g2.number_of_edges()
        den1 = nx.density(g1)
        den2 = nx.density(g2)
        df.append([p_val, diff, fn, hyp, nn1, ne1, nn2, ne2, end - start, den1, den2])
    return df
num_sims = 100
n_nodes = int(sys.argv[1]) # 100, 200, 300
p_edge = float(sys.argv[2]) # 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8
weight = False
compart_model = sys.argv[3] # 'NormLap', 'LRA', 'ChengLu', 'Stubmatching', 'Curveball'
metric = sys.argv[4]
runs = 1000
folder = 'Complexity'
# compart_model = 'NormLap'
if metric == 'NPD':
    metric_calc = network_portrait_divergence(weighted=True)
# elif metric == 'GraphletCorrelationMatrix':
#     metric_calc = gcm_difference()
# elif metric == 'GraphletDegreeDistributionAgreement':
#     metric_calc = gdda_difference()
# elif metric == 'RelativeGraphletsFrequencyDistance':
#     metric_calc = rgfd_difference()
# elif metric == 'averagepath':
#     metric_calc = averagepath_difference()
# elif metric == 'clustering':
#     metric_calc = clustering_difference()
# elif metric == 'diameter':
#     metric_calc = diameter_difference()
# elif metric == 'adjacency':
#     metric_calc = adjacency_difference()
elif metric == 'deltacon':
    metric_calc = deltacon_difference()
elif metric == 'nsld':
    metric_calc = nsld_difference()
else:
    metric_calc = 'NotImplemented'
print(metric_calc)
if metric_calc != 'NotImplemented':
    res = get_results(n_nodes, p_edge, runs, weight, compart_model, metric_calc, num_sims=num_sims, folder1=f'Complexity/', ty='bokeh', err=1e-7)
    df = pd.DataFrame(res, columns=['p-val', 'Diff', 'Test Type', 'True Hypothesis', 'G1 Num Nodes', 'G1 Num Edges', 'G2 Num Nodes', 'G2 Num Edges', 'Runtime', 'Density OG', 'Density New'])
    df.to_csv(f'Results/data/{metric}/SimulationResults_Nodes{n_nodes}_PEdge{p_edge}_{w}_{compart_model}.csv', index=False)