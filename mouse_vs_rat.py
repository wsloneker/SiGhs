from SiGhS import SiGhs
import pandas as pd
import networkx as nx
import time
import numba
import numpy as np
import matplotlib.pyplot as plt
import sys
import geckodriver_autoinstaller
geckodriver_autoinstaller.install()
from SiGhS.stat_functions import snlaplacian_spectral_difference, laplacian_spectral_difference, basic_spectral_difference, canberra_adjacency_difference, jaccard_adjacency_difference, manhattan_adjacency_difference, averagepath_difference, clustering_difference, deltacon_difference, nlsd_difference, network_portrait_divergence, diameter_difference, euclidean_adjacency_difference
@numba.njit
def get_set_element(l1, l2, i):
    """Get element to add to set"""
    return (l1[i], l2[i])
@numba.njit(parallel=True)
def lsts_2_set(l1, l2):
    """Convert two lists to set"""
    out = set()
    for i in numba.prange(len(l1)):
        res = get_set_element(l1, l2, i)
        out.add(res)
    return out
def get_met_calc(metric):
    '''
        Initialize the metric to be used
    '''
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
def networkx2ei(g):
    # Get an edge index from a networkx graph.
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
    # Get an unweighted adjacency matrix from a networkx graph.
    arr = networkx2ei(g)
    adj = np.zeros((g.number_of_nodes(), g.number_of_nodes()))
    for i in range(0, arr.shape[1]):
        p1 = int(arr[0, i])
        p2 = int(arr[1, i])
        adj[p1][p2] = 1
    return adj
def visualizaton(graph1, graph2, name, exp1, exp2):
    # Visualize both graphs (graph1, graph2) and save figures based on overall experiment name (name) and the names of the two specific graphs compared (exp1, exp2)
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
    for n in range(0, graph1.number_of_nodes()): # add nodes to graph
        g1.add_node(n, color='black')
    if len(b1) > 0: # add edges to graph if existing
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
    nx.draw(g1, edge_color=colors, width=weights, node_size=2.5) # create figure and save
    plt.savefig(f'{name}{exp1}vs{exp2}Graph1{exp1}.png') 
    plt.clf()
    # repeat for graph 2
    g2 = nx.Graph()
    b1 = el2[0, :].tolist()
    b2 = el2[1, :].tolist()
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
                col = '#008000' # green --> shared edge
            else:
                col = '#4c0199' # purple --> unique edge
            g2.add_edge(b1[i], b2[i], width=w, color=col)
    edges = g2.edges()
    colors = [g2[u][v]['color'] for u,v in edges]
    weights = [g2[u][v]['width'] for u,v in edges]
    nx.draw(g2, edge_color=colors, width=weights, node_size=2.5)
    plt.savefig(f'{name}{exp1}vs{exp2}Graph2{exp2}.png') 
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
def get_data(num1, num2):
    '''
        Get both graphs needed for an experiment
    '''
    subset1 = np.load(f'NormLap/species/{num1}.npy', allow_pickle=True) # load 1st edge index
    subset2 = np.load(f'NormLap/species/{num2}.npy', allow_pickle=True) # load 2nd edge index
    nn = 1091
    g1 = get_graph(subset1, nn) # convert edge index 1 to networkx graph
    g2 = get_graph(subset2, nn) # convert edge index 2 to networkx graph
    return g1, g2
compart_models = ['MaximumEntropy', 'ChungLu', 'Stubmatching'] # focused compartmental models
labels = ['mouse', 'rat'] # on 35% of edges randomly dropped on all shared edges for human, mouse, rat, killifish, fly (1091)
num_sims = 100 # decrease from 1000 helps with runtime --> had used this for baseline experiments
# may indicate bootstrapping might be neccessary for real-world experiments??
folder1 = 'scratch/test/' # SiGhs file output folder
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
name = 'Species'
metric = metrics[0] # just test network portrait divergence (NPD)
metric_calc = get_met_calc(metric)
data1 = 'mouse'
data2 = 'rat'
# datasets 
g1, g2 = get_data(data1, data2) # load graphs
for compart_model in compart_models: # test across compartmental models
    # if metric == 'NPD' and compart_model == 'Stubmatching':
    #     visualizaton(g1, g2, name, data1, data2) # visualize graphs for each experiment combo once --> this seems to be one the main memory/runtime issues
    start = time.time()
    nds = SiGhs(g1, g2, aligned_nodes=True, compart_model=compart_model, 
        metric_calculation=metric_calc, sim=num_sims, file_name=folder1, ty=ty, 
        weight1=weighted, weight2=weighted, return_graphs=return_graphs
    ) # initialize graph significance fxn
    res = nds.results() # get results
    end = time.time()
    p_val = res[0] # p-val
    diff = res[1] # difference
    # major runtime/memory issue
    # ns = res[2].shape[1] # number of shared edges
    # nu1 = res[2].shape[1] # number of edges unique to graph 1
    # nu2 = res[3].shape[1] # number of edges unique to graph 2
    # General graph information to check
    nn1 = g1.number_of_nodes()
    ne1 = g1.number_of_edges()
    nn2 = g2.number_of_nodes()
    ne2 = g2.number_of_edges()
    # ns = ne1 - nu1 # number shared edges = total for graph 1 - total unique to graph 1
    den1 = nx.density(g1)
    den2 = nx.density(g2)
    df1.append([p_val, diff, nn1, nn2, ne1, ne2, end - start, den1, den2, compart_model, metric, data1, data2])
    if data1 != data2:
        # ensure rows for (species1, species2) and (species2, species1) if species1 != species2 for heatmap
        df1.append([p_val, diff, nn1, nn2, ne1, ne2, end - start, den1, den2, compart_model, metric, data2, data1])
print(df1)
cols = ['P-Value', 'Difference', 'Num Nodes 1', 'Num Nodes 2', 'Num Edges 1', 'Num Edges 2', 
        'Runtime (seconds)', 'Density 1', 'Density 2', 'Compartment Model', 'Metric', 'Species 1', 
        'Species 2'
        ]
df1 = pd.DataFrame(df1, columns=cols)
df1['Runtime (minutes)'] = df1['Runtime (seconds)'] / 60
df1.to_csv(f'Species{metric}.csv', index=False)