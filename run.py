import SiGhs
import networkx as nx
import os
from SiGhs.stat_functions import draw_bootstrap_sample, snlaplacian_spectral_difference, laplacian_spectral_difference, basic_spectral_difference, canberra_adjacency_difference, jaccard_adjacency_difference, manhattan_adjacency_difference, averagepath_difference, clustering_difference, deltacon_difference, nlsd_difference, network_portrait_divergence, diameter_difference, euclidean_adjacency_difference
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

n_nodes = 100
p_edge = 0.1
g1 = nx.erdos_renyi_graph(n_nodes, p_edge, seed=0)
g2 = nx.erdos_renyi_graph(n_nodes, p_edge, seed=5)

# MaximumEntropy, ChengLu, LRA, Stubmatching, Curveball
cm = 'MaximumEntropy'
mc = network_portrait_divergence()
rg = True

s = SiGhs.SiGhs(g1, g1, weight1 = False, weight2 = False, sim = 100, 
          compart_model = cm, return_graphs = rg, metric_calculation = mc,
          file_name = 'test/')
res = s.results()
s = SiGhs.SiGhs(g1, g2, weight1 = False, weight2 = False, sim = 100, 
          compart_model = cm, return_graphs = rg, metric_calculation = mc,
          file_name = 'test/')
res = s.results()