from SiGhS import SiGhs
import networkx as nx
import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

n_nodes = 100
p_edge = 0.001
g1 = nx.erdos_renyi_graph(n_nodes, p_edge, seed=0)
g2 = nx.erdos_renyi_graph(n_nodes, p_edge, seed=5)

s = SiGhs(g1, g1, weight1 = False, weight2 = False)
res = s.results()

s = SiGhs(g1, g2, weight1 = False, weight2 = False)
res = s.results()