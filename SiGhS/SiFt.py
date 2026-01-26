from .stat_functions import draw_bootstrap_sample, network_portrait_divergence

import bokeh.io
import geckodriver_autoinstaller
import iqplot
from joblib import Parallel, delayed
import matplotlib.pyplot as plt
import networkx as nx
from networkx.utils import cumulative_distribution, discrete_sequence
import numpy as np
import random
import pandas as pd
from scipy.stats import pearsonr
import seaborn as sns
import torch
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')
warnings.simplefilter('ignore')
# geckodriver_autoinstaller.install()

class SiFt():
    def __init__(self, g1, g2, og_diff='', metric_calculation=network_portrait_divergence(weighted=True)): 
        super(SiFt, self).__init__()
        self.ty = ty
        self.return_graphs = return_graphs
        self.metric_calculation = metric_calculation
        self.sim = sim
        self.file_name = file_name
        self.dir1 = self.graph1.is_directed()
        self.dir2 = self.graph2.is_directed()
        self.ne1 = self.graph1.number_of_edges()
        self.ne2 = self.graph2.number_of_edges()
        self.sig_level = sig_level
    def networkx2ei(self, g):
        '''
            Convert networkx graph to numpy array containing edge index -- two rows with the first denoting the startpoint and second denoting
            the endpoint.
        '''
        ei = [e for e in g.edges]
        l1 = []
        l2 = []
        w = []
        mx = 0
        for i in range(0, len(ei)):
            p1 = ei[i][0]
            p2 = ei[i][1]
            if 'weight' in g[p1][p2].keys():
                we = g[p1][p2]["weight"]
            else:
                we = 1.0
            w.append(we)
            l1.append(p1)
            l2.append(p2)
        return np.array([l1, l2, w])
    def masked_nodes(self, G, node, direc=False):
        ei = self.networkx2ei(G)
        ei1 = []
        ei2 = []
        ei3 = []
        for i in range(0, ei.shape[1]):
            p1 = ei[0, i]
            p2 = ei[1, i]
            w = ei[2, i]
            if int(p1) != int(node) and int(p2) != int(node):
                ei1.append(p1)
                ei2.append(p2)
                ei3.append(w)
        if direc:
            maskedG = nx.DiGraph()
        else:
            maskedG = nx.Graph()
        for node in range(0, num_nodes):
            maskedG.add_node(node)
        for i in range(0, len(ei1)):
            p1 = ei1[i]
            p2 = ei2[i]
            w = ei3[i]
            maskedG.add_edge(p1, p2)
            maskedG[p1][p2]["weight"] = float(w)
        return maskedG
    def graph_diff(self, gr1, gr2):
        '''
            Perturb both original graphs, and calculate the new difference requiring similar edge centrality to swap edges.
        '''
        diff = self.metric_calculation.graph_difference(gr1, gr2) # calculate difference
        return diff
    def get_masked_node_effect(self, g1, g2, node, dir1, dir2):
        m1 = self.masked_nodes(g1, node, direc=dir1)
        m2 = self.masked_nodes(g2, node, direc=dir2)
        diff = self.graph_diff(m1, m2)
        return diff
    def all_masked_diff(self, g1, g2, dir1, dir2):
        res = Parallel(n_jobs=-1)(delayed(self.get_masked_node_effect)(g1, g2, node, dir1, dir2) for sim in tqdm(range(self.num_nodes)))
        d = dict()
        node = 0
        for el in res:
            d[node] = res
            node += 1
        return d
    def effect_mask_on_diff(self, g1, g2):
        d = self.all_masked_diff(g1, g2, self.dir1, self.dir2)
        d1 = dict()
        for key in list(d.keys()):
            d1[key] = self.og_difference - d[key]
        return d1