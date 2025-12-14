from .stat_functions import draw_bootstrap_sample, deltacon_difference, network_portrait_divergence, nlsd_difference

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
    def __init__(self, g1, g2, og_diff='', preprocessed=True, sim=10**3, metric_calculation=network_portrait_divergence(weighted=True), weight1=True, weight2=True, file_name='', sig_level=0.05, ty='bokeh', return_graphs=True): 
        super(SiFt, self).__init__()
        self.ty = ty
        self.return_graphs = return_graphs
        if not preprocessed:
            self.graph1 = self.process_graph(g1)
            self.graph2 = self.process_graph(g2)
            self.weight1 = weight1
            self.weight2 = weight2
            if not self.weight1:
                arr = self.networkx2ei(self.graph1)
                for i in range(0, arr.shape[1]):
                    p1 = arr[0, i]
                    p2 = arr[1, i]
                    self.graph1[p1][p2]["weight"] = 1.0
            if not self.weight2:
                arr = self.networkx2ei(self.graph2)
                for i in range(0, arr.shape[1]):
                    p1 = arr[0, i]
                    p2 = arr[1, i]
                    self.graph2[p1][p2]["weight"] = 1.0
            nn1 = self.graph1.number_of_nodes()
            nn2 = self.graph2.number_of_nodes()
            self.num_nodes = max(nn1, nn2) # get max possible number of nodes given both graphs
            if nn1 < self.num_nodes:
                for node in range(nn1, self.num_nodes):
                    self.graph1.add_node(node)
            if nn2 < self.num_nodes:
                for node in range(nn2, self.num_nodes):
                    self.graph2.add_node(node)
            self.og_difference = self.metric_calculation.graph_difference(self.graph1, self.graph2)
        else:
            self.num_nodes = g1.number_of_nodes()
            self.graph1 = g1
            self.graph2 = g2
            self.og_difference = og_diff
        # Initialize metric calculation
        self.metric_calculation = metric_calculation
        self.sim = sim
        self.file_name = file_name
        self.dir1 = self.graph1.is_directed()
        self.dir2 = self.graph2.is_directed()
        self.ne1 = self.graph1.number_of_edges()
        self.ne2 = self.graph2.number_of_edges()
        self.sig_level = sig_level
    def process_graph(self, graph1, nn='unknown'):
        if isinstance(graph1, str): # see if the graph is a file
            graph1 = self.eifile2networkx(graph1, num_nodes=nn) # convert to networkx file if relevent
        elif isinstance(graph1, np.ndarray) or torch.is_tensor(graph1) or isinstance(graph1, list):
            if torch.is_tensor(graph1):
                graph1 = graph1.numpy()
            elif isinstance(graph1, list):
                graph1 = np.array(graph1)
            else:
                graph1 = graph1
            graph1 = self.ei2networkx(graph1, num_nodes=nn)
        else:
            graph1 = graph1
        return graph1
    def eifile2networkx(self, g, num_nodes='unknown'):
        '''
            Convert an edge index file to a networkx graph
        '''
        ty = g[-3:]
        if ty == 'csv':
            df = pd.read_csv(g)
            p1 = list(df['P1'])
            p2 = list(df['P2'])
        elif ty == 'tsv':
            df = pd.read_csv(g, sep='\t')
            p1 = list(df['P1'])
            p2 = list(df['P2'])
        elif ty == 'txt':
            df = pd.read_csv(g, sep=' ')
            p1 = list(df['P1'])
            p2 = list(df['P2'])
        elif ty == 'lsx':
            df = pd.read_excel(g)
            p1 = list(df['P1'])
            p2 = list(df['P2'])
        else:
            arr = np.load(g)
            gr = self.ei2networkx(arr, num_nodes=num_nodes)
        if ty in ['csv', 'tsv', 'txt', 'lsx']:
            if 'Weight' in list(df.columns):
                weights = np.array(list(df['Weight']))
            else:
                weights = np.array([1.0 for i in range(0, arr.shape[1])])
            if num_nodes == 'unknown':
                n1 = max(p1) + 1
                n2 = max(p2) + 1
                num_nodes = max(n1, n2)
            gr = nx.Graph()
            gr.add_nodes_from([i for i in range(0, num_nodes)])
            lst = []
            for i in range(0, len(p1)):
                lst.append([int(p1[i]), int(p2[i])])
            gr.add_edges_from(lst)
            ei = np.array(lst)
            for i in range(0, len(weights)):
                w = weights[i]
                p1 = int(ei[i][0])
                p2 = int(ei[i][1])
                gr[p1][p2]["weight"] = w
        return gr
    def ei2networkx(self, arr, num_nodes='unknown'):
        '''
            Convert array to a networkx graph
        '''
        p1 = arr[0, :].reshape((arr.shape[1],))
        p2 = arr[1, :].reshape((arr.shape[1],))
        if arr.shape[0] == 3:
            weights = arr[2, :]
        else:
            weights = np.array([1.0 for i in range(0, arr.shape[1])])
        if num_nodes == 'unknown':
            n1 = max(p1) + 1
            n2 = max(p2) + 1
            num_nodes = max(n1, n2)
        num_nodes = int(num_nodes)
        gr = nx.Graph()
        gr.add_nodes_from([i for i in range(0, num_nodes)])
        lst = []
        for i in range(0, len(p1)):
            lst.append([int(p1[i]), int(p2[i])])
        gr.add_edges_from(lst)
        ei = np.array(lst)
        for i in range(0, len(weights)):
            w = weights[i]
            p1 = int(ei[i][0])
            p2 = int(ei[i][1])
            gr[p1][p2]["weight"] = float(w)
        return gr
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
    def adj2networkx(self, adj):
        gr = nx.Graph()
        num_nodes = adj.shape[0]
        gr.add_nodes_from([i for i in range(0, num_nodes)])
        lst = []
        weights = []
        s = set()
        for i in range(0, num_nodes):
            for j in range(0, num_nodes):
                if adj[i][j] != 0 and (i, j) not in s:
                    lst.append([i, j])
                    s.add((i, j))
                    s.add((j, i))
                    weights.append(adj[i][j])
        gr.add_edges_from(lst)
        ei = np.array(lst)
        for i in range(0, len(weights)):
            w = weights[i]
            p1 = int(ei[i][0])
            p2 = int(ei[i][1])
            gr[p1][p2]["weight"] = w
        return gr
    def networkx2adj(self, g):
        '''
            Convert networkx graph to an adjacency matrix representing a graph. It will be an array of size (num_nodes, num_nodes).
            If value at position (i, j) is zero, there is no edge between points i and j. If the value is a positive value, it suggest
            there is an edge between these points. The weight will be denoted by the value -- all values will be one if the graph is unweighted.
        '''
        arr = self.networkx2ei(g)
        adj = np.zeros((self.num_nodes, self.num_nodes))
        for i in range(0, arr.shape[1]):
            p1 = arr[0, i]
            p2 = arr[1, i]
            w = g[p1][p2]["weight"]
            adj[int(p1)][int(p2)] = w
        return adj
    def networkx2adjuw(self, g):
        '''
            Convert networkx graph to an adjacency matrix without representing edge weights (as relevent). It will be an array of size (num_nodes, 
            num_nodes). If value at position (i, j) is zero, there is no edge between points i and j. One denotes this edge exists.
        '''
        arr = self.networkx2ei(g)
        adj = np.zeros((self.num_nodes, self.num_nodes))
        for i in range(0, arr.shape[1]):
            p1 = int(arr[0, i])
            p2 = int(arr[1, i])
            adj[p1][p2] = 1
        return adj
    def node_mask(self, G, node, ei):
        Gr = G.copy()
        ebunch = []
        for i in range(0, ei.shape[1]):
            p1 = ei[0, i]
            p2 = ei[1, i]
            if p1 == node or p2 == node:
                ebunch.append((p1, p2))
        Gr.remove_edges_from(ebunch)
        return Gr
    def edge_mask(self, G, p1, p2): 
        Gr = G.copy()
        ebunch = [(p1, p2)]
        Gr.remove_edges_from(ebunch)
        return Gr
    def random_edge_dropping(self, G, ei, num_dropped):
        Gr = G.copy()
        idx = [i for i in range(0, ei.shape[1])]
        np.random.shuffle(idx)
        idx = idx[0:num_dropped]
        ebunch = []
        for i in idx:
            p1 = ei[0, i]
            p2 = ei[1, i]
            ebunch.append((p1, p2))
        Gr.remove_edges_from(ebunch)
        return Gr
    def get_new_graph(self, G, ei, num_dropped):
        Gr = self.random_edge_dropping(G, ei, num_dropped)
        return Gr
    def get_node_graphs(self, G1, G2, node, ei1, ei2, ne1, ne2):
        Gr1 = self.node_mask(G1, node, ei1)
        nd1 = ne1 - Gr1.number_of_edges()
        Gr2 = self.node_mask(G2, node, ei2)
        nd2 = ne2 - Gr2.number_of_edges()
        return Gr1, nd1, Gr2, nd2
    def graph_diff(self, gr1, gr2):
        '''
            Perturb both original graphs, and calculate the new difference requiring similar edge centrality to swap edges.
        '''
        diff = self.metric_calculation.graph_difference(gr1, gr2) # calculate difference
        return diff
    def graph_diff_diff(self, g1, ei, num_dropped, g2, og_diff, og_diff_diff):
        new = self.get_new_graph(g1, ei, num_dropped)
        new_diff_diff = og_diff - self.graph_diff(g1, g2)
        if og_diff_diff <= new_diff_diff:
            ct = 1
        else:
            ct = 0
        return ct
    def node_significance_results(self):
        '''
            Calcuate whether the difference between graphs is significant.
        '''
        Gr1 = []
        Gr2 = []
        nd1 = []
        nd2 = []
        res = Parallel(n_jobs=-1)(delayed(self.get_node_graphs)(self.graph1, self.graph2, node, self.ei1, self.ei2, self.ne1, self.ne2) for node in tqdm(range(self.num_nodes)))
        for el in res:
            Gr1.append(el[0])
            nd1.append(el[1])
            Gr2.append(el[2])
            nd2.append(el[3])
        vs1 = Parallel(n_jobs=-1)(delayed(self.graph_diff)(Gr1[i], self.graph2) for i in tqdm(range(self.num_nodes)))
        vs2 = Parallel(n_jobs=-1)(delayed(self.graph_diff)(Gr2[i], self.graph1) for i in tqdm(range(self.num_nodes)))
        
        results = []
        lst1 = []
        lst2 = []
        for i in tqdm(range(0, self.num_nodes)):
            og_diff1 = vs1[i]
            og_diff2 = vs2[i]
            cat = 1
            results.append([i, cat, og_diff1, self.og_difference, og_diff1 < self.og_difference])
            cat = 2
            results.append([i, cat, og_diff2, self.og_difference, og_diff2 < self.og_difference])
        df = pd.DataFrame(results, columns=['Node', 'Node Masked from Which Graph?', 'Masked Node Graph vs Full Other Graph', 'Original Difference', 'New Difference Smaller than OG?'])
        df.to_csv(f'{self.file_name}NodesWhichSignificantlyContributeToDifference.csv', index=False) # save dataframe
        return df
    def sig_graphs(self, df, nodeoredge, cat):
        curr = df[df['Node Masked from Which Graph?'] == cat]
        pal = ['#fc592b']
        if self.ty == 'bokeh':
            # s1 = iqplot.striphistogram(data=curr, q="Masked Node Graph vs Full Other Graph", title="Node Removal Differences Histogram", conf_int=True, palette=pal)
            # s1.vspan(
            #     x=[self.og_difference],
            #     line_width=[2.5], line_color='#fcb000', legend_label='Original', line_dash="solid"
            # )
            # s1.add_layout(s1.legend[0], 'right')
            s3 = iqplot.ecdf(data=curr, q="Masked Node Graph vs Full Other Graph", title="Node Removal Differences eCDF", conf_int=True, palette=pal)
            s3.vspan(
                x=[self.og_difference],
                line_width=[2.5], line_color='#fcb000', legend_label='Original', line_dash="solid"
            )
            s3.add_layout(s3.legend[0], 'right')
            # fig = bokeh.layouts.column(s1, s3)
            p = f"{self.file_name}Graph{nodeoredge}DifferenceGraph{cat}SignificanceTestResults.png"
            # bokeh.io.export_png(fig, filename=p) # save figure as a png for later use
            bokeh.io.export_png(s3, filename=p)
        else:
            fig, ax = plt.subplots()
            sns.ecdfplot(data=curr, x='Masked Node Graph vs Full Other Graph', ax=ax, label='Node Removal Differences')
            plt.axvline(self.og_difference, ls='--', color='#fcb000', label='Original Difference') 
            fig.legend()
            fig1 = fig.get_figure()
            fig1.savefig(f'{self.file_name}{nodeoredge}DifferenceGraph{cat}eCDF.png') 
            plt.clf()
            # fig, ax = plt.subplots()
            # sns.histplot(data=curr, x='Masked Node Graph vs Full Other Graph', label='Node Removal Differences', ax=ax)
            # plt.axvline(self.og_difference, ls='--', color='#fcb000', label='Original Difference') 
            # plt.axvline(v, ls=':', color="#eaf900", label='Significance Level')
            # fig.legend()
            # fig2 = fig.get_figure()
            # fig2.savefig(f'{self.file_name}{nodeoredge}DifferenceGraph{cat}Histogram.png')  
            # plt.clf()
    def results(self):
        self.ei1 = self.networkx2ei(self.graph1)
        self.ei2 = self.networkx2ei(self.graph2)
        df = self.node_significance_results()
        if self.return_graphs:
            self.sig_graphs(df, 'Node', 1)
            self.sig_graphs(df, 'Node', 2)