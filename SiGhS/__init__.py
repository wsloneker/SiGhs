from .Pipeline import Pipeline
from .SiFt import SiFt
from .SignEd import SignEd
from .stat_functions import draw_bootstrap_sample, network_portrait_divergence

import bokeh.io
import geckodriver_autoinstaller
import iqplot
from joblib import Parallel, delayed
import matplotlib.pyplot as plt
import networkit
import networkx as nx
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


class SiGhs():
    def __init__(self, g1, g2, import_node=False, import_edge=False, sim=10**3, nn1='unknown', nn2='unknown', undirected1=True, undirected2=True, compart_model='MaximumEntropy', metric_calculation=network_portrait_divergence(weighted=True), chosen_metric='Weighted Network Portrait Divergence', weight1=False, weight2=False, aligned_nodes=True, convert=dict(), file_name='', bootstrap=False, return_graphs=True, sig_level=0.05, ty='bokeh'): 
        super(SiGhs, self).__init__()
        self.ty = ty
        d1 = not undirected1
        d2 = not undirected2
        self.import_node = import_node
        self.import_edge = import_edge
        self.graph1 = self.process_graph(g1, nn=nn1, direc=d1)
        self.graph2 = self.process_graph(g2, nn=nn2, direc=d2)
        self.undirected1 = undirected1
        self.undirected2 = undirected2
        if self.undirected1:
            self.graph1 = self.graph1.to_undirected()
        if self.undirected2:
            self.graph2 = self.graph2.to_undirected()
        self.weight1 = weight1
        self.weight2 = weight2
        self.sparse1 = False
        self.sparse2 = False
        self.aligned_nodes = aligned_nodes
        self.compart_model = compart_model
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
        self.names = [f'{i}' for i in range(0, self.num_nodes)]
        self.pts = [i for i in range(0, self.num_nodes)]
        unaligned = not self.aligned_nodes
        # Initialize metric calculation
        self.metric_calculation = metric_calculation
        self.chosen_metric = chosen_metric
        self.og_difference = self.metric_calculation.graph_difference(self.graph1, self.graph2)
        edges1 = g1.edges()
        edges2 = g2.edges()
        u1, u2 = self.shared_edges(g1, g2)
        self.edge_patterns = []
        self.g1_set = set()
        self.g2_set = set()
        for u,v in edges1:
            self.edge_patterns.append([u, v, 1, False, self.og_difference, (u, v) in u1, True, True, (u, v) not in u1])
            self.g1_set.add((u, v))
        for u,v in edges2:
            self.edge_patterns.append([u, v, 2, False, self.og_difference, (u, v) in u2, True, (u, v) not in u2, True])
            self.g2_set.add((u, v))
        # denote them as randomly generated differences
        self.sim = sim
        self.convert = convert
        self.file_name = file_name
        self.bootstrap = bootstrap
        self.dir1 = self.graph1.is_directed()
        self.dir2 = self.graph2.is_directed()
        self.ne1 = self.graph1.number_of_edges()
        self.ne2 = self.graph2.number_of_edges()
        self.return_graphs = return_graphs
        self.sig_level = sig_level
    # def graph2feat(self, g, num_samples):
    #     n_nodes = g.number_of_nodes()
    #     mu = [1.0 for i in range(0, n_nodes)]
    #     Sigma = self.networkx2adj(g)
    #     for i in range(0, n_nodes):
    #         Sigma[i][i] = 1
    #     feat = np.random.multivariate_normal(mu, Sigma, size=num_samples)
    #     return feat
    # def feat_mean(self, feat1):
    #     return np.mean(feat1, axis=0)
    # def feat_means(self, feat1, feat2):
    #     return self.feat_mean(feat1), self.feat_mean(feat2)
    # def feat_corr(self, feat1):
    #     s = set()
    #     adj = np.zeros((feat1.shape[1], feat1.shape[1]))
    #     for i in range(0, feat1.shape[1]):
    #         for j in range(0, feat1.shape[1]):
    #             if (i, j) not in s:
    #                 res = abs(pearsonr(feat1[:, i], feat1[:, j])[0])
    #                 adj[i][j] = res
    #                 s.add((i, j))
    #     return adj
    # def feat_corrs(self, feat1, feat2):
    #     return self.feat_corr(feat1), self.feat_corr(feat2)
    # def adj_diff(self, adj1, adj2):
    #     diff = adj1 - adj2
    #     return diff
    # def get_feature_differences(self, g1, g2):
    #     feat1 = self.graph2feat(g1, self.num_samples)
    #     feat2 = self.graph2feat(g2, self.num_samples)
    #     mn1, mn2 = self.feat_means(feat1, feat2)
    #     s1, s2 = self.feat_corrs(feat1, feat2)
    #     mean_diff = self.adj_diff(mn1, mn2)
    #     sig_diff = self.adj_diff(s1, s2)
    #     return mean_diff, sig_diff
    def process_graph(self, graph1, nn='unknown', direc=False):
        if isinstance(graph1, str): # see if the graph is a file
            graph1 = self.eifile2networkx(graph1, num_nodes=nn, direc=direc) # convert to networkx file if relevent
        elif isinstance(graph1, np.ndarray) or torch.is_tensor(graph1) or isinstance(graph1, list):
            if torch.is_tensor(graph1):
                graph1 = graph1.numpy()
            elif isinstance(graph1, list):
                graph1 = np.array(graph1)
            else:
                graph1 = graph1
            graph1 = self.ei2networkx(graph1, num_nodes=nn, direc=direc)
        else:
            graph1 = graph1
        return graph1
    def eifile2networkx(self, g, num_nodes='unknown', direc=False):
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
            gr = self.ei2networkx(arr, num_nodes=num_nodes, direc=direc)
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
    def ei2networkx(self, arr, num_nodes='unknown', direc=False):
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
        if direc:
            gr = nx.DiGraph()
        else:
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
    def g2pipeline(self, g1):
        list1 = self.networkx2ei(g1)
        elist1 = []
        for i in range(0, list1.shape[1]):
            p1 = list1[0, i]
            p2 = list1[1, i]
            elist1.append((p1, p2))
        return elist1, list1
    def pipeline2g(self, instance1, list1, g1):
        l1 = []
        l2 = []
        l3 = []
        for i in range(0, len(instance1)):
            p1 = instance1[i][0]
            p2 = instance1[i][1]
            l1.append(p1)
            l2.append(p2)
            l3.append(1.0)
        gr1 = self.ei2networkx(np.array([l1, l2, l3]), num_nodes=g1.number_of_nodes(), direc=g1.is_directed())
        return gr1
    def stubmatching(self, g):
        if not g.is_directed():
            sequence = [d for v, d in g.degree()]
            G = nx.configuration_model(sequence)
            G = nx.Graph(G)
        else:
            din = list(d for n, d in g.in_degree())
            dout = list(d for n, d in g.out_degree())
            G = nx.directed_configuration_model(din, dout)
            G = nx.DiGraph(G)
        # G.remove_edges_from(nx.selfloop_edges(G))
        arr = self.networkx2ei(G)
        for i in range(0, arr.shape[1]):
            p1 = arr[0, i]
            p2 = arr[1, i]
            G[p1][p2]["weight"] = 1.0
        return G
    def LRA(self, g, weighted):
        gr = networkit.nxadapter.nx2nk(g)
        if not g.is_directed():
            gr = networkit.graphtools.toUndirected(gr)
        sequence = [d for v, d in g.degree()]
        # gen = networkit.generators.EdgeSwitchingMarkovChainGenerator(sequence, ignoreIfNotRealizable=True)
        gen = networkit.randomization.EdgeSwitching(gr)
        gen.run()
        gr = gen.getGraph()
        gr = networkit.nxadapter.nk2nx(gr)
        arr = self.networkx2ei(gr)
        for i in range(0, arr.shape[1]):
            p1 = arr[0, i]
            p2 = arr[1, i]
            gr[p1][p2]["weight"] = 1.0
        return gr
    def ChengLu(self, g):
        z = [d for v, d in g.degree()]
        gr = nx.expected_degree_graph(z)
        arr = self.networkx2ei(gr)
        for i in range(0, arr.shape[1]):
            p1 = arr[0, i]
            p2 = arr[1, i]
            gr[p1][p2]["weight"] = 1.0
        return gr
    def curveball(self, g, weighted):
        gr = networkit.nxadapter.nx2nk(g)
        curve = networkit.randomization.GlobalCurveball(gr)
        curve.run()
        gr = curve.getGraph()
        gr = networkit.nxadapter.nk2nx(gr)
        return gr
    def get_graphs(self, g1, g2):
        if self.compart_model == 'MaximumEntropy':
            elist1, list1 = self.g2pipeline(g1)
            elist2, list2 = self.g2pipeline(g2)
            pipe = Pipeline(elist1, elist2)
            instance1 = pipe.get_neg_instance(idx=0)
            instance2 = pipe.get_neg_instance(idx=1)
            gr1 = self.pipeline2g(instance1, list1, g1)
            gr2 = self.pipeline2g(instance2, list2, g2)
        elif self.compart_model == 'LRA':
            gr1 = self.LRA(g1, weighted=self.weight1)
            gr2 = self.LRA(g2, weighted=self.weight2)
        elif self.compart_model == 'ChengLu':
            gr1 = self.ChengLu(g1)
            gr2 = self.ChengLu(g2)
        elif self.compart_model == 'Stubmatching':
            gr1 = self.stubmatching(g1)
            gr2 = self.stubmatching(g2)
        else: # curveball
            gr1 = self.curveball(g1, weighted=self.weight1)
            gr2 = self.curveball(g2, weighted=self.weight2)
        if self.undirected1:
            gr1 = gr1.to_undirected()
        if self.undirected2:
            gr2 = gr2.to_undirected()
        return gr1, gr2
    def graph_diff(self, gr1, gr2):
        '''
            Perturb both original graphs, and calculate the new difference requiring similar edge centrality to swap edges.
        '''
        diff = self.metric_calculation.graph_difference(gr1, gr2) # calculate difference
        return diff
    def shared_edges(self, g1, g2):
        el1 = self.networkx2adjuw(g1) # Convert the graph to an unweighted adjacency matrix for easy subtraction
        # Values only take value zero or one 
        el2 = self.networkx2adjuw(g2) # Convert the graph to an unweighted adjacency matrix for easy subtraction
        res = el2 - el1 # Subtract adjacency matrices
        u1 = set()
        u2 = set()
        shared = set()
        for i in range(0, el1.shape[0]):
            for j in range(el1.shape[1]):
                if res[i][j] == 1:
                    u2.add((i, j))
                else:
                    if res[i][j] == -1:
                        u1.add((i, j))
        return u1, u2
    def qualitative_results(self):
        '''
            Graph the compared graphs, and return the edges that are shared between the graphs, and unique to the specific graphs.
        '''
        el1 = self.networkx2adjuw(self.graph1) # Convert the graph to an unweighted adjacency matrix for easy subtraction
        # Values only take value zero or one 
        el2 = self.networkx2adjuw(self.graph2) # Convert the graph to an unweighted adjacency matrix for easy subtraction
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
                if res[i][j] == 0: # check if subtracted value is zero at position (i, j)
                    # if res[i][j] == 0, then el2[i][j] == el1[i][j]
                    # as these can only take a value of zero or one either both graphs lack this edge or both have it respectively
                    if el1[i][j] == 1: # if one matrix has one in position (i, j), graph 1 had edge (i, j) and thus both graphs have this edge
                        s1.append(i)
                        s2.append(j)
                        shared.add((i, j))
                elif res[i][j] == -1:
                    # this value occures if el2[i, j] - el1[i, j] = -1
                    # given the values obtained, this implies el2[i, j] = 0 and el1[i, j] = 1
                    # this implies ONLY graph 1 has this edge
                    u1_1.append(i)
                    u1_2.append(j)
                else:
                    # the only other value res[i][j] can take is 1, implying el2[i, j] - el1[i, j] = 1
                    # this is the reverse of the case res[i][j] == -1, implying el2[i, j] = 1 and el1[i, j] = 0
                    # this implies ONLY graph 2 has this edge
                    u2_1.append(i)
                    u2_2.append(j)
        shared_ei = np.array([s1, s2]) # edge index of edges in both graphs
        uniq1_ei = np.array([u1_1, u1_2]) # edge index of edges in graph 1
        uniq2_ei = np.array([u2_1, u2_2]) # edge index of edges in graph 2
        # the number of shared/unique edges can be determined by the number of edges
        print(f'# of Shared Edges: {len(s1)}, # Unique to Graph 1: {len(u1_1)}, # Unique to Graph 2: {len(u2_1)}')
        if self.return_graphs: # create images of graphs 1 and 2 if return_graphs=True
            el1 = self.networkx2ei(self.graph1) # convert graph1 to edge index for each of analysis
            el2 = self.networkx2ei(self.graph2) # convert graph1 to edge index for each of analysis
            g1 = nx.Graph() # create graphs --> we convert back to a networkx with specific features
            b1 = el1[0, :].tolist()
            b2 = el1[1, :].tolist()
            ws = el1[2, :].tolist()
            for n in range(0, self.graph1.number_of_nodes()): # add nodes to graph
                g1.add_node(n, color='black')
            if len(b1) > 0:
                for i in range(0, len(b1)):
                    w = ws[i]
                    if (b1[i], b2[i]) in shared: # denote shared edges with color green; unique edges are denoted with color purple
                        col = '#008000' # green
                    else:
                        col = '#4c0199' # purple
                    g1.add_edge(b1[i], b2[i], width=w, color=col)
            edges = g1.edges()
            colors = [g1[u][v]['color'] for u,v in edges]
            weights = [g1[u][v]['width'] for u,v in edges]
            nx.draw(g1, edge_color=colors, width=weights, node_size=2.5)
            plt.savefig(f'{self.file_name}Graph1.png') 
            plt.clf()
            # repeat for graph 2
            g2 = nx.Graph()
            b1 = el2[0, :].tolist()
            b2 = el2[1, :].tolist()
            ws = el2[2, :].tolist()
            n = []
            c = []
            n = [i for i in range(0, self.graph2.number_of_nodes())]
            c = ['black' for i in range(0, self.graph2.number_of_nodes())]
            for n in range(0, self.graph2.number_of_nodes()):
                g2.add_node(n, color='black')
            if len(b1) > 0:
                for i in range(0, len(b1)):
                    w = ws[i]
                    if (b1[i], b2[i]) in shared:
                        col = '#008000' # green
                    else:
                        col = '#4c0199' # purple
                    g2.add_edge(b1[i], b2[i], width=w, color=col)
            edges = g2.edges()
            colors = [g2[u][v]['color'] for u,v in edges]
            weights = [g2[u][v]['width'] for u,v in edges]
            nx.draw(g2, edge_color=colors, width=weights, node_size=2.5)
            plt.savefig(f'{self.file_name}Graph2.png') 
            plt.clf()
        return shared_ei, uniq1_ei, uniq2_ei
    def unaligned_graph(self):
        '''
            Create graph with no known correspondance; edges will be not denoted in a specific color to indicate whether they are unique
            to a given graph as there isn't a known node correspondance.
        '''
        el1 = self.networkx2adjuw(self.graph1)
        el2 = self.networkx2adjuw(self.graph2)
        if self.return_graphs:
            el1 = self.networkx2ei(self.graph1)
            el2 = self.networkx2ei(self.graph2)
            g1 = nx.Graph()
            b1 = el1[0, :].tolist()
            b2 = el1[1, :].tolist()
            for n in range(0, self.graph1.number_of_nodes()):
                g1.add_node(n, color='black')
            if len(b1) > 0:
                for i in range(0, len(b1)):
                    w = 1
                    g1.add_edge(b1[i], b2[i], width=w)
            edges = g1.edges()
            weights = [g1[u][v]['width'] for u,v in edges]
            nx.draw(g1, width=weights, node_size=2.5)
            plt.savefig(f'{self.file_name}Graph1.png') 
            plt.clf()
            g2 = nx.Graph()
            b1 = el2[0, :].tolist()
            b2 = el2[1, :].tolist()
            n = []
            c = []
            n = [i for i in range(0, self.graph2.number_of_nodes())]
            c = ['black' for i in range(0, self.graph2.number_of_nodes())]
            for n in range(0, self.graph2.number_of_nodes()):
                g2.add_node(n, color='black')
            if len(b1) > 0:
                for i in range(0, len(b1)):
                    w = 1
                    g2.add_edge(b1[i], b2[i], width=w)
            edges = g2.edges()
            weights = [g2[u][v]['width'] for u,v in edges]
            nx.draw(g2, width=weights, node_size=2.5)
            plt.savefig(f'{self.file_name}Graph2.png') 
            plt.clf()
    def flatten(self, xss):
        '''
            Flatten an array
        '''
        return [x for xs in xss for x in xs]
    def handle_important_nodes(self, g1, g2):
        sift = SiFt(g1, g2, og_diff=self.og_difference, metric_calculation=self.metric_calculation)
        dic = sift.effect_mask_on_diff(g1, g2)
        return dic
    def permute_node_diff(self, l1, l2, og_effect):
        dic = dict()
        for i in range(0, len(l1)):
            d = self.handle_important_nodes(l1[i], l2[i])
            for key in list(d.keys()):
                if key not in list(d.keys):
                    dic[key] = []
                dic[key].append(d[key])
        imp_nodes = dict()
        for key in list(dic.keys()):
            curr_lst = dic[key]
            stat = sum(i >= og_effect[key] for i in curr_lst)
            p_val = stat / len(curr_lst)
            imp_nodes[key] = p_val
        return imp_nodes
    def significance_results(self):
        '''
            Calcuate whether the difference between graphs is significant.
        '''
        l1 = []
        l2 = []
        res = Parallel(n_jobs=-1)(delayed(self.get_graphs)(self.graph1, self.graph2) for sim in tqdm(range(self.sim)))
        for el in res:
            g1 = el[0]
            g2 = el[1]
            l1.append(g1)
            l2.append(g2)
        self.met = Parallel(n_jobs=-1)(delayed(self.graph_diff)(l1[sim], l2[sim]) for sim in tqdm(range(self.sim)))
        if self.import_node:
            self.og_effect = self.handle_important_nodes(self.graph1, self.graph2)
            imp_nodes = self.permute_node_diff(l1, l2, self.og_effect)
            node_effect = []
            for key in list(imp_nodes.keys()):
                node_p = imp_nodes[key]
                imp = node_p <= self.sig_level
                if self.convert != dict():
                    node_effect.append([key, self.convert[key], self.og_effect[key], node_p, imp])
                else:
                    node_effect.append([key, self.og_effect[key], node_p, imp])
            if self.convert != dict():
                cols = ['Node', 'Node Name', 'Effect On Graph', 'P-Value', 'Important?']
            else:
                cols = ['Node', 'Effect On Graph', 'P-Value', 'Important?']
            df_node = pd.DataFrame(node_effect, columns=cols)
            df_node.to_csv(f'{self.file_name}NodeImportance.csv', index=False)
        if self.import_edge:
            signed = SignEd(g1, g2, self.metric_calculation, self.og_difference, n_tr=1000)
            import1, import2, best_perform, best_model, best_full1, best_full2, ei1, ei2 = signed.important_edges()
            edges = []
            for i in range(0, import1.shape[1]):
                if self.convert != dict():
                    lst = [import1[0, i], import1[1, i], self.convert[import1[0, i]], self.convert[import1[1, i]], 'Graph 1']
                else:
                    lst = [import1[0, i], import1[1, i], 'Graph 1']
                edges.append(lst)
            for i in range(0, import2.shape[1]):
                if self.convert != dict():
                    lst = [import2[0, i], import2[1, i], self.convert[import2[0, i]], self.convert[import2[1, i]], 'Graph 2']
                else:
                    lst = [import2[0, i], import2[1, i], 'Graph 2']
                edges.append(lst)
            if self.convert != dict():
                lst = ['P1', 'P2', 'Name P1', 'Name P2', 'OG Graph']
            else:
                lst = ['P1', 'P2', 'OG Graph']
            df_edge = pd.DataFrame(lst, columns=cols)
            df_edge.to_csv(f'{self.file_name}ImportantEdges.csv', index=False)
            edges = []
            for i in range(0, ei1.shape[1]):
                w = best_full1[i]
                if self.convert != dict():
                    lst = [ei1[0, i], ei1[1, i], self.convert[ei1[0, i]], self.convert[ei1[1, i]], w, 'Graph 1']
                else:
                    lst = [ei1[0, i], ei1[1, i], w, 'Graph 1']
                edges.append(lst)
            for i in range(0, ei2.shape[1]):
                w = best_full2[i]
                if self.convert != dict():
                    lst = [ei2[0, i], ei2[1, i], self.convert[ei2[0, i]], self.convert[ei2[1, i]], w, 'Graph 2']
                else:
                    lst = [ei2[0, i], ei2[1, i], w, 'Graph 2']
                edges.append(lst)
            if self.convert != dict():
                lst = ['P1', 'P2', 'Name P1', 'Name P2', 'Weight', 'OG Graph']
            else:
                lst = ['P1', 'P2', 'Weight', 'OG Graph']
            df_edge = pd.DataFrame(lst, columns=cols)
            df_edge.to_csv(f'{self.file_name}AllEdgesWeighted.csv', index=False)
        results = [] # create dataframe
        for i in range(0, len(self.met)):
            results.append([self.met[i], 'Perturbed Difference']) # add differences to dataframe as record
            
            g1 = l1[i]
            g2 = l2[i]
            edges1 = g1.edges()
            edges2 = g2.edges()
            u1, u2 = self.shared_edges(g1, g2)
            for u,v in edges1:
                self.edge_patterns.append([u, v, 1, True, self.met[i], (u, v) in u1, (u, v) in self.g1_set or (u, v) in self.g2_set, (u, v) in self.g1_set, (u, v) in self.g2_set])
            for u,v in edges2:
                self.edge_patterns.append([u, v, 2, True, self.met[i], (u, v) in u2, (u, v) in self.g2_set or (u, v) in self.g1_set, (u, v) in self.g1_set, (u, v) in self.g2_set])
            # denote them as randomly generated differences
        df_ep = pd.DataFrame(self.edge_patterns, columns=['P1', 'P2', 'Graph Number', 'Randomized?', 'Graph Differences', 'Unique?', 'In An Original Graph?', 'In OG Graph 1?', 'In OG Graph 2?'])
        df_ep.to_csv(f'{self.file_name}EdgeImportance.csv', index=False)
        subset = df_ep[df_ep['In An Original Graph?'] == True]
        s1 = subset[subset['In OG Graph 1?'] == True]
        s2 = subset[subset['In OG Graph 2?'] == True]
        u1 = set()
        u2 = set()
        u = set()
        weights = []
        weights1 = []
        weights2 = []
        p1s = list(subset['P1'])
        p2s = list(subset['P2'])
        for i in range(0, len(p1s)):
            if (p1s[i], p2s[i]) not in u:
                curr = subset[subset['P1'] == p1s[i]]
                curr = curr[curr['P2'] == p2s[i]]
                w1 = 0
                for el in list(curr['Unique?']):
                    if el:
                        w1 += 1
                w1 /= len(list(curr['Unique?']))
                w2 = np.mean(list(curr['Graph Differences']))
                weights.append([p1s[i], p2s[i], w1, w2])
                u.add((p1s[i], p2s[i]))
        p1s = list(s1['P1'])
        p2s = list(s1['P2'])
        for i in range(0, len(p1s)):
            if (p1s[i], p2s[i]) not in u1:
                curr = s1[s1['P1'] == p1s[i]]
                curr = curr[curr['P2'] == p2s[i]]
                w1 = 0
                for el in list(curr['Unique?']):
                    if el:
                        w1 += 1
                w1 /= len(list(curr['Unique?']))
                w2 = np.mean(list(curr['Graph Differences']))
                weights1.append([p1s[i], p2s[i], w1, w2])
                u1.add((p1s[i], p2s[i]))
        p1s = list(s2['P1'])
        p2s = list(s2['P2'])
        for i in range(0, len(p1s)):
            if (p1s[i], p2s[i]) not in u2:
                curr = s2[s2['P1'] == p1s[i]]
                curr = curr[curr['P2'] == p2s[i]]
                w1 = 0
                for el in list(curr['Unique?']):
                    if el:
                        w1 += 1
                w1 /= len(list(curr['Unique?']))
                w2 = np.mean(list(curr['Graph Differences']))
                weights2.append([p1s[i], p2s[i], w1, w2])
                u2.add((p1s[i], p2s[i]))
        cols = ['P1', 'P2', 'Average Uniqueness', 'Average Graph Difference']
        pd.DataFrame(weights, columns=cols).to_csv(f'{self.file_name}AllTrueEdgesWeight.csv', index=False)
        pd.DataFrame(weights1, columns=cols).to_csv(f'{self.file_name}AllG1TrueEdgesWeight.csv', index=False)
        pd.DataFrame(weights2, columns=cols).to_csv(f'{self.file_name}AllG2TrueEdgesWeight.csv', index=False)
        results.append([self.og_difference, 'OG Difference']) # add original difference to dataframe
        if self.bootstrap: # if bootstrapping is true
            for sim in range(0, self.sim): # for the number of simulations, bootstrap a random difference from the perturbed difference
                diff = draw_bootstrap_sample(np.array(self.met))[0] # randomly resample a difference from  perturbed difference
                results.append([diff, 'Perturbed Difference']) # add to dataframe
                self.met.append(diff) # add to list recording all perturbed differences
        df = pd.DataFrame(results, columns=['Difference', 'Calculation Source']) # create dataframe
        if self.return_graphs:
            df.to_csv(f'{self.file_name}DifferencesBetweenGraphs.csv', index=False) # save dataframe
        stat = sum(i >= self.og_difference for i in self.met) # number of times perturbed differences are >= the original difference
        p_val = stat / len(self.met) # divide number of times perturbed differences are >= the original difference by number of perturbed differences
        # this will be the p value
        # return p_val, df, meaningful_nodes
        return p_val, df
    def results(self):
        '''
            Generate significance and qualitative results as relevent
        '''
        # p_val, df, meaningful_nodes = self.significance_results() # get the p value and dataframe of all differences (generated and original)
        p_val, df = self.significance_results() # get the p value and dataframe of all differences (generated and original)
        curr = df[df['Calculation Source'] == 'Perturbed Difference'] # get rid of original difference in current dataframe for graph analysis
        lst = list(curr['Difference']) # get differences
        lst.sort()
        idx = int(self.sig_level * len(lst)) 
        v = lst[-idx] # get the difference that indicates significance in the generated differences at the denoted significance level
        pal = ['#fc592b']
        if self.return_graphs:
            if self.ty == 'bokeh':
                # # Return significance graphs is return_graphs=True
                # s1 = iqplot.striphistogram(data=curr, q="Difference", title="Perturbed Differences Histogram", conf_int=True, palette=pal)
                # # histogram of perturbed differences
                # # a 95% confidence interval is included to help visualize the randomness of generating these datasets
                # s1.vspan(
                #     x=[self.og_difference],
                #     line_width=[2.5], line_color='#fcb000', legend_label='Original', line_dash="solid"
                # )
                # # create a solid orange line denoting the original graph between the two graphs so users can better visualize significance
                # s1.vspan(
                #     x=[v],
                #     line_width=[2.5], line_color="#eaf900", legend_label=f'P-val', line_dash="dashed"
                # )
                # # create a dashed yellow line denoting the minimum difference to be significant so users can better visualize significance
                # # these colors and styles were chosen so as to be colorblind/black-and-white printing friendly
                # s1.add_layout(s1.legend[0], 'right') # ensure the legend is outside the graph so it doesn't obfuscate the graph
                # # create a dashed yellow line denoting the minimum difference to be significant so users can better visualize significance
                # # these colors and styles were chosen so as to be colorblind/black-and-white printing friendly
                # s2.add_layout(s2.legend[0], 'right') # ensure the legend is outside the graph so it doesn't obfuscate the graph
                s3 = iqplot.ecdf(data=curr, q="Difference", title="Perturbed Differences eCDF", conf_int=True, palette=pal)
                # empirical cumulative distribution function of perturbed difference --> eCDF(x) = fraction of points <= x
                # another way of demonstrating the distribution
                # a 95% confidence interval is included to help visualize the randomness of generating these datasets
                s3.vspan(
                    x=[self.og_difference],
                    line_width=[2.5], line_color='#fcb000', legend_label='Original Difference', line_dash="solid"
                )
                # create a solid orange line denoting the original graph between the two graphs so users can better visualize significance
                s3.vspan(
                    x=[v],
                    line_width=[2.5], line_color="#eaf900", legend_label=f'P-value', line_dash="dashed"
                )
                # create a dashed yellow line denoting the minimum difference to be significant so users can better visualize significance
                s3.add_layout(s3.legend[0], 'right') # ensure the legend is outside the graph so it doesn't obfuscate the graph
                # fig = bokeh.layouts.column(s1, s2, s3)
                # fig = bokeh.layouts.column(s1, s3)
                # s = 'temporary.svg'
                p = f"{self.file_name}SignificanceTestResults.png"
                # export_svg(fig, filename=s)
                # subprocess.run(["convert", s, p])
                # surface.write_to_png(p)
                #fig = bokeh.layouts.gridplot([s1, s2, s3], ncols=1) # get figure containing all graphs
                # bokeh.io.show(fig) # create and return figure
                # bokeh.io.export_png(fig, filename=p) # save figure as a png for later use
                bokeh.io.export_png(s3, filename=p)
            else:
                fig, ax = plt.subplots()
                sns.ecdfplot(data=curr, x='Difference', ax=ax, label='Perturbed Differences')
                plt.axvline(self.og_difference, ls='--', color='#fcb000', label='Original Difference') 
                plt.axvline(v, ls=':', color="#eaf900", label='Significance Level')
                fig.legend()
                fig1 = fig.get_figure()
                fig1.savefig(f'{self.file_name}eCDF.png') 
                plt.clf()
                # fig, ax = plt.subplots()
                # sns.histplot(data=curr, x='Difference', label='Perturbed Differences', ax=ax)
                # plt.axvline(self.og_difference, ls='--', color='#fcb000', label='Original Difference') 
                # plt.axvline(v, ls=':', color="#eaf900", label='Significance Level')
                # fig.legend()
                # fig2 = fig.get_figure()
                # fig2.savefig(f'{self.file_name}Histogram.png')  
                # plt.clf()
        # return the metric chosen so user knows which was used (espicially in the case wherein no node correspondance was chosen)
        # return the original difference between graphs as this may be informative, and the p value
        print(f'Difference Metric: {self.chosen_metric}, Difference: {self.og_difference:.4f}, P-Value: {p_val:.4f}')
        if p_val <= self.sig_level:
            # if the p value is less than or equal to the chosen significance level, it indicates the difference is significant
            sig_q = 'significantly'
        else:
            # if the p value is greater than the chosen significance level, the difference is not significant
            sig_q = 'not significantly'
        # return a note of whether the graph is deemed significant at the chosen level of significance for user clarity
        print(f'Your graphs are {sig_q} different at your chosen level of significance, {self.sig_level}.')
        # res = [p_val, self.og_difference, meaningful_nodes] # the baseline returned result will be the p value and original difference
        res = [p_val, self.og_difference] # the baseline returned result will be the p value and original difference
        # qualitative results will only be returned in specific circumstances
        if self.aligned_nodes:
            shared_ei, uniq1_ei, uniq2_ei = self.qualitative_results() # get shared edge index, and unique edge indices for both graphs
            # if return_graphs=True, graphs will be returned. Green edges will indicate these edges are shared, purple that they are unique
            # incorporate these results into known results
            res.append(shared_ei)
            res.append(uniq1_ei)
            res.append(uniq2_ei)
            if self.convert != dict():
                # if these graphs can be converted to qualitative values, do so and add these results to results to be returned
                l1 = []
                l2 = []
                for i in range(0, shared_ei.shape[1]):
                    l1.append(convert[shared_ei[0, i]])
                    l2.append(convert[shared_ei[1, i]])
                sei = [l1, l2]
                l1 = []
                l2 = []
                for i in range(0, uniq1_ei.shape[1]):
                    l1.append(convert[uniq1_ei[0, i]])
                    l2.append(convert[uniq1_ei[1, i]])
                u1ei = [l1, l2]
                l1 = []
                l2 = []
                for i in range(0, uniq2_ei.shape[1]):
                    l1.append(convert[uniq2_ei[0, i]])
                    l2.append(convert[uniq2_ei[1, i]])
                u2ei = [l1, l2]
                res.append(sei)
                res.append(u1ei)
                res.append(u2ei)
        else:
            self.unaligned_graph() # if return_graphs=True, the graphs will be returned
            # as node correspondance is unknown, graphs will not indicate whether edges are shared
        return res