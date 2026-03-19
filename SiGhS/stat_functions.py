from collections import Counter
import igraph as ig
from math import sqrt
import netlsd
import networkx as nx
import numba
from numpy import concatenate, square, trace, amax
import numpy as np
import random
import scipy
from scipy.sparse import csc_matrix, identity, diags
from scipy.stats import entropy, mstats
import warnings
warnings.filterwarnings('ignore')
warnings.simplefilter('ignore')

class basic_spectral_difference():
    def __init__(self): 
        super(basic_spectral_difference, self).__init__()
        '''
            Get difference between spectrum of basic adjacency matrices.
        '''
    def networkx2ei(self, g):
        '''
            Convert a graph in networkx format to an edge index of shape (2, number_of_edges) where two points would be connected
            if they are in different rows but the same column.
        '''
        ei = [e for e in g.edges]
        l1 = []
        l2 = []
        ws = []
        for i in range(0, len(ei)):
            p1 = int(ei[i][0])
            p2 = int(ei[i][1])
            l1.append(p1)
            l2.append(p2)
            if g.get_edge_data(p1, p2) == {}:
                w = 1.0
            else:
                w = g[p1][p2]["weight"]
            ws.append(w)
        return np.array([l1, l2, ws])
    def networkx2adj(self, g):
        '''
            Convert a graph in the networkx format to an adjacency matrix of size (number_of_nodes x number_of_nodes).
            A zero value in spot (i, j) indicates an edge doesn't exist between nodes i and j. When an edge exists, it will be denoted by
            a positive value in spot (i, j). This value will either be the weight (in a weighted network) or one in the case of an unweighted  
            network.
        '''
        arr = self.networkx2ei(g)
        adj = np.zeros((self.num_nodes, self.num_nodes))
        for i in range(0, arr.shape[1]):
            p1 = int(arr[0, i])
            p2 = int(arr[1, i])
            if g.get_edge_data(p1, p2) == {}:
                w = 1.0
            else:
                w = g[p1][p2]["weight"]
            adj[p1][p2] = w
            if not nx.is_directed(g):
                adj[int(p2)][int(p1)] = arr[2, i]
        return adj
    def graph_difference(self, g1, g2):
        '''
            Calculate difference between graphs.
        '''
        self.num_nodes = max(g1.number_of_nodes(), g2.number_of_nodes())
        A1 = self.networkx2adj(g1) # get adjacency of 1st graph
        A2 = self.networkx2adj(g2) # get adjacency of 2nd graph
        val1, vec = np.linalg.eig(A1) # get 1st set of eigenvalues
        val2, vec = np.linalg.eig(A2) # get 2nd set of eigenvalues
        eig1 = val1.real.tolist()
        eig2 = val2.real.tolist()
        # Add zeros to smaller of two lists to complete difference calculation
        if len(eig1) < len(eig2):
            while len(eig1) < len(eig2):
                eig1.append(0)
        else:
            if len(eig1) > len(eig2):
                while len(eig1) > len(eig2):
                    eig2.append(0)
        # order lists to compare i-th largest eigenvalues at each step
        eig1.sort()
        eig2.sort()
        sm = 0
        for i in range(0, len(eig1)):
            # get squared difference between aligned eigenvalues
            sm += (eig1[i] - eig2[i]) ** 2
        diff = sqrt(sm)
        return diff

class laplacian_spectral_difference():
    def __init__(self): 
        super(laplacian_spectral_difference, self).__init__()
        # https://www.sciencedirect.com/science/article/pii/S0031320308000927?via%3Dihub --> use Laplacian
        '''
            Get difference between spectrum of laplacian based on adjacency matrices.
        '''
    def networkx2ei(self, g):
        '''
            Convert a graph in networkx format to an edge index of shape (2, number_of_edges) where two points would be connected
            if they are in different rows but the same column.
        '''
        ei = [e for e in g.edges]
        l1 = []
        l2 = []
        ws = []
        for i in range(0, len(ei)):
            p1 = int(ei[i][0])
            p2 = int(ei[i][1])
            l1.append(p1)
            l2.append(p2)
            if g.get_edge_data(p1, p2) == {}:
                w = 1.0
            else:
                w = g[p1][p2]["weight"]
            ws.append(w)
        return np.array([l1, l2, ws])
    def networkx2adj(self, g):
        '''
            Convert a graph in the networkx format to an adjacency matrix of size (number_of_nodes x number_of_nodes).
            A zero value in spot (i, j) indicates an edge doesn't exist between nodes i and j. When an edge exists, it will be denoted by
            a positive value in spot (i, j). This value will either be the weight (in a weighted network) or one in the case of an unweighted  
            network.
        '''
        arr = self.networkx2ei(g)
        adj = np.zeros((self.num_nodes, self.num_nodes))
        for i in range(0, arr.shape[1]):
            p1 = int(arr[0, i])
            p2 = int(arr[1, i])
            if g.get_edge_data(p1, p2) == {}:
                w = 1.0
            else:
                w = g[p1][p2]["weight"]
            adj[p1][p2] = w
            if not nx.is_directed(g):
                adj[int(p2)][int(p1)] = arr[2, i]
        return adj
    def graph2Laplacian(self, g):
        '''
            Convert the adjacency matrix of a graph to a Laplacian
        '''
        a = self.networkx2adj(g) # get the adjacency matrix from the graph
        L = scipy.sparse.csgraph.laplacian(a, normed=False, symmetrized=False) # convert adjacency to Laplacian
        return L
    def graph_difference(self, g1, g2):
        '''
            Calculate the differences
        '''
        self.num_nodes = max(g1.number_of_nodes(), g2.number_of_nodes())
        # get graph laplacians
        L1 = self.graph2Laplacian(g1)
        L2 = self.graph2Laplacian(g2)
        # get eigenvalues
        val1, vec = np.linalg.eig(L1)
        val2, vec = np.linalg.eig(L2)
        eig1 = val1.real.tolist()
        eig2 = val2.real.tolist()
        # Add zeros to smaller of two lists to complete difference calculation
        if len(eig1) < len(eig2):
            while len(eig1) < len(eig2):
                eig1.append(0)
        else:
            if len(eig1) > len(eig2):
                while len(eig1) > len(eig2):
                    eig2.append(0)
        # sort eigenvalues to compare i-th largest at each step
        eig1.sort()
        eig2.sort()
        sm = 0
        # calculate squared difference of eigenvalues at the same position
        for i in range(0, len(eig1)):
            sm += (eig1[i] - eig2[i]) ** 2
        diff = sqrt(sm)
        return diff
        
class snlaplacian_spectral_difference():
    def __init__(self): 
        super(snlaplacian_spectral_difference, self).__init__()
        '''
            Get difference between spectrum of symmetric normalized laplacian based on adjacency matrices.
        '''
        # https://www.sciencedirect.com/science/article/pii/S0031320308000927?via%3Dihub --> use Laplacian
    def networkx2ei(self, g):
        '''
            Convert a graph in networkx format to an edge index of shape (2, number_of_edges) where two points would be connected
            if they are in different rows but the same column.
        '''
        ei = [e for e in g.edges]
        l1 = []
        l2 = []
        ws = []
        for i in range(0, len(ei)):
            p1 = int(ei[i][0])
            p2 = int(ei[i][1])
            l1.append(p1)
            l2.append(p2)
            if g.get_edge_data(p1, p2) == {}:
                w = 1.0
            else:
                w = g[p1][p2]["weight"]
            ws.append(w)
        return np.array([l1, l2, ws])
    def networkx2adj(self, g):
        '''
            Convert a graph in the networkx format to an adjacency matrix of size (number_of_nodes x number_of_nodes).
            A zero value in spot (i, j) indicates an edge doesn't exist between nodes i and j. When an edge exists, it will be denoted by
            a positive value in spot (i, j). This value will either be the weight (in a weighted network) or one in the case of an unweighted  
            network.
        '''
        arr = self.networkx2ei(g)
        adj = np.zeros((self.num_nodes, self.num_nodes))
        for i in range(0, arr.shape[1]):
            p1 = int(arr[0, i])
            p2 = int(arr[1, i])
            if g.get_edge_data(p1, p2) == {}:
                w = 1.0
            else:
                w = g[p1][p2]["weight"]
            adj[p1][p2] = w
            if not nx.is_directed(g):
                adj[int(p2)][int(p1)] = arr[2, i]
        return adj
    def graph2Laplacian(self, g):
        '''
            Convert networkx graph to symmetric normalized Laplacian
        '''
        a = self.networkx2adj(g) # convert graph to adjacnecy
        L = scipy.sparse.csgraph.laplacian(a, normed=True, symmetrized=True) # convert to appropriate Laplacian
        return L
    def graph_difference(self, g1, g2):
        '''
            Calculate the differences
        '''
        self.num_nodes = max(g1.number_of_nodes(), g2.number_of_nodes())
        # get Laplacians
        L1 = self.graph2Laplacian(g1)
        L2 = self.graph2Laplacian(g2)
        # get eigenvalues of Laplacians
        val1, vec = np.linalg.eig(L1)
        val2, vec = np.linalg.eig(L2)
        eig1 = val1.real.tolist()
        eig2 = val2.real.tolist()
        # add zeros to ensure eigenvalue lists are the same size
        if len(eig1) < len(eig2):
            while len(eig1) < len(eig2):
                eig1.append(0)
        else:
            if len(eig1) > len(eig2):
                while len(eig1) > len(eig2):
                    eig2.append(0)
        # sort eigenvalues
        eig1.sort()
        eig2.sort()
        sm = 0
        # compare squared differences of i-th largest eigenvalues at each step
        for i in range(0, len(eig1)):
            sm += (eig1[i] - eig2[i]) ** 2
        diff = sqrt(sm)
        return diff
# https://www.dsaproblem.com/solution/graph-theory-problem/implement-an-algorithm-to-calculate-the-average-path-length-in-a-directed-graph
class averagepath_difference():
    def __init__(self): 
        super(averagepath_difference, self).__init__()
        '''
            Calculate the difference between graph averagepaths.
        '''
    def dir_avg_path(self, n, graph):
        '''
            get the directed averagepath of a graph
        '''
        dist = [[float('inf')] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i == j:
                    dist[i][j] = 0
                elif graph[i][j] == 1:
                    dist[i][j] = 1
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    dist[i][j] = min(dist[i][j], dist[i][k] + dist[k][j])
        total_path_length = 0
        count = 0
        for i in range(n):
            for j in range(n):
                if i != j and dist[i][j] != float('inf'):
                    total_path_length += dist[i][j]
                    count += 1
        if n <= 1 or count == 0:
            return 0.00 
        return round(total_path_length / (n * (n - 1)), 2)
    def networkx2ei(self, g):
        '''
            Convert a graph in networkx format to an edge index of shape (2, number_of_edges) where two points would be connected
            if they are in different rows but the same column.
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
    def networkx2adj(self, g):
        '''
            Convert a graph in the networkx format to an adjacency matrix of size (number_of_nodes x number_of_nodes).
            A zero value in spot (i, j) indicates an edge doesn't exist between nodes i and j. When an edge exists, it will be denoted by
            a positive value in spot (i, j). This value will either be the weight (in a weighted network) or one in the case of an unweighted  
            network.
        '''
        arr = self.networkx2ei(g)
        adj = np.zeros((g.number_of_nodes(), g.number_of_nodes()))
        for i in range(0, arr.shape[1]):
            p1 = arr[0, i]
            p2 = arr[1, i]
            w = g[p1][p2]["weight"]
            adj[int(p1)][int(p2)] = w
        return adj
    def dir_avg_avg_path(self, G):
        avg = self.dir_avg_path(G.number_of_nodes(), self.networkx2adj(G))
        return avg
    def avg_avg_path(self, G):
        avg = 0
        ne = G.number_of_edges()
        A = list((G.subgraph(c) for c in nx.connected_components(G)))
        for C in A:
            curr = nx.average_shortest_path_length(C, weight='weight')
            w = C.number_of_edges() / ne
            avg += curr * w
        return avg
    def graph_difference(self, g1, g2):
        # diff = abs(nx.average_shortest_path_length(g1) - nx.average_shortest_path_length(g2))
        if not nx.is_directed(g1):
            a1 = self.avg_avg_path(g1)
        else:
            a1 = self.dir_avg_avg_path(g1)
        if not nx.is_directed(g2):
            a2 = self.avg_avg_path(g2)
        else:
            a2 = self.dir_avg_avg_path(g2)
        diff = abs(a1 - a2)
        return diff

class clustering_difference():
    def __init__(self): 
        super(clustering_difference, self).__init__()
        '''
            Get difference of average clustering of two graphs
        '''
    def graph_difference(self, g1, g2):
        '''
            calculate graph differences
        '''
        diff = abs(nx.average_clustering(g1) - nx.average_clustering(g2))
        return diff
        
class diameter_difference():
    def __init__(self): 
        super(diameter_difference, self).__init__()
        '''
            get differences of diameters of graphs
        '''
    def avg_diameter(self, G):
        '''
            get average diameters of connected clusters
        '''
        avg = 0
        ne = G.number_of_edges()
        A = list((G.subgraph(c) for c in nx.connected_components(G)))
        for C in A:
            curr = nx.diameter(C, weight='weight')
            w = C.number_of_edges() / ne
            avg += curr * w
        return avg
    def dir_avg_diameter(self, G):
        '''
            get average diametes of connected clusters in directed graph
        '''
        A = list((G.subgraph(c) for c in nx.connected_components(G)))
        avg = 0
        ne = G.number_of_edges()
        for C in A:
            if nx.is_strongly_connected(C):
                curr = nx.diameter(C, weight='weight')
                w = C.number_of_edges() / ne
                avg += curr * w
        return avg
    def graph_difference(self, g1, g2):
        '''
            calculate graph differences
        '''
        # diff =  abs(nx.diameter(g1) - nx.diameter(g2))
        if not nx.is_directed(g1):
            a1 = self.avg_diameter(g1)
        else:
            a1 = self.dir_avg_diameter(g1)
        if not nx.is_directed(g2):
            a2 = self.avg_diameter(g2)
        else:
            a2 = self.dir_avg_diameter(g2)
        diff = abs(a1 - a2)
        return diff
        
class manhattan_adjacency_difference():
    def __init__(self): 
        super(manhattan_adjacency_difference, self).__init__()
        '''
            Get manhattan adjacency differences
        '''
    def networkx2ei(self, g):
        '''
            Convert a graph in networkx format to an edge index of shape (2, number_of_edges) where two points would be connected
            if they are in different rows but the same column.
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
    def networkx2adj(self, g):
        '''
            Convert a graph in the networkx format to an adjacency matrix of size (number_of_nodes x number_of_nodes).
            A zero value in spot (i, j) indicates an edge doesn't exist between nodes i and j. When an edge exists, it will be denoted by
            a positive value in spot (i, j). This value will either be the weight (in a weighted network) or one in the case of an unweighted  
            network.
        '''
        arr = self.networkx2ei(g)
        adj = np.zeros((g.number_of_nodes(), g.number_of_nodes()))
        for i in range(0, arr.shape[1]):
            p1 = arr[0, i]
            p2 = arr[1, i]
            adj[int(p1)][int(p2)] = arr[2, i]
            if not nx.is_directed(g):
                adj[int(p2)][int(p1)] = arr[2, i]
        return adj
    def graph_difference(self, graph1, graph2):
        '''
            get differences between graphs
        '''
        d = self.networkx2adj(graph1) - self.networkx2adj(graph2) # get adjacency difference
        diff = np.linalg.norm(d, 1) # normalize
        return diff
        
class canberra_adjacency_difference():
    def __init__(self): 
        super(canberra_adjacency_difference, self).__init__()
        '''
            get canberra adjacency differences
        '''
    def networkx2ei(self, g):
        '''
            Convert a graph in networkx format to an edge index of shape (2, number_of_edges) where two points would be connected
            if they are in different rows but the same column.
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
    def networkx2adj(self, g):
        '''
            Convert a graph in the networkx format to an adjacency matrix of size (number_of_nodes x number_of_nodes).
            A zero value in spot (i, j) indicates an edge doesn't exist between nodes i and j. When an edge exists, it will be denoted by
            a positive value in spot (i, j). This value will either be the weight (in a weighted network) or one in the case of an unweighted  
            network.
        '''
        arr = self.networkx2ei(g)
        adj = np.zeros((g.number_of_nodes(), g.number_of_nodes()))
        for i in range(0, arr.shape[1]):
            p1 = arr[0, i]
            p2 = arr[1, i]
            adj[int(p1)][int(p2)] = arr[2, i]
            if not nx.is_directed(g):
                adj[int(p2)][int(p1)] = arr[2, i]
        return adj
    def graph_difference(self, graph1, graph2):
        '''
            get graph differences
        '''
        array1 = self.networkx2adj(graph1).flatten()
        array2 = self.networkx2adj(graph2).flatten()
        diff = scipy.spatial.distance.canberra(array1, array2) # get canberra distance of arrays
        return diff

class jaccard_adjacency_difference():
    def __init__(self): 
        super(jaccard_adjacency_difference, self).__init__()
        '''
            get jaccard adjacency differences
        '''
    def networkx2ei(self, g):
        '''
            Convert a graph in networkx format to an edge index of shape (2, number_of_edges) where two points would be connected
            if they are in different rows but the same column.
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
    def networkx2adj(self, g):
        '''
            Convert a graph in the networkx format to an adjacency matrix of size (number_of_nodes x number_of_nodes).
            A zero value in spot (i, j) indicates an edge doesn't exist between nodes i and j. When an edge exists, it will be denoted by
            a positive value in spot (i, j). This value will either be the weight (in a weighted network) or one in the case of an unweighted  
            network.
        '''
        arr = self.networkx2ei(g)
        adj = np.zeros((g.number_of_nodes(), g.number_of_nodes()))
        for i in range(0, arr.shape[1]):
            p1 = arr[0, i]
            p2 = arr[1, i]
            adj[int(p1)][int(p2)] = arr[2, i]
            if not nx.is_directed(g):
                adj[int(p2)][int(p1)] = arr[2, i]
        return adj
    def graph_difference(self, graph1, graph2):
        '''
            calculate graph differences
        '''
        array1 = self.networkx2adj(graph1).flatten()
        array2 = self.networkx2adj(graph2).flatten()
        diff = scipy.spatial.distance.jaccard(array1, array2) # get jaccard difference of arrays
        return diff
    
class euclidean_adjacency_difference():
    def __init__(self): 
        super(euclidean_adjacency_difference, self).__init__()
        '''
            This fxn calculates the euclidean adjacency graph difference
        '''
    def networkx2ei(self, g):
        '''
            Convert a graph in networkx format to an edge index of shape (2, number_of_edges) where two points would be connected
            if they are in different rows but the same column.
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
    def networkx2adj(self, g):
        '''
            Convert a graph in the networkx format to an adjacency matrix of size (number_of_nodes x number_of_nodes).
            A zero value in spot (i, j) indicates an edge doesn't exist between nodes i and j. When an edge exists, it will be denoted by
            a positive value in spot (i, j). This value will either be the weight (in a weighted network) or one in the case of an unweighted  
            network.
        '''
        arr = self.networkx2ei(g)
        adj = np.zeros((g.number_of_nodes(), g.number_of_nodes()))
        for i in range(0, arr.shape[1]):
            p1 = arr[0, i]
            p2 = arr[1, i]
            adj[int(p1)][int(p2)] = arr[2, i]
            if not nx.is_directed(g):
                adj[int(p2)][int(p2)] = arr[2, i]
        return adj
    def graph_difference(self, graph1, graph2):
        '''
            get graph differences
        '''
        d = self.networkx2adj(graph1) - self.networkx2adj(graph2) # calculate the difference of two adjacencies
        diff = np.linalg.norm(d) # normalize the differences
        return diff

class deltacon_difference():
    def __init__(self): 
        super(deltacon_difference, self).__init__()
        ''' 
            This function can calculate the DELTACON difference between two graphs, or equivalently 1 - DELTACON(graph1, graph2) as this function calculates graph simularity on a range 0 (non-similarity) to 1 (similarity). Thus, a returned value of 0 indicates identical graphs while a similarity of 1 indicates different graphs. This metric requires a node mapping (IE node 1 in graph 1 is equivalent to node 1 in graph 2).
        '''
    def Partition(self, num, size):
    	'''
    	randomly divide size nodes into num groups
    	'''
    	partitions={}
    	nodes=[x for x in range(1, size+1)]
    	group_size=int(size/num)
    	
    	#original way of partitions
    	for i in range(num-1):
    		partitions[i]=[]
    		for j in range(group_size):
    			node=random.choice(nodes)
    			nodes.remove(node)
    			partitions[i].append(node)
    	partitions[num-1]=nodes[:]
    	return partitions
    def Partition2e(self, partitions, size):
    	'''
    	change partition into e vector
    	size is the dimension n
    	'''
    	e={}
    	for i in range(len(partitions)):
    		e[i]=[]
    		for j in range(1, size+1):
    			if j in partitions[i]:
    				e[i].append(1.0)
    			else:
    				e[i].append(0.0)
    	return e
    def InverseMatrix(self, A, partitions):
        num=len(partitions)		#the number of partition
        I=identity(A.shape[0])          #identity matirx
        D=diags(sum(A)).toarray()  #diagonal degree matrix
        c1=trace(D)+2
        c2=trace(square(D))-1
        h_h=sqrt((-c1+sqrt(c1*c1+4*c2))/(8*c2))
        a=4*h_h*h_h/(1-4*h_h*h_h)
        c=2*h_h/(1-4*h_h*h_h)
        M=c*A-a*D
        for i in range(num):
            inv=np.array([partitions[i][:]]).T
            mat=np.array([partitions[i][:]]).T
            power=1
            while amax(M)>10**(-9) and power<10:
                mat=M.dot(mat)
                inv+=mat
                power+=1
            if i==0:
                MatrixR=inv
            else:
                MatrixR=concatenate((MatrixR, inv), axis=1)
        S=csc_matrix(MatrixR)
        return S
    def networkx2ei(self, g):
        '''
            Convert a graph in networkx format to an edge index of shape (2, number_of_edges) where two points would be connected
            if they are in different rows but the same column.
        '''
        ei = [e for e in g.edges]
        l1 = []
        l2 = []
        ws = []
        for i in range(0, len(ei)):
            p1 = int(ei[i][0])
            p2 = int(ei[i][1])
            l1.append(p1)
            l2.append(p2)
            if g.get_edge_data(p1, p2) == {}:
                w = 1.0
            else:
                w = g[p1][p2]["weight"]
            ws.append(w)
        return np.array([l1, l2, ws])
    def networkx2adj(self, g):
        '''
            Convert a graph in the networkx format to an adjacency matrix of size (number_of_nodes x number_of_nodes).
            A zero value in spot (i, j) indicates an edge doesn't exist between nodes i and j. When an edge exists, it will be denoted by
            a positive value in spot (i, j). This value will either be the weight (in a weighted network) or one in the case of an unweighted  
            network.
        '''
        arr = self.networkx2ei(g)
        adj = np.zeros((self.num_nodes, self.num_nodes))
        for i in range(0, arr.shape[1]):
            p1 = int(arr[0, i])
            p2 = int(arr[1, i])
            if g.get_edge_data(p1, p2) == {}:
                w = 1.0
            else:
                w = g[p1][p2]["weight"]
            adj[p1][p2] = w
            if not nx.is_directed(g):
                adj[int(p2)][int(p1)] = arr[2, i]
        return adj
    def Similarity(self, graph1, graph2):
        '''
            Calculate the similarity between two graphs based on the DELTACON similarity.
        '''
        A1 = self.networkx2adj(graph1)
        A2 = self.networkx2adj(graph2)
        size=A1.shape[0]
        gr1 = ig.Graph.from_networkx(graph1)
        gr1.to_undirected()
        partitions=gr1.community_infomap()
        e=self.Partition2e(partitions, size)
        g=len(partitions)
        S1=self.InverseMatrix(A1, e)
        S2=self.InverseMatrix(A2, e)
        d=0
        for i in range(size):
            for j in range(g):
                    d+=(sqrt(S1[i,j])-sqrt(S2[i,j]))**2
        d=sqrt(d)
        sim=1/(1+d)
        return sim
    def graph_difference(self, graph1, graph2):
        '''
            To calculate difference, we subtract the similarity from one as the similarity may take a value on the zero to one range.
            The closer to one, the more different these two graphs will be. The closer to zero, the more similar.
        '''
        self.num_nodes = max(graph1.number_of_nodes(), graph2.number_of_nodes())
        diff = 1 - self.Similarity(graph1, graph2)
        return diff

class nlsd_difference():
    def __init__(self): 
        super(nlsd_difference, self).__init__()
    def graph_difference(self, g1, g2):
        desc1 = netlsd.heat(g1) # compute the signature
        desc2 = netlsd.heat(g2)
        distance = netlsd.compare(desc1, desc2) # compare the signatures using l2 distance
        return distance

class network_portrait_divergence():
    def __init__(self, weighted=True): 
        super(network_portrait_divergence, self).__init__()
        '''
            This graph calculates the Network Portrait Divergence between two graphs, a method of judging the difference between two graphs 
            without requiring a known node mapping. This divergence can take into account whether a graph is weighted or unweighted; the graphs
            are assumed to be weighted unless specified.
        '''
        self.weighted = weighted
    def portrait(self, graph):
        """Return matrix B where B[i,j] is the number of starting nodes in graph
        with j nodes in shell i.
        
        If this function is too slow, consider portrait_cpp() instead.
        """
        dia = nx.diameter(graph)
        N = graph.number_of_nodes()
        # B indices are 0...dia x 0...N-1:
        B = np.zeros((dia+1,N)) 
        max_path = 1
        adj = graph.adj
        for starting_node in graph.nodes():
            nodes_visited = {starting_node:0}
            search_queue = [starting_node]
            d = 1
            while search_queue:
                next_depth = []
                extend = next_depth.extend
                for n in search_queue:
                    l = [i for i in adj[n] if i not in nodes_visited] 
                    extend(l)
                    for j in l:
                        nodes_visited[j] = d
                search_queue = next_depth
                d += 1
            node_distances = nodes_visited.values()
            max_node_distances = max(node_distances)
            curr_max_path = max_node_distances
            if curr_max_path > max_path:
                max_path = curr_max_path
            # build individual distribution:
            dict_distribution = dict.fromkeys(node_distances, 0)
            for d in node_distances:
                dict_distribution[d] += 1
            # add individual distribution to matrix:
            for shell,count in dict_distribution.items():
                B[shell][count] += 1  
            # HACK: count starting nodes that have zero nodes in farther shells
            max_shell = dia
            while max_shell > max_node_distances:
                B[max_shell][0] += 1
                max_shell -= 1
        return B[:max_path+1,:]
    
    def weighted_portrait(self, G, paths=None, binedges=None):
        """Compute weighted portrait of G, using Dijkstra's algorithm for finding
        shortest paths. G is a networkx object.
        Return matrix B where B[i,j] is the number of starting nodes in graph with
        j nodes at distance d_i <  d < d_{i+1}.
        """
        # all pairs path lengths
        if paths is None:
            paths = list(nx.all_pairs_dijkstra_path_length(G))
        if binedges is None:
            unique_path_lengths  = _get_unique_path_lengths(G, paths=paths)
            sampled_path_lengths = np.percentile(unique_path_lengths, np.arange(0, 101, 1))
        else:
            sampled_path_lengths = binedges
        UPL = np.array(sampled_path_lengths)
        l_s_v = []
        for i,(s,dist_dict) in enumerate(paths):
            distances = np.array(list(dist_dict.values()))
            s_v,e = np.histogram(distances, bins=UPL)
            l_s_v.append(s_v)
        M = np.array(l_s_v)
        B = np.zeros((len(UPL)-1, G.number_of_nodes()+1))
        for i in range(len(UPL)-1):
            col = M[:,i] # ith col = numbers of nodes at d_i <= distance < d_i+1
            for n,c in Counter(col).items():
                B[i,n] += c
        return B
    
    def _get_unique_path_lengths(self, graph, paths=None):
        if paths is None:
            paths = list(nx.all_pairs_dijkstra_path_length(graph))
        unique_path_lengths = set()
        for starting_node,dist_dict in paths:
            unique_path_lengths |= set(dist_dict.values())
        unique_path_lengths = sorted(list(unique_path_lengths))
        return unique_path_lengths
    
    def pad_portraits_to_same_size(self, B1, B2):
        """Make sure that two matrices are padded with zeros and/or trimmed of
        zeros to be the same dimensions.
        """
        ns,ms = B1.shape
        nl,ml = B2.shape
        # Bmats have N columns, find last *occupied* column and trim both down:
        lastcol1 = max(np.nonzero(B1)[1])
        lastcol2 = max(np.nonzero(B2)[1])
        lastcol = max(lastcol1,lastcol2)
        B1 = B1[:,:lastcol+1]
        B2 = B2[:,:lastcol+1]
        BigB1 = np.zeros((max(ns,nl), lastcol+1))
        BigB2 = np.zeros((max(ns,nl), lastcol+1))
        BigB1[:B1.shape[0],:B1.shape[1]] = B1
        BigB2[:B2.shape[0],:B2.shape[1]] = B2
        return BigB1, BigB2
    
    def _graph_or_portrait(self, X):
        """Check if X is a nx (di)graph. If it is, get its portrait. Otherwise
        assume it's a portrait and just return it.
        """
        if isinstance(X, (nx.Graph, nx.DiGraph)):
            return portrait(X)
        return X
    
    def portrait_divergence(self, G, H):
        """Compute the network portrait divergence between graphs G and H."""
        BG = self._graph_or_portrait(G)
        BH = self._graph_or_portrait(H)
        BG, BH = self.pad_portraits_to_same_size(BG,BH)
        L, K = BG.shape
        V = np.tile(np.arange(K),(L,1))
        XG = BG*V / (BG*V).sum()
        XH = BH*V / (BH*V).sum()
        # flatten distribution matrices as arrays:
        P = XG.ravel()
        Q = XH.ravel()
        # lastly, get JSD:
        M = 0.5*(P+Q)
        KLDpm = entropy(P, M, base=2)
        KLDqm = entropy(Q, M, base=2)
        JSDpq = 0.5*(KLDpm + KLDqm)
        return JSDpq
    
    def portrait_divergence_weighted(self, G, H, bins=None, binedges=None):
        """Network portrait divergence between two weighted graphs.
        
        bins = width of bins in percentiles
        binedges = vector of bin edges
        bins and binedges are mutually exclusive
        """
        # get joint binning:
        paths_G = list(nx.all_pairs_dijkstra_path_length(G))
        paths_H = list(nx.all_pairs_dijkstra_path_length(H))
        # get bin_edges in common for G and H:
        if binedges is None:
            if bins is None:
                bins = 1
            UPL_G = set(self._get_unique_path_lengths(G, paths=paths_G))
            UPL_H = set(self._get_unique_path_lengths(H, paths=paths_H))
            unique_path_lengths = sorted(list(UPL_G | UPL_H))
            binedges = np.percentile(unique_path_lengths, np.arange(0, 101, bins))
        # get weighted portraits:
        BG = self.weighted_portrait(G, paths=paths_G, binedges=binedges)
        BH = self.weighted_portrait(H, paths=paths_H, binedges=binedges)
        return self.portrait_divergence(BG, BH)

    def graph_difference(self, graph1, graph2):
        '''
            This function returns the weighted difference between two graphs if specified, or otherwise, the unweighted.
        '''
        if self.weighted:
            diff = self.portrait_divergence_weighted(graph1, graph2)
        else:
            diff = self.portrait_divergence(graph1, graph2)
        return diff

@numba.njit
def draw_bootstrap_sample(data):
    """Draw a bootstrap sample from a 1D data set."""
    return np.random.choice(data, size=1)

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
    
@numba.njit
def val_gteq(val, bound):
    '''
        Return 1 if value is greater than or equal to bound
    '''
    if val >= bound:
        s = 1
    else:
        s = 0
    return s

@numba.njit(parallel=True)
def calc_stat(og_diff, new_diffs):
    '''
        calculate the number of times the differences of the randomized graphs are at least as large as the original difference
    '''
    s = 0
    for i in numba.prange(len(new_diffs)):
        s += val_gteq(new_diffs[i], og_diff)
    return s