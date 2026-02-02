import networkx as nx
import numpy as np
import torch
import torch_geometric
from torch_geometric.nn import Linear, global_mean_pool, global_max_pool, global_add_pool
from sklearn.metrics import mean_squared_error
from .stat_functions import draw_bootstrap_sample, snlaplacian_spectral_difference, laplacian_spectral_difference, basic_spectral_difference, canberra_adjacency_difference, jaccard_adjacency_difference, manhattan_adjacency_difference, averagepath_difference, clustering_difference, deltacon_difference, nlsd_difference, network_portrait_divergence, diameter_difference, euclidean_adjacency_difference
from torch.nn import functional as F
import optuna
import torch.optim as optim
from torch_geometric.utils import to_dense_adj, get_laplacian, add_self_loops, to_networkx, coalesce, unbatch
import os
from scipy.optimize import minimize
from scipy.integrate import solve_ivp, odeint
from scipy.optimize import minimize
from tqdm import tqdm
import pandas as pd
from sklearn.metrics import mean_squared_error
import scipy
from torch import Tensor
from torch.nn import Parameter
import typing
from typing import Optional, Tuple, Union
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.nn.inits import glorot, zeros
from torch_geometric.typing import (
    Adj,
    NoneType,
    OptTensor,
    PairTensor,
    SparseTensor,
    torch_sparse,
)
from torch_geometric.utils import (
    add_self_loops,
    is_torch_sparse_tensor,
    remove_self_loops,
    softmax,
)
from torch_geometric.utils.sparse import set_sparse_value

if typing.TYPE_CHECKING:
    from typing import overload
else:
    from torch.jit import _overload_method as overload

class GATv2Conv(MessagePassing):
    def __init__(
        self,
        in_channels: Union[int, Tuple[int, int]],
        out_channels: int,
        heads: int = 1,
        concat: bool = True,
        negative_slope: float = 0.2,
        dropout: float = 0.0,
        add_self_loops: bool = True,
        edge_dim: Optional[int] = None,
        fill_value: Union[float, Tensor, str] = 'mean',
        bias: bool = True,
        share_weights: bool = False,
        residual: bool = False,
        l0 = 0,
        **kwargs,
    ):
        super().__init__(node_dim=0, **kwargs)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.negative_slope = negative_slope
        self.dropout = dropout
        self.add_self_loops = add_self_loops
        self.edge_dim = edge_dim
        self.fill_value = fill_value
        self.residual = residual
        self.share_weights = share_weights
        self.l0 = l0
        self.sig = torch.nn.Sigmoid()
        self.hardtanh = torch.nn.Hardtanh(0,1)
        self.gamma = -0.1
        self.zeta = 1.1
        self.bta = 0.66
        self.eps = 1e-20
        self.const1 = self.bta*np.log(-self.gamma/self.zeta + self.eps)
        self.leaky_relu = torch.nn.LeakyReLU(0.2)
        self.loss = 0
        if isinstance(in_channels, int):
            self.lin_l = Linear(in_channels, heads * out_channels, bias=bias,
                                weight_initializer='glorot')
            if share_weights:
                self.lin_r = self.lin_l
            else:
                self.lin_r = Linear(in_channels, heads * out_channels,
                                    bias=bias, weight_initializer='glorot')
        else:
            self.lin_l = Linear(in_channels[0], heads * out_channels,
                                bias=bias, weight_initializer='glorot')
            if share_weights:
                self.lin_r = self.lin_l
            else:
                self.lin_r = Linear(in_channels[1], heads * out_channels,
                                    bias=bias, weight_initializer='glorot')

        self.att = Parameter(torch.empty(1, heads, out_channels))

        if edge_dim is not None:
            self.lin_edge = Linear(edge_dim, heads * out_channels, bias=False,
                                   weight_initializer='glorot')
        else:
            self.lin_edge = None

        # The number of output channels:
        total_out_channels = out_channels * (heads if concat else 1)

        if residual:
            self.res = Linear(
                in_channels
                if isinstance(in_channels, int) else in_channels[1],
                total_out_channels,
                bias=False,
                weight_initializer='glorot',
            )
        else:
            self.register_parameter('res', None)

        if bias:
            self.bias = Parameter(torch.empty(total_out_channels))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()
    
    def reset_parameters(self):
        super().reset_parameters()
        self.lin_l.reset_parameters()
        self.lin_r.reset_parameters()
        if self.lin_edge is not None:
            self.lin_edge.reset_parameters()
        if self.res is not None:
            self.res.reset_parameters()
        glorot(self.att)
        zeros(self.bias)

    @overload
    def forward(
        self,
        x: Union[Tensor, PairTensor],
        edge_index: Adj,
        edge_attr: OptTensor = None,
        return_attention_weights: NoneType = None,
    ) -> Tensor:
        pass

    @overload
    def forward(  # noqa: F811
        self,
        x: Union[Tensor, PairTensor],
        edge_index: Tensor,
        edge_attr: OptTensor = None,
        return_attention_weights: bool = None,
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        pass

    @overload
    def forward(  # noqa: F811
        self,
        x: Union[Tensor, PairTensor],
        edge_index: SparseTensor,
        edge_attr: OptTensor = None,
        return_attention_weights: bool = None,
    ) -> Tuple[Tensor, SparseTensor]:
        pass
        
    def forward(  # noqa: F811
        self,
        x: Union[Tensor, PairTensor],
        edge_index: Adj,
        edge_attr: OptTensor = None,
        return_attention_weights: Optional[bool] = None,
    ) -> Union[
            Tensor,
            Tuple[Tensor, Tuple[Tensor, Tensor]],
            Tuple[Tensor, SparseTensor],
    ]:
        H, C = self.heads, self.out_channels

        res: Optional[Tensor] = None

        x_l: OptTensor = None
        x_r: OptTensor = None
        if isinstance(x, Tensor):
            assert x.dim() == 2

            if self.res is not None:
                res = self.res(x)

            x_l = self.lin_l(x).view(-1, H, C)
            if self.share_weights:
                x_r = x_l
            else:
                x_r = self.lin_r(x).view(-1, H, C)
        else:
            x_l, x_r = x[0], x[1]
            assert x[0].dim() == 2

            if x_r is not None and self.res is not None:
                res = self.res(x_r)

            x_l = self.lin_l(x_l).view(-1, H, C)
            if x_r is not None:
                x_r = self.lin_r(x_r).view(-1, H, C)

        assert x_l is not None
        assert x_r is not None

        if self.add_self_loops:
            if isinstance(edge_index, Tensor):
                num_nodes = x_l.size(0)
                if x_r is not None:
                    num_nodes = min(num_nodes, x_r.size(0))
                edge_index, edge_attr = remove_self_loops(
                    edge_index, edge_attr)
                edge_index, edge_attr = add_self_loops(
                    edge_index, edge_attr, fill_value=self.fill_value,
                    num_nodes=num_nodes)
            elif isinstance(edge_index, SparseTensor):
                if self.edge_dim is None:
                    edge_index = torch_sparse.set_diag(edge_index)
                else:
                    raise NotImplementedError(
                        "The usage of 'edge_attr' and 'add_self_loops' "
                        "simultaneously is currently not yet supported for "
                        "'edge_index' in a 'SparseTensor' form")

        # edge_updater_type: (x: PairTensor, edge_attr: OptTensor)
        alpha = self.edge_updater(edge_index, x=(x_l, x_r),
                                  edge_attr=edge_attr)
        self.loss = self.get_loss2(alpha[:,0]).sum()
        if self.l0 != 0:
            if self.training:
                alpha = self.l0_train(alpha)
            else:
                alpha = self.l0_test(alpha)
        # propagate_type: (x: PairTensor, alpha: Tensor)
        out = self.propagate(edge_index, x=(x_l, x_r), alpha=alpha)

        if self.concat:
            out = out.view(-1, self.heads * self.out_channels)
        else:
            out = out.mean(dim=1)

        if res is not None:
            out = out + res

        if self.bias is not None:
            out = out + self.bias

        if isinstance(return_attention_weights, bool):
            if isinstance(edge_index, Tensor):
                if is_torch_sparse_tensor(edge_index):
                    # TODO TorchScript requires to return a tuple
                    adj = set_sparse_value(edge_index, alpha)
                    return out, (adj, alpha), self.loss
                else:
                    return out, (edge_index, alpha), self.loss
            elif isinstance(edge_index, SparseTensor):
                return out, edge_index.set_value(alpha, layout='coo'), self.loss
        else:
            return out, self.loss

    def l0_train(self, logAlpha):
        U = torch.rand(logAlpha.size()).type_as(logAlpha) + self.eps
        s = self.sig((torch.log(U / (1 - U)) + logAlpha) / self.bta)
        s_bar = s * (self.zeta - self.gamma) + self.gamma
        mask = F.hardtanh(s_bar, 0, 1)
        return mask
    
    def l0_test(self, logAlpha):
        s = self.sig(logAlpha/self.bta)
        s_bar = s * (self.zeta - self.gamma) + self.gamma
        mask = F.hardtanh(s_bar, 0, 1)
        return mask
    
    def get_loss2(self, logAlpha):
        return self.sig(logAlpha - self.const1)

    def edge_update(self, x_j: Tensor, x_i: Tensor, edge_attr: OptTensor,
                    index: Tensor, ptr: OptTensor,
                    dim_size: Optional[int]) -> Tensor:
        x = x_i + x_j

        if edge_attr is not None:
            if edge_attr.dim() == 1:
                edge_attr = edge_attr.view(-1, 1)
            assert self.lin_edge is not None
            edge_attr = self.lin_edge(edge_attr)
            edge_attr = edge_attr.view(-1, self.heads, self.out_channels)
            x = x + edge_attr

        x = F.leaky_relu(x, self.negative_slope)
        alpha = (x * self.att).sum(dim=-1)
        alpha = softmax(alpha, index, ptr, dim_size)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        return alpha

    def message(self, x_j: Tensor, alpha: Tensor) -> Tensor:
        return x_j * alpha.unsqueeze(-1)

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}({self.in_channels}, '
                f'{self.out_channels}, heads={self.heads})')

def eig_vals(edge_index, weights, num_nodes):
    w = torch.tensor(weights, dtype=torch.float64)
    ei, w = add_self_loops(edge_index, w, fill_value=1.0, num_nodes=num_nodes)
    lap_indicis, lap_values = get_laplacian(ei, w, normalization='sym', num_nodes=num_nodes)
    norm_L = torch.sparse_coo_tensor(lap_indicis, lap_values.squeeze(), size=(num_nodes, num_nodes)).to_dense()
    try:
        ev = torch.linalg.eigvalsh(norm_L) # eigvalsh or eigvals
    except:
        ev = torch.linalg.eigvals(norm_L)
    return ev
def compute_spectral_topo_loss(before_eig_vals, after_eig_vals):
    spectral_topo_loss = 0
    k = min(before_eig_vals.shape[0], after_eig_vals.shape[0])
    for i in range(0, k): # for each graph
        spectral_topo_loss -= torch.pow(after_eig_vals[i]-before_eig_vals[i], 2).sum()
    return spectral_topo_loss
def get_met_calc(metric):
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
def get_all_met_diff(g1, g2, out_ty='torch'):
    metrics = ['NPD', 'averagepath', 'clustering', 'diameter', 
                'euclidean_adjacency', 'manhattan_adjacency', 
                'jaccard_adjacency', 'canberra_adjacency', 
                'laplacian_spectral', 'symmetric_normalized_laplacian_spectral', 
                'basic_spectral']
    lst = []
    for metric in metrics:
        met_calc = get_met_calc(metric)
        curr = [met_calc.graph_difference(g1, g2)]
        lst.append(curr)
    lst = np.array(lst)
    if out_ty == 'torch':
        lst = torch.tensor(lst, dtype=torch.float32)
    return lst
class SGAT(torch.nn.Module):
    def __init__(self, num_features1, heads1, hidden_channels1,
                 num_features2, heads2, hidden_channels2, metric_calc,
                 nn1, nn2, ne1, ne2, dir1, dir2, model_ty='CISGAT', l0=0
                ):
        super(SGAT, self).__init__()
        self.gat_layers1 = torch.nn.ModuleList()
        num_layers = 1
        for i in range(0, num_layers):
            if i == 0:
                conv = GATv2Conv(num_features1, hidden_channels1, heads1, l0=l0)
            else:
                conv = GATv2Conv(hidden_channels1 * heads1, hidden_channels1, heads1, l0=l0)
            self.gat_layers1.append(conv)
        self.gat_layers2 = torch.nn.ModuleList()
        for i in range(0, num_layers):
            if i == 0:
                conv = GATv2Conv(num_features2, hidden_channels2, heads2, l0=l0)
            else:
                conv = GATv2Conv(hidden_channels2 * heads2, hidden_channels2, heads2, l0=l0)
            self.gat_layers2.append(conv)
        self.num_layers = num_layers
        self.model_ty = model_ty
        self.metric_calc = metric_calc
        self.nn1 = nn1
        self.nn2 = nn2
        self.ne1 = ne1
        self.ne2 = ne2
        self.dir1 = dir1
        self.dir2 = dir2
    def masked_ei(self, ei, mask):
        m1 = torch.where(mask >= 0.5, True, False)
        edges = ei[:, m1]
        return edges
    def get_graph(self, ei, mask, nn, direc):
        edges = self.masked_ei(torch.tensor(ei, dtype=torch.int64), torch.tensor(mask, dtype=torch.float32)).numpy()
        if direc:
            gr = nx.DiGraph()
        else:
            gr = nx.Graph()
        gr.add_nodes_from([i for i in range(0, nn)])
        lst = []
        for i in range(0, ei.shape[1]):
            p1 = int(ei[0, i])
            p2 = int(ei[1, i])
            lst.append([p1, p2])
        gr.add_edges_from(lst)
        ei = np.array(lst)
        for i in range(0, ei.shape[1]):
            w = 1
            p1 = int(ei[i][0])
            p2 = int(ei[i][1])
            gr[p1][p2]["weight"] = float(w)
        return gr
    def forward(self, x1, edge_index1, x2, edge_index2):
        for lay in range(0, self.num_layers):
            res = self.gat_layers1[lay](x1, edge_index1, return_attention_weights=True)
            if lay == 0:
                self.al = res[1][1]
                self.ei = res[1][0].numpy()
                weight = self.al[:, 0].detach().numpy()
                if lay == 0:
                    self.alpha1 = weight.reshape((weight.shape[0],))
                if self.model_ty != 'GATv2':
                    self.loss1 = res[2]
            res = self.gat_layers2[lay](x2, edge_index2, return_attention_weights=True)
            if lay == 0:
                self.al = res[1][1]
                self.ei = res[1][0].numpy()
                weight = self.al[:, 0].detach().numpy()
                if lay == 0:
                    self.alpha2 = weight.reshape((weight.shape[0],))
                if self.model_ty != 'GATv2':
                    self.loss2 = res[2]
        mask1 = self.alpha1[0:self.ne1]
        mask2 = self.alpha2[0:self.ne2]
        g1 = self.get_graph(edge_index1, mask1, self.nn1, self.dir1)
        g2 = self.get_graph(edge_index2, mask2, self.nn2, self.dir2)
        diff = get_all_met_diff(g1, g2).requires_grad_()
        return diff
class model_best_params():
    def __init__(self, x1, x2, edge_index1, edge_index2, num_features1, num_features2, 
                 metric_calc, nn1, nn2, ne1, ne2, dir1, dir2, og_diff,
                 att_type='CISGAT', prior_params=dict()
                ): 
        super(model_best_params, self).__init__()
        self.x1 = x1
        self.x2 = x2
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.edge_index1 = edge_index1
        self.edge_index2 = edge_index2
        self.metric_calc = metric_calc
        self.nn1 = nn1
        self.nn2 = nn2
        self.ne1 = ne1
        self.ne2 = ne2
        self.dir1 = dir1
        self.dir2 = dir2
        self.og_diff = og_diff
        sampler = optuna.samplers.NSGAIISampler()
        self.study = optuna.create_study(directions=['minimize', 'minimize'], sampler=sampler)
        self.att_type = att_type
        self.prior_params = prior_params
    def objective(self, trial):
        keys = list(self.prior_params.keys())
        l0 = 0
        if 'hcs1' in keys:
            hidden_channel1 = self.prior_params['hcs1']
            hidden_channel2 = self.prior_params['hcs2']
            lr = self.prior_params['lrs']
            wd = self.prior_params['wds']
            head1 = self.prior_params['heads1']
            head2 = self.prior_params['heads2']
        else:
            hidden_channel1 = trial.suggest_int('hcs1', 4, 512)
            hidden_channel2 = trial.suggest_int('hcs2', 4, 512)
            lr = trial.suggest_float('lrs', 1e-5, 0.4)
            wd = trial.suggest_float('wds', 0, 5)
            head1 = trial.suggest_int('heads1', 1, 6)
            head2 = trial.suggest_int('heads2', 1, 6)
        if self.att_type == 'SGAT':
            l0 = trial.suggest_float('l0s', 0, 5)
        if self.att_type == 'CISGAT':
            if 'l0s' in keys:
                l0 = self.prior_params['l0s']
            else:
                l0 = trial.suggest_float('l0s', 0, 5)
            l1 = trial.suggest_float('l1s', 0, 5)
        num_epochs = 5 # Increase the number of epochs for better training
        model = SGAT(self.num_features1, head1, hidden_channel1, 
                     self.num_features2, head2, hidden_channel2,
                     self.metric_calc, self.nn1, self.nn2, self.ne1,
                     self.ne2, self.dir1, self.dir2, model_ty=self.att_type, l0=l0)
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
        criterion = torch.nn.MSELoss()
        og_out = get_all_met_diff(g1, g2, out_ty='torch')
        for epoch in range(1, num_epochs + 1):  # loop over the dataset multiple times
            running_loss = 0.0
            epoch_steps = 0
            model.train()
            out = model(self.x1, self.edge_index1, self.x2, self.edge_index2)
            if self.att_type == 'GATv2':
                loss = criterion(out, torch.tensor(self.og_diff, dtype=torch.float32))
            elif self.att_type == 'SGAT':
                loss = criterion(out, torch.tensor(self.og_diff, dtype=torch.float32)) + l0 * (model.loss1 + model.loss2)
            else:
                if epoch == 1:
                    weights = np.ones((self.ne1,))
                    eigen_values = eig_vals(self.edge_index1, weights, self.nn1)
                weights = model.alpha1[0:self.ne1]
                new = eig_vals(self.edge_index1, weights, self.nn1)
                t1 = compute_spectral_topo_loss(eigen_values, new)
                if epoch == 1:
                    weights = np.ones((self.ne2,))
                    eigen_values = eig_vals(self.edge_index2, weights, self.nn2)
                weights = model.alpha2[0:self.ne2]
                new = eig_vals(self.edge_index2, weights, self.nn2)
                t2 = compute_spectral_topo_loss(eigen_values, new)
                loss = criterion(out, torch.tensor([self.og_diff], dtype=torch.float32)) + l0 * (model.loss1 + model.loss2) + l1 * (t1 + t2)
            running_loss += loss.item()
            loss.backward(retain_graph=True)    
            optimizer.step()
            optimizer.zero_grad()  # Clear gradients
        model.eval()
        y_true = self.og_diff
        y_pred = [model(self.x1, self.edge_index1, self.x2, self.edge_index2).item()]
        mse = mean_squared_error(y_true, y_pred)
        return mse, running_loss
    def get_best_params(self, n_trials=1000):
        lst = ['lrs', 'wds', 'hcs', 'layers', 'heads', 'selections']
        if self.att_type == 'SGAT' or self.att_type == 'CISGAT':
            lst.append('l0s')
        if self.att_type == 'CISGAT':
            lst.append('l1s')
        self.study.optimize(self.objective, n_trials=n_trials, n_jobs=-1)
        trials = sorted(self.study.best_trials, key=lambda t: t.values)
        ct = 0
        for trial in trials:
            if ct == 0:
                num = trial.number
                vals = trial.values
                par = trial.params
                print("  Trial #{}".format(trial.number))
                print(
                    "    Values: Values={}".format(
                        trial.values
                    )
                )
                print("    Params: {}".format(trial.params))
                ct += 1
            else:
                break
        d = par
        params = dict()
        for key in lst:
            if key in list(d.keys()):
                res = d[key]
                if key in ['hcs', 'layers', 'heads']:
                    res = int(res)
                params[key] = res
            else:
                params[key] = self.prior_params[key]
        return params
def degree_nodes(g):
    nodes = nx.degree_centrality(g)
    return nodes
def between_nodes(g):
    nodes = nx.betweenness_centrality(g)
    return nodes
def close_nodes(g):
    nodes = nx.closeness_centrality(g)
    return nodes
def pr_nodes(g):
    nodes = nx.pagerank(g, alpha = 0.8) 
    return nodes
def networkx2ei(g):
    ei = [e for e in g.edges]
    l1 = []
    l2 = []
    mx = 0
    for i in range(0, len(ei)):
        p1 = ei[i][0]
        p2 = ei[i][1]
        l1.append(p1)
        l2.append(p2)
    return np.array([l1, l2]) 
def data_setup(g):
    nn = g.number_of_nodes()
    ne = g.number_of_edges()
    x = np.zeros((nn, 4))
    d = degree_nodes(g)
    for i in range(0, nn):
        x[i][0] = d[i]
    d = between_nodes(g)
    for i in range(0, nn):
        x[i][1] = d[i]
    d = close_nodes(g)
    for i in range(0, nn):
        x[i][2] = d[i]
    d = pr_nodes(g)
    for i in range(0, nn):
        x[i][3] = d[i]
    edge_index = torch.tensor(networkx2ei(g), dtype=torch.int64)
    x = torch.tensor(x, dtype=torch.float32)
    num_features = x.shape[1]
    direc = nx.is_directed(g)
    return x, edge_index, num_features, nn, ne, direc
class SignEd():
    def __init__(self, g1, g2, n_tr=1000):
        self.g1 = g1
        self.g2 = g2
        self.x1, self.edge_index1, self.num_features1, self.nn1, self.ne1, self.dir1 = data_setup(g1)
        self.x2, self.edge_index2, self.num_features2, self.nn2, self.ne2, self.dir2 = data_setup(g2)
        self.att_types = ['GATv2', 'SGAT', 'CISGAT']
        self.og_diff = get_all_met_diff(g1, g2, out_ty='array')
        self.n_tr = n_tr
        self.best_perform = np.inf
        self.import_edges1 = []
        self.import_edges2 = []
        self.all_perform = dict()
        self.all_masked1 = dict()
        self.all_masked2 = dict()
        self.best_model = ''
    def masked_ei(self, ei, mask):
        m1 = torch.where(mask >= 0.5, True, False)
        edges = ei[:, m1]
        return edges
    def important_edges(self):
        prior_params = dict()
        for att_type in self.att_types:
            get_model = model_best_params(self.x1, self.x2, self.edge_index1, self.edge_index2, 
                              self.num_features1, self.num_features2, self.metric_calc, 
                              self.nn1, self.nn2, self.ne1, self.ne2, self.dir1, self.dir2, 
                              self.og_diff, att_type=att_type, prior_params=prior_params
                             )
            prior_params = get_model.get_best_params(n_trials=self.n_tr)
            hidden_channel1 = prior_params['hcs1']
            hidden_channel2 = prior_params['hcs2']
            lr = prior_params['lrs']
            wd = prior_params['wds']
            head1 = prior_params['heads1']
            head2 = prior_params['heads2']
            l0 = 0
            if 'l0s' in list(prior_params.keys()):
                l0 = prior_params['l0s']
            if 'l1s' in list(prior_params.keys()):
                l1 = prior_params['l1s']
            num_epochs = 50
            model = SGAT(self.num_features1, head1, hidden_channel1, 
                     self.num_features2, head2, hidden_channel2,
                     self.metric_calc, self.nn1, self.nn2, self.ne1,
                     self.ne2, self.dir1, self.dir2, model_ty=self.att_type, l0=l0)
            optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
            criterion = torch.nn.MSELoss()
            for epoch in range(1, num_epochs + 1):  # loop over the dataset multiple times
                running_loss = 0.0
                epoch_steps = 0
                model.train()
                out = model(self.x1, self.edge_index1, self.x2, self.edge_index2)
                if self.att_type == 'GATv2':
                    loss = criterion(out, torch.tensor(self.og_diff, dtype=torch.float32))
                elif self.att_type == 'SGAT':
                    loss = criterion(out, torch.tensor(self.og_diff, dtype=torch.float32)) + l0 * (model.loss1 + model.loss2)
                else:
                    if epoch == 1:
                        weights = np.ones((self.ne1,))
                        eigen_values = eig_vals(self.edge_index1, weights, self.nn1)
                    weights = model.alpha1[0:self.ne1]
                    new = eig_vals(self.edge_index1, weights, self.nn1)
                    t1 = compute_spectral_topo_loss(eigen_values, new)
                    if epoch == 1:
                        weights = np.ones((self.ne2,))
                        eigen_values = eig_vals(self.edge_index2, weights, self.nn2)
                    weights = model.alpha2[0:self.ne2]
                    new = eig_vals(self.edge_index2, weights, self.nn2)
                    t2 = compute_spectral_topo_loss(eigen_values, new)
                    loss = criterion(out, torch.tensor(self.og_diff, dtype=torch.float32)) + l0 * (model.loss1 + model.loss2) + l1 * (t1 + t2)
                running_loss += loss.item()
                loss.backward(retain_graph=True)    
                optimizer.step()
                optimizer.zero_grad()  # Clear gradients
                model.eval()
                y_true = self.og_diff
                y_pred = [model(self.x1, self.edge_index1, self.x2, self.edge_index2).item()]
                mse = mean_squared_error(y_true, y_pred)
                print(f'Loss: {running_loss:.4f}, MSE: {mse:.4f}')
            self.all_perform[att_type] = mse
            mask1 = model.alpha1[0:self.ne1]
            mask2 = model.alpha2[0:self.ne2]
            m1 = self.masked_ei(self.edge_index1, torch.tensor(mask1, dtype=torch.float32))
            m2 = self.masked_ei(self.edge_index2, torch.tensor(mask2, dtype=torch.float32))
            self.all_masked1[att_type] = m1
            self.all_masked2[att_type] = m2
            if mse < self.best_perform:
                self.import_edges1 = m1.numpy()
                self.import_edges2 = m2.numpy()
                best_full1 = mask1
                best_full2 = mask2
                self.best_model = att_type
                self.best_perform = mse
        return self.import_edges1, self.import_edges2, self.best_perform, self.best_model, best_full1, best_full2, self.edge_index1.numpy(), self.edge_index2.numpy()
# loss == gatv2/sgatv2/ci-sgatv2 loss + MSE(OG_diff, output_diff) --> ie masked difference
# what are the node features?
# node centrality