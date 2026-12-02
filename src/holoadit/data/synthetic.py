import torch
import torch.nn.functional as F
from torch_geometric.data import Data
TARGETS = {'degree', 'triangle', 'clustering', 'two_hop', 'core'}
FEAT_MODES = {'const', 'random'}
GRAPH_FAMILIES = {'er', 'sbm', 'ba'}

def neg_rmse(pred, target):
    return -torch.sqrt(F.mse_loss(pred.float(), target.float())).item()

@torch.no_grad()
def structural_target(edge_index, num_nodes, kind='clustering', device=None):
    if kind not in TARGETS:
        raise ValueError(f'Unknown target {kind!r}; choose from {sorted(TARGETS)}.')
    dev = device or edge_index.device
    A = torch.zeros(num_nodes, num_nodes, device=dev)
    A[edge_index[0], edge_index[1]] = 1.0
    A[edge_index[1], edge_index[0]] = 1.0
    deg = A.sum(1)
    if kind == 'degree':
        return deg
    if kind == 'two_hop':
        reach2 = A @ A > 0
        eye = torch.eye(num_nodes, device=dev, dtype=torch.bool)
        exact2 = reach2 & (A == 0) & ~eye
        return exact2.sum(1).float()
    if kind == 'core':
        d = deg.clone()
        core = torch.zeros(num_nodes, device=dev)
        alive = torch.ones(num_nodes, dtype=torch.bool, device=dev)
        k = 0
        while alive.any():
            while True:
                rm = alive & (d <= k)
                if not rm.any():
                    break
                core[rm] = k
                alive = alive & ~rm
                d = d - A[rm].sum(0)
            k += 1
        return core
    tri = (A @ A * A).sum(1) / 2.0
    if kind == 'triangle':
        return tri
    cc = 2 * tri / (deg * (deg - 1)).clamp(min=1.0)
    cc[deg < 2] = 0.0
    return cc

def _standardize(t, mu, sd):
    return (t - mu) / (sd + 1e-08)

def _undirected(r, c):
    return torch.stack([torch.cat([r, c]), torch.cat([c, r])], dim=0)

def _er_graph(num_nodes, p, generator):
    iu = torch.triu_indices(num_nodes, num_nodes, offset=1)
    mask = torch.rand(iu.size(1), generator=generator) < p
    return _undirected(iu[0][mask], iu[1][mask])

def _sbm_graph(num_nodes, p, generator, block_num=5, ratio=5.0):
    blocks = torch.arange(num_nodes) % block_num
    p_out = p / (1 + (ratio - 1) / block_num)
    p_in = ratio * p_out
    iu = torch.triu_indices(num_nodes, num_nodes, offset=1)
    same = blocks[iu[0]] == blocks[iu[1]]
    probs = torch.where(same, torch.full_like(same, p_in, dtype=torch.float), torch.full_like(same, p_out, dtype=torch.float))
    mask = torch.rand(iu.size(1), generator=generator) < probs
    return _undirected(iu[0][mask], iu[1][mask])

def _ba_graph(num_nodes, m, generator):
    m = max(1, min(m, num_nodes - 1))
    edges = []
    targets = list(range(m))
    repeated = list(range(m))
    for new in range(m, num_nodes):
        chosen = set()
        while len(chosen) < m:
            idx = int(torch.randint(len(repeated), (1,), generator=generator))
            chosen.add(repeated[idx])
        for t in chosen:
            edges.append((new, t))
            repeated += [new, t]
    if not edges:
        return torch.empty(2, 0, dtype=torch.long)
    e = torch.tensor(edges, dtype=torch.long).t()
    return _undirected(e[0], e[1])

def _gen_graph(num_nodes, family, edge_p, generator):
    if family == 'er':
        return _er_graph(num_nodes, edge_p, generator)
    if family == 'sbm':
        return _sbm_graph(num_nodes, edge_p, generator)
    if family == 'ba':
        return _ba_graph(num_nodes, max(2, round(edge_p * (num_nodes - 1) / 2)), generator)
    raise ValueError(f'Unknown graph_family {family!r}; choose from {sorted(GRAPH_FAMILIES)}.')

def _make_features(num_nodes, feat_dim, feat_mode, generator):
    if feat_mode == 'const':
        return torch.ones(num_nodes, feat_dim)
    if feat_mode == 'random':
        return torch.randn(num_nodes, feat_dim, generator=generator)
    raise ValueError(f'Unknown feat_mode {feat_mode!r}; choose from {sorted(FEAT_MODES)}.')

def _node_reg_split(x, edge_index, y, num_nodes):
    data = Data(x=x, edge_index=edge_index, num_nodes=num_nodes)
    tuples_coo = torch.arange(num_nodes, dtype=torch.long).view(1, -1)
    return (data, tuples_coo, y.reshape(-1).float())

def get_struct_inductive_data(data_dir: str='data', dataset_name: str='struct_inductive', task: str='triangle', split_idx: int=0, num_nodes: int=150, edge_p: float=0.06, feat_dim: int=4, feat_mode: str='const', graph_family: str='er', n_train: int=24, n_val: int=6, n_test: int=10, gen_seed: int=0, test_num_nodes: int=0):
    if task not in TARGETS:
        raise ValueError(f'Unknown task {task!r}; choose from {sorted(TARGETS)}.')
    if graph_family not in GRAPH_FAMILIES:
        raise ValueError(f'Unknown graph_family {graph_family!r}; choose from {sorted(GRAPH_FAMILIES)}.')
    gen = torch.Generator().manual_seed(gen_seed)

    def gen_at(N):
        p = edge_p * (num_nodes - 1) / (N - 1) if test_num_nodes else edge_p
        ei = _gen_graph(N, graph_family, p, gen)
        return (_make_features(N, feat_dim, feat_mode, gen), ei, structural_target(ei, N, task))
    raw = [gen_at(num_nodes) for _ in range(n_train + n_val)]
    test_N = test_num_nodes if test_num_nodes else num_nodes
    raw += [gen_at(test_N) for _ in range(n_test)]
    train_y = torch.cat([y for (_, _, y) in raw[:n_train]])
    (mu, sd) = (train_y.mean(), train_y.std())

    def build(items):
        return [_node_reg_split(x, ei, _standardize(y, mu, sd), x.size(0)) for (x, ei, y) in items]
    train_graphs = build(raw[:n_train])
    val_graphs = build(raw[n_train:n_train + n_val])
    test_graphs = build(raw[n_train + n_val:])
    fns = (F.mse_loss, neg_rmse, -float('inf'))
    return ((train_graphs, val_graphs, test_graphs), fns)

def _feat_corr_to(y, feat_dim, rho, generator):
    noise = torch.randn(y.numel(), feat_dim, generator=generator)
    x = noise.clone()
    x[:, 0] = rho * y + (1.0 - rho ** 2) ** 0.5 * noise[:, 0]
    return x

def get_struct_feature_shift_data(data_dir: str='data', dataset_name: str='struct_feat_shift', task: str='degree', split_idx: int=0, graph_family: str='er', num_nodes: int=150, edge_p: float=0.06, feat_dim: int=4, n_train: int=24, n_val: int=6, n_test: int=10, train_rhos=(0.9,), test_rhos=(0.9, 0.7, 0.5, 0.3, 0.1, 0.0), gen_seed: int=0):
    if task not in TARGETS:
        raise ValueError(f'Unknown task {task!r}; choose from {sorted(TARGETS)}.')
    if graph_family not in GRAPH_FAMILIES:
        raise ValueError(f'Unknown graph_family {graph_family!r}; choose from {sorted(GRAPH_FAMILIES)}.')
    train_rhos = list(train_rhos)
    gen = torch.Generator().manual_seed(gen_seed)
    stat = torch.cat([structural_target(_gen_graph(num_nodes, graph_family, edge_p, gen), num_nodes, task) for _ in range(n_train)])
    (mu, sd) = (stat.mean(), stat.std())
    gen = torch.Generator().manual_seed(gen_seed)

    def one(rho):
        ei = _gen_graph(num_nodes, graph_family, edge_p, gen)
        y = _standardize(structural_target(ei, num_nodes, task), mu, sd)
        x = _feat_corr_to(y, feat_dim, rho, gen)
        return _node_reg_split(x, ei, y, num_nodes)

    def many(n, rhos):
        out = []
        for _ in range(n):
            rho = rhos[int(torch.randint(len(rhos), (1,), generator=gen))]
            out.append(one(rho))
        return out
    train_graphs = many(n_train, train_rhos)
    val_graphs = many(n_val, train_rhos)
    test_envs = [(rho, [one(rho) for _ in range(n_test)]) for rho in test_rhos]
    fns = (F.mse_loss, neg_rmse, -float('inf'))
    return ((train_graphs, val_graphs, test_envs), fns)
