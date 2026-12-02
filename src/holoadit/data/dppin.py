import os
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
TASKS = {'node_reg', 'edge_reg'}

def neg_rmse(pred, target):
    return -torch.sqrt(F.mse_loss(pred.float(), target.float())).item()

def _load_graphs(processed_dir: str, split_name: str):
    pt_path = os.path.join(processed_dir, f'ddpin_{split_name}.pt')
    (data_obj, slices) = torch.load(pt_path, weights_only=False)
    keys = list(slices.keys())
    n_graphs = len(slices[keys[0]]) - 1
    col_slice_keys = set()
    for key in keys:
        attr = getattr(data_obj, key)
        if isinstance(attr, torch.Tensor) and attr.dim() == 2 and (attr.size(0) == 2):
            col_slice_keys.add(key)
    graphs = []
    for i in range(n_graphs):
        d = Data()
        for key in keys:
            s = slices[key]
            (start, end) = (int(s[i].item()), int(s[i + 1].item()))
            attr = getattr(data_obj, key)
            if isinstance(attr, torch.Tensor):
                if key in col_slice_keys:
                    d[key] = attr[:, start:end]
                else:
                    d[key] = attr[start:end]
            elif isinstance(attr, list):
                d[key] = attr[start:end]
        graphs.append(d)
    return graphs

def _build_split(graphs, task: str):
    offset = 0
    (xs, edge_indices, coo_parts, ys) = ([], [], [], [])
    for g in graphs:
        N = g.x.size(0)
        xs.append(g.x)
        edge_indices.append(g.edge_index + offset)
        if task == 'node_reg':
            node_idx = torch.arange(N, dtype=torch.long) + offset
            coo_parts.append(node_idx)
            ys.append(g.node_rgs_y.float())
        elif task == 'edge_reg':
            coo_parts.append(g.edge_index + offset)
            ea = g.edge_attr
            if ea.dim() == 2:
                ea = ea.squeeze(-1)
            ys.append(ea.float())
        offset += N
    x_cat = torch.cat(xs, dim=0)
    ei_cat = torch.cat(edge_indices, dim=1)
    combined = Data(x=x_cat, edge_index=ei_cat, num_nodes=x_cat.size(0))
    if task == 'node_reg':
        tuples_coo = torch.cat(coo_parts).view(1, -1)
    else:
        tuples_coo = torch.cat(coo_parts, dim=1)
    y_true = torch.cat(ys, dim=0)
    return (combined, tuples_coo, y_true)

def get_dppin_data(data_dir: str, dataset_name: str, task: str, split_idx: int=0):
    if task not in TASKS:
        raise ValueError(f'Unknown task {task!r}. Choose from {sorted(TASKS)}.')
    processed_dir = os.path.join(data_dir, 'DPPIN-10', 'processed')
    train_split = _build_split(_load_graphs(processed_dir, 'train'), task)
    val_split = _build_split(_load_graphs(processed_dir, 'valid'), task)
    test_splits = []
    for i in range(8):
        pt = os.path.join(processed_dir, f'ddpin_test{i}.pt')
        if not os.path.exists(pt):
            break
        test_splits.append(_build_split(_load_graphs(processed_dir, f'test{i}'), task))
    fns = (F.mse_loss, neg_rmse, -float('inf'))
    return ((train_split, val_split, test_splits), fns)
