import torch


def top_degree_anchors(
    edge_index: torch.Tensor,
    count: int,
    num_nodes: int,
) -> torch.Tensor:
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(
            f"Expected edge_index with shape [2, E], got {edge_index.shape}"
        )
    if count <= 0:
        raise ValueError("Anchor count must be positive")
    if num_nodes <= 0:
        raise ValueError("Graph must contain at least one node")
    if edge_index.numel() == 0:
        return torch.arange(min(count, num_nodes), device=edge_index.device)

    degree = torch.bincount(edge_index[0], minlength=num_nodes)
    cutoff = torch.topk(degree, k=min(count, num_nodes), sorted=True).values[-1]
    selected = torch.nonzero(degree >= cutoff, as_tuple=False).view(-1)
    selected = selected[torch.argsort(selected, stable=True)]
    return selected[torch.argsort(degree[selected], descending=True, stable=True)]


def move_splits(splits, device):
    return [(data.to(device), coo.to(device), y.to(device)) for data, coo, y in splits]


def pooled_negative_rmse(model, splits, anchor_count):
    model.eval()
    squared_error = 0.0
    sample_count = 0
    with torch.no_grad():
        for data, coo, target in splits:
            anchors = top_degree_anchors(data.edge_index, anchor_count, data.num_nodes)
            prediction = model(data.x, data.edge_index, anchors, coo)
            squared_error += (prediction - target).square().sum().item()
            sample_count += target.numel()
    return -((squared_error / sample_count) ** 0.5)
