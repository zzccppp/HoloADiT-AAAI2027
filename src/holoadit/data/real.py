import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from ogb.nodeproppred import NodePropPredDataset
from torch_geometric.data import Data
from torch_geometric.utils import subgraph


TWITCH_LANGUAGES = ("DE", "ENGB", "ES", "FR", "PTBR", "RU", "TW")
TWITCH_FEATURE_DIM = 3170


def _load_twitch_graph(data_dir: str, language: str) -> Data:
    if language not in TWITCH_LANGUAGES:
        raise ValueError(f"Unsupported Twitch language: {language}")

    root = Path(data_dir) / "twitch" / language
    labels = {}
    with (root / f"musae_{language}_target.csv").open(newline="") as handle:
        rows = csv.reader(handle)
        next(rows)
        for row in rows:
            labels.setdefault(int(row[5]), int(row[2] == "True"))

    node_ids = sorted(labels)
    node_index = {node_id: index for index, node_id in enumerate(node_ids)}
    sources = []
    targets = []
    with (root / f"musae_{language}_edges.csv").open(newline="") as handle:
        rows = csv.reader(handle)
        next(rows)
        for row in rows:
            source = int(row[0])
            target = int(row[1])
            if source in node_index and target in node_index:
                sources.append(node_index[source])
                targets.append(node_index[target])

    with (root / f"musae_{language}_features.json").open() as handle:
        raw_features = json.load(handle)

    features = np.zeros((len(node_ids), TWITCH_FEATURE_DIM), dtype=np.float32)
    for raw_node_id, columns in raw_features.items():
        node_id = int(raw_node_id)
        if node_id in node_index:
            features[node_index[node_id], np.asarray(columns, dtype=np.int64)] = 1.0

    edge_index = torch.tensor([sources, targets], dtype=torch.long)
    x = torch.from_numpy(features)
    y = torch.tensor([labels[node_id] for node_id in node_ids], dtype=torch.long).view(-1, 1)
    return Data(x=x, edge_index=edge_index, y=y)


def load_twitch_dataset(data_dir: str, method=None, train_num: int = 1):
    graphs = [_load_twitch_graph(data_dir, language) for language in TWITCH_LANGUAGES]
    train = graphs[0]
    train.train_env_num = train_num
    train.train_idx = torch.arange(train.num_nodes)
    train.batch = torch.zeros(train.num_nodes, dtype=torch.long)
    train.env = torch.zeros(train.num_nodes)

    validation = graphs[1]
    validation.valid_idx = torch.arange(validation.num_nodes)
    validation.batch = torch.zeros(validation.num_nodes, dtype=torch.long)

    tests = graphs[2:]
    for graph in tests:
        graph.test_idx = torch.arange(graph.num_nodes)
        graph.batch = torch.zeros(graph.num_nodes, dtype=torch.long)
    return train, validation, tests


def load_arxiv_dataset(data_dir: str, method=None, train_num: int = 3):
    variable = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    previous_value = os.environ.get(variable)
    os.environ[variable] = "1"
    try:
        dataset = NodePropPredDataset(
            name="ogbn-arxiv",
            root=str(Path(data_dir) / "ogb"),
        )
    finally:
        if previous_value is None:
            os.environ.pop(variable, None)
        else:
            os.environ[variable] = previous_value
    edge_index = torch.as_tensor(dataset.graph["edge_index"], dtype=torch.long)
    node_features = torch.as_tensor(dataset.graph["node_feat"], dtype=torch.float)
    labels = torch.as_tensor(dataset.labels, dtype=torch.long).view(-1, 1)
    years = torch.as_tensor(dataset.graph["node_year"], dtype=torch.long).view(-1)

    def snapshot(last_year: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = years <= last_year
        snapshot_edges, _ = subgraph(mask, edge_index, relabel_nodes=True)
        return node_features[mask], snapshot_edges, labels[mask]

    train_x, train_edges, train_y = snapshot(2014)
    train = Data(x=train_x, edge_index=train_edges, y=train_y)
    train.train_idx = torch.arange(train.num_nodes)
    train.batch = torch.zeros(train.num_nodes, dtype=torch.long)
    train.train_env_num = train_num

    validation_x, validation_edges, validation_y = snapshot(2017)
    validation = Data(x=validation_x, edge_index=validation_edges, y=validation_y)
    validation_years = years[years <= 2017]
    validation.valid_idx = torch.nonzero(validation_years > 2014, as_tuple=False).view(-1)
    validation.batch = torch.zeros(validation.num_nodes, dtype=torch.long)

    tests = []
    for first_year, last_year in ((2017, 2018), (2018, 2019), (2019, 2020)):
        test_x, test_edges, test_y = snapshot(last_year)
        test = Data(x=test_x, edge_index=test_edges, y=test_y)
        test_years = years[years <= last_year]
        test.test_idx = torch.nonzero(test_years > first_year, as_tuple=False).view(-1)
        test.batch = torch.zeros(test.num_nodes, dtype=torch.long)
        tests.append(test)
    return train, validation, tests
