import logging

import hydra
import torch
from omegaconf import DictConfig

from common import move_splits, top_degree_anchors
from holoadit.data.synthetic import get_struct_feature_shift_data
from holoadit.utils import seed_everything
from train_synthetic import build_model


log = logging.getLogger(__name__)


def anchors_for(splits, model_name, anchor_count):
    if model_name != "holoadit":
        return [None] * len(splits)
    return [
        top_degree_anchors(data.edge_index, anchor_count, data.num_nodes)
        for data, _, _ in splits
    ]


@torch.no_grad()
def r2_score(model, splits, anchors):
    model.eval()
    squared_error = 0.0
    sample_count = 0
    for (data, coo, target), graph_anchors in zip(splits, anchors):
        prediction = model(data.x, data.edge_index, graph_anchors, coo)
        squared_error += (prediction - target).square().sum().item()
        sample_count += target.numel()
    return 1.0 - squared_error / sample_count


def train_one(cfg, weight_decay, train, validation, train_anchors, validation_anchors):
    model = build_model(cfg, train[0][0].x.shape[1]).to(train[0][0].x.device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg.train.epochs,
        eta_min=cfg.train.minimum_lr,
    )
    best_validation = -float("inf")
    best_state = None

    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = 0.0
        for (data, coo, target), graph_anchors in zip(train, train_anchors):
            prediction = model(data.x, data.edge_index, graph_anchors, coo)
            loss = loss + torch.nn.functional.mse_loss(prediction, target)
        loss = loss / len(train)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if epoch % cfg.train.eval_frequency == 0:
            validation_score = r2_score(model, validation, validation_anchors)
            if validation_score > best_validation:
                best_validation = validation_score
                best_state = {
                    name: value.detach().clone()
                    for name, value in model.state_dict().items()
                }

    model.load_state_dict(best_state)
    return model, best_validation


@hydra.main(version_base=None, config_path="configs", config_name="feature_shift")
def main(cfg: DictConfig) -> None:
    seed_everything(cfg.train.seed)
    device = torch.device(cfg.train.device if torch.cuda.is_available() else "cpu")
    (train, validation, environments), _ = get_struct_feature_shift_data(
        task=cfg.dataset.target,
        graph_family=cfg.dataset.graph_family,
        num_nodes=cfg.dataset.num_nodes,
        edge_p=cfg.dataset.edge_probability,
        feat_dim=cfg.dataset.feature_dim,
        n_train=cfg.dataset.train_graphs,
        n_val=cfg.dataset.validation_graphs,
        n_test=cfg.dataset.test_graphs,
        train_rhos=list(cfg.dataset.train_correlations),
        test_rhos=list(cfg.dataset.test_correlations),
        gen_seed=cfg.dataset.seed,
    )
    train = move_splits(train, device)
    validation = move_splits(validation, device)
    environments = [(rho, move_splits(splits, device)) for rho, splits in environments]

    train_anchors = anchors_for(train, cfg.model.name, cfg.dataset.anchor_count)
    validation_anchors = anchors_for(
        validation,
        cfg.model.name,
        cfg.dataset.anchor_count,
    )
    environment_anchors = [
        anchors_for(splits, cfg.model.name, cfg.dataset.anchor_count)
        for _, splits in environments
    ]

    # Select weight decay per model by in-distribution validation, following the
    # paper's feature-shift protocol.
    weight_decay_grid = list(cfg.train.weight_decay_grid)
    best_model = None
    best_validation = -float("inf")
    best_weight_decay = None
    for weight_decay in weight_decay_grid:
        # Re-seed so every candidate sees the same initialization and data order.
        seed_everything(cfg.train.seed)
        model, validation_score = train_one(
            cfg, weight_decay, train, validation, train_anchors, validation_anchors
        )
        log.info(
            "weight_decay=%g validation_r2=%.4f", weight_decay, validation_score
        )
        if validation_score > best_validation:
            best_validation = validation_score
            best_model = model
            best_weight_decay = weight_decay

    curve = {
        float(rho): r2_score(best_model, splits, anchors)
        for (rho, splits), anchors in zip(environments, environment_anchors)
    }
    log.info(
        "best_weight_decay=%g best_validation_r2=%.4f curve=%s",
        best_weight_decay,
        best_validation,
        curve,
    )


if __name__ == "__main__":
    main()
