import logging
from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from common import move_splits, top_degree_anchors
from holoadit.data.synthetic import get_struct_inductive_data
from holoadit.models.baseline import AdvDIFFormerRegressor
from holoadit.models.controlled import ControlledHoloADiT, ControlledRegressionModel
from holoadit.utils import seed_everything


log = logging.getLogger(__name__)


def build_model(cfg, in_channels):
    if cfg.model.name == "holoadit":
        backbone = ControlledHoloADiT(
            in_channels=in_channels,
            hidden_channels=cfg.model.hidden_channels,
            out_channels=1,
            num_layers=cfg.model.num_layers,
            num_heads=cfg.model.num_heads,
            K_order=cfg.model.propagation_order,
            beta=cfg.model.beta,
            init_gamma=cfg.model.gamma,
            init_eta=cfg.model.eta,
            dropout=cfg.model.dropout,
            use_bn=False,
            use_residual=True,
            indicator_mode="additive",
            add_self_loops=False,
            qk_mode="per_anchor",
            use_gamma=True,
            use_source=True,
            norm_mode="rw",
        )
        return ControlledRegressionModel(
            backbone,
            hidden_channels=cfg.model.hidden_channels,
            out_channels=1,
            is_link_task=False,
            dropout=cfg.model.dropout,
            reduce="mean",
        )
    if cfg.model.name == "advdifformer":
        return AdvDIFFormerRegressor(
            in_channels=in_channels,
            hidden_channels=cfg.model.hidden_channels,
            out_channels=1,
            num_layers=cfg.model.num_layers,
            num_heads=cfg.model.num_heads,
            K_order=cfg.model.propagation_order,
            beta=cfg.model.beta,
            dropout=cfg.model.dropout,
            use_bn=False,
            use_residual=False,
        )
    raise ValueError(f"Unsupported model: {cfg.model.name}")


def anchors_for(splits, model_name, anchor_count):
    if model_name != "holoadit":
        return [None] * len(splits)
    return [
        top_degree_anchors(data.edge_index, anchor_count, data.num_nodes)
        for data, _, _ in splits
    ]


@torch.no_grad()
def evaluate(model, splits, anchors):
    model.eval()
    squared_error = 0.0
    sample_count = 0
    for (data, coo, target), graph_anchors in zip(splits, anchors):
        prediction = model(data.x, data.edge_index, graph_anchors, coo)
        squared_error += (prediction - target).square().sum().item()
        sample_count += target.numel()
    return -((squared_error / sample_count) ** 0.5)


@hydra.main(version_base=None, config_path="configs", config_name="synthetic")
def main(cfg: DictConfig) -> None:
    seed_everything(cfg.train.seed)
    device = torch.device(cfg.train.device if torch.cuda.is_available() else "cpu")
    (train, validation, tests), _ = get_struct_inductive_data(
        task=cfg.dataset.target,
        graph_family=cfg.dataset.graph_family,
        num_nodes=cfg.dataset.num_nodes,
        edge_p=cfg.dataset.edge_probability,
        feat_dim=cfg.dataset.feature_dim,
        feat_mode="const",
        n_train=cfg.dataset.train_graphs,
        n_val=cfg.dataset.validation_graphs,
        n_test=cfg.dataset.test_graphs,
        gen_seed=cfg.dataset.seed,
    )
    train = move_splits(train, device)
    validation = move_splits(validation, device)
    tests = move_splits(tests, device)

    model = build_model(cfg, train[0][0].x.shape[1]).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg.train.epochs,
        eta_min=cfg.train.minimum_lr,
    )
    train_anchors = anchors_for(train, cfg.model.name, cfg.dataset.anchor_count)
    validation_anchors = anchors_for(
        validation,
        cfg.model.name,
        cfg.dataset.anchor_count,
    )
    test_anchors = anchors_for(tests, cfg.model.name, cfg.dataset.anchor_count)
    best_validation = -float("inf")
    best_test = None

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
            validation_score = evaluate(model, validation, validation_anchors)
            if validation_score > best_validation:
                best_validation = validation_score
                best_test = evaluate(model, tests, test_anchors)
                if cfg.train.save_checkpoint:
                    output_dir = Path(HydraConfig.get().runtime.output_dir)
                    torch.save(model.state_dict(), output_dir / "best_model.pt")
            log.info(
                "epoch=%d loss=%.4f validation_rmse=%.4f",
                epoch,
                loss.item(),
                -validation_score,
            )

    log.info(
        "best_validation_rmse=%.4f test_rmse=%.4f test_r2=%.4f",
        -best_validation,
        -best_test,
        1.0 - best_test**2,
    )


if __name__ == "__main__":
    main()
