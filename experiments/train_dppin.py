import logging
from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from common import move_splits, top_degree_anchors
from holoadit.data.dppin import get_dppin_data
from holoadit.models.holoadit import HoloADiT, RegressionModel
from holoadit.utils import seed_everything


log = logging.getLogger(__name__)


@torch.no_grad()
def evaluate(model, splits, anchor_count, chunk_size):
    model.eval()
    scores = []
    for data, coo, target in splits:
        anchors = top_degree_anchors(data.edge_index, anchor_count, data.num_nodes)
        embeddings = model.base_model(data.x, data.edge_index, anchors)
        predictions = []
        for start in range(0, coo.shape[1], chunk_size):
            predictions.append(
                model.forward_from_cache(embeddings, coo[:, start : start + chunk_size])
            )
        prediction = torch.cat(predictions)
        score = -torch.sqrt(torch.nn.functional.mse_loss(prediction, target)).item()
        scores.append(score)
    return scores


@hydra.main(version_base=None, config_path="configs", config_name="dppin_node")
def main(cfg: DictConfig) -> None:
    if cfg.dataset.task not in {"node_reg", "edge_reg"}:
        raise ValueError("DPPIN task must be node_reg or edge_reg")

    seed_everything(cfg.train.seed)
    device = torch.device(cfg.train.device if torch.cuda.is_available() else "cpu")
    (train, validation, tests), _ = get_dppin_data(
        cfg.paths.data_dir,
        "DPPIN",
        cfg.dataset.task,
    )
    train = tuple(value.to(device) for value in train)
    validation = tuple(value.to(device) for value in validation)
    tests = move_splits(tests, device)

    train_data, train_coo, train_target = train
    model_options = OmegaConf.to_container(cfg.model, resolve=True)
    backbone = HoloADiT(
        in_channels=train_data.x.shape[1],
        out_channels=1,
        **model_options,
    )
    model = RegressionModel(
        backbone,
        hidden_channels=cfg.model.hidden_channels,
        out_channels=1,
        is_link_task=cfg.dataset.task == "edge_reg",
        dropout=cfg.model.dropout,
        edge_interaction=cfg.dataset.edge_interaction,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg.train.epochs,
        eta_min=cfg.train.minimum_lr,
    )
    anchors = top_degree_anchors(
        train_data.edge_index,
        cfg.dataset.anchor_count,
        train_data.num_nodes,
    )
    best_validation = -float("inf")
    best_test_average = -float("inf")
    best_test_worst = -float("inf")

    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        optimizer.zero_grad()
        if cfg.dataset.task == "edge_reg" and cfg.train.batch_size > 0:
            permutation = torch.randperm(train_coo.shape[1], device=device)
            selection = permutation[: cfg.train.batch_size]
            coo = train_coo[:, selection]
            target = train_target[selection]
        else:
            coo = train_coo
            target = train_target

        prediction = model(train_data.x, train_data.edge_index, anchors, coo)
        loss = torch.nn.functional.mse_loss(prediction.float(), target.float())
        loss.backward()
        optimizer.step()
        scheduler.step()

        if epoch % cfg.train.eval_frequency == 0:
            scores = evaluate(
                model,
                [train, validation, *tests],
                cfg.dataset.anchor_count,
                cfg.evaluation.chunk_size,
            )
            test_average = sum(scores[2:]) / len(scores[2:])
            test_worst = min(scores[2:])
            if scores[1] > best_validation:
                best_validation = scores[1]
                best_test_average = test_average
                best_test_worst = test_worst
                if cfg.train.save_checkpoint:
                    output_dir = Path(HydraConfig.get().runtime.output_dir)
                    torch.save(model.state_dict(), output_dir / "best_model.pt")
            log.info(
                "epoch=%d loss=%.4f train=%.4f validation=%.4f test_average=%.4f test_worst=%.4f",
                epoch,
                loss.item(),
                scores[0],
                scores[1],
                test_average,
                test_worst,
            )

    log.info(
        "best_validation=%.4f test_average=%.4f test_worst=%.4f",
        best_validation,
        best_test_average,
        best_test_worst,
    )


if __name__ == "__main__":
    main()
