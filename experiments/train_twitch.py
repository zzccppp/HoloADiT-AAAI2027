import logging
from pathlib import Path

import hydra
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from common import top_degree_anchors
from holoadit.data.real import load_twitch_dataset
from holoadit.models.holoadit import HoloADiT, NodeClassifier
from holoadit.utils import eval_rocauc, seed_everything


log = logging.getLogger(__name__)


@torch.no_grad()
def score_graph(model, data, indices, anchor_count):
    model.eval()
    anchors = top_degree_anchors(data.edge_index, anchor_count, data.num_nodes)
    logits = model(data.x, data.edge_index, anchors, batch=data.batch)
    return eval_rocauc(data.y[indices], logits[indices])


@torch.no_grad()
def evaluate(model, train, validation, tests, anchor_count):
    scores = [
        score_graph(model, train, train.train_idx, anchor_count),
        score_graph(model, validation, validation.valid_idx, anchor_count),
    ]
    scores.extend(
        score_graph(model, test, test.test_idx, anchor_count) for test in tests
    )
    return scores


@hydra.main(version_base=None, config_path="configs", config_name="twitch")
def main(cfg: DictConfig) -> None:
    seed_everything(cfg.train.seed)
    device = torch.device(cfg.train.device if torch.cuda.is_available() else "cpu")
    train, validation, tests = load_twitch_dataset(cfg.paths.data_dir)
    train = train.to(device)
    validation = validation.to(device)
    tests = [test.to(device) for test in tests]

    class_count = int(train.y.max().item()) + 1
    model_options = OmegaConf.to_container(cfg.model, resolve=True)
    backbone = HoloADiT(
        in_channels=train.x.shape[1],
        out_channels=class_count,
        **model_options,
    )
    model = NodeClassifier(
        backbone,
        hidden_channels=cfg.model.hidden_channels,
        out_channels=class_count,
        use_linear_classifier=True,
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
    criterion = torch.nn.BCEWithLogitsLoss()
    anchors = top_degree_anchors(
        train.edge_index, cfg.dataset.anchor_count, train.num_nodes
    )
    best_validation = -float("inf")
    best_tests = None

    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(train.x, train.edge_index, anchors, batch=train.batch)
        targets = torch.nn.functional.one_hot(
            train.y[train.train_idx].view(-1),
            num_classes=class_count,
        ).float()
        loss = criterion(logits[train.train_idx], targets)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if epoch % cfg.train.eval_frequency == 0:
            scores = evaluate(
                model,
                train,
                validation,
                tests,
                cfg.dataset.anchor_count,
            )
            if scores[1] > best_validation:
                best_validation = scores[1]
                best_tests = scores[2:]
                if cfg.train.save_checkpoint:
                    output_dir = Path(HydraConfig.get().runtime.output_dir)
                    torch.save(model.state_dict(), output_dir / "best_model.pt")
            log.info(
                "epoch=%d loss=%.4f train=%.4f validation=%.4f test_average=%.4f",
                epoch,
                loss.item(),
                scores[0],
                scores[1],
                float(np.mean(scores[2:])),
            )

    log.info(
        "best_validation=%.4f tests=%s test_average=%.4f",
        best_validation,
        best_tests,
        float(np.mean(best_tests)),
    )


if __name__ == "__main__":
    main()
