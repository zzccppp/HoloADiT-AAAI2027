import logging
from pathlib import Path

import hydra
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from common import top_degree_anchors
from holoadit.data.real import load_arxiv_dataset
from holoadit.models.holoadit import HoloADiT, NodeClassifier
from holoadit.utils import seed_everything


log = logging.getLogger(__name__)


def accuracy(target: torch.Tensor, prediction: torch.Tensor) -> float:
    return prediction.eq(target.view(-1)).float().mean().item()


@torch.no_grad()
def predict_labels(model, data, anchor_count, aggregation):
    anchors = top_degree_anchors(data.edge_index, anchor_count, data.num_nodes)
    if aggregation == "mean_logits":
        logits = model(data.x, data.edge_index, anchors, batch=data.batch)
        return logits.argmax(dim=-1)
    if aggregation == "majority_vote":
        return model(
            data.x,
            data.edge_index,
            anchors,
            batch=data.batch,
            return_hard_vote=True,
        )
    raise ValueError(f"Unsupported aggregation: {aggregation}")


@torch.no_grad()
def evaluate(model, train, validation, tests, anchor_count, aggregation):
    model.eval()
    train_prediction = predict_labels(model, train, anchor_count, aggregation)
    validation_prediction = predict_labels(model, validation, anchor_count, aggregation)
    scores = [
        accuracy(train.y[train.train_idx], train_prediction[train.train_idx]),
        accuracy(
            validation.y[validation.valid_idx],
            validation_prediction[validation.valid_idx],
        ),
    ]
    for test in tests:
        prediction = predict_labels(model, test, anchor_count, aggregation)
        scores.append(accuracy(test.y[test.test_idx], prediction[test.test_idx]))
    return scores


@hydra.main(version_base=None, config_path="configs", config_name="arxiv")
def main(cfg: DictConfig) -> None:
    seed_everything(cfg.train.seed)
    device = torch.device(cfg.train.device if torch.cuda.is_available() else "cpu")
    train, validation, tests = load_arxiv_dataset(cfg.paths.data_dir)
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
    criterion = torch.nn.CrossEntropyLoss()
    anchors = top_degree_anchors(
        train.edge_index, cfg.dataset.anchor_count, train.num_nodes
    )
    best_validation = -float("inf")
    best_tests = None

    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(train.x, train.edge_index, anchors, batch=train.batch)
        loss = criterion(logits[train.train_idx], train.y[train.train_idx].view(-1))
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
                cfg.evaluation.aggregation,
            )
            if scores[1] > best_validation:
                best_validation = scores[1]
                best_tests = scores[2:]
                if cfg.train.save_checkpoint:
                    output_dir = Path(HydraConfig.get().runtime.output_dir)
                    torch.save(model.state_dict(), output_dir / "best_model.pt")
            log.info(
                "epoch=%d loss=%.4f train=%.4f validation=%.4f tests=%s",
                epoch,
                loss.item(),
                scores[0],
                scores[1],
                [round(score, 4) for score in scores[2:]],
            )

    log.info(
        "best_validation=%.4f tests=%s test_average=%.4f",
        best_validation,
        best_tests,
        float(np.mean(best_tests)),
    )


if __name__ == "__main__":
    main()
