# HoloADiT: Breaking the Structure-Blindness of Graph Diffusion Transformers under Distribution Shift

Official PyTorch implementation for the **AAAI 2027** paper:

**HoloADiT: Breaking the Structure-Blindness of Graph Diffusion Transformers under Distribution Shift**  
Haozhuo Zheng, Cheng Wang, Haoyu Liu, Pengyu Chen, Wenyu Yuan, Yang Liu\*  
Harbin Institute of Technology  
(\*Corresponding author: `liuyang@hit.edu.cn`)

- **Technical Appendix (Proofs, Notation, Ablations, Full Grids & Benchmark Details):** [appendix.pdf](appendix.pdf)

---

## Overview

Diffusion-based Graph Transformers such as AdvDIFFormer combine row-stochastic latent attention with observed-graph advection. Under non-discriminative node inputs, anchor-free row-stochastic propagation preserves the row-constant subspace at any depth, width, and propagation order, leaving the operator unable to predict node-level structural targets (even node degree).

**HoloADiT** (*Holographic Advective Diffusion Transformer*) moves the structural reference directly into the propagation operator by injecting learnable localized impulses at graph-dependent anchor nodes, propagating anchor-conditioned Green responses through the shared advective diffusion dynamics, and restoring permutation symmetry via invariant anchor reductions.

---

## Repository Structure

```text
holoadit/
├── appendix.pdf                    # Technical Appendix (proofs, notation, ablations & protocol)
├── pyproject.toml                  # Package metadata and uv/PyTorch dependencies
├── uv.lock                         # Locked dependency environment
├── src/holoadit/
│   ├── models/
│   │   ├── holoadit.py             # HoloADiT architecture & task wrappers (real benchmarks)
│   │   ├── controlled.py           # Row-stochastic ControlledHoloADiT (Q1 / Q2 probes)
│   │   ├── advdifformer.py         # AdvDIFFormer backbone
│   │   └── baseline.py             # Anchor-free row-stochastic baseline
│   ├── data/
│   │   ├── synthetic.py            # ER / SBM / BA inductive & feature-shift generators
│   │   ├── real.py                 # OGBN-Arxiv (year split) & Twitch (region split) loaders
│   │   └── dppin.py                # DPPIN node & edge regression loaders
│   └── utils.py                    # Seeding and evaluation metrics
├── experiments/
│   ├── configs/                    # Hydra YAML configs (synthetic, feature_shift, arxiv, twitch, dppin_*)
│   ├── common.py                   # Top-degree anchor selection & split utilities
│   ├── train_synthetic.py          # Q1: Topology-only structural regression
│   ├── train_feature_shift.py      # Q2: Controlled feature-shift OOD probe
│   ├── train_arxiv.py              # Q3: Arxiv temporal OOD benchmark
│   ├── train_twitch.py             # Q3: Twitch cross-region OOD benchmark
│   └── train_dppin.py              # Q3: DPPIN node & edge OOD regression
└── scripts/
    ├── run_synthetic.sh            # Full 5-seed Q1 + Q2 sweep
    ├── run_real.sh                 # Full 5-seed Arxiv + Twitch runs
    └── run_dppin.sh                # Full 5-seed DPPIN node + edge runs
```

---

## Installation

This project uses [`uv`](https://docs.astral.sh/uv/) with Python `>=3.10,<3.13` and PyTorch `2.8.*` (CUDA 12.8 wheels configured in `pyproject.toml`):

```bash
uv sync
```

> **Note:** If your GPU uses a different CUDA version, update the PyTorch and PyG wheel URLs in `pyproject.toml` (`pytorch` and `pyg` indices) before running `uv sync`.

---

## Data Preparation

- **Controlled Structural & Feature-Shift Probes (Q1 & Q2):** Generated automatically on-the-fly with fixed seeds (`src/holoadit/data/synthetic.py`); no external download required.
- **OGBN-Arxiv (Q3):** Downloaded automatically by `ogb` into `data/ogb/` on the first run.
- **Twitch (Q3):** Place the standard MUSAE-Twitch files from the AdvDIFFormer benchmark under `data/twitch/<LANG>/`:
  ```text
  data/twitch/{DE,ENGB,ES,FR,PTBR,RU,TW}/
      musae_<LANG>_edges.csv
      musae_<LANG>_target.csv
      musae_<LANG>_features.json
  ```
- **DPPIN (Q3):** Place the preprocessed dataset-level splits from the AdvDIFFormer benchmark under `data/DPPIN-10/processed/`:
  ```text
  data/DPPIN-10/processed/
      ddpin_train.pt
      ddpin_valid.pt
      ddpin_test0.pt ... ddpin_test7.pt
  ```

---

## Reproducing Experiments

All experiments are managed with [Hydra](https://hydra.cc/) and can be run either in full 5-seed batches or as individual runs.

### Full Reproduction Scripts (5 Seeds)

```bash
# Q1 (topology-only structural regression) & Q2 (controlled feature-shift OOD)
bash scripts/run_synthetic.sh

# Q3: Arxiv & Twitch OOD benchmarks
bash scripts/run_real.sh

# Q3: DPPIN node & edge regression OOD benchmarks
bash scripts/run_dppin.sh
```

### Single-Run Examples

```bash
# Q1: Topology-only structural regression (ER / SBM / BA; degree / triangle / clustering / two_hop / core)
uv run python experiments/train_synthetic.py dataset.target=two_hop dataset.graph_family=er model.name=holoadit train.seed=0

# Q2: Feature-shift OOD (single-environment or multi-environment)
uv run python experiments/train_feature_shift.py experiment=multi_environment dataset.target=degree model.name=holoadit 'dataset.train_correlations=[0.9,0.7,0.5]' train.seed=0

# Q3: Real Graph-OOD benchmarks
uv run python experiments/train_arxiv.py train.seed=0
uv run python experiments/train_twitch.py train.seed=0
uv run python experiments/train_dppin.py --config-name dppin_node train.seed=0
uv run python experiments/train_dppin.py --config-name dppin_edge train.seed=0
```

Outputs and Hydra configs are saved under `outputs/`.

---

## Citation

If you find this code useful in your research, please cite our paper:

```bibtex
@inproceedings{zheng2027holoadit,
  title     = {{HoloADiT}: Breaking the Structure-Blindness of Graph Diffusion Transformers under Distribution Shift},
  author    = {Zheng, Haozhuo and Wang, Cheng and Liu, Haoyu and Chen, Pengyu and Yuan, Wenyu and Liu, Yang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

---

## Acknowledgments

Parts of the real-benchmark data loading and AdvDIFFormer reference architecture follow [AdvDIFFormer](https://github.com/qitianwu/AdvDIFFormer) (Wu et al., ICML 2025).

## License

This project is released under the [MIT License](LICENSE).
