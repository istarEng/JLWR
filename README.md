# JLWR

Core implementation for *Joint Recommendation of Task Leaders and Workers for Power Grid Work Plans* (Qining Wu et al., IEEE Access).

Given a power grid work plan, JLWR recommends one task leader and a ranked shortlist of up to five workers (excluding the chosen leader). The pipeline combines historical task similarity with 128-dimensional Node2Vec embeddings from the leader-worker collaboration graph.

## Scope of this release

This repository contains the core JLWR pipeline: candidate construction, feature and graph pooling, the Initial Joint Allocator (IJA), conditional joint-utility heads, the Utility-Driven Reference Selector (URS), the five-member preference ensemble, temporal evaluation, and baseline scoring.

Because of operational confidentiality, the Minjiang Power Grid work-plan logs, staff IDs, upstream neural checkpoints, and trained weights are not included. Training scripts for the external neural baselines (`VarNTF-Asym`, `TransNTF-Asym`, `RAG-NTF-Asym`) and `CAC` are also outside this package.

## Installation

The experiments in the paper ran on Python 3.12.3 and PyTorch 2.8.0 (see `pyproject.toml` for version bounds). From the repository root:

```bash
python -m pip install .
```

To enable local training for the Gradient-Boosted Gating (`GBG`) baseline, install the optional LightGBM dependency:

```bash
python -m pip install '.[gbg]'
```

## Running the temporal evaluation

Prepare an aligned `.npz` archive (loaded with `allow_pickle=False`) using either of two input modes:

1. **Ranker-score mode**: held-group HCR and PRR scores plus frozen text embeddings (1,024-dim Qwen3-Embedding-0.6B in the paper). The runner builds candidate shortlists, historical descriptors, and Node2Vec embeddings locally.
2. **Prepared-feature mode**: precomputed candidate teams, 47 numerical features, 8 historical descriptors per candidate, and 128-dim pooled graph vectors.

See [docs/INTERFACES.md](docs/INTERFACES.md) for the exact array keys, shapes, and Python API examples.

```bash
python -m jlwr.model --data private_inputs.npz --seeds 0 1 2 --predictions test_teams.npz
```

Metrics are printed to stdout as JSON. When `--predictions` is set, the saved archive stores per-seed test row indices (`seed_<seed>_row_indices`), stage outputs (`ija_choice`, `urs_choice`, `jlwr_choice`), final `leader` and `workers`, and any evaluated baseline teams. To load separate upstream ranker caches per seed, pass a template path such as `'private_inputs_{seed}.npz'` (group IDs, timestamps, and recorded personnel must match across files).

## Pipeline overview

JLWR proceeds in three stages, all reported by the runner:

- **IJA (Initial Joint Allocator)**: builds four indexed candidates (`a00`, `a01`, `a10`, `a11`) by pairing the HCR and PRR leader proposals with base and leader-adjusted HCR worker shortlists, then selects a provisional assignment.
- **URS (Utility-Driven Reference Selector)**: compares candidates against the IJA team using conditional joint-utility estimates (leader hit probability multiplied by expected worker recall given a hit) to set the reference assignment.
- **JLWR (Preference Ensemble + Revision Gate)**: scores all four candidates with five MLPs trained on observed joint-utility differences under a margin-one hinge loss. Each candidate vector has 185 dimensions (47 numerical features, 8 historical descriptors, 128 pooled Node2Vec coordinates, and 2 branch flags). The final gate replaces the URS reference only when personnel change, both teams have historical support, at least four of five models vote positively, and the dispersion-penalized margin exceeds the calibrated threshold.

Mathematical details and implementation defaults are documented in [docs/METHOD.md](docs/METHOD.md).

## Baselines

Pass paper method names to `--baselines` (for example `--baselines HCR NRA GBG`). By default, the runner evaluates every baseline whose required inputs are present in the `.npz` file; requesting `GBG` explicitly also triggers local LightGBM fitting if no cached GBG predictions are provided. The output JSON records the provenance of each baseline under `baseline_sources`.

| Paper ID        | Method                                            | Input used by the runner                                                         |
| --------------- | ------------------------------------------------- | -------------------------------------------------------------------------------- |
| `HCR`           | History-Cooccurrence Ranker                       | Candidate `a00` (HCR leader and base HCR workers).                               |
| `PRR`           | Pairwise Role Ranker                              | PRR leader with `prr_worker_scores` (or cached teams).                           |
| `NRA`           | Naive Role Assembly                               | Candidate `a10` (PRR leader and base HCR workers).                               |
| `DRA`           | Decoupled Role Assigner                           | `dra_leaders` paired with base HCR workers (or cached teams).                    |
| `GBG`           | Gradient-Boosted Gating                           | Local LightGBM fit (3 regressors on 47 features) or `gbg_choice` / cached teams. |
| `CAC`           | Cost-Aware Cascade                                | `cac_choice` (trained with cost `1 - U`) or cached teams.                        |
| `VarNTF-Asym`   | Role-adapted variational team recommender         | Cached held-out leader and worker predictions.                                   |
| `TransNTF-Asym` | Role-adapted sequential team recommender          | Cached held-out leader and worker predictions.                                   |
| `RAG-NTF-Asym`  | Role-adapted retrieval-augmented team recommender | Cached held-out leader and worker predictions.                                   |

Any baseline can also be evaluated from complete held-out predictions (`baseline_<slug>_leaders` and `baseline_<slug>_workers`) under the same group-macro evaluator as JLWR.

## Evaluation protocol

Task groups are split chronologically at the valid time boundary closest to an 80/20 group ratio, keeping every group intact so that all development plans precede all test plans. In ranker-score mode, Node2Vec is trained once on the earliest training block and held fixed while later folds expand the retrieval bank. Calibration uses internal held-out groups within the development split.

- **Leader Hit@1**: computed over all test plans.
- **Worker Recall@5, Worker NDCG@5, Joint@5**: computed over test plans with a nonempty recorded worker roster.

All metrics are averaged within each eligible task group first and then macro-averaged across groups as percentages, with sample standard deviations reported across seeds. (On the private Minjiang dataset in the paper, the test split contained 859 plans across 395 groups, of which 625 plans had recorded worker rosters.)
