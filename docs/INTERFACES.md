# Interfaces and Data Schema

## CLI evaluation and `.npz` format

Evaluation inputs are aligned NumPy `.npz` archives loaded with `allow_pickle=False` (numeric, Boolean, datetime, or fixed-width string dtypes only). Let `N` be the number of work plans and `P` the shared personnel vocabulary size; person IDs are nonnegative integer indices in `[0, P)`.

```bash
python -m jlwr.model --data private_inputs.npz --seeds 0 1 2 --predictions held_out.npz
```

Standard output is a JSON summary containing test counts, per-seed group-macro percentages, and across-seed means and sample standard deviations. If `--predictions` is passed, the output `.npz` stores `seed_<seed>_row_indices`, `seed_<seed>_ija_choice`, `seed_<seed>_urs_choice`, `seed_<seed>_jlwr_choice`, `seed_<seed>_leader`, `seed_<seed>_workers`, and evaluated baseline teams. Using a path template like `'cache_{seed}.npz'` loads a different upstream cache per seed, provided all files share the same rows, timestamps, groups, and labels.

### Common arrays (required in both modes)

| Field | Shape | Description |
| --- | --- | --- |
| `group_ids`, `timestamps` | `(N,)` | Task-group ID and timestamp per plan (consistent timezone/scale). |
| `recorded_leaders` | `(N,)` | Recorded leader ID for every plan. |
| `recorded_workers` | `(N, R)` | Recorded worker roster padded with `-1` to max length `R` (an all-`-1` row means a missing roster; `R` may exceed 5). |
| `ija_choice` | `(N,)`, optional | Precomputed IJA action index in `{0, 1, 2, 3}`. If omitted, IJA is fitted locally on training folds. |

### Ranker-score mode

| Field | Shape | Description |
| --- | --- | --- |
| `hcr_leader_scores`, `prr_leader_scores`, `hcr_worker_scores` | `(N, P)` | Out-of-group upstream scores from earlier fitting blocks. |
| `leader_valid`, `worker_valid` | `(N, P)` bool | Role eligibility masks (each plan needs at least one eligible leader). |
| `embeddings` | `(N, D)` | Nonzero frozen text embeddings (`D = 1024` for Qwen3-Embedding-0.6B in the paper). |
| `history_text_prefixes` | `(N,)` | Text prefixes (or equality-preserving tokens) used for 160-char retrieval deduplication. |
| `history_keys` | `(N,)`, optional | Unique string keys for deterministic tie-breaking (defaults to zero-padded row indices). |

In this mode, the runner builds candidate packs, historical descriptors, and Node2Vec embeddings locally. Exact HCR score ties are broken with a seed-dependent permutation keyed by original row index and role. Relevant CLI flags: `--folds` (forward training folds after the initial history block, default `3`), `--train-fraction` (development group share, default `0.8`), and `--calibration-fraction` (held-out share of development groups, default `0.2`).

### Prepared-feature mode

Presence of `x` activates prepared-feature mode:

| Field | Shape | Description |
| --- | --- | --- |
| `x` | `(N, 47)` | Shared numerical features in `jlwr.features.NUMERICAL_FEATURE_NAMES` order. |
| `descriptors` | `(N, 4, 8)` or `(N, 32)` | Historical descriptors per candidate (`a00, a01, a10, a11`). |
| `graph` | `(N, 4, 128)` | Pooled candidate Node2Vec vectors in a single fitting-only basis. |
| `leaders`, `worker_top5` | `(N, 4)`, `(N, 4, 5)` | Candidate leader IDs and ranked worker shortlists (`-1` for empty slots). |

Features supplied here must already respect the chronological group split (out-of-group training features, past-only retrieval, and one Node2Vec basis fitted on the earliest block).

## Baseline inputs

Pass paper method IDs via `--baselines` (e.g., `--baselines HCR NRA GBG`). IJA, URS, and JLWR are always evaluated. If `--baselines` is omitted, the runner evaluates whichever baselines can be formed from the supplied arrays.

| Method ID | Expected input |
| --- | --- |
| `HCR` | Candidate `a00` (always available). |
| `PRR` | PRR leader with `prr_worker_scores` `(N, P)` and `worker_valid` `(N, P)`. |
| `NRA` | Candidate `a10` (always available). |
| `DRA` | `dra_leaders` `(N,)`. Uses the matching base HCR shortlist if the leader is HCR/PRR, or reranks `hcr_worker_scores` in ranker-score mode. |
| `GBG` | External `gbg_choice` `(N,)`, or local LightGBM fitting when explicitly requested with `.[gbg]` installed. |
| `CAC` | External `cac_choice` `(N,)` from a cascade trained with cost `1 - U`. |
| `VarNTF-Asym`, `TransNTF-Asym`, `RAG-NTF-Asym` | External held-out team predictions. |

Any baseline also accepts full predictions via `baseline_<slug>_leaders` `(N,)` and `baseline_<slug>_workers` `(N, 5)`, where `<slug>` is lowercased with hyphens replaced by underscores (for example, `baseline_rag_ntf_asym_workers`).

## Python API

### Feature and graph builders

- `jlwr.graph.fit_node2vec(history_leaders, history_workers, seed=...)` returns `(leader_vectors, worker_vectors)` dicts keyed by person ID. Fit once on the earliest block.
- `jlwr.history.build_history_pack(data, history_rows, query_rows, node_vectors)` builds a label-free candidate pack and `(N, 4, 8)` descriptors, enforcing disjoint groups and strict timestamp ordering.
- `jlwr.candidates.build_candidate_pack(...)` builds `x`, `leaders`, `worker_top5`, `leader_changed`, `worker_changed`, `support`, `ess`, and optionally `graph` from precomputed scores and association arrays (`conditional[N, 2, P]`, `support[N, 2]`, `ess[N, 2]`). Note that `conditional` must already include the `n / (n + 10)` shrinkage factor.
- `jlwr.features.build_cosine_descriptors(...)` computes deduplicated top-2 cosine similarities and availability flags for leader, worker, and pair histories (`(N, 32)` by default, or `(N, 4, 8)` with `flatten=False`).

### Low-level IJA interface

`jlwr.reference.ija_reference(...)` runs IJA directly on external predictions and returns `(ija_choice, diagnostics)`:

| Argument | Shape | Column order |
| --- | --- | --- |
| `leader_probabilities` | `(N, 3)` | Neither correct, PRR correct, HCR correct |
| `base_worker_recall` | `(N, 2)` | PRR, HCR |
| `worker_gain` | `(N, 2)` | HCR, PRR |
| `leader_changed`, `worker_changed` | `(N,)`, `(N, 2)` | Differing leaders; changed worker sets for `(HCR, PRR)` |
| `contrast_predictions` | `(N, 5, 4)` | Five models predicting PRR - HCR utility for `(c_HCR, c_PRR)` in `(0,0), (0,1), (1,0), (1,1)` |

For local neighborhood checks, pass either `local_stats` (`local_net`, `local_uncertainty`) or `x` together with a fitting-only `gallery` (`mean`, `scale`, `centroids`, `contrasts`, `absolute_contrasts`).

### Training, calibration, and inference

A supervised pack adds `group_ids` `(N,)`, `hit` `(N, 4)`, `observed` `(N,)`, and `recall` `(N, 4)` (`NaN` where `observed` is false). Fitting requires at least 5 observed-roster training groups; final calibration requires at least 2 observed-roster calibration groups.

```python
from jlwr import JLWR
from jlwr.ija import InitialJointAllocator
from jlwr.model import inference_pack

ija = InitialJointAllocator.fit(train_pack, seed=0)
model = JLWR.fit_heads(train_pack, train_descriptors)

cal_inputs = inference_pack(calibration_pack)
cal_ija = ija.predict(cal_inputs)
conditional, preference = model.predict_heads(cal_inputs, calibration_descriptors)
model.calibrate_from_oof(
    calibration_pack, calibration_descriptors, cal_ija,
    conditional["joint"], preference,
)

query = inference_pack(query_pack)
result = model.recommend(query, query_descriptors, ija.predict(query))
```

`inference_pack` strips `hit`, `observed`, and `recall` before prediction. `result` contains `ija_choice`, `urs_choice`, `jlwr_choice`, `leader`, and `workers`. Models serialize to JSON (`jlwr-core-4` format) via `model.save(path)` and `JLWR.load(path)`.
