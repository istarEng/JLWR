"""Baselines in the manuscript's main comparison, using held-group predictions."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .candidates import hcr_tie_priorities, top_workers
from .supervision import _labels, leader_agreement


BASELINE_NAMES = {
    "HCR": "History-Cooccurrence Ranker",
    "PRR": "Pairwise Role Ranker",
    "NRA": "Naive Role Assembly",
    "DRA": "Decoupled Role Assigner",
    "GBG": "Gradient-Boosted Gating",
    "CAC": "Cost-Aware Cascade",
    "VarNTF-Asym": "VarNTF-Asym",
    "TransNTF-Asym": "TransNTF-Asym",
    "RAG-NTF-Asym": "RAG-NTF-Asym",
}


def _features(pack):
    x = np.asarray(pack["x"], dtype=float)
    if x.ndim != 2 or x.shape[1] != 47 or not np.isfinite(x).all():
        raise ValueError("GBG requires 47 finite numerical features per plan")
    return x


@dataclass
class GradientBoostedGating:
    """Three LightGBM regressors for U(a01), U(a10), U(a11) minus U(a00)."""

    regressors: tuple
    fitting_groups: frozenset
    gain_margin: float

    @classmethod
    def fit(cls, pack, *, seed=0, gain_margin=0.002):
        """Fit on observed-roster training rows, with equal mass per task group.

        The 0.002 gain cutoff and LightGBM settings are implementation defaults.
        The manuscript specifies the feature count, three regressors and targets.
        """
        try:
            import lightgbm as lgb
        except ImportError as err:
            raise ValueError("local GBG fitting requires the optional 'gbg' extra (LightGBM)") from err
        if not np.isfinite(gain_margin) or gain_margin < 0:
            raise ValueError("GBG gain_margin must be finite and nonnegative")
        x = _features(pack)
        hit, recall, observed = _labels(pack, len(x), leader_agreement(pack, len(x)))
        groups = np.asarray(pack["group_ids"])
        if groups.shape != (len(x),) or not observed.any():
            raise ValueError("GBG requires training group IDs and at least one observed roster")
        known_x = x[observed]
        utility = hit[observed] * recall[observed]
        _, inverse, counts = np.unique(groups[observed], return_inverse=True, return_counts=True)
        weights = len(known_x) / (len(counts) * counts[inverse])
        params = dict(objective="regression", verbosity=-1, num_threads=1,
                      deterministic=True, force_col_wise=True, seed=int(seed))
        regressors = []
        for action in (1, 2, 3):
            target = utility[:, action] - utility[:, 0]
            training = lgb.Dataset(known_x, label=target, weight=weights)
            regressors.append(lgb.train(params, training, num_boost_round=100))
        return cls(tuple(regressors), frozenset(groups.tolist()), float(gain_margin))

    def predict(self, pack):
        """Select the best distinct team above the cutoff; ties follow candidate order."""
        if {"hit", "recall", "observed"}.intersection(pack):
            raise ValueError("GBG prediction expects a label-free candidate pack")
        x = _features(pack)
        if "group_ids" in pack and not self.fitting_groups.isdisjoint(pack["group_ids"]):
            raise ValueError("GBG prediction groups overlap its fitting groups")
        leaders = np.asarray(pack["leaders"])
        workers = np.sort(pack["worker_top5"], axis=2)
        if leaders.shape != (len(x), 4) or workers.shape != (len(x), 4, 5):
            raise ValueError("GBG candidates require four leaders and four top-five shortlists per plan")
        different = (leaders != leaders[:, :1]) | (workers != workers[:, :1]).any(2)
        gains = np.column_stack([model.predict(x, num_threads=1) for model in self.regressors])
        if gains.shape != (len(x), 3) or not np.isfinite(gains).all():
            raise ValueError("GBG requires three finite predicted utility gains per row")
        best = np.zeros(len(x))
        choice = np.zeros(len(x), dtype=int)
        for a in (1, 2, 3):
            gain = gains[:, a - 1]
            revise = different[:, a] & (gain > self.gain_margin) & (gain > best + 1e-12)
            best[revise], choice[revise] = gain[revise], a
        return choice


def _held(data, key, rows):
    values = np.asarray(data[key])
    if values.ndim == 0 or ("group_ids" in data and len(values) != len(data["group_ids"])):
        raise ValueError(f"{key} must have one row per input plan")
    if rows.size and rows.max() >= len(values):
        raise ValueError(f"{key} is missing held-out plan rows")
    return values[rows]


def _action_teams(pack, choices):
    leaders = np.asarray(pack["leaders"])
    choices = np.asarray(choices)
    if (choices.shape != (len(leaders),) or choices.dtype.kind not in "iu"
            or np.any(choices < 0) or np.any(choices > 3)):
        raise ValueError("baseline candidate choices must be integer actions 0 through 3")
    index = np.arange(len(leaders))
    return leaders[index, choices], np.asarray(pack["worker_top5"])[index, choices]


def _external_teams(data, prefix, rows):
    leaders = _held(data, prefix + "_leaders", rows)
    workers = _held(data, prefix + "_workers", rows)
    if (leaders.shape != (len(rows),) or leaders.dtype.kind not in "iu" or (leaders < 0).any()
            or workers.ndim != 2 or workers.shape != (len(rows), 5)
            or workers.dtype.kind not in "iu" or (workers < -1).any()):
        raise ValueError(f"{prefix} requires integer leaders [N] and ranked workers [N,5], padding -1")
    ordered = np.sort(workers, axis=1)
    if ((ordered[:, :-1] == ordered[:, 1:]) & (ordered[:, :-1] >= 0)).any():
        raise ValueError(f"{prefix} returned duplicate workers")
    if (workers == leaders[:, None]).any():
        raise ValueError(f"{prefix} returned a leader in the worker shortlist")
    for role, people in (("leader_valid", leaders[:, None]), ("worker_valid", workers)):
        if role in data:
            eligible = _held(data, role, rows)
            if eligible.ndim != 2 or eligible.dtype.kind != "b":
                raise ValueError(f"{role} must be a Boolean eligibility matrix")
            i, j = np.nonzero(people >= 0)
            ids = people[i, j]
            if (ids >= eligible.shape[1]).any() or not eligible[i, ids].all():
                raise ValueError(f"{prefix} contains personnel outside {role}")
    return leaders, workers


def _dra_teams(data, rows, pack, seed):
    leaders = _held(data, "dra_leaders", rows)
    proposals = np.asarray(pack["leaders"])[:, ::2]
    if leaders.shape != (len(rows),) or leaders.dtype.kind not in "iu" or (leaders < 0).any():
        raise ValueError("dra_leaders must contain one nonnegative integer person ID per plan")
    actions = 2 * (leaders != proposals[:, 0]).astype(int)
    _, workers = _action_teams(pack, actions)
    other = ~(leaders[:, None] == proposals).any(axis=1)
    if other.any():
        keys = ("hcr_worker_scores", "worker_valid", "leader_valid")
        if not all(key in data for key in keys):
            raise ValueError("DRA leaders outside the two proposals require raw HCR worker scores "
                             "and role masks, or complete DRA forecasts")
        other_rows = rows[other]
        scores, valid_workers, valid_leaders = (_held(data, key, other_rows) for key in keys)
        ids = leaders[other]
        if (scores.ndim != 2 or valid_leaders.shape != scores.shape
                or valid_leaders.dtype.kind != "b" or (ids >= scores.shape[1]).any()
                or not valid_leaders[np.arange(len(ids)), ids].all()):
            raise ValueError("DRA selected a leader outside the eligible pool")
        ties = hcr_tie_priorities(seed, other_rows, scores.shape[1], "worker")
        workers[other] = top_workers(scores, valid_workers, ids, tie_priorities=ties)
    return leaders, workers


def baseline_predictions(data, test_rows, train_pack, test_pack, *, methods=None, seed=0,
                         return_sources=False):
    """Return each selected baseline's (leaders, ranked workers) on the held rows.

    With methods=None, report every composable or cached method. HCR and NRA
    directly use a00 and a10. PRR uses prr_worker_scores and worker_valid.
    DRA can use dra_leaders with the corresponding HCR base shortlist. Other
    eligible leader choices require raw HCR worker scores and role masks.
    GBG and CAC accept gbg_choice/cac_choice.
    Explicitly requesting GBG fits the local estimator when no GBG cache exists.

    Any baseline may instead provide baseline_<slug>_leaders [N] and
    baseline_<slug>_workers [N,5], with lowercase slugs and underscores for
    hyphens. The three -Asym models require their own held-group forecasts.
    All input caches are indexed by original plan row. Fit supplied predictors
    independently of the held groups. Only local GBG fitting reads train labels.
    return_sources=True also returns a mapping from each evaluated method to
    its input source, distinguishing cached forecasts from local predictions.
    """
    rows = np.asarray(test_rows)
    n = len(test_pack["leaders"])
    if rows.shape != (n,) or rows.dtype.kind not in "iu" or (rows < 0).any():
        raise ValueError("test_rows must give one nonnegative input row index per held plan")
    requested = tuple(BASELINE_NAMES) if methods is None else (
        (methods,) if isinstance(methods, str) else tuple(methods))
    unknown = set(requested) - set(BASELINE_NAMES)
    if unknown:
        raise ValueError(f"unknown baseline(s): {sorted(unknown)}")
    if len(requested) != len(set(requested)):
        raise ValueError("each requested baseline must be listed once")
    result, sources = {}, {}
    for name in BASELINE_NAMES:
        if name not in requested:
            continue
        prefix = "baseline_" + name.lower().replace("-", "_")
        cache = (prefix + "_leaders", prefix + "_workers")
        if any(key in data for key in cache):
            if not all(key in data for key in cache):
                raise ValueError(f"{name} requires both {cache[0]} and {cache[1]}")
            result[name] = _external_teams(data, prefix, rows)
            sources[name] = "cached_team"
        elif name in ("HCR", "NRA"):
            action = 0 if name == "HCR" else 2
            result[name] = _action_teams(test_pack, np.full(n, action, dtype=int))
            sources[name] = ("candidate_a00" if name == "HCR" else "candidate_a10")
        elif name == "PRR" and "prr_worker_scores" in data:
            if "worker_valid" not in data:
                raise ValueError("PRR worker scores require worker_valid")
            leaders = np.asarray(test_pack["leaders"])[:, 2]
            workers = top_workers(_held(data, "prr_worker_scores", rows),
                                  _held(data, "worker_valid", rows), leaders)
            result[name] = leaders, workers
            sources[name] = "prr_worker_scores"
        elif name == "DRA" and "dra_leaders" in data:
            result[name] = _dra_teams(data, rows, test_pack, seed)
            sources[name] = "dra_leaders"
        elif name in ("GBG", "CAC") and name.lower() + "_choice" in data:
            result[name] = _action_teams(test_pack, _held(data, name.lower() + "_choice", rows))
            sources[name] = "cached_choice"
        elif name == "GBG" and methods is not None:
            model = GradientBoostedGating.fit(train_pack, seed=seed)
            result[name] = _action_teams(test_pack, model.predict(test_pack))
            sources[name] = "fitted_lightgbm"
        elif methods is not None:
            raise ValueError(f"requested {name} requires held-out forecasts; supply {cache[0]} and {cache[1]}")
    return (result, sources) if return_sources else result
