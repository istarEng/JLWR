"""JLWR's utility-driven reference selector and final preference gate.

Policies operate on inference-only diagnostics. Calibration functions take
held-out fitting-group utilities explicitly; never calibrate on evaluation rows.
Both stages compare complete teams and check history for both sides.
"""

from __future__ import annotations

import numpy as np

from .supervision import _boolean


KEEP = {"rule": "keep", "kappa": 0.0, "threshold": 0.0}
URS_POLICIES = [dict(KEEP, rho=1.0)] + [
    {"rule": "revise", "rho": rho, "kappa": float(kappa), "threshold": threshold}
    for rho in (1.0, 1.05, 1.1, 1.25)
    for kappa in (0, 1, 2) for threshold in (0.0, 0.002, 0.01, 0.02)
]
PREFERENCE_POLICIES = [dict(KEEP)] + [
    {"rule": "revise", "kappa": float(kappa), "threshold": float(tau)}
    for kappa in (0, 1, 2) for tau in (0, 0.1, 0.25, 0.5, 1)
]


def _choices(value, n, name):
    value = np.asarray(value)
    if value.shape != (n,) or not np.isin(value, np.arange(4)).all():
        raise ValueError(f"{name} must contain one action index in [0,3] per query")
    return value.astype(int)


def _ensemble(value, n, name):
    value = np.asarray(value, dtype=float)
    if value.shape != (n, 5, 4) or not np.isfinite(value).all():
        raise ValueError(f"{name} must be finite and have shape N x 5 x 4")
    return value


def candidate_diagnostics(leaders, worker_top5, descriptors, reference):
    """Compare team membership and history coverage to each row's reference."""
    leaders = np.asarray(leaders)
    workers = np.asarray(worker_top5)
    semantic = np.asarray(descriptors, dtype=float)
    if leaders.ndim != 2 or leaders.shape[1] != 4:
        raise ValueError("leaders must have shape N x 4")
    n = len(leaders)
    if workers.ndim != 3 or workers.shape[:2] != (n, 4) or workers.shape[2] == 0:
        raise ValueError("worker_top5 must have shape N x 4 x K, K > 0")
    if semantic.shape != (n, 4, 8) or not np.isfinite(semantic).all():
        raise ValueError("descriptors must be finite and have shape N x 4 x 8")
    baseline = _choices(reference, n, "reference")
    rows = np.arange(n)
    leader_switch = leaders != leaders[rows, baseline][:, None]
    sorted_workers = np.sort(workers, axis=2)
    worker_change = np.any(sorted_workers != sorted_workers[rows, baseline][:, None, :], axis=2)
    coverage = (semantic[:, :, 5:8] > 0).any(axis=2)
    return {
        "reference_index": baseline,
        "personnel_changed": leader_switch | worker_change,
        "leader_changed": leader_switch,
        "history_available": coverage,
        "both_have_history": coverage & coverage[rows, baseline][:, None],
    }


def preference_diagnostics(leaders, worker_top5, descriptors, current, potential):
    """Compare all candidates with the URS reference using five preference scores."""
    evidence = candidate_diagnostics(leaders, worker_top5, descriptors, current)
    evidence["potential"] = _ensemble(potential, len(evidence["reference_index"]), "potential")
    return evidence


def _rank_choice(diff, valid, baseline, kappa, threshold):
    kappa, threshold = float(kappa), float(threshold)
    if not np.isfinite(kappa) or kappa < 0 or not np.isfinite(threshold):
        raise ValueError("kappa must be finite and nonnegative and the cutoff must be finite")
    score = diff.mean(1) - kappa * diff.std(1, ddof=1)
    valid = valid & ((diff > 0).sum(1) >= 4) & (score > threshold)
    # NumPy argmax resolves equal valid scores to the lowest action index.
    best = np.where(valid, score, -np.inf).argmax(1)
    return np.where(valid.any(1), best, baseline)


def _eligible(d, n):
    return (_boolean(d["personnel_changed"], (n, 4), "personnel_changed")
            & _boolean(d["both_have_history"], (n, 4), "both_have_history"))


def urs_choose(d, conditional_joint, policy):
    """Select the highest eligible conditional-utility gain relative to IJA."""
    n = len(d["reference_index"])
    reference = _choices(d["reference_index"], n, "reference_index")
    if policy["rule"] == "keep":
        return reference.copy()
    if policy["rule"] != "revise":
        raise ValueError("the URS policy rule must be keep or revise")
    rho = float(policy["rho"])
    if not np.isfinite(rho) or rho < 1:
        raise ValueError("the URS leader-change penalty rho must be finite and at least 1")
    joint = _ensemble(conditional_joint, n, "conditional_joint")
    base = joint[np.arange(n), :, reference]
    changes_leader = _boolean(d["leader_changed"], (n, 4), "leader_changed")
    penalty = np.where(changes_leader, rho, 1.0)
    gains = joint - base[:, :, None] * penalty[:, None, :]
    return _rank_choice(gains, _eligible(d, n), reference, policy["kappa"], policy["threshold"])


def preference_choose(d, policy, *, leader_only=False):
    """Apply the final JLWR preference gate relative to the URS reference.

    A structural change and historical evidence for each team are required.
    The optional leader-only ablation restricts revisions to leader changes.
    """
    n = len(d["reference_index"])
    reference = _choices(d["reference_index"], n, "reference_index")
    if policy["rule"] == "keep":
        return reference.copy()
    if policy["rule"] != "revise":
        raise ValueError("the preference policy rule must be keep or revise")
    potential = _ensemble(d["potential"], n, "potential")
    diff = potential - potential[np.arange(n), :, reference][:, :, None]
    valid = _eligible(d, n)
    if leader_only:
        valid &= _boolean(d["leader_changed"], (n, 4), "leader_changed")
    return _rank_choice(diff, valid, reference, policy["kappa"], policy["threshold"])


def _calibration_data(utilities, groups, observed, n):
    utility = np.asarray(utilities, dtype=float)
    groups = np.asarray(groups)
    observed = _boolean(observed, (n,), "observed")
    if utility.shape != (n, 4) or groups.shape != (n,):
        raise ValueError("calibration shapes must be utilities N x 4, groups N, observed N")
    if not observed.any() or not np.isfinite(utility[observed]).all():
        raise ValueError("calibration needs finite observed-roster utilities")
    keys, inverse, count = np.unique(groups[observed], return_inverse=True, return_counts=True)
    return utility, observed, keys, inverse, count


def _group_mean(values, observed, inverse, count):
    return np.bincount(inverse, weights=values[observed], minlength=len(count)) / count


def calibrate_urs(utilities, groups, observed, d, conditional_joint):
    """Select the URS policy by mean joint utility across held-out rostered groups."""
    n = len(d["reference_index"])
    utility, mask, _, inverse, count = _calibration_data(utilities, groups, observed, n)
    joint = _ensemble(conditional_joint, n, "conditional_joint")
    rows = np.arange(n)
    best = None
    logs = []
    for j, policy in enumerate(URS_POLICIES):
        choice = urs_choose(d, joint, policy)
        mean = float(_group_mean(utility[rows, choice], mask, inverse, count).mean())
        changes = int(d["personnel_changed"][rows[mask], choice[mask]].sum())
        # Resolve identical measured performance conservatively, preferring
        # fewer changes, then keeping IJA, then the simpler unit leader penalty.
        rank = (-mean, changes, policy["rule"] != "keep", policy["rho"] != 1.0,
                -policy["rho"], -policy["kappa"], -policy["threshold"])
        logs.append({"policy_id": j, **policy, "joint_fraction": mean, "changed_plans": changes})
        if best is None or rank < best[0]:
            best = (rank, j)
    return best[1], logs


def calibrate_preference(utilities, groups, observed, d, *, leader_only=False):
    """Select the final gate by mean group gain minus its standard error.

    Positive criterion (>1e-12) is required for every revise policy; keep is
    always eligible. Ties prefer greater mean gain, keep, fewer changed plans,
    larger kappa, then larger threshold. At least two observed groups are
    required to define the sample standard error.
    """
    n = len(d["reference_index"])
    utility, mask, keys, inverse, count = _calibration_data(utilities, groups, observed, n)
    if len(keys) < 2:
        raise ValueError("final policy calibration requires at least two observed groups")
    rows = np.arange(n)
    current = _choices(d["reference_index"], n, "reference_index")
    best = None
    logs = []
    for j, policy in enumerate(PREFERENCE_POLICIES):
        choice = preference_choose(d, policy, leader_only=leader_only)
        gains = _group_mean(utility[rows, choice] - utility[rows, current], mask, inverse, count)
        mean = float(gains.mean())
        se = float(gains.std(ddof=1) / np.sqrt(len(gains)))
        criterion = mean - se
        changes = int(np.asarray(d["personnel_changed"])[rows[mask], choice[mask]].sum())
        rank = (-criterion, -mean, 0 if policy["rule"] == "keep" else 1,
                changes, -policy["kappa"], -policy["threshold"])
        eligible = policy["rule"] == "keep" or criterion > 1e-12
        logs.append({"policy_id": j, **policy, "mean_group_gain_fraction": mean,
                     "group_standard_error": se, "selection_criterion_fraction": criterion,
                     "revisions_from_urs": changes,
                     "known_roster_groups": len(keys), "eligible": eligible})
        if eligible and (best is None or rank < best[0]):
            best = (rank, j)
    return best[1], logs
