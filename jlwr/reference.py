"""Initial Joint Allocator (IJA) inference before the utility-driven selector.

For fitted prediction heads see jlwr.ija.InitialJointAllocator. Supply
cross-fitted provisional head predictions and a fitting-only evidence gallery.
Candidate order is (a00, a01, a10, a11); the first bit selects HCR/PRR and the
second selects the uncorrected/conditionally corrected worker shortlist.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from .supervision import _boolean

EPS = 1e-12
GAIN_MARGIN = 0.002


def _finite(value, shape, name):
    value = np.asarray(value, dtype=float)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"{name} must be finite and have shape {shape}")
    return value


def local_signed_moments(weights, signed_contrasts, absolute_contrasts):
    """Return IJA's signed local evidence with two pseudo-groups.

    Inputs are N x K matrices. Absolute contrasts are *group means of absolute
    plan contrasts*, not the absolute values of group means. The pseudo-second
    moment contributes 0.5; positive and negative prior masses each contribute
    0.5. These constants and the effective-group formula match the source.
    """
    q = np.asarray(weights, dtype=float)
    if q.ndim != 2 or not np.isfinite(q).all():
        raise ValueError("weights must be a finite N x K matrix")
    d = _finite(signed_contrasts, q.shape, "signed_contrasts")
    a = _finite(absolute_contrasts, q.shape, "absolute_contrasts")
    if np.any(q < 0) or np.any(a < np.abs(d) - EPS):
        raise ValueError("invalid weights or absolute contrast moments")
    sums = q.sum(1, keepdims=True)
    if q.shape[1] and np.any(sums <= 0):
        raise ValueError("retrieved groups require positive total weight")
    q = np.divide(q, sums, out=np.zeros_like(q), where=sums > 0)
    sum_squares = (q * q).sum(1)
    n = np.divide(1.0, sum_squares, out=np.zeros_like(sum_squares), where=sum_squares > 0)
    gain = (q * (a + d) * 0.5).sum(1)
    loss = (q * (a - d) * 0.5).sum(1)
    mean = n * (q * d).sum(1) / (n + 2)
    second = (n * (q * d * d).sum(1) + 0.5) / (n + 2)
    uncertainty = np.sqrt(np.maximum(second - mean * mean, 0) / (n + 2))
    return {
        "local_positive": (n * gain + 0.5) / (n + 2),
        "local_negative": (n * loss + 0.5) / (n + 2),
        "local_net": mean,
        "local_uncertainty": uncertainty,
        "local_effective_groups": n,
    }


def local_signed_statistics(x, combo, gallery: Mapping):
    """Retrieve at most 32 fitting-group centroids and calculate local moments.

    ``gallery`` contains mean/scale (47,), standardized centroids (G,47), and
    contrasts/absolute_contrasts (G,4). Column ``2*c_HCR+c_PRR`` compares the
    corresponding final PRR action against the corresponding final HCR action.
    Group aggregation and all gallery statistics must precede held-out inference.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 47 or not np.isfinite(x).all():
        raise ValueError("x must be a finite N x 47 matrix")
    combo = np.asarray(combo)
    if combo.shape != (len(x),) or not np.isin(combo, np.arange(4)).all():
        raise ValueError("combo must contain one integer in [0,3] per query")
    combo = combo.astype(int)
    mean = _finite(gallery["mean"], (47,), "gallery mean")
    scale = _finite(gallery["scale"], (47,), "gallery scale")
    centers = np.asarray(gallery["centroids"], dtype=float)
    if centers.ndim != 2 or centers.shape[1] != 47:
        raise ValueError("gallery centroids must have shape G x 47")
    if not np.isfinite(centers).all() or np.any(scale <= 0):
        raise ValueError("gallery centroids/scale are invalid")
    contrasts = _finite(gallery["contrasts"], (len(centers), 4), "gallery contrasts")
    absolute = _finite(gallery["absolute_contrasts"], (len(centers), 4), "gallery absolute contrasts")
    z = (x - mean) / scale
    k = min(32, len(centers))
    if k == 0:
        empty = np.empty((len(x), 0))
        return local_signed_moments(empty, empty, empty)
    parts = []
    for start in range(0, len(x), 128):
        zz = z[start:start + 128]
        distance = ((zz[:, None, :] - centers[None, :, :]) ** 2).mean(2)
        ix = np.argsort(distance, axis=1, kind="stable")[:, :k]
        nearest = np.take_along_axis(distance, ix, axis=1)
        bandwidth = np.maximum(np.median(nearest, axis=1), 1e-8)
        weights = np.exp(-(nearest - nearest[:, :1]) / bandwidth[:, None])
        c = combo[start:start + len(zz)]
        parts.append(local_signed_moments(
            weights, contrasts[ix, c[:, None]], absolute[ix, c[:, None]],
        ))
    keys = ("local_positive", "local_negative", "local_net", "local_uncertainty", "local_effective_groups")
    return {key: np.concatenate([part[key] for part in parts]) if parts else np.empty(0)
            for key in keys}


def ija_reference(
    leader_probabilities,
    base_worker_recall,
    worker_gain,
    leader_changed,
    worker_changed,
    contrast_predictions,
    *,
    local_stats=None,
    x=None,
    gallery=None,
):
    """Compute the IJA choice and diagnostics from upstream predictions.

    ``leader_probabilities`` is N x 3 in [neither, PRR correct, HCR correct]
    order; ``base_worker_recall`` is N x 2 in [PRR, HCR] order. ``worker_gain``
    is N x 2 in [HCR, PRR] order and predicts the within-branch recall gain
    from the corrected shortlist. For each of five bootstrap regressors,
    ``contrast_predictions`` contains four PRR-minus-HCR utility differences
    in order (c_HCR,c_PRR) = (0,0),(0,1),(1,0),(1,1).

    The provisional PRR branch must exceed HCR in leader probability and in
    expected joint utility (by more than 0.002). For a structural leader switch,
    four regressors must favor the switch by more than 0.002, and the mean
    directional gain must exceed 0.002 plus its sample standard deviation.
    Switching from HCR to PRR also requires the local mean minus twice its
    uncertainty to exceed 0.002. When no override qualifies, IJA keeps its
    provisional choice.
    """
    probability = np.asarray(leader_probabilities, dtype=float)
    if probability.ndim != 2 or probability.shape[1] != 3:
        raise ValueError("leader_probabilities must have shape N x 3")
    n = len(probability)
    probability = _finite(probability, (n, 3), "leader_probabilities")
    recall = _finite(base_worker_recall, (n, 2), "base_worker_recall")
    worker_gain = _finite(worker_gain, (n, 2), "worker_gain")
    prediction = _finite(contrast_predictions, (n, 5, 4), "contrast_predictions")
    changed = _boolean(leader_changed, (n,), "leader_changed")
    worker_changed = _boolean(worker_changed, (n, 2), "worker_changed")
    if np.any(probability < 0) or not np.allclose(probability.sum(1), 1, atol=1e-8):
        raise ValueError("leader_probabilities must be normalized probabilities")
    if np.any(recall < 0) or np.any(recall > 1):
        raise ValueError("base_worker_recall must be in [0,1]")
    prr_joint = probability[:, 1] * recall[:, 0]
    hcr_joint = probability[:, 2] * recall[:, 1]
    use_prr = ((prr_joint > hcr_joint + GAIN_MARGIN)
                 & changed & (probability[:, 1] > probability[:, 2]))
    worker_branch = ((worker_gain > GAIN_MARGIN) & worker_changed).astype(int)
    actions = np.column_stack([worker_branch[:, 0], 2 + worker_branch[:, 1]])
    rows = np.arange(n)
    original = actions[rows, use_prr.astype(int)]
    combo = 2 * worker_branch[:, 0] + worker_branch[:, 1]
    selected_predictions = prediction[rows, :, combo]
    mean = selected_predictions.mean(1)
    sd = selected_predictions.std(1, ddof=1)
    direction = np.where(use_prr, -1.0, 1.0)
    votes = (selected_predictions * direction[:, None] > GAIN_MARGIN).sum(1)
    eligible = ((direction * mean > GAIN_MARGIN + sd) & (votes >= 4) & changed)
    if local_stats is None:
        if x is None and gallery is None:
            # With no local evidence only the reverse (PRR to HCR) switch is possible.
            empty = np.empty((n, 0))
            local_stats = local_signed_moments(empty, empty, empty)
        else:
            if x is None or gallery is None:
                raise ValueError("local retrieval requires both x and a fitting-only gallery")
            local_stats = local_signed_statistics(x, combo, gallery)
    local_net = _finite(local_stats["local_net"], (n,), "local_net")
    local_uncertainty = _finite(local_stats["local_uncertainty"], (n,), "local_uncertainty")
    if np.any(local_uncertainty < 0):
        raise ValueError("local_uncertainty must be nonnegative")
    local_lower_bound = local_net - 2 * local_uncertainty
    local_pass = use_prr | (local_lower_bound > GAIN_MARGIN)
    take = eligible & local_pass
    choice = actions[rows, np.where(take, ~use_prr, use_prr).astype(int)]
    diagnostics = {
        "provisional_choice": original,
        "ensemble_choice": actions[rows, np.where(eligible, ~use_prr, use_prr).astype(int)],
        "hcr_choice": actions[:, 0], "prr_choice": actions[:, 1],
        "branch_choices": actions, "shortlist_combination": combo,
        "mean_prr_minus_hcr": mean, "contrast_sample_sd": sd,
        "direction_votes": votes, "ensemble_pass": eligible,
        "local_check_required": ~use_prr, "local_pass": local_pass,
        "local_lower_bound": local_lower_bound, "overridden": take,
        "prr_base_joint": prr_joint, "hcr_base_joint": hcr_joint,
        **{key: np.asarray(value) for key, value in local_stats.items()},
    }
    return choice, diagnostics
