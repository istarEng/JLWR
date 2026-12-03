"""Group-chronological evaluation of ranked leader–worker recommendations."""
from __future__ import annotations

import numpy as np


def _group_codes(group_ids):
    groups = np.asarray(group_ids)
    if groups.ndim != 1 or not len(groups):
        raise ValueError("group_ids must be a nonempty vector")
    if groups.dtype.kind in "fc" and not np.isfinite(groups).all():
        raise ValueError("group IDs must be finite")
    if groups.dtype.kind == "O" and any(
        key is None or key != key for key in groups
    ):
        raise ValueError("group IDs cannot be missing")
    _, codes = np.unique(groups, return_inverse=True)
    return codes


def _chronological_boundaries(group_ids, timestamps):
    groups = _group_codes(group_ids)
    times = np.asarray(timestamps)
    if times.shape != groups.shape:
        raise ValueError("supply one timestamp per plan")
    if times.dtype.kind not in "iufM":
        times = times.astype("datetime64[us]")
    if not np.isfinite(times).all():
        raise ValueError("timestamps cannot be missing or infinite")

    order = np.argsort(times, kind="stable")
    sorted_groups = groups[order]
    sorted_times = times[order]
    _, first = np.unique(sorted_groups, return_index=True)
    _, from_end = np.unique(sorted_groups[::-1], return_index=True)
    last = len(order) - 1 - from_end
    by_start = np.argsort(first)
    starts = sorted_times[first[by_start]]
    latest_end = np.maximum.accumulate(sorted_times[last[by_start]])
    cuts = np.flatnonzero(latest_end[:-1] < starts[1:]) + 1
    return order, len(by_start), cuts, first[by_start[cuts]]


def chronological_group_split(group_ids, timestamps, *, train_fraction=0.8):
    """Split whole groups into strictly earlier fitting and later held-out plans.

    Supply one timestamp per plan (numeric, datetime64 or ISO datetime in a
    common timezone). With group-level dates, repeat the date on every plan in
    the group. Use the feasible cut nearest train_fraction * number_of_groups,
    favoring the smaller fitting side on ties. Overlapping group intervals and
    equal times stay on one side; if no such boundary exists, raise ValueError.
    Both returned arrays index the original plans, in time order.
    """
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be strictly between zero and one")
    order, group_count, cuts, row_cuts = _chronological_boundaries(group_ids, timestamps)
    if not cuts.size:
        raise ValueError("no strictly chronological boundary preserves all groups")
    errors = np.abs(cuts - train_fraction * group_count)
    # Resolve floating-point roundoff at an exact midpoint in chronological order.
    tolerance = np.spacing(float(group_count))
    best = np.flatnonzero(errors <= errors.min() + tolerance)[0]
    first_held_row = row_cuts[best]
    return order[:first_held_row], order[first_held_row:]


def forward_group_blocks(group_ids, timestamps, *, folds):
    """Return one initial history block followed by the requested held-out folds."""
    if isinstance(folds, bool) or not isinstance(folds, (int, np.integer)) or folds < 1:
        raise ValueError("folds must be a positive integer")
    order, count, cuts, row_cuts = _chronological_boundaries(group_ids, timestamps)
    if len(cuts) < folds:
        raise ValueError(f"need {folds} strictly chronological group boundaries for these folds")
    chosen = []
    start = 0
    for i in range(folds):
        stop = len(cuts) - (folds - i - 1)
        error = np.abs(cuts[start:stop] * (folds + 1) - count * (i + 1))
        index = start + int(np.argmin(error))
        chosen.append(row_cuts[index])
        start = index + 1
    return np.split(order, chosen)


def _person_ids(values, *, allow_padding=False):
    ids = np.asarray(values)
    if ids.ndim != 1 or (ids.size and (
        ids.dtype.kind not in "iu" or (ids < (-1 if allow_padding else 0)).any()
    )):
        raise ValueError("person IDs must be nonnegative integers; worker padding uses -1")
    return ids


def _group_percentage(values, group_codes):
    valid = np.isfinite(values)
    if not valid.any():
        return None
    counts = np.bincount(group_codes[valid])
    sums = np.bincount(group_codes[valid], weights=values[valid])
    return float(100.0 * np.mean(sums[counts > 0] / counts[counts > 0]))


def evaluate_recommendations(group_ids, true_leaders, true_workers,
                             predicted_leaders, predicted_workers):
    """Return the four manuscript metrics as group-macro percentages.

    Personnel IDs are nonnegative integers. A true roster may be None, empty,
    or padded with -1. Predictions contain up to five distinct ranked workers
    and may include unfilled (-1) positions. With no observed roster, the
    three roster metrics are undefined and are returned as None.
    """
    groups = _group_codes(group_ids)
    n = len(groups)
    leaders = _person_ids(true_leaders)
    predictions = _person_ids(predicted_leaders)
    if any(len(field) != n for field in (
        leaders, predictions, true_workers, predicted_workers
    )):
        raise ValueError("supply one ground truth and recommendation per plan")

    hits = (leaders == predictions).astype(float)
    recall = np.full(n, np.nan)
    ndcg = np.full(n, np.nan)
    discount = 1.0 / np.log2(np.arange(2, 7))
    ideal_gain = np.cumsum(discount)
    for i, (recorded, shortlist) in enumerate(zip(true_workers, predicted_workers)):
        ranked = _person_ids(list(shortlist), allow_padding=True)
        present = ranked[ranked >= 0]
        if len(ranked) > 5 or len(present) != len(set(present)):
            raise ValueError("shortlists must have up to five ranks and distinct workers")
        if predictions[i] in present:
            raise ValueError("a shortlist must exclude its predicted leader")
        if recorded is None:
            continue
        truth = set(_person_ids(list(recorded), allow_padding=True))
        truth.discard(-1)
        if truth:
            relevant = np.array([person in truth for person in ranked], dtype=float)
            recall[i] = relevant.sum() / len(truth)
            ndcg[i] = relevant @ discount[:len(ranked)] / ideal_gain[min(5, len(truth)) - 1]

    return {
        "Joint@5": _group_percentage(hits * recall, groups),
        "Leader Hit@1": _group_percentage(hits, groups),
        "Worker Recall@5": _group_percentage(recall, groups),
        "Worker NDCG@5": _group_percentage(ndcg, groups),
    }
