"""Fit-only roster participation statistics and evidence for held queries."""
from __future__ import annotations

import numpy as np

from .candidates import build_candidate_pack, conditional_association, hcr_tie_priorities, predicted_leaders
from .features import build_cosine_descriptors


def _row_indices(rows, n, name):
    rows = np.asarray(rows)
    if (rows.ndim != 1 or not rows.size or rows.dtype.kind not in "iu"
            or (rows < 0).any() or (rows >= n).any()
            or np.unique(rows).size != rows.size):
        raise ValueError(f"{name} must contain distinct, in-range integer row indices")
    return rows


def _rostered_workers(roster, people):
    if roster is None:
        return np.empty(0, dtype=np.int64)
    ids = np.asarray(list(roster))
    if ids.ndim != 1 or (ids.size and (
        ids.dtype.kind not in "iu" or (ids < -1).any() or (ids >= people).any()
    )):
        raise ValueError("historical workers must be vocabulary positions or -1 padding")
    ids = ids[ids >= 0].astype(np.int64, copy=False)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("a historical roster cannot repeat a worker")
    return ids


def _unit_rows(embeddings):
    embeddings = np.asarray(embeddings, dtype=float)
    if embeddings.ndim != 2:
        raise ValueError("embeddings must form a two-dimensional matrix")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("embeddings must have finite, nonzero row norms")
    return embeddings / norms


def _worker_evidence(proposals, worker_valid, query_vectors, history_vectors,
                     groups, keys, leaders, rosters):
    """Estimate per-plan worker participation; each roster counts once."""
    beta = 10.0
    n, people = worker_valid.shape
    group_support = {}
    leader_plan_counts = {}
    leader_worker_counts = {}
    worker_counts = np.zeros(people)
    known = np.array([j for j, roster in enumerate(rosters) if roster.size], dtype=int)
    for j in known:
        leader, workers = leaders[j], rosters[j]
        if leader not in group_support:
            group_support[leader] = set()
            leader_plan_counts[leader] = 0
            leader_worker_counts[leader] = np.zeros(people)
        group_support[leader].add(groups[j])
        leader_plan_counts[leader] += 1
        leader_worker_counts[leader][workers] += 1
        worker_counts[workers] += 1

    # Unseen personnel retain positive probability in every lift denominator.
    prior = (worker_counts + beta / people) / (len(known) + beta)
    global_conditional = {
        leader: (counts + beta * prior) / (leader_plan_counts[leader] + beta)
        for leader, counts in leader_worker_counts.items()
    }

    support = np.zeros((n, 2), dtype=int)
    ess = np.zeros((n, 2))
    association = np.zeros((n, 2, people))
    similarities = _unit_rows(query_vectors) @ _unit_rows(history_vectors)[known].T
    for i, similarity in enumerate(similarities):
        # One representative per group: highest cosine, then smallest history key.
        order = np.lexsort((keys[known], -similarity))
        seen = set()
        neighbors = []
        for k in order:
            group = groups[known[k]]
            if group not in seen:
                seen.add(group)
                neighbors.append(k)
                if len(neighbors) == 20:
                    break
        selected = known[neighbors]
        weights = (np.exp((similarity[neighbors] - similarity[neighbors[0]]) / 0.1)
                   if neighbors else np.empty(0))
        local_counts = np.zeros(people)
        for j, weight in zip(selected, weights):
            local_counts[rosters[j]] += weight
        marginal = (local_counts + beta * prior) / (weights.sum() + beta)

        for b, leader in enumerate(proposals[i]):
            if leader not in group_support:
                continue
            support[i, b] = len(group_support[leader])
            matched = leaders[selected] == leader
            leader_weights = weights[matched]
            counts = np.zeros(people)
            for j, weight in zip(selected[matched], leader_weights):
                counts[rosters[j]] += weight
            mass = leader_weights.sum()
            if mass:
                ess[i, b] = mass**2 / (leader_weights @ leader_weights)
            conditional = (counts + beta * marginal) / (mass + beta)
            association[i, b] = conditional_association(
                global_conditional=global_conditional[leader][None, :],
                worker_prior=prior[None, :], local_conditional=conditional[None, :],
                local_marginal=marginal[None, :], support=support[i, b:b+1],
                worker_valid=worker_valid[i:i+1],
            )[0]
    return association, support, ess


def build_history_pack(data, history_rows, query_rows, node_vectors, *, seed=None):
    """Build a label-free candidate pack and (N,4,8) descriptors for query rows.

    Inputs are per-plan arrays named group_ids, embeddings, history_text_prefixes,
    recorded_leaders, recorded_workers, hcr_leader_scores, prr_leader_scores,
    hcr_worker_scores, leader_valid and worker_valid. Supply unique history_keys
    for stable history retrieval ties; the default is the original row index.
    A run seed randomizes only exact HCR score ties. Node vectors are the
    fixed leader and worker tables fitted on the earliest training block.

    History and query groups must be disjoint. When timestamps are supplied,
    every history timestamp must precede every query timestamp. Upstream scores
    must already have been generated without using held-out labels. Only the
    history rows supply leader/roster labels to this function.

    For participation lift, use up to 20 distinct rostered groups, one plan per
    group, weighted by exp((cosine-best)/0.1). Count each worker's presence per
    plan. Use ten pseudo-plans: smooth the global worker prior toward 1/P, the
    global leader-conditional and local marginal toward this prior, and the local
    leader-conditional toward the local marginal. ESS uses only the local weights
    for the proposed leader. A missing roster still provides leader similarity.
    """
    groups = np.asarray(data["group_ids"])
    if groups.ndim != 1:
        raise ValueError("group_ids must be a vector")
    hist = _row_indices(history_rows, len(groups), "history_rows")
    query = _row_indices(query_rows, len(groups), "query_rows")
    if np.intersect1d(groups[hist], groups[query]).size:
        raise ValueError("query groups must be excluded from the fitting histories")
    if "timestamps" in data:
        times = np.asarray(data["timestamps"])
        if times.shape != groups.shape:
            raise ValueError("supply one timestamp per plan")
        if times.dtype.kind not in "iufM":
            times = times.astype("datetime64[us]")
        if (not np.isfinite(times[hist]).all() or not np.isfinite(times[query]).all()
                or times[hist].max() >= times[query].min()):
            raise ValueError("all fitting histories must strictly precede the queries")

    scores = {key: np.asarray(data[key])[query] for key in (
        "hcr_leader_scores", "prr_leader_scores", "hcr_worker_scores",
        "leader_valid", "worker_valid",
    )}
    people = scores["hcr_leader_scores"].shape[1]
    leader_ties = hcr_tie_priorities(seed, query, people, "leader")
    proposals = np.column_stack([
        predicted_leaders(scores["hcr_leader_scores"], scores["leader_valid"], tie_priorities=leader_ties),
        predicted_leaders(scores["prr_leader_scores"], scores["leader_valid"]),
    ])
    worker_valid = scores["worker_valid"]
    if worker_valid.shape != (len(query), people) or worker_valid.dtype.kind != "b":
        raise ValueError("worker_valid must be a Boolean matrix matching the score arrays")
    recorded_leaders, recorded_workers = data["recorded_leaders"], data["recorded_workers"]
    leaders = np.asarray([recorded_leaders[j] for j in hist])
    if (leaders.shape != hist.shape or leaders.dtype.kind not in "iu"
            or (leaders < 0).any() or (leaders >= people).any()):
        raise ValueError("each historical leader must be an integer in the local vocabulary")
    rosters = [_rostered_workers(recorded_workers[j], people) for j in hist]
    if "history_keys" in data:
        keys = np.asarray(data["history_keys"])[hist]
    else:
        width = len(str(len(groups) - 1))
        keys = np.array([str(j).zfill(width) for j in hist])
    vectors = np.asarray(data["embeddings"])
    query_vectors, history_vectors = vectors[query], vectors[hist]
    association, support, ess = _worker_evidence(
        proposals, worker_valid, query_vectors, history_vectors, groups[hist],
        keys, leaders, rosters,
    )
    leader_table, worker_table = node_vectors
    pack = build_candidate_pack(
        **scores, conditional=association, support=support, ess=ess,
        fit_group_count=len(np.unique(groups[hist])),
        leader_node_vectors=leader_table, worker_node_vectors=worker_table, seed=seed, row_ids=query,
    )
    pack["group_ids"] = groups[query]
    descriptors = build_cosine_descriptors(
        query_embeddings=query_vectors, history_embeddings=history_vectors,
        query_groups=groups[query], history_groups=groups[hist], history_keys=keys,
        history_text_prefixes=np.asarray(data["history_text_prefixes"])[hist],
        history_leaders=leaders, history_workers=rosters, leaders=pack["leaders"],
        worker_top5=pack["worker_top5"], flatten=False,
    )
    return pack, descriptors
