"""Offline Node2Vec fitting for the JLWR leader–worker collaboration graph."""
from __future__ import annotations

import numpy as np


GRAPH_DIM = 128


def _person_id(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError("personnel IDs must be integer positions or -1 for padding")
    if value < -1:
        raise ValueError("personnel IDs cannot be smaller than -1")
    return int(value)


def _collaboration_graph(history_leaders, history_workers):
    edges = set()
    for leader, roster in zip(history_leaders, history_workers, strict=True):
        leader = _person_id(leader)
        if roster is None:
            continue
        for worker in roster:
            worker = _person_id(worker)
            if leader >= 0 and worker >= 0:
                edges.add((leader, worker))

    leaders = sorted({leader for leader, _ in edges})
    workers = sorted({worker for _, worker in edges})
    leader_nodes = {person: j for j, person in enumerate(leaders)}
    worker_nodes = {person: len(leaders) + j for j, person in enumerate(workers)}
    neighbors = [[] for _ in range(len(leaders) + len(workers))]
    for leader, worker in edges:
        left, right = leader_nodes[leader], worker_nodes[worker]
        neighbors[left].append(right)
        neighbors[right].append(left)
    return leader_nodes, worker_nodes, [sorted(row) for row in neighbors]


def _walks(neighbors, walks_per_node, walk_length, p, q, rng):
    starts = np.tile(np.arange(len(neighbors)), walks_per_node)
    rng.shuffle(starts)
    paths = np.empty((len(starts), walk_length), dtype=np.int32)
    for path, start in zip(paths, starts):
        path[0] = start
        previous, node = -1, int(start)
        for step in range(1, walk_length):
            adjacent = neighbors[node]
            degree = len(adjacent)
            if previous < 0 or p == q or degree == 1:
                following = adjacent[rng.integers(degree)]
            elif rng.random() < q / (q + (degree - 1) * p):
                # In a bipartite graph only the return node is distance 0
                # from the previous node. All other neighbors are distance 2.
                following = previous
            else:
                j = rng.integers(degree - 1)
                following = adjacent[-1] if adjacent[j] == previous else adjacent[j]
            path[step] = following
            previous, node = node, following
    return paths


def _adagrad(table, accumulator, indices, gradients, rate):
    ids, inverse = np.unique(indices, return_inverse=True)
    delta = np.zeros((len(ids), GRAPH_DIM), dtype=np.float32)
    np.add.at(delta, inverse, gradients)
    accumulator[ids] += delta * delta
    table[ids] -= rate * delta / (np.sqrt(accumulator[ids]) + 1e-8)


def _skipgram(walks, node_count, window, negatives, epochs, learning_rate, rng):
    # Both directions of every context window train the skip-gram objective.
    pairs = []
    for gap in range(1, min(window + 1, walks.shape[1])):
        first, second = walks[:, :-gap].ravel(), walks[:, gap:].ravel()
        pairs.extend(((first, second), (second, first)))
    centers, contexts = (np.concatenate(arrays) for arrays in zip(*pairs))
    noise = np.bincount(walks.ravel(), minlength=node_count) ** 0.75
    noise /= noise.sum()
    embeddings, outputs = rng.uniform(-0.5 / GRAPH_DIM, 0.5 / GRAPH_DIM,
                                     (2, node_count, GRAPH_DIM)).astype(np.float32)
    input_accumulator, output_accumulator = np.zeros_like(embeddings), np.zeros_like(outputs)
    for _ in range(epochs):
        order = rng.permutation(len(centers))
        for start in range(0, len(order), 256):
            batch = order[start:start + 256]
            source = centers[batch]
            noise_ids = rng.choice(node_count, size=(len(batch), negatives), p=noise)
            target = np.column_stack((contexts[batch], noise_ids))
            u, v = embeddings[source], outputs[target]
            logits = np.einsum("bd,bkd->bk", u, v)
            residual = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
            residual[:, 0] -= 1.0
            grad_in = np.einsum("bk,bkd->bd", residual, v)
            grad_out = residual[:, :, None] * u[:, None, :]
            _adagrad(embeddings, input_accumulator, source, grad_in, learning_rate)
            _adagrad(outputs, output_accumulator, target.ravel(),
                     grad_out.reshape(-1, GRAPH_DIM), learning_rate)
    return embeddings


def fit_node2vec(history_leaders, history_workers, *, walks_per_node=8,
                 walk_length=16, window=3, p=1.0, q=2.0, negatives=5,
                 epochs=3, learning_rate=0.025, seed=0):
    """Return (leader_vectors, worker_vectors), each keyed by local personnel ID.

    Fit on the earliest chronological training block. A documented collaboration
    adds an undirected, unweighted edge between two role-specific nodes.
    Repeated observations of a pair retain one edge. A missing or empty roster
    adds no edges. A person with both roles may appear in both returned maps.
    Nodes without observed collaborations have no vector.

    Each vector has 128 coordinates. The second-order walks and skip-gram
    negative-sampling settings are configurable implementation defaults.
    Keep both role tables fixed as retrieval history expands, including at
    calibration and test time.
    """
    counts = (walks_per_node, walk_length, window, negatives, epochs)
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
           or v < 1 for v in counts) or walk_length < 2:
        raise ValueError("walk_length must be >=2 and all counts must be positive integers")
    if not all(np.isfinite(v) and v > 0 for v in (p, q, learning_rate)):
        raise ValueError("p, q and learning_rate must be positive and finite")
    leaders, workers, neighbors = _collaboration_graph(history_leaders, history_workers)
    if not neighbors:
        return {}, {}
    rng = np.random.default_rng(seed)
    paths = _walks(neighbors, walks_per_node, walk_length, p, q, rng)
    vectors = _skipgram(paths, len(neighbors), window, negatives, epochs, learning_rate, rng)
    return ({person: vectors[node].copy() for person, node in leaders.items()},
            {person: vectors[node].copy() for person, node in workers.items()})
