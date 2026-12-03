"""Graph-augmented conditional utility and margin-ranking heads for JLWR.

Candidate order is a00, a01, a10, a11. Historical descriptors have shape
(N, 4, 8) or (N, 32). The candidate pack supplies pooled Node2Vec vectors
in ``graph`` with shape (N, 4, 128). Fit on cross-fitted training features.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from .features import construct_joint_feature_vector
from .graph import GRAPH_DIM
from .supervision import _boolean, _labels, leader_agreement


INITIALIZATION_SEED = 20261018
PAPER_UPDATES = 600
ACTION_DIM = 47 + 8 + GRAPH_DIM + 2
LEADER_DIM = 51 + 2 * GRAPH_DIM
_LABEL_KEYS = frozenset({"hit", "recall", "observed"})
_HEAD_FORMATS = {
    "conditional": ("jlwr.conditional.v3", "factor_graph"),
    "preference": ("jlwr.preference.v3", "graph_margin"),
}


def _descriptors(sem: Any, n: int) -> np.ndarray:
    sem = np.asarray(sem, dtype=np.float64)
    if sem.shape == (n, 4, 8):
        sem = sem.reshape(n, 32)
    if sem.shape != (n, 32) or not np.isfinite(sem).all():
        raise ValueError("sem must be finite with shape (N, 4, 8) or (N, 32)")
    return sem


def _inputs(pack: Mapping[str, Any], sem: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(pack["x"], dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 47 or not np.isfinite(x).all():
        raise ValueError("x must be a finite (N, 47) matrix")
    n = len(x)
    agree = leader_agreement(pack, n)
    changed = _boolean(pack["leader_changed"], (n,), "leader_changed")
    if not np.array_equal(~changed, agree):
        raise ValueError("leader_changed disagrees with the proposed leader identities")
    return x, _descriptors(sem, n), agree


def group_macro_weights(group_ids: Any, mask: Any | None = None) -> np.ndarray:
    """Equal eligible-group mass, then equal eligible-plan mass within each group.

    Groups without eligible plans receive no mass. An all-false mask returns
    zeros, allowing callers to explicitly handle the absence of supervision.
    """
    group_ids = np.asarray(group_ids)
    if group_ids.ndim != 1:
        raise ValueError("group_ids must be one-dimensional")
    if np.issubdtype(group_ids.dtype, np.number) and not np.isfinite(group_ids).all():
        raise ValueError("group_ids cannot contain nonfinite values")
    mask = np.ones(len(group_ids), dtype=bool) if mask is None else _boolean(mask, (len(group_ids),), "mask")
    result = np.zeros(len(group_ids), dtype=np.float64)
    if mask.any():
        keys, inverse, counts = np.unique(group_ids[mask], return_inverse=True, return_counts=True)
        result[mask] = 1.0 / (len(keys) * counts[inverse])
    return result


def _bootstrap(pack: Mapping[str, Any], n: int, seed: int, pool=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    groups = np.asarray(pack["group_ids"])
    if groups.shape != (n,) or n == 0:
        raise ValueError("fitting requires nonempty group_ids with shape (N,)")
    group_macro_weights(groups)  # Validate identifiers before sampling.
    keys, inverse = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    indices = np.arange(len(keys)) if pool is None else np.flatnonzero(np.isin(keys, pool))
    if not len(indices):
        raise ValueError("bootstrap requires at least one eligible fitting group")
    counts = np.bincount(rng.choice(indices, size=len(indices)), minlength=len(keys))
    return groups, inverse, counts


def _graph_vectors(pack: Mapping[str, Any], n: int) -> np.ndarray:
    if "graph" not in pack:
        raise ValueError("pack['graph'] must supply pooled Node2Vec vectors for the four teams")
    graph = np.asarray(pack["graph"], dtype=np.float64)
    if graph.shape != (n, 4, GRAPH_DIM) or not np.isfinite(graph).all():
        raise ValueError("graph must be finite with shape (N, 4, 128)")
    return graph


def conditional_features(pack: Mapping[str, Any], sem: Any) -> tuple[np.ndarray, np.ndarray]:
    """Use evidence from both leader branches and from each individual team."""
    x, sem, _ = _inputs(pack, sem)
    leader = np.column_stack([x, sem[:, 0], sem[:, 16], sem[:, 5], sem[:, 21]])
    graph = _graph_vectors(pack, len(x))
    # The classifier predicts one probability per leader proposal. Average the
    # base and adjusted team vectors for each proposal before concatenation.
    leader = np.column_stack([leader, graph[:, :2].mean(1), graph[:, 2:].mean(1)])
    worker = _action_features(x, sem, graph)
    return leader, worker


def _action_features(x, sem, graph):
    actions = np.arange(4)
    return construct_joint_feature_vector(x[:, None, :], sem.reshape(len(x), 4, 8),
                                         graph, actions // 2, actions % 2)


def preference_features(pack: Mapping[str, Any], sem: Any) -> np.ndarray:
    """Form [shared numerical features, history, pooled Node2Vec, b, c]."""
    x, sem, _ = _inputs(pack, sem)
    return _action_features(x, sem, _graph_vectors(pack, len(x)))


class ConditionalUtilityNet(torch.nn.Module):
    """Predict leader probability and expected recall conditional on a hit."""

    def __init__(self) -> None:
        super().__init__()
        self.leader = torch.nn.Sequential(torch.nn.Linear(LEADER_DIM, 16), torch.nn.Tanh(), torch.nn.Linear(16, 3))
        self.worker = torch.nn.Sequential(torch.nn.Linear(ACTION_DIM, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))

    def _utilities(self, probability, worker, agree):
        both = probability[:, 1] + probability[:, 2]
        leader_probability = torch.stack([
            torch.where(agree, both, probability[:, 1]),
            torch.where(agree, both, probability[:, 2]),
        ], dim=1)
        worker_recall = self.worker(worker).squeeze(-1).sigmoid()
        joint = leader_probability[:, [0, 0, 1, 1]] * worker_recall
        return joint, leader_probability, worker_recall, probability

    def forward(self, leader: torch.Tensor, worker: torch.Tensor, agree: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self._utilities(self.leader(leader).softmax(1), worker, agree)


class PreferenceNet(torch.nn.Module):
    """Shared scalar scorer for the four candidate assignments."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(ACTION_DIM, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1, bias=False)
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features).squeeze(-1)


def conditional_objective(
    net: ConditionalUtilityNet, leader: torch.Tensor, worker: torch.Tensor,
    agree: torch.Tensor, hit: torch.Tensor, recall: torch.Tensor,
    observed: torch.Tensor, leader_weights: torch.Tensor, joint_weights: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Leader NLL + conditional recall MSE + joint MSE; regularization is separate."""
    log_probability = net.leader(leader).log_softmax(1)
    joint, _, worker_recall, _ = net._utilities(log_probability.exp(), worker, agree)
    safe_recall = torch.where(observed[:, None], recall, torch.zeros_like(recall))
    joint_weights = joint_weights * observed
    truth = hit * safe_recall
    joint_mse = (joint_weights[:, None] * (joint - truth).square()).sum() / 4
    # Source classes are null, HCR, PRR. Both source probabilities contribute
    # to the label likelihood when their shared leader is the recorded leader.
    hcr_hit, prr_hit = hit[:, 0].bool(), hit[:, 2].bool()
    matching = torch.stack((~(hcr_hit | prr_hit), hcr_hit, prr_hit), dim=1)
    log_likelihood = torch.logsumexp(log_probability.masked_fill(~matching, -torch.inf), dim=1)
    leader_nll = -(leader_weights * log_likelihood).sum()
    conditional_weights = joint_weights[:, None] * hit
    conditional_mse = (conditional_weights * (worker_recall - safe_recall).square()).sum()
    conditional_mse = conditional_mse / conditional_weights.sum().clamp(min=1e-12)
    return leader_nll + conditional_mse + joint_mse, {
        "leader_nll": leader_nll,
        "conditional_worker_mse": conditional_mse,
        "joint_mse": joint_mse,
    }


def pair_targets(pack: Mapping[str, Any]) -> np.ndarray:
    """Observed final-combination utility differences; missing rosters yield zeros."""
    hit = np.asarray(pack["hit"], dtype=np.float64)
    recall = np.asarray(pack["recall"], dtype=np.float64)
    observed = np.asarray(pack["observed"], dtype=bool)
    safe_recall = np.where(observed[:, None], recall, 0.0)
    utility = hit * safe_recall
    return utility[:, :, None] - utility[:, None, :]


def preference_objective(values: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Normalized magnitude-weighted hinge loss, with margin one."""
    delta = values[:, :, None] - values[:, None, :]
    pair_weights = weights * (targets != 0)
    mass = pair_weights.sum()
    hinge = torch.relu(1.0 - targets.sign() * delta)
    return (pair_weights * hinge).sum() / torch.where(mass > 0, mass, torch.ones_like(mass))


def _validate_updates(updates: int) -> None:
    if isinstance(updates, bool) or not isinstance(updates, int) or updates < 1:
        raise ValueError("updates must be a positive integer (paper default: 600)")


def _state(net: torch.nn.Module) -> dict[str, list]:
    return {key: value.detach().cpu().numpy().tolist() for key, value in net.state_dict().items()}


def _initialize(net_class: type[torch.nn.Module], *, seed=INITIALIZATION_SEED) -> torch.nn.Module:
    # Keep a training run reproducible without modifying the caller's RNG state.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return net_class().double()


def _regularizer(net: torch.nn.Module) -> torch.Tensor:
    return sum(value.square().sum() for value in net.parameters()) / sum(value.numel() for value in net.parameters())


def fit_conditional(pack: Mapping[str, Any], sem: Any, bootstrap_seed: int, updates: int = PAPER_UPDATES,
                    *, initialization_seed: int = INITIALIZATION_SEED) -> dict[str, Any]:
    """Fit with leader labels on all sampled plans and roster labels where observed."""
    _validate_updates(updates)
    x, _, agree = _inputs(pack, sem)
    hit, recall, observed = _labels(pack, len(x), agree)
    leader, worker = conditional_features(pack, sem)
    groups, inverse, counts = _bootstrap(pack, len(x), bootstrap_seed)
    leader_weights = group_macro_weights(groups) * counts[inverse]
    leader_weights /= leader_weights.sum()
    joint_weights = group_macro_weights(groups, observed) * counts[inverse]
    if joint_weights.sum() > 0:
        joint_weights /= joint_weights.sum()
    keep = leader_weights > 0
    leader_mean = leader_weights @ leader
    leader_scale = np.sqrt(leader_weights @ ((leader - leader_mean) ** 2)).clip(min=1e-6)
    worker_mean = np.einsum("n,nad->d", leader_weights / 4, worker)
    worker_scale = np.sqrt(np.einsum("n,nad->d", leader_weights / 4, (worker-worker_mean)**2)).clip(min=1e-6)
    leader_z = np.clip((leader[keep] - leader_mean) / leader_scale, -5, 5)
    worker_z = np.clip((worker[keep] - worker_mean) / worker_scale, -5, 5)
    net = _initialize(ConditionalUtilityNet, seed=initialization_seed)
    torch.nn.init.zeros_(net.leader[2].weight)
    torch.nn.init.zeros_(net.worker[2].weight)
    none = (hit[:, 0] + hit[:, 2]) == 0
    mass = np.array([
        leader_weights @ none,
        leader_weights @ (hit[:, 0]*(~agree) + .5*hit[:, 0]*agree),
        leader_weights @ (hit[:, 2]*(~agree) + .5*hit[:, 2]*agree),
    ])
    prior = (len(counts)*mass + .5) / (len(counts) + 1.5)
    conditional_weights = joint_weights[:, None] * hit
    safe_recall = np.where(observed[:, None], recall, 0.0)
    mass = conditional_weights.sum()
    average = float((conditional_weights * safe_recall).sum() / mass) if mass else 0.5
    average = np.clip(average, 1e-6, 1-1e-6)
    with torch.no_grad():
        net.leader[2].bias.copy_(torch.tensor(np.log(prior)))
        net.worker[2].bias.fill_(np.log(average/(1-average)))
    args = [torch.tensor(value) for value in [
        leader_z, worker_z, agree[keep], hit[keep], recall[keep], observed[keep],
        leader_weights[keep], joint_weights[keep],
    ]]
    optimizer = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=0.)
    trace = []
    started = time.perf_counter()
    for step in range(1, updates+1):
        optimizer.zero_grad()
        loss, parts = conditional_objective(net, *args)
        total = loss + .1 * _regularizer(net)
        if not bool(torch.isfinite(total)):
            raise FloatingPointError("nonfinite conditional training loss")
        total.backward()
        optimizer.step()
        if step in {1, 100, 300, updates}:
            trace.append({"step": step, "loss": float(loss.detach()), **{key: float(value.detach()) for key, value in parts.items()}})
    schema, config = _HEAD_FORMATS["conditional"]
    return {
        "schema": schema, "config": config, "active": True,
        "bootstrap_seed": int(bootstrap_seed), "initialization_seed": int(initialization_seed),
        "parameters": sum(p.numel() for p in net.parameters()),
        "leader_input": LEADER_DIM, "worker_input": ACTION_DIM,
        "updates": updates, "paper_default_updates": PAPER_UPDATES,
        "regularization": .1, "learning_rate": .003,
        "leader_mean": leader_mean.tolist(), "leader_scale": leader_scale.tolist(),
        "worker_mean": worker_mean.tolist(), "worker_scale": worker_scale.tolist(), "state": _state(net),
        "fit_plans": int(keep.sum()), "fit_groups": int((counts > 0).sum()),
        "known_roster_plans": int((keep & observed).sum()),
        "seconds": time.perf_counter() - started, "learning_curve": trace,
    }


def fit_preference(pack: Mapping[str, Any], sem: Any, bootstrap_seed: int, updates: int = PAPER_UPDATES,
                   *, initialization_seed: int = INITIALIZATION_SEED, group_pool=None) -> dict[str, Any]:
    """Fit one pairwise margin scorer weighted by the absolute joint-utility gap."""
    _validate_updates(updates)
    raw, _, agree = _inputs(pack, sem)
    _, _, observed = _labels(pack, len(raw), agree)
    features = preference_features(pack, sem)
    targets = pair_targets(pack)
    if group_pool is None:
        group_ids = np.asarray(pack["group_ids"])
        group_pool = np.unique(group_ids[observed] if observed.any() else group_ids)
    groups, inverse, counts = _bootstrap(pack, len(raw), bootstrap_seed, pool=group_pool)
    row = group_macro_weights(groups, observed) * counts[inverse]
    weights = row[:, None, None] * np.abs(targets) / 12
    total_mass = weights.sum()
    net = _initialize(PreferenceNet, seed=initialization_seed)
    torch.nn.init.zeros_(net.layers[2].weight)
    schema, config = _HEAD_FORMATS["preference"]
    result = {
        "schema": schema, "config": config, "input": ACTION_DIM, "hidden": 16,
        "parameters": sum(p.numel() for p in net.parameters()),
        "bootstrap_seed": int(bootstrap_seed), "initialization_seed": int(initialization_seed),
        "requested_updates": updates, "paper_default_updates": PAPER_UPDATES, "regularization": 1., "learning_rate": .003,
        "bootstrap_nonzero_groups": int((counts > 0).sum()), "pool_groups": len(group_pool),
        "loss": "weighted_hinge", "margin": 1.0,
    }
    if total_mass <= 0:
        return {**result, "active": False, "reason": "no_observed_utility_gap_in_bootstrap",
                "updates": 0, "mean": [0.]*ACTION_DIM, "scale": [1.]*ACTION_DIM, "state": _state(net),
                "plans_with_utility_gap": 0, "ordered_nonzero_pairs": 0, "seconds": 0., "learning_curve": []}
    keep = weights.sum((1, 2)) > 0
    # The standardizer uses all sampled, observed fitting plans, including
    # plans for which the four utilities tie. Labels only weight the loss.
    row_weights = row / row.sum()
    mean = np.einsum("n,nad->d", row_weights / 4, features)
    scale = np.sqrt(np.einsum("n,nad->d", row_weights / 4, (features-mean)**2)).clip(min=1e-6)
    z = np.clip((features[keep] - mean) / scale, -5, 5)
    xx, yy, ww = torch.tensor(z), torch.tensor(targets[keep]), torch.tensor(weights[keep])
    optimizer = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=0.)
    trace = []
    started = time.perf_counter()
    for step in range(1, updates+1):
        optimizer.zero_grad()
        loss = preference_objective(net(xx), yy, ww)
        penalty = _regularizer(net)
        total = loss + penalty
        if not bool(torch.isfinite(total)):
            raise FloatingPointError("nonfinite preference training loss")
        total.backward()
        optimizer.step()
        if step in {1, 100, 300, updates}:
            trace.append({"step": step, "pair_hinge_loss": float(loss.detach()), "mean_parameter_square": float(penalty.detach())})
    return {
        **result, "active": True, "updates": updates, "mean": mean.tolist(), "scale": scale.tolist(), "state": _state(net),
        "plans_with_utility_gap": int(keep.sum()), "ordered_nonzero_pairs": int((weights[keep] > 0).sum()),
        "seconds": time.perf_counter()-started, "learning_curve": trace,
    }


def validate_heads(heads: Sequence[Mapping[str, Any]], *, kind: str) -> None:
    """Check the serialized format and architecture of each ensemble member."""
    if len(heads) == 0:
        raise ValueError("at least one fitted head is required")
    expected = _HEAD_FORMATS[kind]
    if any(not isinstance(head, Mapping) or (head.get("schema"), head.get("config")) != expected
           for head in heads):
        raise ValueError(f"{kind} heads require schema {expected[0]} and configuration {expected[1]}")


def _normalization(head: Mapping[str, Any], mean_key: str, scale_key: str, dimension: int) -> tuple[np.ndarray, np.ndarray]:
    mean = np.asarray(head[mean_key], dtype=np.float64)
    scale = np.asarray(head[scale_key], dtype=np.float64)
    if mean.shape != (dimension,) or scale.shape != (dimension,):
        raise ValueError("fitted normalization has an incompatible dimension")
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("fitted normalization must be finite with positive scales")
    return mean, scale


def _restore(net_class: type[torch.nn.Module], head: Mapping[str, Any]) -> torch.nn.Module:
    net = _initialize(net_class)
    state = {key: torch.tensor(value, dtype=torch.float64) for key, value in head["state"].items()}
    if not all(bool(torch.isfinite(value).all()) for value in state.values()):
        raise ValueError("fitted weights contain nonfinite values")
    net.load_state_dict(state)
    net.eval()
    return net


def predict_conditional(pack: Mapping[str, Any], sem: Any, heads: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    """Predict joint (N,M,4), leader (N,M,2), and worker (N,M,4) arrays."""
    if _LABEL_KEYS.intersection(pack):
        raise ValueError("prediction pack must omit hit, recall, and observed")
    validate_heads(heads, kind="conditional")
    leader, worker = conditional_features(pack, sem)
    agree = leader_agreement(pack, len(leader))
    joint_out, leader_out, worker_out = [], [], []
    for head in heads:
        net = _restore(ConditionalUtilityNet, head)
        lm, ls = _normalization(head, "leader_mean", "leader_scale", LEADER_DIM)
        wm, ws = _normalization(head, "worker_mean", "worker_scale", ACTION_DIM)
        ll = torch.tensor(np.clip((leader-lm)/ls, -5, 5))
        ww = torch.tensor(np.clip((worker-wm)/ws, -5, 5))
        with torch.no_grad():
            joint, lp, wr, _ = net(ll, ww, torch.tensor(agree))
        joint_out.append(joint.numpy())
        leader_out.append(lp.numpy())
        worker_out.append(wr.numpy())
    return {"joint": np.stack(joint_out, axis=1), "leader": np.stack(leader_out, axis=1), "worker": np.stack(worker_out, axis=1)}


def predict_preference(pack: Mapping[str, Any], sem: Any, heads: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """Predict centered candidate potentials with shape (N,M,4)."""
    if _LABEL_KEYS.intersection(pack):
        raise ValueError("prediction pack must omit hit, recall, and observed")
    validate_heads(heads, kind="preference")
    features = preference_features(pack, sem)
    output = []
    for head in heads:
        net = _restore(PreferenceNet, head)
        mean, scale = _normalization(head, "mean", "scale", ACTION_DIM)
        z = np.clip((features-mean)/scale, -5, 5)
        with torch.no_grad():
            values = net(torch.tensor(z)).numpy()
        output.append(values-values.mean(1, keepdims=True))
    return np.stack(output, axis=1)
