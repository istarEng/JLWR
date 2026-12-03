"""Fit the Initial Joint Allocator from group-held, upstream candidate features.

The paper specifies the IJA targets, bootstrap, and decision rule but does not
specify the provisional predictor families. This implementation uses a
multinomial linear leader classifier and regularized linear regressors. To use
externally fitted predictors, call reference.ija_reference directly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .evaluation import _group_codes
from .reference import ija_reference
from .supervision import _boolean, _labels, leader_agreement


def _features(pack):
    x = np.asarray(pack["x"], dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 47 or not np.isfinite(x).all():
        raise ValueError("IJA requires a finite N x 47 feature matrix")
    return x


def _standardized_design(x, mean, scale):
    return np.column_stack((np.ones(len(x)), (x - mean) / scale))


def _group_weights(codes):
    if len(codes) == 0:
        return np.empty(0)
    sizes = np.bincount(codes)
    return 1.0 / (sizes[codes] * np.count_nonzero(sizes))


def _ridge(design, targets, weights):
    """Fit outputs jointly with a free intercept; empty supervision gives zero."""
    if not len(weights):
        return np.zeros((design.shape[1], targets.shape[1]))
    weights = weights / weights.sum()
    gram = design.T @ (weights[:, None] * design)
    penalty = np.full(design.shape[1], 0.01)
    penalty[0] = 0.0
    return np.linalg.solve(gram + np.diag(penalty), design.T @ (weights[:, None] * targets))


def _softmax(logits):
    scores = np.exp(logits - logits.max(axis=1, keepdims=True))
    return scores / scores.sum(axis=1, keepdims=True)


def _fit_leader(design, hit, agree, weights):
    # Labels are [neither, PRR, HCR]. If the two correct proposals agree, the
    # label likelihood is the sum of their probabilities, not two positives.
    targets = np.column_stack((~hit[:, [0, 2]].any(axis=1), hit[:, 2], hit[:, 0]))
    shared = agree & hit[:, 0]
    targets = targets.astype(float)
    coefficients = np.zeros((design.shape[1], 3))
    gram = design.T @ (design * weights[:, None])
    step = 1.0 / (np.linalg.eigvalsh(gram)[-1] + 0.01)
    for _ in range(250):
        logits = design @ coefficients
        probabilities = _softmax(logits)
        targets[shared, 1:] = _softmax(logits[shared, 1:])
        gradient = design.T @ (weights[:, None] * (probabilities - targets))
        gradient[1:] += 0.01 * coefficients[1:]
        coefficients -= step * gradient
        if np.max(np.abs(gradient)) < 1e-7:
            break
    return coefficients


@dataclass
class InitialJointAllocator:
    """IJA provisional heads, five contrast regressors and fitting-group gallery."""

    fitting_groups: frozenset
    leader_coef: np.ndarray
    recall_coef: np.ndarray
    gain_coef: np.ndarray
    contrast_coef: np.ndarray
    gallery: dict

    @classmethod
    def fit(cls, pack, *, seed=0):
        """Fit on cross-fitted candidates from the training groups only.

        The provisional leader classifier uses all leader labels. Base shortlist
        recall is supervised on observed rosters where the proposed leader was
        correct. Correction gains use the observed within-branch recall change.
        Contrast regressors and the gallery use only observed plans with two
        distinct proposed leaders. Each bootstrap samples whole groups.
        """
        x = _features(pack)
        agree = leader_agreement(pack, len(x))
        hit, recall, observed = _labels(pack, len(x), agree)
        groups = np.asarray(pack["group_ids"])
        if groups.shape != (len(x),):
            raise ValueError("group_ids must include one ID per fitting row")
        codes = _group_codes(groups)
        weights = _group_weights(codes)
        mean = weights @ x
        scale = np.sqrt(weights @ (x - mean) ** 2).clip(min=1e-6)
        design = _standardized_design(x, mean, scale)
        leader_coef = _fit_leader(design, hit.astype(bool), agree, weights)
        recall_heads = []
        for action in (2, 0):  # ija_reference expects base recall in PRR, HCR order.
            valid = observed & (hit[:, action] == 1)
            recall_heads.append(_ridge(design[valid], recall[valid, action, None],
                                       _group_weights(codes[valid])))
        recall_coef = np.column_stack(recall_heads)
        r = recall[observed]
        gain_coef = _ridge(design[observed], r[:, [1, 3]] - r[:, [0, 2]],
                           _group_weights(codes[observed]))

        competing = observed & ~agree
        utility = hit[competing] * recall[competing]
        # Column 2*c_HCR+c_PRR is the PRR minus HCR utility for that pair.
        contrasts = utility[:, [2, 3, 2, 3]] - utility[:, [0, 0, 1, 1]]
        _, group, sizes = np.unique(codes[competing], return_inverse=True, return_counts=True)
        n_groups = len(sizes)

        def group_means(values):
            result = np.zeros((n_groups, values.shape[1]))
            np.add.at(result, group, values)
            return result / sizes[:, None]

        gallery = {
            "mean": mean,
            "scale": scale,
            "centroids": group_means(design[competing, 1:]),
            "contrasts": group_means(contrasts),
            "absolute_contrasts": group_means(np.abs(contrasts)),
        }
        rng = np.random.default_rng(seed)
        contrast_heads = np.zeros((5, design.shape[1], 4))
        if n_groups:
            for member in range(5):
                draw = rng.integers(n_groups, size=n_groups)
                multiplicity = np.bincount(draw, minlength=n_groups)
                boot_weights = multiplicity[group] / sizes[group]
                contrast_heads[member] = _ridge(design[competing], contrasts, boot_weights)
        return cls(frozenset(groups.tolist()), leader_coef, recall_coef, gain_coef,
                   contrast_heads, gallery)

    def predict(self, pack):
        """Return provisional candidate indices for label-free, held-out plans."""
        if {"hit", "recall", "observed"}.intersection(pack):
            raise ValueError("IJA prediction pack must omit hit, recall, and observed")
        x = _features(pack)
        if "group_ids" in pack:
            groups = np.asarray(pack["group_ids"])
            if groups.shape != (len(x),):
                raise ValueError("group_ids must include one ID per inference row")
            if not self.fitting_groups.isdisjoint(groups.tolist()):
                raise ValueError("IJA query groups overlap the fitting population")
        agree = leader_agreement(pack, len(x))
        changed = _boolean(pack["leader_changed"], (len(x),), "leader_changed")
        if not np.array_equal(changed, ~agree):
            raise ValueError("leader_changed disagrees with the proposed leaders")
        worker_changed = _boolean(pack["worker_changed"], (len(x), 2), "worker_changed")
        design = _standardized_design(x, self.gallery["mean"], self.gallery["scale"])
        choice, _ = ija_reference(
            _softmax(design @ self.leader_coef),
            np.clip(design @ self.recall_coef, 0, 1),
            np.clip(design @ self.gain_coef, -1, 1),
            changed,
            worker_changed,
            np.einsum("nd,mdc->nmc", design, self.contrast_coef),
            x=x, gallery=self.gallery,
        )
        return choice
