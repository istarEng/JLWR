"""Composition of the released JLWR heads and calibrated selection rules."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from .supervision import _labels, leader_agreement
from .selection import (
    URS_POLICIES, PREFERENCE_POLICIES, candidate_diagnostics, preference_diagnostics,
    urs_choose, preference_choose, calibrate_urs, calibrate_preference,
)

BOOTSTRAP_SEEDS = tuple(range(20261019, 20261024))


def inference_pack(pack):
    """Explicitly remove supervision from a pack before any inference call."""
    return {key: value for key, value in pack.items()
            if key not in {"hit", "recall", "observed"}}


def _semantic(sem, n):
    sem = np.asarray(sem, dtype=np.float64)
    if sem.shape == (n, 32):
        sem = sem.reshape(n, 4, 8)
    if sem.shape != (n, 4, 8) or not np.isfinite(sem).all():
        raise ValueError("descriptors must be finite N x 4 x 8 or N x 32")
    return sem


class JLWR:
    """Five-member JLWR core, with explicit upstream and calibration interfaces.

    Call ``fit_heads`` on cross-fitted training features. Supply IJA choices
    from ``reference.ija_reference`` to inference and calibration. Policies
    retain their reference until calibrated.
    """

    def __init__(self, conditional_heads, preference_heads, *, urs_policy=None,
                 preference_policy=None):
        from .learning import validate_heads

        if len(conditional_heads) != 5 or len(preference_heads) != 5:
            raise ValueError("JLWR requires five members in each ensemble")
        validate_heads(conditional_heads, kind="conditional")
        validate_heads(preference_heads, kind="preference")
        self.conditional_heads = deepcopy(list(conditional_heads))
        self.preference_heads = deepcopy(list(preference_heads))
        self.urs_policy = deepcopy(URS_POLICIES[0] if urs_policy is None else urs_policy)
        self.preference_policy = deepcopy(PREFERENCE_POLICIES[0] if preference_policy is None else preference_policy)

    @classmethod
    def fit_heads(cls, pack, descriptors, *, updates=600, bootstrap_seeds=BOOTSTRAP_SEEDS,
                  initialization_seed=20261018):
        """Fit conditional heads and bootstrap preference heads on disjoint group pools."""
        from .learning import fit_conditional, fit_preference

        seeds = tuple(bootstrap_seeds)
        if len(seeds) != 5 or len(set(seeds)) != 5:
            raise ValueError("provide five distinct group-bootstrap seeds")
        n = len(pack["x"])
        _, _, observed = _labels(pack, n, leader_agreement(pack, n))
        groups = np.asarray(pack["group_ids"])
        if groups.shape != (n,):
            raise ValueError("group_ids must have shape (N,)")
        eligible_groups = np.unique(groups[observed])
        if len(eligible_groups) < len(seeds):
            raise ValueError("five disjoint preference bootstraps require at least five observed-roster groups")
        rng = np.random.default_rng(seeds)
        pools = np.array_split(rng.permutation(eligible_groups), len(seeds))
        conditional = [fit_conditional(pack, descriptors, s, updates=updates,
                                       initialization_seed=initialization_seed) for s in seeds]
        preference = [fit_preference(pack, descriptors, s, updates=updates,
                                     initialization_seed=initialization_seed, group_pool=pool)
                      for s, pool in zip(seeds, pools)]
        return cls(conditional, preference)

    def predict_heads(self, pack, descriptors):
        """Return predictions without accepting labels in the inference pack."""
        from .learning import predict_conditional, predict_preference

        return (predict_conditional(pack, descriptors, self.conditional_heads),
                predict_preference(pack, descriptors, self.preference_heads))

    def calibrate_from_oof(self, pack, descriptors, ija_choice,
                           conditional_joint, preference_potential):
        """Calibrate from caller-supplied group-held predictions, not in-sample fits.

        The caller owns prediction provenance and must exclude outer evaluation
        groups. Calibrate URS against IJA. Then calibrate the final preference
        gate against the references selected by that URS policy.
        """
        n = len(pack["x"])
        sem = _semantic(descriptors, n)
        hit, recall, observed = _labels(pack, n, leader_agreement(pack, n))
        groups = np.asarray(pack["group_ids"])
        if groups.shape != (n,):
            raise ValueError("group_ids must have shape (N,)")
        if np.issubdtype(groups.dtype, np.number) and not np.isfinite(groups).all():
            raise ValueError("group_ids must contain finite identifiers")
        if len(np.unique(groups[observed])) < 2:
            raise ValueError("calibration requires at least two observed-roster groups")
        utility = hit * np.where(observed[:, None], recall, 0.0)
        evidence = candidate_diagnostics(pack["leaders"], pack["worker_top5"], sem, ija_choice)
        index, urs_log = calibrate_urs(utility, groups, observed, evidence, conditional_joint)
        urs_policy = deepcopy(URS_POLICIES[index])
        reference = urs_choose(evidence, conditional_joint, urs_policy)
        preference = preference_diagnostics(pack["leaders"], pack["worker_top5"], sem,
                                            reference, preference_potential)
        index, gate_log = calibrate_preference(utility, groups, observed, preference)
        self.urs_policy = urs_policy
        self.preference_policy = deepcopy(PREFERENCE_POLICIES[index])
        return {"URS": urs_log, "JLWR": gate_log}

    def recommend(self, pack, descriptors, ija_choice):
        """Return IJA, URS and JLWR indices and the personnel selected by JLWR."""
        from .learning import predict_conditional, predict_preference

        conditional = predict_conditional(pack, descriptors, self.conditional_heads)
        sem = _semantic(descriptors, len(pack["x"]))
        evidence = candidate_diagnostics(pack["leaders"], pack["worker_top5"], sem, ija_choice)
        ija = evidence["reference_index"]
        urs = urs_choose(evidence, conditional["joint"], self.urs_policy)
        final = urs.copy()
        if self.preference_policy["rule"] != "keep":
            potential = predict_preference(pack, descriptors, self.preference_heads)
            scores = preference_diagnostics(pack["leaders"], pack["worker_top5"], sem, urs, potential)
            final = preference_choose(scores, self.preference_policy)
        rows = np.arange(len(final))
        return {
            "ija_choice": ija, "urs_choice": urs, "jlwr_choice": final,
            "leader": np.asarray(pack["leaders"])[rows, final],
            "workers": np.asarray(pack["worker_top5"])[rows, final],
        }

    def to_dict(self):
        """Portable fitted state. Real-data fitted states are not public artifacts."""
        return deepcopy({
            "format": "jlwr-core-4",
            "model_name": "JLWR",
            "conditional_heads": self.conditional_heads,
            "preference_heads": self.preference_heads,
            "urs_policy": self.urs_policy,
            "preference_policy": self.preference_policy,
        })

    @classmethod
    def from_dict(cls, state):
        if state.get("format") != "jlwr-core-4" or state.get("model_name") != "JLWR":
            raise ValueError("unsupported JLWR state format")
        return cls(state["conditional_heads"], state["preference_heads"],
                   urs_policy=state["urs_policy"], preference_policy=state["preference_policy"])

    def save(self, path):
        """Save to an explicitly supplied controlled path; never runs automatically."""
        Path(path).write_text(json.dumps(self.to_dict(), allow_nan=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


if __name__ == "__main__":
    from .cli import main
    main()
