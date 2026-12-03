"""Candidate identities and supervision shared by training and calibration."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def _boolean(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    value = np.asarray(value)
    if value.shape != shape or not np.isin(value, [False, True]).all():
        raise ValueError(f"{name} must have shape {shape} with boolean/0/1 values")
    return value.astype(bool)


def leader_agreement(pack, n):
    leaders = np.asarray(pack["leaders"])
    if leaders.shape != (n, 4) or leaders.dtype.kind not in "iu" or (leaders < 0).any():
        raise ValueError("leaders must contain four nonnegative integer proposals per plan")
    if not (np.array_equal(leaders[:, 0], leaders[:, 1]) and
            np.array_equal(leaders[:, 2], leaders[:, 3])):
        raise ValueError("candidate order requires leaders a00=a01 and a10=a11")
    return leaders[:, 0] == leaders[:, 2]


def _labels(pack: Mapping[str, Any], n: int, agree: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hit = _boolean(pack["hit"], (n, 4), "hit").astype(np.float64)
    observed = _boolean(pack["observed"], (n,), "observed")
    recall = np.asarray(pack["recall"], dtype=np.float64)
    if recall.shape != (n, 4):
        raise ValueError("recall must have shape (N, 4)")
    if not np.array_equal(hit[:, 0], hit[:, 1]) or not np.array_equal(hit[:, 2], hit[:, 3]):
        raise ValueError("leader hits must agree for candidates sharing a leader")
    if not np.array_equal(hit[agree, 0], hit[agree, 2]):
        raise ValueError("identical leader proposals must have identical hit labels")
    if ((hit[:, 0] + hit[:, 2])[~agree] > 1).any():
        raise ValueError("distinct leader proposals cannot both match one recorded leader")
    known_recall = recall[observed]
    if not np.isfinite(known_recall).all() or ((known_recall < 0) | (known_recall > 1)).any():
        raise ValueError("observed recalls must be finite and lie in [0, 1]")
    if "worker_top5" in pack:
        workers = np.asarray(pack["worker_top5"])
        if workers.shape != (n, 4, 5):
            raise ValueError("worker_top5 must have shape (N, 4, 5)")
        crews = np.sort(workers[observed], axis=2)
        for action in range(1, 4):
            same_crew = (crews[:, :action] == crews[:, action:action + 1]).all(2)
            gaps = known_recall[:, :action] - known_recall[:, action:action + 1]
            if np.any(np.abs(gaps[same_crew]) > 1e-12):
                raise ValueError("the same worker set must have the same observed recall")
    return hit, recall, observed
