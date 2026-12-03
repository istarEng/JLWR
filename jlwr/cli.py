"""Command-line evaluation for supplementary JLWR input arrays."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .baselines import BASELINE_NAMES
from .experiment import run_temporal_evaluation


def _load_config(path):
    source = path.read_text(encoding="utf-8")
    try:
        config = json.loads(source)
    except json.JSONDecodeError:
        try:
            import yaml
        except ImportError as err:
            raise ValueError("YAML configs require PyYAML; JSON configs work with the standard library") from err
        config = yaml.safe_load(source)
    if not isinstance(config, dict):
        raise ValueError("config must contain a mapping")
    allowed = {"data", "seeds", "updates", "folds", "train_fraction", "calibration_fraction",
               "graph_options", "predictions", "baselines"}
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    for name in ("data", "predictions"):
        if name in config:
            config[name] = path.parent / config[name]
    return config


def _summary(reports):
    result = {}
    methods = set(reports[0]["metrics_percent"])
    if any(set(run["metrics_percent"]) != methods for run in reports[1:]):
        raise ValueError("all seeds must evaluate the same methods; specify --baselines or supply aligned caches")
    for stage, first in reports[0]["metrics_percent"].items():
        stage_summary = {}
        for metric in first:
            values = [report["metrics_percent"][stage][metric] for report in reports]
            if any(value is None for value in values):
                mean = sd = None
            else:
                mean = float(np.mean(values))
                sd = float(np.std(values, ddof=1)) if len(values) > 1 else None
            stage_summary[metric] = {"mean": mean, "sample_sd": sd}
        result[stage] = stage_summary
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Train and evaluate JLWR on chronologically separated task groups.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""NPZ schema (no pickled objects):
  All modes  group_ids, timestamps, recorded_leaders, recorded_workers (-1 padding).
  From ranks hcr_leader_scores, prr_leader_scores, hcr_worker_scores, leader_valid,
             worker_valid, embeddings, history_text_prefixes; optional history_keys.
  From packs x [N,47], graph [N,4,128], descriptors [N,4,8] or [N,32],
             leaders [N,4], worker_top5 [N,4,5].
  Both modes optionally accept ija_choice [N] from a fitted IJA.
  Provide time- and group-isolated upstream predictions. Prepared features must
  share a training-only Node2Vec basis. Supplying labels for held-out groups
  serves calibration or evaluation only. Metrics are group-macro percentages.

Example: python -m jlwr.model --data private_inputs.npz --seeds 0 1 2""",
    )
    parser.add_argument("--data", type=Path,
                        help="input NPZ; {seed} in its path selects a separate ranker cache per run")
    parser.add_argument("--config", type=Path, help="JSON or YAML config; relative paths use its directory")
    parser.add_argument("--seeds", nargs="+", type=int,
                        help="independent initialization seeds (default: 0 1 2)")
    parser.add_argument("--updates", type=int, help="AdamW updates per head (default: 600)")
    parser.add_argument("--folds", type=int, help="forward training folds for score-level inputs (default: 3)")
    parser.add_argument("--train-fraction", type=float, help="earlier development fraction (default: 0.8)")
    parser.add_argument("--calibration-fraction", type=float, help="held-out fraction of development (default: 0.2)")
    parser.add_argument("--baselines", nargs="+", choices=BASELINE_NAMES,
                        help="paper baselines to evaluate alongside IJA, URS and JLWR")
    parser.add_argument("--predictions", type=Path, help="optional output NPZ with test row IDs and selections by seed")
    args = parser.parse_args(argv)
    try:
        options = _load_config(args.config) if args.config else {}
        for key, value in vars(args).items():
            if key != "config" and value is not None:
                options[key] = value
        if "data" not in options:
            parser.error("supply --data INPUT.npz or a config containing data")
        seeds = options.pop("seeds", [0, 1, 2])
        if (not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds)
                or any(type(seed) is not int or seed < 0 for seed in seeds)):
            raise ValueError("seeds must be distinct nonnegative integers")
        target = options.pop("predictions", None)
        data_path = options.pop("data")
        paths = [Path(str(data_path).replace("{seed}", str(seed))) for seed in seeds]
        if target and any(target.resolve() == path.resolve() for path in paths):
            raise ValueError("predictions must use a different path from the input data")
        reports, outputs = [], {}
        previous_path = None
        cohort = None
        for seed, path in zip(seeds, paths):
            if path != previous_path:
                with np.load(path, allow_pickle=False) as archive:
                    data = dict(archive)
                # Different upstream initializations must evaluate identical plan rows
                # and ground truth before their metrics can be averaged across seeds.
                fields = ("group_ids", "timestamps", "recorded_leaders", "recorded_workers")
                if cohort is not None and any(not np.array_equal(data[k], cohort[k]) for k in fields):
                    raise ValueError("per-seed inputs must align on group, time and recorded personnel")
                cohort = {k: data[k] for k in fields}
                previous_path = path
            report, predictions = run_temporal_evaluation(data, seed=seed, **options)
            reports.append(report)
            if target:
                for key, values in predictions.items():
                    outputs[f"seed_{seed}_{key}"] = values
        summary = _summary(reports)
        if target:
            with target.open("wb") as out:
                np.savez_compressed(out, **outputs)
        print(json.dumps({"runs": reports, "across_seeds_percent": summary},
                         indent=2, allow_nan=False))
    except (KeyError, ValueError, OSError) as err:
        parser.exit(2, f"JLWR: {err}\n")
