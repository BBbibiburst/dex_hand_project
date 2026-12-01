"""Grouped-CV reachability bound and epoch-zero baseline for P28."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from apps.evaluate_tactile_712d_gan import grouped_bootstrap, metrics
from apps.evaluate_tactile_p26_candidates import fixed_probe, linear_family
from apps.evaluate_tactile_p27_support import amplitude_features
from apps.train_tactile_712d_gan import (
    LogRobustNormalizer,
    PATCH_OFFSETS,
    StageQuantileTransport,
)


STAGES = ("CLOSE", "HOLD", "LIFT")
PROBE_SEEDS = (11, 12, 13)


def stable_int(value: str) -> int:
    return int(hashlib.sha256(value.encode()).hexdigest()[:16], 16)


def trajectory_source(unit: str, stage: str) -> str:
    marker = f"/{stage}/"
    if marker not in unit:
        raise ValueError(f"Cannot recover trajectory source from {unit!r}")
    return unit.split(marker, 1)[0]


def digest_windows(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def lineage_audit(data: dict) -> tuple[np.ndarray, dict]:
    groups = data["sim_group"].astype(str)
    units = data["sim_unit"].astype(str)
    stages = data["sim_stage"].astype(str)
    sources = np.asarray([trajectory_source(unit, stage) for unit, stage in zip(units, stages)])
    source_hashes = {}
    source_groups = {}
    for source in sorted(set(sources)):
        selected = np.flatnonzero(sources == source)
        order = np.argsort(units[selected])
        source_hashes[source] = digest_windows(data["sim"][selected[order]])
        source_groups[source] = sorted(set(groups[selected]))
    hash_to_groups: dict[str, set[str]] = {}
    for source, digest in source_hashes.items():
        hash_to_groups.setdefault(digest, set()).update(source_groups[source])
    parents = {group: group for group in set(groups)}

    def find(value: str) -> str:
        while parents[value] != value:
            parents[value] = parents[parents[value]]
            value = parents[value]
        return value

    def union(first: str, second: str) -> None:
        a, b = find(first), find(second)
        if a != b:
            parents[max(a, b)] = min(a, b)

    for related in hash_to_groups.values():
        related = sorted(related)
        for group in related[1:]:
            union(related[0], group)
    refined = np.asarray([find(group) for group in groups])
    audit = {
        "initial_groups": len(set(groups)),
        "lineage_groups_after_hash_union": len(set(refined)),
        "episode_sources": len(source_hashes),
        "trajectory_hashes": len(set(source_hashes.values())),
        "duplicate_trajectory_hashes_across_initial_groups": sum(
            len(value) > 1 for value in hash_to_groups.values()
        ),
        "source_in_multiple_initial_groups": sum(len(value) > 1 for value in source_groups.values()),
        "all_windows_of_source_share_group": all(len(value) == 1 for value in source_groups.values()),
        "source_manifest": {
            source: {"trajectory_hash": source_hashes[source], "initial_groups": source_groups[source]}
            for source in source_hashes
        },
    }
    return refined, audit


def fold_map(groups: np.ndarray, folds: int) -> dict[str, int]:
    return {group: stable_int(group) % folds for group in sorted(set(groups.astype(str)))}


def balanced_indices(
    groups: np.ndarray,
    stages: np.ndarray,
    allowed_groups: set[str],
    per_group_stage: int,
    maximum: int,
) -> np.ndarray:
    selected = []
    for group in sorted(allowed_groups):
        for stage in STAGES:
            candidates = np.flatnonzero((groups == group) & (stages == stage))
            if len(candidates) > per_group_stage:
                positions = np.linspace(0, len(candidates) - 1, per_group_stage).round().astype(int)
                candidates = candidates[positions]
            selected.extend(candidates.tolist())
    result = np.asarray(selected, dtype=int)
    if len(result) > maximum:
        result = result[np.linspace(0, len(result) - 1, maximum).round().astype(int)]
    return result


def epoch_zero_fit_transform(
    sim_train: np.ndarray,
    real_train: np.ndarray,
    sim_stage_train: np.ndarray,
    real_stage_train: np.ndarray,
    sim_values: np.ndarray,
    sim_stages: np.ndarray,
) -> np.ndarray:
    transport = StageQuantileTransport().fit(
        sim_train, real_train, sim_stage_train, real_stage_train
    )
    transported_train = transport.transform(sim_train, sim_stage_train)
    transported = transport.transform(sim_values, sim_stages)
    sim_norm = LogRobustNormalizer().fit(transported_train)
    real_norm = LogRobustNormalizer().fit(real_train)
    normalized = sim_norm.transform(transported)
    import torch

    with torch.inference_mode():
        return real_norm.inverse_tensor(torch.from_numpy(normalized)).numpy()


def stage_sample(
    real: np.ndarray,
    real_groups: np.ndarray,
    real_stages: np.ndarray,
    donor_groups: set[str],
    requested_stages: np.ndarray,
    rng: np.random.Generator,
    session_balanced: bool,
) -> np.ndarray:
    output = []
    donors = sorted(donor_groups)
    counters = {stage: 0 for stage in STAGES}
    for stage in requested_stages.astype(str):
        valid_groups = [
            group for group in donors if np.any((real_groups == group) & (real_stages == stage))
        ]
        if not valid_groups:
            raise RuntimeError(f"No donor group for stage {stage}")
        if session_balanced:
            group = valid_groups[counters[stage] % len(valid_groups)]
            counters[stage] += 1
            candidates = np.flatnonzero((real_groups == group) & (real_stages == stage))
        else:
            candidates = np.flatnonzero(
                np.isin(real_groups, valid_groups) & (real_stages == stage)
            )
        output.append(real[int(rng.choice(candidates))])
    return np.asarray(output, dtype=np.float32)


def probe_fold(
    fake_train: np.ndarray,
    real_train: np.ndarray,
    fake_eval: np.ndarray,
    real_eval: np.ndarray,
    fake_groups: np.ndarray,
    real_groups: np.ndarray,
    fake_stages: np.ndarray,
    real_stages: np.ndarray,
) -> tuple[list[dict], dict]:
    joined = np.concatenate((fake_train, real_train, fake_eval, real_eval))
    labels = np.concatenate(
        (
            np.zeros(len(fake_train)),
            np.ones(len(real_train)),
            np.zeros(len(fake_eval)),
            np.ones(len(real_eval)),
        )
    ).astype(int)
    split = np.asarray(
        ["train"] * (len(fake_train) + len(real_train))
        + ["validation"] * (len(fake_eval) + len(real_eval))
    )
    groups = np.concatenate(
        (
            np.asarray(["train"] * (len(fake_train) + len(real_train))),
            np.char.add("sim:", fake_groups.astype(str)),
            np.char.add("real:", real_groups.astype(str)),
        )
    )
    stages = np.concatenate(
        (np.asarray(["train"] * (len(fake_train) + len(real_train))), fake_stages, real_stages)
    ).astype(str)
    logged = np.log1p(np.clip(joined, 0, None)).reshape(len(joined), -1)
    train = split == "train"
    mean, scale = logged[train].mean(0), np.maximum(logged[train].std(0), 0.05)
    x = np.clip((logged - mean) / scale, -8, 8).astype(np.float32)
    rows, scores_by_probe = [], {}
    for kind in ("logistic", "mlp"):
        for seed in PROBE_SEEDS:
            scores = fixed_probe(x, labels, split, kind, seed)
            chosen = split == "validation"
            row = metrics(labels[chosen], scores[chosen])
            row.update(
                {
                    "probe": kind,
                    "seed": seed,
                    "grouped_ba_95ci": grouped_bootstrap(labels[chosen], scores[chosen], groups[chosen]),
                    "by_stage": {
                        stage: metrics(labels[chosen & (stages == stage)], scores[chosen & (stages == stage)])
                        for stage in STAGES
                    },
                }
            )
            rows.append(row)
            scores_by_probe[f"{kind}_{seed}"] = scores[chosen].tolist()
    scores = __import__("apps.evaluate_tactile_712d_gan", fromlist=["knn_scores"]).knn_scores(
        x, labels, split
    )
    chosen = split == "validation"
    row = metrics(labels[chosen], scores[chosen])
    row.update(
        {
            "probe": "knn",
            "seed": None,
            "grouped_ba_95ci": grouped_bootstrap(labels[chosen], scores[chosen], groups[chosen]),
            "by_stage": {
                stage: metrics(labels[chosen & (stages == stage)], scores[chosen & (stages == stage)])
                for stage in STAGES
            },
        }
    )
    rows.append(row)
    scores_by_probe["knn"] = scores[chosen].tolist()
    oof = {
        "labels": labels[chosen].tolist(),
        "groups": groups[chosen].tolist(),
        "stages": stages[chosen].tolist(),
        "scores": scores_by_probe,
    }
    return rows, oof


def diagnostic_families(fake_train, real_train, fake_eval, real_eval) -> dict:
    result = {
        "mask_only": linear_family(
            (real_train > 0).reshape(len(real_train), -1).astype(np.float32),
            (fake_train > 0).reshape(len(fake_train), -1).astype(np.float32),
            (real_eval > 0).reshape(len(real_eval), -1).astype(np.float32),
            (fake_eval > 0).reshape(len(fake_eval), -1).astype(np.float32),
        ),
        "amplitude_only": linear_family(
            amplitude_features(real_train), amplitude_features(fake_train),
            amplitude_features(real_eval), amplitude_features(fake_eval),
        ),
    }
    for index in range(16):
        left, right = PATCH_OFFSETS[index : index + 2]
        result[f"patch_{index:02d}"] = linear_family(
            np.log1p(real_train[..., left:right]).reshape(len(real_train), -1),
            np.log1p(fake_train[..., left:right]).reshape(len(fake_train), -1),
            np.log1p(real_eval[..., left:right]).reshape(len(real_eval), -1),
            np.log1p(fake_eval[..., left:right]).reshape(len(fake_eval), -1),
        )
    return result


def aggregate_oof(folds: list[dict]) -> dict:
    labels = np.concatenate([np.asarray(fold["labels"]) for fold in folds])
    groups = np.concatenate([np.asarray(fold["groups"]) for fold in folds])
    stages = np.concatenate([np.asarray(fold["stages"]) for fold in folds])
    keys = folds[0]["scores"]
    result = {}
    for key in keys:
        scores = np.concatenate([np.asarray(fold["scores"][key]) for fold in folds])
        row = metrics(labels, scores)
        row["grouped_ba_95ci"] = grouped_bootstrap(labels, scores, groups)
        row["by_stage"] = {
            stage: metrics(labels[stages == stage], scores[stages == stage]) for stage in STAGES
        }
        result[key] = row
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--maximum", type=int, default=240)
    args = parser.parse_args()
    with np.load(args.dataset) as payload:
        data = {key: np.asarray(payload[key]) for key in payload.files}
    train_real = data["real_split"].astype(str) == "train"
    train_sim = data["sim_split"].astype(str) == "train"
    refined_sim, lineage = lineage_audit(data)
    real_groups, sim_groups = data["real_group"].astype(str), refined_sim.astype(str)
    real_fold, sim_fold = fold_map(real_groups[train_real], args.folds), fold_map(
        sim_groups[train_sim], args.folds
    )
    split_integrity = {
        "folds": args.folds,
        "p24_train_only": True,
        "historical_validation_read": False,
        "historical_test_read": False,
        "real_train_groups": len(set(real_groups[train_real])),
        "sim_train_groups": len(set(sim_groups[train_sim])),
        "lineage": lineage,
        "real_fold_counts": {str(i): sum(value == i for value in real_fold.values()) for i in range(args.folds)},
        "sim_fold_counts": {str(i): sum(value == i for value in sim_fold.values()) for i in range(args.folds)},
    }
    experiments = {"A_epoch_zero": [], "B_pooled": [], "B_session_balanced": []}
    diagnostics = {key: [] for key in experiments}
    oof = {key: [] for key in experiments}
    for fold in range(args.folds):
        held_real = {group for group, value in real_fold.items() if value == fold}
        outer_train_real = {group for group, value in real_fold.items() if value != fold}
        held_sim = {group for group, value in sim_fold.items() if value == fold}
        outer_train_sim = {group for group, value in sim_fold.items() if value != fold}
        ordered_real = sorted(outer_train_real, key=stable_int)
        donor_groups = set(ordered_real[::2])
        probe_real_groups = set(ordered_real[1::2])
        if not probe_real_groups:
            raise RuntimeError("No probe-positive Real groups")
        real_all_train_idx = balanced_indices(real_groups, data["real_stage"], outer_train_real, 3, args.maximum)
        sim_train_idx = balanced_indices(sim_groups, data["sim_stage"], outer_train_sim, 3, args.maximum)
        real_eval_idx = balanced_indices(real_groups, data["real_stage"], held_real, 6, args.maximum)
        sim_eval_idx = balanced_indices(sim_groups, data["sim_stage"], held_sim, 6, args.maximum)
        mapped_train = epoch_zero_fit_transform(
            data["sim"][sim_train_idx], data["real"][real_all_train_idx],
            data["sim_stage"][sim_train_idx], data["real_stage"][real_all_train_idx],
            data["sim"][sim_train_idx], data["sim_stage"][sim_train_idx],
        )
        mapped_eval = epoch_zero_fit_transform(
            data["sim"][sim_train_idx], data["real"][real_all_train_idx],
            data["sim_stage"][sim_train_idx], data["real_stage"][real_all_train_idx],
            data["sim"][sim_eval_idx], data["sim_stage"][sim_eval_idx],
        )
        rows, fold_oof = probe_fold(
            mapped_train, data["real"][real_all_train_idx], mapped_eval, data["real"][real_eval_idx],
            sim_groups[sim_eval_idx], real_groups[real_eval_idx],
            data["sim_stage"][sim_eval_idx], data["real_stage"][real_eval_idx],
        )
        experiments["A_epoch_zero"].append({"fold": fold, "results": rows})
        oof["A_epoch_zero"].append(fold_oof)
        diagnostics["A_epoch_zero"].append(
            diagnostic_families(mapped_train, data["real"][real_all_train_idx], mapped_eval, data["real"][real_eval_idx])
        )
        probe_real_idx = balanced_indices(real_groups, data["real_stage"], probe_real_groups, 6, args.maximum)
        rng = np.random.default_rng(20261027 + fold)
        for name, balanced in (("B_pooled", False), ("B_session_balanced", True)):
            fake_train = stage_sample(
                data["real"], real_groups, data["real_stage"], donor_groups,
                data["sim_stage"][sim_train_idx], rng, balanced,
            )
            fake_eval = stage_sample(
                data["real"], real_groups, data["real_stage"], donor_groups,
                data["sim_stage"][sim_eval_idx], rng, balanced,
            )
            rows, fold_oof = probe_fold(
                fake_train, data["real"][probe_real_idx], fake_eval, data["real"][real_eval_idx],
                sim_groups[sim_eval_idx], real_groups[real_eval_idx],
                data["sim_stage"][sim_eval_idx], data["real_stage"][real_eval_idx],
            )
            experiments[name].append(
                {
                    "fold": fold,
                    "donor_real_groups": sorted(donor_groups),
                    "probe_positive_real_groups": sorted(probe_real_groups),
                    "results": rows,
                }
            )
            oof[name].append(fold_oof)
            diagnostics[name].append(
                diagnostic_families(fake_train, data["real"][probe_real_idx], fake_eval, data["real"][real_eval_idx])
            )
    aggregate = {name: aggregate_oof(value) for name, value in oof.items()}
    required = [
        row for key, row in aggregate["B_session_balanced"].items()
        if key.startswith("logistic_") or key.startswith("mlp_")
    ]
    upper_passed = all(
        row["domain_confusion"] >= 0.90 and 0.475 <= row["roc_auc"] <= 0.525
        for row in required
    )
    output = {
        "split_integrity": split_integrity,
        "fold_results": experiments,
        "aggregate_results": aggregate,
        "diagnostics": diagnostics,
        "upper_bound_passed": upper_passed,
        "transport_c_executed": False,
        "stop_reason": None if upper_passed else "Session-balanced Real sampling upper bound failed.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({"upper_bound_passed": upper_passed, "aggregate": aggregate}, indent=2))


if __name__ == "__main__":
    main()
