"""Evaluate P27 explicit support candidates on development validation groups."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from apps.evaluate_tactile_712d_gan import (
    grouped_bootstrap,
    knn_scores,
    metrics,
    normalizer,
    transport_from_checkpoint,
)
from apps.evaluate_tactile_p26_candidates import fixed_probe, linear_family, select
from apps.train_tactile_712d_gan import PATCH_OFFSETS
from apps.train_tactile_p27_support import SupportAmplitudeGenerator


def generate_p27(checkpoint: dict, sim: np.ndarray, stages: np.ndarray):
    transport = transport_from_checkpoint(checkpoint)
    transported = transport.transform(sim, stages)
    sim_norm = normalizer(checkpoint["sim_normalizer"])
    real_norm = normalizer(checkpoint["real_normalizer"])
    values = torch.from_numpy(sim_norm.transform(transported))
    model = SupportAmplitudeGenerator(window=int(checkpoint["window"]))
    model.load_state_dict(checkpoint["p27_generator"])
    model.eval()
    median = torch.as_tensor(real_norm.median)
    scale = torch.as_tensor(real_norm.scale)
    zero_level = ((torch.zeros(712) - median) / scale)[None, None]
    with torch.inference_mode():
        _, hard, probability, amplitude_z = model(values, zero_level)
        amplitude = real_norm.inverse_tensor(amplitude_z) + 1e-6
        output = hard * amplitude
    return output.numpy(), hard.numpy(), probability.numpy()


def support_features(values: np.ndarray) -> np.ndarray:
    active = values > 0
    output = []
    for index in range(16):
        left, right = PATCH_OFFSETS[index : index + 2]
        patch = active[..., left:right]
        counts = patch.sum(-1)
        previous, current = patch[:, :-1], patch[:, 1:]
        output.append(
            np.column_stack(
                (
                    counts.mean(1),
                    counts.std(1),
                    np.quantile(counts, (0.25, 0.5, 0.75), axis=1).T,
                    (~previous & ~current).mean((1, 2)),
                    (~previous & current).mean((1, 2)),
                    (previous & ~current).mean((1, 2)),
                    (previous & current).mean((1, 2)),
                )
            )
        )
    return np.concatenate(output, axis=1).astype(np.float32)


def amplitude_features(values: np.ndarray) -> np.ndarray:
    output = []
    logged = np.log1p(np.clip(values, 0, None))
    for index in range(16):
        left, right = PATCH_OFFSETS[index : index + 2]
        patches = logged[..., left:right]
        rows = []
        for patch in patches:
            positive = patch[patch > 0]
            rows.append(
                np.zeros(7, dtype=np.float32)
                if not len(positive)
                else np.asarray(
                    [
                        positive.mean(),
                        positive.std(),
                        *np.quantile(positive, (0.1, 0.5, 0.9, 0.99)),
                        positive.max(),
                    ],
                    dtype=np.float32,
                )
            )
        output.append(np.asarray(rows))
    return np.concatenate(output, axis=1)


def collapse(values: np.ndarray, hard: np.ndarray) -> dict:
    inactive_exact = bool(np.all(values[hard == 0] == 0))
    active_positive = bool(np.all(values[hard == 1] > 0))
    return {
        "shape": list(values.shape),
        "finite": bool(np.isfinite(values).all()),
        "nonnegative": bool(np.all(values >= 0)),
        "mask_binary": bool(np.array_equal(hard, hard.astype(bool))),
        "inactive_output_exact_zero": inactive_exact,
        "active_output_strict_positive": active_positive,
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "zero_fraction": float(np.mean(values == 0)),
        "unique_windows": int(len(np.unique(values.reshape(len(values), -1), axis=0))),
        "mean_taxel_std": float(np.mean(np.std(values.reshape(-1, 712), axis=0))),
        "constant_taxel_fraction": float(np.mean(np.std(values.reshape(-1, 712), axis=0) < 1e-8)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maximum", type=int, default=500)
    parser.add_argument("--probe-seeds", type=int, nargs="+", default=(11, 12, 13))
    args = parser.parse_args()
    with np.load(args.dataset) as payload:
        data = {key: np.asarray(payload[key]) for key in payload.files}
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    indices = {
        (domain, split_name): select(data[f"{domain}_split"], split_name, args.maximum)
        for domain in ("real", "sim")
        for split_name in ("train", "validation")
    }
    sim_idx = np.concatenate((indices[("sim", "train")], indices[("sim", "validation")]))
    generated, hard, probability = generate_p27(
        checkpoint, data["sim"][sim_idx], data["sim_stage"][sim_idx]
    )
    cut = len(indices[("sim", "train")])
    fake_train, fake_val = generated[:cut], generated[cut:]
    real_train, real_val = (
        data["real"][indices[("real", "train")]],
        data["real"][indices[("real", "validation")]],
    )
    joined = np.concatenate((fake_train, real_train, fake_val, real_val))
    labels = np.concatenate(
        (np.zeros(len(fake_train)), np.ones(len(real_train)), np.zeros(len(fake_val)), np.ones(len(real_val)))
    ).astype(int)
    split = np.asarray(
        ["train"] * (len(fake_train) + len(real_train))
        + ["validation"] * (len(fake_val) + len(real_val))
    )
    groups = np.concatenate(
        (
            np.char.add("sim:", data["sim_group"][indices[("sim", "train")]].astype(str)),
            np.char.add("real:", data["real_group"][indices[("real", "train")]].astype(str)),
            np.char.add("sim:", data["sim_group"][indices[("sim", "validation")]].astype(str)),
            np.char.add("real:", data["real_group"][indices[("real", "validation")]].astype(str)),
        )
    )
    stages = np.concatenate(
        (
            data["sim_stage"][indices[("sim", "train")]],
            data["real_stage"][indices[("real", "train")]],
            data["sim_stage"][indices[("sim", "validation")]],
            data["real_stage"][indices[("real", "validation")]],
        )
    ).astype(str)
    logged = np.log1p(joined).reshape(len(joined), -1)
    train = split == "train"
    mean, scale = logged[train].mean(0), np.maximum(logged[train].std(0), 0.05)
    x = np.clip((logged - mean) / scale, -8, 8).astype(np.float32)
    results = []
    for kind in ("logistic", "mlp"):
        for seed in args.probe_seeds:
            scores = fixed_probe(x, labels, split, kind, seed)
            selected = split == "validation"
            row = metrics(labels[selected], scores[selected])
            row.update(
                {
                    "probe": kind,
                    "seed": seed,
                    "grouped_ba_95ci": grouped_bootstrap(labels[selected], scores[selected], groups[selected]),
                    "by_stage": {
                        stage: metrics(labels[selected & (stages == stage)], scores[selected & (stages == stage)])
                        for stage in ("CLOSE", "HOLD", "LIFT")
                    },
                }
            )
            results.append(row)
    scores = knn_scores(x, labels, split)
    selected = split == "validation"
    row = metrics(labels[selected], scores[selected])
    row.update(
        {
            "probe": "knn",
            "seed": None,
            "grouped_ba_95ci": grouped_bootstrap(labels[selected], scores[selected], groups[selected]),
            "by_stage": {
                stage: metrics(labels[selected & (stages == stage)], scores[selected & (stages == stage)])
                for stage in ("CLOSE", "HOLD", "LIFT")
            },
        }
    )
    results.append(row)
    diagnostics = {
        "mask_only": linear_family(
            (real_train > 0).reshape(len(real_train), -1).astype(np.float32),
            (fake_train > 0).reshape(len(fake_train), -1).astype(np.float32),
            (real_val > 0).reshape(len(real_val), -1).astype(np.float32),
            (fake_val > 0).reshape(len(fake_val), -1).astype(np.float32),
        ),
        "amplitude_only": linear_family(
            amplitude_features(real_train), amplitude_features(fake_train),
            amplitude_features(real_val), amplitude_features(fake_val),
        ),
        "support_statistics": linear_family(
            support_features(real_train), support_features(fake_train),
            support_features(real_val), support_features(fake_val),
        ),
    }
    patches = {}
    for index in range(16):
        left, right = PATCH_OFFSETS[index : index + 2]
        patches[f"patch_{index:02d}"] = linear_family(
            np.log1p(real_train[..., left:right]).reshape(len(real_train), -1),
            np.log1p(fake_train[..., left:right]).reshape(len(fake_train), -1),
            np.log1p(real_val[..., left:right]).reshape(len(real_val), -1),
            np.log1p(fake_val[..., left:right]).reshape(len(fake_val), -1),
        )
    validity = collapse(generated, hard)
    required = [row for row in results if row["probe"] in {"logistic", "mlp"}]
    passed = all(
        row["domain_confusion"] >= 0.90 and 0.475 <= row["roc_auc"] <= 0.525
        for row in required
    )
    output = {
        "candidate": "explicit_support_conditional_amplitude",
        "checkpoint": str(args.checkpoint),
        "counts": {f"{d}_{s}": len(v) for (d, s), v in indices.items()},
        "results": results,
        "diagnostics": diagnostics,
        "patches": patches,
        "collapse": validity,
        "probability": {
            "minimum": float(probability.min()),
            "maximum": float(probability.max()),
            "mean": float(probability.mean()),
        },
        "passed": passed,
        "historical_test_read": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({"results": results, "diagnostics": diagnostics, "collapse": validity}, indent=2))


if __name__ == "__main__":
    main()
