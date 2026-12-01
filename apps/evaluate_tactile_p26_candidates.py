"""Evaluate P26 candidates on the frozen grouped validation split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from apps.diagnose_tactile_p25_gan import feature_families
from apps.evaluate_tactile_712d_gan import (
    Probe,
    generate,
    grouped_bootstrap,
    knn_scores,
    metrics,
)


def select(split: np.ndarray, name: str, maximum: int) -> np.ndarray:
    indices = np.flatnonzero(split.astype(str) == name)
    if len(indices) > maximum:
        positions = np.linspace(0, len(indices) - 1, maximum).round().astype(int)
        indices = indices[positions]
    return indices


def fixed_probe(x: np.ndarray, y: np.ndarray, split: np.ndarray, kind: str, seed: int):
    torch.manual_seed(seed)
    model = Probe(x.shape[1], kind)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-3 if kind == "mlp" else 2e-3, weight_decay=1e-3
    )
    tx = torch.from_numpy(x)
    ty = torch.from_numpy(y.astype(np.float32))
    train = split == "train"
    for _ in range(120 if kind == "mlp" else 100):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.binary_cross_entropy_with_logits(model(tx[train]), ty[train])
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.inference_mode():
        return torch.sigmoid(model(tx)).numpy()


def linear_family(real_train, fake_train, real_val, fake_val) -> dict:
    x_train = np.concatenate((fake_train, real_train)).astype(np.float32)
    x_val = np.concatenate((fake_val, real_val)).astype(np.float32)
    y_train = np.concatenate((np.zeros(len(fake_train)), np.ones(len(real_train)))).astype(int)
    y_val = np.concatenate((np.zeros(len(fake_val)), np.ones(len(real_val)))).astype(int)
    mean, scale = x_train.mean(0), np.maximum(x_train.std(0), 0.05)
    x_train = np.clip((x_train - mean) / scale, -8, 8)
    x_val = np.clip((x_val - mean) / scale, -8, 8)
    split = np.asarray(["train"] * len(x_train) + ["validation"] * len(x_val))
    x = np.concatenate((x_train, x_val))
    y = np.concatenate((y_train, y_val))
    scores = fixed_probe(x, y, split, "logistic", 20261027)
    return metrics(y[split == "validation"], scores[split == "validation"])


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
    indices = {}
    for domain in ("real", "sim"):
        for split_name in ("train", "validation"):
            indices[(domain, split_name)] = select(
                data[f"{domain}_split"], split_name, args.maximum
            )
    sim_indices = np.concatenate((indices[("sim", "train")], indices[("sim", "validation")]))
    generated = generate(checkpoint, data["sim"][sim_indices], data["sim_stage"][sim_indices])
    generated_train = generated[: len(indices[("sim", "train")])]
    generated_val = generated[len(indices[("sim", "train")]) :]
    real_train = data["real"][indices[("real", "train")]]
    real_val = data["real"][indices[("real", "validation")]]
    joined = np.concatenate((generated_train, real_train, generated_val, real_val))
    labels = np.concatenate(
        (
            np.zeros(len(generated_train)),
            np.ones(len(real_train)),
            np.zeros(len(generated_val)),
            np.ones(len(real_val)),
        )
    ).astype(int)
    split = np.asarray(
        ["train"] * (len(generated_train) + len(real_train))
        + ["validation"] * (len(generated_val) + len(real_val))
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
    logged = np.log1p(np.clip(joined, 0.0, None)).reshape(len(joined), -1)
    train = split == "train"
    mean, scale = logged[train].mean(0), np.maximum(logged[train].std(0), 0.05)
    x = np.clip((logged - mean) / scale, -8, 8).astype(np.float32)
    results = []
    for kind in ("logistic", "mlp"):
        for seed in args.probe_seeds:
            scores = fixed_probe(x, labels, split, kind, seed)
            selected = split == "validation"
            result = metrics(labels[selected], scores[selected])
            result.update(
                {
                    "probe": kind,
                    "seed": seed,
                    "grouped_ba_95ci": grouped_bootstrap(
                        labels[selected], scores[selected], groups[selected]
                    ),
                    "by_stage": {
                        stage: metrics(
                            labels[selected & (stages == stage)],
                            scores[selected & (stages == stage)],
                        )
                        for stage in ("CLOSE", "HOLD", "LIFT")
                    },
                }
            )
            results.append(result)
    scores = knn_scores(x, labels, split)
    selected = split == "validation"
    result = metrics(labels[selected], scores[selected])
    result.update(
        {
            "probe": "knn",
            "seed": None,
            "grouped_ba_95ci": grouped_bootstrap(
                labels[selected], scores[selected], groups[selected]
            ),
            "by_stage": {
                stage: metrics(
                    labels[selected & (stages == stage)], scores[selected & (stages == stage)]
                )
                for stage in ("CLOSE", "HOLD", "LIFT")
            },
        }
    )
    results.append(result)
    families = {}
    family_real_train, family_fake_train = (
        feature_families(real_train),
        feature_families(generated_train),
    )
    family_real_val, family_fake_val = feature_families(real_val), feature_families(generated_val)
    for name in family_real_train:
        families[name] = linear_family(
            family_real_train[name],
            family_fake_train[name],
            family_real_val[name],
            family_fake_val[name],
        )
    collapse = {
        "shape": list(generated.shape),
        "finite": bool(np.isfinite(generated).all()),
        "minimum": float(generated.min()),
        "maximum": float(generated.max()),
        "zero_fraction": float(np.mean(generated == 0)),
        "unique_windows": int(len(np.unique(generated.reshape(len(generated), -1), axis=0))),
        "mean_taxel_std": float(np.mean(np.std(generated.reshape(-1, 712), axis=0))),
        "constant_taxel_fraction": float(
            np.mean(np.std(generated.reshape(-1, 712), axis=0) < 1e-8)
        ),
    }
    passed = all(
        row["domain_confusion"] >= 0.90 and 0.475 <= row["roc_auc"] <= 0.525
        for row in results
        if row["probe"] in {"logistic", "mlp"}
    )
    output = {
        "checkpoint": str(args.checkpoint),
        "candidate": checkpoint.get("p26_mode", checkpoint.get("p25_repair", "unknown")),
        "counts": {f"{key[0]}_{key[1]}": len(value) for key, value in indices.items()},
        "results": results,
        "feature_families": {
            key: value for key, value in families.items() if not key.startswith("patch_")
        },
        "patches": {key: value for key, value in families.items() if key.startswith("patch_")},
        "collapse": collapse,
        "passed": passed,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {"candidate": output["candidate"], "results": results, "collapse": collapse}, indent=2
        )
    )


if __name__ == "__main__":
    main()
