"""Audit exact-zero and effective activation support for P27."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from apps.evaluate_tactile_712d_gan import generate
from apps.train_tactile_712d_gan import PATCH_OFFSETS


THRESHOLDS = (0.0, 1e-6, 1e-4, 1e-3, 1e-2)
STAGES = ("CLOSE", "HOLD", "LIFT")


def transition_rates(active: np.ndarray) -> dict[str, float]:
    previous, current = active[:, :-1], active[:, 1:]
    return {
        "stay_inactive": float(np.mean(~previous & ~current)),
        "appear": float(np.mean(~previous & current)),
        "disappear": float(np.mean(previous & ~current)),
        "stay_active": float(np.mean(previous & current)),
    }


def summarize(values: np.ndarray, stages: np.ndarray) -> dict:
    exact = values > 0
    patches = {}
    for index in range(16):
        left, right = PATCH_OFFSETS[index : index + 2]
        active = exact[..., left:right]
        counts = active.sum(-1)
        patches[f"patch_{index:02d}"] = {
            "zero_fraction": float(np.mean(~active)),
            "active_count": {
                "mean": float(counts.mean()),
                "std": float(counts.std()),
                "p05": float(np.quantile(counts, 0.05)),
                "p50": float(np.quantile(counts, 0.50)),
                "p95": float(np.quantile(counts, 0.95)),
                "maximum": int(counts.max()),
            },
            "transitions": transition_rates(active),
        }
    by_stage = {}
    for stage in STAGES:
        selected = stages.astype(str) == stage
        active = exact[selected]
        by_stage[stage] = {
            "windows": int(selected.sum()),
            "zero_fraction": float(np.mean(~active)),
            "transitions": transition_rates(active),
        }
    return {
        "windows": int(len(values)),
        "exact_zero_fraction": float(np.mean(values == 0)),
        "positive_value_quantiles": {
            str(level): float(np.quantile(values[values > 0], level))
            for level in (0.0, 0.01, 0.05, 0.5, 0.95, 0.99, 1.0)
        },
        "threshold_sensitivity": {
            f"{threshold:g}": float(np.mean(values <= threshold)) for threshold in THRESHOLDS
        },
        "by_stage": by_stage,
        "patches": patches,
        "transitions": transition_rates(exact),
    }


def select(data: dict, domain: str, split_name: str) -> np.ndarray:
    return np.flatnonzero(data[f"{domain}_split"].astype(str) == split_name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--baseline-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.dataset) as payload:
        data = {key: np.asarray(payload[key]) for key in payload.files}
    checkpoint = torch.load(args.baseline_checkpoint, map_location="cpu", weights_only=False)
    result = {"thresholds": list(THRESHOLDS), "historical_test_read": False, "splits": {}}
    for split_name in ("train", "validation"):
        real_idx, sim_idx = select(data, "real", split_name), select(data, "sim", split_name)
        baseline = generate(checkpoint, data["sim"][sim_idx], data["sim_stage"][sim_idx])
        result["splits"][split_name] = {
            "real": summarize(data["real"][real_idx], data["real_stage"][real_idx]),
            "sim": summarize(data["sim"][sim_idx], data["sim_stage"][sim_idx]),
            "epoch_zero": summarize(baseline, data["sim_stage"][sim_idx]),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        split_name: {
            domain: result["splits"][split_name][domain]["exact_zero_fraction"]
            for domain in ("real", "sim", "epoch_zero")
        }
        for split_name in ("train", "validation")
    }, indent=2))


if __name__ == "__main__":
    main()
