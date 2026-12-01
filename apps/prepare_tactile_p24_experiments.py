"""Prepare P24 expanded-Real, expanded-both, and group-fraction datasets."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from apps.train_tactile_712d_gan import atomic_json, sha256


ROOT = Path("outputs/tactile_p24_data_expansion_gan_2026-10-26")


def load(path):
    with np.load(path) as payload:
        return {key: np.asarray(payload[key]) for key in payload.files}


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)


def group_subset(data, fraction):
    output = {}
    masks = {}
    for domain in ("real", "sim"):
        splits, groups = data[f"{domain}_split"], data[f"{domain}_group"]
        train_groups = sorted(
            set(groups[splits == "train"]),
            key=lambda value: hashlib.sha256(value.encode()).hexdigest(),
        )
        keep_count = max(1, int(round(len(train_groups) * fraction)))
        keep = set(train_groups[:keep_count])
        masks[domain] = (splits != "train") | np.isin(groups, list(keep))
    for key, value in data.items():
        if key.startswith("real_") or key == "real":
            output[key] = value[masks["real"]]
        elif key.startswith("sim_") or key == "sim":
            output[key] = value[masks["sim"]]
        else:
            output[key] = value
    return output


def main():
    expanded = load(ROOT / "dataset_712d_expanded.npz")
    p23 = load(Path("outputs/tactile_p23_712d_gan_2026-10-26/dataset_712d.npz"))
    real_only = {
        key: value for key, value in expanded.items() if key.startswith("real_") or key == "real"
    }
    real_only.update(
        {key: value for key, value in p23.items() if key.startswith("sim_") or key == "sim"}
    )
    save(ROOT / "experiments/expanded_real_only.npz", real_only)
    save(ROOT / "experiments/expanded_both.npz", expanded)
    fractions = {}
    for fraction in (0.25, 0.50, 0.75, 1.00):
        path = ROOT / f"experiments/fraction_{int(fraction * 100):03d}.npz"
        data = group_subset(expanded, fraction)
        save(path, data)
        fractions[str(fraction)] = {
            "path": str(path),
            "sha256": sha256(path),
            "real_train_groups": len(set(data["real_group"][data["real_split"] == "train"])),
            "sim_train_groups": len(set(data["sim_group"][data["sim_split"] == "train"])),
            "real_train_windows": int(np.sum(data["real_split"] == "train")),
            "sim_train_windows": int(np.sum(data["sim_split"] == "train")),
        }
    atomic_json(
        ROOT / "experiments/manifest.json",
        {
            "expanded_real_only": {
                "path": str(ROOT / "experiments/expanded_real_only.npz"),
                "sha256": sha256(ROOT / "experiments/expanded_real_only.npz"),
            },
            "expanded_both": {
                "path": str(ROOT / "experiments/expanded_both.npz"),
                "sha256": sha256(ROOT / "experiments/expanded_both.npz"),
            },
            "fractions": fractions,
        },
    )


if __name__ == "__main__":
    main()
