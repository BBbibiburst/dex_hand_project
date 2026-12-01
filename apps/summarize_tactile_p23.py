"""Create the P23 candidate summary and figures from completed runs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from matplotlib import pyplot as plt

from apps.evaluate_tactile_712d_gan import generate
from apps.train_tactile_712d_gan import PATCH_OFFSETS, PATCH_SHAPES, atomic_json, sha256


ROOT = Path("outputs/tactile_p23_712d_gan_2026-10-26")


def main():
    with np.load(ROOT / "dataset_712d.npz") as payload:
        data = {key: np.asarray(payload[key]) for key in payload.files}
    candidates = []
    fig, axis = plt.subplots(figsize=(9, 5))
    for directory in sorted(ROOT.glob("seed_*")):
        checkpoint_path = directory / "checkpoint.pt"
        if not checkpoint_path.is_file():
            continue
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        curve = json.loads((directory / "training_curve.json").read_text(encoding="utf-8"))
        validation = max(curve, key=lambda item: item["selection"])
        candidates.append(
            {
                "seed": checkpoint["seed"],
                "epochs_completed": checkpoint["epochs_completed"],
                "parameter_count": checkpoint["parameter_count"],
                "quantile_transport": checkpoint.get("quantile_transport", False),
                "coral_transport": checkpoint.get("coral_transport", False),
                "moment_weight": checkpoint.get("moment_weight"),
                "identity_weight": checkpoint.get("identity_weight"),
                "marginal_weight": checkpoint.get("marginal_weight", 0.0),
                "projection_weight": checkpoint.get("projection_weight", 0.0),
                "pair_weight": checkpoint.get("pair_weight", 0.0),
                "best_validation": validation["validation"],
                "checkpoint_sha256": sha256(checkpoint_path),
            }
        )
        axis.plot(
            [item["epoch"] for item in curve],
            [item["g_loss"] for item in curve],
            label=f"seed {checkpoint['seed']}",
        )
    axis.set_xlabel("epoch")
    axis.set_ylabel("generator loss")
    axis.set_title("P23 generator training curves")
    axis.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(ROOT / "training_curves.png", dpi=180)
    plt.close(fig)

    checkpoint = torch.load(ROOT / "seed_5/checkpoint.pt", map_location="cpu", weights_only=False)
    generated = generate(checkpoint, data["sim"], data["sim_stage"])
    indices = {
        "Real": np.flatnonzero(data["real_split"] == "test")[0],
        "Sim": np.flatnonzero(data["sim_split"] == "test")[0],
    }
    examples = {
        "Real": data["real"][indices["Real"], -1],
        "Sim": data["sim"][indices["Sim"], -1],
        "Generated": generated[indices["Sim"], -1],
    }
    fig, axes = plt.subplots(3, 16, figsize=(24, 6))
    for row, (domain, frame) in enumerate(examples.items()):
        for patch_index, shape in enumerate(PATCH_SHAPES):
            patch = frame[PATCH_OFFSETS[patch_index] : PATCH_OFFSETS[patch_index + 1]].reshape(
                shape
            )
            axes[row, patch_index].imshow(patch, cmap="magma", aspect="auto")
            axes[row, patch_index].set_xticks([])
            axes[row, patch_index].set_yticks([])
            if row == 0:
                axes[row, patch_index].set_title(str(patch_index), fontsize=8)
            if patch_index == 0:
                axes[row, patch_index].set_ylabel(domain)
    fig.suptitle("Real / Sim / Generated patch frames (canonical candidate order)")
    fig.tight_layout()
    fig.savefig(ROOT / "patch_visualization.png", dpi=180)
    plt.close(fig)
    final = json.loads((ROOT / "final_evaluation/summary.json").read_text(encoding="utf-8"))
    summary = {
        "schema_version": 1,
        "objective": "Sim processed 4x712 to Real-like processed 4x712",
        "dataset": json.loads((ROOT / "dataset_inventory.json").read_text(encoding="utf-8")),
        "candidates": candidates,
        "locked_candidate": "seed_5",
        "final_evaluation": final,
        "target_domain_confusion": 0.90,
        "target_auc_interval": [0.475, 0.525],
        "passed": final["passed"],
    }
    atomic_json(ROOT / "summary.json", summary)


if __name__ == "__main__":
    main()
