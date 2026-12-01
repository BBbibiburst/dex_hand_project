"""Summarize the P24 712D tactile data-expansion experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def best_curve(path: Path) -> dict:
    curve = load(path)
    return max(curve, key=lambda row: row["selection"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    inventory = load(root / "dataset_inventory.json")
    experiments = load(root / "experiments/manifest.json")
    runs = {
        "B_real_expanded": root / "experiment_b_real_expanded/seed_10",
        "C_both_expanded": root / "experiment_c_both_expanded/seed_11",
        "D_25": root / "learning_curve/fraction_025/seed_20",
        "D_50": root / "learning_curve/fraction_050/seed_21",
        "D_75": root / "learning_curve/fraction_075/seed_22",
    }
    run_rows = {}
    for name, run in runs.items():
        best = best_curve(run / "training_curve.json")
        run_summary = load(run / "summary.json")
        run_rows[name] = {
            "best_epoch": best["epoch"],
            "validation": best["validation"],
            "selection": best["selection"],
            "physical_std_mean": best["physical_std_mean"],
            "checkpoint_sha256": run_summary["checkpoint_sha256"],
        }
    fractions = []
    for pct, run_name in ((25, "D_25"), (50, "D_50"), (75, "D_75")):
        meta = experiments["fractions"][str(pct / 100)]
        fractions.append(
            {
                "percent": pct,
                "real_train_groups": meta["real_train_groups"],
                "sim_train_groups": meta["sim_train_groups"],
                "real_train_windows": meta["real_train_windows"],
                "sim_train_windows": meta["sim_train_windows"],
                **run_rows[run_name]["validation"],
            }
        )
    full = experiments["fractions"]["1.0"]
    fractions.append(
        {
            "percent": 100,
            "real_train_groups": full["real_train_groups"],
            "sim_train_groups": full["sim_train_groups"],
            "real_train_windows": full["real_train_windows"],
            "sim_train_windows": full["sim_train_windows"],
            **run_rows["C_both_expanded"]["validation"],
        }
    )
    final = load(root / "final_evaluation/summary.json")
    summary = {
        "status": "FAILED",
        "target_domain_confusion": 0.90,
        "p23_reference": {
            "real_sessions": 16,
            "real_trials": 31,
            "real_windows": 370,
            "sim_episodes": 24,
            "sim_roots": 8,
            "sim_windows": 792,
            "validation_logistic_ba": 1.0,
        },
        "expanded_dataset": inventory,
        "experiments": run_rows,
        "learning_curve": fractions,
        "locked_candidate": "C_both_expanded",
        "final_evaluation": final,
        "conclusion": (
            "Increasing independent groups and windows did not reduce validation or test "
            "domain separability; data volume alone is not the limiting factor."
        ),
    }
    (root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    labels = ["P23", "Real expanded", "Both expanded"]
    vals = [
        0.0,
        run_rows["B_real_expanded"]["validation"]["domain_confusion"],
        run_rows["C_both_expanded"]["validation"]["domain_confusion"],
    ]
    axes[0].bar(labels, vals, color=["#777777", "#4472c4", "#70ad47"])
    axes[0].axhline(0.9, color="red", linestyle="--")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Validation domain confusion")
    axes[0].tick_params(axis="x", rotation=20)
    axes[1].plot(
        [x["percent"] for x in fractions], [x["domain_confusion"] for x in fractions], marker="o"
    )
    axes[1].axhline(0.9, color="red", linestyle="--")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_xlabel("Training groups used (%)")
    axes[1].set_title("Independent-group learning curve")
    probes = [f"{x['probe']}\n{x['seed']}" for x in final["results"]]
    axes[2].bar(probes, [x["domain_confusion"] for x in final["results"]], color="#5b9bd5")
    axes[2].axhline(0.9, color="red", linestyle="--")
    axes[2].set_ylim(0, 1.05)
    axes[2].set_title("Locked-candidate test")
    axes[2].tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(root / "p24_data_expansion_results.png", dpi=180)
    plt.close(fig)
    integrity = {
        "dataset_sha256": sha256(root / "dataset_712d_expanded.npz"),
        "split_manifest_sha256": sha256(root / "split_manifest.json"),
        "locked_checkpoint_sha256": sha256(
            root / "experiment_c_both_expanded/seed_11/checkpoint.pt"
        ),
    }
    (root / "integrity.json").write_text(json.dumps(integrity, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
