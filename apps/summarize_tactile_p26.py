"""Summarize P26 fixed-capacity objective-redesign experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def write(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compact(result: dict) -> dict:
    rows = {}
    for probe in ("logistic", "mlp", "knn"):
        selected = [row for row in result["results"] if row["probe"] == probe]
        rows[probe] = {
            "balanced_accuracy": [row["balanced_accuracy"] for row in selected],
            "roc_auc": [row["roc_auc"] for row in selected],
            "domain_confusion": [row["domain_confusion"] for row in selected],
            "grouped_ba_95ci": [row["grouped_ba_95ci"] for row in selected],
            "by_stage": [row["by_stage"] for row in selected],
        }
    required = [
        row["domain_confusion"] for row in result["results"] if row["probe"] in {"logistic", "mlp"}
    ]
    return {
        "candidate": result["candidate"],
        "probes": rows,
        "worst_required_domain_confusion": min(required),
        "feature_families": result["feature_families"],
        "patch_ba_range": [
            min(row["balanced_accuracy"] for row in result["patches"].values()),
            max(row["balanced_accuracy"] for row in result["patches"].values()),
        ],
        "collapse": result["collapse"],
        "passed": result["passed"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    paths = {
        "A_epoch_zero": root / "group_a_epoch0/results.json",
        "B_adversarial_1to1": root / "group_b_ratio1/results.json",
        "B_adversarial_5to1": root / "group_b_ratio5/results.json",
        "C_direct_distribution": root / "group_c_direct/results.json",
        "P24_reference": root / "p24_reference_results.json",
    }
    full = {name: load(path) for name, path in paths.items()}
    compacted = {name: compact(result) for name, result in full.items()}
    baseline = compacted["A_epoch_zero"]
    write(root / "baseline_results.json", baseline)
    write(
        root / "candidate_results.json",
        {key: value for key, value in compacted.items() if key != "A_epoch_zero"},
    )
    training = {
        "B_adversarial_1to1": load(root / "group_b_ratio1/training_diagnostics.json"),
        "B_adversarial_5to1": load(root / "group_b_ratio5/training_diagnostics.json"),
        "C_direct_distribution": load(root / "group_c_direct/training_diagnostics.json"),
        "curves": {
            "B_adversarial_1to1": load(root / "group_b_ratio1/training_curve.json"),
            "B_adversarial_5to1": load(root / "group_b_ratio5/training_curve.json"),
            "C_direct_distribution": load(root / "group_c_direct/training_curve.json"),
        },
    }
    write(root / "training_diagnostics.json", training)
    write(
        root / "feature_family_diagnostics.json",
        {key: value["feature_families"] for key, value in compacted.items()},
    )
    write(
        root / "patch_diagnostics.json",
        {key: full[key]["patches"] for key in full},
    )
    split = load(root / "dataset_p26.audit.json")
    split.update(
        {
            "dataset_sha256": sha256(root / "dataset_p26.npz"),
            "source_p24_split_sha256": sha256(
                Path("outputs/tactile_p24_data_expansion_gan_2026-10-26/split_manifest.json")
            ),
        }
    )
    write(root / "split_integrity.json", split)
    best = compacted["C_direct_distribution"]
    summary = {
        "status": "FAILED_STOPPED_AFTER_SCREENING",
        "architecture_parameters": 1472928,
        "input_output_shape": [4, 712],
        "baseline": baseline,
        "candidates": {key: value for key, value in compacted.items() if key != "A_epoch_zero"},
        "best_numerical_candidate": "C_direct_distribution",
        "best_worst_required_domain_confusion": best["worst_required_domain_confusion"],
        "gap_to_0_90": 0.90 - best["worst_required_domain_confusion"],
        "stable_improvement_over_epoch_zero": False,
        "group_d_executed": False,
        "full_training_executed": False,
        "stop_reason": (
            "Neither adversarial nor direct-distribution screening improved Logistic and MLP "
            "validation results consistently over epoch zero."
        ),
        "historical_test_used_for_selection": False,
        "recommended_next_step": (
            "Do not enlarge the generator. Redesign differentiable sparsity/support matching "
            "and validate it on the fixed small screen before another full training run."
        ),
        "hashes": {
            "dataset": sha256(root / "dataset_p26.npz"),
            "A": sha256(root / "group_a_epoch0/checkpoint.pt"),
            "B1": sha256(root / "group_b_ratio1/checkpoint.pt"),
            "B5": sha256(root / "group_b_ratio5/checkpoint.pt"),
            "C": sha256(root / "group_c_direct/checkpoint.pt"),
        },
    }
    write(root / "summary.json", summary)

    names = ["A epoch0", "B 1:1", "B 5:1", "C direct", "P24"]
    keys = [
        "A_epoch_zero",
        "B_adversarial_1to1",
        "B_adversarial_5to1",
        "C_direct_distribution",
        "P24_reference",
    ]
    logistic = [compacted[key]["probes"]["logistic"]["balanced_accuracy"][0] for key in keys]
    mlp = [compacted[key]["probes"]["mlp"]["balanced_accuracy"][0] for key in keys]
    worst_d = [compacted[key]["worst_required_domain_confusion"] for key in keys]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    x = range(len(names))
    axes[0].bar([i - 0.18 for i in x], logistic, width=0.36, label="Logistic BA")
    axes[0].bar([i + 0.18 for i in x], mlp, width=0.36, label="MLP BA")
    axes[0].axhspan(0.45, 0.55, color="green", alpha=0.15)
    axes[0].set_xticks(list(x), names, rotation=30, ha="right")
    axes[0].set_ylim(0.45, 1.02)
    axes[0].legend()
    axes[0].set_title("Validation balanced accuracy")
    axes[1].bar(names, worst_d, color="#4472c4")
    axes[1].axhline(0.9, color="red", linestyle="--")
    axes[1].set_ylim(0, 1.02)
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].set_title("Worst required D_confusion")
    families = ("amplitude", "sparsity", "temporal")
    width = 0.18
    for index, key in enumerate(keys[:4]):
        axes[2].bar(
            [i + (index - 1.5) * width for i in range(len(families))],
            [
                compacted[key]["feature_families"][family]["balanced_accuracy"]
                for family in families
            ],
            width=width,
            label=names[index],
        )
    axes[2].set_xticks(range(len(families)), families)
    axes[2].set_ylim(0.45, 1.02)
    axes[2].legend(fontsize=8)
    axes[2].set_title("Feature-family Logistic BA")
    fig.tight_layout()
    fig.savefig(root / "p26_comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
