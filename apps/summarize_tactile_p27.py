"""Summarize P27 support-modeling experiments without reading historical test groups."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from apps.audit_tactile_p27_support import summarize
from apps.evaluate_tactile_p27_support import generate_p27


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compact(result: dict) -> dict:
    probes = {}
    for probe in ("logistic", "mlp", "knn"):
        selected = [row for row in result["results"] if row["probe"] == probe]
        probes[probe] = {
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
        "probes": probes,
        "worst_required_domain_confusion": min(required),
        "diagnostics": result["diagnostics"],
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
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--baseline-results", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    baseline = load(args.baseline_results)
    full = {seed: load(root / f"seed_{seed}" / "results.json") for seed in (2701, 2702)}
    candidates = {str(seed): compact(full[seed]) for seed in full}
    write(root / "baseline_results.json", baseline)
    write(root / "candidate_results.json", candidates)
    write(
        root / "training_diagnostics.json",
        {
            str(seed): {
                "diagnostics": load(root / f"seed_{seed}" / "training_diagnostics.json"),
                "curve": load(root / f"seed_{seed}" / "training_curve.json"),
            }
            for seed in full
        },
    )
    write(
        root / "amplitude_diagnostics.json",
        {str(seed): full[seed]["diagnostics"]["amplitude_only"] for seed in full},
    )
    write(
        root / "patch_diagnostics.json",
        {str(seed): full[seed]["patches"] for seed in full},
    )
    with np.load(args.dataset) as payload:
        data = {key: np.asarray(payload[key]) for key in payload.files}
    support_audit = load(root / "support_audit.json")
    generated_audits = {}
    for seed in full:
        checkpoint = torch.load(root / f"seed_{seed}" / "checkpoint.pt", map_location="cpu", weights_only=False)
        generated_audits[str(seed)] = {}
        for split_name in ("train", "validation"):
            selected = np.flatnonzero(data["sim_split"].astype(str) == split_name)
            generated, _, _ = generate_p27(checkpoint, data["sim"][selected], data["sim_stage"][selected])
            generated_audits[str(seed)][split_name] = summarize(generated, data["sim_stage"][selected])
    mask_diagnostics = {
        "source_audit": support_audit,
        "generated": generated_audits,
        "probe_results": {
            str(seed): {
                "mask_only": full[seed]["diagnostics"]["mask_only"],
                "support_statistics": full[seed]["diagnostics"]["support_statistics"],
            }
            for seed in full
        },
    }
    write(root / "mask_diagnostics.json", mask_diagnostics)
    source_split = Path("outputs/tactile_p26_objective_redesign_2026-10-27/split_integrity.json")
    split = load(source_split)
    split.update(
        {
            "p27_dataset_sha256": sha256(args.dataset),
            "p27_reused_p26_split": True,
            "historical_test_read": False,
        }
    )
    write(root / "split_integrity.json", split)
    baseline_worst = baseline["worst_required_domain_confusion"]
    best_seed = max(candidates, key=lambda key: candidates[key]["worst_required_domain_confusion"])
    best = candidates[best_seed]
    improvement = best["worst_required_domain_confusion"] - baseline_worst
    summary = {
        "status": "FAILED_STOPPED_AFTER_SMALL_SCREEN",
        "input_output_shape": [4, 712],
        "p26_generator_parameters": 1472928,
        "p27_generator_parameters": 1424488,
        "baseline_worst_required_domain_confusion": baseline_worst,
        "best_seed": int(best_seed),
        "best_worst_required_domain_confusion": best["worst_required_domain_confusion"],
        "improvement_over_baseline": improvement,
        "required_improvement_for_full_training": 0.05,
        "full_training_gate_passed": improvement >= 0.05,
        "full_training_executed": False,
        "historical_test_read": False,
        "mask_only_improved": False,
        "candidate_results": candidates,
        "recommended_next_step": (
            "Stop this model family: matching global support rate is insufficient. Diagnose and "
            "model source-conditioned joint support or obtain controlled paired support data before "
            "another full training run."
        ),
        "hashes": {
            "dataset": sha256(args.dataset),
            "baseline_checkpoint": sha256(
                Path("outputs/tactile_p26_objective_redesign_2026-10-27/group_a_epoch0/checkpoint.pt")
            ),
            "seed_2701": sha256(root / "seed_2701/checkpoint.pt"),
            "seed_2702": sha256(root / "seed_2702/checkpoint.pt"),
        },
    }
    write(root / "summary.json", summary)

    labels = ["P26 epoch0", "P27 seed 2701", "P27 seed 2702"]
    logistic = [
        baseline["probes"]["logistic"]["balanced_accuracy"][0],
        candidates["2701"]["probes"]["logistic"]["balanced_accuracy"][0],
        candidates["2702"]["probes"]["logistic"]["balanced_accuracy"][0],
    ]
    mlp = [
        baseline["probes"]["mlp"]["balanced_accuracy"][0],
        candidates["2701"]["probes"]["mlp"]["balanced_accuracy"][0],
        candidates["2702"]["probes"]["mlp"]["balanced_accuracy"][0],
    ]
    zero = [
        support_audit["splits"]["validation"]["epoch_zero"]["exact_zero_fraction"],
        candidates["2701"]["collapse"]["zero_fraction"],
        candidates["2702"]["collapse"]["zero_fraction"],
    ]
    mask_ba = [
        baseline["feature_families"]["sparsity"]["balanced_accuracy"],
        candidates["2701"]["diagnostics"]["mask_only"]["balanced_accuracy"],
        candidates["2702"]["diagnostics"]["mask_only"]["balanced_accuracy"],
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    x = np.arange(3)
    axes[0].bar(x - 0.18, logistic, 0.36, label="Logistic")
    axes[0].bar(x + 0.18, mlp, 0.36, label="MLP")
    axes[0].axhspan(0.45, 0.55, color="green", alpha=0.15)
    axes[0].set_xticks(x, labels, rotation=20, ha="right")
    axes[0].set_ylim(0.45, 1.02)
    axes[0].set_title("Full 4x712 validation BA")
    axes[0].legend()
    axes[1].bar(labels, zero, color=("#4472c4", "#ed7d31", "#70ad47"))
    axes[1].axhline(
        support_audit["splits"]["validation"]["real"]["exact_zero_fraction"],
        color="black",
        linestyle="--",
        label="Real validation",
    )
    axes[1].set_ylim(0.75, 0.96)
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].set_title("Exact-zero fraction")
    axes[1].legend()
    axes[2].bar(labels, mask_ba, color=("#4472c4", "#ed7d31", "#70ad47"))
    axes[2].set_ylim(0.45, 1.02)
    axes[2].tick_params(axis="x", rotation=20)
    axes[2].set_title("Support/sparsity probe BA")
    fig.tight_layout()
    fig.savefig(root / "p27_comparison.png", dpi=180)
    plt.close(fig)
    print(json.dumps({"status": summary["status"], "best_seed": best_seed, "improvement": improvement}, indent=2))


if __name__ == "__main__":
    main()
