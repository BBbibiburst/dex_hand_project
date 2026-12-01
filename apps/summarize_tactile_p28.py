"""Summarize P28 grouped-CV reachability experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from apps.run_tactile_p28_feasibility import fold_map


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--p24-manifest", type=Path, required=True)
    args = parser.parse_args()
    result = load(args.input)
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    aggregate = result["aggregate_results"]
    baseline = {
        "method": "fold-local stage quantile plus epoch-zero identity residual",
        "aggregate": aggregate["A_epoch_zero"],
        "folds": result["fold_results"]["A_epoch_zero"],
    }
    upper = {
        "diagnostic_only_not_a_transfer_model": True,
        "pooled_sampling": {
            "aggregate": aggregate["B_pooled"],
            "folds": result["fold_results"]["B_pooled"],
        },
        "session_balanced_sampling": {
            "aggregate": aggregate["B_session_balanced"],
            "folds": result["fold_results"]["B_session_balanced"],
        },
        "passed": result["upper_bound_passed"],
    }
    write(root / "baseline_results.json", baseline)
    write(root / "upper_bound_results.json", upper)
    write(
        root / "transport_results.json",
        {
            "executed": False,
            "reason": "Experiment B session-balanced upper bound failed the preregistered gate.",
            "gan_training_started": False,
        },
    )
    feature = {
        name: [
            {key: value for key, value in fold.items() if not key.startswith("patch_")}
            for fold in folds
        ]
        for name, folds in result["diagnostics"].items()
    }
    patches = {
        name: [
            {key: value for key, value in fold.items() if key.startswith("patch_")}
            for fold in folds
        ]
        for name, folds in result["diagnostics"].items()
    }
    write(root / "feature_family_diagnostics.json", feature)
    write(root / "patch_diagnostics.json", patches)
    manifest = load(args.p24_manifest)
    with np.load(args.dataset) as payload:
        real_groups = np.asarray(payload["real_group"]).astype(str)
        real_splits = np.asarray(payload["real_split"]).astype(str)
    train_sessions = set(real_groups[real_splits == "train"])
    assignments = fold_map(np.asarray(sorted(train_sessions)), 4)
    config_by_fold = {
        str(fold): dict(
            Counter(
                manifest["real_config_versions"][session]
                for session in train_sessions
                if assignments[session] == fold
            )
        )
        for fold in range(4)
    }
    split = result["split_integrity"]
    split.update(
        {
            "real_config_versions_by_fold": config_by_fold,
            "dataset_sha256": sha256(args.dataset),
            "p24_manifest_sha256": sha256(args.p24_manifest),
        }
    )
    write(root / "split_integrity.json", split)
    required_upper = {
        key: value
        for key, value in aggregate["B_session_balanced"].items()
        if key.startswith("logistic_") or key.startswith("mlp_")
    }
    worst_upper = min(row["domain_confusion"] for row in required_upper.values())
    best_upper = max(row["domain_confusion"] for row in required_upper.values())
    summary = {
        "status": "UPPER_BOUND_FAILED_TRANSPORT_C_NOT_RUN",
        "folds": 4,
        "p24_train_groups_only": True,
        "historical_validation_read": False,
        "historical_test_read": False,
        "baseline": aggregate["A_epoch_zero"],
        "upper_bound": aggregate["B_session_balanced"],
        "upper_bound_worst_required_domain_confusion": worst_upper,
        "upper_bound_best_required_domain_confusion": best_upper,
        "gap_to_0_90": 0.90 - worst_upper,
        "upper_bound_passed": result["upper_bound_passed"],
        "transport_c_executed": False,
        "conclusion": (
            "Training-Real sampling is still distinguishable from held-out Real sessions; current "
            "cross-session evaluation does not provide a reachable 0.90 confusion upper bound."
        ),
        "recommended_next_step": (
            "Stratify or condition the Real target by acquisition configuration and task/object "
            "protocol, then repeat the upper-bound test before any nonparametric transport or GAN."
        ),
        "hashes": {
            "dataset": sha256(args.dataset),
            "cv_results": sha256(args.input),
        },
    }
    write(root / "summary.json", summary)

    names = ["A epoch-zero", "B pooled Real", "B session-balanced"]
    keys = ["A_epoch_zero", "B_pooled", "B_session_balanced"]
    logistic = [aggregate[key]["logistic_11"]["balanced_accuracy"] for key in keys]
    mlp = [aggregate[key]["mlp_11"]["balanced_accuracy"] for key in keys]
    auc = [aggregate[key]["mlp_11"]["roc_auc"] for key in keys]
    confusion = [aggregate[key]["mlp_11"]["domain_confusion"] for key in keys]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    x = np.arange(3)
    axes[0].bar(x - 0.18, logistic, 0.36, label="Logistic")
    axes[0].bar(x + 0.18, mlp, 0.36, label="MLP")
    axes[0].axhspan(0.45, 0.55, color="green", alpha=0.15)
    axes[0].set_xticks(x, names, rotation=20, ha="right")
    axes[0].set_ylim(0.45, 1.02)
    axes[0].set_title("Grouped-CV balanced accuracy")
    axes[0].legend()
    axes[1].bar(names, auc, color="#ed7d31")
    axes[1].axhspan(0.475, 0.525, color="green", alpha=0.15)
    axes[1].set_ylim(0.45, 1.02)
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].set_title("MLP ROC-AUC")
    axes[2].bar(names, confusion, color="#4472c4")
    axes[2].axhline(0.90, color="red", linestyle="--")
    axes[2].set_ylim(0, 1.02)
    axes[2].tick_params(axis="x", rotation=20)
    axes[2].set_title("MLP D_confusion")
    fig.tight_layout()
    fig.savefig(root / "p28_comparison.png", dpi=180)
    plt.close(fig)
    print(json.dumps({"status": summary["status"], "worst_upper": worst_upper}, indent=2))


if __name__ == "__main__":
    main()
