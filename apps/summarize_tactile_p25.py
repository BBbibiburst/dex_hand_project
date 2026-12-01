"""Create the compact P25 diagnosis summary and figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def write(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    single = load(root / "single_batch_diagnostic.json")
    overfit = load(root / "overfit_diagnostic.json")
    attribution = load(root / "feature_attribution.json")
    data_audit = load(root / "data_contract_audit.json")
    deduplicated = load(root / "deduplicated_historical_test/summary.json")
    epoch_zero = load(root / "repair_epoch0/historical_test/summary.json")
    p24 = attribution["p24"]
    summary = {
        "status": "DIAGNOSED_NOT_FIXED",
        "gradient_and_parameter_updates_correct": True,
        "internal_domain_loss_reaches_generator": True,
        "small_sample_learning": {
            "moment_distance_initial": overfit["history"][0]["moment_distance"],
            "moment_distance_best": min(row["moment_distance"] for row in overfit["history"]),
            "moment_distance_final": overfit["history"][-1]["moment_distance"],
            "external_probe_initial": overfit["history"][0]["probe"],
            "external_probe_final": overfit["history"][-1]["probe"],
            "interpretation": "The model changes and improves low-order moments, but makes independently retrained domain classification easier.",
        },
        "single_batch": single,
        "data_contract": data_audit,
        "domain_attribution": {
            "pre_generator": {
                family: p24[f"pre_generator_{family}"]
                for family in ("full_712d_time", "amplitude", "sparsity", "temporal")
            },
            "trained_generator": {
                family: p24[family]
                for family in ("full_712d_time", "amplitude", "sparsity", "temporal")
            },
            "patches": {key: value for key, value in p24.items() if key.startswith("patch_")},
        },
        "minimal_repair": {
            "change": "Include epoch-zero/no-residual transport as a selectable checkpoint so training cannot silently degrade it.",
            "checkpoint": "repair_epoch0/checkpoint.pt",
            "historical_test_results": epoch_zero["results"],
            "passed": epoch_zero["passed"],
        },
        "cross_split_deduplication": {
            "removed": load(root / "deduplication.json"),
            "results": deduplicated["results"],
            "conclusion": "Exact Sim duplicates are a real split-quality defect but do not explain perfect separation.",
        },
        "root_cause_ranking": [
            {
                "cause": "training objective/internal adversaries do not align with independently retrained domain probes",
                "confidence": "high",
            },
            {
                "cause": "sparsity, amplitude, temporal and patch-local Real/Sim differences are simultaneously strong",
                "confidence": "high",
            },
            {
                "cause": "epoch-zero baseline omitted from checkpoint selection",
                "confidence": "high but secondary",
            },
            {
                "cause": "cross-split duplicate Sim windows and provenance grouping weakness",
                "confidence": "confirmed data defect, low impact on the observed BA=1 result",
            },
            {
                "cause": "insufficient parameter count",
                "confidence": "not supported by current evidence",
            },
        ],
        "recommended_next_experiment": "Keep the 712D architecture fixed; redesign the objective around held-out, retrained multi-probe validation and stronger/adaptive critics before increasing model size.",
    }
    write(root / "summary.json", summary)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    components = [
        "critic_adversarial",
        "linear_adversarial",
        "mean_std",
        "marginal",
        "random_projection",
        "identity",
        "rank_paired",
    ]
    axes[0].bar(
        range(len(components)),
        [single["loss_components"][name]["l2"] for name in components],
        color="#4472c4",
    )
    axes[0].set_xticks(range(len(components)), components, rotation=60, ha="right")
    axes[0].set_title("Generator gradient L2 by loss")
    steps = [row["step"] for row in overfit["history"]]
    axes[1].plot(
        steps,
        [row["moment_distance"] for row in overfit["history"]],
        marker="o",
        label="moment distance",
    )
    axes[1].plot(
        steps,
        [row["probe"]["balanced_accuracy"] for row in overfit["history"]],
        marker="s",
        label="probe BA",
    )
    axes[1].legend()
    axes[1].set_title("Fixed-small-set overfit")
    families = ["full_712d_time", "amplitude", "sparsity", "temporal"]
    x = range(len(families))
    axes[2].bar(
        [i - 0.18 for i in x],
        [p24[f"pre_generator_{f}"]["balanced_accuracy"] for f in families],
        width=0.36,
        label="transport only",
    )
    axes[2].bar(
        [i + 0.18 for i in x],
        [p24[f]["balanced_accuracy"] for f in families],
        width=0.36,
        label="trained generator",
    )
    axes[2].set_xticks(list(x), families, rotation=35, ha="right")
    axes[2].set_ylim(0.45, 1.02)
    axes[2].legend()
    axes[2].set_title("Validation domain BA")
    fig.tight_layout()
    fig.savefig(root / "p25_failure_diagnosis.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
