"""Evaluate a frozen P23 712D generator with independent grouped domain probes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from matplotlib import pyplot as plt
from torch import nn

from apps.train_tactile_712d_gan import (
    LogRobustNormalizer,
    PatchAwareGenerator,
    StageLowRankCoral,
    StageQuantileTransport,
    atomic_json,
    sha256,
)


def normalizer(state):
    result = LogRobustNormalizer()
    result.median = np.asarray(state["median"], dtype=np.float32)
    result.scale = np.asarray(state["scale"], dtype=np.float32)
    return result


def transport_from_checkpoint(checkpoint):
    state = checkpoint.get("transport_state")
    if state is None:
        return None
    if checkpoint.get("coral_transport"):
        result = StageLowRankCoral()
        result.tables = {
            stage: {key: np.asarray(value) for key, value in table.items()}
            for stage, table in state.items()
        }
        return result
    result = StageQuantileTransport()
    result.levels = np.asarray(state["levels"])
    result.tables = {
        stage: {key: np.asarray(value) for key, value in table.items()}
        for stage, table in state["tables"].items()
    }
    return result


def generate(checkpoint, sim, stages):
    transport = transport_from_checkpoint(checkpoint)
    model_input = transport.transform(sim, stages) if transport is not None else sim
    sim_norm = normalizer(checkpoint["sim_normalizer"])
    real_norm = normalizer(checkpoint["real_normalizer"])
    generator = PatchAwareGenerator(window=int(checkpoint["window"]))
    generator.load_state_dict(checkpoint["generator"])
    generator.eval()
    values = torch.from_numpy(sim_norm.transform(model_input))
    with torch.inference_mode():
        mapped = generator(values, torch.zeros(len(values), generator.noise))
        physical = real_norm.inverse_tensor(mapped).numpy()
    return physical


def auc_score(labels, scores):
    positive, negative = scores[labels == 1], scores[labels == 0]
    comparisons = positive[:, None] - negative[None, :]
    return float(np.mean(comparisons > 0) + 0.5 * np.mean(comparisons == 0))


def metrics(labels, scores):
    prediction = scores >= 0.5
    recall0 = float(np.mean(prediction[labels == 0] == 0))
    recall1 = float(np.mean(prediction[labels == 1] == 1))
    ba = (recall0 + recall1) / 2
    auc = auc_score(labels, scores)
    return {
        "balanced_accuracy": ba,
        "roc_auc": auc,
        "recall_generated": recall0,
        "recall_real": recall1,
        "domain_confusion": max(0.0, 1.0 - 2.0 * abs(ba - 0.5)),
        "confusion_matrix": [
            [
                int(np.sum((labels == 0) & (prediction == 0))),
                int(np.sum((labels == 0) & (prediction == 1))),
            ],
            [
                int(np.sum((labels == 1) & (prediction == 0))),
                int(np.sum((labels == 1) & (prediction == 1))),
            ],
        ],
    }


class Probe(nn.Module):
    def __init__(self, dimension, kind):
        super().__init__()
        self.net = (
            nn.Linear(dimension, 1)
            if kind == "logistic"
            else nn.Sequential(
                nn.Linear(dimension, 192),
                nn.ReLU(),
                nn.Dropout(0.15),
                nn.Linear(192, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
            )
        )

    def forward(self, values):
        return self.net(values).squeeze(-1)


def train_probe(x, y, split, kind, seed):
    torch.manual_seed(seed)
    model = Probe(x.shape[1], kind)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-3 if kind == "mlp" else 2e-3, weight_decay=1e-3
    )
    tx, ty = torch.from_numpy(x), torch.from_numpy(y.astype(np.float32))
    train, validation = split == "train", split == "validation"
    best, state, patience = float("inf"), None, 30
    for _ in range(250):
        model.train()
        optimizer.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(model(tx[train]), ty[train])
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.inference_mode():
            value = float(
                nn.functional.binary_cross_entropy_with_logits(
                    model(tx[validation]), ty[validation]
                )
            )
        if value < best - 1e-5:
            best, patience = value, 30
            state = {
                name: parameter.detach().clone() for name, parameter in model.state_dict().items()
            }
        else:
            patience -= 1
            if patience == 0:
                break
    model.load_state_dict(state)
    model.eval()
    with torch.inference_mode():
        return torch.sigmoid(model(tx)).numpy()


def knn_scores(x, y, split, k=7):
    train = split == "train"
    distance = torch.cdist(torch.from_numpy(x), torch.from_numpy(x[train]))
    nearest = torch.topk(distance, k=min(k, int(train.sum())), largest=False).indices.numpy()
    return np.mean(y[train][nearest], axis=1)


def grouped_bootstrap(labels, scores, groups, repeats=500):
    unique = np.unique(groups)
    rng, values = np.random.default_rng(20261026), []
    for _ in range(repeats):
        sampled = rng.choice(unique, len(unique), replace=True)
        selected = np.concatenate([np.flatnonzero(groups == group) for group in sampled])
        if len(np.unique(labels[selected])) == 2:
            values.append(metrics(labels[selected], scores[selected])["balanced_accuracy"])
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def run(args):
    with np.load(args.dataset) as payload:
        data = {key: np.asarray(payload[key]) for key in payload.files}
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    generated = generate(checkpoint, data["sim"], data["sim_stage"])
    real = data["real"]
    joined = np.concatenate((generated, real))
    labels = np.concatenate((np.zeros(len(generated), dtype=int), np.ones(len(real), dtype=int)))
    split = np.concatenate((data["sim_split"], data["real_split"]))
    groups = np.concatenate(
        (np.char.add("sim:", data["sim_group"]), np.char.add("real:", data["real_group"]))
    )
    stages = np.concatenate((data["sim_stage"], data["real_stage"]))
    logged = np.log1p(np.clip(joined, 0.0, None)).reshape(len(joined), -1)
    train = split == "train"
    mean, scale = logged[train].mean(0), np.maximum(logged[train].std(0), 0.05)
    x = np.clip((logged - mean) / scale, -8, 8).astype(np.float32)
    results = []
    for kind in ("logistic", "mlp"):
        for seed in args.probe_seeds:
            scores = train_probe(x, labels, split, kind, seed)
            item = metrics(labels[split == "test"], scores[split == "test"])
            item.update(
                {
                    "probe": kind,
                    "seed": seed,
                    "bootstrap_95ci": grouped_bootstrap(
                        labels[split == "test"], scores[split == "test"], groups[split == "test"]
                    ),
                }
            )
            item["by_stage"] = {
                stage: metrics(
                    labels[(split == "test") & (stages == stage)],
                    scores[(split == "test") & (stages == stage)],
                )
                for stage in ("CLOSE", "HOLD", "LIFT")
            }
            results.append(item)
    scores = knn_scores(x, labels, split)
    item = metrics(labels[split == "test"], scores[split == "test"])
    item.update(
        {
            "probe": "knn",
            "seed": None,
            "bootstrap_95ci": grouped_bootstrap(
                labels[split == "test"], scores[split == "test"], groups[split == "test"]
            ),
        }
    )
    item["by_stage"] = {
        stage: metrics(
            labels[(split == "test") & (stages == stage)],
            scores[(split == "test") & (stages == stage)],
        )
        for stage in ("CLOSE", "HOLD", "LIFT")
    }
    results.append(item)
    collapse = {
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
        item["domain_confusion"] >= 0.90 and 0.475 <= item["roc_auc"] <= 0.525 for item in results
    )
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / "domain_results.json", results)
    atomic_json(args.output / "collapse_checks.json", collapse)
    summary = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256(args.checkpoint),
        "input_shape": [int(checkpoint["window"]), 712],
        "output_shape": [int(checkpoint["window"]), 712],
        "signal": checkpoint["signal"],
        "results": results,
        "collapse": collapse,
        "passed": passed,
        "historical_holdout_reevaluation": True,
    }
    atomic_json(args.output / "summary.json", summary)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot([item["domain_confusion"] for item in results], marker="o")
    axes[0].axhline(0.9, color="red", ls="--")
    axes[0].set_title("Independent test domain confusion")
    axes[0].set_xticks(
        range(len(results)), [f"{x['probe']}\n{x['seed']}" for x in results], rotation=45
    )
    axes[1].hist(np.log1p(real).ravel(), bins=80, alpha=0.6, label="Real")
    axes[1].hist(np.log1p(data["sim"]).ravel(), bins=80, alpha=0.5, label="Sim")
    axes[1].hist(np.log1p(generated).ravel(), bins=80, alpha=0.5, label="Generated")
    axes[1].set_yscale("log")
    axes[1].legend()
    axes[1].set_title("log1p value distribution")
    patch = generated[0, -1]
    sizes = [32, 32, 56] * 5 + [112]
    offsets = np.cumsum([0, *sizes])
    panels = [
        patch[offsets[i] : offsets[i + 1]].reshape(
            (4, 8) if sizes[i] == 32 else (7, 8) if sizes[i] == 56 else (7, 16)
        )
        for i in range(16)
    ]
    axes[2].imshow(np.concatenate([p.ravel() for p in panels])[None], aspect="auto", cmap="magma")
    axes[2].set_title("Generated 712D frame")
    fig.tight_layout()
    fig.savefig(args.output / "domain_and_signal_summary.png", dpi=180)
    plt.close(fig)
    np.savez_compressed(
        args.output / "generated_test_windows.npz",
        generated=generated[data["sim_split"] == "test"],
        groups=data["sim_group"][data["sim_split"] == "test"],
        stages=data["sim_stage"][data["sim_split"] == "test"],
    )
    print(json.dumps({"passed": passed, "collapse": collapse, "results": results}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--probe-seeds", type=int, nargs="+", default=(11, 12, 13))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
