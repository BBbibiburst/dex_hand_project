"""Executable P25 diagnostics for the full-712D tactile GAN chain."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from apps.evaluate_tactile_712d_gan import generate, metrics, normalizer
from apps.train_tactile_712d_gan import (
    PATCH_OFFSETS,
    PatchAwareDiscriminator,
    PatchAwareGenerator,
    gradient_penalty,
)


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as payload:
        return {key: np.asarray(payload[key]) for key in payload.files}


def load_model_arrays(checkpoint: dict, data: dict) -> tuple[np.ndarray, np.ndarray]:
    from apps.evaluate_tactile_712d_gan import transport_from_checkpoint

    transport = transport_from_checkpoint(checkpoint)
    sim = transport.transform(data["sim"], data["sim_stage"]) if transport else data["sim"]
    real_norm = normalizer(checkpoint["real_normalizer"])
    sim_norm = normalizer(checkpoint["sim_normalizer"])
    return real_norm.transform(data["real"]), sim_norm.transform(sim)


def parameter_snapshot(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().clone() for name, value in model.named_parameters()}


def parameter_change(before: dict[str, torch.Tensor], model: nn.Module) -> dict:
    changed, total, squared, maximum = 0, 0, 0.0, 0.0
    modules: dict[str, float] = {}
    for name, value in model.named_parameters():
        delta = (value.detach() - before[name]).float()
        count = int(torch.count_nonzero(delta))
        changed += count
        total += delta.numel()
        squared += float(delta.square().sum())
        maximum = max(maximum, float(delta.abs().max()))
        group = name.split(".")[0]
        modules[group] = modules.get(group, 0.0) + float(delta.square().sum())
    return {
        "changed_parameters": changed,
        "total_parameters": total,
        "changed_fraction": changed / total,
        "l2": math.sqrt(squared),
        "max_abs": maximum,
        "module_l2": {key: math.sqrt(value) for key, value in modules.items()},
    }


def gradient_signature(loss: torch.Tensor, parameters: list[torch.Tensor]) -> tuple[dict, list]:
    gradients = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    squared, maximum, nonzero, total = 0.0, 0.0, 0, 0
    detached = []
    for parameter, gradient in zip(parameters, gradients, strict=True):
        if gradient is None:
            gradient = torch.zeros_like(parameter)
        gradient = gradient.detach()
        detached.append(gradient)
        squared += float(gradient.square().sum())
        maximum = max(maximum, float(gradient.abs().max()))
        nonzero += int(torch.count_nonzero(gradient))
        total += gradient.numel()
    return {
        "l2": math.sqrt(squared),
        "max_abs": maximum,
        "nonzero_parameters": nonzero,
        "total_parameters": total,
    }, detached


def cosine(first: list[torch.Tensor], second: list[torch.Tensor]) -> float:
    dot = sum(float((a * b).sum()) for a, b in zip(first, second, strict=True))
    norm_a = math.sqrt(sum(float(a.square().sum()) for a in first))
    norm_b = math.sqrt(sum(float(b.square().sum()) for b in second))
    return dot / max(norm_a * norm_b, 1e-12)


def losses(generator, critic, linear, real, sim, projection, noise) -> dict[str, torch.Tensor]:
    fake = generator(sim, noise)
    adversarial = -critic(fake).mean()
    linear_adversarial = nn.functional.binary_cross_entropy_with_logits(
        linear(fake.flatten(1)).squeeze(-1), torch.ones(len(fake), device=fake.device)
    )
    mean_std = 0.2 * (
        (fake.mean((0, 1)) - real.mean((0, 1))).square().mean()
        + (fake.std((0, 1)) - real.std((0, 1))).square().mean()
    )
    marginal = (
        0.5
        * (
            torch.sort(fake.flatten(0, 1), dim=0).values
            - torch.sort(real.flatten(0, 1), dim=0).values
        )
        .abs()
        .mean()
    )
    projected = (
        0.2
        * (
            torch.sort(fake.flatten(1) @ projection, dim=0).values
            - torch.sort(real.flatten(1) @ projection, dim=0).values
        )
        .abs()
        .mean()
    )
    identity = 0.1 * (fake - sim).abs().mean()
    sim_order = torch.argsort(sim.mean((1, 2)))
    real_order = torch.argsort(real.mean((1, 2)))
    paired = 3.0 * (fake[sim_order] - real[real_order]).abs().mean()
    return {
        "critic_adversarial": adversarial,
        "linear_adversarial": linear_adversarial,
        "mean_std": mean_std,
        "marginal": marginal,
        "random_projection": projected,
        "identity": identity,
        "rank_paired": paired,
        "fake": fake,
    }


def single_batch_diagnostic(real_z: np.ndarray, sim_z: np.ndarray, output: Path) -> dict:
    torch.manual_seed(20261027)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    real = torch.from_numpy(real_z[:32]).to(device)
    sim = torch.from_numpy(sim_z[:32]).to(device)
    generator = PatchAwareGenerator(window=4).to(device)
    critic = PatchAwareDiscriminator().to(device)
    linear = nn.Linear(4 * 712, 1).to(device)
    opt_g = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.0, 0.9))
    opt_d = torch.optim.Adam(critic.parameters(), lr=5e-5, betas=(0.0, 0.9))
    opt_l = torch.optim.AdamW(linear.parameters(), lr=2e-4, weight_decay=1e-3)
    noise = torch.randn(32, generator.noise, device=device)
    projection = torch.randn(4 * 712, 32, device=device)
    projection /= torch.clamp(projection.norm(dim=0, keepdim=True), min=1e-6)
    generator_before, critic_before = parameter_snapshot(generator), parameter_snapshot(critic)
    with torch.no_grad():
        fake_detached = generator(sim, noise)
    opt_d.zero_grad(set_to_none=True)
    critic_loss = (
        critic(fake_detached).mean()
        - critic(real).mean()
        + 5.0 * gradient_penalty(critic, real, fake_detached)
    )
    critic_loss.backward()
    critic_grad = math.sqrt(
        sum(float(p.grad.square().sum()) for p in critic.parameters() if p.grad is not None)
    )
    opt_d.step()
    opt_l.zero_grad(set_to_none=True)
    linear_loss = nn.functional.binary_cross_entropy_with_logits(
        linear(real.flatten(1)).squeeze(-1), torch.ones(32, device=device)
    ) + nn.functional.binary_cross_entropy_with_logits(
        linear(fake_detached.flatten(1)).squeeze(-1), torch.zeros(32, device=device)
    )
    linear_loss.backward()
    opt_l.step()
    for parameter in (*critic.parameters(), *linear.parameters()):
        parameter.requires_grad_(False)
    components = losses(generator, critic, linear, real, sim, projection, noise)
    parameters = list(generator.parameters())
    signatures, vectors = {}, {}
    for name, value in components.items():
        if name == "fake":
            continue
        signatures[name], vectors[name] = gradient_signature(value, parameters)
        signatures[name]["value"] = float(value.detach())
    domain = components["critic_adversarial"] + components["linear_adversarial"]
    regularization = sum(
        components[name]
        for name in ("mean_std", "marginal", "random_projection", "identity", "rank_paired")
    )
    _, domain_vector = gradient_signature(domain, parameters)
    _, regularization_vector = gradient_signature(regularization, parameters)
    opt_g.zero_grad(set_to_none=True)
    total = domain + regularization
    total.backward()
    generator_grad = math.sqrt(
        sum(float(p.grad.square().sum()) for p in generator.parameters() if p.grad is not None)
    )
    torch.nn.utils.clip_grad_norm_(generator.parameters(), 5.0)
    opt_g.step()
    result = {
        "device": str(device),
        "input_shape": list(real.shape),
        "output_shape": list(components["fake"].shape),
        "output_min_max": [
            float(components["fake"].detach().min()),
            float(components["fake"].detach().max()),
        ],
        "critic_loss": float(critic_loss.detach()),
        "critic_gradient_l2": critic_grad,
        "linear_loss": float(linear_loss.detach()),
        "generator_total_loss": float(total.detach()),
        "generator_gradient_l2_before_clip": generator_grad,
        "loss_components": signatures,
        "domain_vs_regularization_gradient_cosine": cosine(domain_vector, regularization_vector),
        "generator_parameter_update": parameter_change(generator_before, generator),
        "critic_parameter_update": parameter_change(critic_before, critic),
        "finite": bool(
            torch.isfinite(total)
            and torch.isfinite(critic_loss)
            and all(torch.isfinite(p).all() for p in generator.parameters())
        ),
    }
    atomic_json(output / "single_batch_diagnostic.json", result)
    return result


def quick_linear_probe(real_train, fake_train, real_val, fake_val, seed=20261027) -> dict:
    x_train = np.concatenate((fake_train, real_train)).astype(np.float32)
    y_train = np.concatenate((np.zeros(len(fake_train)), np.ones(len(real_train)))).astype(
        np.float32
    )
    x_val = np.concatenate((fake_val, real_val)).astype(np.float32)
    y_val = np.concatenate((np.zeros(len(fake_val)), np.ones(len(real_val)))).astype(int)
    mean, scale = x_train.mean(0), np.maximum(x_train.std(0), 0.05)
    x_train = np.clip((x_train - mean) / scale, -8, 8)
    x_val = np.clip((x_val - mean) / scale, -8, 8)
    torch.manual_seed(seed)
    model = nn.Linear(x_train.shape[1], 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    tx, ty = torch.from_numpy(x_train), torch.from_numpy(y_train)
    for _ in range(100):
        optimizer.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(model(tx).squeeze(-1), ty)
        loss.backward()
        optimizer.step()
    with torch.inference_mode():
        scores = torch.sigmoid(model(torch.from_numpy(x_val)).squeeze(-1)).numpy()
    return metrics(y_val, scores)


def overfit_diagnostic(real_z: np.ndarray, sim_z: np.ndarray, output: Path) -> dict:
    torch.manual_seed(20261028)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    real = torch.from_numpy(real_z[:48]).to(device)
    sim = torch.from_numpy(sim_z[:48]).to(device)
    generator = PatchAwareGenerator(window=4).to(device)
    critic = PatchAwareDiscriminator().to(device)
    linear = nn.Linear(4 * 712, 1).to(device)
    opt_g = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.0, 0.9))
    opt_d = torch.optim.Adam(critic.parameters(), lr=5e-5, betas=(0.0, 0.9))
    opt_l = torch.optim.AdamW(linear.parameters(), lr=2e-4, weight_decay=1e-3)
    projection = torch.randn(4 * 712, 32, device=device)
    projection /= torch.clamp(projection.norm(dim=0, keepdim=True), min=1e-6)
    history = []

    def record(step):
        generator.eval()
        with torch.inference_mode():
            fake = generator(sim, torch.zeros(48, generator.noise, device=device))
            moment = float(
                (fake.mean((0, 1)) - real.mean((0, 1))).square().mean()
                + 0.1 * (fake.std((0, 1)) - real.std((0, 1))).square().mean()
            )
            residual = float((fake - sim).square().mean().sqrt())
        probe = quick_linear_probe(
            real[:32].cpu().numpy().reshape(32, -1),
            fake[:32].cpu().numpy().reshape(32, -1),
            real[32:].cpu().numpy().reshape(16, -1),
            fake[32:].cpu().numpy().reshape(16, -1),
            seed=20261027 + step,
        )
        history.append(
            {"step": step, "moment_distance": moment, "residual_rms": residual, "probe": probe}
        )
        generator.train()

    record(0)
    rng = np.random.default_rng(20261028)
    for step in range(1, 121):
        indices_real = torch.as_tensor(rng.integers(0, 32, 32), device=device)
        indices_sim = torch.as_tensor(rng.integers(0, 32, 32), device=device)
        rb, sb = real[indices_real], sim[indices_sim]
        noise = torch.randn(32, generator.noise, device=device)
        with torch.no_grad():
            fake = generator(sb, noise)
        for parameter in (*critic.parameters(), *linear.parameters()):
            parameter.requires_grad_(True)
        opt_d.zero_grad(set_to_none=True)
        d_loss = critic(fake).mean() - critic(rb).mean() + 5.0 * gradient_penalty(critic, rb, fake)
        d_loss.backward()
        opt_d.step()
        opt_l.zero_grad(set_to_none=True)
        linear_loss = nn.functional.binary_cross_entropy_with_logits(
            linear(rb.flatten(1)).squeeze(-1), torch.ones(32, device=device)
        ) + nn.functional.binary_cross_entropy_with_logits(
            linear(fake.flatten(1)).squeeze(-1), torch.zeros(32, device=device)
        )
        linear_loss.backward()
        opt_l.step()
        for parameter in (*critic.parameters(), *linear.parameters()):
            parameter.requires_grad_(False)
        component = losses(generator, critic, linear, rb, sb, projection, noise)
        total = sum(value for key, value in component.items() if key != "fake")
        opt_g.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(generator.parameters(), 5.0)
        opt_g.step()
        if step % 20 == 0:
            record(step)
    result = {
        "samples_per_domain": 48,
        "training_samples": 32,
        "validation_samples": 16,
        "history": history,
    }
    atomic_json(output / "overfit_diagnostic.json", result)
    return result


def feature_families(values: np.ndarray) -> dict[str, np.ndarray]:
    logged = np.log1p(np.clip(values, 0.0, None))
    result = {"full_712d_time": logged.reshape(len(values), -1)}
    amplitude, sparsity, temporal = [], [], []
    for index in range(16):
        patch = values[..., PATCH_OFFSETS[index] : PATCH_OFFSETS[index + 1]]
        flat = patch.reshape(len(values), -1)
        amplitude.append(
            np.stack(
                (
                    flat.mean(1),
                    flat.std(1),
                    np.quantile(flat, 0.5, axis=1),
                    np.quantile(flat, 0.9, axis=1),
                    np.quantile(flat, 0.99, axis=1),
                    flat.max(1),
                ),
                axis=1,
            )
        )
        sparsity.append(np.stack(((flat == 0).mean(1), (flat > 1e-6).mean(1)), axis=1))
        difference = np.diff(patch, axis=1).reshape(len(values), -1)
        temporal.append(np.stack((np.abs(difference).mean(1), difference.std(1)), axis=1))
        result[f"patch_{index:02d}"] = np.log1p(np.clip(flat, 0.0, None))
    result["amplitude"] = np.concatenate(amplitude, axis=1)
    result["sparsity"] = np.concatenate(sparsity, axis=1)
    result["temporal"] = np.concatenate(temporal, axis=1)
    return result


def select_split(data, split_name, maximum):
    selected = np.flatnonzero(data == split_name)
    if len(selected) > maximum:
        positions = np.linspace(0, len(selected) - 1, maximum).round().astype(int)
        selected = selected[positions]
    return selected


def attribution(data: dict, checkpoint: dict, maximum=800) -> dict:
    from apps.evaluate_tactile_712d_gan import transport_from_checkpoint

    train_sim = select_split(data["sim_split"], "train", maximum)
    train_real = select_split(data["real_split"], "train", maximum)
    val_sim = select_split(data["sim_split"], "validation", maximum)
    val_real = select_split(data["real_split"], "validation", maximum)
    sim_indices = np.concatenate((train_sim, val_sim))
    generated = generate(checkpoint, data["sim"][sim_indices], data["sim_stage"][sim_indices])
    generated_train, generated_val = generated[: len(train_sim)], generated[len(train_sim) :]
    real_train, real_val = data["real"][train_real], data["real"][val_real]
    output = {}
    families_real_train, families_fake_train = (
        feature_families(real_train),
        feature_families(generated_train),
    )
    families_real_val, families_fake_val = (
        feature_families(real_val),
        feature_families(generated_val),
    )
    for name in families_real_train:
        output[name] = quick_linear_probe(
            families_real_train[name],
            families_fake_train[name],
            families_real_val[name],
            families_fake_val[name],
            seed=20261027,
        )
    raw_sim = data["sim"][sim_indices]
    raw_sim_train, raw_sim_val = raw_sim[: len(train_sim)], raw_sim[len(train_sim) :]
    raw_train, raw_val = feature_families(raw_sim_train), feature_families(raw_sim_val)
    output["raw_sim_full"] = quick_linear_probe(
        families_real_train["full_712d_time"],
        raw_train["full_712d_time"],
        families_real_val["full_712d_time"],
        raw_val["full_712d_time"],
        seed=20261027,
    )
    transport = transport_from_checkpoint(checkpoint)
    if transport is not None:
        transported = transport.transform(raw_sim, data["sim_stage"][sim_indices])
        transported_train = feature_families(transported[: len(train_sim)])
        transported_val = feature_families(transported[len(train_sim) :])
        for family in ("full_712d_time", "amplitude", "sparsity", "temporal"):
            output[f"pre_generator_{family}"] = quick_linear_probe(
                families_real_train[family],
                transported_train[family],
                families_real_val[family],
                transported_val[family],
                seed=20261027,
            )
    output["counts"] = {
        "real_train": len(train_real),
        "sim_train": len(train_sim),
        "real_validation": len(val_real),
        "sim_validation": len(val_sim),
    }
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--p23-dataset", type=Path, required=True)
    parser.add_argument("--p23-checkpoint", type=Path, required=True)
    parser.add_argument("--p24-dataset", type=Path, required=True)
    parser.add_argument("--p24-checkpoint", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    p23, p24 = load_npz(args.p23_dataset), load_npz(args.p24_dataset)
    checkpoint23 = torch.load(args.p23_checkpoint, map_location="cpu", weights_only=False)
    checkpoint24 = torch.load(args.p24_checkpoint, map_location="cpu", weights_only=False)
    real_z, sim_z = load_model_arrays(checkpoint24, p24)
    train_real = real_z[p24["real_split"] == "train"]
    train_sim = sim_z[p24["sim_split"] == "train"]
    single = single_batch_diagnostic(train_real, train_sim, args.output)
    overfit = overfit_diagnostic(train_real, train_sim, args.output)
    attribution_result = {
        "p23": attribution(p23, checkpoint23),
        "p24": attribution(p24, checkpoint24),
    }
    atomic_json(args.output / "feature_attribution.json", attribution_result)
    summary = {
        "p23_dataset_sha256": sha256(args.p23_dataset),
        "p23_checkpoint_sha256": sha256(args.p23_checkpoint),
        "p24_dataset_sha256": sha256(args.p24_dataset),
        "p24_checkpoint_sha256": sha256(args.p24_checkpoint),
        "single_batch": single,
        "overfit": overfit,
        "feature_attribution": attribution_result,
    }
    atomic_json(args.output / "summary.json", summary)
    print(json.dumps({"single_batch": single, "overfit_final": overfit["history"][-1]}, indent=2))


if __name__ == "__main__":
    main()
