"""Train fixed-capacity P26 712D objective-redesign candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from apps.diagnose_tactile_p25_gan import load_model_arrays
from apps.train_tactile_712d_gan import (
    PATCH_OFFSETS,
    PatchAwareDiscriminator,
    PatchAwareGenerator,
    gradient_penalty,
    sha256,
)


class DomainMLP(nn.Module):
    def __init__(self, dimension: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dimension, 192),
            nn.LeakyReLU(0.2),
            nn.Linear(192, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.net(values).squeeze(-1)


def stable_groups(groups: np.ndarray, count: int) -> set[str]:
    unique = sorted(
        set(groups.astype(str)), key=lambda value: hashlib.sha256(value.encode()).hexdigest()
    )
    return set(unique[:count])


def subset_indices(data: dict, domain: str, group_count: int, maximum: int) -> np.ndarray:
    split = data[f"{domain}_split"].astype(str)
    groups = data[f"{domain}_group"].astype(str)
    keep_groups = stable_groups(groups[split == "train"], group_count)
    selected = np.flatnonzero((split == "train") & np.isin(groups, list(keep_groups)))
    if len(selected) > maximum:
        positions = np.linspace(0, len(selected) - 1, maximum).round().astype(int)
        selected = selected[positions]
    return selected


def parameter_l2(model: nn.Module) -> float:
    return float(torch.sqrt(sum(parameter.square().sum() for parameter in model.parameters())))


def gradient_norm(loss: torch.Tensor, parameters: list[torch.Tensor]) -> float:
    gradients = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    return float(
        torch.sqrt(sum(gradient.square().sum() for gradient in gradients if gradient is not None))
    )


def direct_losses(
    fake: torch.Tensor,
    real: torch.Tensor,
    projection: torch.Tensor,
    zero_level: torch.Tensor,
) -> dict[str, torch.Tensor]:
    projected_fake = fake.flatten(1) @ projection
    projected_real = real.flatten(1) @ projection
    sliced = (
        (torch.sort(projected_fake, dim=0).values - torch.sort(projected_real, dim=0).values)
        .abs()
        .mean()
    )
    patch_terms = []
    for index in range(16):
        left, right = PATCH_OFFSETS[index : index + 2]
        fake_patch = fake[..., left:right]
        real_patch = real[..., left:right]
        fake_stats = torch.stack((fake_patch.mean((1, 2)), fake_patch.std((1, 2))), dim=1)
        real_stats = torch.stack((real_patch.mean((1, 2)), real_patch.std((1, 2))), dim=1)
        patch_terms.append(
            (torch.sort(fake_stats, dim=0).values - torch.sort(real_stats, dim=0).values)
            .abs()
            .mean()
        )
    patch = torch.stack(patch_terms).mean()
    fake_occupancy = torch.sigmoid(10.0 * (fake - zero_level - 0.05))
    real_occupancy = torch.sigmoid(10.0 * (real - zero_level - 0.05))
    sparsity = (fake_occupancy.mean((0, 1)) - real_occupancy.mean((0, 1))).abs().mean()
    quantile = (
        (
            torch.sort(fake.flatten(0, 1), dim=0).values
            - torch.sort(real.flatten(0, 1), dim=0).values
        )
        .abs()
        .mean()
    )
    fake_difference = torch.diff(fake, dim=1)
    real_difference = torch.diff(real, dim=1)
    temporal_difference = (
        (
            torch.sort(fake_difference.abs().flatten(1), dim=0).values
            - torch.sort(real_difference.abs().flatten(1), dim=0).values
        )
        .abs()
        .mean()
    )
    fake_correlation = nn.functional.cosine_similarity(fake[:, 1:], fake[:, :-1], dim=2)
    real_correlation = nn.functional.cosine_similarity(real[:, 1:], real[:, :-1], dim=2)
    correlation = (
        (
            torch.sort(fake_correlation.flatten(), dim=0).values
            - torch.sort(real_correlation.flatten(), dim=0).values
        )
        .abs()
        .mean()
    )
    return {
        "sliced_wasserstein": sliced,
        "patch_statistics": patch,
        "soft_sparsity": sparsity,
        "taxel_quantiles": quantile,
        "temporal": temporal_difference + correlation,
    }


def save_checkpoint(
    output: Path,
    source_checkpoint: dict,
    source_path: Path,
    generator: PatchAwareGenerator,
    mode: str,
    diagnostics: dict,
) -> None:
    checkpoint = dict(source_checkpoint)
    checkpoint["generator"] = {
        name: value.detach().cpu() for name, value in generator.state_dict().items()
    }
    checkpoint["p26_mode"] = mode
    checkpoint["p26_diagnostics"] = diagnostics
    checkpoint["source_checkpoint_sha256"] = sha256(source_path)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output / "checkpoint.pt")


def train_adversarial(
    real: torch.Tensor,
    sim: torch.Tensor,
    generator: PatchAwareGenerator,
    critic_ratio: int,
    steps: int,
) -> tuple[list[dict], dict]:
    device = real.device
    critic = PatchAwareDiscriminator().to(device)
    logistic = nn.Linear(4 * 712, 1).to(device)
    mlp = DomainMLP(4 * 712).to(device)
    opt_g = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.0, 0.9))
    opt_c = torch.optim.Adam(critic.parameters(), lr=5e-5, betas=(0.0, 0.9))
    opt_l = torch.optim.AdamW(logistic.parameters(), lr=2e-4, weight_decay=1e-3)
    opt_m = torch.optim.AdamW(mlp.parameters(), lr=2e-4, weight_decay=1e-3)
    bce = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(20261027 + critic_ratio)
    history, first_gradients = [], None
    for step in range(1, steps + 1):
        for _ in range(critic_ratio):
            real_batch = real[torch.as_tensor(rng.integers(0, len(real), 32), device=device)]
            sim_batch = sim[torch.as_tensor(rng.integers(0, len(sim), 32), device=device)]
            with torch.no_grad():
                fake = generator(sim_batch, torch.randn(32, generator.noise, device=device))
            for parameter in (*critic.parameters(), *logistic.parameters(), *mlp.parameters()):
                parameter.requires_grad_(True)
            opt_c.zero_grad(set_to_none=True)
            critic_loss = (
                critic(fake).mean()
                - critic(real_batch).mean()
                + 5.0 * gradient_penalty(critic, real_batch, fake)
            )
            critic_loss.backward()
            opt_c.step()
            flat_real, flat_fake = real_batch.flatten(1), fake.flatten(1)
            labels_real = torch.ones(32, device=device)
            labels_fake = torch.zeros(32, device=device)
            opt_l.zero_grad(set_to_none=True)
            logistic_loss = bce(logistic(flat_real).squeeze(-1), labels_real) + bce(
                logistic(flat_fake).squeeze(-1), labels_fake
            )
            logistic_loss.backward()
            opt_l.step()
            opt_m.zero_grad(set_to_none=True)
            mlp_loss = bce(mlp(flat_real), labels_real) + bce(mlp(flat_fake), labels_fake)
            mlp_loss.backward()
            opt_m.step()
        sim_batch = sim[torch.as_tensor(rng.integers(0, len(sim), 32), device=device)]
        for parameter in (*critic.parameters(), *logistic.parameters(), *mlp.parameters()):
            parameter.requires_grad_(False)
        fake = generator(sim_batch, torch.randn(32, generator.noise, device=device))
        losses = {
            "critic": -critic(fake).mean(),
            "logistic": bce(logistic(fake.flatten(1)).squeeze(-1), torch.ones(32, device=device)),
            "mlp": bce(mlp(fake.flatten(1)), torch.ones(32, device=device)),
        }
        if first_gradients is None:
            parameters = list(generator.parameters())
            first_gradients = {
                name: {
                    "value": float(value.detach()),
                    "gradient_l2": gradient_norm(value, parameters),
                }
                for name, value in losses.items()
            }
        total = sum(losses.values())
        opt_g.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(generator.parameters(), 5.0)
        opt_g.step()
        if step == 1 or step % 20 == 0:
            history.append(
                {
                    "step": step,
                    "generator_loss": float(total.detach()),
                    "critic_loss": float(critic_loss.detach()),
                    "logistic_loss": float(logistic_loss.detach()),
                    "mlp_loss": float(mlp_loss.detach()),
                }
            )
    diagnostics = {
        "critic_ratio": critic_ratio,
        "first_step_generator_gradients": first_gradients,
        "critic_parameter_l2": parameter_l2(critic),
        "logistic_parameter_l2": parameter_l2(logistic),
        "mlp_parameter_l2": parameter_l2(mlp),
    }
    return history, diagnostics


def train_direct(
    real: torch.Tensor,
    sim: torch.Tensor,
    generator: PatchAwareGenerator,
    zero_level: torch.Tensor,
    steps: int,
) -> tuple[list[dict], dict]:
    device = real.device
    optimizer = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.0, 0.9))
    projection = torch.randn(4 * 712, 32, device=device)
    projection /= torch.clamp(projection.norm(dim=0, keepdim=True), min=1e-6)
    rng = np.random.default_rng(20261029)
    rb, sb = real[:32], sim[:32]
    initial = direct_losses(generator(sb), rb, projection, zero_level)
    parameters = list(generator.parameters())
    initial_gradients = {name: gradient_norm(value, parameters) for name, value in initial.items()}
    nonzero = [value for value in initial_gradients.values() if value > 1e-8]
    target = float(np.median(nonzero))
    weights = {
        name: float(np.clip(target / max(value, 1e-8), 0.1, 10.0))
        for name, value in initial_gradients.items()
    }
    history = []
    for step in range(1, steps + 1):
        real_batch = real[torch.as_tensor(rng.integers(0, len(real), 32), device=device)]
        sim_batch = sim[torch.as_tensor(rng.integers(0, len(sim), 32), device=device)]
        fake = generator(sim_batch, torch.randn(32, generator.noise, device=device))
        components = direct_losses(fake, real_batch, projection, zero_level)
        loss = sum(weights[name] * value for name, value in components.items())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(generator.parameters(), 5.0)
        optimizer.step()
        if step == 1 or step % 20 == 0:
            history.append(
                {
                    "step": step,
                    "total": float(loss.detach()),
                    "components": {
                        name: float(value.detach()) for name, value in components.items()
                    },
                }
            )
    diagnostics = {"initial_gradient_l2": initial_gradients, "balanced_weights": weights}
    return history, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("adversarial", "direct"), required=True)
    parser.add_argument("--critic-ratio", type=int, default=1)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--real-groups", type=int, default=8)
    parser.add_argument("--sim-groups", type=int, default=12)
    parser.add_argument("--max-windows", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    with np.load(args.dataset) as payload:
        data = {key: np.asarray(payload[key]) for key in payload.files}
    checkpoint = torch.load(args.base_checkpoint, map_location="cpu", weights_only=False)
    real_z, sim_z = load_model_arrays(checkpoint, data)
    real_indices = subset_indices(data, "real", args.real_groups, args.max_windows)
    sim_indices = subset_indices(data, "sim", args.sim_groups, args.max_windows)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    real = torch.from_numpy(real_z[real_indices]).to(device)
    sim = torch.from_numpy(sim_z[sim_indices]).to(device)
    generator = PatchAwareGenerator(window=4).to(device)
    if args.mode == "adversarial":
        history, diagnostics = train_adversarial(
            real, sim, generator, args.critic_ratio, args.steps
        )
        name = f"adversarial_{args.critic_ratio}to1"
    else:
        real_normalizer = checkpoint["real_normalizer"]
        median = torch.tensor(real_normalizer["median"], device=device)
        scale = torch.tensor(real_normalizer["scale"], device=device)
        zero_level = ((torch.zeros(712, device=device) - median) / scale)[None, None]
        history, diagnostics = train_direct(real, sim, generator, zero_level, args.steps)
        name = "direct_distribution"
    diagnostics.update(
        {
            "mode": name,
            "seed": args.seed,
            "steps": args.steps,
            "real_groups": args.real_groups,
            "sim_groups": args.sim_groups,
            "real_windows": len(real),
            "sim_windows": len(sim),
            "generator_parameters": sum(p.numel() for p in generator.parameters()),
        }
    )
    save_checkpoint(args.output, checkpoint, args.base_checkpoint, generator, name, diagnostics)
    (args.output / "training_curve.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    (args.output / "training_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2), encoding="utf-8"
    )
    result = {**diagnostics, "checkpoint_sha256": sha256(args.output / "checkpoint.pt")}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
