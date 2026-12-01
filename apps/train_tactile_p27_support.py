"""Train the fixed-budget P27 explicit support and conditional-amplitude model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from apps.evaluate_tactile_712d_gan import normalizer, transport_from_checkpoint
from apps.train_tactile_712d_gan import PATCH_OFFSETS, PATCH_SIZES, PatchEncoder, sha256
from apps.train_tactile_p26_objectives import gradient_norm, stable_groups


STAGES = ("CLOSE", "HOLD", "LIFT")


class SupportAmplitudeGenerator(nn.Module):
    """Patch-aware shared trunk with discrete support and positive-amplitude branches."""

    def __init__(self, window: int = 4, embedding: int = 24, hidden: int = 256, noise: int = 32):
        super().__init__()
        self.window, self.noise = window, noise
        self.encoder = PatchEncoder(embedding)
        self.temporal = nn.GRU(16 * embedding, hidden, batch_first=True, bidirectional=True)
        self.global_net = nn.Sequential(nn.Linear(hidden * 2 + noise, hidden), nn.LeakyReLU(0.1))
        self.patch_trunks = nn.ModuleList(
            [nn.Sequential(nn.Linear(hidden + embedding, 48), nn.LeakyReLU(0.1)) for _ in PATCH_SIZES]
        )
        self.mask_heads = nn.ModuleList([nn.Linear(48, size) for size in PATCH_SIZES])
        self.amplitude_heads = nn.ModuleList([nn.Linear(48, size) for size in PATCH_SIZES])
        for head in (*self.mask_heads, *self.amplitude_heads):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(
        self,
        values: torch.Tensor,
        zero_level: torch.Tensor,
        noise: torch.Tensor | None = None,
        temperature: float = 0.7,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = values.shape[0]
        encoded = self.encoder(values)
        temporal, _ = self.temporal(encoded.flatten(-2))
        if noise is None:
            noise = torch.zeros(batch, self.noise, device=values.device)
        global_code = self.global_net(
            torch.cat((temporal, noise[:, None].expand(-1, self.window, -1)), dim=-1)
        )
        mask_parts, amplitude_parts = [], []
        for index, trunk in enumerate(self.patch_trunks):
            hidden = trunk(torch.cat((global_code, encoded[:, :, index]), dim=-1))
            mask_parts.append(self.mask_heads[index](hidden))
            amplitude_parts.append(self.amplitude_heads[index](hidden))
        support_residual = torch.cat(mask_parts, dim=-1)
        amplitude_residual = torch.cat(amplitude_parts, dim=-1)
        base_active = (values > zero_level).to(values.dtype)
        logits = (base_active * 4.0 - 2.0) + support_residual
        probability = torch.sigmoid(logits / temperature)
        hard = (probability >= 0.5).to(values.dtype)
        straight_through = hard + probability - probability.detach()
        amplitude_z = torch.clamp(values + 2.0 * torch.tanh(amplitude_residual / 2.0), -8, 8)
        return straight_through, hard, probability, amplitude_z


def transition_vector(mask: torch.Tensor, left: int, right: int) -> torch.Tensor:
    previous, current = mask[:, :-1, left:right], mask[:, 1:, left:right]
    return torch.stack(
        (
            ((1 - previous) * (1 - current)).mean(),
            ((1 - previous) * current).mean(),
            (previous * (1 - current)).mean(),
            (previous * current).mean(),
        )
    )


def support_losses(
    mask: torch.Tensor,
    amplitude: torch.Tensor,
    real: torch.Tensor,
    projections: list[torch.Tensor],
) -> dict[str, torch.Tensor]:
    real_mask = (real > 0).to(real.dtype)
    rate_terms, count_terms, pattern_terms, transition_terms, amplitude_terms = [], [], [], [], []
    for index in range(16):
        left, right = PATCH_OFFSETS[index : index + 2]
        fake_mask, target_mask = mask[..., left:right], real_mask[..., left:right]
        rate_terms.append((fake_mask.mean() - target_mask.mean()).abs())
        fake_count, target_count = fake_mask.sum(-1), target_mask.sum(-1)
        count_terms.append(
            (torch.sort(fake_count.flatten()).values - torch.sort(target_count.flatten()).values)
            .abs()
            .mean()
        )
        fake_projection = fake_mask.flatten(1) @ projections[index]
        target_projection = target_mask.flatten(1) @ projections[index]
        pattern_terms.append(
            (
                torch.sort(fake_projection, dim=0).values
                - torch.sort(target_projection, dim=0).values
            )
            .abs()
            .mean()
        )
        transition_terms.append(
            (transition_vector(mask, left, right) - transition_vector(real_mask, left, right))
            .abs()
            .mean()
        )
        fake_positive = torch.log1p(amplitude[..., left:right][mask[..., left:right] > 0.5])
        real_positive = torch.log1p(real[..., left:right][target_mask > 0.5])
        if len(fake_positive) and len(real_positive):
            levels = torch.tensor((0.1, 0.25, 0.5, 0.75, 0.9), device=real.device)
            amplitude_terms.append(
                (torch.quantile(fake_positive, levels) - torch.quantile(real_positive, levels))
                .abs()
                .mean()
                + (fake_positive.mean() - real_positive.mean()).abs()
            )
    return {
        "activation_rate": torch.stack(rate_terms).mean(),
        "activation_count": torch.stack(count_terms).mean(),
        "binary_pattern": torch.stack(pattern_terms).mean(),
        "binary_transition": torch.stack(transition_terms).mean(),
        "conditional_amplitude": torch.stack(amplitude_terms).mean(),
    }


def model_arrays(checkpoint: dict, data: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    transport = transport_from_checkpoint(checkpoint)
    sim_physical = transport.transform(data["sim"], data["sim_stage"])
    real_norm, sim_norm = normalizer(checkpoint["real_normalizer"]), normalizer(
        checkpoint["sim_normalizer"]
    )
    return real_norm.transform(data["real"]), sim_norm.transform(sim_physical), sim_physical


def select_groups(data: dict, domain: str, count: int, maximum: int) -> np.ndarray:
    split, groups = data[f"{domain}_split"].astype(str), data[f"{domain}_group"].astype(str)
    selected_groups = stable_groups(groups[split == "train"], count)
    selected = np.flatnonzero((split == "train") & np.isin(groups, list(selected_groups)))
    if len(selected) > maximum:
        selected = selected[np.linspace(0, len(selected) - 1, maximum).round().astype(int)]
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--baseline-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--real-groups", type=int, default=8)
    parser.add_argument("--sim-groups", type=int, default=12)
    parser.add_argument("--maximum", type=int, default=512)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    with np.load(args.dataset) as payload:
        data = {key: np.asarray(payload[key]) for key in payload.files}
    source = torch.load(args.baseline_checkpoint, map_location="cpu", weights_only=False)
    real_z, sim_z, _ = model_arrays(source, data)
    real_idx = select_groups(data, "real", args.real_groups, args.maximum)
    sim_idx = select_groups(data, "sim", args.sim_groups, args.maximum)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    real_z_t = torch.from_numpy(real_z[real_idx]).to(device)
    sim_z_t = torch.from_numpy(sim_z[sim_idx]).to(device)
    real_physical = torch.from_numpy(data["real"][real_idx]).to(device)
    real_stage, sim_stage = data["real_stage"][real_idx].astype(str), data["sim_stage"][sim_idx].astype(str)
    real_norm = normalizer(source["real_normalizer"])
    median = torch.as_tensor(real_norm.median, device=device)
    scale = torch.as_tensor(real_norm.scale, device=device)
    zero_level = ((torch.zeros(712, device=device) - median) / scale)[None, None]
    model = SupportAmplitudeGenerator().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4, betas=(0.0, 0.9))
    projections = []
    for size in PATCH_SIZES:
        projection = torch.randn(4 * size, 8, device=device)
        projections.append(projection / projection.norm(dim=0, keepdim=True).clamp_min(1e-6))
    rng = np.random.default_rng(args.seed)

    def batch(stage: str, count: int = 24):
        ri, si = np.flatnonzero(real_stage == stage), np.flatnonzero(sim_stage == stage)
        return (
            real_z_t[torch.as_tensor(rng.choice(ri, count, replace=True), device=device)],
            real_physical[torch.as_tensor(rng.choice(ri, count, replace=True), device=device)],
            sim_z_t[torch.as_tensor(rng.choice(si, count, replace=True), device=device)],
        )

    rz, rp, sz = batch("CLOSE")
    mask, _, _, amplitude_z = model(sz, zero_level)
    amplitude = real_norm.inverse_tensor(amplitude_z) + 1e-6
    components = support_losses(mask, amplitude, rp, projections)
    parameters = list(model.parameters())
    gradients = {name: gradient_norm(value, parameters) for name, value in components.items()}
    nonzero = [value for value in gradients.values() if value > 1e-8]
    target = float(np.median(nonzero))
    weights = {
        name: float(np.clip(target / max(value, 1e-8), 0.1, 10.0))
        for name, value in gradients.items()
    }
    history = []
    for step in range(1, args.steps + 1):
        stage = STAGES[(step - 1) % len(STAGES)]
        _, real_batch, sim_batch = batch(stage)
        mask, hard, _, amplitude_z = model(sim_batch, zero_level)
        amplitude = real_norm.inverse_tensor(amplitude_z) + 1e-6
        pieces = support_losses(mask, amplitude, real_batch, projections)
        loss = sum(weights[name] * value for name, value in pieces.items())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if step == 1 or step % 20 == 0:
            history.append(
                {
                    "step": step,
                    "stage": stage,
                    "total": float(loss.detach()),
                    "hard_activation_rate": float(hard.mean()),
                    "components": {name: float(value.detach()) for name, value in pieces.items()},
                }
            )
    diagnostics = {
        "seed": args.seed,
        "steps": args.steps,
        "real_groups": args.real_groups,
        "sim_groups": args.sim_groups,
        "real_windows": len(real_idx),
        "sim_windows": len(sim_idx),
        "generator_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "p26_generator_parameters": 1472928,
        "initial_gradient_l2": gradients,
        "balanced_weights": weights,
        "loss_definition": list(components),
    }
    checkpoint = dict(source)
    checkpoint.update(
        {
            "p27_model": "explicit_support_conditional_amplitude",
            "p27_generator": {name: value.detach().cpu() for name, value in model.state_dict().items()},
            "p27_diagnostics": diagnostics,
            "source_checkpoint_sha256": sha256(args.baseline_checkpoint),
        }
    )
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output / "checkpoint.pt")
    (args.output / "training_curve.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (args.output / "training_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2), encoding="utf-8"
    )
    print(json.dumps({**diagnostics, "checkpoint_sha256": sha256(args.output / "checkpoint.pt")}, indent=2))


if __name__ == "__main__":
    main()
