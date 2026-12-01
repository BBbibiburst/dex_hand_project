"""Build and train the P23 full-712D patch-aware tactile GAN."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils import spectral_norm

from apps.run_tactile_raw_domain_audit import STAGE_CODES, STAGES, _real_stage_frames


PATCH_SHAPES = ((4, 8), (4, 8), (7, 8)) * 5 + ((7, 16),)
PATCH_SIZES = tuple(rows * cols for rows, cols in PATCH_SHAPES)
PATCH_OFFSETS = np.cumsum((0, *PATCH_SIZES))
REAL_PATCH_SHAPES = ((7, 8), (4, 8), (4, 8)) * 5 + ((7, 16),)
REAL_PATCH_OFFSETS = np.cumsum((0, *(r * c for r, c in REAL_PATCH_SHAPES)))
REAL_TO_SIM_PATCHES = (4, 5, 3, 7, 8, 6, 10, 11, 9, 13, 14, 12, 1, 2, 0, 15)


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def real_to_sim_order(frames: np.ndarray) -> np.ndarray:
    patches = [frames[:, REAL_PATCH_OFFSETS[i] : REAL_PATCH_OFFSETS[i + 1]] for i in range(16)]
    return np.concatenate([patches[i] for i in REAL_TO_SIM_PATCHES], axis=1)


def windows(frames: np.ndarray, size: int, stride: int, maximum: int) -> list[np.ndarray]:
    starts = list(range(0, max(0, len(frames) - size + 1), stride))
    if len(starts) > maximum:
        starts = np.linspace(0, len(starts) - 1, maximum).round().astype(int).tolist()
        starts = [list(range(0, len(frames) - size + 1, stride))[i] for i in starts]
    return [frames[start : start + size] for start in starts]


def build_dataset(real_root: Path, sim_root: Path, split_path: Path, window: int) -> dict:
    split = json.loads(split_path.read_text(encoding="utf-8"))
    real_values, real_split, real_group, real_stage, real_unit = [], [], [], [], []
    for session, subset in split["real_sessions"].items():
        for trial in sorted((real_root / session).glob("trial_*"))[:2]:
            if not (trial / "tactile_processed.npz").is_file():
                continue
            for stage in STAGES:
                frames, _ = _real_stage_frames(trial, stage, "processed")
                if frames is None:
                    continue
                frames = real_to_sim_order(np.asarray(frames, dtype=np.float32))
                for index, item in enumerate(windows(frames, window, window, 12)):
                    real_values.append(item)
                    real_split.append(subset)
                    real_group.append(session)
                    real_stage.append(stage)
                    real_unit.append(f"{session}/{trial.name}/{stage}/{index}")
    sim_values, sim_split, sim_group, sim_stage, sim_unit = [], [], [], [], []
    manifests = sorted(sim_root.glob("mode_*/ycb_004_sugar_box/p*/candidate_00/manifest.json"))
    for manifest in manifests:
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
        root, mode = metadata["root_id"], metadata["mode"]
        with np.load(manifest.parent / "tactile_dual.npz") as payload:
            stage_codes = np.asarray(payload["stage"])
            tactile = np.asarray(payload["processed_tactile"], dtype=np.float32)
            for stage in STAGES:
                frames = tactile[stage_codes == STAGE_CODES[stage]]
                for index, item in enumerate(windows(frames, window, window, 12)):
                    sim_values.append(item)
                    sim_split.append(split["sim_roots"][root])
                    sim_group.append(root)
                    sim_stage.append(stage)
                    sim_unit.append(f"{mode}/{root}/{stage}/{index}")
    result = {
        "real": np.asarray(real_values, dtype=np.float32),
        "sim": np.asarray(sim_values, dtype=np.float32),
        "real_split": np.asarray(real_split),
        "sim_split": np.asarray(sim_split),
        "real_group": np.asarray(real_group),
        "sim_group": np.asarray(sim_group),
        "real_stage": np.asarray(real_stage),
        "sim_stage": np.asarray(sim_stage),
        "real_unit": np.asarray(real_unit),
        "sim_unit": np.asarray(sim_unit),
    }
    if result["real"].shape[1:] != (window, 712) or result["sim"].shape[1:] != (window, 712):
        raise RuntimeError(
            f"Invalid tactile dataset shapes: {result['real'].shape}, {result['sim'].shape}"
        )
    return result


class LogRobustNormalizer:
    def fit(self, values: np.ndarray):
        logged = np.log1p(np.clip(values, 0.0, None))
        flat = logged.reshape(-1, 712)
        self.median = np.median(flat, axis=0).astype(np.float32)
        q25, q75 = np.quantile(flat, (0.25, 0.75), axis=0)
        self.scale = np.maximum((q75 - q25).astype(np.float32), 0.05)
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        logged = np.log1p(np.clip(values, 0.0, None))
        return np.clip((logged - self.median) / self.scale, -8.0, 8.0).astype(np.float32)

    def inverse_tensor(self, values: torch.Tensor) -> torch.Tensor:
        median = torch.as_tensor(self.median, device=values.device)
        scale = torch.as_tensor(self.scale, device=values.device)
        return torch.expm1(torch.clamp(values * scale + median, 0.0, 12.0))

    def state(self) -> dict:
        return {"median": self.median.tolist(), "scale": self.scale.tolist()}


class StageQuantileTransport:
    def fit(self, sim: np.ndarray, real: np.ndarray, sim_stage: np.ndarray, real_stage: np.ndarray):
        self.levels = np.linspace(0.0, 1.0, 65, dtype=np.float32)
        self.tables = {}
        for stage in STAGES:
            sim_values = sim[sim_stage == stage].reshape(-1, 712)
            real_values = real[real_stage == stage].reshape(-1, 712)
            self.tables[stage] = {
                "sim": np.quantile(sim_values, self.levels, axis=0).astype(np.float32),
                "real": np.quantile(real_values, self.levels, axis=0).astype(np.float32),
            }
        return self

    def transform(self, values: np.ndarray, stages: np.ndarray) -> np.ndarray:
        result = np.empty_like(values, dtype=np.float32)
        for stage in STAGES:
            selected = np.flatnonzero(stages == stage)
            if not len(selected):
                continue
            flat = values[selected].reshape(-1, 712)
            mapped = np.empty_like(flat)
            source, target = self.tables[stage]["sim"], self.tables[stage]["real"]
            for feature in range(712):
                unique, indices = np.unique(source[:, feature], return_index=True)
                destinations = target[indices, feature]
                if len(unique) == 1:
                    mapped[:, feature] = destinations[0]
                else:
                    mapped[:, feature] = np.interp(flat[:, feature], unique, destinations)
            result[selected] = mapped.reshape(len(selected), values.shape[1], 712)
        return result

    def state(self) -> dict:
        return {
            "levels": self.levels.tolist(),
            "tables": {
                stage: {key: value.tolist() for key, value in table.items()}
                for stage, table in self.tables.items()
            },
        }


class StageLowRankCoral:
    def fit(
        self,
        sim: np.ndarray,
        real: np.ndarray,
        sim_stage: np.ndarray,
        real_stage: np.ndarray,
        rank: int = 48,
    ):
        self.tables = {}
        for stage in STAGES:
            source = np.log1p(np.clip(sim[sim_stage == stage], 0.0, None)).reshape(
                -1, sim.shape[1] * 712
            )
            target = np.log1p(np.clip(real[real_stage == stage], 0.0, None)).reshape(
                -1, real.shape[1] * 712
            )
            source_mean, target_mean = source.mean(0), target.mean(0)
            _, source_singular, source_v = np.linalg.svd(source - source_mean, full_matrices=False)
            _, target_singular, target_v = np.linalg.svd(target - target_mean, full_matrices=False)
            used = min(rank, len(source) - 1, len(target) - 1)
            source_scale = np.maximum(
                source_singular[:used] / np.sqrt(max(len(source) - 1, 1)), 1e-4
            )
            target_scale = np.maximum(
                target_singular[:used] / np.sqrt(max(len(target) - 1, 1)), 1e-4
            )
            self.tables[stage] = {
                "source_mean": source_mean.astype(np.float32),
                "target_mean": target_mean.astype(np.float32),
                "source_basis": source_v[:used].astype(np.float32),
                "target_basis": target_v[:used].astype(np.float32),
                "source_scale": source_scale.astype(np.float32),
                "target_scale": target_scale.astype(np.float32),
            }
        return self

    def transform(self, values: np.ndarray, stages: np.ndarray) -> np.ndarray:
        result = np.empty_like(values, dtype=np.float32)
        for stage in STAGES:
            selected = np.flatnonzero(stages == stage)
            if not len(selected):
                continue
            table = self.tables[stage]
            source = np.log1p(np.clip(values[selected], 0.0, None)).reshape(len(selected), -1)
            latent = ((source - table["source_mean"]) @ table["source_basis"].T) / table[
                "source_scale"
            ]
            mapped = table["target_mean"] + (latent * table["target_scale"]) @ table["target_basis"]
            result[selected] = np.expm1(np.clip(mapped, 0.0, 12.0)).reshape(values[selected].shape)
        return result

    def state(self) -> dict:
        return {stage: table for stage, table in self.tables.items()}


class PatchEncoder(nn.Module):
    def __init__(self, embedding: int = 24):
        super().__init__()
        self.by_size = nn.ModuleDict(
            {
                str(size): nn.Sequential(
                    nn.Linear(size, 48), nn.LeakyReLU(0.1), nn.Linear(48, embedding)
                )
                for size in sorted(set(PATCH_SIZES))
            }
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        encoded = []
        for index, size in enumerate(PATCH_SIZES):
            patch = frames[..., PATCH_OFFSETS[index] : PATCH_OFFSETS[index + 1]]
            encoded.append(self.by_size[str(size)](patch))
        return torch.stack(encoded, dim=-2)


class PatchAwareGenerator(nn.Module):
    def __init__(self, window: int = 4, embedding: int = 24, hidden: int = 256, noise: int = 32):
        super().__init__()
        self.window, self.noise = window, noise
        self.encoder = PatchEncoder(embedding)
        self.temporal = nn.GRU(16 * embedding, hidden, batch_first=True, bidirectional=True)
        self.global_net = nn.Sequential(nn.Linear(hidden * 2 + noise, hidden), nn.LeakyReLU(0.1))
        self.decoders = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden + embedding, 64), nn.LeakyReLU(0.1), nn.Linear(64, size)
                )
                for size in PATCH_SIZES
            ]
        )
        for decoder in self.decoders:
            nn.init.zeros_(decoder[-1].weight)
            nn.init.zeros_(decoder[-1].bias)

    def forward(self, values: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
        batch = values.shape[0]
        patch = self.encoder(values)
        temporal, _ = self.temporal(patch.flatten(-2))
        if noise is None:
            noise = torch.zeros(batch, self.noise, device=values.device)
        global_code = self.global_net(
            torch.cat((temporal, noise[:, None].expand(-1, self.window, -1)), dim=-1)
        )
        output = []
        for index, decoder in enumerate(self.decoders):
            output.append(decoder(torch.cat((global_code, patch[:, :, index]), dim=-1)))
        residual = 2.0 * torch.tanh(torch.cat(output, dim=-1) / 2.0)
        return torch.clamp(values + residual, -8.0, 8.0)


class PatchAwareDiscriminator(nn.Module):
    def __init__(self, embedding: int = 24, hidden: int = 192):
        super().__init__()
        self.encoder = PatchEncoder(embedding)
        self.temporal = nn.GRU(16 * embedding, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            spectral_norm(nn.Linear(hidden * 2, 128)),
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Linear(128, 1)),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(values).flatten(-2)
        temporal, _ = self.temporal(encoded)
        return self.head(temporal.mean(1)).squeeze(-1)


def augment(values: torch.Tensor, rng: random.Random) -> torch.Tensor:
    patches = []
    for index, (rows, cols) in enumerate(PATCH_SHAPES):
        patch = values[..., PATCH_OFFSETS[index] : PATCH_OFFSETS[index + 1]].reshape(
            *values.shape[:-1], rows, cols
        )
        if rng.random() < 0.5:
            patch = torch.flip(patch, (-1,))
        if rng.random() < 0.5:
            patch = torch.flip(patch, (-2,))
        patches.append(patch.flatten(-2))
    for finger in range(5):
        first = finger * 3
        if rng.random() < 0.5:
            patches[first], patches[first + 1] = patches[first + 1], patches[first]
    return torch.cat(patches, dim=-1)


def probe_score(real_train, fake_train, real_val, fake_val) -> dict:
    rng = np.random.default_rng(20261026)
    if len(real_train) > 1500:
        real_train = real_train[rng.choice(len(real_train), 1500, replace=False)]
    if len(fake_train) > 1500:
        fake_train = fake_train[rng.choice(len(fake_train), 1500, replace=False)]
    x_train = np.concatenate(
        (fake_train.reshape(len(fake_train), -1), real_train.reshape(len(real_train), -1))
    )
    y_train = np.concatenate((np.zeros(len(fake_train)), np.ones(len(real_train))))
    x_val = np.concatenate(
        (fake_val.reshape(len(fake_val), -1), real_val.reshape(len(real_val), -1))
    )
    y_val = np.concatenate((np.zeros(len(fake_val)), np.ones(len(real_val))))
    mean = x_train.mean(0, keepdims=True)
    scale = np.maximum(x_train.std(0, keepdims=True), 1e-3)
    x_train = np.clip((x_train - mean) / scale, -8, 8).astype(np.float32)
    x_val = np.clip((x_val - mean) / scale, -8, 8).astype(np.float32)
    model = nn.Linear(x_train.shape[1], 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    tensor_x, tensor_y = torch.from_numpy(x_train), torch.from_numpy(y_train.astype(np.float32))
    for _ in range(120):
        optimizer.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(model(tensor_x).squeeze(-1), tensor_y)
        loss.backward()
        optimizer.step()
    with torch.inference_mode():
        score = torch.sigmoid(model(torch.from_numpy(x_val)).squeeze(-1)).numpy()
    prediction = score >= 0.5
    recalls = [np.mean(prediction[y_val == label] == label) for label in (0, 1)]
    ba = float(np.mean(recalls))
    order = np.argsort(score)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(score)) + 1
    positives, negatives = y_val == 1, y_val == 0
    auc = float(
        (ranks[positives].sum() - positives.sum() * (positives.sum() + 1) / 2)
        / (positives.sum() * negatives.sum())
    )
    confusion = max(0.0, 1.0 - 2.0 * abs(ba - 0.5))
    return {
        "balanced_accuracy": float(ba),
        "roc_auc": float(auc),
        "domain_confusion": float(confusion),
    }


def gradient_penalty(discriminator, real, fake):
    alpha = torch.rand(len(real), 1, 1, device=real.device)
    mixed = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    # cuDNN GRU does not implement the double backward required by WGAN-GP.
    with torch.backends.cudnn.flags(enabled=False):
        score = discriminator(mixed)
    gradient = torch.autograd.grad(score.sum(), mixed, create_graph=True)[0]
    return ((gradient.flatten(1).norm(2, dim=1) - 1.0) ** 2).mean()


def train(
    dataset: dict,
    output: Path,
    seed: int,
    epochs: int,
    moment_weight: float,
    identity_weight: float,
    marginal_weight: float,
    projection_weight: float,
    quantile_transport: bool,
    coral_transport: bool,
    pair_weight: float,
    steps_per_epoch: int | None,
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    real, sim = dataset["real"], dataset["sim"]
    rs, ss = dataset["real_split"], dataset["sim_split"]
    real_norm = LogRobustNormalizer().fit(real[rs == "train"])
    transport = None
    if coral_transport:
        transport = StageLowRankCoral().fit(
            sim[ss == "train"],
            real[rs == "train"],
            dataset["sim_stage"][ss == "train"],
            dataset["real_stage"][rs == "train"],
        )
        sim_model = transport.transform(sim, dataset["sim_stage"])
        sim_norm = real_norm
    elif quantile_transport:
        transport = StageQuantileTransport().fit(
            sim[ss == "train"],
            real[rs == "train"],
            dataset["sim_stage"][ss == "train"],
            dataset["real_stage"][rs == "train"],
        )
        sim_model = transport.transform(sim, dataset["sim_stage"])
        sim_norm = real_norm
    else:
        sim_model = sim
        sim_norm = LogRobustNormalizer().fit(sim[ss == "train"])
    real_z, sim_z = real_norm.transform(real), sim_norm.transform(sim_model)
    generator = PatchAwareGenerator(window=real.shape[1]).to(device)
    discriminator = PatchAwareDiscriminator().to(device)
    linear_discriminator = nn.Linear(real.shape[1] * 712, 1).to(device)
    opt_g = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.0, 0.9))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=5e-5, betas=(0.0, 0.9))
    opt_linear = torch.optim.AdamW(linear_discriminator.parameters(), lr=2e-4, weight_decay=1e-3)
    domain_loss = nn.BCEWithLogitsLoss()
    rng_np, rng_py = np.random.default_rng(seed), random.Random(seed)
    train_real = torch.from_numpy(real_z[rs == "train"]).to(device)
    train_sim = torch.from_numpy(sim_z[ss == "train"]).to(device)
    val_sim = torch.from_numpy(sim_z[ss == "validation"]).to(device)
    batch = 32
    natural_steps = max(4, int(np.ceil(max(len(train_real), len(train_sim)) / batch)))
    steps = natural_steps if steps_per_epoch is None else min(natural_steps, steps_per_epoch)
    projection = torch.randn(real.shape[1] * 712, 32, device=device)
    projection = projection / torch.clamp(projection.norm(dim=0, keepdim=True), min=1e-6)
    history, best, best_state, patience = [], -1.0, None, 35
    for epoch in range(1, epochs + 1):
        d_values, g_values = [], []
        for _ in range(steps):
            rb = augment(train_real[rng_np.integers(0, len(train_real), batch)], rng_py)
            sb = augment(train_sim[rng_np.integers(0, len(train_sim), batch)], rng_py)
            noise = torch.randn(batch, generator.noise, device=device)
            with torch.no_grad():
                fake = generator(sb, noise)
            opt_d.zero_grad(set_to_none=True)
            d_loss = (
                discriminator(fake).mean()
                - discriminator(rb).mean()
                + 5.0 * gradient_penalty(discriminator, rb, fake)
            )
            d_loss.backward()
            opt_d.step()
            opt_linear.zero_grad(set_to_none=True)
            linear_loss = domain_loss(
                linear_discriminator(rb.flatten(1)).squeeze(-1), torch.ones(batch, device=device)
            ) + domain_loss(
                linear_discriminator(fake.flatten(1)).squeeze(-1), torch.zeros(batch, device=device)
            )
            linear_loss.backward()
            opt_linear.step()
            opt_g.zero_grad(set_to_none=True)
            fake = generator(sb, noise)
            adversarial = -discriminator(fake).mean()
            linear_adversarial = domain_loss(
                linear_discriminator(fake.flatten(1)).squeeze(-1), torch.ones(batch, device=device)
            )
            mean_loss = (fake.mean((0, 1)) - rb.mean((0, 1))).square().mean()
            std_loss = (fake.std((0, 1)) - rb.std((0, 1))).square().mean()
            marginal = (
                (
                    torch.sort(fake.flatten(0, 1), dim=0).values
                    - torch.sort(rb.flatten(0, 1), dim=0).values
                )
                .abs()
                .mean()
            )
            fake_projection = fake.flatten(1) @ projection
            real_projection = rb.flatten(1) @ projection
            projected = (
                (
                    torch.sort(fake_projection, dim=0).values
                    - torch.sort(real_projection, dim=0).values
                )
                .abs()
                .mean()
            )
            identity = (fake - sb).abs().mean()
            sim_order = torch.argsort(sb.mean((1, 2)))
            real_order = torch.argsort(rb.mean((1, 2)))
            paired = (fake[sim_order] - rb[real_order]).abs().mean()
            g_loss = (
                adversarial
                + linear_adversarial
                + moment_weight * (mean_loss + std_loss)
                + marginal_weight * marginal
                + projection_weight * projected
                + identity_weight * identity
                + pair_weight * paired
            )
            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), 5.0)
            opt_g.step()
            d_values.append(float(d_loss.detach()))
            g_values.append(float(g_loss.detach()))
        if epoch % 5 == 0 or epoch == 1:
            generator.eval()
            with torch.inference_mode():
                train_fake = (
                    generator(
                        train_sim, torch.zeros(len(train_sim), generator.noise, device=device)
                    )
                    .cpu()
                    .numpy()
                )
                val_fake = (
                    generator(val_sim, torch.zeros(len(val_sim), generator.noise, device=device))
                    .cpu()
                    .numpy()
                )
            validation = probe_score(
                real_z[rs == "train"], train_fake, real_z[rs == "validation"], val_fake
            )
            physical = real_norm.inverse_tensor(torch.from_numpy(val_fake)).numpy()
            diversity = float(np.mean(np.std(physical.reshape(len(physical), -1), axis=0)))
            val_moment = float(
                np.mean((val_fake.mean((0, 1)) - real_z[rs == "validation"].mean((0, 1))) ** 2)
                + 0.1
                * np.mean((val_fake.std((0, 1)) - real_z[rs == "validation"].std((0, 1))) ** 2)
            )
            selection = (
                validation["domain_confusion"]
                - abs(validation["roc_auc"] - 0.5)
                - 0.01 * val_moment
                - (0.2 if diversity < 1e-5 else 0.0)
            )
            history.append(
                {
                    "epoch": epoch,
                    "d_loss": float(np.mean(d_values)),
                    "g_loss": float(np.mean(g_values)),
                    "validation": validation,
                    "validation_moment": val_moment,
                    "selection": selection,
                    "physical_std_mean": diversity,
                }
            )
            if selection > best + 1e-4:
                best, patience = selection, 35
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in generator.state_dict().items()
                }
            else:
                patience -= 5
                if patience <= 0:
                    break
            generator.train()
    if best_state is None:
        raise RuntimeError("No finite generator checkpoint was produced")
    generator.load_state_dict(best_state)
    checkpoint = {
        "schema_version": 1,
        "signal": "processed",
        "input_dim": 712,
        "output_dim": 712,
        "window": int(real.shape[1]),
        "seed": seed,
        "generator": generator.state_dict(),
        "real_normalizer": real_norm.state(),
        "sim_normalizer": sim_norm.state(),
        "moment_weight": moment_weight,
        "identity_weight": identity_weight,
        "marginal_weight": marginal_weight,
        "projection_weight": projection_weight,
        "quantile_transport": quantile_transport,
        "coral_transport": coral_transport,
        "pair_weight": pair_weight,
        "transport_state": None if transport is None else transport.state(),
        "parameter_count": sum(p.numel() for p in generator.parameters()),
        "best_selection": best,
        "epochs_completed": history[-1]["epoch"],
        "patch_shapes": PATCH_SHAPES,
    }
    output.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output / "checkpoint.pt")
    atomic_json(output / "training_curve.json", history)
    return {
        "seed": seed,
        "best_selection": best,
        "epochs_completed": history[-1]["epoch"],
        "checkpoint_sha256": sha256(output / "checkpoint.pt"),
        "parameter_count": checkpoint["parameter_count"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--real-root", type=Path, default=Path("outputs/realdata"))
    parser.add_argument(
        "--sim-root",
        type=Path,
        default=Path("outputs/tactile_p18_2_2026-10-25/raw_domain_audit/sim_dual"),
    )
    parser.add_argument(
        "--split",
        type=Path,
        default=Path("outputs/tactile_p18_2_2026-10-25/diagnostic_baseline/split_manifest.json"),
    )
    parser.add_argument("--window", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--moment-weight", type=float, default=5.0)
    parser.add_argument("--identity-weight", type=float, default=0.02)
    parser.add_argument("--marginal-weight", type=float, default=0.0)
    parser.add_argument("--projection-weight", type=float, default=0.0)
    parser.add_argument("--quantile-transport", action="store_true")
    parser.add_argument("--coral-transport", action="store_true")
    parser.add_argument("--pair-weight", type=float, default=0.0)
    parser.add_argument("--dataset-only", action="store_true")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--steps-per-epoch", type=int)
    args = parser.parse_args()
    if args.dataset is not None and not args.dataset.exists():
        raise FileNotFoundError(f"Requested dataset does not exist: {args.dataset}")
    args.output.mkdir(parents=True, exist_ok=True)
    dataset_path = args.dataset or (args.output / "dataset_712d.npz")
    if dataset_path.is_file():
        with np.load(dataset_path) as payload:
            dataset = {key: np.asarray(payload[key]) for key in payload.files}
    else:
        dataset = build_dataset(args.real_root, args.sim_root, args.split, args.window)
        np.savez_compressed(dataset_path, **dataset)
    inventory = {
        "real_shape": list(dataset["real"].shape),
        "sim_shape": list(dataset["sim"].shape),
        "real_groups": {
            part: int(len(set(dataset["real_group"][dataset["real_split"] == part])))
            for part in ("train", "validation", "test")
        },
        "sim_groups": {
            part: int(len(set(dataset["sim_group"][dataset["sim_split"] == part])))
            for part in ("train", "validation", "test")
        },
        "dataset_sha256": sha256(dataset_path),
        "split_sha256": sha256(args.split),
        "historical_holdout_reevaluation": True,
    }
    atomic_json(args.output / "dataset_inventory.json", inventory)
    if not args.dataset_only:
        result = train(
            dataset,
            args.output / f"seed_{args.seed}",
            args.seed,
            args.epochs,
            args.moment_weight,
            args.identity_weight,
            args.marginal_weight,
            args.projection_weight,
            args.quantile_transport,
            args.coral_transport,
            args.pair_weight,
            args.steps_per_epoch,
        )
        atomic_json(args.output / f"seed_{args.seed}" / "summary.json", result)
        print(json.dumps(result, indent=2))
    else:
        print(json.dumps(inventory, indent=2))


if __name__ == "__main__":
    main()
