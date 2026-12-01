"""Create a no-residual epoch-zero checkpoint for P25 selection diagnostics."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from apps.train_tactile_712d_gan import PatchAwareGenerator, sha256


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkpoint = torch.load(args.source, map_location="cpu", weights_only=False)
    torch.manual_seed(int(checkpoint["seed"]))
    generator = PatchAwareGenerator(window=int(checkpoint["window"]))
    checkpoint["generator"] = generator.state_dict()
    checkpoint["p25_repair"] = "epoch_zero_no_residual_candidate"
    checkpoint["source_checkpoint_sha256"] = sha256(args.source)
    checkpoint["best_selection"] = None
    checkpoint["epochs_completed"] = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output)
    print(sha256(args.output))


if __name__ == "__main__":
    main()
