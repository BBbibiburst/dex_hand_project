"""Measure lossless model storage using an existing source; no simulation time is added."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from source.data.production_provenance import capture_provenance, verify_provenance


def audit(source, output):
    contract = json.loads((source / "manifest.json").read_text())["metadata"]["online_contract"]
    original = verify_provenance(source, contract)
    if not original.get("passed"):
        raise ValueError("A verified original model is required")
    record = contract["model_provenance"]
    if record["compiled_model_file"] != "model.mjb":
        raise ValueError("This comparison requires the preserved uncompressed baseline")
    model = mujoco.MjModel.from_binary_path(str(source / "model.mjb"))
    bodies = [row["model_id"] for row in record["objects"] if row["model_kind"] == "body"]
    sites = [row["model_id"] for row in record["objects"] if row["model_kind"] == "site"]
    wrapper = SimpleNamespace(env=SimpleNamespace(model=model), object_names=contract["object_names"],
                              body_ids=bodies, target_site=sites[0] if sites else -1)
    output.mkdir(parents=True, exist_ok=False)
    compressed = capture_provenance(wrapper, output / "model.mjb.gz")
    new_contract = {**contract, "model_provenance": compressed}
    verification = verify_provenance(output, new_contract)
    if compressed["compiled_model_sha256"] != record["compiled_model_sha256"]:
        raise ValueError("Re-saving changed original model bytes; lossless comparison failed")
    with np.load(source / "episode.npz", allow_pickle=False) as archive:
        seconds = float(archive["next_timestamp"][-1] - archive["timestamp"][0])
    result = {"source": str(source), "new_simulation_seconds": 0,
              "measurement_episode_seconds": seconds, "provenance": compressed,
              "verification": verification,
              "saving_fraction": 1 - compressed["stored_model_bytes"] / compressed["raw_model_bytes"],
              "model_only_TB_per_1000h": {
                  "raw": compressed["raw_model_bytes"] * 3_600_000 / seconds / 1e12,
                  "gzip": compressed["stored_model_bytes"] * 3_600_000 / seconds / 1e12},
              "limitations": "One object/episode measurement; excludes work copies, videos, arrays and task mix"}
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.source, args.output), indent=2))
