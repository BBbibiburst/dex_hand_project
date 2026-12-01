"""Recompute P32 development evidence from actual episode arrays and videos."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from source.data.production_recorder import validate_online_arrays
from source.data.production_video import verify_video


def summarize(root):
    rows = []
    for result_path in sorted(root.glob("*/result.json")):
        row = json.loads(result_path.read_text())
        row["case"] = result_path.parent.name
        arrays_path = result_path.parent / "source_episode/episode.npz"
        row["recomputed"] = False
        if arrays_path.exists():
            try:
                with np.load(arrays_path, allow_pickle=False) as archive:
                    arrays = {key: archive[key] for key in archive.files}
                source_meta = json.loads((arrays_path.parent / "manifest.json").read_text())
                schema = source_meta.get("metadata", {}).get("online_contract", {}).get("schema")
                row["source_contract_schema"] = schema
                row["actual_contract"] = validate_online_arrays(arrays, require_causal=schema == "five-task-online-v3")
                row["object_shape"] = list(arrays["object_state"].shape)
                row["episode_sha256"] = hashlib.sha256(arrays_path.read_bytes()).hexdigest()
                row["recomputed"] = True
                if row.get("rgb_status") == "DECODE_VERIFIED":
                    row["actual_video"] = verify_video(
                        result_path.parent / "agentview.mp4", len(arrays["timestamp"]))
            except Exception as error:
                row["recompute_error"] = f"{type(error).__name__}: {error}"
                row["recomputed"] = False
        rows.append(row)
    return {"schema": "p32-b-development-evidence-v1", "production_ready": False,
            "note": "Development tests may repeat template conditions; never sum them as unique production hours.",
            "cases": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.root)
    commands = []
    for case in result["cases"]:
        command = [sys.executable, "apps/run_p32_online_contract.py", "--task", case["task"],
                   "--manifest", case["reference_manifest"], "--seed", str(case["seed"]),
                   "--output", str(args.root / case["case"])]
        if "rgb" in case["case"] or case.get("rgb_status") == "DECODE_VERIFIED":
            command.append("--rgb")
        if case.get("handle_manifest"):
            command += ["--handle-manifest", case["handle_manifest"], "--nut-grasp-offset-z",
                        str(case.get("nut_grasp_offset_z", 0.)), "--nut-grip-policy",
                        case.get("nut_grip_policy", "adaptive")]
        if case.get('conditions'):
            settings = args.root / 'reproduction_configs'
            settings.mkdir(exist_ok=True)
            path = settings / f"{case['case']}.conditions.json"
            if path.exists() and json.loads(path.read_text()) != case['conditions']:
                raise ValueError('Existing reproduction conditions differ from actual run metadata')
            if not path.exists():
                path.write_text(json.dumps(case['conditions'], indent=2) + '\n')
            command += ['--conditions', str(path)]
        commands.append({"case": case["case"], "argv": command,
                         "output_exists_do_not_overwrite": True})
    (args.root / "run_commands.json").write_text(json.dumps({
        "provenance": "reconstructed from actual case result metadata; use a fresh output path to rerun",
        "environment": {"MUJOCO_GL": "egl", "PYTHONPATH": "."},
        "external_timeout_seconds": "120 without RGB, 180 with RGB", "commands": commands,
    }, indent=2) + "\n")
    path = args.root / "summary.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(path)
    print(json.dumps({"cases": len(result["cases"]), "summary": str(path)}))
