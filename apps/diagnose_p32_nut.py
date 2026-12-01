"""Describe the earliest physical failure in recorded Nut development runs."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def diagnose(directory):
    manifest = json.loads((directory / "source_episode/manifest.json").read_text())
    with np.load(directory / "source_episode/episode.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    target = np.asarray(manifest["metadata"]["nut_position"])
    stages = {"close": 4, "hold": 5, "lift": 6, "transport": 8,
              "descend": 9, "task_verify": 12}
    results = {}
    for name, code in stages.items():
        indices = np.flatnonzero(arrays["stage"] == code)
        if not len(indices):
            continue
        q = arrays["object_quaternion_wxyz"][indices][:, [1, 2, 3, 0]]
        vertical = Rotation.from_quat(q).as_matrix()[:, 2, 2]
        position = arrays["object_position"][indices]
        contacts = arrays["robot_object_contact_count"][indices]
        results[name] = {
            "frames": len(indices), "last_position": position[-1].tolist(),
            "last_horizontal_error": float(np.linalg.norm(position[-1, :2] - target[:2])),
            "last_tilt_degrees": float(np.rad2deg(np.arccos(np.clip(vertical[-1], -1, 1)))),
            "last_contact_count": int(contacts[-1]),
            "contact_frame_fraction": float(np.mean(contacts > 0)),
            "success_frames": int(arrays["task_success"][indices].sum()),
        }
    lost_at_lift = results.get("lift", {}).get("last_contact_count") == 0
    diagnosis = "task_success_recorded" if manifest["success"] else (
        "contact_lost_by_end_of_lift" if lost_at_lift else "inspect_insertion_conditions")
    return {"case": directory.name, "success": manifest["success"], "stages": results,
            "diagnosis": diagnosis,
            "source": str(directory / "source_episode/episode.npz")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"cases": [diagnose(path) for path in args.case]}
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))
