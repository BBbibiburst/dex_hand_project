"""Select and run a bounded P29 native-HD resolution comparison matrix."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


ROOTS = {
    "lift": Path("outputs/dex_hand_top100_v2"),
    "pick_place": Path("outputs/pick_place_top100_final"),
    "stack": Path("outputs/stack_task_valid_v24"),
    "push": Path("outputs/push_top100_v30"),
    "nut_assembly": Path("outputs/nut_assembly_top100_final"),
}


def _episode_is_compatible(manifest: Path, payload: dict) -> bool:
    arrays = manifest.parent / str(payload.get("arrays", "episode.npz"))
    if not arrays.is_file():
        return False
    try:
        with np.load(arrays, allow_pickle=False) as archive:
            return all(name in archive for name in ("qpos", "qvel", "ctrl", "action", "stage"))
    except (OSError, ValueError):
        return False


def select_manifests(per_label: int = 3) -> list[dict]:
    selected = []
    for task, root in ROOTS.items():
        buckets = {True: [], False: []}
        seen = {True: set(), False: set()}
        manifests = sorted(root.rglob("manifest.json"))
        manifests.sort(key=lambda path: ("best_trajectory" not in path.parts, len(path.parts), str(path)))
        for manifest in manifests:
            try:
                payload = json.loads(manifest.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            success = bool(payload.get("success", False))
            object_id = str(payload.get("object_id", ""))
            if not object_id or object_id in seen[success]:
                continue
            if not _episode_is_compatible(manifest, payload):
                continue
            seen[success].add(object_id)
            buckets[success].append(manifest)
        for success in (True, False):
            for rank, manifest in enumerate(buckets[success][:per_label]):
                payload = json.loads(manifest.read_text(encoding="utf-8"))
                selected.append(
                    {
                        "task": task,
                        "success": success,
                        "rank": rank,
                        "object_id": payload.get("object_id"),
                        "manifest": str(manifest),
                        "failure_reason": payload.get("failure_reason"),
                    }
                )
    return selected


def _job_id(row: dict, width: int, height: int) -> str:
    label = "success" if row["success"] else "failure"
    digest = hashlib.sha256(row["manifest"].encode()).hexdigest()[:8]
    return f"{row['task']}_{label}_{row['rank']:02d}_{digest}_{width}x{height}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-label", type=int, default=3)
    parser.add_argument("--max-frames", type=int, default=60)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resolution", action="append")
    parser.add_argument("--timeout-seconds", type=int, default=300)
    return parser


def _run_job(args, row, width, height):
    job_id = _job_id(row, width, height)
    job_output = args.output / "clips" / job_id
    stdout_path = args.output / "logs" / f"{job_id}.stdout.log"
    stderr_path = args.output / "logs" / f"{job_id}.stderr.log"
    command = [
        sys.executable,
        "apps/run_p29_hd_replay_smoke.py",
        "--manifest",
        row["manifest"],
        "--output",
        str(job_output),
        "--width",
        str(width),
        "--height",
        str(height),
        "--max-frames",
        str(args.max_frames),
    ]
    started = time.perf_counter()
    environment = dict(os.environ)
    environment["MUJOCO_GL"] = "egl"
    try:
        result = subprocess.run(
            command,
            cwd=Path.cwd(),
            env=environment,
            capture_output=True,
            text=True,
            timeout=args.timeout_seconds,
            check=False,
        )
        stdout_path.write_text(result.stdout, encoding="utf-8")
        stderr_path.write_text(result.stderr, encoding="utf-8")
        status = "PASS" if result.returncode == 0 else "FAIL"
        error = None if result.returncode == 0 else result.stderr[-2000:]
    except subprocess.TimeoutExpired as exc:
        stdout_path.write_text(exc.stdout or "", encoding="utf-8")
        stderr_path.write_text(exc.stderr or "", encoding="utf-8")
        status, error = "TIMEOUT", f"Exceeded {args.timeout_seconds} seconds"
    return {
        **row,
        "job_id": job_id,
        "resolution_wh": [width, height],
        "status": status,
        "error": error,
        "wall_seconds_outer": time.perf_counter() - started,
        "output": str(job_output),
        "command": command,
    }


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"Refusing to reuse matrix output: {args.output}")
    (args.output / "logs").mkdir(parents=True)
    (args.output / "clips").mkdir()
    selected = select_manifests(args.per_label)
    resolutions = []
    for value in dict.fromkeys(args.resolution or ["1280x720", "1920x1080"]):
        width, height = (int(item) for item in value.lower().split("x", 1))
        resolutions.append((width, height))
    jobs = [(row, width, height) for row in selected for width, height in resolutions]
    started = time.perf_counter()
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_run_job, args, *job) for job in jobs]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(row["job_id"], row["status"], flush=True)
    payload = {
        "selection": selected,
        "jobs": sorted(rows, key=lambda row: row["job_id"]),
        "workers": args.workers,
        "max_frames": args.max_frames,
        "wall_seconds": time.perf_counter() - started,
        "passed": sum(row["status"] == "PASS" for row in rows),
        "failed": sum(row["status"] != "PASS" for row in rows),
    }
    (args.output / "matrix_run.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: payload[key] for key in ("passed", "failed", "wall_seconds")}))
    return 0 if not payload["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
