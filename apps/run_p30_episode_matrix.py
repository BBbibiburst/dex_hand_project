"""Run a bounded matrix of complete P30 episode replays."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def _write_json_atomic(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--mode", choices=("serial", "async"), required=True)
    parser.add_argument("--queue-size", type=int, default=8)
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    return parser


def _run_one(job: dict, root: Path, args: argparse.Namespace) -> dict:
    destination = root / job["job_id"]
    stdout = root / f"{job['job_id']}.stdout.json"
    stderr = root / f"{job['job_id']}.stderr.log"
    command = [
        sys.executable,
        "apps/run_p30_full_episode.py",
        "--manifest", job["manifest"],
        "--output", str(destination),
        "--encoder", args.encoder,
        "--mode", args.mode,
        "--queue-size", str(args.queue_size),
    ]
    env = dict(os.environ)
    env["MUJOCO_GL"] = "egl"
    started = time.perf_counter()
    try:
        with stdout.open("wb") as out_stream, stderr.open("wb") as err_stream:
            completed = subprocess.run(
                command,
                cwd=Path(__file__).resolve().parents[1],
                env=env,
                stdout=out_stream,
                stderr=err_stream,
                timeout=args.timeout_seconds,
                check=False,
            )
        status = "passed" if completed.returncode == 0 else "failed"
        error = None
    except subprocess.TimeoutExpired as exc:
        status = "timeout"
        error = str(exc)
    manifest = destination / "manifest.json"
    result = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else None
    return {
        **job,
        "status": status,
        "error": error,
        "command": command,
        "job_wall_seconds": time.perf_counter() - started,
        "output": str(destination),
        "result": result,
    }


def run(args: argparse.Namespace) -> dict:
    if args.output.exists():
        raise FileExistsError(f"Refusing existing output {args.output}")
    jobs = json.loads(args.selection.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True)
    started = time.perf_counter()
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(_run_one, job, args.output, args): job for job in jobs}
        for future in as_completed(futures):
            rows.append(future.result())
            _write_json_atomic(
                args.output / "progress.json",
                {
                    "schema_version": "p30-episode-matrix-progress-v1",
                    "completed": len(rows),
                    "total": len(jobs),
                    "rows": sorted(rows, key=lambda row: row["job_id"]),
                },
            )
    wall = time.perf_counter() - started
    valid = [row for row in rows if row["status"] == "passed" and row["result"]]
    physical = sum(row["result"]["physical_seconds"] for row in valid)
    payload = {
        "schema_version": "p30-episode-matrix-v1",
        "selection": str(args.selection.resolve()),
        "workers": args.workers,
        "encoder": args.encoder,
        "mode": args.mode,
        "queue_size": args.queue_size,
        "wall_seconds": wall,
        "valid_physical_seconds": physical,
        "effective_physics_seconds_per_wall_second": physical / wall,
        "passed": len(valid),
        "failed": len(rows) - len(valid),
        "jobs": sorted(rows, key=lambda row: row["job_id"]),
    }
    _write_json_atomic(args.output / "matrix_run.json", payload)
    print(json.dumps(payload))
    return payload


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
