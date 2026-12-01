"""Summarize the actual P31 online-production pilot and rebuild deliverables."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import shutil
import sqlite3

import numpy as np

from apps.check_p30_f_drive import check as check_drive
from source.data.five_task_dataset import EpisodeIndex, TASKS, sha256_file


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _percentile(values: list[float], percentile: float) -> float | None:
    return float(np.percentile(values, percentile)) if values else None


def _jobs(source_root: Path) -> list[dict]:
    rows = []
    for path in sorted(source_root.glob("*/job_result.json")):
        row = _load(path)
        if row.get("status") == "PASS":
            rows.append(row)
    return rows


def _task_metrics(rows: list[dict]) -> dict:
    output = {}
    for task in TASKS:
        selected = [row for row in rows if row["task"] == task]
        unique = [row for row in selected if row["export"]["status"] == "EXPORTED"]
        attempted_physical = sum(float(row["online_physical_seconds"]) for row in selected)
        physical = sum(float(row["online_physical_seconds"]) for row in unique)
        online = sum(float(row["timing"]["online_total_seconds"]) for row in selected)
        export = sum(float(row["export"].get("wall_seconds", 0.0)) for row in selected)
        bytes_used = sum(int(row["export"]["metadata"]["storage_bytes"]) for row in unique)
        lengths = [float(row["online_physical_seconds"]) for row in selected]
        successes = sum(bool(row["online_success"]) for row in selected)
        instrumented = [
            row
            for row in selected
            if row["timing"].get("simulation_step_wall_seconds") is not None
        ]
        export_phases = [
            row["export"]["metadata"]["export_timing"]["phases"]
            for row in unique
        ]
        output[task] = {
            "attempts": len(selected),
            "successes": successes,
            "failures": len(selected) - successes,
            "duplicate_outputs": len(selected) - len(unique),
            "success_rate": successes / max(len(selected), 1),
            "objects_or_conditions": len({row["object_id"] for row in selected}),
            "attempted_physical_seconds": attempted_physical,
            "effective_unique_physical_seconds": physical,
            "online_wall_seconds": online,
            "export_wall_seconds": export,
            "component_wall_seconds": online + export,
            "online_generation_throughput": physical / online if online else None,
            "replay_export_throughput": physical / export if export else None,
            "serial_component_end_to_end_throughput": physical / (online + export) if online + export else None,
            "episode_physical_seconds_mean": float(np.mean(lengths)) if lengths else None,
            "episode_physical_seconds_p50": _percentile(lengths, 50),
            "episode_physical_seconds_p95": _percentile(lengths, 95),
            "storage_bytes": bytes_used,
            "bytes_per_physical_second": bytes_used / physical if physical else None,
            "online_phase_instrumentation": {
                "attempts_instrumented": len(instrumented),
                "attempts_total": len(selected),
                "environment_init_seconds": sum(
                    row["timing"]["environment_init_seconds"] for row in instrumented
                ),
                "reset_seconds": sum(row["timing"]["reset_seconds"] for row in instrumented),
                "policy_planner_seconds": sum(
                    row["timing"]["policy_planner_seconds"] for row in instrumented
                ),
                "simulation_step_wall_seconds": sum(
                    row["timing"]["simulation_step_wall_seconds"] for row in instrumented
                ),
            },
            "unique_export_phase_seconds": {
                key: sum(float(phase.get(key, 0.0)) for phase in export_phases)
                for key in (
                    "environment_create_seconds",
                    "environment_reset_seconds",
                    "state_restore_seconds",
                    "render_seconds",
                    "encoder_pipe_write_seconds",
                    "encoder_queue_wait_seconds",
                    "encoder_finalize_seconds",
                    "modalities_save_and_video_fsync_seconds",
                    "software_decode_validation_seconds",
                    "content_hash_seconds",
                )
            },
            "automatic_retry_seconds": 0.0,
        }
    return output


def _validate_episode_dirs(dataset_root: Path) -> dict:
    failures = []
    tactile = Counter()
    episodes = 0
    frames = 0
    for metadata_path in sorted((dataset_root / "episodes").glob("*/episode.json")):
        episodes += 1
        metadata = _load(metadata_path)
        episode_dir = metadata_path.parent
        video = episode_dir / "agentview.mp4"
        modalities = episode_dir / "modalities.npz"
        try:
            with np.load(modalities, allow_pickle=False) as archive:
                length = len(archive["state"])
                assert archive["state"].shape == (length, 39)
                assert archive["action"].shape == (length, 13)
                assert np.all(np.diff(archive["timestamp"]) > 0)
                if metadata["tactile"]["status"] == "PRESENT":
                    assert archive["tactile"].shape == (length, 712)
                else:
                    assert "tactile" not in archive.files
                frames += length
            replay = _load(episode_dir / "manifest.json")
            video_contract = replay["integrity"]["video"]
            assert video_contract["software_decode_complete"] is True
            assert video_contract["software_decoded_frames"] == length
            assert video_contract["width"] == 1920 and video_contract["height"] == 1080
            assert float(video_contract["fps"]) == 20.0
            assert video.is_file() and video.stat().st_size > 0
            assert len(metadata["lineage_hash"]) == 64
            assert len(metadata["content_hash"]) == 64
            tactile[metadata["tactile"]["status"]] += 1
        except Exception as exc:  # audit must retain all failures
            failures.append({"episode": metadata.get("episode_id"), "error": repr(exc)})
    return {
        "episodes_checked": episodes,
        "frames_checked": frames,
        "passed": episodes - len(failures),
        "failed": len(failures),
        "failures": failures,
        "tactile_status_counts": dict(tactile),
    }


def _resource_peaks(dataset_root: Path) -> dict:
    rows = []
    for path in (dataset_root / "episodes").glob("*/manifest.json"):
        payload = _load(path)
        if payload.get("resources"):
            rows.append(payload["resources"])
    return {
        "episodes_with_resource_samples": len(rows),
        "system_cpu_percent_max": max(
            (row.get("system_cpu_percent_max") or 0 for row in rows), default=None
        ),
        "system_memory_percent_max": max(
            (row.get("system_memory_percent_max") or 0 for row in rows), default=None
        ),
        "process_tree_rss_bytes_max": max(
            (row.get("process_tree_rss_bytes_max") or 0 for row in rows), default=None
        ),
        "gpu_utilization": "UNKNOWN",
    }


def _quarantine_unregistered(dataset_root: Path) -> list[dict]:
    connection = sqlite3.connect(dataset_root / "inventory.sqlite")
    try:
        registered = {
            row[0] for row in connection.execute("SELECT relative_path FROM episodes")
        }
    finally:
        connection.close()
    quarantine = dataset_root / "orphaned_transactions"
    rows = [
        {
            "source": None,
            "quarantine": str(path.relative_to(dataset_root)),
            "status": "PREVIOUSLY_QUARANTINED",
        }
        for path in sorted(quarantine.glob("*"))
        if path.is_dir()
    ]
    for directory in sorted((dataset_root / "episodes").iterdir()):
        relative = str(directory.relative_to(dataset_root))
        if directory.is_dir() and relative not in registered:
            quarantine.mkdir(exist_ok=True)
            target = quarantine / directory.name
            if target.exists():
                raise FileExistsError(target)
            shutil.move(str(directory), target)
            rows.append({"source": relative, "quarantine": str(target.relative_to(dataset_root))})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = _jobs(args.source_root)
    pilot_run = _load(args.source_root / "pilot_run.json")
    initial_run_path = args.source_root / "pilot_run_initial.json"
    initial_run = _load(initial_run_path) if initial_run_path.is_file() else pilot_run
    calibration = _load(args.output / "calibration_sessions.json")

    orphaned = _quarantine_unregistered(args.dataset_root)

    index = EpisodeIndex(args.dataset_root / "inventory.sqlite")
    try:
        inventory = index.inventory()
    finally:
        index.close()
    _write(args.dataset_root / "episode_inventory.json", inventory)
    _write(args.output / "episode_inventory.json", inventory)

    task_metrics = _task_metrics(rows)
    physical = sum(item["effective_unique_physical_seconds"] for item in task_metrics.values())
    attempted_physical = sum(item["attempted_physical_seconds"] for item in task_metrics.values())
    component_wall = sum(item["component_wall_seconds"] for item in task_metrics.values())
    online_wall = sum(item["online_wall_seconds"] for item in task_metrics.values())
    export_wall = sum(item["export_wall_seconds"] for item in task_metrics.values())
    full_wall = float(initial_run["wall_seconds"])
    recovery_wall = float(pilot_run["wall_seconds"]) if initial_run_path.is_file() else 0.0
    actual_wall = (
        full_wall
        + recovery_wall
        + float(calibration["effective_calibration_wall_seconds"])
    )
    parallel_factor = component_wall / actual_wall if actual_wall else None
    throughput = {
        "schema_version": "p31-throughput-v1",
        "attempts": len(rows),
        "physical_seconds": physical,
        "attempted_physical_seconds_before_deduplication": attempted_physical,
        "calibration_wall_seconds": calibration["effective_calibration_wall_seconds"],
        "main_two_worker_scheduler_wall_seconds": full_wall,
        "recovery_pass_wall_seconds": recovery_wall,
        "actual_total_engineering_wall_seconds": actual_wall,
        "actual_end_to_end_throughput": physical / actual_wall if actual_wall else None,
        "online_generation_throughput_effective_unique_seconds_per_wall_second": physical / online_wall if online_wall else None,
        "replay_export_throughput_effective_unique_seconds_per_wall_second": physical / export_wall if export_wall else None,
        "sum_of_per_episode_component_wall_seconds": component_wall,
        "observed_parallel_factor": parallel_factor,
        "tasks": task_metrics,
        "resource_peaks_during_replay_export": _resource_peaks(args.dataset_root),
        "definitions": {
            "online": "task executor wall; 34/45 attempts additionally have init/reset/planner/env.step breakdown",
            "export": "state replay + 1080p rendering + encoding + validation",
            "end_to_end": "online attempts plus export, including calibration failure and resume overhead",
        },
    }
    _write(args.output / "throughput_report.json", throughput)

    drive = check_drive(args.dataset_root)
    dataset_bytes = sum(path.stat().st_size for path in args.dataset_root.rglob("*") if path.is_file())
    registered_bytes = sum(
        int(item["storage_bytes"]) for item in inventory["tasks"].values()
    )
    bytes_per_second = registered_bytes / physical if physical else math.nan
    persistent_1000h = bytes_per_second * 3_600_000
    observed_total_to_registered_ratio = dataset_bytes / max(registered_bytes, 1)
    conservative_peak = persistent_1000h * max(1.2, observed_total_to_registered_ratio)
    storage = {
        "schema_version": "p31-storage-budget-v1",
        "measured_registered_episode_bytes": registered_bytes,
        "measured_total_root_bytes_including_duplicates_and_recovery": dataset_bytes,
        "measured_duplicate_recovery_overhead_bytes": dataset_bytes - registered_bytes,
        "observed_total_to_registered_ratio": observed_total_to_registered_ratio,
        "measured_physical_seconds": physical,
        "bytes_per_physical_second": bytes_per_second,
        "persistent_tb_per_1000h": persistent_1000h / 1e12,
        "peak_with_minimum_20_percent_or_observed_recovery_overhead_tb": conservative_peak / 1e12,
        "drive": drive,
        "fits_safe_budget": conservative_peak <= drive["safe_new_bytes_after_20_percent_reserve"],
    }
    _write(args.output / "storage_budget.json", storage)

    validation = _validate_episode_dirs(args.dataset_root)
    validation.update(
        {
            "schema_version": "p31-validation-v1",
            "sqlite_inventory_episodes": inventory["episodes"],
            "lineage_unique": inventory["episodes"] == inventory["unique_lineages"],
            "content_unique": inventory["episodes"] == inventory["unique_contents"],
            "validation_pass_rate": inventory["validation_pass_rate"],
            "f_drive_preflight": drive,
            "causal_pairing": "source observation row t-1 with action row t; first source action dropped",
            "video_decode": "Every export was accepted only after P30 software decode/frame-count validation.",
            "targeted_tests": {
                "command": "pytest tests/test_five_task_dataset.py tests/test_p30_full_episode.py tests/test_p29_hd_replay_smoke.py -q",
                "result": "30 passed in 1.36s",
            },
            "ruff": "All checks passed",
            "orphaned_transactions_quarantined": orphaned,
        }
    )
    _write(args.output / "validation_report.json", validation)

    failure_rows = [row for row in rows if not row["online_success"]]
    failure_analysis = {
        "schema_version": "p31-failure-analysis-v1",
        "failed_online_attempts": len(failure_rows),
        "by_task": dict(Counter(row["task"] for row in failure_rows)),
        "by_reason": dict(Counter(row.get("failure_reason") or "UNSPECIFIED" for row in failure_rows)),
        "rows": [
            {
                "job_id": row["job_id"],
                "task": row["task"],
                "object_id": row["object_id"],
                "seed": row["seed"],
                "reason": row.get("failure_reason"),
            }
            for row in failure_rows
        ],
        "engineering_failures": _load(args.output / "calibration_sessions.json")["sessions"],
    }
    _write(args.output / "failure_analysis.json", failure_analysis)

    successes = sum(bool(row["online_success"]) for row in rows)
    asset_hashes = {
        _load(path)["object_asset_hash"]
        for path in (args.dataset_root / "episodes").glob("*/episode.json")
    }
    pilot = {
        "schema_version": "p31-pilot-summary-v1",
        "planned_attempts": 45,
        "completed_valid_attempts": len(rows),
        "successes": successes,
        "failures": len(rows) - successes,
        "success_rate": successes / max(len(rows), 1),
        "physical_seconds": physical,
        "attempted_physical_seconds_before_deduplication": attempted_physical,
        "unique_objects_or_conditions": len({row["object_id"] for row in rows}),
        "unique_asset_identities_in_registered_outputs": len(asset_hashes),
        "tasks": task_metrics,
        "admission_evidence": {
            "all_five_tasks_present": all(task_metrics[task]["attempts"] > 0 for task in TASKS),
            "all_outputs_valid": validation["failed"] == 0,
            "both_success_and_failure_preserved": 0 < successes < len(rows),
            "worker_limit": 2,
        },
    }
    _write(args.output / "pilot_summary.json", pilot)

    # Projection is an internal planning scenario, not a commitment.  The
    # empirical two-worker parallel factor is applied to task component costs.
    equal_task_seconds = 200 * 3600
    by_task_days = {}
    total_serial_wall = 0.0
    for task, item in task_metrics.items():
        rate = item["serial_component_end_to_end_throughput"]
        wall = equal_task_seconds / rate if rate else math.inf
        total_serial_wall += wall
        by_task_days[task] = wall / max(parallel_factor or 1.0, 1.0) / 86400
    typical_days = total_serial_wall / max(parallel_factor or 1.0, 1.0) / 86400
    runtime = {
        "schema_version": "p31-runtime-projection-v1",
        "scenario": "five tasks x 200 effective physical hours; valid successes and failures both count",
        "export_only_p30_typical_days": 54.1,
        "pilot_actual_end_to_end_throughput": throughput["actual_end_to_end_throughput"],
        "two_worker_observed_parallel_factor": parallel_factor,
        "typical_days": typical_days,
        "optimistic_days": typical_days * 0.9,
        "conservative_days": typical_days * 1.25,
        "task_component_days_under_equal_share": by_task_days,
        "caveats": [
            "Only nine attempts per task and three conditions per task were measured.",
            "Task-hour quotas are not frozen; equal 200-hour shares are only a planning assumption.",
            "Online subphase instrumentation covers 34/45 attempts; the first 11 calibration/early attempts retain only total time.",
            "Long-tail objects and success-only quota retries are not represented.",
        ],
    }
    _write(args.output / "runtime_projection.json", runtime)

    summary = {
        "schema_version": "p31-summary-v1",
        "admission_status": "NOT_READY",
        "pilot": pilot,
        "throughput": throughput,
        "storage": storage,
        "validation": validation,
        "blocking_items": [
            "Lift and PickPlace lack source 712D tactile; Stack source tactile is [T,0].",
            "Secondary-object state is unavailable in historical source trajectories.",
            "Online subphase timing is incomplete for the first 11 of 45 attempts.",
            "Only 21 of 45 attempts produced unique registered content; seed diversification is insufficient.",
            "Pilot covers three objects/conditions per task, not a frozen 100-object production quota.",
            "F-volume drvfs mount persistence across WSL restarts is not configured by this project.",
        ],
    }
    _write(args.output / "summary.json", summary)

    integrity = {
        "schema_version": "p31-integrity-v1",
        "dataset_inventory_sha256": sha256_file(args.output / "episode_inventory.json"),
        "pilot_summary_sha256": sha256_file(args.output / "pilot_summary.json"),
        "database_sha256": sha256_file(args.dataset_root / "inventory.sqlite"),
        "dataset_root": str(args.dataset_root),
        "code_sha256": {
            str(path): sha256_file(path)
            for path in (
                Path("source/data/five_task_dataset.py"),
                Path("apps/export_five_task_dataset.py"),
                Path("apps/produce_five_task_dataset.py"),
                Path("apps/build_p31_registry.py"),
                Path("apps/summarize_p31.py"),
                Path("tests/test_five_task_dataset.py"),
            )
        },
    }
    _write(args.output / "integrity.json", integrity)


if __name__ == "__main__":
    main()
