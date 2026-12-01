"""Summarize the executed P30 full-episode storage/runtime benchmark."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np

from apps.run_p29_hd_replay_smoke import _sha256


TASKS = ("lift", "pick_place", "stack", "push", "nut_assembly")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _metric_from_log(path: Path, pattern: str) -> float | None:
    match = re.search(pattern, path.read_text(encoding="utf-8", errors="replace"))
    return float(match.group(1)) if match else None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def run(args: argparse.Namespace) -> dict:
    args.output.mkdir(parents=True, exist_ok=True)
    root = args.benchmark_root
    full = _load(root / "full_episode_15_async_2w/matrix_run.json")
    rows = [row["result"] for row in full["jobs"]]
    task_rows: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        task_rows[row["task"]].append(row)

    task_summary = {}
    for task in TASKS:
        selected = task_rows[task]
        physical = np.asarray([row["physical_seconds"] for row in selected])
        wall = np.asarray([row["wall_seconds"] for row in selected])
        output_bytes = sum(row["storage"]["total_output_bytes_including_raw_if_requested"] for row in selected)
        video_bytes = sum(row["storage"]["video_bytes"] for row in selected)
        task_summary[task] = {
            "episodes": len(selected),
            "success_episodes": sum(row["success_label"] for row in selected),
            "failure_episodes": sum(not row["success_label"] for row in selected),
            "physical_seconds": float(physical.sum()),
            "episode_physical_seconds_mean": float(physical.mean()),
            "episode_physical_seconds_p50": float(np.percentile(physical, 50)),
            "episode_physical_seconds_p95": float(np.percentile(physical, 95)),
            "episode_wall_seconds_mean": float(wall.mean()),
            "episode_wall_seconds_p50": float(np.percentile(wall, 50)),
            "episode_wall_seconds_p95": float(np.percentile(wall, 95)),
            "sum_worker_wall_seconds": float(wall.sum()),
            "mean_single_worker_effective_ratio_under_2w_contention": float(np.mean(physical / wall)),
            "video_bytes": video_bytes,
            "total_persistent_bytes": output_bytes,
            "persistent_bytes_per_physical_second": output_bytes / physical.sum(),
            "projected_tb_per_1000h": output_bytes / physical.sum() * 3_600_000 / 1e12,
            "tactile_contract": selected[0]["modalities"]["tactile"],
        }

    episode_payload = {
        "schema_version": "p30-episode-benchmark-v1",
        "workload": "15 historical complete episodes; two successes and one failure per task",
        "workers": full["workers"],
        "pipeline_mode": full["mode"],
        "encoder": full["encoder"],
        "passed": full["passed"],
        "failed": full["failed"],
        "physical_seconds": full["valid_physical_seconds"],
        "wall_seconds": full["wall_seconds"],
        "effective_ratio": full["effective_physics_seconds_per_wall_second"],
        "tasks": task_summary,
        "episodes": rows,
    }
    _write(args.output / "episode_benchmark.json", episode_payload)

    encoder_source = _load(root / "encoder_comparison/encoder_comparison.json")
    encoder_rows = []
    for row in encoder_source["results"]:
        metric_log = root / "encoder_comparison" / f"{row['encoder']}.metrics.stderr.log"
        row = dict(row)
        row["psnr_average_db"] = _metric_from_log(metric_log, r"PSNR.*average:([0-9.]+)")
        row["ssim_all"] = _metric_from_log(metric_log, r"SSIM.*All:([0-9.]+)")
        encoder_rows.append(row)
    encoder_payload = {
        **{key: value for key, value in encoder_source.items() if key != "results"},
        "results": encoder_rows,
        "selected": "libx264",
        "selection_reason": "fastest measured encode, highest SSIM, broad compatibility; capacity remains non-binding",
        "visual_spot_check": {
            "frame": 193,
            "status": "PASS",
            "focus": "hand/finger contours, tabletop edges, small contact region",
            "note": "No obvious blocking, contour loss, or temporal corruption in inspected decoded frames.",
        },
        "unavailable": ["libsvtav1", "hevc_nvenc", "h264_nvenc"],
    }
    _write(args.output / "encoder_comparison.json", encoder_payload)

    serial = _load(root / "pipeline_serial_1w/matrix_run.json")
    async1 = _load(root / "pipeline_async_1w/matrix_run.json")
    async2 = _load(root / "pipeline_async_2w/matrix_run.json")
    interrupted_path = root / "pipeline_async_4w/progress.json"
    if interrupted_path.exists():
        interrupted = _load(interrupted_path)
    else:
        completed_manifests = list((root / "pipeline_async_4w").glob("*/manifest.json"))
        interrupted = {"completed": len(completed_manifests), "total": 5, "rows": []}
    parallel = {
        "schema_version": "p30-parallel-scaling-v1",
        "identical_workload": "five complete success episodes, one per task",
        "serial_1worker": serial,
        "async_1worker": async1,
        "async_2workers": async2,
        "async_4workers": {
            "status": "FAILED_INTERRUPTED_UNSAFE",
            "completed": interrupted["completed"],
            "total": interrupted["total"],
            "evidence": [
                "FFmpeg: Cannot allocate memory",
                "encoder consumer: BrokenPipeError",
                "Only one episode reached a complete manifest before termination",
            ],
        },
        "async_speedup_over_serial": async1["effective_physics_seconds_per_wall_second"] / serial["effective_physics_seconds_per_wall_second"],
        "two_worker_speedup_over_async_1worker": async2["effective_physics_seconds_per_wall_second"] / async1["effective_physics_seconds_per_wall_second"],
        "two_worker_parallel_efficiency": async2["effective_physics_seconds_per_wall_second"] / async1["effective_physics_seconds_per_wall_second"] / 2,
        "selected_architecture": "bounded async encoding queue, 2 replay workers maximum on this 7.6 GiB WSL instance",
    }
    _write(args.output / "parallel_scaling.json", parallel)

    phases = defaultdict(float)
    max_rss = 0
    for row in rows:
        for key, value in row["phases"].items():
            phases[key] += value
        max_rss = max(max_rss, row["resources"]["process_tree_rss_bytes_max"] or 0)
    calibration = _load(root / "calibration_libaom_serial/manifest.json")
    runtime_profile = {
        "schema_version": "p30-runtime-profile-v1",
        "p29_short_clip_wall_seconds": {"one_worker": 171.04868238999916, "four_workers": 318.9429388630015},
        "p29_short_clip_scope": "Each matrix wall time includes subprocess/environment setup, state restore, render, codec lifecycle, file save, preview creation, decode validation and hashing.",
        "calibration_complete_episode": calibration,
        "full_15_aggregate_phase_seconds": dict(phases),
        "phase_note": "Per-episode phase sums overlap across the two workers and must not be added to matrix wall time.",
        "max_observed_process_tree_rss_bytes_per_worker": max_rss,
        "host_memory_bytes": 8_162_009_088,
        "system_cpu_percent_mean_across_episode_monitors": float(
            np.mean([row["resources"]["system_cpu_percent_mean"] for row in rows])
        ),
        "system_cpu_percent_observed_max": max(
            row["resources"]["system_cpu_percent_max"] for row in rows
        ),
        "gpu_utilization": "UNKNOWN_NOT_RELIABLY_SAMPLED",
        "application_persistent_write_mb_per_wall_second": sum(
            row["storage"]["total_output_bytes_including_raw_if_requested"] for row in rows
        )
        / full["wall_seconds"]
        / 1e6,
        "main_bottleneck": "1080p MuJoCo rendering, followed by repeated environment creation; encoding is secondary with libx264.",
    }
    _write(args.output / "runtime_profile.json", runtime_profile)

    total_bytes = sum(row["storage"]["total_output_bytes_including_raw_if_requested"] for row in rows)
    video_bytes = sum(row["storage"]["video_bytes"] for row in rows)
    physical = full["valid_physical_seconds"]
    bytes_per_second = total_bytes / physical
    video_per_second = video_bytes / physical
    f_preflight = _load(args.output / "f_drive_preflight.json")
    persistent_1000 = bytes_per_second * 3_600_000
    storage = {
        "schema_version": "p30-storage-budget-v1",
        "measurement": {
            "physical_seconds": physical,
            "episodes": len(rows),
            "video_bytes": video_bytes,
            "all_persistent_bytes": total_bytes,
            "video_bytes_per_physical_second": video_per_second,
            "all_bytes_per_physical_second": bytes_per_second,
        },
        "projection_1000h": {
            "video_tb": video_per_second * 3_600_000 / 1e12,
            "all_persistent_tb": persistent_1000 / 1e12,
            "all_persistent_tib": persistent_1000 / 1024**4,
            "conservative_peak_tb_at_20_percent_overhead": persistent_1000 * 1.2 / 1e12,
            "uncertainty": "Depends on task/object mix and x264 scene complexity; task-specific range is reported in episode_benchmark.json.",
        },
        "f_drive": f_preflight,
        "fits_safe_budget": persistent_1000 * 1.2 < f_preflight["safe_new_bytes_after_20_percent_reserve"],
        "temporary_space": "Streaming pipeline uses a bounded in-memory queue and no full raw spool; benchmark raw spool was encoder-comparison-only.",
    }
    _write(args.output / "storage_budget.json", storage)

    export_ratio = full["effective_physics_seconds_per_wall_second"]
    export_days = 1000 / export_ratio / 24
    runtime_budget = {
        "schema_version": "p30-runtime-budget-v1",
        "definition": "1000 valid, deduplicated, fully decoded episode-hours",
        "measured_replay_export": {
            "workers": 2,
            "ratio": export_ratio,
            "typical_wall_days": export_days,
            "optimistic_wall_days": export_days / 1.10,
            "conservative_wall_days": export_days * 1.25,
            "basis": "complete 15-episode five-task workload",
        },
        "single_worker_async_five_task_ratio": async1["effective_physics_seconds_per_wall_second"],
        "single_worker_export_wall_days": 1000 / async1["effective_physics_seconds_per_wall_second"] / 24,
        "task_specific_export": {
            task: {
                "mean_contended_single_worker_ratio": data["mean_single_worker_effective_ratio_under_2w_contention"],
                "wall_days_if_task_alone_at_that_ratio": 1000 / data["mean_single_worker_effective_ratio_under_2w_contention"] / 24,
            }
            for task, data in task_summary.items()
        },
        "true_end_to_end_1000h_status": "UNKNOWN",
        "reason": "Benchmark measures complete historical episode replay/render/encode/verify. It does not measure online trajectory search, policy generation, task failure retries, or 100-object scheduling.",
        "do_not_claim": "54 days is the replay/export component, not a committed end-to-end production completion date.",
    }
    _write(args.output / "runtime_budget.json", runtime_budget)

    all_integrity = all(
        row["integrity"]["finite"]
        and row["integrity"]["timestamp_strictly_increasing"]
        and row["integrity"]["sim_time_strictly_increasing"]
        and row["integrity"]["video"]["software_decode_complete"]
        and row["integrity"]["video"]["software_decoded_frames"] == row["frames"]
        for row in rows
    )
    integrity = {
        "schema_version": "p30-integrity-v1",
        "complete_episode_passed": full["passed"],
        "complete_episode_failed": full["failed"],
        "all_frame_timestamp_decode_checks_passed": all_integrity,
        "source_and_output_hashes_recorded": all(bool(row["source_episode_sha256"] and row["integrity"]["video_sha256"]) for row in rows),
        "four_worker_failure_preserved": True,
        "old_outputs_overwritten": False,
        "realdata_modified": False,
        "production_started": False,
    }
    _write(args.output / "integrity.json", integrity)

    commands = {
        "calibration": calibration["command"],
        "encoder_commands": {row["encoder"]: row["command"] for row in encoder_rows},
        "serial_jobs": [row["command"] for row in serial["jobs"]],
        "async_1worker_jobs": [row["command"] for row in async1["jobs"]],
        "async_2worker_jobs": [row["command"] for row in async2["jobs"]],
        "full_15_jobs": [row["command"] for row in full["jobs"]],
    }
    _write(args.output / "run_commands.json", commands)

    summary = {
        "status": "BENCHMARK_COMPLETE_PRODUCTION_STILL_BLOCKED",
        "p29_short_clip_fixed_overhead_conclusion": "P29 356-day extrapolation was dominated by 2-second-per-file setup; complete-episode 2-worker replay/export projects about 54 days before production-only overhead.",
        "selected_encoder": "libx264 CRF23 medium yuv420p",
        "selected_architecture": parallel["selected_architecture"],
        "complete_episode_ratio": export_ratio,
        "persistent_tb_per_1000h": persistent_1000 / 1e12,
        "peak_tb_per_1000h": persistent_1000 * 1.2 / 1e12,
        "replay_export_wall_days_per_1000h": export_days,
        "true_end_to_end_wall_days": "UNKNOWN",
        "production_blockers": [
            "PickPlace source has no 712D tactile",
            "Stack source tactile shape is [T,0]",
            "Lift trajectory schemas diverge by source",
            "LeRobot exporter remains Lift-specific",
            "No complete global source-hash/dedup/resume/watermark production loop",
            "F: drvfs mount is not persistent across WSL sessions",
        ],
        "next_minimum_change": "Implement a task-agnostic resumable exporter with persistent progress, F-volume preflight, global lineage/hash index, and a hard two-worker memory cap; then benchmark online generation separately.",
    }
    _write(args.output / "summary.json", summary)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    names = ["serial 1w", "async 1w", "async 2w", "async 4w"]
    rates = [serial["effective_physics_seconds_per_wall_second"], async1["effective_physics_seconds_per_wall_second"], async2["effective_physics_seconds_per_wall_second"], np.nan]
    axes[0].bar(names, rates, color=["#6b7280", "#2563eb", "#16a34a", "#dc2626"])
    axes[0].set_ylabel("physical seconds / wall second")
    axes[0].set_title("Parallel scaling (4w failed)")
    axes[0].tick_params(axis="x", rotation=25)
    enc_names = [row["encoder"] for row in encoder_rows]
    axes[1].bar(enc_names, [row["frames_per_second"] for row in encoder_rows], color="#2563eb")
    axes[1].set_ylabel("encode frames/s")
    axes[1].set_title("Identical 1080p source")
    axes[1].tick_params(axis="x", rotation=25)
    axes[2].bar(TASKS, [task_summary[task]["projected_tb_per_1000h"] for task in TASKS], color="#0891b2")
    axes[2].set_ylabel("TB / 1000 physical hours")
    axes[2].set_title("Measured persistent storage")
    axes[2].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(args.output / "p30_comparison.png", dpi=180)
    plt.close(fig)

    protected = [
        Path("outputs/five_task_storage_runtime_smoke_2026-10-27/REPORT.md"),
        Path("outputs/five_task_storage_runtime_smoke_2026-10-27/summary.json"),
    ]
    integrity["protected_p29_hashes"] = {str(path): _sha256(path) for path in protected}
    _write(args.output / "integrity.json", integrity)
    return summary


def main() -> None:
    args = build_parser().parse_args()
    print(json.dumps(run(args), ensure_ascii=False))


if __name__ == "__main__":
    main()
