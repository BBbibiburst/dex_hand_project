"""Summarize the bounded P29 storage, resolution, and throughput smoke tests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


TASK_ROOTS = {
    "lift": Path("outputs/dex_hand_top100_v2"),
    "pick_place": Path("outputs/pick_place_top100_final"),
    "stack": Path("outputs/stack_task_valid_v24"),
    "push": Path("outputs/push_top100_v30"),
    "nut_assembly": Path("outputs/nut_assembly_top100_final"),
}


def _write(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _percentiles(values):
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "minimum": float(array.min()),
        "maximum": float(array.max()),
    }


def _load_clip_manifests(matrix_root: Path):
    return [json.loads(path.read_text()) for path in sorted((matrix_root / "clips").glob("*/manifest.json"))]


def _tree_hash(path: Path) -> str | None:
    if not path.is_dir():
        return None
    digest = hashlib.sha256()
    for file_path in sorted(item for item in path.rglob("*") if item.is_file()):
        digest.update(str(file_path.relative_to(path)).encode())
        with file_path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def _object_coverage() -> dict:
    catalogue = json.loads(Path("assets/maniskill/manifest.json").read_text())
    entries = {
        f"{row['dataset']}:{row['object_id']}": row for row in catalogue["objects"]
    }
    tasks = {}
    successful_union = set()
    for task, root in TASK_ROOTS.items():
        success_ids, failed_ids = set(), set()
        for path in root.rglob("manifest.json"):
            try:
                row = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            object_id = str(row.get("object_id", ""))
            if not object_id:
                continue
            (success_ids if row.get("success") else failed_ids).add(object_id)
        catalogue_success = sorted(object_id for object_id in success_ids if object_id in entries)
        successful_union.update(catalogue_success)
        tasks[task] = {
            "successful_unique_object_ids": len(success_ids),
            "failed_unique_object_ids": len(failed_ids),
            "successful_catalogue_objects": len(catalogue_success),
            "procedural_or_unresolved_successes": sorted(success_ids - set(catalogue_success)),
        }
    hashed = []
    for object_id in sorted(successful_union):
        entry = entries[object_id]
        asset_path = Path(entry["project_path"])
        hashed.append(
            {
                "object_id": object_id,
                "asset_path": str(asset_path),
                "asset_tree_sha256": _tree_hash(asset_path),
            }
        )
    return {
        "catalogue_objects": int(catalogue["actual_count_total"]),
        "catalogue_by_dataset": catalogue["actual_count_by_dataset"],
        "tasks": tasks,
        "unique_catalogue_objects_with_at_least_one_historical_success": len(successful_union),
        "meets_overall_100_object_identity_requirement": len(successful_union) >= 100,
        "asset_hashes": hashed,
        "nut_assembly_counting_rule": "Procedural bolt/socket parameter combinations are reported separately and are not counted as distinct catalogue objects.",
    }


def _contact_sheet(clips, matrix_root: Path, resolution, output: Path):
    chosen = [row for row in clips if row["resolution_wh"] == list(resolution)]
    tiles = []
    for row in chosen:
        preview = matrix_root / "clips" / Path(row["source_manifest"]).name
        _ = preview
        job_dirs = list((matrix_root / "clips").glob(f"{row['task']}_*_{resolution[0]}x{resolution[1]}"))
        match = next(
            (
                item
                for item in job_dirs
                if (item / "manifest.json").is_file()
                and json.loads((item / "manifest.json").read_text())["source_manifest"]
                == row["source_manifest"]
            ),
            None,
        )
        if match is None:
            continue
        image_path = match / f"preview_{row['frames'] // 2:04d}.png"
        image = Image.open(image_path).convert("RGB")
        image.thumbnail((320, 180))
        tile = Image.new("RGB", (330, 215), "white")
        tile.paste(image, ((330 - image.width) // 2, 0))
        ImageDraw.Draw(tile).text(
            (5, 184),
            f"{row['task']} {'success' if row['success_label'] else 'failure'}",
            fill="black",
        )
        tiles.append(tile)
    columns = 5
    rows = (len(tiles) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * 330, rows * 215), (230, 230, 230))
    for index, tile in enumerate(tiles):
        sheet.paste(tile, ((index % columns) * 330, (index // columns) * 215))
    sheet.save(output, quality=90)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--scaling-one", type=Path, required=True)
    parser.add_argument("--scaling-four", type=Path, required=True)
    parser.add_argument("--f-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    clips = _load_clip_manifests(args.matrix)
    matrix_run = json.loads((args.matrix / "matrix_run.json").read_text())
    one = json.loads((args.scaling_one / "matrix_run.json").read_text())
    four = json.loads((args.scaling_four / "matrix_run.json").read_text())

    stat = args.f_root.stat()
    _ = stat
    filesystem = __import__("os").statvfs(args.f_root)
    total_bytes = filesystem.f_blocks * filesystem.f_frsize
    available_bytes = filesystem.f_bavail * filesystem.f_frsize
    used_bytes = total_bytes - available_bytes
    safe_budget = available_bytes - int(0.20 * total_bytes)
    disk = {
        "mount": str(args.f_root),
        "source": "F:",
        "filesystem": "DrvFs/9p backed by Windows NTFS",
        "windows_health": "Healthy",
        "total_bytes": total_bytes,
        "total_TB": total_bytes / 1e12,
        "total_TiB": total_bytes / 2**40,
        "used_bytes_including_windows_reservations": used_bytes,
        "available_bytes": available_bytes,
        "available_TB": available_bytes / 1e12,
        "available_TiB": available_bytes / 2**40,
        "safe_incremental_budget_bytes": safe_budget,
        "disk_benchmark": {
            "bytes": 536_870_912,
            "write_wall_seconds": 4.19,
            "read_wall_seconds": 1.26,
            "write_MB_per_second": 536_870_912 / 4.19 / 1e6,
            "read_MB_per_second": 536_870_912 / 1.26 / 1e6,
            "temporary_file_removed_after_hash_verification": True,
        },
    }

    resolution_stats = {}
    for resolution in ((1280, 720), (1920, 1080)):
        rows = [row for row in clips if row["resolution_wh"] == list(resolution)]
        video_rates = [row["storage"]["video_bytes_per_physical_second"] for row in rows]
        render = [row["timing"]["render_mean_ms"] for row in rows]
        wall = [row["timing"]["wall_seconds"] for row in rows]
        resolution_stats[f"{resolution[0]}x{resolution[1]}"] = {
            "clips": len(rows),
            "physical_seconds": sum(row["physical_seconds"] for row in rows),
            "video_bytes_per_physical_second": _percentiles(video_rates),
            "render_mean_ms_per_frame": _percentiles(render),
            "clip_wall_seconds": _percentiles(wall),
            "software_decode_passes": sum(
                row["integrity"]["video"]["software_decode_complete"] for row in rows
            ),
        }

    non_rgb_bytes = 3_600_000 * 20 * 3_111
    budgets = {}
    for name, row in resolution_stats.items():
        rgb_mean = row["video_bytes_per_physical_second"]["mean"] * 3_600_000
        rgb_p95 = row["video_bytes_per_physical_second"]["p95"] * 3_600_000
        persistent = int((rgb_p95 + non_rgb_bytes) * 1.15)
        peak = int(persistent * 1.20)
        budgets[name] = {
            "rgb_mean_1000h_bytes": int(rgb_mean),
            "rgb_conservative_p95_1000h_bytes": int(rgb_p95),
            "state_action_tactile_object_time_raw_1000h_bytes": non_rgb_bytes,
            "persistent_with_15_percent_overhead_bytes": persistent,
            "peak_with_20_percent_temporary_bytes": peak,
            "fits_f_drive_safe_incremental_budget": peak <= safe_budget,
            "remaining_safe_budget_at_peak_bytes": safe_budget - peak,
        }
    storage_budget = {
        "disk": disk,
        "codec": {
            "codec": "libaom-av1",
            "crf": 35,
            "cpu_used": 8,
            "pixel_format": "yuv420p",
            "fps": 20,
            "measurement_warning": "Two-second clips include container and keyframe overhead; mean and cross-clip P95 are both reported. Full-episode bitrate remains to be measured.",
        },
        "resolution_measurements": resolution_stats,
        "budgets": budgets,
    }

    def scaling_payload(run):
        physical = len(run["jobs"]) * run["max_frames"] * 0.05
        return {
            "workers": run["workers"],
            "jobs": len(run["jobs"]),
            "physical_seconds": physical,
            "wall_seconds": run["wall_seconds"],
            "effective_physics_seconds_per_wall_second": physical / run["wall_seconds"],
            "projected_wall_days_for_1000h": 3_600_000 / (physical / run["wall_seconds"]) / 86400,
            "passes": run["passed"],
            "failures": run["failed"],
        }

    one_row, four_row = scaling_payload(one), scaling_payload(four)
    parallel_scaling = {
        "identical_workload": "Five tasks, one success and one failure clip each, 40 frames, native 1280x720 AV1",
        "single_worker": one_row,
        "four_workers": four_row,
        "aggregate_speedup": four_row["effective_physics_seconds_per_wall_second"]
        / one_row["effective_physics_seconds_per_wall_second"],
        "parallel_efficiency": four_row["effective_physics_seconds_per_wall_second"]
        / (4 * one_row["effective_physics_seconds_per_wall_second"]),
        "conclusion": "Four concurrent CPU AV1 encoders are slower than one worker on this host.",
    }

    task_runtime = {}
    for task in TASK_ROOTS:
        task_rows = [row for row in clips if row["task"] == task]
        physical = sum(row["physical_seconds"] for row in task_rows)
        wall = sum(row["timing"]["wall_seconds"] for row in task_rows)
        ratio = physical / wall
        task_runtime[task] = {
            "benchmark_physical_seconds": physical,
            "sum_isolated_clip_wall_seconds": wall,
            "effective_ratio": ratio,
            "projected_wall_days_for_1000h_if_task_only": 3_600_000 / ratio / 86400,
            "scope": "state-restore native render + AV1 + write + decode; excludes policy generation and retries",
        }
    runtime_budget = {
        "matrix": {
            "workers": 1,
            "clips": len(clips),
            "physical_seconds": sum(row["physical_seconds"] for row in clips),
            "wall_seconds": matrix_run["wall_seconds"],
            "effective_ratio": sum(row["physical_seconds"] for row in clips)
            / matrix_run["wall_seconds"],
        },
        "task_breakdown": task_runtime,
        "parallel_scaling": parallel_scaling,
        "production_schedule_status": "NOT_YET_RELIABLE",
        "reason": "Benchmark uses short state-restored clips and excludes online policy/solver generation, retry distribution and full-episode encoding amortization.",
    }

    tactile_by_task = {}
    for task in TASK_ROOTS:
        rows = [row for row in clips if row["task"] == task]
        tactile_by_task[task] = {
            "clips": len(rows),
            "with_real_712d_source_tactile": sum(
                row["modalities"]["tactile"].get("shape", [0, 0])[-1:] == [712] for row in rows
            ),
            "missing_or_empty": sum("status" in row["modalities"]["tactile"] for row in rows),
        }
    schema_audit = {
        "frozen_candidate_contract": {
            "physics_hz": 1000,
            "control_state_action_tactile_rgb_hz": 20,
            "state": "float32[39], measured actuator position/velocity/last command",
            "action": "float32[13], arm7 + hand6 position command",
            "tactile": "float32[712] only when truly recorded",
            "object_state": "float32[7], position xyz + quaternion wxyz",
            "action_time_semantics": "command associated with the restored pre-action/source frame; production exporter must preserve this causality",
        },
        "smoke_tactile_completeness": tactile_by_task,
        "blocking_findings": [
            "Selected formal Lift Top100 qpos episodes do not contain tactile; other historical P10/P18 Lift trajectories do, so the Lift archive has a mixed contract.",
            "PickPlace source episodes do not contain tactile.",
            "Stack source episodes store tactile with trailing dimension zero.",
            "Some Lift Top100 best artifacts use an RL array schema without qpos and cannot use the common state-restoration exporter.",
            "The existing production LeRobot entry remains Lift-specific; P29 tool is an audit replay adapter, not a production collector.",
        ],
    }

    integrity = {
        "resolution_matrix": {
            "planned_jobs": len(matrix_run["jobs"]),
            "passed": matrix_run["passed"],
            "failed": matrix_run["failed"],
            "all_video_software_decodes_complete": all(
                row["integrity"]["video"]["software_decode_complete"] for row in clips
            ),
            "all_finite": all(row["integrity"]["finite"] for row in clips),
            "all_timestamps_monotonic": all(
                row["integrity"]["timestamp_strictly_increasing"]
                and row["integrity"]["sim_time_strictly_increasing"]
                for row in clips
            ),
            "success_clips": sum(row["success_label"] for row in clips),
            "failure_clips": sum(not row["success_label"] for row in clips),
        },
        "source_hashes_recorded": True,
        "content_hashes_recorded": True,
        "resume_and_interruption_tested": False,
        "global_dedup_index_tested": False,
        "disk_watermark_stop_tested": False,
    }

    sampling = {
        "fixed_frequencies": {
            "physics_hz": 1000,
            "control_hz": 20,
            "state_hz": 20,
            "action_hz": 20,
            "tactile_hz": 20,
            "rgb_hz": 20,
        },
        "comparison": budgets,
        "selection": "1920x1080 is the highest tested native resolution and fits F-drive capacity, but final production selection is blocked by incomplete five-task tactile/export contract and unreliable multi-worker throughput.",
    }

    object_coverage = _object_coverage()
    summary = {
        "status": "NOT_ADMITTED_FOR_1000H_PRODUCTION",
        "f_drive_mounted": True,
        "f_drive": disk,
        "resolution_matrix": integrity["resolution_matrix"],
        "recommended_resolution_if_other_blockers_are_fixed": "1920x1080 native AV1",
        "storage_budgets": budgets,
        "single_worker_effective_ratio": one_row["effective_physics_seconds_per_wall_second"],
        "four_worker_effective_ratio": four_row["effective_physics_seconds_per_wall_second"],
        "blocking_items": schema_audit["blocking_findings"]
        + [
            "Four-worker AV1 throughput is slower than one worker on the audited host.",
            "Smoke clips do not measure online trajectory generation, retries, resume or full-episode bitrate.",
        ],
    }

    _write(args.output / "summary.json", summary)
    _write(args.output / "schema_audit.json", schema_audit)
    _write(args.output / "object_coverage.json", object_coverage)
    _write(args.output / "storage_budget.json", storage_budget)
    _write(args.output / "runtime_budget.json", runtime_budget)
    _write(args.output / "sampling_rate_comparison.json", sampling)
    _write(args.output / "parallel_scaling.json", parallel_scaling)
    _write(args.output / "integrity.json", integrity)
    _write(
        args.output / "run_commands.json",
        {
            "resolution_matrix": matrix_run,
            "scaling_one_worker": one,
            "scaling_four_workers": four,
            "test_data_root": str(args.f_root),
        },
    )
    _contact_sheet(clips, args.matrix, (1280, 720), args.output / "preview_720p.jpg")
    _contact_sheet(clips, args.matrix, (1920, 1080), args.output / "preview_1080p.jpg")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
