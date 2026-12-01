"""Benchmark available 1080p encoders against one identical raw RGB episode."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import time

import psutil

from apps.run_p29_hd_replay_smoke import _ffmpeg_executable, _sha256, _video_contract
from apps.run_p30_full_episode import ENCODERS, ResourceMonitor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--encoders", nargs="+", choices=sorted(ENCODERS), default=sorted(ENCODERS))
    return parser


def _input_args(raw: Path, width: int, height: int, fps: int) -> list[str]:
    return [
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s:v", f"{width}x{height}",
        "-r", str(fps), "-i", str(raw),
    ]


def _parse_metric(text: str, pattern: str) -> float | None:
    match = re.search(pattern, text)
    return float(match.group(1)) if match else None


def run(args: argparse.Namespace) -> dict:
    expected = args.frames * args.width * args.height * 3
    actual = args.raw.stat().st_size
    if expected != actual:
        raise ValueError(f"Raw size mismatch: expected {expected}, got {actual}.")
    args.output.mkdir(parents=True, exist_ok=False)
    ffmpeg = _ffmpeg_executable()
    results = []
    for encoder in args.encoders:
        video = args.output / f"{encoder}.mp4"
        log = args.output / f"{encoder}.encode.stderr.log"
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error",
            *_input_args(args.raw, args.width, args.height, args.fps),
            "-an", *ENCODERS[encoder], "-pix_fmt", "yuv420p", "-y", str(video),
        ]
        monitor = ResourceMonitor()
        monitor.start()
        started = time.perf_counter()
        completed = subprocess.run(command, capture_output=True, check=False)
        wall = time.perf_counter() - started
        resources = monitor.stop()
        log.write_bytes(completed.stderr)
        if completed.returncode != 0:
            results.append({"encoder": encoder, "return_code": completed.returncode, "command": command})
            continue

        validation = _video_contract(video)
        metric_command = [
            ffmpeg, "-hide_banner", "-i", str(video),
            *_input_args(args.raw, args.width, args.height, args.fps),
            "-lavfi", "[0:v]setpts=PTS-STARTPTS,split=2[decs][decp];"
            "[1:v]setpts=PTS-STARTPTS,split=2[refs][refp];"
            "[decs][refs]ssim=stats_file=-;[decp][refp]psnr=stats_file=-",
            "-frames:v", str(args.frames), "-f", "null", "-",
        ]
        metrics = subprocess.run(metric_command, capture_output=True, text=True, check=False)
        metric_log = metrics.stderr
        (args.output / f"{encoder}.metrics.stderr.log").write_text(metric_log, encoding="utf-8")
        results.append(
            {
                "encoder": encoder,
                "return_code": completed.returncode,
                "command": command,
                "encode_wall_seconds": wall,
                "frames_per_second": args.frames / wall,
                "realtime_factor": args.frames / args.fps / wall,
                "video_bytes": video.stat().st_size,
                "bytes_per_frame": video.stat().st_size / args.frames,
                "video_sha256": _sha256(video),
                "decode": validation,
                "metrics_return_code": metrics.returncode,
                "psnr_average_db": _parse_metric(metric_log, r"PSNR.*average:([0-9.]+)"),
                "ssim_all": _parse_metric(metric_log, r"SSIM.*All:([0-9.]+)"),
                "resources": resources,
            }
        )
    payload = {
        "schema_version": "p30-encoder-comparison-v1",
        "raw": str(args.raw.resolve()),
        "raw_sha256": _sha256(args.raw),
        "frames": args.frames,
        "width": args.width,
        "height": args.height,
        "fps": args.fps,
        "results": results,
        "system_cpu_count_logical": psutil.cpu_count(logical=True),
        "system_cpu_count_physical": psutil.cpu_count(logical=False),
    }
    (args.output / "encoder_comparison.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload))
    return payload


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
