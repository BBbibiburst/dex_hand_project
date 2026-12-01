from pathlib import Path

from apps.run_p30_full_episode import ENCODERS, _encode_command
from apps.benchmark_p30_encoders import _parse_metric
from apps.check_p30_f_drive import check as check_drive
from apps.run_p30_episode_matrix import _write_json_atomic, build_parser as build_matrix_parser


def test_encoder_commands_are_native_1080p_and_bounded_quality():
    for encoder in ENCODERS:
        command = _encode_command(Path("video.mp4"), 1920, 1080, 20, encoder)
        assert "1920x1080" in command
        assert encoder in command
        assert "yuv420p" in command


def test_available_candidates_do_not_claim_unavailable_hardware():
    assert set(ENCODERS) == {"libaom-av1", "libx264", "libx265"}


def test_quality_metric_parser():
    assert _parse_metric("[Parsed_psnr] PSNR y:40 average:39.25 min:38", r"PSNR.*average:([0-9.]+)") == 39.25
    assert _parse_metric("[Parsed_ssim] SSIM Y:0.99 All:0.987 (19)", r"SSIM.*All:([0-9.]+)") == 0.987


def test_matrix_contract_requires_explicit_bounded_configuration():
    args = build_matrix_parser().parse_args(
        ["--selection", "selection.json", "--output", "out", "--workers", "2",
         "--encoder", "libx265", "--mode", "async"]
    )
    assert args.workers == 2
    assert args.timeout_seconds == 1800


def test_matrix_progress_is_atomically_replaced(tmp_path):
    target = tmp_path / "progress.json"
    _write_json_atomic(target, {"completed": 1})
    _write_json_atomic(target, {"completed": 2})
    assert target.read_text(encoding="utf-8") == '{\n  "completed": 2\n}\n'
    assert not target.with_suffix(".json.tmp").exists()


def test_drive_preflight_rejects_small_fallback(tmp_path):
    result = check_drive(tmp_path)
    assert result["expected_capacity_class"] is False
    assert result["ready"] is False
