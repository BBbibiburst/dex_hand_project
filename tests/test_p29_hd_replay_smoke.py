from argparse import Namespace
from pathlib import Path

import numpy as np

from apps.run_p29_hd_replay_smoke import _clip_indices, _encode_command, _task_config
from apps.run_p29_resolution_matrix import _job_id


def test_clip_indices_are_contiguous_and_bounded():
    archive = {
        "qpos": np.zeros((100, 2)),
        "task_success": np.asarray([False] * 70 + [True] * 30),
    }
    indices = _clip_indices(archive, 20)
    assert len(indices) == 20
    assert np.all(np.diff(indices) == 1)
    assert indices[0] >= 0 and indices[-1] < 100


def test_missing_tactile_is_not_part_of_task_config():
    payload = {"object_id": "ycb:004_sugar_box", "metadata": {}}
    assert _task_config(payload, "pick_place")["object_id"] == "ycb:004_sugar_box"


def test_av1_command_preserves_native_resolution():
    args = Namespace(width=1280, height=720)
    command = _encode_command("ffmpeg", Path("out.mp4"), args.width, args.height, 20)
    assert "libaom-av1" in command
    assert "1280x720" in command
    assert "yuv420p" in command


def test_matrix_job_id_records_task_label_and_native_resolution():
    row = {"task": "push", "success": False, "rank": 2, "manifest": "manifest.json"}
    job_id = _job_id(row, 1920, 1080)
    assert job_id.startswith("push_failure_02_")
    assert job_id.endswith("_1920x1080")
