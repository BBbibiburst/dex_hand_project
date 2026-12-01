import numpy as np

from apps.run_tactile_p28_feasibility import (
    balanced_indices,
    fold_map,
    stage_sample,
    trajectory_source,
)


def test_p28_source_and_group_folds_are_deterministic():
    assert trajectory_source("a/episode.npz/CLOSE/2", "CLOSE") == "a/episode.npz"
    groups = np.asarray(["g0", "g1", "g2", "g0"])
    assert fold_map(groups, 4) == fold_map(groups, 4)
    assert len(fold_map(groups, 4)) == 3


def test_p28_balanced_selection_and_session_sampling():
    groups = np.asarray(["a"] * 6 + ["b"] * 6)
    stages = np.asarray(["CLOSE", "CLOSE", "HOLD", "HOLD", "LIFT", "LIFT"] * 2)
    selected = balanced_indices(groups, stages, {"a", "b"}, 1, 100)
    assert len(selected) == 6
    values = np.arange(12 * 4 * 712, dtype=np.float32).reshape(12, 4, 712)
    sampled = stage_sample(
        values, groups, stages, {"a", "b"}, np.asarray(["CLOSE", "HOLD", "LIFT"]),
        np.random.default_rng(0), True,
    )
    assert sampled.shape == (3, 4, 712)
