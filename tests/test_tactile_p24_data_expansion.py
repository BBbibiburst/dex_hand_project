import numpy as np

from apps.build_tactile_p24_dataset import split_real, split_sim
from apps.prepare_tactile_p24_experiments import group_subset


def test_p24_group_splits_are_disjoint_and_version_aware():
    sessions = [f"s{i}" for i in range(12)]
    versions = {name: "a" if i < 6 else "b" for i, name in enumerate(sessions)}
    split = split_real(sessions, versions, {"s0", "s6"})
    assert set(split) == set(sessions)
    assert {split[name] for name in sessions[:6]} >= {"train", "validation", "test"}
    assert {split[name] for name in sessions[6:]} >= {"train", "validation", "test"}
    sim = split_sim([f"g{i}" for i in range(20)])
    assert set(sim.values()) == {"train", "validation", "test"}


def test_group_fraction_never_removes_validation_or_test_groups():
    data = {}
    for domain in ("real", "sim"):
        values = np.arange(6 * 8, dtype=np.float32).reshape(6, 1, 8)
        data[domain] = values
        data[f"{domain}_split"] = np.array(
            ["train", "train", "train", "train", "validation", "test"]
        )
        data[f"{domain}_group"] = np.array(["a", "a", "b", "b", "v", "t"])
        data[f"{domain}_stage"] = np.array(["CLOSE"] * 6)
    subset = group_subset(data, 0.5)
    for domain in ("real", "sim"):
        assert set(subset[f"{domain}_group"][subset[f"{domain}_split"] != "train"]) == {
            "v",
            "t",
        }
        assert len(set(subset[f"{domain}_group"][subset[f"{domain}_split"] == "train"])) == 1
