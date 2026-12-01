"""Build expanded full-712D Real/Sim datasets for P24."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from apps.run_tactile_domain_baseline import _config_version
from apps.run_tactile_raw_domain_audit import STAGE_CODES, STAGES, _real_stage_frames
from apps.train_tactile_712d_gan import atomic_json, real_to_sim_order, sha256, windows


def stable_order(values):
    return sorted(values, key=lambda value: hashlib.sha256(value.encode()).hexdigest())


def split_real(sessions, versions, historical):
    by_version = defaultdict(list)
    for session in sessions:
        by_version[versions[session]].append(session)
    result = {}
    for version, names in sorted(by_version.items()):
        new = stable_order([name for name in names if name not in historical])
        old = stable_order([name for name in names if name in historical])
        test_count = max(2, round(len(names) * 0.15))
        validation_count = max(2, round(len(names) * 0.15))
        test = new[:test_count]
        remaining_new = new[test_count:]
        validation = remaining_new[:validation_count]
        if len(validation) < validation_count:
            validation += old[: validation_count - len(validation)]
        for name in names:
            result[name] = (
                "test" if name in test else "validation" if name in validation else "train"
            )
    return result


def initial_state_group(path: Path, payload) -> str:
    parts = [np.asarray(payload["qpos"])[0], np.asarray(payload["object_position"])[0]]
    value = np.concatenate(parts).round(5).astype(np.float32).tobytes()
    return "g_" + hashlib.sha256(value).hexdigest()[:12]


def split_sim(groups):
    ordered = stable_order(sorted(groups))
    test_count = max(2, round(len(ordered) * 0.15))
    validation_count = max(2, round(len(ordered) * 0.15))
    result = {}
    for index, group in enumerate(ordered):
        result[group] = (
            "test"
            if index < test_count
            else "validation"
            if index < test_count + validation_count
            else "train"
        )
    return result


def build_real(real_root, old_split, window, max_windows):
    sessions, versions, excluded = {}, {}, Counter()
    for session in sorted(path for path in real_root.iterdir() if path.is_dir()):
        trials = []
        for trial in sorted(session.glob("trial_*")):
            required = (
                trial / "samples.jsonl",
                trial / "tactile_processed.npz",
                trial / "tactile_raw_split.npz",
            )
            if all(path.is_file() for path in required):
                trials.append(trial)
            else:
                excluded["missing_required_trial_asset"] += 1
        if trials:
            sessions[session.name] = trials
            versions[session.name] = _config_version(session)
        else:
            excluded["session_without_complete_trial"] += 1
    split = split_real(list(sessions), versions, set(old_split["real_sessions"]))
    values, splits, groups, stages, units = [], [], [], [], []
    stage_trials, stage_windows = Counter(), Counter()
    for session_name, trials in sessions.items():
        for trial in trials:
            for stage in STAGES:
                frames, _ = _real_stage_frames(trial, stage, "processed")
                if frames is None or len(frames) < window:
                    excluded[f"real_{stage.lower()}_insufficient_or_unsynced"] += 1
                    continue
                stage_trials[stage] += 1
                frames = real_to_sim_order(np.asarray(frames, dtype=np.float32))
                selected = windows(frames, window, window, max_windows)
                stage_windows[stage] += len(selected)
                for index, item in enumerate(selected):
                    values.append(item)
                    splits.append(split[session_name])
                    groups.append(session_name)
                    stages.append(stage)
                    units.append(f"{session_name}/{trial.name}/{stage}/{index}")
    return {
        "values": np.asarray(values, dtype=np.float32),
        "split": np.asarray(splits),
        "group": np.asarray(groups),
        "stage": np.asarray(stages),
        "unit": np.asarray(units),
        "versions": versions,
        "group_split": split,
        "stage_trials": dict(stage_trials),
        "stage_windows": dict(stage_windows),
        "excluded": dict(excluded),
        "trials": sum(len(item) for item in sessions.values()),
    }


def build_sim(outputs_root, window, max_windows):
    candidates = sorted(outputs_root.glob("dp_*/**/episode.npz"))
    rows, excluded, group_sources = [], Counter(), defaultdict(list)
    for path in candidates:
        try:
            with np.load(path) as payload:
                if not {"tactile", "stage", "qpos", "object_position"}.issubset(payload.files):
                    excluded["missing_tactile_stage_or_state"] += 1
                    continue
                tactile = np.asarray(payload["tactile"], dtype=np.float32)
                stage_codes = np.asarray(payload["stage"])
                if tactile.ndim != 2 or tactile.shape[1] != 712 or not np.isfinite(tactile).all():
                    excluded["invalid_tactile_shape_or_values"] += 1
                    continue
                group = initial_state_group(path, payload)
                group_sources[group].append(str(path))
                rows.append((path, group, tactile, stage_codes))
        except Exception:
            excluded["npz_load_error"] += 1
    split = split_sim(group_sources)
    values, splits, groups, stages, units = [], [], [], [], []
    stage_episodes, stage_windows = Counter(), Counter()
    for path, group, tactile, stage_codes in rows:
        for stage in STAGES:
            frames = tactile[stage_codes == STAGE_CODES[stage]]
            if len(frames) < window:
                excluded[f"sim_{stage.lower()}_insufficient"] += 1
                continue
            stage_episodes[stage] += 1
            selected = windows(frames, window, window, max_windows)
            stage_windows[stage] += len(selected)
            for index, item in enumerate(selected):
                values.append(item)
                splits.append(split[group])
                groups.append(group)
                stages.append(stage)
                units.append(f"{path}/{stage}/{index}")
    return {
        "values": np.asarray(values, dtype=np.float32),
        "split": np.asarray(splits),
        "group": np.asarray(groups),
        "stage": np.asarray(stages),
        "unit": np.asarray(units),
        "group_split": split,
        "group_sources": dict(group_sources),
        "stage_episodes": dict(stage_episodes),
        "stage_windows": dict(stage_windows),
        "excluded": dict(excluded),
        "episodes": len(rows),
    }


def write_dataset(path, real, sim):
    np.savez_compressed(
        path,
        real=real["values"],
        sim=sim["values"],
        real_split=real["split"],
        sim_split=sim["split"],
        real_group=real["group"],
        sim_group=sim["group"],
        real_stage=real["stage"],
        sim_stage=sim["stage"],
        real_unit=real["unit"],
        sim_unit=sim["unit"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--real-root", type=Path, default=Path("outputs/realdata"))
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--old-split",
        type=Path,
        default=Path("outputs/tactile_p18_2_2026-10-25/diagnostic_baseline/split_manifest.json"),
    )
    parser.add_argument("--window", type=int, default=4)
    parser.add_argument("--max-windows-per-stage-trial", type=int, default=3)
    parser.add_argument("--max-windows-per-stage-episode", type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    old_split = json.loads(args.old_split.read_text(encoding="utf-8"))
    real = build_real(args.real_root, old_split, args.window, args.max_windows_per_stage_trial)
    sim = build_sim(args.outputs_root, args.window, args.max_windows_per_stage_episode)
    dataset = args.output / "dataset_712d_expanded.npz"
    write_dataset(dataset, real, sim)
    split_manifest = {
        "real_sessions": real["group_split"],
        "sim_groups": sim["group_split"],
        "real_config_versions": real["versions"],
        "sim_group_sources": sim["group_sources"],
    }
    atomic_json(args.output / "split_manifest.json", split_manifest)
    inventory = {
        "real": {
            "sessions": len(real["group_split"]),
            "trials": real["trials"],
            "windows": len(real["values"]),
            "shape": list(real["values"].shape),
            "groups_by_split": dict(Counter(real["group_split"].values())),
            "stage_trials": real["stage_trials"],
            "stage_windows": real["stage_windows"],
            "excluded": real["excluded"],
            "config_versions": dict(Counter(real["versions"].values())),
        },
        "sim": {
            "episodes": sim["episodes"],
            "independent_state_groups": len(sim["group_split"]),
            "windows": len(sim["values"]),
            "shape": list(sim["values"].shape),
            "groups_by_split": dict(Counter(sim["group_split"].values())),
            "stage_episodes": sim["stage_episodes"],
            "stage_windows": sim["stage_windows"],
            "excluded": sim["excluded"],
        },
        "dataset_sha256": sha256(dataset),
        "split_sha256": sha256(args.output / "split_manifest.json"),
    }
    atomic_json(args.output / "dataset_inventory.json", inventory)
    print(json.dumps(inventory, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
