"""Prepare the frozen P26 validation dataset and duplicate provenance audit."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(window: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(window).tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.source) as payload:
        data = {key: np.asarray(payload[key]) for key in payload.files}
    audit = {"source": str(args.source), "domains": {}}
    for domain in ("real", "sim"):
        values = data[domain]
        split = data[f"{domain}_split"].astype(str)
        groups = data[f"{domain}_group"].astype(str)
        hashes = np.asarray([digest(window) for window in values])
        train_hashes = set(hashes[split == "train"])
        overlap = (split != "train") & np.isin(hashes, list(train_hashes))
        all_zero = np.max(np.abs(values), axis=(1, 2)) == 0
        remove = overlap & ~all_zero
        keep = ~remove
        group_sets = {name: set(groups[split == name]) for name in ("train", "validation", "test")}
        audit["domains"][domain] = {
            "windows_before": len(values),
            "windows_after": int(keep.sum()),
            "cross_split_equal_to_train": int(overlap.sum()),
            "natural_all_zero_retained": int(np.sum(overlap & all_zero)),
            "nonzero_source_duplicates_removed": int(remove.sum()),
            "group_overlap": {
                "train_validation": len(group_sets["train"] & group_sets["validation"]),
                "train_test": len(group_sets["train"] & group_sets["test"]),
                "validation_test": len(group_sets["validation"] & group_sets["test"]),
            },
        }
        for key, value in list(data.items()):
            if key == domain or key.startswith(f"{domain}_"):
                data[key] = value[keep]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **data)
    audit_path = args.output.with_suffix(".audit.json")
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
