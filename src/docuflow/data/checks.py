"""Automated data integrity and anti-leakage checks."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import pandas as pd

from docuflow.data.preprocessing import load_grayscale_image
from docuflow.utils.config import load_yaml


def validate_splits(
    split_dfs: dict[str, pd.DataFrame],
    expected_classes: list[str],
    golden_min_per_class: int,
    raw_dir: Path | None = None,
    verify_images: bool = False,
    max_holdout_group_size: int | None = None,
) -> list[str]:
    """Return a list of validation error messages (empty list means all checks passed)."""
    errors: list[str] = []
    expected_set = set(expected_classes)
    required_splits = ("golden", "train", "val", "test")

    for name in required_splits:
        if name not in split_dfs:
            errors.append(f"Missing required split: {name}")
            continue
        df = split_dfs[name]
        if df.empty:
            errors.append(f"Split {name!r} is empty.")
            continue
        labels = set(df["label"].astype(str))
        unknown = sorted(labels - expected_set)
        missing = sorted(expected_set - labels)
        if unknown:
            errors.append(f"Split {name!r} contains unknown labels: {unknown}")
        if missing:
            errors.append(f"Split {name!r} is missing expected labels: {missing}")

        if df["sample_id"].duplicated().any():
            n_dup = int(df["sample_id"].duplicated().sum())
            errors.append(f"Split {name!r} contains {n_dup} duplicate sample_ids.")

    if "golden" in split_dfs and not split_dfs["golden"].empty:
        counts = split_dfs["golden"]["label"].astype(str).value_counts()
        for cls in expected_classes:
            cnt = int(counts.get(cls, 0))
            if cnt < golden_min_per_class:
                errors.append(
                    f"Golden class {cls!r} has {cnt} samples (< required {golden_min_per_class})."
                )

    present = [name for name in required_splits if name in split_dfs]
    for a, b in combinations(present, 2):
        ids_a = set(split_dfs[a]["sample_id"].astype(str))
        ids_b = set(split_dfs[b]["sample_id"].astype(str))
        id_overlap = ids_a & ids_b
        if id_overlap:
            errors.append(f"sample_id leakage between {a!r} and {b!r}: {len(id_overlap)} items.")

        sha_a = set(split_dfs[a]["sha256"].astype(str))
        sha_b = set(split_dfs[b]["sha256"].astype(str))
        sha_overlap = sha_a & sha_b
        if sha_overlap:
            errors.append(f"SHA-256 leakage between {a!r} and {b!r}: {len(sha_overlap)} hashes.")

        if "group_id" in split_dfs[a].columns and "group_id" in split_dfs[b].columns:
            grp_a = set(split_dfs[a]["group_id"].astype(str))
            grp_b = set(split_dfs[b]["group_id"].astype(str))
            grp_overlap = grp_a & grp_b
            if grp_overlap:
                errors.append(
                    f"group_id leakage between {a!r} and {b!r}: {len(grp_overlap)} groups."
                )

    if max_holdout_group_size is not None:
        for holdout_name in ("golden", "val", "test"):
            if holdout_name not in split_dfs:
                continue
            df_h = split_dfs[holdout_name]
            if "group_id" not in df_h.columns or df_h.empty:
                continue
            grp_sizes = df_h["group_id"].astype(str).value_counts()
            too_big = grp_sizes[grp_sizes > max_holdout_group_size]
            if not too_big.empty:
                errors.append(
                    f"Split {holdout_name!r} contains {len(too_big)} group(s) larger than "
                    f"max_holdout_group_size={max_holdout_group_size}: "
                    f"max={int(too_big.max())}."
                )

    if verify_images and raw_dir is not None:
        for name in present:
            for rel_path in split_dfs[name]["rel_path"].astype(str):
                path = raw_dir / rel_path
                if not path.exists():
                    errors.append(f"Missing image file for split {name!r}: {rel_path}")
                    continue
                try:
                    img = load_grayscale_image(path)
                    if img.width <= 0 or img.height <= 0:
                        errors.append(f"Zero-sized image in split {name!r}: {rel_path}")
                except Exception as exc:  # noqa: BLE001 — report unreadable image cleanly
                    errors.append(
                        f"Unreadable image in split {name!r}: {rel_path} ({type(exc).__name__})"
                    )

    return errors


def run_checks(
    data_config_path: str | Path,
    gate_config_path: str | Path = "configs/gate.yaml",
    verify_images: bool = False,
) -> None:
    """Load split manifests from config and fail loudly on any validation error."""
    data_cfg = load_yaml(data_config_path)
    gate_cfg = load_yaml(gate_config_path)
    paths = data_cfg["paths"]

    split_paths = {
        "golden": Path(paths["golden_manifest"]),
        "train": Path(paths["train_manifest"]),
        "val": Path(paths["val_manifest"]),
        "test": Path(paths["test_manifest"]),
    }
    split_dfs = {name: pd.read_csv(path) for name, path in split_paths.items() if path.exists()}

    max_holdout_raw = data_cfg.get("splits", {}).get("max_holdout_group_size")
    errors = validate_splits(
        split_dfs=split_dfs,
        expected_classes=list(data_cfg["dataset"]["classes"]),
        golden_min_per_class=int(gate_cfg["golden_set"]["min_per_class"]),
        raw_dir=Path(paths["raw_dir"]),
        verify_images=verify_images,
        max_holdout_group_size=int(max_holdout_raw) if max_holdout_raw is not None else None,
    )
    if errors:
        msg = "\n".join(f"- {err}" for err in errors)
        raise SystemExit(f"Data checks FAILED:\n{msg}")

    summary = ", ".join(f"{name}={len(df)}" for name, df in split_dfs.items())
    print(f"Data checks PASSED: {summary}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate split manifests and check leakage.")
    parser.add_argument("--config", default="configs/data.yaml", help="Path to data YAML config.")
    parser.add_argument(
        "--gate-config", default="configs/gate.yaml", help="Path to gate YAML config."
    )
    parser.add_argument(
        "--verify-images",
        action="store_true",
        help="Open every image listed in manifests to confirm readability.",
    )
    args = parser.parse_args()
    run_checks(args.config, gate_config_path=args.gate_config, verify_images=args.verify_images)


if __name__ == "__main__":
    main()
