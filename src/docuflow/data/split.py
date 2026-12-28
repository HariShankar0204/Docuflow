"""Golden-set carve-out, stratified train/val/test splitting, and golden freeze logic."""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit

from docuflow.data.constants import class_slug
from docuflow.data.preprocessing import load_grayscale_image
from docuflow.utils.config import file_sha256, load_yaml

DECISION_COLUMNS = ["sample_id", "action", "new_label", "reason"]

SPLIT_COLUMNS = [
    "sample_id",
    "rel_path",
    "label",
    "original_label",
    "sha256",
    "phash",
    "width",
    "height",
    "brightness_mean",
    "brightness_std",
    "blur_laplacian_var",
    "split",
]


def _ensure_template_csv(path: Path, columns: list[str]) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=columns).to_csv(path, index=False)


def _apply_exclusions_and_decisions(
    inventory_df: pd.DataFrame,
    classes: set[str],
    exclusions_path: Path,
    decisions_path: Path,
) -> pd.DataFrame:
    df = inventory_df.loc[~inventory_df["is_corrupt"].astype(bool)].copy()
    df["original_label"] = df["label"].astype(str)

    if exclusions_path.exists():
        excl_df = pd.read_csv(exclusions_path, dtype=str).fillna("")
        if not excl_df.empty:
            excluded_ids = set(excl_df["sample_id"].str.strip())
            df = df.loc[~df["sample_id"].astype(str).isin(excluded_ids)].copy()

    if decisions_path.exists():
        dec_df = pd.read_csv(decisions_path, dtype=str).fillna("")
        replace_ids: set[str] = set()
        for _, row in dec_df.iterrows():
            sid = row["sample_id"].strip()
            action = row["action"].strip().lower()
            new_label = row["new_label"].strip()
            if not sid:
                continue
            if action == "correct":
                if new_label not in classes:
                    raise ValueError(
                        f"Invalid new_label {new_label!r} for {sid}; "
                        f"expected one of {sorted(classes)}"
                    )
                mask = df["sample_id"].astype(str) == sid
                df.loc[mask, "label"] = new_label
            elif action == "replace":
                # Excluded from ALL splits so unclear or PII-flagged images never enter training.
                replace_ids.add(sid)
            else:
                raise ValueError(
                    f"Invalid action {action!r} for {sid}; expected 'correct' or 'replace'."
                )
        if replace_ids:
            df = df.loc[~df["sample_id"].astype(str).isin(replace_ids)].copy()

    return df.reset_index(drop=True)


def _deduplicate_exact_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one deterministic representative per exact SHA-256 hash to prevent split leakage."""
    ordered = df.sort_values("sample_id", kind="stable").reset_index(drop=True)
    dup_count = int(ordered.duplicated(subset=["sha256"]).sum())
    if dup_count > 0:
        print(
            f"Note: collapsing {dup_count} exact SHA-256 duplicate rows before splitting "
            "to guarantee zero exact-hash leakage across splits."
        )
        ordered = ordered.drop_duplicates(subset=["sha256"], keep="first").reset_index(drop=True)
    return ordered


def create_splits(
    clean_df: pd.DataFrame,
    golden_per_class: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    cap_per_class_after_clean: int | None = None,
) -> dict[str, pd.DataFrame]:
    """Carve out golden first, cap each class after cleaning, then split train/val/test."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if not math.isclose(total_ratio, 1.0, abs_tol=1e-6):
        raise ValueError(f"train+val+test ratios must sum to 1.0, got {total_ratio:.6f}")

    if cap_per_class_after_clean is not None and cap_per_class_after_clean < golden_per_class:
        raise ValueError(
            f"cap_per_class_after_clean ({cap_per_class_after_clean}) "
            f"must be >= golden_per_class ({golden_per_class})."
        )

    # 1. Golden carve-out FIRST (strictly disjoint from train/val/test).
    rng = np.random.default_rng(seed)
    golden_indices: list[int] = []
    for label, grp in clean_df.groupby("label", sort=True):
        if len(grp) < golden_per_class:
            raise ValueError(
                f"Class {label!r} has only {len(grp)} clean images; "
                f"need at least {golden_per_class} for golden set."
            )
        chosen = rng.choice(grp.index.to_numpy(), size=golden_per_class, replace=False)
        golden_indices.extend(chosen.tolist())

    golden_mask = clean_df.index.isin(golden_indices)
    golden_df = clean_df.loc[golden_mask].copy()
    golden_df["split"] = "golden"

    remainder = clean_df.loc[~golden_mask].copy()

    # 2. Optional per-class cap after cleaning & golden carve-out (same seed, deterministic order).
    if cap_per_class_after_clean is not None:
        max_rem_per_class = cap_per_class_after_clean - golden_per_class
        kept_indices: list[int] = []
        cap_rng = np.random.default_rng(seed)
        dropped_total = 0
        for _, grp in remainder.groupby("label", sort=True):
            idx_arr = np.sort(grp.index.to_numpy())
            if len(idx_arr) > max_rem_per_class:
                chosen = cap_rng.choice(idx_arr, size=max_rem_per_class, replace=False)
                kept_indices.extend(chosen.tolist())
                dropped_total += len(idx_arr) - max_rem_per_class
            else:
                kept_indices.extend(idx_arr.tolist())
        if dropped_total > 0:
            print(
                f"Capped classes at {cap_per_class_after_clean}/class total "
                f"(golden={golden_per_class} + up to {max_rem_per_class} remainder): "
                f"dropped {dropped_total} excess rows with seed={seed}."
            )
        remainder = remainder.loc[remainder.index.isin(kept_indices)].reset_index(drop=True)
    else:
        remainder = remainder.reset_index(drop=True)

    # 3. Stratified split of remainder into train / (val + test), then val / test.
    holdout_ratio = val_ratio + test_ratio
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=holdout_ratio, random_state=seed)
    train_idx, holdout_idx = next(sss1.split(remainder, remainder["label"]))
    train_df = remainder.iloc[train_idx].copy()
    train_df["split"] = "train"
    holdout_df = remainder.iloc[holdout_idx].reset_index(drop=True)

    relative_test_ratio = test_ratio / holdout_ratio
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=relative_test_ratio, random_state=seed)
    val_idx, test_idx = next(sss2.split(holdout_df, holdout_df["label"]))
    val_df = holdout_df.iloc[val_idx].copy()
    val_df["split"] = "val"
    test_df = holdout_df.iloc[test_idx].copy()
    test_df["split"] = "test"

    return {
        "golden": golden_df[SPLIT_COLUMNS].sort_values("sample_id").reset_index(drop=True),
        "train": train_df[SPLIT_COLUMNS].sort_values("sample_id").reset_index(drop=True),
        "val": val_df[SPLIT_COLUMNS].sort_values("sample_id").reset_index(drop=True),
        "test": test_df[SPLIT_COLUMNS].sort_values("sample_id").reset_index(drop=True),
    }


def save_golden_contact_sheets(
    golden_df: pd.DataFrame,
    raw_dir: Path,
    review_dir: Path,
    cols: int = 10,
    thumb_size: int = 128,
) -> list[Path]:
    """Generate local gitignored per-class contact sheets for manual golden-set review."""
    review_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for label, grp in golden_df.groupby("label", sort=True):
        items = grp.reset_index(drop=True)
        n = len(items)
        rows = math.ceil(n / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.9), squeeze=False)
        fig.suptitle(f"Golden review: {label} ({n} images) — DO NOT COMMIT", y=0.995)
        for idx in range(rows * cols):
            ax = axes[idx // cols, idx % cols]
            ax.axis("off")
            if idx >= n:
                continue
            row = items.iloc[idx]
            img = load_grayscale_image(raw_dir / str(row["rel_path"]))
            img.thumbnail((thumb_size, thumb_size), Image.Resampling.BILINEAR)
            ax.imshow(np.asarray(img), cmap="gray", vmin=0, vmax=255)
            ax.set_title(str(row["sample_id"]).split("__")[-1], fontsize=7)
        fig.tight_layout(rect=(0, 0, 1, 0.985))
        out_path = review_dir / f"golden_{class_slug(str(label))}.png"
        fig.savefig(out_path, dpi=100)
        plt.close(fig)
        written.append(out_path)
    return written


def freeze_golden_set(golden_manifest: Path, golden_lock_path: Path) -> dict[str, object]:
    """Write golden_lock.json with checksum and counts after manual review approval."""
    if not golden_manifest.exists():
        raise FileNotFoundError(f"Golden manifest not found: {golden_manifest}")
    golden_df = pd.read_csv(golden_manifest)
    counts = {str(k): int(v) for k, v in golden_df["label"].value_counts().sort_index().items()}
    lock_data: dict[str, object] = {
        "frozen": True,
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "golden_manifest": golden_manifest.as_posix(),
        "golden_csv_sha256": file_sha256(golden_manifest),
        "total_samples": int(len(golden_df)),
        "counts_per_class": counts,
    }
    golden_lock_path.parent.mkdir(parents=True, exist_ok=True)
    golden_lock_path.write_text(json.dumps(lock_data, indent=2) + "\n", encoding="utf-8")
    print(f"Golden set frozen -> {golden_lock_path} (sha256={lock_data['golden_csv_sha256']})")
    return lock_data


def run_split(
    config_path: str | Path,
    skip_sheets: bool = False,
    freeze: bool = False,
) -> dict[str, pd.DataFrame]:
    """Apply approved exclusions/decisions, create disjoint splits, and optionally freeze."""
    cfg = load_yaml(config_path)
    paths = cfg["paths"]
    raw_dir = Path(paths["raw_dir"])
    inventory_path = Path(paths["raw_inventory"])
    exclusions_path = Path(paths["approved_exclusions"])
    decisions_path = Path(paths["golden_review_decisions"])
    golden_lock_path = Path(paths["golden_lock"])

    if freeze:
        freeze_golden_set(Path(paths["golden_manifest"]), golden_lock_path)
        return {}

    if golden_lock_path.exists():
        lock = json.loads(golden_lock_path.read_text(encoding="utf-8"))
        if lock.get("frozen"):
            raise RuntimeError(
                f"Golden set is frozen ({golden_lock_path}). Refusing to overwrite splits. "
                "Remove the lock intentionally only if restarting curation."
            )

    if not inventory_path.exists():
        raise FileNotFoundError(
            f"Inventory file not found: {inventory_path}. Run docuflow.data.dedup first."
        )

    _ensure_template_csv(decisions_path, DECISION_COLUMNS)

    classes = set(cfg["dataset"]["classes"])
    inventory_df = pd.read_csv(inventory_path)
    clean_df = _apply_exclusions_and_decisions(
        inventory_df,
        classes=classes,
        exclusions_path=exclusions_path,
        decisions_path=decisions_path,
    )
    clean_df = _deduplicate_exact_groups(clean_df)

    sp = cfg["splits"]
    cap_raw = sp.get("cap_per_class_after_clean")
    splits = create_splits(
        clean_df,
        golden_per_class=int(sp["golden_per_class"]),
        train_ratio=float(sp["train_ratio"]),
        val_ratio=float(sp["val_ratio"]),
        test_ratio=float(sp["test_ratio"]),
        seed=int(sp["seed"]),
        cap_per_class_after_clean=int(cap_raw) if cap_raw is not None else None,
    )

    out_map = {
        "golden": Path(paths["golden_manifest"]),
        "train": Path(paths["train_manifest"]),
        "val": Path(paths["val_manifest"]),
        "test": Path(paths["test_manifest"]),
    }
    for name, df in splits.items():
        out_path = out_map[name]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)

    all_df = pd.concat(list(splits.values()), ignore_index=True)
    all_df.to_csv(Path(paths["all_splits_manifest"]), index=False)

    if not skip_sheets:
        sheets = save_golden_contact_sheets(
            splits["golden"], raw_dir=raw_dir, review_dir=Path(paths["review_dir"])
        )
        print(f"Saved {len(sheets)} local golden review sheets under {paths['review_dir']}.")

    summary = ", ".join(f"{name}={len(df)}" for name, df in splits.items())
    print(f"Splits written: {summary}")
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Create disjoint golden/train/val/test splits.")
    parser.add_argument("--config", default="configs/data.yaml", help="Path to data YAML config.")
    parser.add_argument(
        "--skip-sheets", action="store_true", help="Skip generating golden review contact sheets."
    )
    parser.add_argument(
        "--freeze",
        action="store_true",
        help="Freeze golden.csv after manual review by writing golden_lock.json.",
    )
    args = parser.parse_args()
    run_split(args.config, skip_sheets=args.skip_sheets, freeze=args.freeze)


if __name__ == "__main__":
    main()
