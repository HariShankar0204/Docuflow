"""Group-aware golden-set carve-out, stratified train/val/test split, and freeze logic.

Every confirmed duplicate/template connected component (`group_id`) is placed ENTIRELY
into one of `golden`, `train`, `val`, or `test`. No group ever crosses splits.
When `golden.csv` already exists and `golden_review_decisions.csv` has rows:
- Fails loudly if any decision references an ID that is not in `golden.csv`.
- Preserves all unflagged golden rows and replaces ONLY flagged slots using
  the same class, pure-group, and `max_holdout_group_size` rules.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from docuflow.data.constants import class_slug
from docuflow.data.preprocessing import load_grayscale_image
from docuflow.utils.config import file_sha256, load_yaml

DECISION_COLUMNS = ["sample_id", "action", "new_label", "reason"]

SPLIT_COLUMNS = [
    "sample_id",
    "rel_path",
    "label",
    "original_label",
    "group_id",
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


def _read_decisions(decisions_path: Path) -> pd.DataFrame:
    if not decisions_path.exists():
        return pd.DataFrame(columns=DECISION_COLUMNS)
    df = pd.read_csv(decisions_path, dtype=str).fillna("")
    if df.empty:
        return pd.DataFrame(columns=DECISION_COLUMNS)
    df["sample_id"] = df["sample_id"].str.strip()
    df["action"] = df["action"].str.strip().str.lower()
    df["new_label"] = df["new_label"].str.strip()
    df["reason"] = df["reason"].str.strip()
    return df.loc[df["sample_id"] != ""].reset_index(drop=True)


def _validate_and_apply_decisions(
    inventory_df: pd.DataFrame,
    classes: set[str],
    exclusions_path: Path,
    dec_df: pd.DataFrame,
    prev_golden_df: pd.DataFrame | None,
    prev_all_splits_df: pd.DataFrame | None,
) -> tuple[pd.DataFrame, set[str], dict[str, str]]:
    """Filter corrupt/excluded rows and validate golden-only review decisions."""
    df = inventory_df.loc[~inventory_df["is_corrupt"].astype(bool)].copy()
    df["original_label"] = df["label"].astype(str)
    all_valid_ids = set(df["sample_id"].astype(str))

    if exclusions_path.exists():
        excl_df = pd.read_csv(exclusions_path, dtype=str).fillna("")
        if not excl_df.empty:
            excluded_ids = {sid.strip() for sid in excl_df["sample_id"] if sid.strip()}
            df = df.loc[~df["sample_id"].astype(str).isin(excluded_ids)].copy()

    replace_ids: set[str] = set()
    correct_map: dict[str, str] = {}

    if not dec_df.empty:
        if prev_golden_df is None or prev_golden_df.empty:
            raise ValueError(
                "golden_review_decisions.csv has entries, but no existing golden.csv was found. "
                "Run initial split_data first to create golden.csv before recording decisions."
            )
        prev_golden_ids = set(prev_golden_df["sample_id"].astype(str))
        prev_split_map = (
            dict(
                zip(
                    prev_all_splits_df["sample_id"].astype(str),
                    prev_all_splits_df["split"].astype(str),
                    strict=True,
                )
            )
            if prev_all_splits_df is not None and not prev_all_splits_df.empty
            else {}
        )

        invalid_errors: list[str] = []
        for row in dec_df.itertuples(index=False):
            sid = str(row.sample_id)
            action = str(row.action)
            new_label = str(row.new_label)

            if action not in ("correct", "replace"):
                raise ValueError(
                    f"Invalid action {action!r} for {sid}; expected 'correct' or 'replace'."
                )
            if action == "correct" and new_label not in classes:
                raise ValueError(
                    f"Invalid new_label {new_label!r} for {sid}; expected one of {sorted(classes)}."
                )

            if sid not in all_valid_ids:
                invalid_errors.append(f"{sid}: not found in valid raw_inventory.csv")
                continue

            if sid not in prev_golden_ids:
                # Idempotency: allow an already-replaced ID that is no longer in any split.
                if action == "replace" and sid not in prev_split_map:
                    replace_ids.add(sid)
                    continue
                actual_split = prev_split_map.get(sid, "unassigned/excluded")
                invalid_errors.append(
                    f"{sid}: not in golden.csv (currently in split={actual_split!r})"
                )
                continue

            if action == "correct":
                correct_map[sid] = new_label
            else:
                replace_ids.add(sid)

        if invalid_errors:
            joined = "\n".join(f"- {err}" for err in invalid_errors)
            raise ValueError(
                "golden_review_decisions.csv contains ID(s) not in golden.csv:\n" + joined
            )

        for sid, new_label in correct_map.items():
            mask = df["sample_id"].astype(str) == sid
            df.loc[mask, "label"] = new_label

        if replace_ids:
            df = df.loc[~df["sample_id"].astype(str).isin(replace_ids)].copy()

    return df.reset_index(drop=True), replace_ids, correct_map


def _attach_group_ids(df: pd.DataFrame, groups_path: Path | None) -> pd.DataFrame:
    """Attach confirmed group_id per sample_id; fallback to singleton ID if not present."""
    out = df.copy()
    if groups_path is not None and groups_path.exists():
        gdf = pd.read_csv(groups_path, dtype={"sample_id": str, "group_id": str})
        gmap = dict(zip(gdf["sample_id"], gdf["group_id"], strict=True))
        out["group_id"] = [gmap.get(sid, f"s__{sid}") for sid in out["sample_id"].astype(str)]
    else:
        out["group_id"] = [f"s__{sid}" for sid in out["sample_id"].astype(str)]
    return out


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


def _build_group_table(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize each group_id with size, majority label, and label purity."""
    rows: list[dict[str, object]] = []
    for gid, grp in df.groupby("group_id", sort=True):
        label_counts = Counter(grp["label"].astype(str))
        primary_label = sorted(label_counts.items(), key=lambda x: (-x[1], x[0]))[0][0]
        rows.append(
            {
                "group_id": str(gid),
                "size": int(len(grp)),
                "primary_label": primary_label,
                "is_pure": len(label_counts) == 1,
            }
        )
    return pd.DataFrame(rows)


def _fill_golden_for_label(
    group_table: pd.DataFrame,
    golden_gids: set[str],
    label: str,
    current_count: int,
    target_count: int,
    max_holdout_group_size: int | None,
    rng: np.random.Generator,
) -> int:
    """Add eligible pure-label groups not already in golden until target_count is reached."""
    taken = current_count
    if taken >= target_count:
        return taken

    pure_mask = (
        (group_table["primary_label"] == label)
        & (group_table["is_pure"])
        & (~group_table["group_id"].isin(golden_gids))
    )
    if max_holdout_group_size is not None:
        pure_mask = pure_mask & (group_table["size"] <= max_holdout_group_size)
    pure = group_table.loc[pure_mask].sort_values("group_id", kind="stable")
    for pos in rng.permutation(len(pure)):
        row = pure.iloc[int(pos)]
        size = int(row["size"])
        if taken + size <= target_count:
            golden_gids.add(str(row["group_id"]))
            taken += size
            if taken == target_count:
                break
    if taken < target_count:
        raise ValueError(
            f"Class {label!r} could place only {taken} images from whole pure groups "
            f"into golden (need {target_count})."
        )
    return taken


def create_splits(
    clean_df: pd.DataFrame,
    golden_per_class: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    cap_per_class_after_clean: int | None = None,
    max_holdout_group_size: int | None = 3,
    preserved_golden_ids: set[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Assign entire confirmed groups into one of golden, train, val, or test.

    If `max_holdout_group_size` is set, any group with size strictly greater than it
    is assigned to `train` only (never `golden`, `val`, or `test`).
    If `preserved_golden_ids` is provided, every group containing those IDs stays in
    `golden` and only missing class slots are filled from eligible non-golden groups.
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    if not math.isclose(total_ratio, 1.0, abs_tol=1e-6):
        raise ValueError(f"train+val+test ratios must sum to 1.0, got {total_ratio:.6f}")

    if cap_per_class_after_clean is not None and cap_per_class_after_clean < golden_per_class:
        raise ValueError(
            f"cap_per_class_after_clean ({cap_per_class_after_clean}) "
            f"must be >= golden_per_class ({golden_per_class})."
        )

    df = clean_df.copy()
    if "group_id" not in df.columns:
        df["group_id"] = [f"s__{sid}" for sid in df["sample_id"].astype(str)]

    group_table = _build_group_table(df)
    rng = np.random.default_rng(seed)

    # 1. Golden carve-out FIRST (preserving unflagged existing golden groups when reviewing).
    golden_gids: set[str] = set()
    if preserved_golden_ids:
        preserved_rows = df.loc[df["sample_id"].astype(str).isin(preserved_golden_ids)]
        golden_gids.update(preserved_rows["group_id"].astype(str).tolist())
        # Safety check: no preserved golden group may exceed max_holdout_group_size.
        if max_holdout_group_size is not None:
            bad = group_table.loc[
                group_table["group_id"].isin(golden_gids)
                & (group_table["size"] > max_holdout_group_size)
            ]
            if not bad.empty:
                raise ValueError(
                    f"Preserved golden group(s) exceed max_holdout_group_size="
                    f"{max_holdout_group_size}: {bad['group_id'].tolist()}"
                )

    current_golden_counts = Counter(
        df.loc[df["group_id"].isin(golden_gids), "label"].astype(str).tolist()
    )
    for label in sorted(df["label"].astype(str).unique()):
        _fill_golden_for_label(
            group_table=group_table,
            golden_gids=golden_gids,
            label=label,
            current_count=int(current_golden_counts.get(label, 0)),
            target_count=golden_per_class,
            max_holdout_group_size=max_holdout_group_size,
            rng=rng,
        )

    golden_df = df.loc[df["group_id"].isin(golden_gids)].copy()
    golden_df["split"] = "golden"

    rem_groups = group_table.loc[~group_table["group_id"].isin(golden_gids)].copy()

    # 2. Optional per-class cap after cleaning & golden carve-out (whole groups only).
    if cap_per_class_after_clean is not None:
        cap_rng = np.random.default_rng(seed)
        golden_label_counts = Counter(golden_df["label"].astype(str))
        kept_rem_gids: set[str] = set()
        dropped_rows = 0
        for label in sorted(rem_groups["primary_label"].unique()):
            budget = max(0, cap_per_class_after_clean - int(golden_label_counts.get(label, 0)))
            sub = rem_groups.loc[rem_groups["primary_label"] == label].sort_values(
                "group_id", kind="stable"
            )
            total_sub = int(sub["size"].sum())
            if total_sub <= budget:
                kept_rem_gids.update(sub["group_id"].astype(str).tolist())
                continue
            order = cap_rng.permutation(len(sub))
            taken = 0
            for pos in order:
                row = sub.iloc[int(pos)]
                size = int(row["size"])
                if taken + size <= budget:
                    kept_rem_gids.add(str(row["group_id"]))
                    taken += size
                else:
                    dropped_rows += size
        if dropped_rows > 0:
            print(
                f"Capped classes at ~{cap_per_class_after_clean}/class using whole groups "
                f"(dropped {dropped_rows} excess rows with seed={seed})."
            )
        rem_groups = rem_groups.loc[rem_groups["group_id"].isin(kept_rem_gids)].copy()

    # 3. Group-aware class-balanced split into train / val / test.
    #    Groups with size > max_holdout_group_size go to `train` ONLY (never val/test).
    split_names = ("train", "val", "test")
    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    gid_to_split: dict[str, str] = {}
    assign_rng = np.random.default_rng(seed)

    forced_train_count = 0
    for label in sorted(rem_groups["primary_label"].unique()):
        sub = rem_groups.loc[rem_groups["primary_label"] == label].copy()
        total_label = int(sub["size"].sum())
        targets = {s: ratios[s] * total_label for s in split_names}
        counts = dict.fromkeys(split_names, 0)

        if max_holdout_group_size is not None:
            large_sub = sub.loc[sub["size"] > max_holdout_group_size]
            for row in large_sub.itertuples(index=False):
                gid_to_split[str(row.group_id)] = "train"
                counts["train"] += int(row.size)
                forced_train_count += int(row.size)
            sub = sub.loc[sub["size"] <= max_holdout_group_size].copy()

        sub["tie"] = assign_rng.random(len(sub))
        sub = sub.sort_values(["size", "tie", "group_id"], ascending=[False, True, True])
        for row in sub.itertuples(index=False):
            chosen = max(split_names, key=lambda s: (targets[s] - counts[s], s == "train"))
            gid_to_split[str(row.group_id)] = chosen
            counts[chosen] += int(row.size)

    if forced_train_count > 0:
        print(
            f"Routed {forced_train_count} images in groups with "
            f"size > {max_holdout_group_size} directly to train only."
        )

    rem_df = df.loc[df["group_id"].isin(gid_to_split)].copy()
    rem_df["split"] = rem_df["group_id"].map(gid_to_split)

    out: dict[str, pd.DataFrame] = {"golden": golden_df}
    for s in split_names:
        out[s] = rem_df.loc[rem_df["split"] == s].copy()

    return {
        name: part[SPLIT_COLUMNS].sort_values("sample_id").reset_index(drop=True)
        for name, part in out.items()
    }


def _save_image_grid(
    items_df: pd.DataFrame,
    raw_dir: Path,
    out_path: Path,
    title: str,
    cols: int = 10,
    thumb_size: int = 128,
) -> Path:
    items = items_df.reset_index(drop=True)
    n = len(items)
    rows = math.ceil(n / cols)
    eff_cols = min(cols, max(1, n))
    fig, axes = plt.subplots(rows, eff_cols, figsize=(eff_cols * 1.7, rows * 2.0), squeeze=False)
    fig.suptitle(title, y=0.995, fontsize=10)
    for idx in range(rows * eff_cols):
        ax = axes[idx // eff_cols, idx % eff_cols]
        ax.axis("off")
        if idx >= n:
            continue
        row = items.iloc[idx]
        img = load_grayscale_image(raw_dir / str(row["rel_path"]))
        img.thumbnail((thumb_size, thumb_size), Image.Resampling.BILINEAR)
        ax.imshow(np.asarray(img), cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{row['sample_id']}\n({row['label']})", fontsize=6.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=105)
    plt.close(fig)
    return out_path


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
        out_path = review_dir / f"golden_{class_slug(str(label))}.png"
        written.append(
            _save_image_grid(
                grp,
                raw_dir=raw_dir,
                out_path=out_path,
                title=f"Golden review: {label} ({len(grp)} images) — DO NOT COMMIT",
                cols=cols,
                thumb_size=thumb_size,
            )
        )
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
    """Apply approved exclusions/decisions, create group-aware splits, and optionally freeze."""
    cfg = load_yaml(config_path)
    paths = cfg["paths"]
    raw_dir = Path(paths["raw_dir"])
    inventory_path = Path(paths["raw_inventory"])
    groups_path = Path(paths["confirmed_groups"]) if "confirmed_groups" in paths else None
    exclusions_path = Path(paths["approved_exclusions"])
    decisions_path = Path(paths["golden_review_decisions"])
    golden_manifest_path = Path(paths["golden_manifest"])
    all_splits_path = Path(paths["all_splits_manifest"])
    golden_lock_path = Path(paths["golden_lock"])
    review_dir = Path(paths["review_dir"])

    if freeze:
        freeze_golden_set(golden_manifest_path, golden_lock_path)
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
    dec_df = _read_decisions(decisions_path)
    prev_golden_df = pd.read_csv(golden_manifest_path) if golden_manifest_path.exists() else None
    prev_all_df = pd.read_csv(all_splits_path) if all_splits_path.exists() else None

    classes = set(cfg["dataset"]["classes"])
    inventory_df = pd.read_csv(inventory_path)
    clean_df, replace_ids, correct_map = _validate_and_apply_decisions(
        inventory_df,
        classes=classes,
        exclusions_path=exclusions_path,
        dec_df=dec_df,
        prev_golden_df=prev_golden_df,
        prev_all_splits_df=prev_all_df,
    )
    clean_df = _deduplicate_exact_groups(clean_df)
    clean_df = _attach_group_ids(clean_df, groups_path=groups_path)

    # Surgical mode: when golden.csv already exists and decisions are present, preserve all
    # surviving golden rows and replace ONLY flagged slots.
    preserved_golden_ids: set[str] | None = None
    prev_golden_ids: set[str] = set()
    if prev_golden_df is not None and not dec_df.empty:
        prev_golden_ids = set(prev_golden_df["sample_id"].astype(str))
        preserved_golden_ids = prev_golden_ids - replace_ids
        if correct_map:
            corrected_groups = set(
                clean_df.loc[clean_df["sample_id"].isin(correct_map), "group_id"].astype(str)
            )
            multi = clean_df.loc[clean_df["group_id"].isin(corrected_groups)]
            for gid, grp in multi.groupby("group_id"):
                if grp["label"].nunique() > 1:
                    print(
                        f"Note: corrected row in group {gid} now has mixed labels: "
                        f"{grp[['sample_id', 'label']].to_dict('records')}"
                    )

    sp = cfg["splits"]
    cap_raw = sp.get("cap_per_class_after_clean")
    max_holdout_raw = sp.get("max_holdout_group_size", 3)
    splits = create_splits(
        clean_df,
        golden_per_class=int(sp["golden_per_class"]),
        train_ratio=float(sp["train_ratio"]),
        val_ratio=float(sp["val_ratio"]),
        test_ratio=float(sp["test_ratio"]),
        seed=int(sp["seed"]),
        cap_per_class_after_clean=int(cap_raw) if cap_raw is not None else None,
        max_holdout_group_size=int(max_holdout_raw) if max_holdout_raw is not None else None,
        preserved_golden_ids=preserved_golden_ids,
    )

    out_map = {
        "golden": golden_manifest_path,
        "train": Path(paths["train_manifest"]),
        "val": Path(paths["val_manifest"]),
        "test": Path(paths["test_manifest"]),
    }
    for name, df in splits.items():
        out_path = out_map[name]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)

    all_df = pd.concat(list(splits.values()), ignore_index=True)
    all_df.to_csv(all_splits_path, index=False)

    if not skip_sheets:
        if preserved_golden_ids is not None:
            new_rows = splits["golden"].loc[
                ~splits["golden"]["sample_id"].astype(str).isin(prev_golden_ids)
            ]
            if not new_rows.empty:
                repl_sheet = _save_image_grid(
                    new_rows,
                    raw_dir=raw_dir,
                    out_path=review_dir / "golden_replacements.png",
                    title=f"New golden replacement images ({len(new_rows)}) — DO NOT COMMIT",
                    cols=min(5, len(new_rows)),
                )
                print(
                    f"Saved replacement review sheet -> {repl_sheet} "
                    f"(IDs: {new_rows['sample_id'].tolist()})"
                )
            else:
                print("No new golden replacement images were needed.")
        else:
            sheets = save_golden_contact_sheets(
                splits["golden"], raw_dir=raw_dir, review_dir=review_dir
            )
            print(f"Saved {len(sheets)} local golden review sheets under {review_dir}.")

    summary = ", ".join(f"{name}={len(df)}" for name, df in splits.items())
    print(f"Splits written: {summary}")
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Create group-aware golden/train/val/test splits.")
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
