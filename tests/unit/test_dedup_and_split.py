"""Unit tests for duplicate auditing, golden carve-out, decisions, and leakage checks."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from docuflow.data.checks import validate_splits
from docuflow.data.dedup import run_audit
from docuflow.data.split import run_split

TEST_CLASSES = ["form", "invoice", "letter"]


def _write_synthetic_dataset(raw_dir: Path, per_class: int = 8) -> tuple[Path, Path]:
    """Create tiny synthetic grayscale PNGs with 1 exact duplicate and 1 corrupt file."""
    rng = np.random.default_rng(7)
    for cls_idx, cls in enumerate(TEST_CLASSES):
        cls_dir = raw_dir / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            arr = rng.integers(0, 255, size=(48, 48), dtype=np.uint8)
            arr[:8, : (cls_idx + 1) * 12] = 255
            Image.fromarray(arr, mode="L").save(cls_dir / f"{i:06d}.png")

    # Add an exact duplicate of form/000000.png inside invoice/
    dup_path = raw_dir / "invoice" / "000999.png"
    shutil.copy2(raw_dir / "form" / "000000.png", dup_path)

    # Add one corrupt file inside letter/
    corrupt_path = raw_dir / "letter" / "000998.png"
    corrupt_path.write_bytes(b"corrupt")
    return dup_path, corrupt_path


def _write_config(tmp_path: Path) -> Path:
    cfg = {
        "dataset": {
            "name": "synthetic",
            "classes": TEST_CLASSES,
        },
        "paths": {
            "raw_dir": str(tmp_path / "raw"),
            "manifests_dir": str(tmp_path / "manifests"),
            "raw_inventory": str(tmp_path / "manifests" / "raw_inventory.csv"),
            "duplicate_candidates": str(tmp_path / "manifests" / "duplicate_candidates.csv"),
            "confirmed_pairs": str(tmp_path / "manifests" / "confirmed_phash_pairs.csv"),
            "confirmed_groups": str(tmp_path / "manifests" / "confirmed_groups.csv"),
            "approved_exclusions": str(tmp_path / "manifests" / "approved_exclusions.csv"),
            "golden_review_decisions": str(tmp_path / "manifests" / "golden_review_decisions.csv"),
            "golden_manifest": str(tmp_path / "manifests" / "golden.csv"),
            "golden_lock": str(tmp_path / "manifests" / "golden_lock.json"),
            "train_manifest": str(tmp_path / "manifests" / "train.csv"),
            "val_manifest": str(tmp_path / "manifests" / "val.csv"),
            "test_manifest": str(tmp_path / "manifests" / "test.csv"),
            "all_splits_manifest": str(tmp_path / "manifests" / "all_splits.csv"),
            "review_dir": str(tmp_path / "review"),
        },
        "dedup": {
            "phash_size": 8,
            "phash_max_distance": 6,
            "samples_per_bucket": 5,
        },
        "splits": {
            "golden_per_class": 2,
            "train_ratio": 0.50,
            "val_ratio": 0.25,
            "test_ratio": 0.25,
            "seed": 42,
        },
    }
    cfg_path = tmp_path / "data.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path


def test_audit_reports_duplicates_without_deleting_files(tmp_path: Path) -> None:
    dup_path, corrupt_path = _write_synthetic_dataset(tmp_path / "raw", per_class=8)
    cfg_path = _write_config(tmp_path)

    inv_df, cand_df = run_audit(cfg_path, skip_sheets=False)

    assert dup_path.exists()
    assert corrupt_path.exists()
    assert int(inv_df["is_corrupt"].sum()) == 1
    assert any(cand_df["match_type"] == "exact_sha256")
    assert (tmp_path / "review" / "dup_exact_sha256.png").exists()


def test_split_excludes_decisions_and_passes_leakage_checks(tmp_path: Path) -> None:
    _write_synthetic_dataset(tmp_path / "raw", per_class=12)
    cfg_path = _write_config(tmp_path)
    run_audit(cfg_path, skip_sheets=True)

    # First create initial golden.csv, then record decisions against ACTUAL golden IDs.
    initial = run_split(cfg_path, skip_sheets=True)
    old_golden_ids = set(initial["golden"]["sample_id"].astype(str))
    form_golden = sorted(
        initial["golden"].loc[initial["golden"]["label"] == "form", "sample_id"].astype(str)
    )
    replace_sid, correct_sid = form_golden[0], form_golden[1]

    decisions_path = tmp_path / "manifests" / "golden_review_decisions.csv"
    pd.DataFrame(
        [
            {"sample_id": replace_sid, "action": "replace", "new_label": "", "reason": "pii"},
            {
                "sample_id": correct_sid,
                "action": "correct",
                "new_label": "letter",
                "reason": "wrong_label",
            },
        ]
    ).to_csv(decisions_path, index=False)

    splits = run_split(cfg_path, skip_sheets=False)
    all_df = pd.concat(splits.values(), ignore_index=True)

    # Unflagged original golden rows are preserved; only flagged slot(s) replaced.
    new_golden_ids = set(splits["golden"]["sample_id"].astype(str))
    assert (old_golden_ids - {replace_sid}).issubset(new_golden_ids)
    assert replace_sid not in set(all_df["sample_id"])
    corrected_row = all_df.loc[all_df["sample_id"] == correct_sid].iloc[0]
    assert corrected_row["label"] == "letter"
    assert corrected_row["original_label"] == "form"
    assert (tmp_path / "review" / "golden_replacements.png").exists()

    errors = validate_splits(
        splits, expected_classes=TEST_CLASSES, golden_min_per_class=2, max_holdout_group_size=3
    )
    assert errors == []

    # Re-running with the same decisions is idempotent.
    splits_again = run_split(cfg_path, skip_sheets=True)
    assert set(splits_again["golden"]["sample_id"]) == new_golden_ids

    # Freeze protects golden set from accidental overwrite.
    run_split(cfg_path, freeze=True)
    lock = json.loads((tmp_path / "manifests" / "golden_lock.json").read_text(encoding="utf-8"))
    assert lock["frozen"] is True
    assert lock["total_samples"] == len(new_golden_ids)
    with pytest.raises(RuntimeError, match="frozen"):
        run_split(cfg_path, skip_sheets=True)


def test_split_fails_on_non_golden_decision_id(tmp_path: Path) -> None:
    _write_synthetic_dataset(tmp_path / "raw", per_class=12)
    cfg_path = _write_config(tmp_path)
    run_audit(cfg_path, skip_sheets=True)
    initial = run_split(cfg_path, skip_sheets=True)

    test_sid = str(initial["test"].iloc[0]["sample_id"])
    decisions_path = tmp_path / "manifests" / "golden_review_decisions.csv"
    pd.DataFrame(
        [
            {"sample_id": test_sid, "action": "replace", "new_label": "", "reason": "pii"},
            {
                "sample_id": "form__999999",
                "action": "correct",
                "new_label": "letter",
                "reason": "x",
            },
        ]
    ).to_csv(decisions_path, index=False)

    with pytest.raises(ValueError, match="not in golden.csv") as exc_info:
        run_split(cfg_path, skip_sheets=True)
    assert test_sid in str(exc_info.value)
    assert "split='test'" in str(exc_info.value)
    assert "form__999999" in str(exc_info.value)


def test_validate_splits_catches_sha256_leakage(tmp_path: Path) -> None:
    _write_synthetic_dataset(tmp_path / "raw", per_class=10)
    cfg_path = _write_config(tmp_path)
    run_audit(cfg_path, skip_sheets=True)
    splits = run_split(cfg_path, skip_sheets=True)

    # Inject a SHA-256 leak between train and golden.
    leaked_sha = splits["golden"].iloc[0]["sha256"]
    splits["train"].loc[0, "sha256"] = leaked_sha
    errors = validate_splits(splits, expected_classes=TEST_CLASSES, golden_min_per_class=2)
    assert any("SHA-256 leakage" in err for err in errors)


def test_split_caps_each_class_after_clean_preserving_golden(tmp_path: Path) -> None:
    _write_synthetic_dataset(tmp_path / "raw", per_class=12)
    cfg_path = _write_config(tmp_path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["splits"]["golden_per_class"] = 2
    cfg["splits"]["cap_per_class_after_clean"] = 6
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    run_audit(cfg_path, skip_sheets=True)
    splits = run_split(cfg_path, skip_sheets=True)
    all_df = pd.concat(splits.values(), ignore_index=True)

    counts = all_df["label"].value_counts().to_dict()
    assert counts == dict.fromkeys(TEST_CLASSES, 6)
    golden_counts = splits["golden"]["label"].value_counts().to_dict()
    assert golden_counts == dict.fromkeys(TEST_CLASSES, 2)


def test_split_keeps_confirmed_group_together(tmp_path: Path) -> None:
    _write_synthetic_dataset(tmp_path / "raw", per_class=10)
    cfg_path = _write_config(tmp_path)
    run_audit(cfg_path, skip_sheets=True)

    # Inject a 3-image confirmed group spanning form__000003, form__000004, form__000005.
    groups_path = tmp_path / "manifests" / "confirmed_groups.csv"
    gdf = pd.read_csv(groups_path)
    group_members = {"form__000003", "form__000004", "form__000005"}
    gdf.loc[gdf["sample_id"].isin(group_members), "group_id"] = "g__forced_test_group"
    gdf.loc[gdf["sample_id"].isin(group_members), "group_size"] = 3
    gdf.to_csv(groups_path, index=False)

    splits = run_split(cfg_path, skip_sheets=True)
    all_df = pd.concat(splits.values(), ignore_index=True)
    assigned_splits = set(all_df.loc[all_df["sample_id"].isin(group_members), "split"])
    assert len(assigned_splits) == 1, f"Group crossed splits: {assigned_splits}"
    assert validate_splits(splits, expected_classes=TEST_CLASSES, golden_min_per_class=2) == []


def test_validate_splits_catches_group_leakage(tmp_path: Path) -> None:
    _write_synthetic_dataset(tmp_path / "raw", per_class=10)
    cfg_path = _write_config(tmp_path)
    run_audit(cfg_path, skip_sheets=True)
    splits = run_split(cfg_path, skip_sheets=True)

    # Force one group_id to cross between train and val.
    leaked_gid = splits["train"].iloc[0]["group_id"]
    splits["val"].loc[0, "group_id"] = leaked_gid
    errors = validate_splits(splits, expected_classes=TEST_CLASSES, golden_min_per_class=2)
    assert any("group_id leakage" in err for err in errors)


def test_interior_ncc_rejects_black_border_false_match() -> None:
    from docuflow.data.dedup import compute_interior_vector

    def make_bordered(seed: int, style: str) -> Image.Image:
        arr = np.full((200, 160), 255, dtype=np.uint8)
        # Outer white margin + black scanner border + thick bottom Bates bar
        arr[6:194, 6:10] = 0
        arr[6:194, 150:154] = 0
        arr[6:10, 6:154] = 0
        arr[172:194, 6:154] = 0
        rng = np.random.default_rng(seed)
        if style == "horizontal_lines":
            for y in range(28, 150, 14):
                arr[y : y + 4, 24:136] = 40
        else:
            for x in range(28, 136, 16):
                arr[28:150, x : x + 6] = 40
            arr[60:110, 50:110] = rng.integers(0, 255, size=(50, 60), dtype=np.uint8)
        return Image.fromarray(arr, mode="L")

    v_a = compute_interior_vector(make_bordered(1, "horizontal_lines"))
    v_b = compute_interior_vector(make_bordered(2, "vertical_bars"))
    v_a_same = compute_interior_vector(make_bordered(1, "horizontal_lines"))
    assert float(np.dot(v_a, v_a_same)) > 0.99
    assert float(np.dot(v_a, v_b)) < 0.65


def test_large_group_goes_to_train_only(tmp_path: Path) -> None:
    _write_synthetic_dataset(tmp_path / "raw", per_class=14)
    cfg_path = _write_config(tmp_path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["splits"]["max_holdout_group_size"] = 3
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    run_audit(cfg_path, skip_sheets=True)

    # Inject a 5-image confirmed group (size > 3 -> must land in train only).
    groups_path = tmp_path / "manifests" / "confirmed_groups.csv"
    gdf = pd.read_csv(groups_path)
    large_members = {f"invoice__{i:06d}" for i in range(5)}
    gdf.loc[gdf["sample_id"].isin(large_members), "group_id"] = "g__large_group"
    gdf.loc[gdf["sample_id"].isin(large_members), "group_size"] = 5
    gdf.to_csv(groups_path, index=False)

    splits = run_split(cfg_path, skip_sheets=True)
    all_df = pd.concat(splits.values(), ignore_index=True)
    assigned = set(all_df.loc[all_df["sample_id"].isin(large_members), "split"])
    assert assigned == {"train"}, f"Expected large group in train only, got {assigned}"
    errors = validate_splits(
        splits, expected_classes=TEST_CLASSES, golden_min_per_class=2, max_holdout_group_size=3
    )
    assert errors == []


def test_validate_splits_rejects_large_group_in_holdout(tmp_path: Path) -> None:
    _write_synthetic_dataset(tmp_path / "raw", per_class=14)
    cfg_path = _write_config(tmp_path)
    run_audit(cfg_path, skip_sheets=True)
    splits = run_split(cfg_path, skip_sheets=True)

    # Force 4 rows in val to share one group_id (violates max_holdout_group_size=3).
    splits["val"]["group_id"] = "g__too_big_for_val"
    errors = validate_splits(
        splits, expected_classes=TEST_CLASSES, golden_min_per_class=2, max_holdout_group_size=3
    )
    assert any("max_holdout_group_size=3" in err for err in errors)
