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
    _write_synthetic_dataset(tmp_path / "raw", per_class=10)
    cfg_path = _write_config(tmp_path)
    run_audit(cfg_path, skip_sheets=True)

    # Record one replacement (PII/unclear) and one correction before splitting.
    decisions_path = tmp_path / "manifests" / "golden_review_decisions.csv"
    pd.DataFrame(
        [
            {"sample_id": "form__000001", "action": "replace", "new_label": "", "reason": "pii"},
            {
                "sample_id": "form__000002",
                "action": "correct",
                "new_label": "letter",
                "reason": "wrong_label",
            },
        ]
    ).to_csv(decisions_path, index=False)

    splits = run_split(cfg_path, skip_sheets=True)
    all_df = pd.concat(splits.values(), ignore_index=True)

    assert "form__000001" not in set(all_df["sample_id"])
    corrected_row = all_df.loc[all_df["sample_id"] == "form__000002"].iloc[0]
    assert corrected_row["label"] == "letter"
    assert corrected_row["original_label"] == "form"

    errors = validate_splits(splits, expected_classes=TEST_CLASSES, golden_min_per_class=2)
    assert errors == []

    # Freeze protects golden set from accidental overwrite.
    run_split(cfg_path, freeze=True)
    lock = json.loads((tmp_path / "manifests" / "golden_lock.json").read_text(encoding="utf-8"))
    assert lock["frozen"] is True
    assert lock["total_samples"] == 6
    with pytest.raises(RuntimeError, match="frozen"):
        run_split(cfg_path, skip_sheets=True)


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
