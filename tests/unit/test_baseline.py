"""Unit/smoke tests for the Phase 1 classical baseline trainer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from docuflow.data.dedup import run_audit
from docuflow.data.split import run_split
from docuflow.models.train_baseline import train_and_evaluate

TEST_CLASSES = ["form", "invoice", "letter"]


def _setup_synthetic_project(tmp_path: Path, eval_split: str = "val") -> tuple[Path, Path]:
    raw_dir = tmp_path / "raw"
    rng = np.random.default_rng(123)
    for cls_idx, cls in enumerate(TEST_CLASSES):
        cls_dir = raw_dir / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(12):
            base = np.full((32, 32), cls_idx * 80 + 20, dtype=np.int16)
            noise = rng.integers(-15, 16, size=(32, 32), dtype=np.int16)
            arr = np.clip(base + noise, 0, 255).astype(np.uint8)
            Image.fromarray(arr, mode="L").save(cls_dir / f"{i:06d}.png")

    data_cfg = {
        "dataset": {"name": "synthetic", "classes": TEST_CLASSES},
        "paths": {
            "raw_dir": str(raw_dir),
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
        "dedup": {"phash_size": 8, "phash_max_distance": 6, "samples_per_bucket": 5},
        "splits": {
            "golden_per_class": 2,
            "train_ratio": 0.50,
            "val_ratio": 0.25,
            "test_ratio": 0.25,
            "seed": 42,
        },
    }
    data_cfg_path = tmp_path / "data.yaml"
    data_cfg_path.write_text(yaml.safe_dump(data_cfg), encoding="utf-8")

    base_cfg = {
        "model": {
            "type": "logistic_regression",
            "image_size": 32,
            "grayscale": True,
            "alpha": 1.0,
            "l1_ratio": 0.0,
            "max_iter": 200,
            "solver": "lbfgs",
            "seed": 42,
        },
        "evaluation": {"eval_split": eval_split},
        "mlflow": {"experiment_name": "test-exp", "run_name": "test-run"},
        "outputs": {
            "model_path": str(tmp_path / "processed" / "baseline_model.joblib"),
            "metrics_json": str(tmp_path / "reports" / "baseline_val_metrics.json"),
            "report_md": str(tmp_path / "reports" / "baseline_val_report.md"),
            "confusion_matrix_png": str(tmp_path / "reports" / "figures" / "cm.png"),
        },
    }
    base_cfg_path = tmp_path / "baseline.yaml"
    base_cfg_path.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")

    run_audit(data_cfg_path, skip_sheets=True)
    run_split(data_cfg_path, skip_sheets=True)
    return data_cfg_path, base_cfg_path


def test_baseline_trains_and_writes_reports_with_local_mlflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    data_cfg_path, base_cfg_path = _setup_synthetic_project(tmp_path, eval_split="val")
    mlflow_db = tmp_path / "mlflow.db"
    metrics = train_and_evaluate(
        data_cfg_path,
        base_cfg_path,
        mlflow_uri=f"sqlite:///{mlflow_db.as_posix()}",
    )

    assert metrics["eval_split"] == "val"
    assert metrics["mlflow_run_id"] != "skipped"
    assert 0.0 <= float(metrics["macro_f1"]) <= 1.0
    assert (tmp_path / "processed" / "baseline_model.joblib").exists()
    assert (tmp_path / "reports" / "baseline_val_report.md").exists()
    assert (tmp_path / "reports" / "figures" / "cm.png").exists()

    saved = json.loads(
        (tmp_path / "reports" / "baseline_val_metrics.json").read_text(encoding="utf-8")
    )
    assert saved["mlflow_run_id"] == metrics["mlflow_run_id"]


@pytest.mark.parametrize("forbidden", ["test", "golden"])
def test_baseline_refuses_holdout_splits(tmp_path: Path, forbidden: str) -> None:
    data_cfg_path, base_cfg_path = _setup_synthetic_project(tmp_path, eval_split=forbidden)
    with pytest.raises(ValueError, match="val"):
        train_and_evaluate(data_cfg_path, base_cfg_path, skip_mlflow=True)
