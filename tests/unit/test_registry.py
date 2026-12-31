"""Unit tests for Phase 4 MLflow alias helpers and baked model metadata serving."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from docuflow.models.registry import build_model_metadata, set_model_alias
from docuflow.serving.app import create_app
from docuflow.utils.config import load_yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_build_model_metadata_matches_locked_configs() -> None:
    cfg4 = load_yaml(REPO_ROOT / "configs/phase4.yaml")
    cfg2 = load_yaml(REPO_ROOT / cfg4["phase2_config"])
    cfg3 = load_yaml(REPO_ROOT / cfg4["phase3_config"])

    meta = build_model_metadata(
        model_name="docuflow-classifier",
        registry_version=1,
        model_version_label="phase2-effnetb0-320-v1",
        mlflow_run_id="89e72eb51c5f42adaafdc4ff099cec97",
        model_sha256="a" * 64,
        phase2_cfg=cfg2,
        phase3_cfg=cfg3,
        alias="champion",
    )
    assert meta["registry_version"] == 1
    assert meta["model_version"] == "phase2-effnetb0-320-v1"
    assert meta["alias_at_export"] == "champion"
    assert meta["image_size"] == 320
    assert meta["resize_mode"] == "stretch"
    assert meta["temperature"] == 1.163965
    assert meta["chosen_threshold"] == 0.84
    assert meta["always_review_predicted_classes"] == ["form", "invoice", "budget"]
    assert meta["ocr_rules_version"] == "sroie-tesseract-rules-v1"


def test_set_model_alias_rejects_deprecated_stage_names() -> None:
    for bad in ("production", "staging", "archived"):
        with pytest.raises(ValueError, match="Unsupported alias"):
            set_model_alias(REPO_ROOT / "configs/phase4.yaml", bad, 1)


def test_app_fails_closed_when_baked_model_meta_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCUFLOW_MODEL_META_PATH", "/tmp/does-not-exist-model-meta.json")
    app = create_app(
        phase3_config=REPO_ROOT / "configs/phase3.yaml",
        classifier=None,
        engine=None,
        load_defaults=True,
    )
    client = TestClient(app)
    resp = client.get("/ready")
    assert resp.status_code == 503
    body = resp.json()
    assert body["model_loaded"] is False
    assert body["model_version"] == "unloaded"


def test_app_reads_model_version_from_baked_meta_and_rejects_bad_sha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_file = tmp_path / "best.keras"
    model_file.write_bytes(b"not-a-real-model")
    meta_file = tmp_path / "model_meta.json"
    meta_file.write_text(
        json.dumps(
            {
                "model_version": "test-baked-m99",
                "ocr_rules_version": "sroie-tesseract-rules-v1",
                "image_size": 320,
                "resize_mode": "stretch",
                "temperature": 1.163965,
                "chosen_threshold": 0.84,
                "always_review_predicted_classes": ["form", "invoice", "budget"],
                "model_sha256": "0" * 64,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DOCUFLOW_MODEL_META_PATH", str(meta_file))
    app = create_app(
        phase3_config=REPO_ROOT / "configs/phase3.yaml",
        classifier=None,
        engine=None,
        load_defaults=True,
    )
    client = TestClient(app)
    resp = client.get("/ready")
    assert resp.status_code == 503
    body = resp.json()
    assert body["model_loaded"] is False
    assert body["model_version"] == "test-baked-m99"
