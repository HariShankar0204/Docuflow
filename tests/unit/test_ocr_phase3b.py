"""Unit tests for Phase 3b Step 1 split integrity, locked bars, and OCR metrics."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest
import yaml
from PIL import Image, ImageDraw

from docuflow.ocr.compare_ocr_dev import (
    exact_alnum_present,
    normalized_field_present,
    select_ocr_winner,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_TEXT_COLUMNS = {"company", "date", "address", "total", "text", "ocr_text"}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_phase3b_config_bars_locked() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs/phase3b.yaml").read_text(encoding="utf-8"))
    bar = cfg["step1_ocr"]["winner_bar"]
    assert bar["min_gain_over_tesseract_raw_pts"] == 5.0
    assert bar["allow_three_of_four_route"] is False
    assert bar["do_not_loosen"] is True
    assert cfg["honesty_notes"]["sroie_test_do_not_inspect_errors"] is True
    assert cfg["honesty_notes"]["extract_stays_always_review"] is True
    assert cfg["honesty_notes"]["classifier_and_gate_unchanged"] is True
    assert "favours them" in cfg["honesty_notes"]["old_rules_dev_bias"]

    s2 = cfg["step2_layout_model"]["bars_vs_unchanged_rules_on_dev"]
    assert s2["min_all_4_normalized_correct_gain_pts"] == 15.0
    assert s2["max_single_field_normalized_drop_pts"] == 2.0
    assert s2["max_model_size_mb"] == 600.0
    assert s2["max_end_to_end_cpu_p95_ms"] == 3000.0
    assert s2["max_finetune_minutes"] == 45


def test_sroie_train_dev_manifests_disjoint_and_text_free() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs/phase3b.yaml").read_text(encoding="utf-8"))
    split_cfg = cfg["sroie_split"]
    train_path = REPO_ROOT / split_cfg["train_manifest"]
    dev_path = REPO_ROOT / split_cfg["dev_manifest"]

    assert _sha256(train_path) == split_cfg["train_manifest_sha256"]
    assert _sha256(dev_path) == split_cfg["dev_manifest_sha256"]

    train_df = pd.read_csv(train_path, dtype=str)
    dev_df = pd.read_csv(dev_path, dtype=str)
    assert len(train_df) == 501
    assert len(dev_df) == 125
    assert len(train_df) + len(dev_df) == 626
    assert FORBIDDEN_TEXT_COLUMNS.isdisjoint(set(train_df.columns))
    assert FORBIDDEN_TEXT_COLUMNS.isdisjoint(set(dev_df.columns))
    assert set(train_df["image_file"]).isdisjoint(set(dev_df["image_file"]))
    assert set(train_df["group_id"]).isdisjoint(set(dev_df["group_id"]))
    assert set(train_df["sha256"]).isdisjoint(set(dev_df["sha256"]))


def test_presence_helpers() -> None:
    lines = ["ACME MART SDN. BHD.", "NO 12, JALAN ABC", "12/05/2018", "TOTAL RM 18.5"]
    assert exact_alnum_present("ACME MART SDN BHD", lines) is True
    assert exact_alnum_present("OTHER STORE", lines) is False
    assert normalized_field_present("date", "12-05-2018", lines) is True
    assert normalized_field_present("date", "13/05/2018", lines) is False
    assert normalized_field_present("total", "18.50", ["TOTAL RM 18.50"]) is True
    assert normalized_field_present("total", "19.00", ["TOTAL RM 18.50"]) is False
    assert normalized_field_present("address", "NO 12, JALAN ABC", lines) is True


def test_select_ocr_winner_strict_5pt_bar() -> None:
    below = {
        "tesseract_raw": {"weighted_exact_alnum_rate": 0.7000},
        "tesseract_cleanup": {"weighted_exact_alnum_rate": 0.7499},
    }
    res_below = select_ocr_winner(below, min_gain_pts=5.0)
    assert res_below["bar_passed"] is False
    assert res_below["selected_engine"] == "tesseract_raw"
    assert res_below["allow_three_of_four_route"] is False

    at_bar = {
        "tesseract_raw": {"weighted_exact_alnum_rate": 0.7000},
        "rapidocr_ppocr": {"weighted_exact_alnum_rate": 0.7500},
    }
    res_at = select_ocr_winner(at_bar, min_gain_pts=5.0)
    assert res_at["bar_passed"] is True
    assert res_at["selected_engine"] == "rapidocr_ppocr"


def test_opencv_cleanup_smoke() -> None:
    pytest.importorskip("cv2")
    from docuflow.ocr.ocr_engines import preprocess_document_opencv

    im = Image.new("RGB", (400, 120), (245, 245, 245))
    draw = ImageDraw.Draw(im)
    draw.text((20, 40), "TEST 12.34", fill=(20, 20, 20))
    out = preprocess_document_opencv(im, max_side=2400)
    assert out.mode == "L"
    assert out.size == (400, 120)


def test_rapidocr_engine_smoke() -> None:
    pytest.importorskip("rapidocr")
    from docuflow.ocr.ocr_engines import run_rapidocr_engine

    im = Image.new("RGB", (400, 120), (255, 255, 255))
    lines, boxes, scores, lat = run_rapidocr_engine(im, max_side=2400)
    assert isinstance(lines, list)
    assert isinstance(boxes, list)
    assert isinstance(scores, list)
    assert lat >= 0.0


def test_select_speed_accuracy_winner_strict_rules() -> None:
    from docuflow.ocr.sweep_rapidocr_dev import select_speed_accuracy_winner

    configs = {
        "too_slow": {
            "weighted_exact_alnum_rate": 0.9500,
            "latency_ms": {"p95": 2500.0},
        },
        "too_weak": {
            "weighted_exact_alnum_rate": 0.7759,
            "latency_ms": {"p95": 500.0},
        },
        "good_fast": {
            "weighted_exact_alnum_rate": 0.8500,
            "latency_ms": {"p95": 900.0},
        },
        "best_qualifying": {
            "weighted_exact_alnum_rate": 0.9160,
            "latency_ms": {"p95": 1764.9},
        },
    }
    res = select_speed_accuracy_winner(
        configs,
        baseline_rate=0.7260,
        min_gain_pts=5.0,
        max_p95_ms=2500.0,
    )
    assert res["any_config_meets_both"] is True
    assert res["selected_config"] == "best_qualifying"
    assert res["candidates"]["too_slow"]["passes_latency_limit"] is False
    assert res["candidates"]["too_weak"]["passes_accuracy_bar"] is False

    none_pass = select_speed_accuracy_winner(
        {"slow": {"weighted_exact_alnum_rate": 0.92, "latency_ms": {"p95": 2600.0}}},
        baseline_rate=0.7260,
        min_gain_pts=5.0,
        max_p95_ms=2500.0,
    )
    assert none_pass["any_config_meets_both"] is False
    assert none_pass["selected_config"] is None
