"""Unit tests for Phase 5 drift-split, damage transforms, alert rule, and shadow summary."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw

from docuflow.monitoring.drift import (
    apply_damage,
    evaluate_drift_alert,
    split_val_deterministic,
)
from docuflow.monitoring.shadow import summarize_shadow_replay


def _sample_text_page() -> Image.Image:
    im = Image.fromarray(np.full((128, 128), 245, dtype=np.uint8), mode="L")
    draw = ImageDraw.Draw(im)
    for y in range(16, 112, 16):
        draw.rectangle([16, y, 112, y + 4], fill=20)
    return im


def test_split_val_deterministic_stratified_disjoint_and_forbids_holdout() -> None:
    rows = []
    for lbl in ("email", "letter", "memo"):
        for i in range(11):
            rows.append({"sample_id": f"{lbl}__{i}", "label": lbl, "split": "val"})
    df = pd.DataFrame(rows)
    ref1, chk1 = split_val_deterministic(df, seed=42)
    ref2, chk2 = split_val_deterministic(df, seed=42)

    assert list(ref1["sample_id"]) == list(ref2["sample_id"])
    assert list(chk1["sample_id"]) == list(chk2["sample_id"])
    assert set(ref1["sample_id"]).isdisjoint(set(chk1["sample_id"]))
    assert len(ref1) + len(chk1) == len(df)
    assert abs(len(ref1) - len(chk1)) <= 1

    for bad_split in ("test", "golden"):
        bad_df = df.copy()
        bad_df.loc[0, "split"] = bad_split
        with pytest.raises(ValueError, match="Forbidden split"):
            split_val_deterministic(bad_df, seed=42)


def test_apply_damage_is_deterministic_and_degrades_expected_direction() -> None:
    img = _sample_text_page()
    orig_mean = float(np.asarray(img, dtype=np.float32).mean())

    d_dark = apply_damage(img, "darken", 0.5, seed=42, index=0)
    assert float(np.asarray(d_dark, dtype=np.float32).mean()) < orig_mean * 0.6

    d_blur = apply_damage(img, "gaussian_blur", 3.0, seed=42, index=0)
    assert np.var(np.asarray(d_blur, dtype=np.float32)) < np.var(np.asarray(img, dtype=np.float32))

    n1 = np.asarray(apply_damage(img, "gaussian_noise", 20.0, seed=42, index=3))
    n2 = np.asarray(apply_damage(img, "gaussian_noise", 20.0, seed=42, index=3))
    assert np.array_equal(n1, n2)

    r1 = np.asarray(apply_damage(img, "rotation", 10.0, seed=42, index=0))
    assert r1.shape == (128, 128)


def test_evaluate_drift_alert_locked_boundaries() -> None:
    quiet = evaluate_drift_alert(
        image_drift_share=0.29,
        image_drift_share_threshold=0.30,
        confidence_drift_score=0.09,
        pred_label_drift_score=0.09,
        column_drift_threshold=0.10,
        quality_gate_reject_rate=0.05,
        quality_gate_reject_threshold=0.05,
    )
    assert quiet["overall_alert"] is False

    img_fire = evaluate_drift_alert(
        image_drift_share=0.30,
        image_drift_share_threshold=0.30,
        confidence_drift_score=0.01,
        pred_label_drift_score=0.01,
        column_drift_threshold=0.10,
        quality_gate_reject_rate=0.01,
        quality_gate_reject_threshold=0.05,
    )
    assert img_fire["image_dataset_alert"] is True
    assert img_fire["overall_alert"] is True

    qg_fire = evaluate_drift_alert(
        image_drift_share=0.0,
        image_drift_share_threshold=0.30,
        confidence_drift_score=0.0,
        pred_label_drift_score=0.0,
        column_drift_threshold=0.10,
        quality_gate_reject_rate=0.051,
        quality_gate_reject_threshold=0.05,
    )
    assert qg_fire["quality_gate_reject_alert"] is True
    assert qg_fire["overall_alert"] is True


def test_summarize_shadow_replay_compares_top_class_only() -> None:
    champ = pd.DataFrame(
        {
            "sample_id": ["a", "b", "c", "d"],
            "label": ["email", "letter", "memo", "form"],
            "top_class": ["email", "letter", "memo", "form"],
            "top_score": [0.95, 0.50, 0.88, 0.91],
            "latency_ms": [150.0, 160.0, 170.0, 180.0],
        }
    )
    cand = pd.DataFrame(
        {
            "sample_id": ["a", "b", "c", "d"],
            "top_class": ["email", "memo", "memo", "form"],
            "top_score": [0.40, 0.99, 0.55, 0.80],
            "latency_ms": [100.0, 110.0, 120.0, 130.0],
        }
    )
    out = summarize_shadow_replay(champ, cand, champion_version="v1", candidate_version="v3")
    assert out["compare_mode"] == "top_class_only"
    assert out["top_class_flip_count"] == 1
    assert out["top_class_agreement_rate"] == 0.75
    assert out["predicted_class_count_delta_cand_minus_champ"]["memo"] == 1
    assert out["predicted_class_count_delta_cand_minus_champ"]["letter"] == -1
