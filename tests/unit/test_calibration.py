"""CPU-only unit tests for temperature scaling, ECE, and true/predicted-class coverage tables."""

from __future__ import annotations

import numpy as np
import pytest

from docuflow.models.calibrate import (
    apply_routing_rules,
    build_coverage_table,
    build_predicted_class_table,
    compute_ece,
    find_lowest_threshold,
    fit_temperature,
    negative_log_likelihood,
    softmax,
)
from docuflow.utils.config import load_yaml


def test_temperature_scaling_improves_overconfident_nll_and_ece() -> None:
    rng = np.random.default_rng(7)
    n, k = 400, 4
    labels = rng.integers(0, k, size=n)
    logits = rng.normal(0.0, 1.0, size=(n, k))
    logits[np.arange(n), labels] += 1.5
    # Artificially make logits over-confident by scaling up 4x.
    overconf_logits = logits * 4.0

    nll_before = negative_log_likelihood(overconf_logits, labels, temperature=1.0)
    ece_before, _ = compute_ece(softmax(overconf_logits, 1.0), labels, n_bins=15)

    t = fit_temperature(overconf_logits, labels)
    assert t > 1.5
    nll_after = negative_log_likelihood(overconf_logits, labels, temperature=t)
    ece_after, _ = compute_ece(softmax(overconf_logits, t), labels, n_bins=15)

    assert nll_after < nll_before
    assert ece_after < ece_before


def test_coverage_table_includes_per_class_metrics() -> None:
    classes = ["a", "b"]
    # Class a: 2 confident correct. Class b: 1 confident wrong, 1 low-confidence correct.
    probs = np.array(
        [
            [0.95, 0.05],
            [0.85, 0.15],
            [0.92, 0.08],
            [0.45, 0.55],
        ],
        dtype=np.float64,
    )
    labels = np.array([0, 0, 1, 1], dtype=np.int64)
    rows = build_coverage_table(probs, labels, classes=classes, thresholds=[0.50, 0.90])

    r90 = rows[1]
    assert r90["auto_count"] == 2
    assert r90["coverage"] == pytest.approx(0.5)
    assert r90["auto_accuracy"] == pytest.approx(0.5)
    assert r90["wrong_auto_count"] == 1
    assert r90["per_class"]["a"]["coverage"] == pytest.approx(0.5)
    assert r90["per_class"]["a"]["auto_accuracy"] == pytest.approx(1.0)
    assert r90["per_class"]["b"]["coverage"] == pytest.approx(0.5)
    assert r90["per_class"]["b"]["auto_accuracy"] == pytest.approx(0.0)


def test_find_lowest_threshold_and_predicted_class_table() -> None:
    classes = ["a", "b"]
    # Predicted class "a" gets 3 items: 0.95 (right), 0.85 (right), 0.80 (wrong).
    # Predicted class "b" gets 1 item: 0.70 (right).
    probs = np.array(
        [
            [0.95, 0.05],
            [0.85, 0.15],
            [0.80, 0.20],
            [0.30, 0.70],
        ],
        dtype=np.float64,
    )
    labels = np.array([0, 0, 1, 1], dtype=np.int64)

    res = find_lowest_threshold(probs, labels, target_auto_accuracy=0.95, grid=[0.70, 0.80, 0.85])
    assert res["lowest_match"] is not None
    assert res["lowest_match"]["threshold"] == pytest.approx(0.85)  # type: ignore[index]
    assert res["lowest_match"]["auto_count"] == 2  # type: ignore[index]
    assert res["stays_above_target_for_all_higher"] is True

    pred_rows = build_predicted_class_table(probs, labels, classes=classes, threshold=0.85)
    row_a = pred_rows[0]
    row_b = pred_rows[1]
    assert row_a["predicted_class"] == "a"
    assert row_a["pred_total"] == 3
    assert row_a["auto_count"] == 2
    assert row_a["review_count"] == 1
    assert row_a["coverage"] == pytest.approx(2 / 3, abs=1e-4)
    assert row_a["wrong_auto_count"] == 0
    assert row_a["auto_accuracy"] == pytest.approx(1.0)
    assert row_a["true_support"] == 2

    assert row_b["predicted_class"] == "b"
    assert row_b["pred_total"] == 1
    assert row_b["auto_count"] == 0
    assert row_b["review_count"] == 1
    assert row_b["coverage"] == pytest.approx(0.0)
    assert row_b["auto_accuracy"] is None
    assert row_b["true_support"] == 2


def test_apply_routing_rules_forces_configured_classes_to_review() -> None:
    classes = ["advertisement", "budget", "form", "invoice", "resume"]
    probs = np.array(
        [
            [0.95, 0.01, 0.01, 0.01, 0.02],  # advertisement, high conf -> auto
            [0.01, 0.99, 0.00, 0.00, 0.00],  # budget, 0.99 -> always review
            [0.00, 0.00, 0.98, 0.01, 0.01],  # form, 0.98 -> always review
            [0.00, 0.01, 0.00, 0.97, 0.02],  # invoice, 0.97 -> always review
            [0.10, 0.05, 0.05, 0.05, 0.75],  # resume, below 0.84 -> low_confidence
        ],
        dtype=np.float64,
    )
    auto_mask, reasons = apply_routing_rules(
        probs,
        classes=classes,
        threshold=0.84,
        always_review_predicted_classes=["form", "invoice", "budget"],
    )
    assert auto_mask.tolist() == [True, False, False, False, False]
    assert reasons == [
        None,
        "always_review_class",
        "always_review_class",
        "always_review_class",
        "low_confidence",
    ]

    with pytest.raises(ValueError, match="Unknown always_review_predicted_classes"):
        apply_routing_rules(
            probs,
            classes=classes,
            threshold=0.84,
            always_review_predicted_classes=["receipt"],
        )


def test_phase2_config_locks_val_routing_rules() -> None:
    cfg = load_yaml("configs/phase2.yaml")
    cal = cfg["calibration"]
    assert cal["chosen_threshold"] == pytest.approx(0.84)
    assert cal["temperature"] == pytest.approx(1.163965)
    assert cal["always_review_predicted_classes"] == ["form", "invoice", "budget"]
    assert cal["decision_split"] == "val"


def test_softmax_rejects_nonpositive_temperature() -> None:
    with pytest.raises(ValueError, match="> 0"):
        softmax(np.zeros((2, 3)), temperature=0.0)
