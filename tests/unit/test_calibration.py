"""CPU-only unit tests for temperature scaling, ECE, and per-class coverage tables."""

from __future__ import annotations

import numpy as np
import pytest

from docuflow.models.calibrate import (
    build_coverage_table,
    compute_ece,
    fit_temperature,
    negative_log_likelihood,
    softmax,
)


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


def test_softmax_rejects_nonpositive_temperature() -> None:
    with pytest.raises(ValueError, match="> 0"):
        softmax(np.zeros((2, 3)), temperature=0.0)
