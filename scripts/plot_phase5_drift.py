"""Plot Phase 5 drift scores and quality-gate rejection rates from saved JSON (zero images)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    data = json.loads((REPO_ROOT / "reports/phase5_drift_report.json").read_text(encoding="utf-8"))
    thr = data["thresholds_locked_before_results"]
    results = data["scenarios"]
    labels = [r["scenario"] for r in results]
    x = np.arange(len(labels))

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    axes[0].plot(
        x,
        [r["image_drifted_columns_share"] for r in results],
        marker="o",
        label="Image drift share",
    )
    axes[0].axhline(
        thr["image_drift_share_threshold"],
        color="red",
        linestyle="--",
        label=f"Share thr ({thr['image_drift_share_threshold']})",
    )
    axes[0].plot(
        x,
        [r["quality_gate_rejected_rate"] for r in results],
        marker="s",
        label="Quality-gate reject rate",
    )
    axes[0].axhline(
        thr["quality_gate_reject_rate_alert_threshold"],
        color="orange",
        linestyle=":",
        label=f"QG thr ({thr['quality_gate_reject_rate_alert_threshold']})",
    )
    axes[0].set_ylabel("Share / Rate")
    axes[0].set_title("Phase 5 Drift Signals Across Clean & Damaged val_check_half (n=1,144)")
    axes[0].legend(loc="upper left")
    axes[0].grid(alpha=0.3)

    axes[1].bar(
        x - 0.18,
        [r["confidence_wasserstein"] for r in results],
        width=0.36,
        label="Confidence Wasserstein",
    )
    axes[1].bar(
        x + 0.18,
        [r["pred_label_js"] for r in results],
        width=0.36,
        label="Pred label JS",
    )
    axes[1].axhline(
        thr["column_drift_threshold"],
        color="red",
        linestyle="--",
        label=f"Col thr ({thr['column_drift_threshold']})",
    )
    axes[1].set_ylabel("Evidently Drift Score")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=35, ha="right")
    axes[1].legend(loc="upper left")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig_path = REPO_ROOT / "reports/figures/phase5_drift_scores.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Saved {fig_path}")


if __name__ == "__main__":
    main()
