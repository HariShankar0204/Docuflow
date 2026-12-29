"""Temperature scaling, ECE, reliability diagram, and overall/per-class coverage tables.

Pure NumPy/SciPy/Matplotlib (no TensorFlow import) so it runs and tests cleanly in CPU-only CI.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, f1_score

from docuflow.utils.config import load_yaml


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax of logits divided by temperature > 0."""
    if temperature <= 0.0:
        raise ValueError(f"Temperature must be > 0, got {temperature}")
    scaled = logits.astype(np.float64) / float(temperature)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return (exp / np.sum(exp, axis=1, keepdims=True)).astype(np.float64)


def negative_log_likelihood(
    logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0
) -> float:
    """Mean multi-class negative log-likelihood (cross-entropy)."""
    probs = softmax(logits, temperature=temperature)
    idx = np.arange(len(labels))
    chosen = np.clip(probs[idx, labels], 1e-12, 1.0)
    return float(-np.mean(np.log(chosen)))


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 minimizing NLL on validation logits."""
    res = minimize_scalar(
        lambda log_t: negative_log_likelihood(logits, labels, temperature=float(np.exp(log_t))),
        bounds=(np.log(0.05), np.log(20.0)),
        method="bounded",
    )
    return float(np.exp(res.x))


def compute_ece(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> tuple[float, list[dict[str, float | int]]]:
    """Compute Expected Calibration Error (equal-width bins over max probability)."""
    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    bins: list[dict[str, float | int]] = []
    n = len(labels)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (
            (confidences >= lo) & (confidences <= hi)
            if b == 0
            else (confidences > lo) & (confidences <= hi)
        )
        count = int(mask.sum())
        if count == 0:
            bins.append(
                {
                    "bin_low": float(lo),
                    "bin_high": float(hi),
                    "count": 0,
                    "avg_conf": 0.0,
                    "avg_acc": 0.0,
                }
            )
            continue
        avg_conf = float(np.mean(confidences[mask]))
        avg_acc = float(np.mean(correct[mask]))
        ece += (count / n) * abs(avg_acc - avg_conf)
        bins.append(
            {
                "bin_low": float(lo),
                "bin_high": float(hi),
                "count": count,
                "avg_conf": avg_conf,
                "avg_acc": avg_acc,
            }
        )
    return float(ece), bins


def save_reliability_diagram(
    bins_before: list[dict[str, float | int]],
    bins_after: list[dict[str, float | int]],
    ece_before: float,
    ece_after: float,
    temperature: float,
    out_path: Path,
) -> None:
    """Plot reliability diagrams before and after temperature scaling (no dataset images)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
    for ax, bins, title, color in (
        (axes[0], bins_before, f"Before Scaling (ECE={ece_before:.4f})", "#d95f02"),
        (
            axes[1],
            bins_after,
            f"After Scaling T={temperature:.3f} (ECE={ece_after:.4f})",
            "#1b9e77",
        ),
    ):
        centers = [(float(b["bin_low"]) + float(b["bin_high"])) / 2.0 for b in bins]
        widths = [float(b["bin_high"]) - float(b["bin_low"]) for b in bins]
        accs = [float(b["avg_acc"]) for b in bins]
        counts = [int(b["count"]) for b in bins]
        ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1.2, label="Perfect calibration")
        non_empty = [i for i, c in enumerate(counts) if c > 0]
        ax.bar(
            [centers[i] for i in non_empty],
            [accs[i] for i in non_empty],
            width=[widths[i] * 0.9 for i in non_empty],
            alpha=0.8,
            color=color,
            edgecolor="black",
            linewidth=0.5,
            label="Observed accuracy",
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("Confidence")
        ax.set_title(title, fontsize=10)
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Accuracy")
    fig.suptitle("Validation Reliability Diagram (Temperature Scaling)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def build_coverage_table(
    probs: np.ndarray,
    labels: np.ndarray,
    classes: list[str],
    thresholds: list[float],
) -> list[dict[str, object]]:
    """Compute overall and per-class coverage & auto-accuracy at each confidence threshold."""
    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    n_total = len(labels)
    rows: list[dict[str, object]] = []

    for thr in thresholds:
        mask = confidences >= float(thr)
        auto_n = int(mask.sum())
        coverage = float(auto_n / n_total) if n_total else 0.0
        review_rate = 1.0 - coverage
        if auto_n > 0:
            auto_acc = float(accuracy_score(labels[mask], preds[mask]))
            auto_f1 = float(
                f1_score(
                    labels[mask],
                    preds[mask],
                    labels=list(range(len(classes))),
                    average="macro",
                    zero_division=0,
                )
            )
            wrong_auto = int(np.sum(preds[mask] != labels[mask]))
        else:
            auto_acc = None
            auto_f1 = None
            wrong_auto = 0

        per_class: dict[str, dict[str, float | int | None]] = {}
        for c_idx, cls in enumerate(classes):
            c_mask = labels == c_idx
            c_total = int(c_mask.sum())
            c_auto = c_mask & mask
            c_auto_n = int(c_auto.sum())
            c_cov = float(c_auto_n / c_total) if c_total else 0.0
            c_acc = float(np.mean(preds[c_auto] == labels[c_auto])) if c_auto_n > 0 else None
            per_class[cls] = {
                "support": c_total,
                "auto_count": c_auto_n,
                "coverage": round(c_cov, 4),
                "auto_accuracy": round(c_acc, 4) if c_acc is not None else None,
            }

        rows.append(
            {
                "threshold": round(float(thr), 2),
                "auto_count": auto_n,
                "total_count": n_total,
                "coverage": round(coverage, 4),
                "review_rate": round(review_rate, 4),
                "auto_accuracy": round(auto_acc, 4) if auto_acc is not None else None,
                "auto_macro_f1": round(auto_f1, 4) if auto_f1 is not None else None,
                "wrong_auto_count": wrong_auto,
                "per_class": per_class,
            }
        )
    return rows


def write_calibration_markdown(
    report: dict[str, object], out_path: Path, classes: list[str]
) -> None:
    """Write readable overall + per-class coverage vs accuracy table."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Phase 2 Calibration & Coverage Report (`val` only) — `{report['experiment']}`",
        "",
        f"- **Temperature `T`:** `{report['temperature']:.4f}`",
        f"- **NLL before / after:** `{report['nll_before']:.4f}` → `{report['nll_after']:.4f}`",
        f"- **ECE before / after ({report['n_bins']} bins):** "
        f"`{report['ece_before']:.4f}` → `{report['ece_after']:.4f}`",
        f"- **Full `val` accuracy / macro-F1:** "
        f"`{report['val_accuracy']:.4f}` / `{report['val_macro_f1']:.4f}`",
        f"- **Val manifest SHA-256:** `{report['val_manifest_sha256']}`",
        "- **Reliability diagram:** `reports/figures/phase2_reliability_diagram.png`",
        "",
        "## Overall Coverage vs Accuracy (`val`)",
        "",
        "| Threshold | Auto Count | Coverage | Review Rate | Auto Accuracy | "
        "Auto Macro-F1 | Wrong Auto |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rows: list[dict[str, object]] = report["coverage_table"]  # type: ignore[assignment]
    for r in rows:
        acc_str = f"{r['auto_accuracy']:.4f}" if r["auto_accuracy"] is not None else "—"
        f1_str = f"{r['auto_macro_f1']:.4f}" if r["auto_macro_f1"] is not None else "—"
        lines.append(
            f"| {r['threshold']:.2f} | {r['auto_count']}/{r['total_count']} | "
            f"{r['coverage']:.2%} | {r['review_rate']:.2%} | {acc_str} | {f1_str} | "
            f"{r['wrong_auto_count']} |"
        )

    lines.extend(["", "## Per-Class Coverage & Auto Accuracy (`val`, `cov / acc`)", ""])
    header = "| Class | " + " | ".join(f"{r['threshold']:.2f}" for r in rows) + " |"
    sep = "|---|" + "|".join("---:" for _ in rows) + "|"
    lines.extend([header, sep])
    for cls in classes:
        cells = []
        for r in rows:
            pc = r["per_class"][cls]  # type: ignore[index]
            cov = f"{pc['coverage']:.0%}"
            acc = f"{pc['auto_accuracy']:.0%}" if pc["auto_accuracy"] is not None else "—"
            cells.append(f"{cov} / {acc}")
        lines.append(f"| {cls} | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "*Threshold is NOT locked yet. Choose your accuracy target from this table before "
            "scoring `test` and OOD once. `golden` remains untouched.*",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_calibration(
    phase2_config: str | Path,
    experiment: str,
) -> dict[str, object]:
    """Fit temperature T on saved val logits, compute ECE & overall/per-class coverage table."""
    cfg = load_yaml(phase2_config)
    data_cfg = load_yaml(cfg["data"]["data_config"])
    classes = list(data_cfg["dataset"]["classes"])

    art_dir = Path(cfg["paths"]["artifacts_root"]) / experiment
    logits = np.load(art_dir / "val_logits.npy")
    labels = np.load(art_dir / "val_labels.npy")

    n_bins = int(cfg["calibration"]["n_bins"])
    thresholds = [float(t) for t in cfg["calibration"]["thresholds"]]

    probs_before = softmax(logits, temperature=1.0)
    nll_before = negative_log_likelihood(logits, labels, temperature=1.0)
    ece_before, bins_before = compute_ece(probs_before, labels, n_bins=n_bins)

    temperature = fit_temperature(logits, labels)
    probs_after = softmax(logits, temperature=temperature)
    nll_after = negative_log_likelihood(logits, labels, temperature=temperature)
    ece_after, bins_after = compute_ece(probs_after, labels, n_bins=n_bins)

    preds = np.argmax(probs_after, axis=1)
    val_acc = float(accuracy_score(labels, preds))
    val_f1 = float(
        f1_score(labels, preds, labels=list(range(len(classes))), average="macro", zero_division=0)
    )

    rel_path = Path(cfg["paths"]["figures_dir"]) / "phase2_reliability_diagram.png"
    save_reliability_diagram(bins_before, bins_after, ece_before, ece_after, temperature, rel_path)

    coverage_table = build_coverage_table(
        probs_after, labels, classes=classes, thresholds=thresholds
    )

    # Save calibrated val probabilities for local error analysis.
    np.save(art_dir / "val_probs_calibrated.npy", probs_after.astype(np.float32))

    report: dict[str, object] = {
        "experiment": experiment,
        "temperature": temperature,
        "n_bins": n_bins,
        "nll_before": nll_before,
        "nll_after": nll_after,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "val_accuracy": val_acc,
        "val_macro_f1": val_f1,
        "val_manifest_sha256": cfg["data"]["expected_manifest_sha256"]["val"],
        "coverage_table": coverage_table,
    }
    json_out = Path(cfg["paths"]["reports_dir"]) / "phase2_calibration_val.json"
    md_out = Path(cfg["paths"]["reports_dir"]) / "phase2_calibration_val.md"
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_calibration_markdown(report, md_out, classes=classes)

    print(
        f"Calibration complete ({experiment}): T={temperature:.4f}, "
        f"ECE {ece_before:.4f} -> {ece_after:.4f}, NLL {nll_before:.4f} -> {nll_after:.4f}"
    )
    print(f"Saved -> {json_out}, {md_out}, {rel_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate val logits and build coverage table.")
    parser.add_argument("--config", default="configs/phase2.yaml")
    parser.add_argument("--experiment", required=True)
    args = parser.parse_args()
    run_calibration(args.config, experiment=args.experiment)


if __name__ == "__main__":
    main()
