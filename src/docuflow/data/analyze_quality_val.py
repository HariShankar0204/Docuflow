"""Derive candidate Phase 3 image-quality gate limits from `val` ONLY (never `test`/`golden`).

Reports metric distributions, candidate quantile bounds, how many `val` pages each candidate
sends to review, and how those bounds interact with the locked Phase 2 `val` routing rules.
Does NOT lock configs/phase3.yaml — user approves thresholds first.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from docuflow.data.quality import compute_extended_quality_stats, evaluate_quality_gate
from docuflow.models.calibrate import apply_routing_rules
from docuflow.utils.config import file_sha256, load_yaml

METRICS = (
    "width",
    "height",
    "blur_laplacian_var",
    "brightness_mean",
    "brightness_std",
    "near_white_ratio",
    "near_black_ratio",
    "ink_ratio",
)


def _percentiles(values: np.ndarray) -> dict[str, float]:
    qs = [0.0, 0.5, 1.0, 2.0, 5.0, 25.0, 50.0, 75.0, 95.0, 98.0, 99.0, 99.5, 100.0]
    labels = [
        "min",
        "p0.5",
        "p1",
        "p2",
        "p5",
        "p25",
        "p50",
        "p75",
        "p95",
        "p98",
        "p99",
        "p99.5",
        "max",
    ]
    return {k: round(float(np.percentile(values, q)), 4) for k, q in zip(labels, qs, strict=True)}


def _candidate_bounds(
    df: pd.DataFrame,
    low_q: float,
    high_q: float,
    min_dim: int = 200,
) -> dict[str, float | int]:
    """Compute quantile-based scan quality bounds on `val`; keep sensible low-res pixel floor."""
    return {
        "min_width": min_dim,
        "min_height": min_dim,
        "min_blur_laplacian_var": round(float(np.percentile(df["blur_laplacian_var"], low_q)), 2),
        "min_brightness_mean": round(float(np.percentile(df["brightness_mean"], low_q)), 2),
        "max_brightness_mean": round(float(np.percentile(df["brightness_mean"], high_q)), 2),
        "min_brightness_std": round(float(np.percentile(df["brightness_std"], low_q)), 2),
        "max_near_white_ratio": round(float(np.percentile(df["near_white_ratio"], high_q)), 4),
        "max_near_black_ratio": round(float(np.percentile(df["near_black_ratio"], high_q)), 4),
    }


def _evaluate_candidate(
    name: str,
    bounds: dict[str, float | int],
    stats_rows: list[dict[str, float | int]],
    auto_mask: np.ndarray,
    correct_mask: np.ndarray,
    sample_ids: list[str],
    degraded_auto_ids: set[str],
) -> dict[str, object]:
    flag_counts: Counter[str] = Counter()
    flagged_mask = np.zeros(len(stats_rows), dtype=bool)
    caught_degraded: list[str] = []

    for i, st in enumerate(stats_rows):
        flags = evaluate_quality_gate(st, bounds)
        if flags:
            flagged_mask[i] = True
            for f in flags:
                flag_counts[f] += 1
            if sample_ids[i] in degraded_auto_ids:
                caught_degraded.append(sample_ids[i])

    # Cross-tab with locked Phase 2 `val` auto predictions.
    auto_correct_pushed = int(np.sum(auto_mask & correct_mask & flagged_mask))
    auto_wrong_caught = int(np.sum(auto_mask & (~correct_mask) & flagged_mask))
    remaining_auto = auto_mask & (~flagged_mask)
    rem_auto_n = int(remaining_auto.sum())
    rem_wrong_n = int(np.sum(remaining_auto & (~correct_mask)))
    rem_acc = (rem_auto_n - rem_wrong_n) / rem_auto_n if rem_auto_n else None

    return {
        "profile": name,
        "bounds": bounds,
        "val_flagged_count": int(flagged_mask.sum()),
        "val_total": len(stats_rows),
        "val_flagged_rate": round(float(flagged_mask.mean()), 4),
        "flag_counts": dict(flag_counts.most_common()),
        "auto_correct_pushed_to_review": auto_correct_pushed,
        "auto_wrong_caught": auto_wrong_caught,
        "caught_error_analysis_blank_sparse_ids": sorted(caught_degraded),
        "caught_error_analysis_blank_sparse_count": len(caught_degraded),
        "combined_auto_count": rem_auto_n,
        "combined_coverage": round(rem_auto_n / len(stats_rows), 4),
        "combined_wrong_auto_count": rem_wrong_n,
        "combined_auto_accuracy": round(rem_acc, 4) if rem_acc is not None else None,
    }


def _save_plots(df: pd.DataFrame, balanced_bounds: dict[str, float | int], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    panels = [
        ("blur_laplacian_var", "Blur (Laplacian var)", "min_blur_laplacian_var", True),
        ("brightness_mean", "Brightness Mean", "min_brightness_mean", False),
        ("brightness_std", "Contrast (Brightness Std)", "min_brightness_std", False),
        ("near_white_ratio", "Near-White Ratio (>=245)", "max_near_white_ratio", False),
        ("near_black_ratio", "Near-Black Ratio (<=15)", "max_near_black_ratio", False),
        ("ink_ratio", "Ink Ratio (<200)", None, False),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.8))
    for ax, (col, title, bound_key, use_log) in zip(axes.flat, panels, strict=True):
        vals = df[col].to_numpy(dtype=np.float64)
        if use_log:
            vals = np.log10(np.clip(vals, 1e-2, None))
            ax.hist(vals, bins=40, color="#4c78a8", alpha=0.8)
            ax.set_xlabel("log10(value)")
            if bound_key is not None:
                b = float(balanced_bounds[bound_key])
                ax.axvline(np.log10(max(b, 1e-2)), color="red", linestyle="--", label=f"p1={b:g}")
                ax.legend(fontsize=8)
        else:
            ax.hist(vals, bins=40, color="#4c78a8", alpha=0.8)
            if bound_key is not None:
                b = float(balanced_bounds[bound_key])
                ax.axvline(b, color="red", linestyle="--", label=f"p1/p99={b:g}")
                if col == "brightness_mean":
                    bh = float(balanced_bounds["max_brightness_mean"])
                    ax.axvline(bh, color="red", linestyle="--", label=f"p99={bh:g}")
                ax.legend(fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.2)
    fig.suptitle("Phase 3 Quality Metrics Distribution (`val` only, n=2,288)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def run_analysis(phase3_config: str | Path) -> dict[str, object]:
    cfg3 = load_yaml(phase3_config)
    cfg2 = load_yaml(cfg3["phase2_config"])
    data_cfg = load_yaml(cfg2["data"]["data_config"])

    val_manifest = Path(str(data_cfg["paths"]["val_manifest"]))
    expected_val_sha = str(cfg2["data"]["expected_manifest_sha256"]["val"])
    actual_val_sha = file_sha256(val_manifest)
    if actual_val_sha != expected_val_sha:
        raise RuntimeError(
            f"val.csv SHA-256 mismatch: expected {expected_val_sha}, got {actual_val_sha}"
        )

    raw_dir = Path(str(data_cfg["paths"]["raw_dir"]))
    classes = list(data_cfg["dataset"]["classes"])
    val_df = pd.read_csv(val_manifest)
    sample_ids = [
        str(val_df["sample_id"].iloc[i]) if "sample_id" in val_df.columns else Path(str(r)).stem
        for i, r in enumerate(val_df["rel_path"])
    ]

    stats_rows: list[dict[str, float | int]] = []
    for rel in val_df["rel_path"]:
        with Image.open(raw_dir / str(rel)) as im:
            im.load()
            stats_rows.append(compute_extended_quality_stats(im))
    stats_df = pd.DataFrame(stats_rows)

    # Load locked Phase 2 `val` predictions to measure coverage/error interaction.
    art_dir = Path(str(cfg2["paths"]["artifacts_root"])) / str(
        cfg2["calibration"]["chosen_model_experiment"]
    )
    probs = np.load(art_dir / "val_probs_calibrated.npy")
    labels = np.load(art_dir / "val_labels.npy")
    preds = np.argmax(probs, axis=1)
    correct_mask = preds == labels
    auto_mask, _ = apply_routing_rules(
        probs,
        classes=classes,
        threshold=float(cfg2["calibration"]["chosen_threshold"]),
        always_review_predicted_classes=list(
            cfg2["calibration"]["always_review_predicted_classes"]
        ),
    )

    err_json = Path("reports/phase2_error_analysis_val.json")
    degraded_auto_ids: set[str] = set()
    if err_json.exists():
        err_data = json.loads(err_json.read_text(encoding="utf-8"))
        for item in err_data.get("items", []):
            if item.get("route") == "AUTO" and item.get("category") in (
                "blank_or_degraded_scan",
                "sparse_or_minimal_page",
            ):
                degraded_auto_ids.add(str(item["doc_id"]))

    dist_summary = {m: _percentiles(stats_df[m].to_numpy(dtype=np.float64)) for m in METRICS}

    candidates = [
        ("conservative_p0.5_p99.5", _candidate_bounds(stats_df, 0.5, 99.5, min_dim=200)),
        ("balanced_p1_p99", _candidate_bounds(stats_df, 1.0, 99.0, min_dim=200)),
        ("strict_p2_p98", _candidate_bounds(stats_df, 2.0, 98.0, min_dim=200)),
    ]
    eval_results = [
        _evaluate_candidate(
            name, bounds, stats_rows, auto_mask, correct_mask, sample_ids, degraded_auto_ids
        )
        for name, bounds in candidates
    ]

    fig_path = Path(str(cfg3["paths"]["figures_dir"])) / "phase3_quality_val_dists.png"
    _save_plots(stats_df, candidates[1][1], fig_path)

    base_auto_n = int(auto_mask.sum())
    base_wrong_n = int(np.sum(auto_mask & (~correct_mask)))
    report: dict[str, object] = {
        "split": "val",
        "val_manifest_sha256": actual_val_sha,
        "val_total": int(len(val_df)),
        "note_phase2_test_excludes_gate": (
            "Phase 2 test numbers (0.7362 macro-F1, 35.87% coverage, 0.9693 auto-acc) "
            "do NOT include this Phase 3 image-quality gate."
        ),
        "baseline_val_without_quality_gate": {
            "auto_count": base_auto_n,
            "coverage": round(base_auto_n / len(val_df), 4),
            "wrong_auto_count": base_wrong_n,
            "auto_accuracy": round((base_auto_n - base_wrong_n) / base_auto_n, 4),
            "degraded_or_sparse_auto_error_ids": sorted(degraded_auto_ids),
        },
        "dimension_floor_note": (
            "min_width=200 and min_height=200 are safety floors for tiny/icon uploads; "
            "RVL-CDIP val scans are ~713-864x1000 so quantile floors would falsely reject "
            "smaller valid phone scans or receipts."
        ),
        "distributions": dist_summary,
        "candidates": eval_results,
        "status": "unlocked_pending_user_approval",
    }

    reports_dir = Path(str(cfg3["paths"]["reports_dir"]))
    json_out = reports_dir / "phase3_quality_gate_val.json"
    md_out = reports_dir / "phase3_quality_gate_val.md"
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Phase 3 Image-Quality Gate Candidates (`val` only — UNLOCKED)",
        "",
        "> **Important:** Phase 2 `test` numbers (`0.7362` macro-F1, `35.87%` coverage, "
        "`0.9693` auto-acc) **do NOT include this Phase 3 quality gate.**",
        "",
        f"- **Split:** `val` only (`{len(val_df)}` images, SHA-256 `{actual_val_sha}`)",
        "- **Status:** `unlocked_pending_user_approval` "
        "(`configs/phase3.yaml` bounds remain `null`)",
        f"- **Locked Phase 2 `val` baseline (no quality gate):** `{base_auto_n}/{len(val_df)}` "
        f"(`{base_auto_n / len(val_df):.2%}` coverage, "
        f"`{(base_auto_n - base_wrong_n) / base_auto_n:.4f}` "
        f"auto-acc, `{base_wrong_n}` wrong auto)",
        f"- **Error-analysis blank/sparse `AUTO` errors tracked (`val`):** "
        f"`{len(degraded_auto_ids)}` (`{sorted(degraded_auto_ids)}`)",
        "- **Dimension floor note:** `min_width=200` and `min_height=200` are safety floors "
        "rather than `val` quantiles, so smaller valid receipts/scans are not falsely rejected.",
        "- **Distribution chart (no dataset images):** "
        "`reports/figures/phase3_quality_val_dists.png`",
        "",
        "## `val` Metric Percentiles",
        "",
        "| Metric | min | p0.5 | p1 | p2 | p5 | p50 | p95 | p98 | p99 | p99.5 | max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in METRICS:
        d = dist_summary[m]
        lines.append(
            f"| `{m}` | {d['min']} | {d['p0.5']} | {d['p1']} | {d['p2']} | {d['p5']} | "
            f"{d['p50']} | {d['p95']} | {d['p98']} | {d['p99']} | {d['p99.5']} | {d['max']} |"
        )

    lines.extend(
        [
            "",
            "## Candidate Profiles & `val` Review Impact",
            "",
            "| Profile | Val Flagged (Gate) | Gate Rate | AUTO-Correct Pushed | "
            "AUTO-Wrong Caught | "
            "Blank/Sparse Caught (of 8) | Combined Auto | Combined Cov | Combined Auto Acc |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for c in eval_results:
        lines.append(
            f"| `{c['profile']}` | {c['val_flagged_count']}/{c['val_total']} | "
            f"{c['val_flagged_rate']:.2%} | {c['auto_correct_pushed_to_review']} | "
            f"{c['auto_wrong_caught']} | {c['caught_error_analysis_blank_sparse_count']}/"
            f"{len(degraded_auto_ids)} | {c['combined_auto_count']} | "
            f"{c['combined_coverage']:.2%} | {c['combined_auto_accuracy']:.4f} |"
        )

    lines.extend(["", "## Exact Bounds & Flag Counts Per Candidate", ""])
    for c in eval_results:
        lines.append(f"### `{c['profile']}`")
        lines.append(f"- **Bounds:** `{c['bounds']}`")
        lines.append(f"- **Per-flag counts on `val`:** `{c['flag_counts']}`")
        lines.append(
            f"- **Caught blank/sparse `AUTO` errors:** "
            f"`{c['caught_error_analysis_blank_sparse_ids']}`"
        )
        lines.append("")

    md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved -> {json_out}, {md_out}, {fig_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze val image quality stats (no lock).")
    parser.add_argument("--config", default="configs/phase3.yaml")
    args = parser.parse_args()
    run_analysis(args.config)


if __name__ == "__main__":
    main()
