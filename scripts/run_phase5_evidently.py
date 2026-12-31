"""Run locked Evidently 0.7.23 drift checks on clean `val_check_half` + 12 damaged scenarios.

Must run inside `.venv-5` (evidently==0.7.23, pandas==2.3.3). Never reads `test` or `golden`.
Writes JSON, Markdown, one tabular HTML report, and a drift summary chart under `reports/`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from docuflow.monitoring.drift import evaluate_drift_alert
from docuflow.utils.config import load_yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _extract_value_drift(snapshot_dict: dict[str, object]) -> tuple[float, int, dict[str, float]]:
    share = 0.0
    count = 0
    per_col: dict[str, float] = {}
    for m in snapshot_dict["metrics"]:  # type: ignore[index]
        cfg = m.get("config", {})
        mtype = str(cfg.get("type", ""))
        if "DriftedColumnsCount" in mtype:
            share = float(m["value"]["share"])
            count = int(round(float(m["value"]["count"])))
        elif "ValueDrift" in mtype:
            col = str(cfg.get("column"))
            per_col[col] = float(m["value"])
    return share, count, per_col


def main() -> None:
    cfg5 = load_yaml(REPO_ROOT / "configs/phase5.yaml")
    dcfg = cfg5["drift"]
    img_cols = [str(c) for c in dcfg["image_columns"]]
    img_share_thr = float(dcfg["evidently_image_drift_share_threshold"])
    col_thr = float(dcfg["evidently_column_drift_threshold"])
    qg_thr = float(dcfg["quality_gate_reject_rate_alert_threshold"])

    data_dir = REPO_ROOT / "data/processed/phase5"
    train_img_ref = pd.read_csv(data_dir / "train_image_ref.csv")
    val_ref_pred = pd.read_csv(data_dir / "val_ref_half_pred.csv")

    train_qg_rate = float(train_img_ref["quality_gate_rejected"].mean())
    val_ref_qg_rate = float(val_ref_pred["quality_gate_rejected"].mean())

    img_ref_df = train_img_ref[img_cols].copy()
    pred_ref_df = val_ref_pred[["confidence", "pred_label"]].copy()

    scenarios: list[tuple[str, str, str, Path]] = [
        ("clean_val_check_half", "clean", "none", data_dir / "scenario_clean_val_check_half.csv")
    ]
    for dmg_name in dcfg["damages"]:
        for sev in ("mild", "medium", "heavy"):
            sc = f"{dmg_name}_{sev}"
            scenarios.append((sc, str(dmg_name), sev, data_dir / f"scenario_{sc}.csv"))

    results: list[dict[str, object]] = []
    for scenario, dmg_type, severity, csv_path in scenarios:
        cur_df = pd.read_csv(csv_path)
        qg_count = int(cur_df["quality_gate_rejected"].sum())
        qg_rate = float(cur_df["quality_gate_rejected"].mean())
        clean_acc = float((cur_df["pred_label"].astype(str) == cur_df["label"].astype(str)).mean())

        img_report = Report(metrics=[DataDriftPreset(drift_share=img_share_thr)])
        img_snap = img_report.run(reference_data=img_ref_df, current_data=cur_df[img_cols])
        img_share, img_count, img_per_col = _extract_value_drift(img_snap.dict())

        pred_report = Report(metrics=[DataDriftPreset(drift_share=0.5)])
        pred_snap = pred_report.run(
            reference_data=pred_ref_df, current_data=cur_df[["confidence", "pred_label"]]
        )
        _, _, pred_per_col = _extract_value_drift(pred_snap.dict())
        conf_score = pred_per_col["confidence"]
        pred_score = pred_per_col["pred_label"]

        alerts = evaluate_drift_alert(
            image_drift_share=img_share,
            image_drift_share_threshold=img_share_thr,
            confidence_drift_score=conf_score,
            pred_label_drift_score=pred_score,
            column_drift_threshold=col_thr,
            quality_gate_reject_rate=qg_rate,
            quality_gate_reject_threshold=qg_thr,
        )
        row_out = {
            "scenario": scenario,
            "damage_type": dmg_type,
            "severity": severity,
            "n_rows": int(len(cur_df)),
            "champion_accuracy": round(clean_acc, 4),
            "mean_confidence": round(float(cur_df["confidence"].mean()), 4),
            "median_confidence": round(float(cur_df["confidence"].median()), 4),
            "quality_gate_rejected_count": qg_count,
            "quality_gate_rejected_rate": round(qg_rate, 4),
            "image_drifted_columns_count": img_count,
            "image_drifted_columns_share": round(img_share, 4),
            "image_column_scores": {k: round(v, 4) for k, v in img_per_col.items()},
            "confidence_wasserstein": round(conf_score, 4),
            "pred_label_js": round(pred_score, 4),
            "alerts": alerts,
        }
        results.append(row_out)

        if scenario == "gaussian_blur_heavy":
            html_path = REPO_ROOT / "reports/phase5_drift_heavy_blur.html"
            img_snap.save_html(str(html_path))
            print(f"Saved tabular Evidently HTML snapshot to {html_path}")

    summary = {
        "evidently_version": str(dcfg["evidently_version"]),
        "thresholds_locked_before_results": {
            "image_drift_share_threshold": img_share_thr,
            "column_drift_threshold": col_thr,
            "quality_gate_reject_rate_alert_threshold": qg_thr,
            "sample_size_image_ref_train": int(len(train_img_ref)),
            "sample_size_pred_ref_val_half": int(len(val_ref_pred)),
            "sample_size_each_check": int(dcfg["val_half_expected_rows"]),
        },
        "reference_quality_gate_reject_rates": {
            "train_count": int(train_img_ref["quality_gate_rejected"].sum()),
            "train_rate": round(train_qg_rate, 4),
            "val_ref_half_count": int(val_ref_pred["quality_gate_rejected"].sum()),
            "val_ref_half_rate": round(val_ref_qg_rate, 4),
        },
        "scenarios": results,
    }
    json_path = REPO_ROOT / "reports/phase5_drift_report.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Build Markdown report highlighting where alerts start and where they miss.
    lines = [
        "# Phase 5 Drift Report (Evidently 0.7.23)",
        "",
        "- **Image stats reference:** all `train` (`10,640` images; "
        f"quality-gate rejected: `{summary['reference_quality_gate_reject_rates']['train_count']}` "
        f"= `{train_qg_rate * 100:.2f}%`).",
        "- **Confidence & class-mix reference:** fixed stratified half of `val` (`seed=42`, "
        "`1,144` rows; quality-gate rejected: "
        f"`{summary['reference_quality_gate_reject_rates']['val_ref_half_count']}` "
        f"= `{val_ref_qg_rate * 100:.2f}%`).",
        "- **Clean check & damaged checks:** disjoint other half of `val` (`1,144` rows). "
        "**`test` and `golden` were never read.**",
        "- **Locked thresholds (committed before running):** "
        f"image drifted share `>= {img_share_thr:.2f}` (`>= 3/7` columns), "
        f"`confidence` Wasserstein `>= {col_thr:.2f}`, `pred_label` JS `>= {col_thr:.2f}`, "
        f"quality-gate reject rate `> {qg_thr * 100:.1f}%`.",
        "",
        "| Scenario | Acc | Mean Conf | QG Rej (%) | Img Drift Share (cnt/7) "
        "| Conf Wass. | Label JS | Overall Alert | Triggered Rules |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in results:
        a = r["alerts"]
        trig = [k.replace("_alert", "") for k, v in a.items() if k != "overall_alert" and v]
        lines.append(
            f"| `{r['scenario']}` | {r['champion_accuracy']:.4f} | {r['mean_confidence']:.4f} | "
            f"{r['quality_gate_rejected_count']} ({r['quality_gate_rejected_rate'] * 100:.2f}%) | "
            f"{r['image_drifted_columns_share']:.2f} ({r['image_drifted_columns_count']}/7) | "
            f"{r['confidence_wasserstein']:.4f} | {r['pred_label_js']:.4f} | "
            f"**{'FIRE' if a['overall_alert'] else 'quiet'}** | {', '.join(trig) or 'none'} |"
        )

    lines.extend(["", "## Where Alerts Start vs Miss", ""])
    for dmg in ("gaussian_blur", "darken", "gaussian_noise", "rotation"):
        sub = [r for r in results if r["damage_type"] == dmg]
        fired = [r["severity"] for r in sub if r["alerts"]["overall_alert"]]
        missed = [r["severity"] for r in sub if not r["alerts"]["overall_alert"]]
        lines.append(
            f"- **`{dmg}`:** fired on `{fired or ['none']}`; missed on `{missed or ['none']}`."
        )
    lines.extend(
        [
            "",
            "## Saved Artifacts",
            "",
            "- Machine-readable report: [phase5_drift_report.json](phase5_drift_report.json)",
            "- Tabular Evidently HTML snapshot (heavy blur, zero dataset images): "
            "[phase5_drift_heavy_blur.html](phase5_drift_heavy_blur.html)",
            "- Summary chart: [figures/phase5_drift_scores.png](figures/phase5_drift_scores.png)",
        ]
    )
    md_path = REPO_ROOT / "reports/phase5_drift_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {json_path} and {md_path}")


if __name__ == "__main__":
    main()
