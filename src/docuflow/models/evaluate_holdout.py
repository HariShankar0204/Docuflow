"""Final one-time Phase 2 evaluation on `test`, SROIE OOD, and synthetic OOD.

Refuses to run until `calibration.chosen_threshold`, `chosen_model_experiment`, and
`temperature` are explicitly locked in configs/phase2.yaml. Enforces
`calibration.always_review_predicted_classes` and NEVER touches `golden.csv`.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from docuflow.models.calibrate import (
    apply_routing_rules,
    compute_ece,
    negative_log_likelihood,
    softmax,
)
from docuflow.models.dataset_tf import make_folder_dataset, make_manifest_dataset
from docuflow.models.train_cnn import _save_confusion_matrix, verify_manifest_hashes
from docuflow.utils.config import load_env_file, load_yaml


def _score_ood_slice(
    model: keras.Model,
    image_dir: Path,
    image_size: int,
    channels: int,
    resize_mode: str,
    temperature: float,
    threshold: float,
    classes: list[str],
    always_review_classes: list[str],
    batch_size: int = 32,
) -> tuple[dict[str, object], np.ndarray]:
    paths = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png")
    if not paths:
        raise FileNotFoundError(f"No PNG images found in OOD directory: {image_dir}")
    ds = make_folder_dataset(
        paths,
        image_size=image_size,
        channels=channels,
        resize_mode=resize_mode,
        batch_size=batch_size,
    )
    logits = np.asarray(model.predict(ds, verbose=0), dtype=np.float32)
    probs = softmax(logits, temperature=temperature)
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)

    thr_only_mask = confs >= threshold
    auto_mask, reasons = apply_routing_rules(
        probs,
        classes=classes,
        threshold=threshold,
        always_review_predicted_classes=always_review_classes,
    )
    auto_pred_counts = pd.Series([classes[int(i)] for i in preds[auto_mask]]).value_counts()
    all_pred_counts = pd.Series([classes[int(i)] for i in preds]).value_counts()
    thr_only_pred_counts = pd.Series([classes[int(i)] for i in preds[thr_only_mask]]).value_counts()
    stats: dict[str, object] = {
        "total": int(len(paths)),
        "auto_processed_count": int(auto_mask.sum()),
        "auto_processed_rate": round(float(auto_mask.mean()), 4),
        "review_count": int((~auto_mask).sum()),
        "review_rate": round(float(1.0 - auto_mask.mean()), 4),
        "review_always_review_class_count": sum(1 for r in reasons if r == "always_review_class"),
        "review_low_confidence_count": sum(1 for r in reasons if r == "low_confidence"),
        "threshold_only_auto_count": int(thr_only_mask.sum()),
        "threshold_only_auto_rate": round(float(thr_only_mask.mean()), 4),
        "mean_confidence": round(float(confs.mean()), 4),
        "median_confidence": round(float(np.median(confs)), 4),
        "p90_confidence": round(float(np.percentile(confs, 90)), 4),
        "auto_predicted_class_counts": {str(k): int(v) for k, v in auto_pred_counts.items()},
        "threshold_only_predicted_class_counts": {
            str(k): int(v) for k, v in thr_only_pred_counts.items()
        },
        "all_predicted_class_counts": {str(k): int(v) for k, v in all_pred_counts.items()},
    }
    return stats, confs


def _build_test_predicted_class_table(
    probs: np.ndarray,
    labels: np.ndarray,
    classes: list[str],
    auto_mask: np.ndarray,
    reasons: list[str | None],
    always_review_classes: list[str],
) -> list[dict[str, object]]:
    preds = np.argmax(probs, axis=1)
    forced = set(always_review_classes)
    rows: list[dict[str, object]] = []
    for c_idx, cls in enumerate(classes):
        pred_mask = preds == c_idx
        pred_total = int(pred_mask.sum())
        true_support = int(np.sum(labels == c_idx))
        c_auto = pred_mask & auto_mask
        auto_n = int(c_auto.sum())
        review_n = pred_total - auto_n
        wrong_n = int(np.sum(labels[c_auto] != c_idx)) if auto_n > 0 else 0
        auto_acc = round(float((auto_n - wrong_n) / auto_n), 4) if auto_n > 0 else None
        cov = round(float(auto_n / pred_total), 4) if pred_total > 0 else None
        rows.append(
            {
                "predicted_class": cls,
                "always_review": cls in forced,
                "true_support": true_support,
                "pred_total": pred_total,
                "auto_count": auto_n,
                "review_count": review_n,
                "review_always_class": sum(
                    1 for i, r in enumerate(reasons) if pred_mask[i] and r == "always_review_class"
                ),
                "review_low_conf": sum(
                    1 for i, r in enumerate(reasons) if pred_mask[i] and r == "low_confidence"
                ),
                "coverage": cov,
                "wrong_auto_count": wrong_n,
                "auto_accuracy": auto_acc,
            }
        )
    return rows


def _write_holdout_markdown(result: dict[str, object], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    always_rev = ", ".join(str(c) for c in result["always_review_predicted_classes"])  # type: ignore[union-attr]
    sroie: dict[str, object] = result["ood_sroie_receipts"]  # type: ignore[assignment]
    syn: dict[str, object] = result["ood_synthetic_nondocs"]  # type: ignore[assignment]
    lines = [
        f"# Phase 2 Final Holdout Report (Once-Only) — `{result['experiment']}`",
        "",
        "Settings locked on `val` only before running this evaluation:",
        "",
        f"- **Image size / resize mode:** `{result['image_size']}×{result['image_size']}` "
        f"(`{result['resize_mode']}`)",
        f"- **Temperature `T`:** `{result['temperature']:.6f}`",
        f"- **Confidence threshold:** `{result['threshold']:.2f}`",
        f"- **Always-review predicted classes:** `{always_rev}`",
        f"- **Test manifest SHA-256:** `{result['test_manifest_sha256']}`",
        f"- **MLflow run ID:** `{result['mlflow_run_id']}`",
        "",
        "## In-Scope RVL-CDIP `test` Results",
        "",
        f"- **Samples:** `{result['test_samples']}` (`142`/class)",
        f"- **Full `test` accuracy / macro-F1:** "
        f"`{result['test_accuracy']:.4f}` / `{result['test_macro_f1']:.4f}`",
        f"- **NLL without / with `T`:** "
        f"`{result['test_nll_before']:.4f}` → `{result['test_nll_after']:.4f}`",
        f"- **ECE (15 bins) without / with `T`:** "
        f"`{result['test_ece_before']:.4f}` → `{result['test_ece_after']:.4f}`",
        f"- **Locked auto-processed:** `{result['test_auto_count']}/{result['test_samples']}` "
        f"(`{result['test_coverage']:.2%}` coverage, `{result['test_review_rate']:.2%}` review)",
        f"- **Locked auto accuracy:** `{result['test_auto_accuracy']:.4f}` "
        f"(`{result['test_wrong_auto_count']}` wrong auto)",
        f"- **Review reasons:** `{result['test_review_always_review_class_count']}` "
        f"`always_review_class`, `{result['test_review_low_confidence_count']}` `low_confidence`",
        f"- **Threshold-only comparison (no class override):** "
        f"`{result['test_threshold_only_auto_count']}/{result['test_samples']}` "
        f"(`{result['test_threshold_only_coverage']:.2%}` coverage, "
        f"`{result['test_threshold_only_auto_accuracy']:.4f}` auto acc, "
        f"`{result['test_threshold_only_wrong_auto_count']}` wrong auto)",
        "",
        "### `test` Routing by Predicted Class (Locked Rules)",
        "",
        "| Predicted Class | Always Review | True Support | Pred Total | Auto | Review | "
        "Coverage | Wrong Auto | Auto Acc |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in result["test_predicted_class_table"]:  # type: ignore[union-attr]
        cov_s = f"{r['coverage']:.2%}" if r["coverage"] is not None else "—"
        acc_s = f"{r['auto_accuracy']:.4f}" if r["auto_accuracy"] is not None else "—"
        lines.append(
            f"| {r['predicted_class']} | {'yes' if r['always_review'] else 'no'} | "
            f"{r['true_support']} | {r['pred_total']} | {r['auto_count']} | {r['review_count']} | "
            f"{cov_s} | {r['wrong_auto_count']} | {acc_s} |"
        )

    lines.extend(
        [
            "",
            "## Out-of-Scope (OOD) Results — Reported Separately",
            "",
            "| OOD Set | Total | Auto (Locked) | Auto Rate | Review (Class / Low Conf) | "
            "Auto (Thr Only) | Mean / Median / P90 Conf |",
            "|---|---:|---:|---:|---:|---:|---:|",
            (
                f"| SROIE receipts (`rth/sroie-2019-v2` test) | {sroie['total']} | "
                f"{sroie['auto_processed_count']} | {sroie['auto_processed_rate']:.2%} | "
                f"{sroie['review_always_review_class_count']} / "
                f"{sroie['review_low_confidence_count']} | "
                f"{sroie['threshold_only_auto_count']} ({sroie['threshold_only_auto_rate']:.2%}) | "
                f"{sroie['mean_confidence']:.4f} / {sroie['median_confidence']:.4f} / "
                f"{sroie['p90_confidence']:.4f} |"
            ),
            (
                f"| Synthetic non-documents | {syn['total']} | "
                f"{syn['auto_processed_count']} | {syn['auto_processed_rate']:.2%} | "
                f"{syn['review_always_review_class_count']} / "
                f"{syn['review_low_confidence_count']} | "
                f"{syn['threshold_only_auto_count']} ({syn['threshold_only_auto_rate']:.2%}) | "
                f"{syn['mean_confidence']:.4f} / {syn['median_confidence']:.4f} / "
                f"{syn['p90_confidence']:.4f} |"
            ),
            "",
            f"- **SROIE auto-processed predicted classes:** "
            f"`{sroie['auto_predicted_class_counts']}`",
            f"- **SROIE threshold-only predicted classes:** "
            f"`{sroie['threshold_only_predicted_class_counts']}`",
            f"- **Synthetic auto-processed predicted classes:** "
            f"`{syn['auto_predicted_class_counts']}`",
            f"- **Synthetic threshold-only predicted classes:** "
            f"`{syn['threshold_only_predicted_class_counts']}`",
            "",
            "## Saved Charts (No Dataset Images)",
            "",
            "- `reports/figures/phase2_final_test_cm.png`",
            "- `reports/figures/phase2_ood_confidence_hist.png`",
            "",
            "*No settings were changed after scoring `test`, SROIE, or synthetic. "
            "`golden.csv` remains untouched.*",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_final_eval(config_path: str | Path) -> dict[str, object]:
    """Score test once, SROIE receipts separately, and synthetic OOD separately."""
    load_env_file()
    cfg = load_yaml(config_path)
    cal_cfg = cfg["calibration"]
    threshold = cal_cfg.get("chosen_threshold")
    experiment = cal_cfg.get("chosen_model_experiment")
    temperature = cal_cfg.get("temperature")
    if threshold is None or experiment is None or temperature is None:
        raise RuntimeError(
            "Holdout evaluation is locked until calibration.chosen_threshold, "
            "chosen_model_experiment, and temperature are set in configs/phase2.yaml."
        )
    threshold = float(threshold)
    temperature = float(temperature)
    experiment = str(experiment)
    always_review_classes = [str(c) for c in (cal_cfg.get("always_review_predicted_classes") or [])]

    data_cfg = load_yaml(cfg["data"]["data_config"])
    expected_hashes = dict(cfg["data"]["expected_manifest_sha256"])
    manifest_paths = verify_manifest_hashes(data_cfg, expected_hashes)

    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)

    classes = list(data_cfg["dataset"]["classes"])
    class_to_idx = {c: i for i, c in enumerate(classes)}
    raw_dir = Path(data_cfg["paths"]["raw_dir"])
    prep_cfg = cfg["preprocessing"]
    image_size = int(prep_cfg.get("winner_image_size", prep_cfg["image_size"]))
    channels = int(prep_cfg["channels"])
    resize_mode = str(prep_cfg["winner_resize_mode"])

    art_dir = Path(cfg["paths"]["artifacts_root"]) / experiment
    model = keras.models.load_model(art_dir / "best.keras")
    if int(model.input_shape[1]) != image_size:
        raise RuntimeError(
            f"Model input_shape {model.input_shape} does not match image_size={image_size}"
        )

    test_df = pd.read_csv(manifest_paths["test"])
    test_ds = make_manifest_dataset(
        test_df,
        raw_dir=raw_dir,
        class_to_idx=class_to_idx,
        image_size=image_size,
        channels=channels,
        resize_mode=resize_mode,
        batch_size=32,
        shuffle=False,
    )
    test_logits = np.asarray(model.predict(test_ds, verbose=0), dtype=np.float32)
    test_labels = np.asarray([class_to_idx[str(lbl)] for lbl in test_df["label"]], dtype=np.int64)
    test_probs_raw = softmax(test_logits, temperature=1.0)
    test_probs = softmax(test_logits, temperature=temperature)
    test_preds = np.argmax(test_probs, axis=1)
    test_confs = np.max(test_probs, axis=1)

    thr_only_mask = test_confs >= threshold
    auto_mask, test_reasons = apply_routing_rules(
        test_probs,
        classes=classes,
        threshold=threshold,
        always_review_predicted_classes=always_review_classes,
    )

    label_indices = list(range(len(classes)))
    test_macro_f1 = float(
        f1_score(test_labels, test_preds, labels=label_indices, average="macro", zero_division=0)
    )
    test_acc = float(accuracy_score(test_labels, test_preds))
    test_auto_acc = (
        float(accuracy_score(test_labels[auto_mask], test_preds[auto_mask]))
        if auto_mask.any()
        else None
    )
    thr_only_acc = (
        float(accuracy_score(test_labels[thr_only_mask], test_preds[thr_only_mask]))
        if thr_only_mask.any()
        else None
    )
    ece_before, _ = compute_ece(test_probs_raw, test_labels, n_bins=int(cal_cfg["n_bins"]))
    ece_after, _ = compute_ece(test_probs, test_labels, n_bins=int(cal_cfg["n_bins"]))
    nll_before = negative_log_likelihood(test_logits, test_labels, temperature=1.0)
    nll_after = negative_log_likelihood(test_logits, test_labels, temperature=temperature)
    rep = classification_report(
        test_labels,
        test_preds,
        labels=label_indices,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(test_labels, test_preds, labels=label_indices)
    pred_class_table = _build_test_predicted_class_table(
        test_probs,
        test_labels,
        classes=classes,
        auto_mask=auto_mask,
        reasons=test_reasons,
        always_review_classes=always_review_classes,
    )

    sroie_stats, sroie_confs = _score_ood_slice(
        model,
        Path(cfg["ood"]["sroie"]["output_dir"]),
        image_size=image_size,
        channels=channels,
        resize_mode=resize_mode,
        temperature=temperature,
        threshold=threshold,
        classes=classes,
        always_review_classes=always_review_classes,
    )
    syn_stats, syn_confs = _score_ood_slice(
        model,
        Path(cfg["ood"]["synthetic"]["output_dir"]),
        image_size=image_size,
        channels=channels,
        resize_mode=resize_mode,
        temperature=temperature,
        threshold=threshold,
        classes=classes,
        always_review_classes=always_review_classes,
    )

    fig_dir = Path(cfg["paths"]["figures_dir"])
    cm_path = fig_dir / "phase2_final_test_cm.png"
    _save_confusion_matrix(
        cm,
        classes,
        cm_path,
        f"{experiment} Final Confusion Matrix (test, macro-F1={test_macro_f1:.3f})",
    )

    # Save confidence histogram chart (no dataset images).
    fig_path = fig_dir / "phase2_ood_confidence_hist.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    bins = np.linspace(0.0, 1.0, 21)
    ax.hist(test_confs, bins=bins, alpha=0.55, density=True, label="In-scope RVL-CDIP test")
    ax.hist(sroie_confs, bins=bins, alpha=0.55, density=True, label="OOD: SROIE receipts")
    ax.hist(syn_confs, bins=bins, alpha=0.55, density=True, label="OOD: Synthetic non-docs")
    ax.axvline(threshold, color="red", linestyle="--", label=f"Threshold ({threshold:.2f})")
    ax.set_xlabel("Calibrated Max Confidence")
    ax.set_ylabel("Density")
    ax.set_title("Confidence Distribution: In-Scope Test vs Out-of-Scope Sets")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=130)
    plt.close(fig)

    result: dict[str, object] = {
        "experiment": experiment,
        "image_size": image_size,
        "resize_mode": resize_mode,
        "temperature": temperature,
        "threshold": threshold,
        "always_review_predicted_classes": always_review_classes,
        "decision_split": str(cal_cfg.get("decision_split", "val")),
        "test_manifest_sha256": expected_hashes["test"],
        "test_samples": int(len(test_df)),
        "test_macro_f1": test_macro_f1,
        "test_accuracy": test_acc,
        "test_nll_before": nll_before,
        "test_nll_after": nll_after,
        "test_ece_before": ece_before,
        "test_ece_after": ece_after,
        "test_auto_count": int(auto_mask.sum()),
        "test_coverage": float(auto_mask.mean()),
        "test_review_rate": float(1.0 - auto_mask.mean()),
        "test_review_always_review_class_count": sum(
            1 for r in test_reasons if r == "always_review_class"
        ),
        "test_review_low_confidence_count": sum(1 for r in test_reasons if r == "low_confidence"),
        "test_auto_accuracy": test_auto_acc,
        "test_wrong_auto_count": int(np.sum(test_preds[auto_mask] != test_labels[auto_mask])),
        "test_threshold_only_auto_count": int(thr_only_mask.sum()),
        "test_threshold_only_coverage": float(thr_only_mask.mean()),
        "test_threshold_only_auto_accuracy": thr_only_acc,
        "test_threshold_only_wrong_auto_count": int(
            np.sum(test_preds[thr_only_mask] != test_labels[thr_only_mask])
        ),
        "test_predicted_class_table": pred_class_table,
        "test_per_class": {
            c: {
                "precision": float(rep[c]["precision"]),
                "recall": float(rep[c]["recall"]),
                "f1-score": float(rep[c]["f1-score"]),
                "support": int(rep[c]["support"]),
            }
            for c in classes
        },
        "test_confusion_matrix": cm.tolist(),
        "ood_sroie_receipts": sroie_stats,
        "ood_synthetic_nondocs": syn_stats,
        "created_at_utc": datetime.now(UTC).isoformat(),
    }

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(str(cfg["mlflow"]["experiment_name"]))
    with mlflow.start_run(run_name=f"final_eval_{experiment}") as run:
        result["mlflow_run_id"] = run.info.run_id
        mlflow.set_tag("eval_type", "final_holdout_once")
        mlflow.set_tag("decision_split", str(cal_cfg.get("decision_split", "val")))
        mlflow.log_params(
            {
                "experiment": experiment,
                "image_size": image_size,
                "resize_mode": resize_mode,
                "temperature": temperature,
                "threshold": threshold,
                "always_review_predicted_classes": ",".join(always_review_classes),
                "test_manifest_sha256": expected_hashes["test"],
            }
        )
        mlflow.log_metrics(
            {
                "test_macro_f1": test_macro_f1,
                "test_accuracy": test_acc,
                "test_nll_before": nll_before,
                "test_nll_after": nll_after,
                "test_ece_before": ece_before,
                "test_ece_after": ece_after,
                "test_coverage": float(auto_mask.mean()),
                "test_auto_accuracy": test_auto_acc or 0.0,
                "test_threshold_only_coverage": float(thr_only_mask.mean()),
                "test_threshold_only_auto_accuracy": thr_only_acc or 0.0,
                "ood_sroie_auto_rate": float(sroie_stats["auto_processed_rate"]),  # type: ignore[arg-type]
                "ood_synthetic_auto_rate": float(syn_stats["auto_processed_rate"]),  # type: ignore[arg-type]
            }
        )
        mlflow.log_artifact(str(fig_path), artifact_path="plots")
        mlflow.log_artifact(str(cm_path), artifact_path="plots")

    reports_dir = Path(cfg["paths"]["reports_dir"])
    out_json = reports_dir / "phase2_final_test_and_ood.json"
    out_md = reports_dir / "phase2_final_test_and_ood.md"
    out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    _write_holdout_markdown(result, out_md)
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k
                not in ("test_per_class", "test_confusion_matrix", "test_predicted_class_table")
            },
            indent=2,
        )
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Final once-only test + separate OOD evaluation.")
    parser.add_argument("--config", default="configs/phase2.yaml")
    args = parser.parse_args()
    run_final_eval(args.config)


if __name__ == "__main__":
    main()
