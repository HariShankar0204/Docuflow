"""Final one-time Phase 2 evaluation on `test`, SROIE OOD, and synthetic OOD.

Refuses to run until `calibration.chosen_threshold`, `chosen_model_experiment`, and
`temperature` are explicitly locked in configs/phase2.yaml. NEVER touches `golden.csv`.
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

from docuflow.models.calibrate import compute_ece, negative_log_likelihood, softmax
from docuflow.models.dataset_tf import make_folder_dataset, make_manifest_dataset
from docuflow.models.train_cnn import verify_manifest_hashes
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
    auto_mask = confs >= threshold
    pred_counts = pd.Series([classes[int(i)] for i in preds[auto_mask]]).value_counts().to_dict()
    stats: dict[str, object] = {
        "total": int(len(paths)),
        "auto_processed_count": int(auto_mask.sum()),
        "auto_processed_rate": round(float(auto_mask.mean()), 4),
        "review_rate": round(float(1.0 - auto_mask.mean()), 4),
        "mean_confidence": round(float(confs.mean()), 4),
        "median_confidence": round(float(np.median(confs)), 4),
        "p90_confidence": round(float(np.percentile(confs, 90)), 4),
        "auto_predicted_class_counts": {str(k): int(v) for k, v in pred_counts.items()},
    }
    return stats, confs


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

    data_cfg = load_yaml(cfg["data"]["data_config"])
    expected_hashes = dict(cfg["data"]["expected_manifest_sha256"])
    manifest_paths = verify_manifest_hashes(data_cfg, expected_hashes)

    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)

    classes = list(data_cfg["dataset"]["classes"])
    class_to_idx = {c: i for i, c in enumerate(classes)}
    raw_dir = Path(data_cfg["paths"]["raw_dir"])
    prep_cfg = cfg["preprocessing"]
    image_size = int(prep_cfg["image_size"])
    channels = int(prep_cfg["channels"])
    resize_mode = str(prep_cfg["winner_resize_mode"])

    art_dir = Path(cfg["paths"]["artifacts_root"]) / experiment
    model = keras.models.load_model(art_dir / "best.keras")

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
    auto_mask = test_confs >= threshold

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
    ece_before, _ = compute_ece(test_probs_raw, test_labels, n_bins=int(cal_cfg["n_bins"]))
    ece_after, _ = compute_ece(test_probs, test_labels, n_bins=int(cal_cfg["n_bins"]))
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

    sroie_stats, sroie_confs = _score_ood_slice(
        model,
        Path(cfg["ood"]["sroie"]["output_dir"]),
        image_size=image_size,
        channels=channels,
        resize_mode=resize_mode,
        temperature=temperature,
        threshold=threshold,
        classes=classes,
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
    )

    # Save confidence histogram chart (no dataset images).
    fig_path = Path(cfg["paths"]["figures_dir"]) / "phase2_ood_confidence_hist.png"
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
        "resize_mode": resize_mode,
        "temperature": temperature,
        "threshold": threshold,
        "test_manifest_sha256": expected_hashes["test"],
        "test_samples": int(len(test_df)),
        "test_macro_f1": test_macro_f1,
        "test_accuracy": test_acc,
        "test_ece_before": ece_before,
        "test_ece_after": ece_after,
        "test_nll_after": nll_after,
        "test_coverage": float(auto_mask.mean()),
        "test_review_rate": float(1.0 - auto_mask.mean()),
        "test_auto_accuracy": test_auto_acc,
        "test_wrong_auto_count": int(np.sum(test_preds[auto_mask] != test_labels[auto_mask])),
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
        mlflow.log_params(
            {
                "experiment": experiment,
                "resize_mode": resize_mode,
                "temperature": temperature,
                "threshold": threshold,
                "test_manifest_sha256": expected_hashes["test"],
            }
        )
        mlflow.log_metrics(
            {
                "test_macro_f1": test_macro_f1,
                "test_accuracy": test_acc,
                "test_ece_before": ece_before,
                "test_ece_after": ece_after,
                "test_coverage": float(auto_mask.mean()),
                "test_auto_accuracy": test_auto_acc or 0.0,
                "ood_sroie_auto_rate": float(sroie_stats["auto_processed_rate"]),  # type: ignore[arg-type]
                "ood_synthetic_auto_rate": float(syn_stats["auto_processed_rate"]),  # type: ignore[arg-type]
            }
        )
        mlflow.log_artifact(str(fig_path), artifact_path="plots")

    out_json = Path(cfg["paths"]["reports_dir"]) / "phase2_final_test_and_ood.json"
    out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("test_per_class", "test_confusion_matrix")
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
