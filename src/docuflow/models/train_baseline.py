"""Phase 1 classical baseline: 32x32 grayscale pixels + LogisticRegression.

Strictly trained on the `train` manifest and evaluated on `val` only.
Refuses `test` or `golden` as `eval_split` so neither holdout set is touched
during baseline development.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from docuflow.data.preprocessing import image_to_vector, load_grayscale_image
from docuflow.utils.config import file_sha256, get_git_commit, load_env_file, load_yaml


def _load_split_arrays(
    manifest_df: pd.DataFrame,
    raw_dir: Path,
    class_to_idx: dict[str, int],
    image_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Load grayscale images from a split manifest into flattened feature matrix X and y."""
    features: list[np.ndarray] = []
    targets: list[int] = []
    for row in manifest_df.itertuples(index=False):
        img = load_grayscale_image(raw_dir / str(row.rel_path))
        features.append(image_to_vector(img, image_size=image_size))
        targets.append(class_to_idx[str(row.label)])
    x_arr = np.stack(features, axis=0).astype(np.float32)
    y_arr = np.asarray(targets, dtype=np.int64)
    return x_arr, y_arr


def _save_confusion_matrix_plot(
    cm: np.ndarray,
    classes: list[str],
    out_path: Path,
    title: str,
) -> None:
    """Save a matplotlib confusion matrix heatmap (contains no document images)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig_size = max(6.0, 0.55 * len(classes) + 2.0)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.88))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ticks = np.arange(len(classes))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            if val > 0 or len(classes) <= 6:
                ax.text(
                    j,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    color="white" if val > thresh else "black",
                    fontsize=7,
                )
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def _write_markdown_report(metrics: dict[str, object], report_path: Path) -> None:
    """Write a readable Markdown summary for the README (avoids private MLflow links)."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    per_class = metrics["per_class"]
    lines = [
        "# Phase 1 Classical Baseline Report (Validation Split Only)",
        "",
        f"- **Generated (UTC):** `{metrics['created_at_utc']}`",
        f"- **Model:** `LogisticRegression` on `{metrics['image_size']}x{metrics['image_size']}` "
        "grayscale pixels",
        f"- **Evaluated split:** `{metrics['eval_split']}` (train={metrics['train_samples']}, "
        f"val={metrics['val_samples']})",
        f"- **Macro-F1:** `{metrics['macro_f1']:.4f}`",
        f"- **Accuracy:** `{metrics['accuracy']:.4f}`",
        f"- **Git commit:** `{metrics['git_commit']}`",
        f"- **MLflow run ID:** `{metrics['mlflow_run_id']}`",
        f"- **Train manifest SHA-256:** `{metrics['train_manifest_sha256']}`",
        f"- **Val manifest SHA-256:** `{metrics['val_manifest_sha256']}`",
        "",
        "## Per-Class Scores (Validation)",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|",
    ]
    for cls, stats in per_class.items():
        lines.append(
            f"| {cls} | {stats['precision']:.4f} | {stats['recall']:.4f} | "
            f"{stats['f1-score']:.4f} | {int(stats['support'])} |"
        )
    lines.extend(
        [
            "",
            "## Known Benchmark Limits",
            "- RVL-CDIP has estimated **8.1% label noise** and at least **32% of test samples** "
            "share a duplicate or template with train (Larson et al., 2023, arXiv:2306.12550).",
            "- Neither `test` nor `golden` was used in training or scoring this baseline.",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def train_and_evaluate(
    data_config_path: str | Path,
    baseline_config_path: str | Path,
    mlflow_uri: str | None = None,
    skip_mlflow: bool = False,
) -> dict[str, object]:
    """Train baseline on train split, evaluate on val split only, save artifacts & log to MLflow."""
    load_env_file()
    data_cfg = load_yaml(data_config_path)
    base_cfg = load_yaml(baseline_config_path)

    eval_split = str(base_cfg["evaluation"]["eval_split"])
    if eval_split != "val":
        raise ValueError(
            f"Baseline evaluation must use 'val' only (got {eval_split!r}). "
            "Never use 'test' or 'golden' for baseline development or tuning."
        )

    classes = list(data_cfg["dataset"]["classes"])
    class_to_idx = {cls: i for i, cls in enumerate(classes)}
    paths = data_cfg["paths"]
    raw_dir = Path(paths["raw_dir"])
    train_manifest = Path(paths["train_manifest"])
    val_manifest = Path(paths["val_manifest"])

    train_df = pd.read_csv(train_manifest)
    val_df = pd.read_csv(val_manifest)

    model_cfg = base_cfg["model"]
    image_size = int(model_cfg["image_size"])
    seed = int(model_cfg["seed"])
    alpha = float(model_cfg["alpha"])
    l1_ratio = float(model_cfg.get("l1_ratio", 0.0))
    max_iter = int(model_cfg["max_iter"])
    solver = str(model_cfg["solver"])

    x_train, y_train = _load_split_arrays(train_df, raw_dir, class_to_idx, image_size)
    x_val, y_val = _load_split_arrays(val_df, raw_dir, class_to_idx, image_size)

    clf = LogisticRegression(
        alpha=alpha,
        l1_ratio=l1_ratio,
        max_iter=max_iter,
        solver=solver,
        random_state=seed,
    )
    clf.fit(x_train, y_train)
    y_pred = clf.predict(x_val)

    label_indices = list(range(len(classes)))
    macro_f1 = float(
        f1_score(y_val, y_pred, labels=label_indices, average="macro", zero_division=0)
    )
    accuracy = float(accuracy_score(y_val, y_pred))
    report_dict = classification_report(
        y_val,
        y_pred,
        labels=label_indices,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_val, y_pred, labels=label_indices)

    outputs = base_cfg["outputs"]
    model_path = Path(outputs["model_path"])
    metrics_path = Path(outputs["metrics_json"])
    report_md_path = Path(outputs["report_md"])
    cm_png_path = Path(outputs["confusion_matrix_png"])

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "classes": classes, "image_size": image_size}, model_path)

    _save_confusion_matrix_plot(
        cm=cm,
        classes=classes,
        out_path=cm_png_path,
        title=f"Phase 1 Baseline Confusion Matrix (val, macro-F1={macro_f1:.3f})",
    )

    per_class = {
        cls: {
            "precision": float(report_dict[cls]["precision"]),
            "recall": float(report_dict[cls]["recall"]),
            "f1-score": float(report_dict[cls]["f1-score"]),
            "support": int(report_dict[cls]["support"]),
        }
        for cls in classes
    }

    train_sha = file_sha256(train_manifest)
    val_sha = file_sha256(val_manifest)
    git_commit = get_git_commit()

    mlflow_run_id = "skipped"
    if not skip_mlflow:
        tracking_uri = mlflow_uri or os.getenv("MLFLOW_TRACKING_URI")
        if not tracking_uri:
            raise RuntimeError(
                "MLFLOW_TRACKING_URI is not set. Configure .env (e.g. sqlite:///mlflow.db) "
                "or pass --mlflow-uri explicitly."
            )
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(str(base_cfg["mlflow"]["experiment_name"]))
        with mlflow.start_run(run_name=str(base_cfg["mlflow"]["run_name"])) as run:
            mlflow_run_id = run.info.run_id
            mlflow.log_params(
                {
                    "model_type": "logistic_regression",
                    "image_size": image_size,
                    "grayscale": True,
                    "alpha": alpha,
                    "l1_ratio": l1_ratio,
                    "max_iter": max_iter,
                    "solver": solver,
                    "seed": seed,
                    "eval_split": eval_split,
                    "train_samples": len(train_df),
                    "val_samples": len(val_df),
                    "git_commit": git_commit,
                    "train_manifest_sha256": train_sha,
                    "val_manifest_sha256": val_sha,
                }
            )
            mlflow.log_metrics({"val_macro_f1": macro_f1, "val_accuracy": accuracy})
            for cls, stats in per_class.items():
                metric_name = cls.replace(" ", "_")
                mlflow.log_metric(f"val_f1_{metric_name}", stats["f1-score"])
            mlflow.log_artifact(str(cm_png_path), artifact_path="plots")
            mlflow.sklearn.log_model(
                sk_model=clf,
                name="baseline-model",
                input_example=x_val[:2],
            )

    metrics: dict[str, object] = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "eval_split": eval_split,
        "image_size": image_size,
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "macro_f1": macro_f1,
        "accuracy": accuracy,
        "per_class": per_class,
        "git_commit": git_commit,
        "train_manifest_sha256": train_sha,
        "val_manifest_sha256": val_sha,
        "mlflow_run_id": mlflow_run_id,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    _write_markdown_report(metrics, report_md_path)

    print(
        f"Baseline complete (val only): macro_f1={macro_f1:.4f}, "
        f"accuracy={accuracy:.4f}, mlflow_run_id={mlflow_run_id}"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 1 classical baseline (val only).")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--baseline-config", default="configs/baseline.yaml")
    parser.add_argument("--mlflow-uri", default=None)
    parser.add_argument("--skip-mlflow", action="store_true")
    args = parser.parse_args()
    train_and_evaluate(
        data_config_path=args.data_config,
        baseline_config_path=args.baseline_config,
        mlflow_uri=args.mlflow_uri,
        skip_mlflow=args.skip_mlflow,
    )


if __name__ == "__main__":
    main()
