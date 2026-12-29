"""Resumable Phase 2 Keras trainer (val only — never touches test or golden).

Features:
- Verifies locked Phase 1 manifest SHA-256s before training.
- Uses RTX 3050 memory growth + mixed_float16 (logits head stays float32).
- Saves `last.keras` every epoch, `best.keras` by `val_loss`, `history.csv` (append),
  and `run_state.json` so `--resume` picks up safely after any interruption.
- Logs metrics, curves, confusion matrix, and raw `val` logits to local MLflow.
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

from docuflow.models.cnn import (
    apply_backbone_freeze_policy,
    build_efficientnet_b0,
    build_small_cnn,
)
from docuflow.models.dataset_tf import build_augmentation_layer, make_manifest_dataset
from docuflow.utils.config import file_sha256, get_git_commit, load_env_file, load_yaml


def configure_gpu_and_precision(seed: int) -> str:
    """Enable dynamic VRAM growth, mixed_float16 on GPU, and deterministic seeds."""
    keras.utils.set_random_seed(seed)
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        keras.mixed_precision.set_global_policy("mixed_float16")
        return f"GPU ({len(gpus)} device, mixed_float16)"
    keras.mixed_precision.set_global_policy("float32")
    return "CPU (float32)"


def verify_manifest_hashes(
    data_cfg: dict[str, object], expected_hashes: dict[str, str]
) -> dict[str, Path]:
    """Check Phase 1 manifest SHA-256s; refuse to continue on any mismatch."""
    paths = data_cfg["paths"]  # type: ignore[index]
    mapping = {
        "train": Path(str(paths["train_manifest"])),
        "val": Path(str(paths["val_manifest"])),
        "test": Path(str(paths["test_manifest"])),
    }
    for split_name, expected in expected_hashes.items():
        if split_name == "golden":
            raise ValueError("Phase 2 training scripts must NEVER load golden.csv.")
        actual = file_sha256(mapping[split_name])
        if actual != expected:
            raise RuntimeError(
                f"Manifest SHA-256 mismatch for {split_name!r}: expected {expected}, got {actual}"
            )
    return mapping


def _save_training_curves(history_csv: Path, out_path: Path, title: str) -> None:
    if not history_csv.exists():
        return
    hdf = pd.read_csv(history_csv)
    if hdf.empty:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = hdf["epoch"].to_numpy() + 1
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, hdf["loss"], label="train")
    axes[0].plot(epochs, hdf["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, hdf["accuracy"], label="train")
    axes[1].plot(epochs, hdf["val_accuracy"], label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def _save_confusion_matrix(cm: np.ndarray, classes: list[str], out_path: Path, title: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig_size = max(7.0, 0.55 * len(classes) + 2.0)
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
            if val > 0:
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


class _RunStateCallback(keras.callbacks.Callback):
    """Persist last completed epoch after every epoch for safe resume."""

    def __init__(self, state_path: Path, base_state: dict[str, object]) -> None:
        super().__init__()
        self.state_path = state_path
        self.base_state = dict(base_state)

    def on_epoch_end(self, epoch: int, logs: dict[str, float] | None = None) -> None:
        self.base_state["last_completed_epoch"] = int(epoch)
        self.base_state["updated_at_utc"] = datetime.now(UTC).isoformat()
        if logs:
            self.base_state["last_val_loss"] = float(logs.get("val_loss", 0.0))
            self.base_state["last_val_accuracy"] = float(logs.get("val_accuracy", 0.0))
        self.state_path.write_text(json.dumps(self.base_state, indent=2) + "\n", encoding="utf-8")


def _resolve_resize_mode(exp_cfg: dict[str, object], prep_cfg: dict[str, object]) -> str:
    mode = str(exp_cfg["resize_mode"])
    if mode == "auto_from_winner":
        winner = prep_cfg.get("winner_resize_mode")
        if winner not in ("stretch", "pad_to_square"):
            raise ValueError(
                "preprocessing.winner_resize_mode is not set yet. Run small_cnn_stretch and "
                "small_cnn_pad first, then set winner_resize_mode in configs/phase2.yaml."
            )
        return str(winner)
    return mode


def rebuild_efficientnet_for_size(
    init_model: keras.Model,
    num_classes: int,
    image_size: int,
    dropout: float,
    trainable_backbone: bool,
    unfreeze_top_n: int,
) -> tuple[keras.Model, int]:
    """Rebuild EfficientNetB0 at a new input size using weights='imagenet' to keep rescaling_1.

    In Keras 3.16, EfficientNetB0(weights=None) omits the post-Normalization Rescaling layer
    (237 vs 238 layers) and leaves Normalization.mean/variance un-finalized at 0/1 during fit()
    even after set_weights(). Building with weights='imagenet' preserves exact layer topology
    and Normalization constants before overwriting trainable/transfer weights.
    """
    init_backbone = next(
        layer
        for layer in init_model.layers
        if isinstance(layer, keras.Model) and "efficientnet" in layer.name
    )
    model = build_efficientnet_b0(
        num_classes=num_classes,
        image_size=image_size,
        dropout=dropout,
        weights="imagenet",
        trainable_backbone=trainable_backbone,
        unfreeze_top_n=unfreeze_top_n,
    )
    backbone = next(
        layer
        for layer in model.layers
        if isinstance(layer, keras.Model) and "efficientnet" in layer.name
    )
    if len(backbone.layers) != len(init_backbone.layers):
        raise RuntimeError(
            f"EfficientNetB0 topology mismatch on resize rebuild: "
            f"init has {len(init_backbone.layers)} layers, rebuilt has {len(backbone.layers)}"
        )
    model.set_weights(init_model.get_weights())
    init_norms = [
        layer for layer in init_backbone.layers if isinstance(layer, keras.layers.Normalization)
    ]
    new_norms = [
        layer for layer in backbone.layers if isinstance(layer, keras.layers.Normalization)
    ]
    for init_n, new_n in zip(init_norms, new_norms, strict=True):
        if (
            init_n.mean is not None
            and new_n.mean is not None
            and not np.allclose(
                np.asarray(init_n.mean, dtype=np.float32),
                np.asarray(new_n.mean, dtype=np.float32),
                atol=1e-3,
            )
        ):
            raise RuntimeError(f"Normalization mean mismatch on {new_n.name}")
        if (
            init_n.variance is not None
            and new_n.variance is not None
            and not np.allclose(
                np.asarray(init_n.variance, dtype=np.float32),
                np.asarray(new_n.variance, dtype=np.float32),
                atol=1e-3,
            )
        ):
            raise RuntimeError(f"Normalization variance mismatch on {new_n.name}")
    unfrozen = apply_backbone_freeze_policy(
        backbone,
        trainable_backbone=trainable_backbone,
        unfreeze_top_n=unfreeze_top_n,
    )
    return model, unfrozen


def _build_or_load_model(
    exp_cfg: dict[str, object],
    num_classes: int,
    image_size: int,
    channels: int,
    art_root: Path,
    last_path: Path,
    resume: bool,
) -> tuple[keras.Model, int]:
    """Build fresh model, initialize from Stage A, or resume from last.keras."""
    if resume and last_path.exists():
        print(f"Resuming model from {last_path}...")
        return keras.models.load_model(last_path), 0

    arch = str(exp_cfg["arch"])
    dropout = float(exp_cfg["dropout"])
    if arch == "small_cnn":
        model = build_small_cnn(
            num_classes=num_classes,
            image_size=image_size,
            channels=channels,
            dropout=dropout,
        )
        return model, 0

    if arch == "efficientnet_b0":
        init_from = exp_cfg.get("init_from_experiment")
        trainable_bb = bool(exp_cfg.get("trainable_backbone", False))
        unfreeze_top_n = int(exp_cfg.get("unfreeze_top_n", 0))
        if init_from:
            init_best = art_root / str(init_from) / "best.keras"
            if not init_best.exists():
                raise FileNotFoundError(f"Missing init_from checkpoint: {init_best}")
            print(f"Loading Stage A best weights from {init_best}...")
            init_model = keras.models.load_model(init_best)
            init_size = int(init_model.input_shape[1])
            if init_size != image_size:
                print(
                    f"Rebuilding EfficientNetB0 at image_size={image_size} "
                    f"(transferring weights from {init_size}px checkpoint)..."
                )
                return rebuild_efficientnet_for_size(
                    init_model=init_model,
                    num_classes=num_classes,
                    image_size=image_size,
                    dropout=dropout,
                    trainable_backbone=trainable_bb,
                    unfreeze_top_n=unfreeze_top_n,
                )
            model = init_model
            backbone = next(
                layer
                for layer in model.layers
                if isinstance(layer, keras.Model) and "efficientnet" in layer.name
            )
            unfrozen = apply_backbone_freeze_policy(
                backbone,
                trainable_backbone=trainable_bb,
                unfreeze_top_n=unfreeze_top_n,
            )
            return model, unfrozen

        model = build_efficientnet_b0(
            num_classes=num_classes,
            image_size=image_size,
            dropout=dropout,
            weights="imagenet",
            trainable_backbone=trainable_bb,
            unfreeze_top_n=unfreeze_top_n,
        )
        return model, 0

    raise ValueError(f"Unsupported arch {arch!r}")


def run_experiment(
    config_path: str | Path,
    experiment: str,
    resume: bool = False,
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
) -> dict[str, object]:
    """Train one Phase 2 experiment on train, evaluate on val only, log to MLflow."""
    load_env_file()
    cfg = load_yaml(config_path)
    data_cfg = load_yaml(cfg["data"]["data_config"])
    expected_hashes = dict(cfg["data"]["expected_manifest_sha256"])
    manifest_paths = verify_manifest_hashes(data_cfg, expected_hashes)

    exp_cfg = dict(cfg["experiments"][experiment])
    prep_cfg = dict(cfg["preprocessing"])
    resize_mode = _resolve_resize_mode(exp_cfg, prep_cfg)
    image_size = int(exp_cfg.get("image_size", prep_cfg["image_size"]))
    channels = int(prep_cfg["channels"])
    seed = int(exp_cfg["seed"])
    batch_size = int(batch_size_override or exp_cfg["batch_size"])
    epochs = int(epochs_override or exp_cfg["epochs"])
    lr = float(exp_cfg["learning_rate"])
    patience = int(exp_cfg["patience"])

    device_desc = configure_gpu_and_precision(seed=seed)
    print(f"=== Phase 2 experiment={experiment} | resize={resize_mode} | device={device_desc} ===")

    classes = list(data_cfg["dataset"]["classes"])
    class_to_idx = {c: i for i, c in enumerate(classes)}
    raw_dir = Path(data_cfg["paths"]["raw_dir"])

    train_df = pd.read_csv(manifest_paths["train"])
    val_df = pd.read_csv(manifest_paths["val"])

    aug_layer = build_augmentation_layer(cfg["augmentation"], seed=seed)
    train_ds = make_manifest_dataset(
        train_df,
        raw_dir=raw_dir,
        class_to_idx=class_to_idx,
        image_size=image_size,
        channels=channels,
        resize_mode=resize_mode,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
        augmentation=aug_layer,
    )
    val_ds = make_manifest_dataset(
        val_df,
        raw_dir=raw_dir,
        class_to_idx=class_to_idx,
        image_size=image_size,
        channels=channels,
        resize_mode=resize_mode,
        batch_size=batch_size,
        shuffle=False,
    )

    art_root = Path(cfg["paths"]["artifacts_root"])
    art_dir = art_root / experiment
    art_dir.mkdir(parents=True, exist_ok=True)
    last_path = art_dir / "last.keras"
    best_path = art_dir / "best.keras"
    history_csv = art_dir / "history.csv"
    state_path = art_dir / "run_state.json"

    initial_epoch = 0
    if resume and state_path.exists() and last_path.exists():
        prev_state = json.loads(state_path.read_text(encoding="utf-8"))
        initial_epoch = int(prev_state.get("last_completed_epoch", -1)) + 1
        print(f"Resuming from initial_epoch={initial_epoch}/{epochs}")
    elif not resume and history_csv.exists():
        history_csv.unlink()

    model, unfrozen_layers = _build_or_load_model(
        exp_cfg=exp_cfg,
        num_classes=len(classes),
        image_size=image_size,
        channels=channels,
        art_root=art_root,
        last_path=last_path,
        resume=resume,
    )
    if not (resume and last_path.exists()):
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=lr),
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
        )

    base_state: dict[str, object] = {
        "experiment": experiment,
        "arch": str(exp_cfg["arch"]),
        "resize_mode": resize_mode,
        "image_size": image_size,
        "batch_size": batch_size,
        "epochs": epochs,
        "learning_rate": lr,
        "seed": seed,
        "train_manifest_sha256": expected_hashes["train"],
        "val_manifest_sha256": expected_hashes["val"],
        "last_completed_epoch": initial_epoch - 1,
    }
    callbacks: list[keras.callbacks.Callback] = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(best_path),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(last_path),
            save_best_only=False,
        ),
        keras.callbacks.CSVLogger(str(history_csv), append=resume),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True, verbose=1
        ),
        _RunStateCallback(state_path=state_path, base_state=base_state),
    ]

    if initial_epoch < epochs:
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs,
            initial_epoch=initial_epoch,
            callbacks=callbacks,
            verbose=2,
        )

    # Always score best saved checkpoint on `val` ONLY.
    best_model = keras.models.load_model(best_path)
    val_logits = np.asarray(best_model.predict(val_ds, verbose=0), dtype=np.float32)
    val_labels = np.asarray([class_to_idx[str(lbl)] for lbl in val_df["label"]], dtype=np.int64)
    val_preds = np.argmax(val_logits, axis=1)

    label_indices = list(range(len(classes)))
    val_macro_f1 = float(
        f1_score(val_labels, val_preds, labels=label_indices, average="macro", zero_division=0)
    )
    val_accuracy = float(accuracy_score(val_labels, val_preds))
    report_dict = classification_report(
        val_labels,
        val_preds,
        labels=label_indices,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(val_labels, val_preds, labels=label_indices)

    hdf = pd.read_csv(history_csv)
    best_row = hdf.loc[hdf["val_loss"].idxmin()]
    best_epoch = int(best_row["epoch"]) + 1
    best_val_loss = float(best_row["val_loss"])
    fit_best_val_acc = float(best_row["val_accuracy"])

    # Guard against silent save/load or preprocessing state drift (e.g., Normalization constants).
    logits_f64 = val_logits.astype(np.float64)
    shifted = logits_f64 - np.max(logits_f64, axis=1, keepdims=True)
    probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
    chosen_p = np.clip(probs[np.arange(len(val_labels)), val_labels], 1e-12, 1.0)
    reloaded_val_nll = float(-np.mean(np.log(chosen_p)))
    if abs(reloaded_val_nll - best_val_loss) > 0.015 or abs(val_accuracy - fit_best_val_acc) > 0.01:
        raise RuntimeError(
            f"Reloaded best.keras diverges from fit() history at epoch {best_epoch}: "
            f"fit=(loss={best_val_loss:.4f}, acc={fit_best_val_acc:.4f}) vs "
            f"reloaded=(loss={reloaded_val_nll:.4f}, acc={val_accuracy:.4f})"
        )

    np.save(art_dir / "val_logits.npy", val_logits)
    np.save(art_dir / "val_labels.npy", val_labels)

    fig_dir = Path(cfg["paths"]["figures_dir"])
    cm_png = fig_dir / f"phase2_{experiment}_val_cm.png"
    curve_png = fig_dir / f"phase2_{experiment}_curves.png"
    _save_confusion_matrix(
        cm, classes, cm_png, f"{experiment} Confusion Matrix (val, macro-F1={val_macro_f1:.3f})"
    )
    _save_training_curves(history_csv, curve_png, f"{experiment} ({resize_mode})")

    peak_vram_mb: float | None = None
    if tf.config.list_physical_devices("GPU"):
        mem = tf.config.experimental.get_memory_info("GPU:0")
        peak_vram_mb = round(mem["peak"] / 1024**2, 1)

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(str(cfg["mlflow"]["experiment_name"]))
    git_commit = get_git_commit()

    with mlflow.start_run(run_name=experiment) as run:
        run_id = run.info.run_id
        mlflow.log_params(
            {
                "experiment": experiment,
                "arch": str(exp_cfg["arch"]),
                "resize_mode": resize_mode,
                "image_size": image_size,
                "channels": channels,
                "batch_size": batch_size,
                "epochs_max": epochs,
                "learning_rate": lr,
                "dropout": float(exp_cfg["dropout"]),
                "unfrozen_non_bn_layers": unfrozen_layers,
                "seed": seed,
                "device": device_desc,
                "git_commit": git_commit,
                "train_manifest_sha256": expected_hashes["train"],
                "val_manifest_sha256": expected_hashes["val"],
                "eval_split": "val",
            }
        )
        for row in hdf.itertuples(index=False):
            step = int(row.epoch) + 1
            mlflow.log_metrics(
                {
                    "train_loss": float(row.loss),
                    "val_loss": float(row.val_loss),
                    "train_accuracy": float(row.accuracy),
                    "val_accuracy_epoch": float(row.val_accuracy),
                },
                step=step,
            )
        mlflow.log_metrics(
            {
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "val_macro_f1": val_macro_f1,
                "val_accuracy": val_accuracy,
            }
        )
        for cls in classes:
            mlflow.log_metric(
                f"val_f1_{cls.replace(' ', '_')}", float(report_dict[cls]["f1-score"])
            )
        if peak_vram_mb is not None:
            mlflow.log_metric("peak_vram_mb", peak_vram_mb)
        mlflow.log_artifact(str(cm_png), artifact_path="plots")
        mlflow.log_artifact(str(curve_png), artifact_path="plots")
        mlflow.log_artifact(str(history_csv), artifact_path="history")

    per_class = {
        cls: {
            "precision": float(report_dict[cls]["precision"]),
            "recall": float(report_dict[cls]["recall"]),
            "f1-score": float(report_dict[cls]["f1-score"]),
            "support": int(report_dict[cls]["support"]),
        }
        for cls in classes
    }
    metrics: dict[str, object] = {
        "experiment": experiment,
        "arch": str(exp_cfg["arch"]),
        "resize_mode": resize_mode,
        "image_size": image_size,
        "eval_split": "val",
        "batch_size": batch_size,
        "epochs_completed": int(len(hdf)),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "val_macro_f1": val_macro_f1,
        "val_accuracy": val_accuracy,
        "peak_vram_mb": peak_vram_mb,
        "device": device_desc,
        "git_commit": git_commit,
        "train_manifest_sha256": expected_hashes["train"],
        "val_manifest_sha256": expected_hashes["val"],
        "mlflow_run_id": run_id,
        "per_class": per_class,
        "created_at_utc": datetime.now(UTC).isoformat(),
    }
    metrics_path = art_dir / "val_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(
        f"DONE {experiment} ({resize_mode}): best_epoch={best_epoch}/{len(hdf)}, "
        f"val_loss={best_val_loss:.4f}, val_macro_f1={val_macro_f1:.4f}, "
        f"val_acc={val_accuracy:.4f}, peak_vram_mb={peak_vram_mb}, run_id={run_id}"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Phase 2 Keras model (val only).")
    parser.add_argument("--config", default="configs/phase2.yaml")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()
    run_experiment(
        config_path=args.config,
        experiment=args.experiment,
        resume=args.resume,
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
    )


if __name__ == "__main__":
    main()
