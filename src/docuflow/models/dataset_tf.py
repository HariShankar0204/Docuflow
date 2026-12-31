"""Streaming tf.data input pipeline for grayscale documents in [0, 255] float32.

Canonical backend (`pil_bilinear`, default) calls `preprocess_pil_for_model` so training,
evaluation, golden scoring, and live serving share identical anti-aliased Pillow resizing.
Legacy backend (`tf_bilinear_no_aa`) is kept ONLY to reproduce historical Phase 2 numbers.
"""

from __future__ import annotations

from pathlib import Path

import keras
import numpy as np
import pandas as pd
import tensorflow as tf

from docuflow.data.preprocessing import (
    DEFAULT_RESIZE_BACKEND,
    LEGACY_PHASE2_RESIZE_BACKEND,
    VALID_RESIZE_BACKENDS,
    load_grayscale_image,
    preprocess_pil_for_model,
)

VALID_RESIZE_MODES = ("stretch", "pad_to_square")


def _pil_decode_and_resize_np(
    path_bytes: bytes,
    image_size: int,
    channels: int,
    resize_mode: str,
) -> np.ndarray:
    path_str = path_bytes.decode("utf-8") if isinstance(path_bytes, bytes) else str(path_bytes)
    img = load_grayscale_image(path_str)
    try:
        return preprocess_pil_for_model(
            img, image_size=int(image_size), channels=int(channels), resize_mode=str(resize_mode)
        )
    finally:
        img.close()


def _decode_and_resize(
    path: tf.Tensor,
    image_size: int,
    channels: int,
    resize_mode: str,
    resize_backend: str = LEGACY_PHASE2_RESIZE_BACKEND,
) -> tf.Tensor:
    if resize_backend == DEFAULT_RESIZE_BACKEND:
        img = tf.numpy_function(
            lambda p: _pil_decode_and_resize_np(p, image_size, channels, resize_mode),
            inp=[path],
            Tout=tf.float32,
        )
        img.set_shape((image_size, image_size, channels))
        return img

    if resize_backend != LEGACY_PHASE2_RESIZE_BACKEND:
        raise ValueError(
            f"Unknown resize_backend {resize_backend!r}; expected {VALID_RESIZE_BACKENDS}"
        )

    # Legacy Phase 2 path (`tf.image.resize` defaults to antialias=False).
    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=1, expand_animations=False)
    img = tf.cast(img, tf.float32)  # range [0, 255]

    if resize_mode == "stretch":
        img = tf.image.resize(img, [image_size, image_size], method="bilinear")
    elif resize_mode == "pad_to_square":
        # tf.image.resize_with_pad fills with 0 (black); invert so padding is 255 (white paper).
        img = 255.0 - tf.image.resize_with_pad(
            255.0 - img, image_size, image_size, method="bilinear"
        )
    else:
        raise ValueError(f"Unknown resize_mode {resize_mode!r}; expected {VALID_RESIZE_MODES}")

    img = tf.clip_by_value(img, 0.0, 255.0)
    if channels == 3:
        img = tf.repeat(img, repeats=3, axis=-1)
    img.set_shape((image_size, image_size, channels))
    return img


def build_augmentation_layer(aug_cfg: dict[str, float], seed: int = 42) -> keras.Sequential:
    """Document-safe augmentation (NO horizontal flip — mirrors text)."""
    return keras.Sequential(
        [
            keras.layers.RandomRotation(
                factor=float(aug_cfg["rotation_factor"]),
                fill_mode="constant",
                fill_value=255.0,
                seed=seed,
            ),
            keras.layers.RandomZoom(
                height_factor=float(aug_cfg["zoom_factor"]),
                fill_mode="constant",
                fill_value=255.0,
                seed=seed + 1,
            ),
            keras.layers.RandomBrightness(
                factor=float(aug_cfg["brightness_factor"]),
                value_range=(0, 255),
                seed=seed + 2,
            ),
            keras.layers.RandomContrast(
                factor=float(aug_cfg["contrast_factor"]),
                value_range=(0, 255),
                seed=seed + 3,
            ),
        ],
        name="doc_augmentation",
    )


def make_manifest_dataset(
    manifest_df: pd.DataFrame,
    raw_dir: Path,
    class_to_idx: dict[str, int],
    image_size: int = 224,
    channels: int = 3,
    resize_mode: str = "stretch",
    batch_size: int = 32,
    shuffle: bool = False,
    seed: int = 42,
    augmentation: keras.Sequential | None = None,
    resize_backend: str = DEFAULT_RESIZE_BACKEND,
) -> tf.data.Dataset:
    """Build a streaming tf.data.Dataset yielding (image_batch [0, 255], int32_label)."""
    if resize_mode not in VALID_RESIZE_MODES:
        raise ValueError(f"Unknown resize_mode {resize_mode!r}; expected {VALID_RESIZE_MODES}")
    if resize_backend not in VALID_RESIZE_BACKENDS:
        raise ValueError(
            f"Unknown resize_backend {resize_backend!r}; expected {VALID_RESIZE_BACKENDS}"
        )

    paths = [str(raw_dir / str(rel)) for rel in manifest_df["rel_path"].tolist()]
    labels = [int(class_to_idx[str(lbl)]) for lbl in manifest_df["label"].tolist()]

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(paths), seed=seed, reshuffle_each_iteration=True)

    def _load(p: tf.Tensor, y: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        img = _decode_and_resize(
            p,
            image_size=image_size,
            channels=channels,
            resize_mode=resize_mode,
            resize_backend=resize_backend,
        )
        return img, tf.cast(y, tf.int32)

    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size, drop_remainder=False)
    if augmentation is not None:
        ds = ds.map(
            lambda x, y: (tf.clip_by_value(augmentation(x, training=True), 0.0, 255.0), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    return ds.prefetch(tf.data.AUTOTUNE)


def make_folder_dataset(
    image_paths: list[Path],
    image_size: int = 224,
    channels: int = 3,
    resize_mode: str = "stretch",
    batch_size: int = 32,
    resize_backend: str = DEFAULT_RESIZE_BACKEND,
) -> tf.data.Dataset:
    """Build a streaming tf.data.Dataset yielding unlabeled image batches for OOD scoring."""
    if resize_backend not in VALID_RESIZE_BACKENDS:
        raise ValueError(
            f"Unknown resize_backend {resize_backend!r}; expected {VALID_RESIZE_BACKENDS}"
        )
    str_paths = [str(p) for p in image_paths]
    ds = tf.data.Dataset.from_tensor_slices(str_paths)
    ds = ds.map(
        lambda p: _decode_and_resize(
            p,
            image_size=image_size,
            channels=channels,
            resize_mode=resize_mode,
            resize_backend=resize_backend,
        ),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    return ds.batch(batch_size, drop_remainder=False).prefetch(tf.data.AUTOTUNE)
