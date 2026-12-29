"""TensorFlow/Keras unit tests (explicitly skipped in CPU-only CI without TensorFlow)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

tf = pytest.importorskip("tensorflow", reason="TensorFlow not installed in CPU-only CI")
keras = pytest.importorskip("keras", reason="Keras not installed in CPU-only CI")

from docuflow.models.cnn import (  # noqa: E402
    apply_backbone_freeze_policy,
    build_efficientnet_b0,
    build_small_cnn,
)
from docuflow.models.dataset_tf import _decode_and_resize  # noqa: E402


def test_pad_to_square_uses_white_padding_and_keeps_range(tmp_path: Path) -> None:
    # Tall narrow dark rectangle so top/bottom/left/right padding is unmistakable.
    arr = np.full((100, 40), 20, dtype=np.uint8)
    img_path = tmp_path / "tall.png"
    Image.fromarray(arr, mode="L").save(img_path)

    padded = _decode_and_resize(
        tf.constant(str(img_path)), image_size=64, channels=3, resize_mode="pad_to_square"
    ).numpy()
    stretched = _decode_and_resize(
        tf.constant(str(img_path)), image_size=64, channels=3, resize_mode="stretch"
    ).numpy()

    assert padded.shape == (64, 64, 3)
    assert stretched.shape == (64, 64, 3)
    # Left border in padded image must be white (255), whereas stretched is dark (20).
    assert float(padded[32, 0, 0]) == pytest.approx(255.0, abs=1.0)
    assert float(stretched[32, 0, 0]) == pytest.approx(20.0, abs=1.0)


def test_small_cnn_returns_float32_logits() -> None:
    model = build_small_cnn(num_classes=16, image_size=64, channels=3)
    out = model(tf.random.uniform((2, 64, 64, 3), 0.0, 255.0), training=False)
    assert out.shape == (2, 16)
    assert out.dtype == tf.float32


def test_efficientnet_stage_b_keeps_batchnorm_frozen() -> None:
    model = build_efficientnet_b0(
        num_classes=16,
        image_size=224,
        weights=None,
        trainable_backbone=True,
        unfreeze_top_n=30,
    )
    backbone = next(layer for layer in model.layers if isinstance(layer, keras.Model))
    bn_layers = [
        layer for layer in backbone.layers if isinstance(layer, keras.layers.BatchNormalization)
    ]
    assert len(bn_layers) > 0
    assert all(not layer.trainable for layer in bn_layers)
    unfrozen = apply_backbone_freeze_policy(backbone, trainable_backbone=True, unfreeze_top_n=30)
    assert unfrozen > 0
    assert all(not layer.trainable for layer in bn_layers)
