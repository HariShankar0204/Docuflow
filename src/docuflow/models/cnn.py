"""Keras 3 CNN builders: small scratch CNN and EfficientNetB0 transfer learning.

Both architectures return raw linear logits in float32 (compatible with mixed_float16
training and post-hoc temperature scaling).
"""

from __future__ import annotations

import keras
from keras import layers


def build_small_cnn(
    num_classes: int = 16,
    image_size: int = 224,
    channels: int = 3,
    dropout: float = 0.3,
) -> keras.Model:
    """Compact 4-block CNN trained from scratch on [0, 255] grayscale document scans."""
    inputs = keras.Input(shape=(image_size, image_size, channels), name="image")
    x = layers.Rescaling(scale=1.0 / 255.0, name="rescale_0_1")(inputs)
    for idx, filters in enumerate((32, 64, 128, 256), start=1):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"conv{idx}")(x)
        x = layers.BatchNormalization(name=f"bn{idx}")(x)
        x = layers.ReLU(name=f"relu{idx}")(x)
        x = layers.MaxPooling2D(pool_size=2, name=f"pool{idx}")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    logits = layers.Dense(num_classes, dtype="float32", name="logits")(x)
    return keras.Model(inputs=inputs, outputs=logits, name="small_cnn")


def apply_backbone_freeze_policy(
    backbone: keras.Model,
    trainable_backbone: bool,
    unfreeze_top_n: int = 0,
) -> int:
    """Configure EfficientNetB0 trainability; always keep BatchNormalization layers frozen."""
    if not trainable_backbone:
        backbone.trainable = False
        return 0

    backbone.trainable = True
    cutoff = max(0, len(backbone.layers) - max(0, unfreeze_top_n))
    unfrozen = 0
    for idx, layer in enumerate(backbone.layers):
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        elif idx >= cutoff:
            layer.trainable = True
            unfrozen += 1
        else:
            layer.trainable = False
    return unfrozen


def build_efficientnet_b0(
    num_classes: int = 16,
    image_size: int = 224,
    dropout: float = 0.3,
    weights: str | None = "imagenet",
    trainable_backbone: bool = False,
    unfreeze_top_n: int = 0,
) -> keras.Model:
    """EfficientNetB0 transfer model expecting [0, 255] 3-channel input (built-in Rescaling)."""
    inputs = keras.Input(shape=(image_size, image_size, 3), name="image")
    backbone = keras.applications.EfficientNetB0(
        include_top=False,
        weights=weights,
        input_shape=(image_size, image_size, 3),
    )
    apply_backbone_freeze_policy(
        backbone, trainable_backbone=trainable_backbone, unfreeze_top_n=unfreeze_top_n
    )
    # In Stage A, backbone.trainable=False keeps BN moving stats frozen automatically.
    # In Stage B, BN layers are explicitly set trainable=False so their stats stay frozen too.
    x = backbone(inputs)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    logits = layers.Dense(num_classes, dtype="float32", name="logits")(x)
    return keras.Model(inputs=inputs, outputs=logits, name="docuflow_effnetb0")
