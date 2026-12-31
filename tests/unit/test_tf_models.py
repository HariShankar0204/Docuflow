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
from docuflow.models.train_cnn import rebuild_efficientnet_for_size  # noqa: E402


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


def test_rebuild_efficientnet_320_preserves_rescaling_and_save_load_parity(tmp_path: Path) -> None:
    weights_cache = Path.home() / ".keras" / "models" / "efficientnetb0_notop.h5"
    if not weights_cache.exists():
        pytest.skip("ImageNet weights not cached locally")

    init_model = build_efficientnet_b0(
        num_classes=16,
        image_size=224,
        weights="imagenet",
        trainable_backbone=False,
        unfreeze_top_n=0,
    )
    rebuilt, unfrozen = rebuild_efficientnet_for_size(
        init_model=init_model,
        num_classes=16,
        image_size=320,
        dropout=0.3,
        trainable_backbone=True,
        unfreeze_top_n=30,
    )
    init_bb = next(layer for layer in init_model.layers if isinstance(layer, keras.Model))
    new_bb = next(layer for layer in rebuilt.layers if isinstance(layer, keras.Model))
    assert len(new_bb.layers) == len(init_bb.layers)
    assert unfrozen > 0
    assert all(
        not layer.trainable
        for layer in new_bb.layers
        if isinstance(layer, keras.layers.BatchNormalization)
    )
    # Confirm post-Normalization Rescaling layer is present.
    assert sum(isinstance(layer, keras.layers.Rescaling) for layer in new_bb.layers) == 2

    x = tf.random.uniform((2, 320, 320, 3), 0.0, 255.0)
    before = rebuilt(x, training=False).numpy()
    ckpt = tmp_path / "rebuilt_320.keras"
    rebuilt.save(ckpt)
    loaded = keras.models.load_model(ckpt)
    after = loaded(x, training=False).numpy()
    np.testing.assert_allclose(before, after, atol=1e-4, rtol=1e-4)


def test_tiny_synthetic_training_and_serving_smoke(tmp_path: Path) -> None:
    """Train a tiny CNN on made-up images (zero dataset images) and verify reload/serving."""
    import hashlib

    from docuflow.serving.predictor import KerasClassifier

    rng = np.random.default_rng(42)
    num_classes = 16
    image_size = 64
    samples_per_class = 2
    n_samples = num_classes * samples_per_class

    paths: list[str] = []
    labels: list[int] = []
    for cls_idx in range(num_classes):
        for s_idx in range(samples_per_class):
            base = np.full((image_size, image_size), (cls_idx * 15) % 256, dtype=np.uint8)
            noise = rng.integers(0, 20, size=(image_size, image_size), dtype=np.uint8)
            arr = np.clip(base.astype(np.int16) + noise.astype(np.int16), 0, 255).astype(np.uint8)
            img_path = tmp_path / f"synth_c{cls_idx:02d}_{s_idx}.png"
            Image.fromarray(arr, mode="L").save(img_path)
            paths.append(str(img_path))
            labels.append(cls_idx)

    imgs = np.stack(
        [
            np.repeat(
                np.asarray(Image.open(p).convert("L"), dtype=np.float32)[:, :, None],
                repeats=3,
                axis=-1,
            )
            for p in paths
        ],
        axis=0,
    )
    y = np.asarray(labels, dtype=np.int32)
    assert imgs.shape == (n_samples, image_size, image_size, 3)

    keras.utils.set_random_seed(42)
    model = build_small_cnn(num_classes=num_classes, image_size=image_size, channels=3, dropout=0.1)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    history = model.fit(imgs, y, batch_size=8, epochs=2, verbose=0)
    losses = history.history["loss"]
    assert len(losses) == 2
    assert all(np.isfinite(loss) for loss in losses)

    ckpt_path = tmp_path / "synth_smoke.keras"
    model.save(ckpt_path)
    before = model.predict(imgs[:2], verbose=0)
    reloaded = keras.models.load_model(ckpt_path)
    after = reloaded.predict(imgs[:2], verbose=0)
    np.testing.assert_allclose(before, after, atol=1e-4, rtol=1e-4)

    sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    clf = KerasClassifier(
        model_path=ckpt_path,
        expected_sha256=sha,
        image_size=image_size,
        resize_mode="stretch",
        device="auto",
    )
    clf.load()
    assert clf.is_loaded() is True
    logits = clf.predict_logits(Image.open(paths[0]))
    assert logits.shape == (num_classes,)
    assert np.all(np.isfinite(logits))


def test_training_eval_and_serving_share_pil_resize_parity(tmp_path: Path) -> None:
    """Confirm tf.data default `pil_bilinear` matches serving preprocessing identically."""
    import pandas as pd
    from PIL import ImageDraw

    from docuflow.data.preprocessing import (
        DEFAULT_RESIZE_BACKEND,
        LEGACY_PHASE2_RESIZE_BACKEND,
        load_grayscale_image,
        preprocess_pil_for_model,
    )
    from docuflow.models.dataset_tf import make_manifest_dataset

    # High-res synthetic page with thin 1px black lines where AA vs non-AA differs sharply.
    im = Image.fromarray(np.full((1200, 900), 255, dtype=np.uint8), mode="L")
    draw = ImageDraw.Draw(im)
    for y in range(25, 1180, 19):
        draw.line([(40, y), (860, y)], fill=0, width=1)
    img_path = tmp_path / "thin_lines.png"
    im.save(img_path)

    df = pd.DataFrame([{"rel_path": "thin_lines.png", "label": "letter"}])
    ds_pil = make_manifest_dataset(
        df,
        raw_dir=tmp_path,
        class_to_idx={"letter": 0},
        image_size=320,
        resize_mode="stretch",
        batch_size=1,
        resize_backend=DEFAULT_RESIZE_BACKEND,
    )
    ds_tf_legacy = make_manifest_dataset(
        df,
        raw_dir=tmp_path,
        class_to_idx={"letter": 0},
        image_size=320,
        resize_mode="stretch",
        batch_size=1,
        resize_backend=LEGACY_PHASE2_RESIZE_BACKEND,
    )
    from_ds_pil = next(iter(ds_pil))[0].numpy()[0]
    from_ds_legacy = next(iter(ds_tf_legacy))[0].numpy()[0]
    from_serving = preprocess_pil_for_model(
        load_grayscale_image(img_path), image_size=320, channels=3, resize_mode="stretch"
    )

    np.testing.assert_array_equal(from_ds_pil, from_serving)
    assert float(np.max(np.abs(from_ds_pil - from_ds_legacy))) > 1.0
