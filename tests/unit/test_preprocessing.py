"""Unit tests for image preprocessing, quality statistics, and hashing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from docuflow.data.preprocessing import (
    compute_phash_hex,
    compute_quality_stats,
    compute_sha256,
    image_to_vector,
    load_grayscale_image,
)


def _save_rgb_pattern(path: Path, shift: int = 0) -> None:
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[:, :, 0] = (np.arange(64)[None, :] * 4 + shift) % 256
    arr[:, :, 1] = (np.arange(64)[:, None] * 4) % 256
    arr[16:48, 20:44, :] = 240
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def test_load_grayscale_and_vector_shape(tmp_path: Path) -> None:
    img_path = tmp_path / "sample.png"
    _save_rgb_pattern(img_path)

    gray = load_grayscale_image(img_path)
    assert gray.mode == "L"
    assert gray.size == (64, 64)

    vec = image_to_vector(gray, image_size=32)
    assert vec.shape == (1024,)
    assert vec.dtype == np.float32
    assert 0.0 <= float(vec.min()) <= float(vec.max()) <= 1.0


def test_quality_stats_distinguishes_blur_from_sharp() -> None:
    flat = Image.fromarray(np.full((32, 32), 120, dtype=np.uint8), mode="L")
    sharp_arr = np.zeros((32, 32), dtype=np.uint8)
    sharp_arr[::2, ::2] = 255
    sharp = Image.fromarray(sharp_arr, mode="L")

    flat_stats = compute_quality_stats(flat)
    sharp_stats = compute_quality_stats(sharp)

    assert flat_stats["width"] == 32
    assert flat_stats["height"] == 32
    assert flat_stats["brightness_mean"] == pytest.approx(120.0)
    assert flat_stats["blur_laplacian_var"] == pytest.approx(0.0)
    assert sharp_stats["blur_laplacian_var"] > flat_stats["blur_laplacian_var"]


def test_hashes_deterministic(tmp_path: Path) -> None:
    p1 = tmp_path / "a.png"
    p2 = tmp_path / "b.png"
    _save_rgb_pattern(p1)
    _save_rgb_pattern(p2)

    assert compute_sha256(p1) == compute_sha256(p2)
    assert compute_phash_hex(load_grayscale_image(p1)) == compute_phash_hex(
        load_grayscale_image(p2)
    )


def test_corrupt_image_raises(tmp_path: Path) -> None:
    bad = tmp_path / "corrupt.png"
    bad.write_bytes(b"not-an-image")
    with pytest.raises(Exception):  # noqa: B017 — Pillow raises UnidentifiedImageError/OSError
        load_grayscale_image(bad)
