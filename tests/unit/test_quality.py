"""Unit tests for in-memory upload validation and scan quality gate."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image, ImageFilter

from docuflow.data.quality import (
    ImageTooLargeError,
    UnreadableImageError,
    UnsupportedMediaError,
    compute_extended_quality_stats,
    evaluate_quality_gate,
    validate_and_decode_image,
)
from docuflow.utils.config import load_yaml

DEFAULT_LIMITS = {
    "max_upload_mb": 10.0,
    "max_width": 2000,
    "max_height": 2000,
    "max_pixels": 2_000_000,
    "allowed_formats": ["PNG", "JPEG", "TIFF", "WEBP"],
    "reject_multipage_tiff": True,
}


def _encode(img: Image.Image, fmt: str) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_validate_accepts_valid_png_jpeg_and_single_tiff() -> None:
    img = Image.fromarray(np.full((64, 64), 180, dtype=np.uint8), mode="L")
    for fmt in ("PNG", "JPEG", "TIFF", "WEBP"):
        out = validate_and_decode_image(_encode(img, fmt), **DEFAULT_LIMITS)
        assert out.mode == "L"
        assert out.size == (64, 64)


def test_validate_rejects_empty_and_corrupt_bytes_with_400() -> None:
    with pytest.raises(UnreadableImageError) as exc_empty:
        validate_and_decode_image(b"", **DEFAULT_LIMITS)
    assert exc_empty.value.status_code == 400

    with pytest.raises(UnreadableImageError) as exc_bad:
        validate_and_decode_image(b"not-an-image-at-all", **DEFAULT_LIMITS)
    assert exc_bad.value.status_code == 400


def test_validate_rejects_unsupported_magic_bytes_with_415() -> None:
    img = Image.fromarray(np.full((32, 32), 200, dtype=np.uint8), mode="L")
    gif_bytes = _encode(img, "GIF")
    with pytest.raises(UnsupportedMediaError) as exc:
        validate_and_decode_image(gif_bytes, **DEFAULT_LIMITS)
    assert exc.value.status_code == 415


def test_validate_rejects_multipage_tiff_with_415() -> None:
    page1 = Image.fromarray(np.full((48, 48), 220, dtype=np.uint8), mode="L")
    page2 = Image.fromarray(np.full((48, 48), 100, dtype=np.uint8), mode="L")
    buf = io.BytesIO()
    page1.save(buf, format="TIFF", save_all=True, append_images=[page2])
    with pytest.raises(UnsupportedMediaError, match="Multi-page TIFF") as exc:
        validate_and_decode_image(buf.getvalue(), **DEFAULT_LIMITS)
    assert exc.value.status_code == 415


def test_validate_rejects_oversized_bytes_and_pixel_dimensions_with_413() -> None:
    img = Image.fromarray(np.full((120, 120), 200, dtype=np.uint8), mode="L")
    raw = _encode(img, "PNG")
    with pytest.raises(ImageTooLargeError) as exc_bytes:
        validate_and_decode_image(raw, **{**DEFAULT_LIMITS, "max_upload_mb": 0.0001})
    assert exc_bytes.value.status_code == 413

    tall = Image.fromarray(np.full((2500, 10), 200, dtype=np.uint8), mode="L")
    with pytest.raises(ImageTooLargeError, match="dimensions") as exc_dim:
        validate_and_decode_image(
            _encode(tall, "PNG"), **{**DEFAULT_LIMITS, "max_width": 2000, "max_height": 2000}
        )
    assert exc_dim.value.status_code == 413

    big_area = Image.fromarray(np.full((1500, 1500), 200, dtype=np.uint8), mode="L")
    with pytest.raises(ImageTooLargeError, match="pixel count") as exc_px:
        validate_and_decode_image(
            _encode(big_area, "PNG"), **{**DEFAULT_LIMITS, "max_pixels": 1_000_000}
        )
    assert exc_px.value.status_code == 413


def test_quality_gate_flags_blank_blurry_tiny_and_skips_null_bounds() -> None:
    blank = Image.fromarray(np.full((300, 300), 252, dtype=np.uint8), mode="L")
    b_stats = compute_extended_quality_stats(blank)
    flags = evaluate_quality_gate(
        b_stats,
        {
            "min_width": 200,
            "min_height": 200,
            "min_blur_laplacian_var": 50.0,
            "min_brightness_mean": 40.0,
            "max_brightness_mean": 250.0,
            "min_brightness_std": 10.0,
            "max_near_white_ratio": 0.98,
            "max_near_black_ratio": 0.50,
        },
    )
    assert "blurry" in flags
    assert "too_bright" in flags
    assert "low_contrast" in flags
    assert "mostly_blank_white" in flags

    # Unlocked (all None) gate must pass every image cleanly.
    assert evaluate_quality_gate(b_stats, {"min_width": None, "min_blur_laplacian_var": None}) == []

    tiny_sharp = Image.fromarray(
        np.indices((64, 64)).sum(axis=0).astype(np.uint8) % 2 * 255, mode="L"
    )
    t_stats = compute_extended_quality_stats(tiny_sharp)
    s_blur = compute_extended_quality_stats(tiny_sharp.filter(ImageFilter.GaussianBlur(radius=4)))
    assert float(t_stats["blur_laplacian_var"]) > float(s_blur["blur_laplacian_var"])
    assert set(evaluate_quality_gate(t_stats, {"min_width": 200, "min_height": 200})) == {
        "too_narrow",
        "too_short",
    }


def test_phase3_config_locks_quality_gate() -> None:
    cfg = load_yaml("configs/phase3.yaml")
    qg = cfg["quality_gate"]
    assert qg["locked"] is True
    assert qg["derived_from_split"] == "val"
    assert qg["applies_to_endpoints"] == ["/classify", "/extract"]
    assert qg["min_width"] == 200
    assert qg["min_height"] == 200
    assert qg["min_blur_laplacian_var"] == pytest.approx(75.0)
    assert qg["min_brightness_mean"] == pytest.approx(74.74)
    assert qg["max_brightness_mean"] == pytest.approx(254.51)
    assert qg["min_brightness_std"] == pytest.approx(9.19)
    assert qg["max_near_white_ratio"] == pytest.approx(0.9964)
    assert qg["max_near_black_ratio"] == pytest.approx(0.6926)


def test_phase3_config_upload_and_extract_policy() -> None:
    cfg = load_yaml("configs/phase3.yaml")
    up = cfg["upload_limits"]
    assert up["max_upload_mb"] == 10
    assert up["max_width"] == 6000
    assert up["max_height"] == 8000
    assert up["max_pixels"] == 40_000_000
    assert up["reject_multipage_tiff"] is True

    ex = cfg["extract"]
    assert ex["always_review"] is True
    assert ex["decision_policy"] == "always_review"
    assert ex["writes_to_review_queue"] is False
