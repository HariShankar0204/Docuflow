"""In-memory upload validation (magic bytes, dimensions, multi-page TIFF) and scan quality gate.

Pure NumPy/Pillow (no TensorFlow import) so it runs identically in CPU-only CI and serving.
"""

from __future__ import annotations

import io
from collections.abc import Mapping

import numpy as np
from PIL import Image, UnidentifiedImageError

from docuflow.data.preprocessing import compute_quality_stats


class ImageValidationError(Exception):
    """Structured upload validation failure mapped cleanly to an HTTP status code."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class UnreadableImageError(ImageValidationError):
    """400: empty, truncated, or corrupted image bytes."""

    def __init__(self, detail: str) -> None:
        super().__init__(400, detail)


class ImageTooLargeError(ImageValidationError):
    """413: byte payload or pixel dimensions exceed configured safety limits."""

    def __init__(self, detail: str) -> None:
        super().__init__(413, detail)


class UnsupportedMediaError(ImageValidationError):
    """415: unsupported file format (by magic bytes) or disallowed multi-page TIFF."""

    def __init__(self, detail: str) -> None:
        super().__init__(415, detail)


def validate_and_decode_image(
    raw_bytes: bytes,
    *,
    max_upload_mb: float,
    max_width: int,
    max_height: int,
    max_pixels: int,
    allowed_formats: list[str] | tuple[str, ...] | set[str],
    reject_multipage_tiff: bool = True,
) -> Image.Image:
    """Validate uploaded bytes strictly in memory and decode to 8-bit grayscale ('L').

    Checks size before opening, inspects actual magic-byte format and dimensions before
    decoding pixels, rejects multi-page TIFFs, and never writes uploads to disk.
    """
    if not raw_bytes:
        raise UnreadableImageError("Uploaded image file is empty.")

    max_bytes = int(max_upload_mb * 1024 * 1024)
    if len(raw_bytes) > max_bytes:
        raise ImageTooLargeError(f"Uploaded file exceeds maximum size of {max_upload_mb:g} MB.")

    allowed = {fmt.upper() for fmt in allowed_formats}
    try:
        img = Image.open(io.BytesIO(raw_bytes))
    except Image.DecompressionBombError as exc:
        raise ImageTooLargeError("Image exceeds safe pixel-count limit.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise UnreadableImageError("Uploaded file could not be recognized as an image.") from exc

    with img:
        fmt = (img.format or "").upper()
        if fmt not in allowed:
            raise UnsupportedMediaError(
                f"Unsupported image format {fmt or 'UNKNOWN'!r}; "
                f"allowed formats: {sorted(allowed)}."
            )
        if reject_multipage_tiff and fmt == "TIFF" and int(getattr(img, "n_frames", 1)) > 1:
            raise UnsupportedMediaError("Multi-page TIFF images are not supported.")

        width, height = img.size
        if width <= 0 or height <= 0:
            raise UnreadableImageError("Image has invalid non-positive dimensions.")
        if width > max_width or height > max_height:
            raise ImageTooLargeError(
                f"Image dimensions ({width}x{height}) exceed limit ({max_width}x{max_height})."
            )
        if width * height > max_pixels:
            raise ImageTooLargeError(
                f"Image pixel count ({width * height}) exceeds limit ({max_pixels})."
            )

        try:
            img.load()
        except Image.DecompressionBombError as exc:
            raise ImageTooLargeError("Image exceeds safe pixel-count limit.") from exc
        except (OSError, SyntaxError, ValueError) as exc:
            raise UnreadableImageError("Uploaded image appears corrupted or truncated.") from exc
        return img.convert("L")


def compute_extended_quality_stats(img: Image.Image) -> dict[str, float | int]:
    """Compute scan quality metrics including blank-white and solid-black pixel ratios."""
    gray = img if img.mode == "L" else img.convert("L")
    base = compute_quality_stats(gray)
    arr = np.asarray(gray, dtype=np.uint8)
    base["near_white_ratio"] = float(np.mean(arr >= 245))
    base["near_black_ratio"] = float(np.mean(arr <= 15))
    base["ink_ratio"] = float(np.mean(arr < 200))
    return base


def evaluate_quality_gate(
    stats: Mapping[str, float | int],
    gate_cfg: Mapping[str, object],
) -> list[str]:
    """Return triggered quality-gate flags; empty list means the scan passed."""
    flags: list[str] = []

    def _bound(key: str) -> float | None:
        val = gate_cfg.get(key)
        return float(val) if val is not None else None  # type: ignore[arg-type]

    min_w = _bound("min_width")
    min_h = _bound("min_height")
    min_blur = _bound("min_blur_laplacian_var")
    min_bright = _bound("min_brightness_mean")
    max_bright = _bound("max_brightness_mean")
    min_std = _bound("min_brightness_std")
    max_white = _bound("max_near_white_ratio")
    max_black = _bound("max_near_black_ratio")

    if min_w is not None and float(stats["width"]) < min_w:
        flags.append("too_narrow")
    if min_h is not None and float(stats["height"]) < min_h:
        flags.append("too_short")
    if min_blur is not None and float(stats["blur_laplacian_var"]) < min_blur:
        flags.append("blurry")
    if min_bright is not None and float(stats["brightness_mean"]) < min_bright:
        flags.append("too_dark")
    if max_bright is not None and float(stats["brightness_mean"]) > max_bright:
        flags.append("too_bright")
    if min_std is not None and float(stats["brightness_std"]) < min_std:
        flags.append("low_contrast")
    if max_white is not None and float(stats["near_white_ratio"]) > max_white:
        flags.append("mostly_blank_white")
    if max_black is not None and float(stats["near_black_ratio"]) > max_black:
        flags.append("mostly_black")
    return flags
