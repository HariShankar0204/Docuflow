"""Image loading, baseline feature extraction, quality stats, and hashing."""

from __future__ import annotations

from pathlib import Path

import imagehash
import numpy as np
from PIL import Image

from docuflow.utils.config import file_sha256

SUPPORTED_IMAGE_SUFFIXES: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
)


def load_grayscale_image(path: str | Path) -> Image.Image:
    """Open an image file, force full decode, and convert to 8-bit grayscale ('L')."""
    with Image.open(path) as img:
        img.load()
        return img.convert("L")


def image_to_vector(img: Image.Image, image_size: int = 32) -> np.ndarray:
    """Resize a grayscale image to (image_size, image_size) and flatten to [0, 1] float32."""
    gray = img if img.mode == "L" else img.convert("L")
    resized = gray.resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    return arr.reshape(-1)


def compute_blur_laplacian_var(gray_arr: np.ndarray) -> float:
    """Estimate image sharpness via variance of a 3x3 discrete Laplacian (pure NumPy)."""
    if gray_arr.shape[0] < 3 or gray_arr.shape[1] < 3:
        return 0.0
    arr = gray_arr.astype(np.float32, copy=False)
    lap = arr[:-2, 1:-1] + arr[2:, 1:-1] + arr[1:-1, :-2] + arr[1:-1, 2:] - 4.0 * arr[1:-1, 1:-1]
    return float(np.var(lap))


def compute_quality_stats(img: Image.Image) -> dict[str, float | int]:
    """Compute basic scan quality metrics (dimensions, brightness, Laplacian blur score)."""
    gray = img if img.mode == "L" else img.convert("L")
    arr = np.asarray(gray, dtype=np.float32)
    return {
        "width": int(gray.width),
        "height": int(gray.height),
        "brightness_mean": float(np.mean(arr)),
        "brightness_std": float(np.std(arr)),
        "blur_laplacian_var": compute_blur_laplacian_var(arr),
    }


def compute_phash_hex(img: Image.Image, hash_size: int = 8) -> str:
    """Compute perceptual hash (pHash) as a lowercase hex string."""
    gray = img if img.mode == "L" else img.convert("L")
    return str(imagehash.phash(gray, hash_size=hash_size))


def compute_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of raw file bytes."""
    return file_sha256(path)


DEFAULT_RESIZE_BACKEND = "pil_bilinear"
LEGACY_PHASE2_RESIZE_BACKEND = "tf_bilinear_no_aa"
VALID_RESIZE_BACKENDS: tuple[str, ...] = (DEFAULT_RESIZE_BACKEND, LEGACY_PHASE2_RESIZE_BACKEND)


def preprocess_pil_for_model(
    img: Image.Image,
    image_size: int,
    channels: int = 3,
    resize_mode: str = "stretch",
) -> np.ndarray:
    """Canonical resize shared by serving, golden evaluation, and training/eval.

    Uses Pillow `BILINEAR` (anti-aliased on downscale, preserving thin scanned text strokes)
    and returns float32 in [0, 255] with shape `(image_size, image_size, channels)`.
    """
    gray = img if img.mode == "L" else img.convert("L")
    size = int(image_size)
    if resize_mode == "stretch":
        resized = gray.resize((size, size), Image.Resampling.BILINEAR)
    elif resize_mode == "pad_to_square":
        w, h = gray.size
        scale = size / float(max(w, h))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        scaled = gray.resize((new_w, new_h), Image.Resampling.BILINEAR)
        canvas = Image.new("L", (size, size), color=255)
        canvas.paste(scaled, ((size - new_w) // 2, (size - new_h) // 2))
        resized = canvas
    else:
        raise ValueError(
            f"Unknown resize_mode {resize_mode!r}; expected 'stretch' or 'pad_to_square'"
        )
    arr = np.asarray(resized, dtype=np.float32)
    if channels == 3:
        return np.repeat(arr[:, :, None], repeats=3, axis=-1)
    if channels == 1:
        return arr[:, :, None]
    raise ValueError(f"Unsupported channels={channels}; expected 1 or 3")
