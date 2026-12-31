"""Thin in-memory Tesseract OCR wrapper (never writes images or logs extracted text)."""

from __future__ import annotations

import shutil
import time

import pytesseract
from PIL import Image


def is_tesseract_available() -> bool:
    """Return True if the `tesseract` binary is reachable on PATH."""
    return shutil.which("tesseract") is not None


def run_ocr(
    img: Image.Image,
    *,
    psm: int = 6,
    max_side: int = 2400,
    lang: str = "eng",
    timeout_seconds: int = 30,
) -> tuple[list[str], float]:
    """Run Tesseract OCR in memory on a PIL image; return (non-empty lines, latency_ms).

    Downscales ultra-large scans (e.g. 4961x7016 A4 600-DPI receipts) to `max_side` to keep
    CPU latency bounded while preserving crisp text legibility. Never logs OCR text.
    """
    gray = img if img.mode == "L" else img.convert("L")
    w, h = gray.size
    longest = max(w, h)
    if max_side > 0 and longest > max_side:
        scale = max_side / float(longest)
        gray = gray.resize(
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            Image.Resampling.LANCZOS,
        )

    config = f"--oem 3 --psm {int(psm)}"
    t0 = time.perf_counter()
    raw_text = pytesseract.image_to_string(gray, lang=lang, config=config, timeout=timeout_seconds)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    return lines, float(latency_ms)
