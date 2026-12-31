"""In-memory OCR engine adapters for Phase 3b Step 1 comparison.

Engines:
- `tesseract_raw`: Phase 3 baseline (`tesseract`, `psm=6`, `max_side=2400`).
- `tesseract_cleanup`: general OpenCV illumination normalization + Otsu binarization
  followed by the same Tesseract settings (`psm=6`, `max_side=2400`).
- `rapidocr_ppocr`: unified `rapidocr` v3 + `onnxruntime` CPU with bundled PP-OCRv6 small
  models (Apache-2.0). Lazy-imported so `.venv` / CPU CI stays unchanged.

Privacy rule: never write images to disk or log extracted text.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from PIL import Image

from docuflow.ocr.tesseract_ocr import run_ocr as run_tesseract_raw

_RAPIDOCR_ENGINES: dict[int, Any] = {}


def _resize_max_side(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    longest = max(w, h)
    if max_side > 0 and longest > max_side:
        scale = max_side / float(longest)
        return img.resize(
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            Image.Resampling.LANCZOS,
        )
    return img


def preprocess_document_opencv(img: Image.Image, *, max_side: int = 2400) -> Image.Image:
    """Apply general shadow/illumination normalization + Otsu binarization via OpenCV."""
    import cv2

    gray_pil = _resize_max_side(img if img.mode == "L" else img.convert("L"), max_side)
    gray = np.asarray(gray_pil, dtype=np.uint8)
    # Estimate slow illumination field with a wide Gaussian blur, then divide out shadows.
    bg = cv2.GaussianBlur(gray, (51, 51), 0)
    bg = np.maximum(bg, 1)
    norm = cv2.divide(gray, bg, scale=255)
    _, binary = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return Image.fromarray(binary, mode="L")


def run_tesseract_raw_engine(
    img: Image.Image,
    *,
    psm: int = 6,
    max_side: int = 2400,
    lang: str = "eng",
) -> tuple[list[str], list[list[list[float]]] | None, list[float] | None, float]:
    """Run raw Tesseract matching Phase 3 baseline."""
    lines, latency_ms = run_tesseract_raw(img, psm=psm, max_side=max_side, lang=lang)
    return lines, None, None, latency_ms


def run_tesseract_cleanup_engine(
    img: Image.Image,
    *,
    psm: int = 6,
    max_side: int = 2400,
    lang: str = "eng",
) -> tuple[list[str], list[list[list[float]]] | None, list[float] | None, float]:
    """Run general OpenCV cleanup + Tesseract; includes cleanup time in `latency_ms`."""
    t0 = time.perf_counter()
    cleaned = preprocess_document_opencv(img, max_side=max_side)
    # `max_side=0` prevents a second resize since preprocessing already resized once.
    lines, _ = run_tesseract_raw(cleaned, psm=psm, max_side=0, lang=lang)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return lines, None, None, float(latency_ms)


def get_rapidocr_engine(*, max_side: int = 2400) -> tuple[Any, float]:
    """Lazily create/cache a CPU-only RapidOCR v3 ONNX Runtime engine."""
    if max_side in _RAPIDOCR_ENGINES:
        return _RAPIDOCR_ENGINES[max_side], 0.0

    from rapidocr import EngineType, RapidOCR

    t0 = time.perf_counter()
    engine = RapidOCR(
        params={
            "Global.log_level": "error",
            "Global.max_side_len": int(max_side),
            "Global.use_det": True,
            "Global.use_cls": True,
            "Global.use_rec": True,
            "Det.engine_type": EngineType.ONNXRUNTIME,
            "Cls.engine_type": EngineType.ONNXRUNTIME,
            "Rec.engine_type": EngineType.ONNXRUNTIME,
            "EngineConfig.onnxruntime.use_cuda": False,
        }
    )
    init_ms = (time.perf_counter() - t0) * 1000.0
    _RAPIDOCR_ENGINES[max_side] = engine
    return engine, float(init_ms)


def run_rapidocr_engine(
    img: Image.Image,
    *,
    max_side: int = 2400,
) -> tuple[list[str], list[list[list[float]]] | None, list[float] | None, float]:
    """Run RapidOCR v3 (bundled PP-OCRv6 small + ONNX Runtime CPU) on a PIL image.

    Passes an RGB PIL image so RapidOCR's LoadImage handles RGB->BGR conversion cleanly.
    """
    engine, _ = get_rapidocr_engine(max_side=max_side)
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    t0 = time.perf_counter()
    out = engine(rgb)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    if out is None or out.txts is None:
        return [], [], [], float(latency_ms)

    lines = [str(t).strip() for t in out.txts]
    scores = [round(float(s), 4) for s in out.scores] if out.scores is not None else []
    boxes: list[list[list[float]]] = []
    if out.boxes is not None:
        for poly in np.asarray(out.boxes, dtype=np.float32):
            boxes.append([[round(float(x), 1), round(float(y), 1)] for x, y in poly])

    # Keep only non-empty text lines while preserving index alignment with boxes/scores.
    kept_lines: list[str] = []
    kept_boxes: list[list[list[float]]] = []
    kept_scores: list[float] = []
    for idx, txt in enumerate(lines):
        if not txt:
            continue
        kept_lines.append(txt)
        if idx < len(boxes):
            kept_boxes.append(boxes[idx])
        if idx < len(scores):
            kept_scores.append(scores[idx])

    return kept_lines, kept_boxes, kept_scores, float(latency_ms)


def run_ocr_engine(
    engine_name: str,
    img: Image.Image,
    *,
    psm: int = 6,
    max_side: int = 2400,
    lang: str = "eng",
) -> tuple[list[str], list[list[list[float]]] | None, list[float] | None, float]:
    """Dispatch OCR engine by name."""
    if engine_name == "tesseract_raw":
        return run_tesseract_raw_engine(img, psm=psm, max_side=max_side, lang=lang)
    if engine_name == "tesseract_cleanup":
        return run_tesseract_cleanup_engine(img, psm=psm, max_side=max_side, lang=lang)
    if engine_name == "rapidocr_ppocr":
        return run_rapidocr_engine(img, max_side=max_side)
    raise ValueError(f"Unsupported OCR engine: {engine_name!r}")
