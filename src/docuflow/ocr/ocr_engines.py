"""In-memory OCR engine adapters for Phase 3b Step 1 / Step 1b comparison.

Engines:
- `tesseract_raw`: Phase 3 baseline (`tesseract`, `psm=6`, `max_side=2400`).
- `tesseract_cleanup`: general OpenCV illumination normalization + Otsu binarization
  followed by the same Tesseract settings (`psm=6`, `max_side=2400`).
- `rapidocr_ppocr`: unified `rapidocr` v3 + `onnxruntime` CPU with PP-OCRv6 (`small` or `tiny`)
  models (Apache-2.0). Lazy-imported so `.venv` / CPU CI stays unchanged.

Privacy rule: never write images to disk or log extracted text.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from docuflow.ocr.tesseract_ocr import run_ocr as run_tesseract_raw

_RAPIDOCR_ENGINES: dict[tuple[str, int, bool], Any] = {}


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


def get_rapidocr_engine(
    *,
    model_type: str = "small",
    max_side: int = 2400,
    use_cls: bool = True,
    warmup: bool = False,
) -> tuple[Any, float]:
    """Lazily create/cache a CPU-only RapidOCR v3 ONNX Runtime PP-OCRv6 engine."""
    key = (str(model_type), int(max_side), bool(use_cls))
    if key in _RAPIDOCR_ENGINES:
        return _RAPIDOCR_ENGINES[key], 0.0

    from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR

    model_type_map = {
        "small": ModelType.SMALL,
        "tiny": ModelType.TINY,
    }
    if key[0] not in model_type_map:
        raise ValueError(f"Unsupported RapidOCR model_type: {model_type!r}")
    mt = model_type_map[key[0]]

    t0 = time.perf_counter()
    engine = RapidOCR(
        params={
            "Global.log_level": "error",
            "Global.max_side_len": key[1],
            "Global.use_det": True,
            "Global.use_cls": key[2],
            "Global.use_rec": True,
            "Det.engine_type": EngineType.ONNXRUNTIME,
            "Det.ocr_version": OCRVersion.PPOCRV6,
            "Det.model_type": mt,
            "Rec.engine_type": EngineType.ONNXRUNTIME,
            "Rec.ocr_version": OCRVersion.PPOCRV6,
            "Rec.model_type": mt,
            "Cls.engine_type": EngineType.ONNXRUNTIME,
            "EngineConfig.onnxruntime.use_cuda": False,
        }
    )
    if warmup:
        # Run a tiny text image so lazy model downloads & ONNX session init occur before timing.
        warm_img = Image.new("RGB", (320, 96), (255, 255, 255))
        draw = ImageDraw.Draw(warm_img)
        draw.text((20, 32), "WARMUP 12.34", fill=(0, 0, 0))
        engine(warm_img)
    init_ms = (time.perf_counter() - t0) * 1000.0
    _RAPIDOCR_ENGINES[key] = engine
    return engine, float(init_ms)


def run_rapidocr_engine(
    img: Image.Image,
    *,
    model_type: str = "small",
    max_side: int = 2400,
    use_cls: bool = True,
) -> tuple[list[str], list[list[list[float]]] | None, list[float] | None, float]:
    """Run RapidOCR v3 (PP-OCRv6 small/tiny + ONNX Runtime CPU) on a PIL image.

    Passes an RGB PIL image so RapidOCR's LoadImage handles RGB->BGR conversion cleanly.
    """
    engine, _ = get_rapidocr_engine(
        model_type=model_type,
        max_side=max_side,
        use_cls=use_cls,
        warmup=False,
    )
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
        return run_rapidocr_engine(img, model_type="small", max_side=max_side, use_cls=True)
    raise ValueError(f"Unsupported OCR engine: {engine_name!r}")
