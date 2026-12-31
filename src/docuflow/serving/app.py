"""DocuFlow FastAPI service: separate /classify and /extract, shared Postgres review queue.

Hard rules enforced:
- Process uploads strictly in memory; never store images.
- Never log image bytes, filenames, caller source_ref, or extracted OCR text.
- `/classify` writes to the review queue only when decision == "review".
- `/extract` is for receipt images only, always returns decision="review" (suggestions only),
  and never writes to the review queue.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from PIL import Image
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import Engine
from starlette.concurrency import run_in_threadpool

from docuflow.data.quality import (
    ImageValidationError,
    compute_extended_quality_stats,
    evaluate_quality_gate,
    validate_and_decode_image,
)
from docuflow.models.calibrate import apply_routing_rules, softmax
from docuflow.ocr.receipt_rules import extract_receipt_fields
from docuflow.ocr.tesseract_ocr import is_tesseract_available, run_ocr
from docuflow.serving.db import build_engine, ping_database
from docuflow.serving.metrics import DocuFlowMetrics
from docuflow.serving.predictor import ClassifierProtocol, KerasClassifier
from docuflow.serving.repository import (
    ReviewError,
    create_review_item,
    list_review_items,
    record_review_label,
)
from docuflow.serving.schemas import (
    ClassifyResponse,
    ExtractedField,
    ExtractResponse,
    HealthResponse,
    ReadyResponse,
    ReviewItemResponse,
    ReviewListResponse,
    SubmitReviewRequest,
    Top3Item,
)
from docuflow.utils.config import load_env_file, load_yaml

logger = logging.getLogger("docuflow.serving")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)

OcrFn = Callable[[Image.Image], tuple[list[str], float]]


def _log_event(payload: dict[str, object]) -> None:
    """Emit privacy-safe structured JSON log (never image bytes, filenames, or OCR text)."""
    logger.info(json.dumps(payload, separators=(",", ":")))


async def _read_upload_bounded(upload: UploadFile, max_upload_mb: float) -> bytes:
    """Read upload into memory with a hard byte cap (+1 sentinel byte) to prevent OOM."""
    max_bytes = int(max_upload_mb * 1024 * 1024)
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            return b"X" * (max_bytes + 1)
        chunks.append(chunk)
    return b"".join(chunks)


def create_app(
    phase3_config: str | Path = "configs/phase3.yaml",
    *,
    classifier: ClassifierProtocol | None = None,
    engine: Engine | None = None,
    ocr_fn: OcrFn | None = None,
    load_defaults: bool = True,
) -> FastAPI:
    """Build configured FastAPI application (supports DI overrides for CI/unit tests)."""
    load_env_file()
    cfg3 = load_yaml(phase3_config)
    cfg2 = load_yaml(cfg3["phase2_config"])
    data_cfg = load_yaml(cfg2["data"]["data_config"])

    classes = list(data_cfg["dataset"]["classes"])
    prep_cfg = cfg2["preprocessing"]
    cal_cfg = cfg2["calibration"]
    serving_cfg = cfg3["serving"]
    upload_cfg = cfg3["upload_limits"]
    qg_cfg = cfg3["quality_gate"]

    model_version = str(serving_cfg["model_version"])
    ocr_rules_version = str(serving_cfg["ocr_rules_version"])
    pod_name = os.getenv("HOSTNAME", "unknown")
    image_size = int(prep_cfg.get("winner_image_size", prep_cfg["image_size"]))
    resize_mode = str(prep_cfg["winner_resize_mode"])
    temperature = float(cal_cfg["temperature"])
    threshold = float(cal_cfg["chosen_threshold"])
    always_review_classes = [str(c) for c in (cal_cfg.get("always_review_predicted_classes") or [])]
    model_path = str(serving_cfg["classifier_model_path"])
    expected_sha256 = str(serving_cfg["classifier_model_sha256"])

    # In Docker/Kubernetes, one registered model version + model_meta.json is baked per image.
    # No live MLflow connection is made at runtime; rollback = redeploy old image tag.
    meta_env = os.getenv("DOCUFLOW_MODEL_META_PATH", "").strip()
    meta_load_error = False
    if meta_env:
        meta_path = Path(meta_env)
        try:
            baked_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            model_version = str(baked_meta["model_version"])
            ocr_rules_version = str(baked_meta.get("ocr_rules_version", ocr_rules_version))
            image_size = int(baked_meta["image_size"])
            resize_mode = str(baked_meta["resize_mode"])
            temperature = float(baked_meta["temperature"])
            threshold = float(baked_meta["chosen_threshold"])
            always_review_classes = [
                str(c) for c in (baked_meta.get("always_review_predicted_classes") or [])
            ]
            model_path = str(meta_path.parent / "best.keras")
            expected_sha256 = str(baked_meta["model_sha256"])
        except Exception as exc:  # noqa: BLE001 — fail closed so /ready returns 503
            logger.warning(
                "Baked model metadata failed to load (%s); /ready will report 503.",
                type(exc).__name__,
            )
            model_version = "unloaded"
            meta_load_error = True

    active_classifier = classifier
    if active_classifier is None and load_defaults and not meta_load_error:
        loader = KerasClassifier(
            model_path=model_path,
            expected_sha256=expected_sha256,
            image_size=image_size,
            resize_mode=resize_mode,
            device=str(serving_cfg.get("device", "cpu")),
        )
        try:
            loader.load()
            active_classifier = loader
        except Exception as exc:  # noqa: BLE001 — keep app alive so /ready returns 503
            logger.warning(
                "Classifier failed to load (%s); /ready will report 503.", type(exc).__name__
            )
            active_classifier = loader

    active_engine = engine
    if active_engine is None and load_defaults and os.getenv(str(cfg3["database"]["url_env"])):
        active_engine = build_engine(os.getenv(str(cfg3["database"]["url_env"])))

    active_ocr: OcrFn = ocr_fn or (lambda img: run_ocr(img, psm=6, max_side=2400))
    metrics = DocuFlowMetrics(model_version=model_version, ocr_rules_version=ocr_rules_version)

    app = FastAPI(title="DocuFlow API", version="0.1.0")
    app.state.classifier = active_classifier
    app.state.engine = active_engine
    max_concurrent_images = int(
        os.getenv(
            "DOCUFLOW_MAX_CONCURRENT_IMAGES",
            str(serving_cfg.get("max_concurrent_images", 1)),
        )
    )
    if max_concurrent_images < 1:
        raise ValueError(f"max_concurrent_images must be >= 1, got {max_concurrent_images}")
    semaphores_by_loop: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
        weakref.WeakKeyDictionary()
    )

    def _image_semaphore() -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        sem = semaphores_by_loop.get(loop)
        if sem is None:
            sem = asyncio.Semaphore(max_concurrent_images)
            semaphores_by_loop[loop] = sem
        return sem

    app.state.metrics = metrics
    app.state.classes = classes
    app.state.max_concurrent_images = max_concurrent_images

    def _record_http_metric(endpoint: str, status_code: int, elapsed_s: float) -> None:
        metrics.requests_total.labels(endpoint=endpoint, status_code=str(status_code)).inc()
        metrics.latency_seconds.labels(endpoint=endpoint).observe(elapsed_s)
        if status_code >= 400:
            metrics.errors_total.labels(endpoint=endpoint, status_code=str(status_code)).inc()

    @app.exception_handler(ImageValidationError)
    async def _handle_image_error(request: Request, exc: ImageValidationError) -> JSONResponse:
        _record_http_metric(request.url.path, exc.status_code, 0.0)
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    @app.exception_handler(ReviewError)
    async def _handle_review_error(request: Request, exc: ReviewError) -> JSONResponse:
        _record_http_metric(request.url.path, exc.status_code, 0.0)
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    @app.exception_handler(Exception)
    async def _handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.error(
            json.dumps(
                {
                    "event": "unhandled_error",
                    "endpoint": request.url.path,
                    "error_type": type(exc).__name__,
                }
            )
        )
        _record_http_metric(request.url.path, 500, 0.0)
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})

    def _decode_request_image(raw_bytes: bytes) -> Image.Image:
        return validate_and_decode_image(
            raw_bytes,
            max_upload_mb=float(upload_cfg["max_upload_mb"]),
            max_width=int(upload_cfg["max_width"]),
            max_height=int(upload_cfg["max_height"]),
            max_pixels=int(upload_cfg["max_pixels"]),
            allowed_formats=list(upload_cfg["allowed_formats"]),
            reject_multipage_tiff=bool(upload_cfg.get("reject_multipage_tiff", True)),
        )

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.get("/ready", response_model=ReadyResponse)
    async def ready() -> JSONResponse:
        model_ok = app.state.classifier is not None and app.state.classifier.is_loaded()
        db_ok = app.state.engine is not None and await run_in_threadpool(
            ping_database, app.state.engine
        )
        is_ready = model_ok and db_ok
        code = 200 if is_ready else 503
        payload = ReadyResponse(
            status="ready" if is_ready else "not_ready",
            model_loaded=model_ok,
            database_ready=db_ok,
            model_version=model_version,
        )
        return JSONResponse(status_code=code, content=payload.model_dump())

    @app.get("/metrics")
    async def get_metrics() -> Response:
        return Response(content=generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/classify", response_model=ClassifyResponse)
    async def classify(
        image: UploadFile = File(...),  # noqa: B008
        source_ref: str | None = Form(default=None),  # noqa: B008
    ) -> ClassifyResponse:
        t0 = time.perf_counter()
        request_id = str(uuid.uuid4())
        raw_bytes = await _read_upload_bounded(image, float(upload_cfg["max_upload_mb"]))

        clf = app.state.classifier

        def _decode_and_classify() -> tuple[list[str], np.ndarray] | None:
            img = _decode_request_image(raw_bytes)
            try:
                if clf is None or not clf.is_loaded():
                    return None
                stats = compute_extended_quality_stats(img)
                flags = evaluate_quality_gate(stats, qg_cfg)
                raw_logits = clf.predict_logits(img).reshape(1, -1)
                return flags, raw_logits
            finally:
                img.close()

        async with _image_semaphore():
            cls_result = await run_in_threadpool(_decode_and_classify)
        if cls_result is None:
            _record_http_metric("/classify", 503, time.perf_counter() - t0)
            raise HTTPException(status_code=503, detail="Classifier model is not loaded.")
        quality_flags, logits = cls_result
        probs = softmax(logits, temperature=temperature)
        probs_row = probs[0]
        top_idx = np.argsort(-probs_row)[:3]
        top3 = [
            Top3Item(label=classes[int(i)], score=round(float(probs_row[int(i)]), 6))
            for i in top_idx
        ]
        pred_label = top3[0].label
        confidence = float(probs_row[int(top_idx[0])])

        auto_mask, reasons = apply_routing_rules(
            probs,
            classes=classes,
            threshold=threshold,
            always_review_predicted_classes=always_review_classes,
        )
        if quality_flags:
            decision: Literal["auto", "review"] = "review"
            review_reason: str | None = "low_image_quality"
        elif bool(auto_mask[0]):
            decision = "auto"
            review_reason = None
        else:
            decision = "review"
            review_reason = reasons[0]

        if decision == "review":
            eng = app.state.engine
            if eng is None or not ping_database(eng):
                _record_http_metric("/classify", 503, time.perf_counter() - t0)
                raise HTTPException(status_code=503, detail="Review queue database is unavailable.")
            create_review_item(
                eng,
                request_id=request_id,
                source_ref=source_ref,
                predicted_label=pred_label,
                confidence=round(confidence, 6),
                top3=[item.model_dump() for item in top3],
                review_reason=str(review_reason),
                model_version=model_version,
            )

        elapsed_s = time.perf_counter() - t0
        latency_ms = round(elapsed_s * 1000.0, 2)
        metrics.classify_confidence.observe(confidence)
        metrics.classify_predictions_total.labels(label=pred_label).inc()
        metrics.classify_decisions_total.labels(
            decision=decision, reason=review_reason or "auto"
        ).inc()
        _record_http_metric("/classify", 200, elapsed_s)
        _log_event(
            {
                "event": "classify",
                "pod_name": pod_name,
                "request_id": request_id,
                "status_code": 200,
                "label": pred_label,
                "decision": decision,
                "review_reason": review_reason,
                "model_version": model_version,
                "latency_ms": latency_ms,
            }
        )
        return ClassifyResponse(
            request_id=request_id,
            source_ref=source_ref,
            model_version=model_version,
            label=pred_label,
            confidence=round(confidence, 6),
            top3=top3,
            decision=decision,
            review_reason=review_reason,
            quality_flags=quality_flags,
            latency_ms=latency_ms,
        )

    @app.post("/extract", response_model=ExtractResponse)
    async def extract(
        image: UploadFile = File(...),  # noqa: B008
        source_ref: str | None = Form(default=None),  # noqa: B008
    ) -> ExtractResponse:
        t0 = time.perf_counter()
        request_id = str(uuid.uuid4())
        raw_bytes = await _read_upload_bounded(image, float(upload_cfg["max_upload_mb"]))

        def _decode_and_extract() -> tuple[list[str], list[str]] | None:
            img = _decode_request_image(raw_bytes)
            try:
                if ocr_fn is None and not is_tesseract_available():
                    return None
                stats = compute_extended_quality_stats(img)
                flags = evaluate_quality_gate(stats, qg_cfg)
                ocr_lines, _ = active_ocr(img)
                return flags, ocr_lines
            finally:
                img.close()

        try:
            async with _image_semaphore():
                ext_result = await run_in_threadpool(_decode_and_extract)
        except RuntimeError as exc:
            if "timeout" not in str(exc).lower():
                raise
            elapsed_s = time.perf_counter() - t0
            _record_http_metric("/extract", 504, elapsed_s)
            _log_event(
                {
                    "event": "extract",
                    "pod_name": pod_name,
                    "request_id": request_id,
                    "status_code": 504,
                    "error": "ocr_timeout",
                    "model_version": ocr_rules_version,
                    "latency_ms": round(elapsed_s * 1000.0, 2),
                }
            )
            raise HTTPException(status_code=504, detail="OCR processing timed out.") from exc
        if ext_result is None:
            _record_http_metric("/extract", 503, time.perf_counter() - t0)
            raise HTTPException(status_code=503, detail="OCR engine is not available.")
        quality_flags, lines = ext_result
        extracted = extract_receipt_fields(lines)
        fields = [
            ExtractedField(
                name=str(f["name"]),
                value=str(f["value"]) if f["value"] is not None else None,
                found=bool(f["found"]),
                source=str(f["source"]),
            )
            for f in extracted["fields"]  # type: ignore[union-attr]
        ]
        all_found = all(f.found for f in fields)
        # /extract decision is ALWAYS "review" (suggestions only; never writes to /classify queue).
        if quality_flags:
            review_reason = "low_image_quality"
        elif all_found:
            review_reason = "suggestions_only"
        else:
            review_reason = "suggestions_only_missing_fields"

        elapsed_s = time.perf_counter() - t0
        latency_ms = round(elapsed_s * 1000.0, 2)
        for f in fields:
            metrics.ocr_fields_total.labels(field=f.name, found=str(f.found).lower()).inc()
        metrics.extract_decisions_total.labels(reason=review_reason).inc()
        _record_http_metric("/extract", 200, elapsed_s)
        _log_event(
            {
                "event": "extract",
                "pod_name": pod_name,
                "request_id": request_id,
                "status_code": 200,
                "decision": "review",
                "review_reason": review_reason,
                "fields_found": sum(1 for f in fields if f.found),
                "model_version": ocr_rules_version,
                "latency_ms": latency_ms,
            }
        )
        return ExtractResponse(
            request_id=request_id,
            source_ref=source_ref,
            model_version=ocr_rules_version,
            fields=fields,
            decision="review",
            review_reason=review_reason,
            quality_flags=quality_flags,
            latency_ms=latency_ms,
        )

    @app.get("/reviews", response_model=ReviewListResponse)
    async def get_reviews(
        status: Literal["pending", "reviewed", "all"] = Query(default="pending"),
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> ReviewListResponse:
        t0 = time.perf_counter()
        eng = app.state.engine
        if eng is None or not ping_database(eng):
            _record_http_metric("/reviews", 503, time.perf_counter() - t0)
            raise HTTPException(status_code=503, detail="Review queue database is unavailable.")
        rows = list_review_items(eng, status=status, limit=limit, offset=offset)
        items = [ReviewItemResponse(**r) for r in rows]  # type: ignore[arg-type]
        _record_http_metric("/reviews", 200, time.perf_counter() - t0)
        return ReviewListResponse(status=status, count=len(items), items=items)

    @app.post("/reviews/{request_id}", response_model=ReviewItemResponse)
    async def submit_review(request_id: str, body: SubmitReviewRequest) -> ReviewItemResponse:
        t0 = time.perf_counter()
        eng = app.state.engine
        if eng is None or not ping_database(eng):
            _record_http_metric("/reviews/{id}", 503, time.perf_counter() - t0)
            raise HTTPException(status_code=503, detail="Review queue database is unavailable.")
        updated = record_review_label(
            eng, request_id=request_id, label=body.label, allowed_labels=classes
        )
        _record_http_metric("/reviews/{id}", 200, time.perf_counter() - t0)
        return ReviewItemResponse(**updated)  # type: ignore[arg-type]

    return app
