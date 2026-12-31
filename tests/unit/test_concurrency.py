"""Unit tests verifying per-pod max-1 concurrency, responsive probes, 504 timeout, and pod logs."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image, ImageDraw

from docuflow.serving.app import create_app

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_png_bytes() -> bytes:
    rng = np.random.default_rng(42)
    arr = rng.integers(200, 245, size=(240, 240), dtype=np.uint8)
    im = Image.fromarray(arr, mode="L")
    d = ImageDraw.Draw(im)
    for y in range(20, 220, 20):
        d.rectangle([20, y, 220, y + 6], fill=20)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


class _SlowTrackingClassifier:
    def __init__(self, delay_s: float = 0.12) -> None:
        self.delay_s = delay_s
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def is_loaded(self) -> bool:
        return True

    def predict_logits(self, img: Image.Image) -> np.ndarray:
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(self.delay_s)
            out = np.zeros(16, dtype=np.float32)
            out[2] = 10.0  # email (high-confidence auto)
            return out
        finally:
            with self.lock:
                self.active -= 1


def test_max_one_concurrent_image_and_probes_stay_responsive(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("DOCUFLOW_MAX_CONCURRENT_IMAGES", "1")
    monkeypatch.setenv("HOSTNAME", "test-pod-alpha")
    monkeypatch.delenv("DOCUFLOW_MODEL_META_PATH", raising=False)
    clf = _SlowTrackingClassifier(delay_s=0.10)
    ocr_lock = threading.Lock()
    ocr_active = 0
    ocr_max_active = 0

    def slow_ocr(img: Image.Image) -> tuple[list[str], float]:
        nonlocal ocr_active, ocr_max_active
        with ocr_lock:
            ocr_active += 1
            ocr_max_active = max(ocr_max_active, ocr_active)
        try:
            time.sleep(0.10)
            return ["ACME", "12/05/2018", "TOTAL 10.00"], 100.0
        finally:
            with ocr_lock:
                ocr_active -= 1

    app = create_app(
        phase3_config=REPO_ROOT / "configs/phase3.yaml",
        classifier=clf,
        engine=None,
        ocr_fn=slow_ocr,
        load_defaults=False,
    )
    png = _make_png_bytes()

    async def _run_burst(endpoint: str) -> tuple[list[int], list[float]]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:

            async def upload_one() -> int:
                r = await client.post(f"/{endpoint}", files={"image": ("t.png", png, "image/png")})
                return r.status_code

            async def probe_health() -> float:
                await asyncio.sleep(0.05)
                t0 = time.perf_counter()
                r = await client.get("/health")
                assert r.status_code == 200
                return (time.perf_counter() - t0) * 1000.0

            tasks = [asyncio.create_task(upload_one()) for _ in range(8)]
            probes = [asyncio.create_task(probe_health()) for _ in range(3)]
            codes = await asyncio.gather(*tasks)
            probe_lats = await asyncio.gather(*probes)
            return codes, probe_lats

    with caplog.at_level(logging.INFO, logger="docuflow.serving"):
        cls_codes, cls_probes = asyncio.run(_run_burst("classify"))
        ext_codes, ext_probes = asyncio.run(_run_burst("extract"))

    assert cls_codes == [200] * 8
    assert clf.max_active == 1
    assert max(cls_probes) < 200.0
    assert ext_codes == [200] * 8
    assert ocr_max_active == 1
    assert max(ext_probes) < 200.0

    events = [json.loads(r.message) for r in caplog.records if r.message.startswith("{")]
    assert len(events) == 16
    assert all(ev.get("pod_name") == "test-pod-alpha" for ev in events)


def test_extract_returns_504_on_ocr_timeout(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("HOSTNAME", "test-pod-timeout")
    monkeypatch.delenv("DOCUFLOW_MODEL_META_PATH", raising=False)

    def timeout_ocr(img: Image.Image) -> tuple[list[str], float]:
        raise RuntimeError("Tesseract process timeout")

    app = create_app(
        phase3_config=REPO_ROOT / "configs/phase3.yaml",
        classifier=_SlowTrackingClassifier(delay_s=0.01),
        engine=None,
        ocr_fn=timeout_ocr,
        load_defaults=False,
    )
    png = _make_png_bytes()

    async def _call() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post("/extract", files={"image": ("t.png", png, "image/png")})

    with caplog.at_level(logging.INFO, logger="docuflow.serving"):
        resp = asyncio.run(_call())

    assert resp.status_code == 504
    assert resp.json()["detail"] == "OCR processing timed out."
    events = [json.loads(r.message) for r in caplog.records if r.message.startswith("{")]
    assert any(
        ev.get("status_code") == 504
        and ev.get("error") == "ocr_timeout"
        and ev.get("pod_name") == "test-pod-timeout"
        for ev in events
    )
