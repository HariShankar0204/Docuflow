"""Integration tests for FastAPI endpoints (stub classifier + SQLite or real Postgres)."""

from __future__ import annotations

import io
import logging
import os
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from docuflow.serving.app import create_app
from docuflow.serving.db import Base, build_engine
from docuflow.utils.config import load_yaml


class _StubClassifier:
    """Deterministic stub returning fixed logits for a chosen class and confidence."""

    def __init__(
        self, num_classes: int, class_idx: int = 0, logit_peak: float = 12.0, loaded: bool = True
    ) -> None:
        self.num_classes = num_classes
        self.class_idx = class_idx
        self.logit_peak = logit_peak
        self._loaded = loaded

    def is_loaded(self) -> bool:
        return self._loaded

    def predict_logits(self, img: Image.Image) -> np.ndarray:
        logits = np.zeros(self.num_classes, dtype=np.float32)
        logits[self.class_idx] = self.logit_peak
        return logits


def _sharp_png(size: tuple[int, int] = (320, 320)) -> bytes:
    w, h = size
    # Checkerboard ensures high contrast & sharpness so locked quality gate passes cleanly.
    yy, xx = np.indices((h, w))
    arr = (((yy // 8) + (xx // 8)) % 2 * 200 + 30).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def _blank_png() -> bytes:
    arr = np.full((320, 320), 255, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def _make_engine(tmp_path: Path):
    env_url = os.getenv("TEST_DATABASE_URL")
    url = env_url or f"sqlite:///{tmp_path / 'api_test.db'}"
    engine = build_engine(url)
    Base.metadata.create_all(engine)
    return engine


def test_classify_routing_queue_and_reviews_flow(tmp_path: Path, caplog) -> None:
    classes = list(load_yaml("configs/data.yaml")["dataset"]["classes"])
    ad_idx = classes.index("advertisement")
    form_idx = classes.index("form")
    engine = _make_engine(tmp_path)

    # 1. Auto prediction -> NOT written to queue.
    app = create_app(
        "configs/phase3.yaml",
        classifier=_StubClassifier(len(classes), class_idx=ad_idx, logit_peak=12.0),
        engine=engine,
        ocr_fn=lambda img: (
            [
                "SECRET CORP SDN BHD",
                "NO. 1, JALAN RAHASIA, 50000 KUALA LUMPUR",
                "DATE: 01/02/2019",
                "GRAND TOTAL RM 99.50",
            ],
            5.0,
        ),
        load_defaults=False,
    )
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"

    caplog.set_level(logging.INFO, logger="docuflow.serving")
    r_auto = client.post(
        "/classify",
        files={"image": ("private_name.png", _sharp_png(), "image/png")},
        data={"source_ref": "caller-auto-1"},
    )
    assert r_auto.status_code == 200
    body_auto = r_auto.json()
    assert body_auto["decision"] == "auto"
    assert body_auto["review_reason"] is None
    assert body_auto["source_ref"] == "caller-auto-1"
    assert body_auto["model_version"] == "phase2-effnetb0-320-v1"
    assert len(body_auto["top3"]) == 3

    # 2. Low quality -> overridden to review (low_image_quality).
    r_blank = client.post(
        "/classify",
        files={"image": ("blank.png", _blank_png(), "image/png")},
        data={"source_ref": "caller-blank-1"},
    )
    assert r_blank.status_code == 200
    assert r_blank.json()["decision"] == "review"
    assert r_blank.json()["review_reason"] == "low_image_quality"
    blank_id = r_blank.json()["request_id"]

    # 3. Always-review class (`form`) with high confidence -> forced to review.
    app.state.classifier = _StubClassifier(len(classes), class_idx=form_idx, logit_peak=12.0)
    r_form = client.post(
        "/classify",
        files={"image": ("f.png", _sharp_png(), "image/png")},
        data={"source_ref": "caller-form-1"},
    )
    assert r_form.status_code == 200
    assert r_form.json()["label"] == "form"
    assert r_form.json()["decision"] == "review"
    assert r_form.json()["review_reason"] == "always_review_class"
    form_id = r_form.json()["request_id"]

    # 4. Low confidence -> review (low_confidence).
    app.state.classifier = _StubClassifier(len(classes), class_idx=ad_idx, logit_peak=1.0)
    r_low = client.post("/classify", files={"image": ("l.png", _sharp_png(), "image/png")})
    assert r_low.status_code == 200
    assert r_low.json()["decision"] == "review"
    assert r_low.json()["review_reason"] == "low_confidence"

    # 5. /extract ALWAYS returns decision="review" (even when all 4 found) and NEVER writes queue.
    r_ext = client.post(
        "/extract",
        files={"image": ("secret_receipt.png", _sharp_png(), "image/png")},
        data={"source_ref": "receipt-99"},
    )
    assert r_ext.status_code == 200
    ext = r_ext.json()
    assert ext["decision"] == "review"
    assert ext["review_reason"] == "suggestions_only"
    assert all(f["found"] is True for f in ext["fields"])

    # Verify queue contains ONLY the 3 /classify reviews (no auto, no /extract).
    q_pending = client.get("/reviews", params={"status": "pending", "limit": 100}).json()
    ids = {item["request_id"] for item in q_pending["items"]}
    assert body_auto["request_id"] not in ids
    assert ext["request_id"] not in ids
    assert blank_id in ids and form_id in ids

    # Submit review label, reject bad label (422), missing ID (404), duplicate review (409).
    assert client.post(f"/reviews/{form_id}", json={"label": "receipt"}).status_code == 422
    assert client.post("/reviews/nonexistent", json={"label": "letter"}).status_code == 404
    ok = client.post(f"/reviews/{form_id}", json={"label": "invoice"})
    assert ok.status_code == 200
    assert ok.json()["reviewed_label"] == "invoice"
    assert client.post(f"/reviews/{form_id}", json={"label": "letter"}).status_code == 409

    # Privacy check: no filename, source_ref, or OCR text in logs.
    log_text = "\n".join(rec.getMessage() for rec in caplog.records)
    for forbidden in (
        "private_name.png",
        "caller-auto-1",
        "SECRET CORP",
        "JALAN RAHASIA",
        "receipt-99",
    ):
        assert forbidden not in log_text

    # Prometheus metrics endpoint exposes expected series.
    m = client.get("/metrics")
    assert m.status_code == 200
    assert "docuflow_requests_total" in m.text
    assert "docuflow_classify_confidence" in m.text
    assert "docuflow_ocr_fields_total" in m.text
    assert "docuflow_model_info" in m.text


def test_error_codes_400_413_415_503(tmp_path: Path) -> None:
    classes = list(load_yaml("configs/data.yaml")["dataset"]["classes"])
    engine = _make_engine(tmp_path)
    app = create_app(
        "configs/phase3.yaml",
        classifier=_StubClassifier(len(classes), loaded=False),
        engine=engine,
        ocr_fn=lambda img: ([], 1.0),
        load_defaults=False,
    )
    client = TestClient(app)

    # /ready must return 503 when classifier is not loaded.
    assert client.get("/ready").status_code == 503
    assert (
        client.post("/classify", files={"image": ("ok.png", _sharp_png(), "image/png")}).status_code
        == 503
    )

    # 400 corrupt bytes
    assert (
        client.post(
            "/classify", files={"image": ("bad.png", b"not-an-image", "image/png")}
        ).status_code
        == 400
    )

    # 415 multi-page TIFF
    p1 = Image.fromarray(np.full((32, 32), 200, dtype=np.uint8), mode="L")
    p2 = Image.fromarray(np.full((32, 32), 100, dtype=np.uint8), mode="L")
    buf = io.BytesIO()
    p1.save(buf, format="TIFF", save_all=True, append_images=[p2])
    assert (
        client.post(
            "/extract", files={"image": ("multi.tif", buf.getvalue(), "image/tiff")}
        ).status_code
        == 415
    )

    # 413 oversized payload (>10 MB)
    assert (
        client.post(
            "/classify",
            files={"image": ("huge.png", b"\x00" * (10 * 1024 * 1024 + 10), "image/png")},
        ).status_code
        == 413
    )

    # 503 when DB is missing
    app_no_db = create_app(
        "configs/phase3.yaml",
        classifier=_StubClassifier(len(classes), loaded=True),
        engine=None,
        ocr_fn=lambda img: ([], 1.0),
        load_defaults=False,
    )
    c_no_db = TestClient(app_no_db)
    assert c_no_db.get("/ready").status_code == 503
    assert c_no_db.get("/reviews").status_code == 503
