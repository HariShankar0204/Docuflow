"""Unit tests for the shared review queue (SQLite by default, Postgres when DATABASE_URL set)."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import pytest
from sqlalchemy import inspect

from docuflow.serving.db import Base, ReviewItem, build_engine, ping_database
from docuflow.serving.repository import (
    InvalidReviewLabelError,
    ReviewAlreadyCompletedError,
    ReviewNotFoundError,
    create_review_item,
    list_review_items,
    record_review_label,
)
from docuflow.utils.config import load_yaml


def _make_test_engine(tmp_path: Path):
    env_url = os.getenv("TEST_DATABASE_URL")
    if env_url:
        engine = build_engine(env_url)
        Base.metadata.create_all(engine)
        return engine
    engine = build_engine(f"sqlite:///{tmp_path / 'reviews.db'}")
    Base.metadata.create_all(engine)
    return engine


def test_review_queue_schema_has_no_image_or_text_columns() -> None:
    cols = {c.name for c in inspect(ReviewItem).columns}
    assert cols == {
        "request_id",
        "source_ref",
        "predicted_label",
        "confidence",
        "top3",
        "review_reason",
        "model_version",
        "created_at",
        "reviewed_label",
        "reviewed_at",
    }
    assert all("image" not in c and "text" not in c and "ocr" not in c for c in cols)


def test_review_queue_lifecycle_and_conflict_guards(tmp_path: Path) -> None:
    classes = list(load_yaml("configs/data.yaml")["dataset"]["classes"])
    engine = _make_test_engine(tmp_path)
    assert ping_database(engine) is True

    req_id = str(uuid.uuid4())
    created = create_review_item(
        engine,
        request_id=req_id,
        source_ref="caller-doc-42",
        predicted_label="form",
        confidence=0.91,
        top3=[
            {"label": "form", "score": 0.91},
            {"label": "invoice", "score": 0.05},
            {"label": "letter", "score": 0.02},
        ],
        review_reason="always_review_class",
        model_version="phase2-effnetb0-320-v1",
    )
    assert created["request_id"] == req_id
    assert created["reviewed_label"] is None

    pending = list_review_items(engine, status="pending", limit=20)
    assert any(item["request_id"] == req_id for item in pending)

    with pytest.raises(InvalidReviewLabelError) as exc_bad:
        record_review_label(engine, request_id=req_id, label="receipt", allowed_labels=classes)
    assert exc_bad.value.status_code == 422

    with pytest.raises(ReviewNotFoundError) as exc_miss:
        record_review_label(
            engine, request_id="does-not-exist", label="letter", allowed_labels=classes
        )
    assert exc_miss.value.status_code == 404

    updated = record_review_label(
        engine, request_id=req_id, label="invoice", allowed_labels=classes
    )
    assert updated["reviewed_label"] == "invoice"
    assert updated["reviewed_at"] is not None

    with pytest.raises(ReviewAlreadyCompletedError) as exc_dup:
        record_review_label(engine, request_id=req_id, label="letter", allowed_labels=classes)
    assert exc_dup.value.status_code == 409

    reviewed = list_review_items(engine, status="reviewed", limit=20)
    assert any(item["request_id"] == req_id for item in reviewed)
