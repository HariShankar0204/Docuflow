"""SQLAlchemy 2.x database schema and engine factory for the shared review queue.

Stores metadata only (request_id, source_ref, top3 labels/scores, review_reason,
model_version, timestamps, human label). NEVER stores images or extracted text.
"""

from __future__ import annotations

import os
from datetime import datetime

from sqlalchemy import JSON, DateTime, Engine, Float, String, create_engine, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class ReviewItem(Base):
    """Single document classification review item (zero image or OCR text columns)."""

    __tablename__ = "review_queue"

    request_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    source_ref: Mapped[str | None] = mapped_column(String(256), nullable=True)
    predicted_label: Mapped[str] = mapped_column(String(64), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    top3: Mapped[list[dict[str, object]]] = mapped_column(JSON, nullable=False)
    review_reason: Mapped[str] = mapped_column(String(64), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    reviewed_label: Mapped[str | None] = mapped_column(String(64), nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


def build_engine(database_url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine from explicit URL or `DATABASE_URL` env var."""
    url = database_url or os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not configured.")
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, pool_pre_ping=True, connect_args=connect_args)


def ping_database(engine: Engine) -> bool:
    """Return True if database accepts a trivial SELECT 1."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001 — readiness probe maps DB outage to 503
        return False
