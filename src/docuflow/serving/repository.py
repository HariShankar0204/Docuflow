"""Repository operations for the Postgres review queue (strict validation, atomic review)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from sqlalchemy import Engine, select, update
from sqlalchemy.orm import Session

from docuflow.serving.db import ReviewItem

ReviewStatusFilter = Literal["pending", "reviewed", "all"]


class ReviewError(Exception):
    """Structured review-queue error mapped cleanly to an HTTP status code."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class ReviewNotFoundError(ReviewError):
    def __init__(self, request_id: str) -> None:
        super().__init__(404, f"Review item {request_id!r} not found.")


class ReviewAlreadyCompletedError(ReviewError):
    def __init__(self, request_id: str) -> None:
        super().__init__(409, f"Review item {request_id!r} has already been reviewed.")


class InvalidReviewLabelError(ReviewError):
    def __init__(self, label: str) -> None:
        super().__init__(422, f"Label {label!r} is not in the allowed 16 document classes.")


def _serialize(item: ReviewItem) -> dict[str, object]:
    return {
        "request_id": item.request_id,
        "source_ref": item.source_ref,
        "predicted_label": item.predicted_label,
        "confidence": float(item.confidence),
        "top3": item.top3,
        "review_reason": item.review_reason,
        "model_version": item.model_version,
        "created_at": item.created_at.isoformat() if item.created_at else None,
        "reviewed_label": item.reviewed_label,
        "reviewed_at": item.reviewed_at.isoformat() if item.reviewed_at else None,
    }


def create_review_item(
    engine: Engine,
    *,
    request_id: str,
    source_ref: str | None,
    predicted_label: str,
    confidence: float,
    top3: list[dict[str, object]],
    review_reason: str,
    model_version: str,
    created_at: datetime | None = None,
) -> dict[str, object]:
    """Insert a pending review item (no image bytes or extracted text)."""
    ts = created_at or datetime.now(UTC)
    item = ReviewItem(
        request_id=request_id,
        source_ref=source_ref,
        predicted_label=predicted_label,
        confidence=float(confidence),
        top3=top3,
        review_reason=review_reason,
        model_version=model_version,
        created_at=ts,
    )
    with Session(engine) as session:
        session.add(item)
        session.commit()
        session.refresh(item)
        return _serialize(item)


def list_review_items(
    engine: Engine,
    *,
    status: ReviewStatusFilter = "pending",
    limit: int = 50,
    offset: int = 0,
) -> list[dict[str, object]]:
    """List review queue items ordered newest-first, filtered by review status."""
    stmt = select(ReviewItem).order_by(ReviewItem.created_at.desc(), ReviewItem.request_id.desc())
    if status == "pending":
        stmt = stmt.where(ReviewItem.reviewed_label.is_(None))
    elif status == "reviewed":
        stmt = stmt.where(ReviewItem.reviewed_label.is_not(None))
    stmt = stmt.limit(limit).offset(offset)
    with Session(engine) as session:
        rows = session.scalars(stmt).all()
        return [_serialize(r) for r in rows]


def record_review_label(
    engine: Engine,
    *,
    request_id: str,
    label: str,
    allowed_labels: list[str] | tuple[str, ...] | set[str],
) -> dict[str, object]:
    """Atomically record a human label; reject unknown ID (404), bad label (422), repeat (409)."""
    if label not in set(allowed_labels):
        raise InvalidReviewLabelError(label)

    now = datetime.now(UTC)
    with Session(engine) as session:
        stmt = (
            update(ReviewItem)
            .where(ReviewItem.request_id == request_id, ReviewItem.reviewed_label.is_(None))
            .values(reviewed_label=label, reviewed_at=now)
        )
        result = session.execute(stmt)
        if result.rowcount == 0:
            existing = session.get(ReviewItem, request_id)
            if existing is None:
                raise ReviewNotFoundError(request_id)
            raise ReviewAlreadyCompletedError(request_id)
        session.commit()
        updated = session.get(ReviewItem, request_id)
        assert updated is not None
        return _serialize(updated)
