"""Canonical dataset constants for RVL-CDIP."""

from __future__ import annotations

RVL_CDIP_CLASSES: tuple[str, ...] = (
    "advertisement",
    "budget",
    "email",
    "file folder",
    "form",
    "handwritten",
    "invoice",
    "letter",
    "memo",
    "news article",
    "presentation",
    "questionnaire",
    "resume",
    "scientific publication",
    "scientific report",
    "specification",
)

CLASS_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(RVL_CDIP_CLASSES)}
IDX_TO_CLASS: dict[int, str] = dict(enumerate(RVL_CDIP_CLASSES))


def class_slug(label: str) -> str:
    """Convert a class label into a filesystem-safe slug."""
    return label.strip().lower().replace(" ", "_")
