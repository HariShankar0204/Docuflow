"""Pydantic v2 request and response schemas for DocuFlow FastAPI endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Top3Item(BaseModel):
    label: str
    score: float


class ClassifyResponse(BaseModel):
    request_id: str
    source_ref: str | None = None
    model_version: str
    label: str
    confidence: float
    top3: list[Top3Item]
    decision: Literal["auto", "review"]
    review_reason: str | None = None
    quality_flags: list[str] = Field(default_factory=list)
    latency_ms: float


class ExtractedField(BaseModel):
    name: str
    value: str | None = None
    found: bool
    source: str


class ExtractResponse(BaseModel):
    request_id: str
    source_ref: str | None = None
    model_version: str
    fields: list[ExtractedField]
    decision: Literal["review"] = "review"
    review_reason: str
    quality_flags: list[str] = Field(default_factory=list)
    latency_ms: float


class SubmitReviewRequest(BaseModel):
    label: str = Field(..., min_length=1, max_length=64)


class ReviewItemResponse(BaseModel):
    request_id: str
    source_ref: str | None = None
    predicted_label: str
    confidence: float
    top3: list[Top3Item]
    review_reason: str
    model_version: str
    created_at: str | None = None
    reviewed_label: str | None = None
    reviewed_at: str | None = None


class ReviewListResponse(BaseModel):
    status: Literal["pending", "reviewed", "all"]
    count: int
    items: list[ReviewItemResponse]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ReadyResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    model_loaded: bool
    database_ready: bool
    model_version: str
