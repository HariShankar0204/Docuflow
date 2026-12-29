"""Prometheus metrics with an isolated CollectorRegistry (no PII or OCR text in labels)."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram


class DocuFlowMetrics:
    """Prometheus instruments for /classify, /extract, /reviews, and model metadata."""

    def __init__(self, model_version: str, ocr_rules_version: str) -> None:
        self.registry = CollectorRegistry()
        self.requests_total = Counter(
            "docuflow_requests_total",
            "Total HTTP requests handled by endpoint and status code.",
            ["endpoint", "status_code"],
            registry=self.registry,
        )
        self.errors_total = Counter(
            "docuflow_errors_total",
            "Total HTTP error responses (4xx/5xx) by endpoint and status code.",
            ["endpoint", "status_code"],
            registry=self.registry,
        )
        self.latency_seconds = Histogram(
            "docuflow_request_latency_seconds",
            "End-to-end request latency in seconds.",
            ["endpoint"],
            buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
            registry=self.registry,
        )
        self.classify_confidence = Histogram(
            "docuflow_classify_confidence",
            "Calibrated max confidence distribution for /classify.",
            buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.84, 0.9, 0.95, 1.0),
            registry=self.registry,
        )
        self.classify_predictions_total = Counter(
            "docuflow_classify_predictions_total",
            "Predicted class counts for /classify.",
            ["label"],
            registry=self.registry,
        )
        self.classify_decisions_total = Counter(
            "docuflow_classify_decisions_total",
            "Routing decisions and review reasons for /classify.",
            ["decision", "reason"],
            registry=self.registry,
        )
        self.extract_decisions_total = Counter(
            "docuflow_extract_decisions_total",
            "Always-review reason counts for /extract.",
            ["reason"],
            registry=self.registry,
        )
        self.ocr_fields_total = Counter(
            "docuflow_ocr_fields_total",
            "Receipt field extraction found/missing counts.",
            ["field", "found"],
            registry=self.registry,
        )
        self.model_info = Gauge(
            "docuflow_model_info",
            "Loaded classifier and OCR rules version info (value always 1).",
            ["model_version", "ocr_rules_version"],
            registry=self.registry,
        )
        self.model_info.labels(
            model_version=model_version, ocr_rules_version=ocr_rules_version
        ).set(1.0)
