# Phase 3 End-to-End Verification & CPU Latency Report

- **Environment:** WSL Ubuntu 24.04 CPU-only TF + Tesseract 5.3.4 + Postgres 16 (Docker, 127.0.0.1)
- **Model version:** `phase2-effnetb0-320-v1` (`320×320` `stretch`, `T=1.163965`, `thr=0.84`, always-review `form, invoice, budget`, locked quality gate `conservative_p0.5_p99.5_blur75`)
- **Cold start to `/ready`:** `6.07 s`
- **Binding:** API and Postgres bound strictly to `127.0.0.1` (no login — local demo limit).
- **Privacy:** Zero images, zero `source_ref`, and zero OCR text logged or stored.

## HTTP CPU Latency (Local, After Warmup)

| Endpoint | Samples | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) | Proposed p95 Limit (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `POST /classify` (CPU TF `320×320`) | 30 | 109.1 | 109.0 | 118.7 | 127.3 | `200` |
| `POST /extract` (Tesseract `psm=6`) | 30 | 590.3 | 507.5 | 1157.9 | 1572.3 | `1800` |

- **Sample `/classify` routing (30 `val` docs):** `{'auto': 13, 'review': 17}` (`{'always_review_class': 5, 'auto': 13, 'low_confidence': 12}`)
- **Proposed limits note:** Derived at `~1.5×` measured CPU p95; confirm before enforcing in Phase 4.

## End-to-End Checks Passed

- [x] GET /health 200
- [x] GET /ready 200 (model_loaded + database_ready)
- [x] POST /classify 400 corrupt, 413 >10MB
- [x] POST /extract 415 multi-page TIFF
- [x] POST /classify blank -> review (low_image_quality)
- [x] POST /extract real SROIE receipt -> always review (suggestions only)
- [x] GET /reviews excludes /extract and auto items
- [x] POST /reviews/{id} 422 invalid label, 200 valid, 409 duplicate
- [x] GET /metrics exposes all 9 Prometheus metric families
- [x] Uvicorn logs free of source_ref strings
