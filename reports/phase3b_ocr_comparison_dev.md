# Phase 3b Step 1 — OCR Comparison on `dev` (`125` Receipts)

- **Split:** `data/manifests/sroie_dev_split.csv` (`125` receipts; SHA-256 `f6cbfadee0ccc4ea7d8a4ad6fa42d74a7c8ea6b1a565b582d8e68f8403b2c39a`)
- **Pre-registered bar (strict, no 3-of-4 route):** `>= +5.0` percentage points over `tesseract_raw` on support-weighted mean of **exact-alnum substring presence** across the 4 fields.
- **Result:** `bar_passed = True` | best alternative = `rapidocr_ppocr` (`+18.00 pts`) | selected = **`rapidocr_ppocr`**
- **Honesty note:** The old rules (sroie-tesseract-rules-v1) were tuned on all 626 sroie_train receipts, including dev, so dev favours them.
- **Privacy:** Metrics only. Zero receipt images, zero receipt text, and zero `sroie_test` access.

## Primary Metric — Exact-Alnum Substring Presence (Winner Bar)

| Engine | `company` | `date` | `address` | `total` | Weighted Mean | Δ vs Raw | Bar (`>= +5.0 pts`) | CPU p50 (ms) | CPU p95 (ms) | Cold Init (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tesseract_raw` | 61.60% | 84.80% | 56.00% | 88.00% | **72.60%** | +0.00 pts | baseline | 414.2 | 677.3 | 0.0 |
| `tesseract_cleanup` | 36.00% | 65.60% | 32.00% | 75.20% | **52.20%** | -20.40 pts | FAIL | 382.5 | 604.2 | 0.0 |
| `rapidocr_ppocr` | 90.40% | 100.00% | 74.40% | 97.60% | **90.60%** | +18.00 pts | PASS | 2056.6 | 3206.2 | 11.2 |

## Secondary Diagnostic — Normalized Presence

*Definitions: `company`/`address` use case+whitespace(+comma/dot) normalized substring; `date` matches any ISO date parsed from OCR lines; `total` matches any 2-decimal amount parsed from OCR text.*

| Engine | `company` | `date` | `address` | `total` | Weighted Mean |
|---|---:|---:|---:|---:|---:|
| `tesseract_raw` | 59.20% | 84.80% | 38.40% | 87.20% | 67.40% |
| `tesseract_cleanup` | 33.60% | 62.40% | 19.20% | 72.80% | 47.00% |
| `rapidocr_ppocr` | 76.00% | 91.20% | 60.80% | 98.40% | 81.60% |

## Informational Context — Unchanged `sroie-tesseract-rules-v1` on `dev`

> The old rules (sroie-tesseract-rules-v1) were tuned on all 626 sroie_train receipts, including dev, so dev favours them.

| Engine | `company` (norm) | `date` (norm) | `address` (norm) | `total` (norm) | All-4 Found | All-4 Norm (of Found) | All-4 Norm (of All `dev`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tesseract_raw` | 44.00% | 82.40% | 28.80% | 62.40% | 92/125 (73.60%) | 17/92 (18.48%) | 13.60% |
| `tesseract_cleanup` | 26.40% | 61.60% | 16.00% | 48.80% | 70/125 (56.00%) | 3/70 (4.29%) | 2.40% |
| `rapidocr_ppocr` | 65.60% | 89.60% | 48.80% | 78.40% | 107/125 (85.60%) | 36/107 (33.64%) | 28.80% |

## Maintained Package & Licence Check (Verified on PyPI `2026-12-31`)

| Package | Version | Uploaded | Licence | Notes |
|---|---|---|---|---|
| `rapidocr` | `3.10.1` | `2026-12-08` | Apache-2.0 | Bundled PP-OCRv6 small ONNX (`31.75 MB`, Apache-2.0); replaces superseded `rapidocr-onnxruntime==1.4.4` (`2025-01-17`). |
| `onnxruntime` | `1.32.0` | `2026-11-13` | MIT | CPU execution provider. |
| `opencv-python-headless` | `5.1.0.95` | `2026-11-17` | Apache-2.0 | Used for illumination normalization + Otsu cleanup. |
| `pytesseract` | `0.3.13` | `2024-08-16` | Apache-2.0 | Wraps system `tesseract 5.3.4`. |

*Latency preference: CPU `p95 <= 2,500 ms`. Isolated `.venv-3b` size is recorded separately and `requirements.txt` / `.venv` / CI remain unchanged.*
