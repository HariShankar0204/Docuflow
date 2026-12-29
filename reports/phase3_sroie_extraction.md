# Phase 3 SROIE Receipt Extraction Report (`test` — `sroie-tesseract-rules-v1`)

- **Dataset:** `rth/sroie-2019-v2` @ `ede4bd3cd7e687bd5580d0e3f52cda1b4e9bac1c` (`test` split, `347` receipts)
- **OCR engine:** `tesseract` (`psm=6`, `max_side=2400`)
- **OCR latency (CPU):** p50 = `377.6 ms`, p95 = `564.8 ms`
- **Quality gate info (locked `conservative_p0.5_p99.5_blur75`):** `3/347` (`0.86%`) flagged (`{'blurry': 3}`)
- **Privacy:** Metrics only. Zero receipt images and zero receipt text are included.

## Per-Field Extraction Accuracy

| Field | Support | Found | Found Rate | Exact Match (All) | Norm Match (All) | Exact (When Found) | Norm (When Found) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `company` | 347 | 332 | 95.68% | 116 (33.43%) | 141 (40.63%) | 34.94% | 42.47% |
| `date` | 347 | 284 | 81.84% | 225 (64.84%) | 266 (76.66%) | 79.23% | 93.66% |
| `address` | 347 | 326 | 93.95% | 42 (12.10%) | 114 (32.85%) | 12.88% | 34.97% |
| `total` | 347 | 289 | 83.29% | 192 (55.33%) | 230 (66.28%) | 66.44% | 79.58% |

## `/extract` Auto-Decision Honesty Check (`found` != `correct`)

- **Auto-processed (all 4 fields `found=True`):** `238/347` (`68.59%`)
- **Auto results fully exact-correct (all 4 exact):** `12/238` (`5.04%`)
- **Auto results fully normalized-correct (all 4 norm):** `47/238` (`19.75%`)
- **End-to-end auto (passes quality gate AND all 4 found):** `238/347` (`68.59%`), fully normalized-correct: `47/238` (`19.75%`)

*`/extract` is for receipt images only (separate from `/classify`). Rules were tuned strictly on `sroie_train`.*

## Serving Policy Decision (OCR Rules Unchanged)

- **`/extract` `decision` is ALWAYS `"review"`** — extracted fields are returned as suggestions only.
- **Reason:** `"auto"` was removed because only **`16.52%` (`76/460`)** of all-4-found `sroie_train` receipts were fully normalized-correct (**`sroie_test`: `19.75%`, `47/238`**).
- **OCR rules (`sroie-tesseract-rules-v1`) were NOT changed.**
