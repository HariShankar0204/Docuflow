# Phase 3b Step 1b — RapidOCR PP-OCRv6 Speed/Accuracy Sweep on `dev` (`125` Receipts)

- **Split:** `data/manifests/sroie_dev_split.csv` (`125` receipts; SHA-256 `f6cbfadee0ccc4ea7d8a4ad6fa42d74a7c8ea6b1a565b582d8e68f8403b2c39a`)
- **Grid (no other tuning):** `PP-OCRv6` `small`/`tiny` × `max_side` `2400`/`1600` × `use_cls` `True`/`False` (ONNX Runtime CPU).
- **Selection rule:** `>= +5.0 pts` over `tesseract_raw` on weighted exact-alnum substring presence (no 3-of-4 route) **AND** CPU `p95 < 2500 ms`; pick highest weighted exact-alnum.
- **Result:** `any_config_meets_both = True` | selected = **`ppocrv6_small_1600_cls0`**
- **Honesty note:** The old rules (sroie-tesseract-rules-v1) were tuned on all 626 sroie_train receipts, including dev, so dev favours them.
- **Privacy:** Metrics only. Zero receipt images, zero receipt text, and zero `sroie_test` access.

## Exact-Alnum Substring Presence & CPU Latency

| Config | Source | `company` | `date` | `address` | `total` | Weighted Mean | Δ vs Raw | Norm Pres. | CPU p50 (ms) | CPU p95 (ms) | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `tesseract_raw` (baseline) | `step1_cache` | 61.60% | 84.80% | 56.00% | 88.00% | **72.60%** | +0.00 pts | 67.40% | 414.2 | 677.3 | baseline |
| `ppocrv6_small_2400_cls1` | `step1_cache` | 90.40% | 100.00% | 74.40% | 97.60% | **90.60%** | +18.00 pts | 81.60% | 2056.6 | 3206.2 | FAIL (p95) |
| `ppocrv6_small_2400_cls0` | `fresh_run` | 90.40% | 100.00% | 74.40% | 97.60% | **90.60%** | +18.00 pts | 81.60% | 1364.4 | 2590.8 | FAIL (p95) |
| `ppocrv6_small_1600_cls1` | `fresh_run` | 88.80% | 98.40% | 78.40% | 99.20% | **91.20%** | +18.60 pts | 81.60% | 1570.9 | 2046.1 | PASS (both) |
| `ppocrv6_small_1600_cls0` | `fresh_run` | 89.60% | 99.20% | 78.40% | 99.20% | **91.60%** | +19.00 pts | 82.00% | 1261.0 | 1764.9 | **WINNER** |
| `ppocrv6_tiny_2400_cls1` | `fresh_run` | 76.80% | 99.20% | 67.20% | 97.60% | **85.20%** | +12.60 pts | 72.00% | 603.1 | 1047.5 | PASS (both) |
| `ppocrv6_tiny_2400_cls0` | `fresh_run` | 77.60% | 99.20% | 67.20% | 97.60% | **85.40%** | +12.80 pts | 72.20% | 358.1 | 845.5 | PASS (both) |
| `ppocrv6_tiny_1600_cls1` | `fresh_run` | 74.40% | 97.60% | 59.20% | 99.20% | **82.60%** | +10.00 pts | 69.20% | 566.7 | 849.9 | PASS (both) |
| `ppocrv6_tiny_1600_cls0` | `fresh_run` | 75.20% | 97.60% | 59.20% | 99.20% | **82.80%** | +10.20 pts | 69.40% | 327.0 | 560.8 | PASS (both) |

## Unchanged `sroie-tesseract-rules-v1` Baseline on `dev` (Step 2 Context)

> The old rules (sroie-tesseract-rules-v1) were tuned on all 626 sroie_train receipts, including dev, so dev favours them.

| Config | `company` (norm) | `date` (norm) | `address` (norm) | `total` (norm) | All-4 Found | All-4 Norm (of Found) | All-4 Norm (of All `dev`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tesseract_raw` | 44.00% | 82.40% | 28.80% | 62.40% | 92/125 (73.60%) | 17/92 (18.48%) | 13.60% |
| `ppocrv6_small_2400_cls1` | 65.60% | 89.60% | 48.80% | 78.40% | 107/125 (85.60%) | 36/107 (33.64%) | 28.80% |
| `ppocrv6_small_2400_cls0` | 65.60% | 89.60% | 48.80% | 78.40% | 107/125 (85.60%) | 36/107 (33.64%) | 28.80% |
| `ppocrv6_small_1600_cls1` | 63.20% | 89.60% | 48.80% | 79.20% | 108/125 (86.40%) | 36/108 (33.33%) | 28.80% |
| `ppocrv6_small_1600_cls0` | 63.20% | 89.60% | 48.80% | 79.20% | 108/125 (86.40%) | 36/108 (33.33%) | 28.80% |
| `ppocrv6_tiny_2400_cls1` | 47.20% | 91.20% | 32.80% | 76.80% | 109/125 (87.20%) | 22/109 (20.18%) | 17.60% |
| `ppocrv6_tiny_2400_cls0` | 48.00% | 91.20% | 32.80% | 77.60% | 109/125 (87.20%) | 23/109 (21.10%) | 18.40% |
| `ppocrv6_tiny_1600_cls1` | 46.40% | 85.60% | 28.80% | 77.60% | 102/125 (81.60%) | 17/102 (16.67%) | 13.60% |
| `ppocrv6_tiny_1600_cls0` | 46.40% | 85.60% | 28.80% | 77.60% | 103/125 (82.40%) | 17/103 (16.50%) | 13.60% |

## ONNX Model File Sizes (Apache-2.0)

- `PP-OCRv6_det_small.onnx`: `9.93 MB`
- `PP-OCRv6_det_tiny.onnx`: `1.83 MB`
- `PP-OCRv6_rec_small.onnx`: `21.23 MB`
- `PP-OCRv6_rec_tiny.onnx`: `4.49 MB`
- `ch_ppocr_mobile_v2.0_cls_mobile.onnx`: `0.59 MB`

*Step 1's `rapidocr_ppocr` (`small_2400_cls1`) cache was reused unchanged; the 7 other configs ran fresh with one synthetic warmup call before timing.*
