# Phase 3b Step 2 — LiLT Fine-Tuning Result on `dev` (`125` Receipts)

- **Model:** `SCUT-DLVCLab/lilt-roberta-en-base` @ `96328faae824978e47bd0e8ea09f66b85efda5f5` (MIT)
- **OCR input (same for rules & LiLT):** `ppocrv6_small_1600_cls0` (zero SROIE ground-truth text at prediction time; zero `sroie_test` access).
- **Overall verdict vs ALL locked bars:** **`FAIL_KEEP_RULES`** (fallback policy if failed: **`keep_rules`**).
- **Honesty note:** The old rules (sroie-tesseract-rules-v1) were tuned on all 626 sroie_train receipts, including dev, so dev favours them.
- **Privacy:** Metrics only. Zero receipt images and zero receipt text.

## Per-Field & All-4 Normalized Accuracy (`dev`, `125` Receipts)

| Field | Rules Norm (`ppocrv6_small_1600_cls0`) | LiLT Norm | Δ (pts) | Bar (`>= -2.0 pts`) |
|---|---:|---:|---:|---|
| `company` | 63.20% | **72.00%** | +8.80 pts | PASS |
| `date` | 89.60% | **76.00%** | -13.60 pts | FAIL |
| `address` | 48.80% | **56.80%** | +8.00 pts | PASS |
| `total` | 79.20% | **84.00%** | +4.80 pts | PASS |
| **All-4 norm (all 125 `dev`)** | 28.80% (36/125) | **38.40%** (48/125) | **+9.60 pts** | FAIL (`>= +15.0 pts`) |
| *All-4 norm (of all-4-found)* | 33.33% (36/108) | 47.06% (48/102) | +13.73 pts | info |

## Locked Bar Checks

| Bar | Limit | Measured | Status |
|---|---|---|---|
| All-4 norm gain over rules | `>= +15.0 pts` | `+9.60 pts` | FAIL |
| Worst single-field norm drop | `>= -2.0 pts` | `-13.60 pts` (`date`) | FAIL |
| Saved model size | `<= 600.0 MB` | `524.29 MB` | PASS |
| End-to-end CPU `p95` (OCR + LiLT) | `<= 3000.0 ms` | `2485.9 ms` (125 paired) / `2772.3 ms` (30 live) | PASS |
| Fine-tuning time cap | `<= 45.0 min` | `21.75 min` (`best_epoch=10`, stopped at ep `15`) | PASS |

## Training & CPU Latency Details

- **BIO training label coverage (`train`, 501 receipts):** `company=99.40%`, `date=90.42%`, `address=98.80%`, `total=99.00%`; truncated `>512` tokens: `train=3/501`, `dev=2/125`.
- **Peak GPU VRAM:** `2500.3 MiB` | `seqeval` entity F1 on `dev`: `0.9115`.
- **LiLT-only CPU (125 `dev`):** `p50=687.8 ms`, `p95=724.7 ms`.
- **OCR-only CPU (cached 125 `dev`):** `p50=1261.0 ms`, `p95=1764.9 ms`.
- **Paired OCR + LiLT sum (125 `dev`):** `p50=1949.3 ms`, `p95=2485.9 ms`.
- **Live end-to-end OCR + LiLT (30 `dev`):** `p50=2178.2 ms`, `p95=2772.3 ms`.
