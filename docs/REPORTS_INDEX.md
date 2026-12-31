# Saved Reports Index

Reports live under `reports/` (metrics and counts-only charts; zero dataset images, zero PII)
and are linked here from `docs/`.

## Phase 1 — Data Quality & Classical Baseline
- Data quality log: [DATA_QUALITY_LOG.md](DATA_QUALITY_LOG.md)
- Baseline report (`val` only): [../reports/baseline_val_metrics.json](../reports/baseline_val_metrics.json)
- Baseline report (`val` only): [../reports/baseline_val_report.md](../reports/baseline_val_report.md)

## Phase 2 — CNNs, Calibration, Error Analysis & Once-Only Holdout
- Validation calibration & routing rules (`val` only, locked `thr=0.84`, `T=1.163965`, always-review `form`, `invoice`, `budget`):
  - [../reports/phase2_calibration_val.md](../reports/phase2_calibration_val.md)
  - [../reports/phase2_calibration_val.json](../reports/phase2_calibration_val.json)
  - Reliability diagram: [../reports/figures/phase2_reliability_diagram.png](../reports/figures/phase2_reliability_diagram.png)
- Validation error analysis (**AI assistant review, high-confidence errors only** — `60` of `616` `val` mistakes):
  - [../reports/phase2_error_analysis_val.md](../reports/phase2_error_analysis_val.md)
  - [../reports/phase2_error_analysis_val.json](../reports/phase2_error_analysis_val.json)
- Once-only holdout evaluation (`test`, SROIE OOD, synthetic OOD — **does NOT include the Phase 3 image-quality gate**):
  - [../reports/phase2_final_test_and_ood.md](../reports/phase2_final_test_and_ood.md)
  - [../reports/phase2_final_test_and_ood.json](../reports/phase2_final_test_and_ood.json)
  - Test confusion matrix: [../reports/figures/phase2_final_test_cm.png](../reports/figures/phase2_final_test_cm.png)
  - OOD confidence histogram: [../reports/figures/phase2_ood_confidence_hist.png](../reports/figures/phase2_ood_confidence_hist.png)

## Phase 3 — Quality Gate, SROIE Extraction & API
- Validation quality-gate stress test & locked bounds (`conservative_p0.5_p99.5_blur75`, unusable input only):
  - [../reports/phase3_quality_gate_val.md](../reports/phase3_quality_gate_val.md)
  - [../reports/phase3_quality_gate_val.json](../reports/phase3_quality_gate_val.json)
  - Distribution chart: [../reports/figures/phase3_quality_val_dists.png](../reports/figures/phase3_quality_val_dists.png)
- SROIE receipt extraction (tuned on `sroie_train` only, scored once on `sroie_test`; `/extract` always returns `review` / suggestions only):
  - [../reports/phase3_sroie_train_metrics.json](../reports/phase3_sroie_train_metrics.json)
  - [../reports/phase3_sroie_extraction.md](../reports/phase3_sroie_extraction.md)
  - [../reports/phase3_sroie_extraction.json](../reports/phase3_sroie_extraction.json)
- End-to-end serving verification & CPU latency benchmark (proposed limits, not locked yet):
  - [../reports/phase3_serving_latency.md](../reports/phase3_serving_latency.md)
  - [../reports/phase3_serving_latency.json](../reports/phase3_serving_latency.json)

## Phase 3b — OCR Comparison (`dev` Only) & Layout-Aware Extraction
- Step 1 OCR comparison on `sroie_dev_split.csv` (`125` receipts, strict `+5.0 pt` weighted exact-alnum bar, no 3-of-4 route; `rapidocr_ppocr` passed at `+18.00 pts`, CPU `p95 = 3,206.2 ms` exceeds `2,500 ms` preference & Step 2 `3,000 ms` end-to-end bar):
  - [../reports/phase3b_ocr_comparison_dev.md](../reports/phase3b_ocr_comparison_dev.md)
  - [../reports/phase3b_ocr_comparison_dev.json](../reports/phase3b_ocr_comparison_dev.json)
- Step 1b bounded `PP-OCRv6` speed/accuracy sweep on `sroie_dev_split.csv` (`small`/`tiny` × `2400`/`1600` × `use_cls` on/off; strict `+5.0 pt` bar AND CPU `p95 < 2,500 ms`; winner `ppocrv6_small_1600_cls0` at `+19.00 pts`, `p95 = 1,764.9 ms`):
  - [../reports/phase3b_ocr_speed_sweep_dev.md](../reports/phase3b_ocr_speed_sweep_dev.md)
  - [../reports/phase3b_ocr_speed_sweep_dev.json](../reports/phase3b_ocr_speed_sweep_dev.json)
