# Phase 1 Classical Baseline Report (Validation Split Only)

- **Generated (UTC):** `2026-12-28T12:16:01.618817+00:00`
- **Model:** `LogisticRegression` on `32x32` grayscale pixels
- **Evaluated split:** `val` (train=10640, val=2288)
- **Macro-F1:** `0.3570`
- **Accuracy:** `0.3654`
- **Git commit:** `5388a0e9ed2e4c19167be1d8cf1210a4c1b98589`
- **MLflow run ID:** `8cd57d088b9a4a75a73c92ee5698b1fe`
- **Train manifest SHA-256:** `8a26dc5c0aa89c95153fd8f243f662cd4f52e0b08578438924ce7f118932f099`
- **Val manifest SHA-256:** `34b8245bb1448befc9ebcee7ad93f59839994ca700a8993fbf4ad3358a840aac`

## Per-Class Scores (Validation)

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| advertisement | 0.5057 | 0.3077 | 0.3826 | 143 |
| budget | 0.2840 | 0.3357 | 0.3077 | 143 |
| email | 0.6129 | 0.7972 | 0.6930 | 143 |
| file folder | 0.2083 | 0.1399 | 0.1674 | 143 |
| form | 0.3115 | 0.2657 | 0.2868 | 143 |
| handwritten | 0.5283 | 0.5874 | 0.5563 | 143 |
| invoice | 0.2258 | 0.2937 | 0.2553 | 143 |
| letter | 0.3626 | 0.4615 | 0.4062 | 143 |
| memo | 0.3171 | 0.3636 | 0.3388 | 143 |
| news article | 0.3077 | 0.3077 | 0.3077 | 143 |
| presentation | 0.1866 | 0.1748 | 0.1805 | 143 |
| questionnaire | 0.1961 | 0.1399 | 0.1633 | 143 |
| resume | 0.5952 | 0.6993 | 0.6431 | 143 |
| scientific publication | 0.4228 | 0.4406 | 0.4315 | 143 |
| scientific report | 0.2098 | 0.2098 | 0.2098 | 143 |
| specification | 0.4694 | 0.3217 | 0.3817 | 143 |

## Known Benchmark Limits
- RVL-CDIP has estimated **8.1% label noise** and at least **32% of test samples** share a duplicate or template with train (Larson et al., 2023, arXiv:2306.12550).
- Neither `test` nor `golden` was used in training or scoring this baseline.
