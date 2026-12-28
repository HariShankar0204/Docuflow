# Phase 1 Classical Baseline Report (Validation Split Only)

- **Generated (UTC):** `2026-12-28T13:06:58.242162+00:00`
- **Model:** `LogisticRegression` on `32x32` grayscale pixels
- **Evaluated split:** `val` (train=10640, val=2288)
- **Macro-F1:** `0.3577`
- **Accuracy:** `0.3663`
- **Git commit:** `24fce2c6a0e3ea154ca893df8fb09fc210717477`
- **MLflow run ID:** `1fccda9c77314343b6321410943f7128`
- **Train manifest SHA-256:** `d84cf512fbeab28ab361e1568174a01dd5000f1e678dc7d0b92dd129b8a274f3`
- **Val manifest SHA-256:** `f094846e90e0668aba7ed1921a89605257ad17c2a0481fceaab8fe66130832dd`

## Per-Class Scores (Validation)

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| advertisement | 0.5119 | 0.3007 | 0.3789 | 143 |
| budget | 0.2857 | 0.3217 | 0.3026 | 143 |
| email | 0.6313 | 0.7902 | 0.7019 | 143 |
| file folder | 0.2121 | 0.1469 | 0.1736 | 143 |
| form | 0.3125 | 0.2797 | 0.2952 | 143 |
| handwritten | 0.5253 | 0.5804 | 0.5515 | 143 |
| invoice | 0.2181 | 0.2867 | 0.2477 | 143 |
| letter | 0.3587 | 0.4615 | 0.4037 | 143 |
| memo | 0.3462 | 0.3776 | 0.3612 | 143 |
| news article | 0.3028 | 0.3007 | 0.3018 | 143 |
| presentation | 0.1917 | 0.1608 | 0.1749 | 143 |
| questionnaire | 0.2019 | 0.1469 | 0.1700 | 143 |
| resume | 0.5604 | 0.7133 | 0.6277 | 143 |
| scientific publication | 0.4384 | 0.4476 | 0.4429 | 143 |
| scientific report | 0.2065 | 0.2238 | 0.2148 | 143 |
| specification | 0.4510 | 0.3217 | 0.3755 | 143 |

## Known Benchmark Limits
- RVL-CDIP has estimated **8.1% label noise** and at least **32% of test samples** share a duplicate or template with train (Larson et al., 2023, arXiv:2306.12550).
- Neither `test` nor `golden` was used in training or scoring this baseline.
