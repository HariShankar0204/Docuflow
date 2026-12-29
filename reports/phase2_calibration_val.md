# Phase 2 Calibration & Coverage Report (`val` only) — `effnetb0_stage_b_40ep_320`

- **Temperature `T`:** `1.1640`
- **NLL without / with temperature scaling:** `0.9422` → `0.9299`
- **ECE without / with temperature scaling (15 bins):** `0.0319` → `0.0354`
- **Full `val` accuracy / macro-F1:** `0.7308` / `0.7311`
- **Target auto accuracy:** `95.00%`
- **Val manifest SHA-256:** `f094846e90e0668aba7ed1921a89605257ad17c2a0481fceaab8fe66130832dd`
- **Reliability diagram:** `reports/figures/phase2_reliability_diagram.png`

## Overall Coverage vs Accuracy (`val`, temperature-scaled)

| Threshold | Auto Count | Coverage | Review Rate | Auto Accuracy | Auto Macro-F1 | Wrong Auto |
|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 1662/2288 | 72.64% | 27.36% | 0.8478 | 0.8283 | 253 |
| 0.55 | 1534/2288 | 67.05% | 32.95% | 0.8709 | 0.8464 | 198 |
| 0.60 | 1439/2288 | 62.89% | 37.11% | 0.8902 | 0.8600 | 158 |
| 0.65 | 1333/2288 | 58.26% | 41.74% | 0.9040 | 0.8713 | 128 |
| 0.70 | 1254/2288 | 54.81% | 45.19% | 0.9187 | 0.8816 | 102 |
| 0.75 | 1156/2288 | 50.52% | 49.48% | 0.9317 | 0.8980 | 79 |
| 0.80 | 1051/2288 | 45.94% | 54.06% | 0.9410 | 0.9082 | 62 |
| 0.85 | 945/2288 | 41.30% | 58.70% | 0.9534 | 0.9196 | 44 |
| 0.90 | 799/2288 | 34.92% | 65.08% | 0.9574 | 0.9128 | 34 |
| 0.95 | 561/2288 | 24.52% | 75.48% | 0.9733 | 0.8733 | 15 |

## Predicted-Class Breakdown at Lowest Threshold >= 95% (Calibrated T) (`thr=0.84`)

- **Auto-processed:** `970/2288` (`42.40%` coverage, `1318` sent to review)
- **Auto accuracy:** `0.9505` (`48` wrong auto)
- **Stays >= target for all higher thresholds:** `True`

| Predicted Class | True Support | Pred Total | Auto Count | Review Count | Coverage | Wrong Auto | Auto Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| advertisement | 143 | 143 | 108 | 35 | 75.52% | 4 | 0.9630 |
| budget | 143 | 134 | 29 | 105 | 21.64% | 3 | 0.8966 |
| email | 143 | 136 | 94 | 42 | 69.12% | 2 | 0.9787 |
| file folder | 143 | 159 | 120 | 39 | 75.47% | 7 | 0.9417 |
| form | 143 | 198 | 46 | 152 | 23.23% | 7 | 0.8478 |
| handwritten | 143 | 154 | 97 | 57 | 62.99% | 8 | 0.9175 |
| invoice | 143 | 114 | 42 | 72 | 36.84% | 5 | 0.8810 |
| letter | 143 | 132 | 27 | 105 | 20.45% | 1 | 0.9630 |
| memo | 143 | 161 | 26 | 135 | 16.15% | 0 | 1.0000 |
| news article | 143 | 115 | 59 | 56 | 51.30% | 1 | 0.9831 |
| presentation | 143 | 206 | 38 | 168 | 18.45% | 2 | 0.9474 |
| questionnaire | 143 | 87 | 24 | 63 | 27.59% | 0 | 1.0000 |
| resume | 143 | 161 | 103 | 58 | 63.98% | 0 | 1.0000 |
| scientific publication | 143 | 147 | 101 | 46 | 68.71% | 8 | 0.9208 |
| scientific report | 143 | 130 | 3 | 127 | 2.31% | 0 | 1.0000 |
| specification | 143 | 111 | 53 | 58 | 47.75% | 0 | 1.0000 |

## Predicted-Class Breakdown at Lowest Threshold >= 95% (Raw T=1.0) (`thr=0.90`)

- **Auto-processed:** `956/2288` (`41.78%` coverage, `1332` sent to review)
- **Auto accuracy:** `0.9508` (`47` wrong auto)
- **Stays >= target for all higher thresholds:** `True`

| Predicted Class | True Support | Pred Total | Auto Count | Review Count | Coverage | Wrong Auto | Auto Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| advertisement | 143 | 143 | 106 | 37 | 74.13% | 3 | 0.9717 |
| budget | 143 | 134 | 26 | 108 | 19.40% | 3 | 0.8846 |
| email | 143 | 136 | 92 | 44 | 67.65% | 2 | 0.9783 |
| file folder | 143 | 159 | 120 | 39 | 75.47% | 7 | 0.9417 |
| form | 143 | 198 | 46 | 152 | 23.23% | 7 | 0.8478 |
| handwritten | 143 | 154 | 95 | 59 | 61.69% | 8 | 0.9158 |
| invoice | 143 | 114 | 40 | 74 | 35.09% | 5 | 0.8750 |
| letter | 143 | 132 | 26 | 106 | 19.70% | 0 | 1.0000 |
| memo | 143 | 161 | 26 | 135 | 16.15% | 0 | 1.0000 |
| news article | 143 | 115 | 59 | 56 | 51.30% | 1 | 0.9831 |
| presentation | 143 | 206 | 38 | 168 | 18.45% | 2 | 0.9474 |
| questionnaire | 143 | 87 | 23 | 64 | 26.44% | 0 | 1.0000 |
| resume | 143 | 161 | 105 | 56 | 65.22% | 0 | 1.0000 |
| scientific publication | 143 | 147 | 99 | 48 | 67.35% | 8 | 0.9192 |
| scientific report | 143 | 130 | 4 | 126 | 3.08% | 1 | 0.7500 |
| specification | 143 | 111 | 51 | 60 | 45.95% | 0 | 1.0000 |

## Locked Routing Rule (Chosen on `val` Only)

- **Decision split:** `val`
- **Threshold / Temperature:** `0.84` / `1.163965`
- **Always-review predicted classes:** `form, invoice, budget`
- **Auto-processed (`val`):** `853/2288` (`37.28%` coverage, `1435` sent to review)
- **Review reasons (`val`):** `446` by `always_review_class`, `989` by `low_confidence`
- **Auto accuracy (`val`):** `0.9613` (`33` wrong auto)

## Per-True-Class Coverage & Auto Accuracy (`val`, `cov / acc`)

| True Class | 0.50 | 0.55 | 0.60 | 0.65 | 0.70 | 0.75 | 0.80 | 0.85 | 0.90 | 0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| advertisement | 90% / 90% | 86% / 91% | 81% / 96% | 80% / 96% | 80% / 96% | 77% / 98% | 76% / 98% | 73% / 100% | 66% / 100% | 58% / 100% |
| budget | 60% / 69% | 55% / 72% | 50% / 73% | 43% / 76% | 38% / 74% | 31% / 73% | 24% / 77% | 20% / 82% | 17% / 79% | 9% / 85% |
| email | 83% / 97% | 80% / 97% | 79% / 98% | 76% / 99% | 76% / 99% | 73% / 99% | 68% / 99% | 62% / 99% | 58% / 99% | 43% / 98% |
| file folder | 90% / 99% | 87% / 100% | 86% / 100% | 85% / 100% | 85% / 100% | 83% / 100% | 80% / 100% | 78% / 100% | 76% / 100% | 62% / 100% |
| form | 64% / 86% | 61% / 87% | 57% / 90% | 50% / 92% | 46% / 92% | 42% / 95% | 34% / 94% | 29% / 93% | 17% / 88% | 10% / 93% |
| handwritten | 87% / 94% | 83% / 96% | 81% / 97% | 78% / 97% | 77% / 97% | 72% / 97% | 68% / 97% | 64% / 98% | 56% / 98% | 46% / 97% |
| invoice | 68% / 74% | 60% / 78% | 56% / 80% | 49% / 80% | 43% / 87% | 38% / 87% | 31% / 87% | 27% / 92% | 20% / 93% | 13% / 89% |
| letter | 57% / 79% | 49% / 83% | 42% / 83% | 38% / 83% | 31% / 84% | 29% / 85% | 26% / 84% | 22% / 84% | 12% / 82% | 1% / 50% |
| memo | 73% / 82% | 62% / 81% | 57% / 84% | 48% / 87% | 41% / 90% | 35% / 90% | 27% / 89% | 20% / 89% | 13% / 95% | 6% / 100% |
| news article | 77% / 85% | 75% / 86% | 69% / 87% | 64% / 86% | 59% / 89% | 55% / 88% | 50% / 89% | 45% / 88% | 35% / 90% | 21% / 90% |
| presentation | 66% / 85% | 58% / 87% | 54% / 88% | 48% / 90% | 39% / 93% | 33% / 94% | 31% / 93% | 26% / 92% | 22% / 91% | 14% / 95% |
| questionnaire | 57% / 68% | 50% / 72% | 44% / 73% | 34% / 78% | 31% / 80% | 26% / 81% | 22% / 84% | 19% / 85% | 15% / 82% | 4% / 67% |
| resume | 92% / 93% | 88% / 94% | 86% / 96% | 85% / 97% | 84% / 97% | 81% / 97% | 78% / 97% | 72% / 99% | 62% / 99% | 49% / 100% |
| scientific publication | 85% / 95% | 83% / 97% | 80% / 98% | 78% / 99% | 78% / 99% | 75% / 99% | 71% / 99% | 64% / 99% | 55% / 100% | 41% / 100% |
| scientific report | 43% / 44% | 31% / 41% | 24% / 35% | 20% / 36% | 15% / 32% | 10% / 43% | 6% / 50% | 5% / 43% | 4% / 33% | 0% / — |
| specification | 70% / 80% | 65% / 83% | 61% / 85% | 57% / 84% | 53% / 84% | 49% / 87% | 44% / 92% | 36% / 98% | 29% / 100% | 15% / 100% |

*Threshold is NOT locked yet. Confirm before running val error analysis and scoring `test` and OOD once. `golden` remains untouched.*
