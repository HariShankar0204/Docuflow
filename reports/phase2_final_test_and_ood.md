# Phase 2 Final Holdout Report (Once-Only) — `effnetb0_stage_b_40ep_320`

Settings locked on `val` only before running this evaluation:

- **Image size / resize mode:** `320×320` (`stretch`)
- **Temperature `T`:** `1.163965`
- **Confidence threshold:** `0.84`
- **Always-review predicted classes:** `form, invoice, budget`
- **Test manifest SHA-256:** `1c4fcb4a1a9216a75af2b2b64ca36a00d05cdae1365ade8ecbf45ee2a4699265`
- **MLflow run ID:** `e95ec9e79cc24c7c86d54df5fefd4928`

## In-Scope RVL-CDIP `test` Results

- **Samples:** `2272` (`142`/class)
- **Full `test` accuracy / macro-F1:** `0.7359` / `0.7362`
- **NLL without / with `T`:** `0.8913` → `0.8860`
- **ECE (15 bins) without / with `T`:** `0.0339` → `0.0409`
- **Locked auto-processed:** `815/2272` (`35.87%` coverage, `64.13%` review)
- **Locked auto accuracy:** `0.9693` (`25` wrong auto)
- **Review reasons:** `446` `always_review_class`, `1011` `low_confidence`
- **Threshold-only comparison (no class override):** `934/2272` (`41.11%` coverage, `0.9636` auto acc, `34` wrong auto)

### `test` Routing by Predicted Class (Locked Rules)

| Predicted Class | Always Review | True Support | Pred Total | Auto | Review | Coverage | Wrong Auto | Auto Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| advertisement | no | 142 | 151 | 106 | 45 | 70.20% | 4 | 0.9623 |
| budget | yes | 142 | 127 | 0 | 127 | 0.00% | 0 | — |
| email | no | 142 | 134 | 90 | 44 | 67.16% | 1 | 0.9889 |
| file folder | no | 142 | 160 | 123 | 37 | 76.88% | 9 | 0.9268 |
| form | yes | 142 | 203 | 0 | 203 | 0.00% | 0 | — |
| handwritten | no | 142 | 140 | 92 | 48 | 65.71% | 0 | 1.0000 |
| invoice | yes | 142 | 116 | 0 | 116 | 0.00% | 0 | — |
| letter | no | 142 | 137 | 16 | 121 | 11.68% | 0 | 1.0000 |
| memo | no | 142 | 158 | 23 | 135 | 14.56% | 0 | 1.0000 |
| news article | no | 142 | 104 | 60 | 44 | 57.69% | 1 | 0.9833 |
| presentation | no | 142 | 205 | 37 | 168 | 18.05% | 3 | 0.9189 |
| questionnaire | no | 142 | 87 | 25 | 62 | 28.74% | 0 | 1.0000 |
| resume | no | 142 | 173 | 106 | 67 | 61.27% | 1 | 0.9906 |
| scientific publication | no | 142 | 135 | 75 | 60 | 55.56% | 3 | 0.9600 |
| scientific report | no | 142 | 128 | 8 | 120 | 6.25% | 3 | 0.6250 |
| specification | no | 142 | 114 | 54 | 60 | 47.37% | 0 | 1.0000 |

## Out-of-Scope (OOD) Results — Reported Separately

| OOD Set | Total | Auto (Locked) | Auto Rate | Review (Class / Low Conf) | Auto (Thr Only) | Mean / Median / P90 Conf |
|---|---:|---:|---:|---:|---:|---:|
| SROIE receipts (`rth/sroie-2019-v2` test) | 347 | 4 | 1.15% | 84 / 259 | 4 (1.15%) | 0.4030 / 0.3747 / 0.6284 |
| Synthetic non-documents | 200 | 7 | 3.50% | 14 / 179 | 7 (3.50%) | 0.3923 / 0.3485 / 0.6118 |

- **SROIE auto-processed predicted classes:** `{'specification': 3, 'handwritten': 1}`
- **SROIE threshold-only predicted classes:** `{'specification': 3, 'handwritten': 1}`
- **Synthetic auto-processed predicted classes:** `{'file folder': 5, 'resume': 2}`
- **Synthetic threshold-only predicted classes:** `{'file folder': 5, 'resume': 2}`

## Saved Charts (No Dataset Images)

- `reports/figures/phase2_final_test_cm.png`
- `reports/figures/phase2_ood_confidence_hist.png`

*No settings were changed after scoring `test`, SROIE, or synthetic. `golden.csv` remains untouched.*
