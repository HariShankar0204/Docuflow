# Phase 3 Image-Quality Gate (`val` only — LOCKED: `conservative_p0.5_p99.5_blur75`)

> **Important:** Phase 2 `test` numbers (`0.7362` macro-F1, `35.87%` coverage, `0.9693` auto-acc) **do NOT include this Phase 3 quality gate.**

- **Split:** `val` only (`2288` images, SHA-256 `f094846e90e0668aba7ed1921a89605257ad17c2a0481fceaab8fe66130832dd`)
- **Status:** `locked` (`conservative_p0.5_p99.5` with `min_blur_laplacian_var: 75.0` for both `/classify` and `/extract`)
- **Purpose:** Unusable-input guard only; **do NOT claim it improves accuracy.**
- **Locked Phase 2 `val` baseline (no quality gate):** `853/2288` (`37.28%` coverage, `0.9613` auto-acc, `33` wrong auto)
- **Error-analysis blank/sparse `AUTO` errors tracked (`val`):** `8` (`['form__000453', 'handwritten__000935', 'invoice__000646', 'letter__000917', 'letter__000928', 'memo__000444', 'presentation__000784', 'presentation__001161']`)
- **Dimension floor note:** `min_width=200` and `min_height=200` are safety floors rather than `val` quantiles, so smaller valid receipts/scans are not falsely rejected.
- **Distribution chart (no dataset images):** `reports/figures/phase3_quality_val_dists.png`

## `val` Metric Percentiles

| Metric | min | p0.5 | p1 | p2 | p5 | p50 | p95 | p98 | p99 | p99.5 | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `width` | 611.0 | 672.88 | 724.0 | 754.0 | 754.0 | 762.0 | 802.0 | 814.26 | 845.0 | 853.695 | 949.0 |
| `height` | 1000.0 | 1000.0 | 1000.0 | 1000.0 | 1000.0 | 1000.0 | 1000.0 | 1000.0 | 1000.0 | 1000.0 | 1000.0 |
| `blur_laplacian_var` | 75.6338 | 208.1685 | 289.6811 | 409.94 | 710.665 | 5238.9446 | 15352.4493 | 18719.1251 | 21710.8956 | 27132.1633 | 46975.6992 |
| `brightness_mean` | 26.9514 | 74.7427 | 102.2051 | 131.8373 | 193.7818 | 242.3987 | 253.0762 | 254.0293 | 254.2947 | 254.5132 | 254.8137 |
| `brightness_std` | 6.0343 | 9.1886 | 11.1891 | 13.0613 | 18.5686 | 47.3323 | 97.7456 | 115.3267 | 120.8828 | 123.2141 | 126.8913 |
| `near_white_ratio` | 0.1025 | 0.2482 | 0.2893 | 0.4427 | 0.6507 | 0.9117 | 0.9859 | 0.9923 | 0.9943 | 0.9964 | 0.9987 |
| `near_black_ratio` | 0.0001 | 0.0004 | 0.0005 | 0.0007 | 0.0016 | 0.0168 | 0.1681 | 0.4062 | 0.5354 | 0.6926 | 0.8918 |
| `ink_ratio` | 0.001 | 0.0027 | 0.0041 | 0.0057 | 0.0106 | 0.0687 | 0.286 | 0.5335 | 0.6721 | 0.7188 | 0.896 |

## Candidate Profiles & `val` Review Impact

| Profile | Val Flagged (Gate) | Gate Rate | AUTO-Correct Pushed | AUTO-Wrong Caught | Blank/Sparse Caught (of 8) | Combined Auto | Combined Cov | Combined Auto Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `conservative_p0.5_p99.5` | 29/2288 | 1.27% | 18 | 0 | 0/8 | 835 | 36.49% | 0.9605 |
| `balanced_p1_p99` | 54/2288 | 2.36% | 34 | 2 | 2/8 | 817 | 35.71% | 0.9621 |
| `strict_p2_p98` | 119/2288 | 5.20% | 80 | 2 | 2/8 | 771 | 33.70% | 0.9598 |

## Exact Bounds & Flag Counts Per Candidate

### `conservative_p0.5_p99.5`
- **Bounds:** `{'min_width': 200, 'min_height': 200, 'min_blur_laplacian_var': 208.17, 'min_brightness_mean': 74.74, 'max_brightness_mean': 254.51, 'min_brightness_std': 9.19, 'max_near_white_ratio': 0.9964, 'max_near_black_ratio': 0.6926}`
- **Per-flag counts on `val`:** `{'too_dark': 12, 'mostly_black': 12, 'too_bright': 12, 'blurry': 12, 'mostly_blank_white': 12, 'low_contrast': 12}`
- **Caught blank/sparse `AUTO` errors:** `[]`

### `balanced_p1_p99`
- **Bounds:** `{'min_width': 200, 'min_height': 200, 'min_blur_laplacian_var': 289.68, 'min_brightness_mean': 102.21, 'max_brightness_mean': 254.29, 'min_brightness_std': 11.19, 'max_near_white_ratio': 0.9943, 'max_near_black_ratio': 0.5354}`
- **Per-flag counts on `val`:** `{'too_bright': 24, 'too_dark': 23, 'mostly_black': 23, 'mostly_blank_white': 23, 'blurry': 23, 'low_contrast': 23}`
- **Caught blank/sparse `AUTO` errors:** `['letter__000928', 'presentation__001161']`

### `strict_p2_p98`
- **Bounds:** `{'min_width': 200, 'min_height': 200, 'min_blur_laplacian_var': 409.94, 'min_brightness_mean': 131.84, 'max_brightness_mean': 254.03, 'min_brightness_std': 13.06, 'max_near_white_ratio': 0.9923, 'max_near_black_ratio': 0.4062}`
- **Per-flag counts on `val`:** `{'too_dark': 46, 'mostly_black': 46, 'blurry': 46, 'low_contrast': 46, 'mostly_blank_white': 46, 'too_bright': 45}`
- **Caught blank/sparse `AUTO` errors:** `['letter__000928', 'presentation__001161']`


## Locked Gate & Pre-Lock Stress Test

- **Locked bounds (`configs/phase3.yaml`):** `min_width=200`, `min_height=200`, `min_blur_laplacian_var=75.0`, `min_brightness_mean=74.74`, `max_brightness_mean=254.51`, `min_brightness_std=9.19`, `max_near_white_ratio=0.9964`, `max_near_black_ratio=0.6926`.
- **Why `min_blur_laplacian_var=75.0` instead of `208.17`:** At `208.17`, `57/626` (`9.1%`) of `sroie_train` receipts were flagged blurry; at `75.0`, only **`3/626` (`0.48%`)** of `sroie_train` were flagged, while **100%** of blurred `val` copies (`r=2, 3, 5, 8`) were still caught.
- **Full `val` under locked gate:** `27/2288` (`1.18%`) flagged (`too_dark: 12`, `mostly_black: 12`, `too_bright: 12`, `mostly_blank_white: 12`, `low_contrast: 12`, `blurry: 0`).
- **Reminder:** Phase 2 `test` numbers (`0.7362` macro-F1, `35.87%` coverage, `0.9693` auto-acc) **do NOT include this gate**, and this gate is for unusable input only (not an accuracy improvement claim).

| Stress-Test Slice | Flagged | Rate | Key Note |
|---|---:|---:|---|
| `val_clean_100` | 1/100 | 1.0% | `too_bright`, `low_contrast`, `mostly_blank_white` |
| `val_blur_r2` | 100/100 | 100.0% | `blur max=65.3` (< 75) |
| `val_blur_r3` | 100/100 | 100.0% | `blur max=11.1` (< 75) |
| `val_blur_r5` | 100/100 | 100.0% | `blur max=2.7` (< 75) |
| `val_blur_r8` | 100/100 | 100.0% | `blur max=1.5` (< 75) |
| `blank_pure_white_255` | 20/20 | 100.0% | `blurry`, `too_bright`, `low_contrast`, `mostly_blank_white` |
| `blank_near_white_252+-3` | 20/20 | 100.0% | `low_contrast`, `mostly_blank_white` |
| `blank_solid_gray_200` | 20/20 | 100.0% | `blurry`, `low_contrast` |
| `val_dark_x0.35` | 22/100 | 22.0% | bright `p50=85.3` (`low_contrast:14, too_dark:7, blurry:7`) |
| `val_dark_x0.25` | 100/100 | 100.0% | bright `p50=60.4` (`too_dark:100`) |
| `val_dark_x0.15` | 100/100 | 100.0% | bright `p50=36.4` (`too_dark:100`) |
| `sroie_train` (626) | 3/626 | 0.48% | `blurry: 3` only (no other flags) |

### Upload Dimension Observation (`sroie_train`)
- `sroie_train` includes A4 600-DPI scans up to **`4961×7016` (`34.8 MP`; `p95 height=7016`)**, exceeding the initial `max_height=6000` / `max_pixels=25,000,000` limits in `configs/phase3.yaml`. Flagged for user decision before enabling `/extract` HTTP upload checks.
