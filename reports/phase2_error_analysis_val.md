# Phase 2 Error Analysis (`val` only) — `effnetb0_stage_b_40ep_320`

- **Total `val` mistakes:** `616 / 2288` (`26.92%`)
- **All `val` mistakes by locked route (`thr=0.84`, `T=1.163965`, always-review `form, invoice, budget`):** `33` `AUTO`, `171` `REV:always_review_class`, `412` `REV:low_confidence`
- **Reviewer:** **AI assistant** *(not human-reviewed)*
- **Inspected sample scope:** **high-confidence `val` errors only** (`60` of `616` total `val` mistakes, `conf >= 0.811`) — **all `48`** with `conf >= 0.84` (`33` `AUTO` + `15` caught by `always_review_class`) plus the next **`12`** highest-confidence mistakes (`0.811`–`0.839`). Not a random sample; lower-confidence error proportions may differ.
- **Privacy / hygiene:** Visual inspection used temporary thumbnail sheets outside the repo (deleted afterwards). Zero dataset images and zero personal names/ID numbers are stored here.

## Failure Mode Grouping (60 Inspected High-Confidence `val` Mistakes)

| Category | Total (60) | Share | AUTO (33) | Always-Review (19) | Low-Conf (8) |
|---|---:|---:|---:|---:|---:|
| `label_noise_model_right` | 21 | 35.0% | 12 | 9 | 0 |
| `ambiguous_hybrid` | 13 | 21.7% | 7 | 4 | 2 |
| `model_error_layout_confusion` | 11 | 18.3% | 3 | 5 | 3 |
| `blank_or_degraded_scan` | 6 | 10.0% | 5 | 1 | 0 |
| `sparse_or_minimal_page` | 5 | 8.3% | 3 | 0 | 2 |
| `model_error_embedded_visual` | 3 | 5.0% | 2 | 0 | 1 |
| `label_noise_both_wrong` | 1 | 1.7% | 1 | 0 | 0 |
| **Total** | **60** | **100.0%** | **33** | **19** | **8** |

- **Secondary flag — rotated 90° scans:** `7/60` (`11.7%`), including `5/33` `AUTO` errors (spans categories above; `#08, #15, #20, #24, #27, #35, #45`).

## Top 15 Confusion Pairs Across ALL `616` `val` Mistakes

| True -> Predicted | Count |
|---|---:|
| scientific report -> presentation | 27 |
| invoice -> form | 25 |
| questionnaire -> form | 17 |
| letter -> memo | 15 |
| specification -> form | 14 |
| budget -> form | 13 |
| news article -> scientific publication | 13 |
| scientific report -> budget | 13 |
| memo -> letter | 12 |
| questionnaire -> memo | 11 |
| budget -> presentation | 10 |
| budget -> invoice | 10 |
| letter -> presentation | 10 |
| specification -> budget | 10 |
| news article -> presentation | 9 |

## Top Confusion Pairs Within the 60 Inspected High-Confidence Mistakes

| True -> Predicted | Count |
|---|---:|
| news article -> scientific publication | 6 |
| budget -> invoice | 5 |
| invoice -> form | 4 |
| letter -> handwritten | 3 |
| questionnaire -> advertisement | 2 |
| scientific report -> form | 2 |
| presentation -> file folder | 2 |
| letter -> file folder | 2 |
| budget -> handwritten | 2 |
| specification -> scientific publication | 2 |
| presentation -> handwritten | 1 |
| invoice -> handwritten | 1 |
| form -> file folder | 1 |
| handwritten -> file folder | 1 |
| handwritten -> form | 1 |

## Key Takeaways (No Settings Changed)

1. **RVL-CDIP label noise dominates confident 'errors':** `21/60` (`35.0%`) appear mislabeled where the model matches the visual document (e.g., medical journal papers labeled `news article`, numbered invoices labeled `budget`/`form`, an email header printout labeled `letter`, and a full-page ad labeled `news article`). One additional case (`#32`) had both wrong label and wrong prediction. This is consistent with Larson et al.'s 8.1% dataset label noise estimate.
2. **Ambiguous / hybrid documents:** `13/60` legitimately belong to two classes (handwritten memos/letters/budgets/lab notes, ad+survey mailer, structured request forms, MSDS).
3. **True layout/visual model errors:** `14/60` (`model_error_layout_confusion` + `model_error_embedded_visual`), including 90°-rotated layouts, numeric tables predicted as `budget`, and a questionnaire with embedded cigarette ads predicted as `advertisement`.
4. **Blank / degraded / minimal scans:** `11/60` (`6` blank/dark/smudged + `5` sparse dividers/slips) — relevant to Phase 3's image-quality gate (separate from confidence).
5. **Impact of `always_review_predicted_classes: [form, invoice, budget]`:** Caught `15/48` `conf >= 0.84` mistakes (and `171/616` total `val` mistakes), raising `val` auto-accuracy from `0.9505` (`48` wrong / `970`) to `0.9613` (`33` wrong / `853`).

## Inspected Item Log (60 Items, Text-Only, No Personal Data)

| # | Route | Conf | True -> Predicted | Category | Rot 90° | Visual Note |
|---:|---|---:|---|---|---:|---|
| 01 | `AUTO` | 0.995 | letter -> handwritten | `label_noise_model_right` | no | Handwritten note/address card labeled letter |
| 02 | `AUTO` | 0.993 | presentation -> handwritten | `label_noise_model_right` | no | Handwritten page with margin note labeled presentation |
| 03 | `AUTO` | 0.992 | news article -> scientific publication | `label_noise_model_right` | no | Medical journal paper (BMJ style) labeled news article |
| 04 | `AUTO` | 0.992 | news article -> scientific publication | `label_noise_model_right` | no | Multi-column academic review article labeled news article |
| 05 | `AUTO` | 0.988 | questionnaire -> advertisement | `ambiguous_hybrid` | no | Promotional mailer combining ad headline and reply survey card |
| 06 | `AUTO` | 0.983 | questionnaire -> advertisement | `model_error_embedded_visual` | no | Questionnaire containing embedded ad visuals predicted as advertisement |
| 07 | `AUTO` | 0.979 | news article -> scientific publication | `label_noise_model_right` | no | Academic paper with abstract/affiliations labeled news article |
| 08 | `REV:always_review_class` | 0.979 | invoice -> form | `label_noise_model_right` | yes | Rotated purchase request grid form labeled invoice |
| 09 | `REV:always_review_class` | 0.975 | budget -> invoice | `label_noise_model_right` | no | Numbered invoice ('INVOICE NO.') labeled budget |
| 10 | `AUTO` | 0.974 | invoice -> handwritten | `sparse_or_minimal_page` | no | Sparse handwritten slip on mostly blank page labeled invoice |
| 11 | `AUTO` | 0.972 | form -> file folder | `blank_or_degraded_scan` | no | Blank three-hole-punched page labeled form |
| 12 | `AUTO` | 0.962 | handwritten -> file folder | `blank_or_degraded_scan` | no | Heavily smudged near-blank scan labeled handwritten |
| 13 | `REV:always_review_class` | 0.962 | handwritten -> form | `ambiguous_hybrid` | no | Printed lab form filled by hand (handwritten + form) |
| 14 | `REV:always_review_class` | 0.961 | budget -> invoice | `label_noise_model_right` | no | Credit invoice/memo ('CREDIT TOTAL') labeled budget |
| 15 | `AUTO` | 0.960 | email -> presentation | `label_noise_model_right` | yes | Rotated minimalist cover slide labeled email |
| 16 | `REV:always_review_class` | 0.949 | scientific report -> form | `ambiguous_hybrid` | no | Structured evaluation template (form-like scientific report) |
| 17 | `REV:always_review_class` | 0.949 | budget -> invoice | `label_noise_model_right` | no | Numbered invoice ('TOTAL REMITTANCE') labeled budget |
| 18 | `AUTO` | 0.944 | news article -> scientific publication | `label_noise_model_right` | no | Two-column journal article with abstract/table labeled news article |
| 19 | `REV:always_review_class` | 0.943 | scientific report -> form | `model_error_layout_confusion` | no | Scientific report cover sheet with checkboxes predicted as form |
| 20 | `AUTO` | 0.943 | presentation -> file folder | `sparse_or_minimal_page` | yes | Rotated two-line meeting divider page predicted as file folder |
| 21 | `AUTO` | 0.929 | letter -> file folder | `blank_or_degraded_scan` | no | Extremely dark illegible scan labeled letter |
| 22 | `AUTO` | 0.929 | form -> handwritten | `ambiguous_hybrid` | no | Coupon/reply card containing handwritten note (form + handwritten) |
| 23 | `AUTO` | 0.928 | budget -> handwritten | `ambiguous_hybrid` | no | Handwritten budget arithmetic sheet (budget + handwritten) |
| 24 | `AUTO` | 0.924 | presentation -> file folder | `sparse_or_minimal_page` | yes | Rotated near-blank two-word divider page labeled presentation |
| 25 | `REV:always_review_class` | 0.922 | questionnaire -> budget | `label_noise_model_right` | no | Dense numeric state table labeled questionnaire |
| 26 | `AUTO` | 0.917 | letter -> file folder | `blank_or_degraded_scan` | no | Severely faded near-blank scan with dark bar labeled letter |
| 27 | `REV:always_review_class` | 0.914 | scientific report -> budget | `model_error_layout_confusion` | yes | Rotated numeric data evaluation table predicted as budget |
| 28 | `AUTO` | 0.912 | scientific report -> handwritten | `ambiguous_hybrid` | no | Handwritten scientific lab data sheet (scientific report + handwritten) |
| 29 | `AUTO` | 0.911 | resume -> scientific publication | `label_noise_model_right` | no | Periodical/directory biography page (Vol./No.) labeled resume |
| 30 | `AUTO` | 0.910 | news article -> scientific publication | `label_noise_model_right` | no | Medical journal commentary page labeled news article |
| 31 | `REV:always_review_class` | 0.909 | form -> invoice | `label_noise_model_right` | no | Numbered invoice ('Invoice No.') labeled form |
| 32 | `AUTO` | 0.909 | questionnaire -> email | `label_noise_both_wrong` | no | Typed strategy bullet page labeled questionnaire, predicted email |
| 33 | `REV:always_review_class` | 0.904 | budget -> invoice | `blank_or_degraded_scan` | no | Dark clipped check/voucher scan on black backing labeled budget |
| 34 | `AUTO` | 0.901 | memo -> handwritten | `ambiguous_hybrid` | no | Handwritten memo (memo + handwritten) |
| 35 | `AUTO` | 0.895 | news article -> presentation | `model_error_layout_confusion` | yes | Rotated newspaper front page with bold banner predicted as presentation |
| 36 | `REV:always_review_class` | 0.893 | specification -> budget | `model_error_layout_confusion` | no | Computer-printout numeric analysis table predicted as budget |
| 37 | `AUTO` | 0.890 | news article -> scientific publication | `label_noise_model_right` | no | Academic epidemiology journal paper labeled news article |
| 38 | `REV:always_review_class` | 0.885 | memo -> form | `ambiguous_hybrid` | no | Structured product request memo form (memo + form) |
| 39 | `REV:always_review_class` | 0.879 | invoice -> form | `label_noise_model_right` | no | Boxed authorization request approval form labeled invoice |
| 40 | `AUTO` | 0.876 | memo -> file folder | `blank_or_degraded_scan` | no | Blank page with edge file stamp labeled memo |
| 41 | `AUTO` | 0.876 | letter -> handwritten | `ambiguous_hybrid` | no | Handwritten fax/letter note (letter + handwritten) |
| 42 | `AUTO` | 0.864 | letter -> email | `label_noise_model_right` | no | Email printout (From/Sent/To/Subject headers) labeled letter |
| 43 | `AUTO` | 0.857 | scientific publication -> advertisement | `model_error_embedded_visual` | no | Graphic journal cover predicted as advertisement |
| 44 | `AUTO` | 0.852 | news article -> advertisement | `label_noise_model_right` | no | Full-page newspaper product ad labeled news article |
| 45 | `AUTO` | 0.849 | budget -> news article | `model_error_layout_confusion` | yes | Rotated multi-column printout predicted as news article |
| 46 | `AUTO` | 0.849 | specification -> scientific publication | `model_error_layout_confusion` | no | Dense 3-column regulatory text predicted as scientific publication |
| 47 | `REV:always_review_class` | 0.847 | invoice -> form | `label_noise_model_right` | no | Job order request form labeled invoice |
| 48 | `AUTO` | 0.842 | handwritten -> letter | `ambiguous_hybrid` | no | Printed letterhead letter with handwritten reply appended |
| 49 | `REV:low_confidence` | 0.839 | invoice -> scientific report | `sparse_or_minimal_page` | no | Sparse funding slip with mostly whitespace labeled invoice |
| 50 | `REV:low_confidence` | 0.837 | budget -> handwritten | `ambiguous_hybrid` | no | Handwritten budget table/notes (budget + handwritten) |
| 51 | `REV:low_confidence` | 0.836 | advertisement -> news article | `model_error_embedded_visual` | no | Illustrated ad/poster graphic predicted as news article |
| 52 | `REV:low_confidence` | 0.831 | letter -> handwritten | `ambiguous_hybrid` | no | Handwritten personal letter (letter + handwritten) |
| 53 | `REV:always_review_class` | 0.830 | questionnaire -> form | `model_error_layout_confusion` | no | Hand-filled numbered questionnaire predicted as form |
| 54 | `REV:always_review_class` | 0.825 | budget -> invoice | `label_noise_model_right` | no | Invoice for convention booth/payment labeled budget |
| 55 | `REV:low_confidence` | 0.824 | resume -> presentation | `model_error_layout_confusion` | no | Executive biography page predicted as presentation |
| 56 | `REV:low_confidence` | 0.823 | specification -> scientific publication | `model_error_layout_confusion` | no | Patent specification (2-column + diagram) predicted as scientific publication |
| 57 | `REV:always_review_class` | 0.821 | invoice -> form | `model_error_layout_confusion` | no | Clean bilingual invoice predicted as form |
| 58 | `REV:low_confidence` | 0.813 | specification -> file folder | `sparse_or_minimal_page` | no | Near-blank single-line divider page labeled specification |
| 59 | `REV:always_review_class` | 0.812 | specification -> form | `ambiguous_hybrid` | no | Material Safety Data Sheet boxed grid (spec + form) |
| 60 | `REV:low_confidence` | 0.811 | advertisement -> scientific publication | `model_error_layout_confusion` | no | Framed multi-column pamphlet/editorial predicted as scientific publication |
