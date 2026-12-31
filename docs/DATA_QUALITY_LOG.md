# Data Quality Log & Locked Decisions

This file tracks dataset provenance, known benchmark limitations, duplicate audits,
and golden-set review decisions. **No dataset images, original filenames containing
personal identifiers, or personal text are recorded here.**

## 1. Known Dataset Limitations

### RVL-CDIP
- **Source & lineage:** Subset of IIT-CDIP Test Collection 1.0, drawn from the
  Legacy Tobacco Document Library (now hosted by the UCSF Industry Documents Library).
- **Licence / terms:** No standard open-source licence. Original creators may still hold
  copyright; reproduction is subject to U.S. copyright law / fair use for research and
  education. Used strictly for non-commercial learning.
  - [RVL-CDIP project page](https://adamharley.com/rvl-cdip/)
  - [UCSF Industry Documents Library](https://www.industrydocuments.ucsf.edu/about/idl/)
- **Published quality issues (major limit):**
  - Larson, Lim, and Leach (2023), [*On Evaluation of Document Classification using RVL-CDIP*](https://arxiv.org/abs/2306.12550),
    estimate **8.1% label noise** across RVL-CDIP and report that **at least 32% of test
    samples have a duplicate or shared template in the training set**.
  - Published audits also report personal data (PII) inside historical scans.
  - Consequence: metrics on RVL-CDIP can be optimistic unless duplicates/templates are
    checked across splits, and real-world bank scans will behave differently.
- **No receipt class:** RVL-CDIP covers 16 document classes and has no `receipt` class.
  Classification (`/classify`) and receipt extraction (`/extract`) are separate tasks.

### SROIE (deferred to Phase 2)
- Used only for receipt OCR/extraction (and evaluated as out-of-scope inputs for `/classify`).
- Mixed licence terms across hosts (official CVC portal minimal text; OpenDataLab lists
  non-commercial research only; community mirrors list CC-BY-4.0/2.0 on redistributed metadata).
  - [ICDAR 2019 SROIE portal](https://rrc.cvc.uab.es/?ch=13)
  - [Downloads](https://rrc.cvc.uab.es/?ch=13&com=downloads)

### FUNSD (optional stretch only, not in core phases)
- Non-commercial, research, and educational use only; 18+ requirement; underlying images
  from RVL-CDIP; provided "as is".
  - [FUNSD project page](https://guillaumejaume.github.io/FUNSD/)

## 2. Locked Design Decisions (from Phase 1 approval)
- Repo lives in WSL Ubuntu at `~/projects/docuflow`; GitHub repo is public (code only).
- DagsHub registration is closed, so Phases 1-3 use local storage: DVC default remote at
  `/mnt/d/docuflow-dvc-store` (in gitignored `.dvc/config.local`, not `.dvc/config`) and
  MLflow at `sqlite:///mlflow.db` (gitignored). A hosted option will be proposed before
  Phase 4. README cites saved reports in `reports/` and notes "fresh clone" is tested on
  this laptop only for now.
- RVL-CDIP subset: 1,000 images/class (16,000 total), downloaded and subset on Colab
  after checking free disk space.
- Deduplication with `imagehash` runs in audit mode first; sample matches are reviewed
  by hand before adding IDs to `data/manifests/approved_exclusions.csv`.
- Golden set (>= 50/class = 800, separate from train/val/test): clearly wrong labels are
  corrected; unclear or PII-containing images are replaced. Every change is logged below.
- Phase 1 baseline (32x32 grayscale + `LogisticRegression`) is scored on `val` only.
- No dataset images in Git or README. `dvc.yaml` sits at the repo root.
- SROIE and the out-of-scope test set are added in Phase 2.
- Later phases: only `/classify` writes to the Postgres review queue; no login on review
  endpoints (local demo limit); validate labels and reject second review; latency gate set
  after measurement; MLflow aliases (`champion`/`candidate`), one model version per Docker
  image, shadow mode via replay of a fixed held-out set.

## 3. Subset Download Summary
| Date | Source | Revision / Split | Sampled/Class | Post-Clean Cap/Class | Corrupt Dropped | HF Licence |
|---|---|---|---|---|---|---|
| _pending Colab run_ | `chainyo/rvl-cdip` | `66f430a1252ea1732413a80a56a1b6e8bc74264e` / `train` | 1200 | 1000 | _pending_ | `other` (UCSF IDL archival terms) |

## 4. Exact & Near-Duplicate Audit Log
- **Exact SHA-256 audit (19,200 images, 0 corrupt):** 90 pairs (28 unique images across 6 groups):
  - 18 `"IMAGE NOT AVAILABLE ONLINE"` placeholders (2 SHA-256 groups of 12 and 6) — **excluded** (`approved_exclusions.csv`).
  - 4 conflicting-label copies of one internal document (`invoice`/`presentation`/`questionnaire`/`specification`) — **excluded**.
  - 3 same-class `scientific publication` exact-duplicate pairs — **1 extra copy removed per pair (3 excluded, 3 kept)**.
  - Total approved exact exclusions: **26 rows** (25 exact-SHA rows + `advertisement__000251`).
- **Placeholder near-copy scan:**
  - `pHash <= 14` against the 2 exact placeholder hashes found **1 additional placeholder** (`advertisement__000251`, shorter `"IMAGE NOT AVAILABLE"` text without `"ONLINE"`) — **approved and excluded** (the other `pHash <= 14` hit `form__000925` is a real document).
  - Checking `pHash <= 12` around `advertisement__000251` returned 6 real documents (0 additional placeholders).
- **Near-duplicate confirmation method, threshold & routing rule:**
  - Candidates: `pHash` (8x8, 64-bit) with Hamming distance `<= 6` -> **13,584 pairs** remaining after exact exclusions (raw `pHash` produced many false matches on white-margin emails and black scanner borders).
  - Second check (`interior_ncc`): two-pass crop stripping outer white margins (`< 230`) and dark scanner borders/Bates bars (up to 15% per side while dark fraction `> 0.35` or mean `< 165`), then trimming an inner rim (8% top/left/right, 12% bottom), resizing to `64x64`, and computing zero-mean normalized cross-correlation (NCC).
  - Threshold: **approved `interior_ncc >= 0.65`** (config-driven in `configs/data.yaml`).
  - Result (after 25 exact exclusions): **1,390 confirmed pairs** (45 cross-class), **219 multi-image groups** covering **777 images**; top 10 group sizes `[73, 56, 35, 33, 31, 24, 13, 10, 8, 5]`.
  - Earlier single-pass crop without rim removal produced a false 139-image group (970 cross-class pairs at `T=0.80`) driven by black scanner frames + bottom Bates bars; the two-pass trim + inner rim cut that to 45 cross-class pairs at `T=0.65`.
  - **Holdout protection rule:** confirmed groups with **`size > 3`** are routed to **`train` only** (never `golden`, `val`, or `test`), enforced in both `split.py` and `checks.py` (`max_holdout_group_size: 3`).
- **Known limits of this method (explicit):**
  - **Holdout representation limit:** because confirmed groups larger than 3 are routed to **`train` only**, **`val`, `test`, and `golden` under-represent repeated templates** (they reflect more unique/singleton layouts than a stream with heavy template repetition).
  - **Manual sample audit:** in 20 randomly sampled rejected pairs (`interior_ncc < 0.65`, `seed=42`), **4 of 20 looked like missed shared templates** shifted slightly by a few pixels (`specification__000366` vs `000471` at `0.360`, `specification__000765` vs `001149` at `-0.001`, `specification__000552` vs `000622` at `0.034`, and `budget__000098` vs `000877` at `0.532`).
  - Pixel NCC is **shift-sensitive**; `pHash <= 6` misses rotated, heavily cropped, or degraded shared templates.
  - Sparse white `email` headers can still cluster together (`Group #1: size=73`, reviewed manually).
  - **Bottom line:** group-aware splitting reduces template leakage substantially compared to random splitting, **but will still miss some shared templates**.

| Date | Stage | Method | Threshold | Pairs | Groups | Images in Groups | Status |
|---|---|---|---|---:|---:|---:|---|
| 2026-12-28 | Exact audit + placeholder | SHA-256 + `pHash <= 14` | exact + visual | 90 | 6 (+1) | 29 | 26 rows excluded |
| 2026-12-28 | Near-dup confirm | pHash `<=6` + 2-pass interior NCC | `>= 0.65` | 1,390 | 219 | 777 | Approved; groups `>3` -> `train` only |

## 5. Golden-Set Manual Review Log
Record only `sample_id`, action (`corrected` or `replaced`), old/new label, and brief
non-PII reason (never copy personal names, addresses, numbers, or images).

**Review scope performed:** thumbnail sheets (all 16 classes, 50 images/class), plus full-size checks confirmed only for the replacement resumes (not all 50 golden resumes).

| Date | Sample ID | Action | Original Label | Final Label | Reason |
|---|---|---|---|---|---|
| 2026-12-28 | `resume__000963` | `replace` | `resume` | excluded (replaced) | political directory page, not a resume |
| 2026-12-28 | `resume__000943` | `replace` | `resume` | excluded (replaced) | job description, not a resume |
| 2026-12-28 | `form__000285` | `replace` | `form` | excluded (replaced) | unclear between form and letter |
| 2026-12-28 | `form__001065` | `replace` | `form` | excluded (replaced) | nearly blank measurement slip |
| 2026-12-28 | `form__001019` | `replace` | `form` | excluded (replaced) | unclear between form, memo and handwritten |
| 2026-12-28 | `resume__000254` | `replace` | `resume` | excluded (replaced) | contains government ID number (PII) — number not recorded |
| 2026-12-28 | `resume__001195` | `replace` | `resume` | excluded (replaced) | contains government ID number (PII) — number not recorded |

Replacement IDs kept in final frozen golden set: `form__000388`, `form__000463`, `form__000710`, `resume__001151`, `resume__001194` (new replacement `resume__001194` checked at full size; no government ID number; no personal details transcribed).

### Golden Freeze History & One-Time PII Unfreeze
- **No model had been scored on `golden`** when `golden` was unfrozen to remove PII.
- Initial freeze (`2026-12-28T12:16:05Z`): `golden_csv_sha256` = `4895a5fac8a50096bc92b6933db6d4cfe4f2a386c0a5a67d5733784a618a1ba8`.
- Unfrozen once for `resume__000254` -> drew `resume__001195` (intermediate `golden_csv_sha256` = `33395076a74ac76cd1ff6aed4516d9d20bbe6a6f141af55a93372b8b68e3c94b`), which also showed a government ID number on full-size inspection and was excluded before finalizing.
- Final re-freeze (`2026-12-28T13:07:41Z`, `data/manifests/golden_lock.json`, `800` samples, `50`/class): **`golden_csv_sha256` = `c11f3e6eeca0d40b7f1e3063613d39c348da3784dfc6ffad6b80c0ff81a08093`**.
- **Note on raw archive:** `resume__000254` and `resume__001195` are excluded from **all** splits via `golden_review_decisions.csv` (never used in train/val/test/golden); the raw DVC archive stays unchanged.

### Privacy Limitations
- **`train`, `val`, and `test` were not screened for personal data and may contain ID numbers.**
- **Never show dataset images in the README, demo, Docker image, or a public store.**

### Phase 1 Baseline (Val Only — Updated After Train Split Changed)
- `train=10,640` (`sha256`: `d84cf512fbeab28ab361e1568174a01dd5000f1e678dc7d0b92dd129b8a274f3`), `val=2,288` (`sha256`: `f094846e90e0668aba7ed1921a89605257ad17c2a0481fceaab8fe66130832dd`).
- `macro_f1=0.3577`, `accuracy=0.3663`, MLflow run `1fccda9c77314343b6321410943f7128` (`sqlite:///mlflow.db`).
- Note: `lbfgs` raised `ConvergenceWarning` after `max_iter=1000`. Prior pre-PII-fix run was `8cd57d088b9a4a75a73c92ee5698b1fe` (`macro_f1=0.3570`, `accuracy=0.3654`).
