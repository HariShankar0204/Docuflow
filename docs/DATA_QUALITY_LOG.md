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
| Date | Method | Threshold | Candidate Pairs | Reviewed Contact Sheet | Approved Exclusions | Reason |
|---|---|---|---|---|---|---|
| _pending data_ | SHA-256 + pHash (8x8) | `<= 6` (initial) | _pending_ | local `reports/review/` | _pending_ | Review before removing (forms can match falsely) |

## 5. Golden-Set Manual Review Log
Record only `sample_id`, action (`corrected` or `replaced`), old/new label, and brief
non-PII reason (never copy personal names, addresses, numbers, or images).

| Date | Sample ID | Action | Original Label | Final Label | Reason |
|---|---|---|---|---|---|
| _pending review_ | — | — | — | — | — |
