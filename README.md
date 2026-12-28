# DocuFlow

Document classification, receipt field extraction, human review queue, and MLOps pipeline built on public datasets (learning project — not a certified banking system).

## Current Status
**Phase 1 complete:** reproducible DVC pipeline (`audit_data` -> `split_data` -> `check_data` -> `train_baseline`), audited & group-aware splits (`16,000` images), frozen 800-image golden set, classical baseline logged to local MLflow (`sqlite:///mlflow.db`), and CI green on GitHub Actions. Next: Phase 2 (CNN from scratch, transfer learning, calibration, SROIE, and out-of-scope test set).

## Phase 1 Baseline Results (Saved Report — Validation Split Only)
Source: [`reports/baseline_val_report.md`](reports/baseline_val_report.md) · [`reports/baseline_val_metrics.json`](reports/baseline_val_metrics.json) · [Confusion matrix chart](reports/figures/baseline_val_confusion_matrix.png) *(no dataset images)*

| Model | Eval Split | Train / Val | Macro-F1 | Accuracy | Notes |
|---|---|---:|---:|---:|---|
| `LogisticRegression` (32×32 grayscale, `alpha=1.0`, `lbfgs`) | `val` only | 10,640 / 2,288 | **0.3570** | **0.3654** | `lbfgs` hit `max_iter=1000` (`ConvergenceWarning`); `test` and `golden` untouched |

Strongest classes (val F1): `email` (`0.6930`), `resume` (`0.6431`), `handwritten` (`0.5563`).
Weakest classes (val F1): `questionnaire` (`0.1633`), `file folder` (`0.1674`), `presentation` (`0.1805`).

*(Metrics are traceable to local MLflow run `8cd57d088b9a4a75a73c92ee5698b1fe` in gitignored `sqlite:///mlflow.db`; saved reports in `reports/` are used here instead of local/private MLflow links.)*

## Storage & Reproducibility (Phases 1-3)
DagsHub registration is closed, so Phases 1-3 use local storage (a hosted option for DVC remote and MLflow will be proposed again before Phase 4):
- **DVC default remote:** `/mnt/d/docuflow-dvc-store`, set in gitignored `.dvc/config.local` (not `.dvc/config`).
- **MLflow tracking:** `sqlite:///mlflow.db` in the repo root (gitignored).
- **CI:** GitHub Actions does not need data or an MLflow server yet (lint, format, image guard, and unit tests on synthetic data only).
- **Fresh clone note:** "fresh clone" reproduction (`dvc repro`) is tested on my laptop only for now.

## Data, Privacy, Licences & Limits
- No dataset images or personal data are committed to Git or shown in this README.
- See [`docs/DATA_QUALITY_LOG.md`](docs/DATA_QUALITY_LOG.md) for dataset licences, links, duplicate audit, golden review log, and known limits:
  - RVL-CDIP has estimated **8.1% label noise** and at least **32% of test samples** sharing a duplicate or template with train (Larson et al., 2023, arXiv:2306.12550).
  - Our `interior_ncc >= 0.65` check is shift-sensitive (4 of 20 sampled rejected pairs looked like missed shared templates).
  - Confirmed groups larger than 3 are routed to `train` only, so `val`, `test`, and `golden` under-represent repeated templates.
  - Classification (`/classify`) and receipt extraction (`/extract`) are separate tasks; RVL-CDIP has no receipt class.
- Frozen golden set (`data/manifests/golden_lock.json`): `800` images (`50`/class), SHA-256 `4895a5fac8a50096bc92b6933db6d4cfe4f2a386c0a5a67d5733784a618a1ba8`, frozen `2026-12-28`.

## Quick Start (WSL Ubuntu)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
pip install -e . --no-deps
cp .env.example .env
dvc remote add --local -d localstore /mnt/d/docuflow-dvc-store
dvc pull
dvc pull data/raw/rvl_cdip.dvc
dvc repro
# To re-run only the baseline without touching the frozen golden set:
# dvc repro --single-item --force train_baseline
make lint
make test
```
