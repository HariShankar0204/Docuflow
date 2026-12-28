# DocuFlow

Document classification, receipt field extraction, human review queue, and MLOps pipeline built on public datasets (learning project — not a certified banking system).

## Current Status
**Phase 1 in progress:** repo scaffolded, reproducible data-audit / split / baseline pipeline implemented and tested on synthetic data. Real RVL-CDIP subset (1,200/class oversample, capped to 1,000/class after cleaning) is downloaded on Colab via [`scripts/colab_download_rvl_cdip.py`](scripts/colab_download_rvl_cdip.py). No real model metrics are reported yet.

## Storage & Reproducibility (Phases 1-3)
DagsHub registration is closed, so Phases 1-3 use local storage (a hosted option for DVC remote and MLflow will be proposed again before Phase 4):
- **DVC default remote:** `/mnt/d/docuflow-dvc-store`, set in gitignored `.dvc/config.local` (not `.dvc/config`).
- **MLflow tracking:** `sqlite:///mlflow.db` in the repo root (gitignored).
- **Saved reports:** metrics and non-image plots will be saved in `reports/` for this README instead of linking to a local or private MLflow server.
- **CI:** GitHub Actions does not need data or an MLflow server yet (lint, format, image guard, and unit tests on synthetic data only).
- **Fresh clone note:** "fresh clone" reproduction (`dvc repro`) is tested on my laptop only for now.

## Privacy, Licences & Limits
- No dataset images or personal data are committed to Git or shown in this README.
- See [`docs/DATA_QUALITY_LOG.md`](docs/DATA_QUALITY_LOG.md) for dataset licences, links, and known limitations (including Larson et al. 2023 findings: estimated 8.1% label noise and at least 32% of RVL-CDIP test samples sharing a duplicate or template with train).
- Classification (`/classify`) and receipt extraction (`/extract`) are separate tasks; RVL-CDIP has no receipt class.

## Quick Start (WSL Ubuntu)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
pip install -e . --no-deps
cp .env.example .env
dvc remote add --local -d localstore /mnt/d/docuflow-dvc-store
make lint
make test
```
