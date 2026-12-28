# DocuFlow

Document classification, receipt field extraction, human review queue, and MLOps pipeline built on public datasets (learning project — not a certified banking system).

## Current Status
**Phase 1 in progress:** repo scaffolded, reproducible data-audit / split / baseline pipeline implemented and tested on synthetic data. Real RVL-CDIP subset (1,000 images/class) is downloaded on Colab via [`scripts/colab_download_rvl_cdip.py`](scripts/colab_download_rvl_cdip.py). No real model metrics are reported yet.

## Privacy, Licences & Limits
- No dataset images or personal data are committed to Git or shown in this README.
- See [`docs/DATA_QUALITY_LOG.md`](docs/DATA_QUALITY_LOG.md) for dataset licences, links, and known limitations (including Larson et al. 2023 findings: estimated 8.1% label noise and at least 32% of RVL-CDIP test samples sharing a duplicate or template with train).
- Classification (`/classify`) and receipt extraction (`/extract`) are separate tasks; RVL-CDIP has no receipt class.
- Saved reports in `reports/` will be used here because the DagsHub/MLflow server is private.

## Quick Start (WSL Ubuntu)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
pip install -e . --no-deps
make lint
make test
```
