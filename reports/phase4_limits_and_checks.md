# Phase 4 — Final Limits, Stress Tests, Warmup & Tesseract Check (`kind`)

- **Final locked settings:**
  - `docuflow-api`: `requests: {cpu: 500m, memory: 1280Mi}`, `limits: {cpu: "2", memory: 2Gi}`, `OMP_NUM_THREADS=2`, `TF_NUM_INTRAOP_THREADS=2`, `TF_NUM_INTEROP_THREADS=2` (explicitly wired via `tf.config.threading` in `KerasClassifier.load()` — TF `2.22.1` ignored the env vars alone).
  - `docuflow-postgres`: `requests: {cpu: 100m, memory: 128Mi}`, `limits: {cpu: 500m, memory: 512Mi}`.
  - `configs/gate.yaml`: `max_cpu_p95_latency_ms: 250.0`.
- **Phase 3b status:** closed (`FAIL_KEEP_RULES`, no follow-up run); app ships Phase 3 Tesseract rules.

## Check 1 & 5 — Latency and Memory (Before vs After Explicit TF/OMP Threads = 2)

| Run | `/classify` p50 | `/classify` p95 | `/classify` First | `/extract` p95 | `4×40MP` Peak (`cgroup_peak`) | Restarts / OOM |
|---|---:|---:|---:|---:|---:|---|
| Unlimited CPU, pre-warmup (`phase4_k8s_measurements.json`) | 117.1 ms | 135.2 ms | 2,923.5 ms | 751.4 ms | — | 0 / 0 |
| `cpu: "2"`, `1536Mi`, env vars ignored (`intra=0`) | 276.7 ms | 376.5 ms | 187.1 ms | 1,347.7 ms | 1,514.4 MB / 1,536 MiB (98.6%) | 0 / 0 |
| **`cpu: "2"`, `1280Mi`/`2Gi`, wired `OMP=2, INTRA=2, INTER=2`** | **162.2 ms** | **198.2 ms** | **205.8 ms** | **1,187.4 ms** | **1,411.1 MB / 2,048 MiB (68.9%)** | **0 / 0** |

- Explicit thread pinning cut `/classify` `p95` from `376.5 ms` → **`198.2 ms`** (now **`51.8 ms` below `250.0 ms`** without adding CPU) and cut `4×40MP` `cgroup_peak` from `1,514.4 MB` → **`1,411.1 MB`** (`636.9 MiB` headroom under `2Gi`).
- Startup warmup eliminated the `2,923.5 ms` first-request TF trace spike.

## Check 2 — 4 Concurrent Max-Size (`5000×8000` = `40 MP`, `0.206 MB`) Synthetic PNGs

- `/classify` (`4×` concurrent): `[200, 200, 200, 200]`, `p50 = 2,674.3 ms`, `p95 = 3,831.3 ms`, `max = 3,961.6 ms`, `cgroup_peak = 1,411.1 MB`, `pid1_rss = 1,304.7 MB`, **0 restarts, 0 `OOMKilled`**.
- `/extract` (`4×` concurrent): `[200, 200, 200, 200]`, `p50 = 2,598.4 ms`, `p95 = 3,953.6 ms`, `max = 4,105.3 ms`, `cgroup_peak = 1,411.1 MB`, `pid1_rss = 1,230.9 MB`, **0 restarts, 0 `OOMKilled`**.

## Check 3 — Rolling Restart With Real `/classify` and `/extract` Requests

- `kubectl rollout restart deployment/docuflow-api` (`maxSurge: 1, maxUnavailable: 0`, in-cluster Service probe alternating real multipart PNG uploads): **`28.1 s`**, **`cls_ok = 41, cls_fail = 0`**, **`ext_ok = 40, ext_fail = 0`**.

## Check 4 — Golden Gate Boundary Test (`tests/unit/test_golden_gate.py`)

- `form` drops **`-0.0517`** (just over 5 pts) with higher macro-F1 → **FAIL**.
- `form` drops **`-0.0383`** (under 5 pts) with higher macro-F1 → **PASS**.

## Check 6 — Tesseract `5.3.4` (Laptop) vs `5.5.0` (Pod) on 100 `sroie_train` Receipts

- Receipts with any value difference: **`9/100`** (`company: 9`, `address: 2`, `date: 0`, `total: 0`; `found` flag differed on `company: 1`, `address: 1`).
- Normalized accuracy delta (pod `5.5.0` minus laptop `5.3.4`): `company` **`+4.0 pts`** (`47.0%` vs `43.0%`), `date` `0.0 pts` (`83.0%`), `address` `0.0 pts` (`14.0%`), `total` `0.0 pts` (`63.64%`), all-4-norm `2/100` vs `2/100` (`0.0 pts`).
- **Root-cause audit for `2/100` vs `dev` `13.6%` (no bug):**
  - Re-scoring the Phase 3 cached `sroie_train_ocr.json` on the same first 100 sorted files (`000000..000099`) reproduces **`43.0%, 83.0%, 14.0%, 63.6%, all4_norm = 2/100 (2.0%)`** identically.
  - Consecutive 100-file blocks vary sharply due to merchant-chain clustering: `[000..099]: address=14/100, all4=2/100` (top company has 13 receipts with `0/13` address match; top 3 companies have `1/21` address match); `[100..199]: 43/100, 21/100`; `[200..299]: 21/100, 12/100`; `[300..399]: 37/100, 9/100`; `[400..499]: 34/100, 14/100`; `[500..599]: 26/100, 14/100`; full `626`: `76/626 = 12.1%` (`16.5%` of all-4-found); `dev` (`125`): `17/125 = 13.6%`.
  - `app.py` `/extract` runs the exact same grayscale PIL decode → `run_ocr(psm=6, max_side=2400)` → `extract_receipt_fields` path as `eval_sroie.py` and Check 6.

## Known Limits

- No cloud upload of data or models; MLflow stays local (`sqlite:///mlflow.db`).
- No GHCR push; CI builds the Docker image without a model (`INCLUDE_MODEL=false`).
- No image vulnerability scanning (skipped in Phase 4).
- Golden-gate CI verifies hashes/IDs and recomputes F1 from `golden.csv`, **trusting the local scoring run**.
- `docuflow-db-secret` uses local-only demo credentials.
- `docuflow-api:m1` is `2.94 GB` (due to `matplotlib`/`scipy`/`scikit-learn` top-level imports in `calibrate.py` alongside `tensorflow-cpu`).
