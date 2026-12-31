# Phase 4 Final Hardening — Concurrency, Timeout, Threading & Pod-Split Verification

Machine-readable outputs:
- Passed final run (`max_concurrent_images=1`, `OMP_THREAD_LIMIT=1`, `timeout=30s`): [phase4_final_hardening.json](phase4_final_hardening.json)
- Superseded failed diagnostic run (`max_concurrent_images=2`, `OMP_THREAD_LIMIT` unset, `timeout=15s`): [phase4_concurrency_followup.json](phase4_concurrency_followup.json)

No dataset images, PII, or receipt text are included in this report. Stress tests use synthetic `5000×8000` (`40 MP`, mode `L`, `141` dense full-width text rows, `1,372,122` bytes / `1.31 MB`) PNGs generated in memory.

## 1. Root-Cause Diagnosis (Part A)

Before applying the fix, the `max_concurrent_images=2` run failed both the memory bar and `/extract` (`phase4_concurrency_followup.json`):
- `/classify` (`8×40MP` via `port-forward`): `[200×8]`, `cgroup_peak = 1,803.7 MiB / 2,048 MiB` (`88.07%` — above `80%`), `pid1_rss = 1,717.4 MiB`, `0` restarts.
- `/extract` (`8×40MP` via `port-forward`): `[500×8]`, `cgroup_peak = 1,923.5 MiB / 2,048 MiB` (`93.92%` — above `80%`), `pid1_rss = 2,036.3 MiB`, `0` restarts.
- `kubectl port-forward svc/docuflow-api` pins all TCP connections onto one pod, which skewed load onto a single replica during those tests.

Single-page diagnosis on pod `docuflow-api-78bd955cc5-9zjms` (`cpu: "2"`, `memory: 2Gi`, `nproc=2`, `OMP_NUM_THREADS=2`, `OMP_THREAD_LIMIT=unset`):
- One dense `40 MP` page sent to `/extract` alone returned HTTP **`500`** (`{"detail":"Internal server error."}`) after **`16,464.6 ms`**, raising `RuntimeError: Tesseract process timeout` at `pytesseract/pytesseract.py:152` inside `src/docuflow/ocr/tesseract_ocr.py`.
- Raw Tesseract `5.5.0` timing and live OS thread count inside the pod:
  - `[default_pod_env]`: `rc=0`, **`elapsed_s=15.62`**, **`max_os_threads=4`**, `ocr_lines=141` (Tesseract ignored `OMP_NUM_THREADS=2` and spawned `4` OS threads, exceeding the `15 s` timeout).
  - `[OMP_THREAD_LIMIT=1]`: `rc=0`, **`elapsed_s=10.48`**, **`max_os_threads=1`**, `ocr_lines=141` (33% faster; `0.48 s` above `10 s`, so the user approved raising the OCR timeout to `30 s` without testing 2 threads).

## 2. Fixes Applied (Part B)

- `configs/phase3.yaml`, `configs/phase4.yaml`, `mlops/k8s/configmap.yaml`: set `max_concurrent_images: 1` (`DOCUFLOW_MAX_CONCURRENT_IMAGES: "1"`), `OMP_THREAD_LIMIT: "1"`, keep `OMP_NUM_THREADS: "2"`, `TF_NUM_INTRAOP_THREADS: "2"`, `TF_NUM_INTEROP_THREADS: "2"`.
- `src/docuflow/ocr/tesseract_ocr.py`: raised `timeout_seconds` default from `15` to `30`.
- `src/docuflow/serving/app.py`:
  - Loop-safe `asyncio.Semaphore(max_concurrent_images)` (`default=1`) wrapping decode, quality stats, and inference/OCR in `run_in_threadpool`, closing `img` immediately in `finally:`.
  - Added HTTP **`504`** handling (`"OCR processing timed out."`) + metrics/JSON log event for `RuntimeError` timeout from Tesseract.
  - Added `pod_name` (`os.getenv("HOSTNAME", "unknown")`) to `/classify` and `/extract` JSON log events.
  - Attached a `StreamHandler` at `INFO` to `docuflow.serving` (keeping `propagate=True` so pytest `caplog` still captures records) so `uvicorn` emits the JSON request logs to container stdout.
- `src/docuflow/serving/predictor.py`: added `threading.Lock()` around `self._model.predict(...)`.
- `tests/unit/test_concurrency.py`: verifies `max_active == 1`, all `8` burst requests return `200`, `/health` stays `< 200 ms`, `pod_name` is logged, and OCR timeout returns HTTP `504`.

## 3. Pass Bars & Results (Part C — `all_passed: true`)

Settings inside the pod: `max_concurrent_images_per_pod=1`, `OMP_THREAD_LIMIT=1`, `OMP_NUM_THREADS=2`, `TF_NUM_INTRAOP_THREADS=2`, `TF_NUM_INTEROP_THREADS=2`, `ocr_timeout_seconds=30`, requests `500m`/`1280Mi`, limits `2`/`2Gi`, client timeout `240.0 s`. Memory pass bar: `cgroup_peak < 80%` of `2Gi` (`< 1,638.4 MiB`).

### 8 Concurrent Dense `40 MP` Pages

| Test | Status Codes | Restarts / OOM | `cgroup_peak` (of `2Gi`) | `pid1_rss` Peak | `p50` | `p95` | Longest Wait (`max`) | Probes Max (`/health` / `/ready`) |
|---|---|---|---:|---:|---:|---:|---:|---|
| Single pod (`jgxr8`) `/classify` | `8×200` | `0 / 0` | `1,446.6 MiB` (**`70.63%`**) | `1,535.0 MiB` | `4,236.3 ms` | `6,855.7 ms` | **`7,177.0 ms`** | `38.6 ms` / `14.1 ms` |
| Single pod (`jjl52`) `/extract` | `8×200` | `0 / 0` | `1,354.0 MiB` (**`66.11%`**) | `1,664.6 MiB` | `57,493.6 ms` | `100,445.3 ms` | **`105,166.3 ms`** | `11.2 ms` / `21.5 ms` |
| Service (`Connection: close`) `/classify` | `8×200` | `0 / 0` | `1,284.8 MiB` (**`62.73%`**) | `1,610.1 MiB` | `3,528.3 ms` | `6,084.6 ms` | **`6,364.9 ms`** | — |
| Service (`Connection: close`) `/extract` | `8×200` | `0 / 0` | `1,320.6 MiB` (**`64.48%`**) | `1,505.3 MiB` | `36,297.4 ms` | `65,529.3 ms` | **`70,260.6 ms`** | — |

Note on `pid1_rss` vs `cgroup_peak`: Kubernetes enforces the `2Gi` (`2,048 MiB`) limit against the cgroup accounting (`cgroup_peak`, `62.73%`–`70.63%` across all runs); `pid1_rss` includes shared/file-backed pages and reached `1,664.6 MiB` on single-pod `/extract` with `0` restarts/OOMs.

### Pod-Split Verification (`pod_name` JSON Logs)

- In the `phase4_final_hardening.json` run above, `pod_request_counts` logged `0` per pod because the `docuflow.serving` logger did not yet have a `StreamHandler` attached (distribution across both replicas during the Service runs was visible from both pods' `cgroup_peak` climbing: `/classify` `1,226.9` / `1,284.8 MiB`; `/extract` `1,320.6` / `1,273.5 MiB`).
- After adding the `StreamHandler` to `src/docuflow/serving/app.py`, rebuilding `docuflow-api:m1` (`sha256:c80fb45ec9b7279a24e7886e389e704c0930a60baad56aaad7782a3c49ed3983`), and reloading `kind`, an in-cluster client sent `8` concurrent `/classify` requests to the Service with `Connection: close`:
  - Status codes: `[200, 200, 200, 200, 200, 200, 200, 200]`.
  - Exact pod split parsed from `kubectl logs` JSON events: **`{"docuflow-api-58846464c6-9m8tl": 4, "docuflow-api-58846464c6-wrc2x": 4}`**.
  - Sample log keys confirmed: `event`, `pod_name`, `request_id`, `status_code`, `label`, `decision`, `review_reason`, `model_version`, `latency_ms` (no image data, no OCR text, no PII).

### Normal Latency & Rolling Restart (Real Uploads)

- Normal `/classify` (`30` `val` images): `30/30` HTTP `200`, `min = 158.3 ms`, `mean = 167.3 ms`, `p50 = 163.3 ms`, **`p95 = 194.6 ms`** (`< 250.0 ms` pass bar), `max = 224.3 ms`.
- Normal `/extract` (`15` `sroie_train` receipts): `15/15` HTTP `200`, `min = 222.6 ms`, `mean = 441.9 ms`, `p50 = 432.4 ms`, **`p95 = 723.8 ms`**, `max = 829.8 ms`.
- Rolling restart (`25.1 s`, real uploads via Service with `Connection: close`):
  - `/classify`: **`46` OK, `0` failed**.
  - `/extract`: **`46` OK, `0` failed**.
  - Memory at peak (`max_api_pods_seen = 3`): combined API `1,928.3 MiB`, app + Postgres `1,973.0 MiB`, `docuflow-control-plane` container `3.779 GiB / 7.594 GiB` (`cpu = 85.58%`), host available RAM **`3,169 MiB`**.

## 4. Documented Phase 4 Limits

- **Long queueing wait at `max_concurrent_images=1`:** bursts of dense `40 MP` pages queue sequentially per pod (single pod longest wait: `7.2 s` for `/classify`, `105.2 s` for `/extract`; 2-replica Service longest wait: `6.4 s` for `/classify`, `70.3 s` for `/extract`).
- **Shared `/classify`–`/extract` semaphore slot:** both endpoints acquire the same per-pod semaphore, so a slow dense `/extract` (up to the `30 s` OCR timeout) blocks `/classify` requests on that same pod until it finishes.
- **No cloud push or container image scanning:** `docuflow-api:m1` stays local (`kind load`), CI only builds the model-free image without pushing to GHCR, and Trivy/Grype scanning is skipped.
- **Golden gate trust boundary:** GitHub Actions verifies hashes, IDs, and recomputed F1 on committed prediction JSON (`reports/golden/champion_predictions.json`), so CI trusts that the local run actually produced those predictions from the referenced model and golden file.
- **Image size (`2.94 GB` for `m1`):** `calibrate.py` imports `matplotlib`/`scipy`/`scikit-learn` alongside `tensorflow-cpu==2.22.1`.
- **Local demo security:** no authentication on `/reviews`, local Postgres demo credentials in `mlops/k8s/postgres.yaml`, and loopback-only binding outside the cluster.
- **Phase 3b closed:** receipt extraction remains on Phase 3 Tesseract rules (`FAIL_KEEP_RULES`, no follow-up training run).
