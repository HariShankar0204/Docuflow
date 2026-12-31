# Phase 4 — In-Pod Memory, Latency & Rollout Measurements (`kind`, Limits NOT Locked Yet)

- **Cluster:** local `kind v0.33.0` (`kindest/node:v1.37.0`), `kubectl v1.38.0`, host `7.6 GiB` WSL RAM (`7,775 MiB`).
- **Image:** `docuflow-api:m1` (**`2.94 GB`**; non-root `uid=10001`, Tesseract `5.5.0`, baked `docuflow-classifier` `v1` `@champion` / `phase2-effnetb0-320-v1`, SHA-256 `b7c79318fba6a140783f2ebf883988ce50c5ac8a983049f23a2efc8de5ae2541`). Model-free CI image `docuflow-api:ci-no-model`: **`2.86 GB`**.
- **Cold start (`kubectl apply` → both API replicas `1/1 Running`):** **`10 s`**.
- **Known limits:** No GHCR push, no image vulnerability scanning, local-only `kind` cluster, CI golden gate trusts the local scoring run, extraction remains Phase 3 Tesseract rules (`always_review`; Phase 3b excluded).
- **Status:** `limits_locked = false` — waiting for approval before locking `resources.requests`/`limits` and `configs/gate.yaml` `max_cpu_p95_latency_ms`.

## Memory Measurements (cgroup v2 & PID 1 `VmRSS`)

| Stage | API Pod `cgroup_current` | API Pod `cgroup_peak` | API PID 1 `VmRSS` | `docuflow-control-plane` (`docker stats`) | Host Available RAM |
|---|---:|---:|---:|---:|---:|
| Idle (2 API + Postgres) | `431.4–616.3 MB` | `459.3–666.9 MB` | `726.4–730.3 MB` | `2.775 GiB / 7.594 GiB` | `4,330 MiB` |
| After 30 `/classify` (pinned to 1 pod by `port-forward`) | `864.4 MB` (active) / `431.6 MB` (idle) | `941.9 MB` | `1,016.3 MB` (active) | — | — |
| After 15 `/extract` (Tesseract) | `870.2 MB` (active) / `432.1 MB` (idle) | `941.9 MB` | `1,010.7 MB` (active) | — | — |
| After 4-worker concurrent mixed (20 reqs, 0 errors) | `876.6 MB` (active) / `431.6 MB` (idle) | `941.9 MB` | `1,017.1 MB` (active) | `3.045 GiB / 7.594 GiB` | `3,879 MiB` |
| Rolling-update surge (`max 4` pods briefly incl. terminating) | `1,849.7 MB` combined API | — | `730.2–731.6 MB` (fresh pods) | `3.012 GiB / 7.594 GiB` | `3,940 MiB` (post-rollout) |

*Postgres 16 idle: `cgroup_current = 39.3 MB`, `cgroup_peak = 84.4 MB`, `pid1_rss = 26.2 MB`. Raw note: PID 1 `VmRSS` counts shared mapped pages that cgroup v2 deduplicates across sibling containers.*

## Latency Measurements (`kubectl port-forward 127.0.0.1:18000:8000`)

| Workload | Requests | Errors | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `/classify` sequential (`val` images) | 30 | 0 | 211.5 | **117.1** | **135.2** | 2,923.5 *(first-call TF trace)* |
| `/extract` sequential (`sroie_train`, all `review`) | 15 | 0 | 445.2 | **435.1** | **751.4** | 825.4 |
| Concurrent 4 workers — `/classify` | 16 | 0 | 464.4 | 458.5 | 707.6 | 1,090.7 |
| Concurrent 4 workers — `/extract` | 4 | 0 | 883.9 | 771.5 | 1,373.4 | 1,475.7 |

## Shared Queue & Resilience Checks

- **Shared Postgres review queue:** both API pods reported identical pending count (`18`). Test rows truncated afterwards.
- **`kubectl rollout restart deployment/docuflow-api` (`maxSurge: 1, maxUnavailable: 0`):** completed in **`19.0 s`**; in-cluster Service probe (`http://docuflow-api:8000/ready`): **`120 ok, 0 failed`**.
- **Single-pod delete (`docuflow-api-76b87f87b4-hnzk6`):** in-cluster Service probe: **`49 ok, 0 failed`**.

## Proposed Limits (Pending Approval — Not Locked Yet)

- **`docuflow-api`:** `requests: {cpu: 500m, memory: 1Gi}`, `limits: {cpu: "2", memory: 1536Mi}`
- **`docuflow-postgres`:** `requests: {cpu: 100m, memory: 128Mi}`, `limits: {cpu: 500m, memory: 512Mi}`
- **`configs/gate.yaml` `max_cpu_p95_latency_ms`:** `250.0` (warm `/classify` in-pod `p95 = 135.2 ms`, local golden CPU `p95 = 100.65 ms`)
- *Optional follow-up note:* image size is `2.94 GB` (vs earlier `1.3–1.8 GB` estimate) because `calibrate.py` imports `matplotlib`/`scipy`/`scikit-learn` at top level. Deferring lazy imports to keep Phase 4 changes minimal.
