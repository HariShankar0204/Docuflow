# syntax=docker/dockerfile:1
# Multi-stage, non-root CPU serving image for DocuFlow.
# - CI build test: `--build-arg INCLUDE_MODEL=false` (no model weights, no GHCR push).
# - Local release: export ONE registered MLflow model version to `.build_context/model/`
#   and build with `--build-arg INCLUDE_MODEL=true --build-arg MODEL_SRC=.build_context/model`.
# - Image vulnerability scanning is skipped in Phase 4 and documented as a known limit.

FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build
RUN apt-get update -qq && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-serve-cpu.txt .
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install -r requirements-serve-cpu.txt

COPY pyproject.toml .
COPY src/ src/
RUN /opt/venv/bin/pip install --no-deps .

FROM python:3.12-slim AS runtime

ARG INCLUDE_MODEL=false
ARG MODEL_SRC=mlops/empty_model

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    MPLCONFIGDIR=/tmp/matplotlib \
    KERAS_HOME=/tmp/keras \
    XDG_CACHE_HOME=/tmp/.cache \
    DOCUFLOW_MODEL_META_PATH=/app/model/model_meta.json

RUN apt-get update -qq && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 docuflow \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin docuflow

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY --chown=10001:10001 configs/ configs/
COPY --chown=10001:10001 alembic.ini alembic.ini
COPY --chown=10001:10001 alembic/ alembic/
COPY --chown=10001:10001 ${MODEL_SRC}/ /app/model/

# Enforce build-time SHA-256 check when a model is baked in; verify clean empty dir otherwise.
RUN if [ "${INCLUDE_MODEL}" = "true" ]; then \
      python -c "import hashlib, json, pathlib; \
        p=pathlib.Path('/app/model/model_meta.json'); \
        m=pathlib.Path('/app/model/best.keras'); \
        assert p.exists() and m.exists(), 'Missing baked model files'; \
        meta=json.loads(p.read_text()); \
        actual=hashlib.sha256(m.read_bytes()).hexdigest(); \
        assert actual==meta['model_sha256'], f'SHA mismatch: {actual} != {meta[\"model_sha256\"]}'; \
        print('Verified baked model:', meta['model_version'], actual)"; \
    else \
      test ! -f /app/model/best.keras; \
      echo "Built model-free CI image (INCLUDE_MODEL=false)."; \
    fi \
    && mkdir -p /tmp/matplotlib /tmp/keras /tmp/.cache \
    && chown -R 10001:10001 /tmp/matplotlib /tmp/keras /tmp/.cache /app/model

USER 10001:10001
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "docuflow.serving.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
