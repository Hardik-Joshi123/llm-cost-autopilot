FROM python:3.11.18-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1 AS builder
WORKDIR /build
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
COPY deploy/docker/requirements-prod.txt deploy/docker/requirements-build.txt ./
RUN python -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir --only-binary=:all: -r requirements-prod.txt \
    && python -m pip install --no-cache-dir --only-binary=:all: -r requirements-build.txt
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN python -m pip wheel --no-build-isolation --no-deps --wheel-dir /tmp/wheels . \
    && /opt/venv/bin/pip install --no-index --no-deps /tmp/wheels/*.whl \
    && /opt/venv/bin/pip check

FROM python:3.11.18-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1
ENV PATH="/opt/venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PROJECT_ROOT=/app OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN groupadd --gid 10001 autopilot \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /tmp autopilot
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY alembic.ini ./
COPY src/llm_cost_router/database/migrations/ ./src/llm_cost_router/database/migrations/
COPY config/routing.yaml config/rate-limit.example.json config/provider-reliability.shared.example.json config/selective-verification.example.json ./config/
COPY data/classifier/models/b09-v1/ ./data/classifier/models/b09-v1/
USER 10001:10001
CMD ["python", "-m", "llm_cost_router.deployment", "api"]
