# Hardened multi-stage build for llm-secguard.
# Build: docker build -t llm-secguard:<sha12> .
# Runtime: uvicorn (single worker), non-root UID 10001, MOCK_BACKEND=true for smoke.
# No curl on purpose: health checks belong to K8s probes, not the image.

FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS builder

WORKDIR /build

# Source needed for `pip install .`: metadata (pyproject + README) and the two
# packages declared in [tool.setuptools].packages (app, redteam).
COPY pyproject.toml README.md ./
COPY app ./app
COPY redteam ./redteam

# Install the project + all third-party deps into an isolated prefix so the
# runtime stage only receives site-packages. The project's own code (app,
# redteam) is removed from the prefix and mounted from the runtime source
# copy instead, keeping a single source of truth in pyproject.toml.
RUN pip install --no-cache-dir --prefix=/install . \
    && rm -rf /install/lib/python3.12/site-packages/app \
              /install/lib/python3.12/site-packages/redteam \
              /install/lib/python3.12/site-packages/llm_secguard-*.dist-info


FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS runtime

# Apply latest Debian security patches so fixed HIGH/CRITICAL OS CVEs are cleared
# before the shift-left Trivy gate evaluates the image.
RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Third-party dependencies only (project code stripped in builder).
COPY --from=builder /install/ /usr/local/

# Application code + migration tooling, copied from the build context
# (already free of .env/.git via .dockerignore).
COPY app ./app
COPY alembic ./alembic
COPY alembic.ini ./

# Numeric UID non-root. Nothing at runtime needs write access outside /tmp
# (bytecode disabled, alembic writes to the database, not the filesystem).
USER 10001

EXPOSE 8000

# Single worker by design; scale with replicas, not workers.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
