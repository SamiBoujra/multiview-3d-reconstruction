# Minimal CPU-only image that runs the Phase 0 test suite (no GPU, no CUDA).
#   docker build -t mv3d-phase0 .
#   docker run --rm mv3d-phase0                 # runs pytest
#   docker run --rm mv3d-phase0 python scripts/generate_synthetic_dataset.py --out-dir /tmp/ds
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    MPLBACKEND=Agg \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Pinned dependencies first (layer cache), then the package itself.
COPY requirements/lock-py311.txt requirements/lock-py311.txt
RUN pip install -r requirements/lock-py311.txt

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps -e .

COPY configs ./configs
COPY scripts ./scripts
COPY benchmarks ./benchmarks
COPY tests ./tests

CMD ["python", "-m", "pytest", "-q"]
