# Reproducible image: the same Python, the same pins, the same frozen snapshot.
# Build:  docker build -t portfolio-opt .
# Run:    docker run --rm portfolio-opt python -m pytest -q
#         docker run --rm portfolio-opt python scripts/run_experiments.py
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    PYTHONPATH=/app/src

WORKDIR /app

# Fonts are a hard dependency of the report: DejaVu carries the Greek and mathematical
# glyphs that the base-14 PDF fonts lack, so without them mu and Sigma render as boxes.
RUN apt-get update \
    && apt-get install --no-install-recommends -y fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

# Dependencies first: this layer is cached across source edits.
COPY requirements-lock.txt ./
RUN pip install --no-cache-dir -r requirements-lock.txt

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY app/ ./app/
COPY config/ ./config/
COPY data/ ./data/
COPY tests/ ./tests/
COPY notebooks/ ./notebooks/
RUN pip install --no-cache-dir -e . --no-deps

# Fail the build if the committed snapshot is not the one the numbers came from.
RUN python scripts/download_data.py --check

CMD ["python", "-m", "pytest", "-q"]
