# syntax=docker/dockerfile:1
FROM python:3.13-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FINRAG_AUTO_INDEX=1

WORKDIR /app

# Install system utilities needed by git/dvc and curl healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first for layer caching
COPY requirements.txt .
RUN python -m pip install --upgrade pip && \
    python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Copy project source and DVC metadata
COPY . .

# Create cache and runtime directories for non-root execution
RUN useradd --create-home --shell /bin/bash finrag && \
    mkdir -p /app/.model-cache /app/.mlflow /app/data/raw /app/data/processed && \
    chown -R finrag:finrag /app

USER finrag

EXPOSE 8000

HEALTHCHECK --interval=60s --timeout=30s --start-period=30s --retries=5 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
