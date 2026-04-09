# ── ARGUS — Self-Healing LLM Security System ───────────────
# Multi-stage build: slim Python image with CPU-only PyTorch

# ── Stage 1: Builder ────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Install CPU-only PyTorch first (avoids downloading ~2GB CUDA libraries)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Install remaining dependencies (torch already satisfied from above)
RUN pip install --no-cache-dir -r requirements.txt

# ── Stage 2: Runtime ────────────────────────────────────────
FROM python:3.11-slim AS runtime

LABEL maintainer="ARGUS Team"
LABEL description="Self-Healing LLM Security System with RL-based adaptive defense"

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application code
COPY argus/ ./argus/
COPY app.py .
COPY scripts/ ./scripts/
COPY tests/ ./tests/

# Create models directory and non-root user for security
RUN mkdir -p /app/models && \
    groupadd -r argus && useradd -r -g argus -d /app argus && \
    chown -R argus:argus /app
USER argus

# Environment defaults
ENV ARGUS_API_HOST=0.0.0.0
ENV ARGUS_API_PORT=8000
ENV ARGUS_MODEL_DIR=/app/models
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/')" || exit 1

# Default: run the API server
CMD ["python", "app.py"]
