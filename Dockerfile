# ── Render / CPU-only FastAPI + PyTorch inference service ───────────────────
#
# KEY CHANGE FROM PREVIOUS VERSION:
#   Previously, `pip install torch` pulled the default PyTorch build which
#   bundles the full CUDA/cuBLAS/cuDNN/Triton stack (~2.5 GB installed,
#   ~600 MB+ resident memory on startup). On a CPU-only host with a 512 MB
#   RAM limit this caused "Out of Memory" OOM kills during container startup.
#
#   Fix: Install the official CPU-only torch wheel using:
#     pip install torch --extra-index-url https://download.pytorch.org/whl/cpu
#   The CPU-only wheel is ~180 MB installed vs ~2.5 GB for the GPU build.
#   This alone recovers ~400 MB of resident memory headroom at startup.
#
# OTHER CHANGES FROM PREVIOUS VERSION:
#   - Only app/, checkpoints/, and requirements.txt are COPYed into the image
#     (training scripts, notebooks, and other repo files are excluded).
#   - Training-only pip deps (datasets, scikit-learn, tqdm) removed from the
#     install step — only runtime packages are installed.
#   - Workers set to 1 (WEB_CONCURRENCY=1) for memory-constrained single-instance.
#   - CMD uses shell form so ${PORT:-8000} env var substitution works correctly.
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # Single worker: this is a memory-constrained single-instance deployment.
    # Forking multiple uvicorn workers would multiply the per-process 236MB
    # checkpoint footprint and immediately OOM on a 512MB host.
    WEB_CONCURRENCY=1

WORKDIR /code

# Install system libs required by some torch/numpy C extensions
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ── Layer 1: Install Python dependencies ──────────────────────────────────
# Copied before app code so Docker can cache this layer and skip reinstall
# on code-only changes.
#
# CRITICAL: torch is installed from the CPU-only index.
# --extra-index-url tells pip to prefer CPU wheels when available.
# This prevents pulling the ~2.5GB GPU build (nvidia-cuda, cublas, cudnn,
# triton) which is useless on a CPU-only host and blows past the 512MB RAM
# limit during the PyTorch initialization phase at startup.
COPY requirements.inference.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements.inference.txt

# ── Layer 2: Copy only runtime files ──────────────────────────────────────
# Training scripts (train_dp_with_sweep.py), notebooks, and raw data are
# excluded here and via .dockerignore. This keeps the image lean and avoids
# accidentally exposing training code in production.
COPY app/ app/
COPY checkpoints/ checkpoints/

EXPOSE 8000

# Shell form CMD — required so ${PORT:-8000} shell variable substitution
# works. The JSON array form ["uvicorn", ...] does NOT expand env vars.
CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1
