# ── HuggingFace Spaces — Docker deployment ──────────────────────────────────
# Port 7860 is the HF Spaces standard; the platform auto-exposes it.
# Build: pip install -r requirements.txt
# Start: uvicorn app.main:app --host 0.0.0.0 --port 7860
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

# Keeps Python from generating .pyc files and enables unbuffered stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /code

# Install system deps needed by some torch wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (better Docker layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project
COPY . .

# HF Spaces exposes port 7860
EXPOSE 7860

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
