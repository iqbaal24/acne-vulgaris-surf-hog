# Production image: Django + ONNX Runtime on CPU, no torch, no ultralytics.
#
# Built to run unchanged on Hugging Face Spaces (Docker SDK), Render's Docker
# runtime, or any VPS. The only platform-specific contract is: non-root user
# with UID 1000, listening on $PORT (7860 by default).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/user \
    PORT=7860 \
    DJANGO_DEBUG=False

# onnxruntime-free image, but scikit-learn and scipy link against the OpenMP
# runtime; python:slim ships without it and the failure only shows up at the
# first prediction, not at import time. curl is for the HEALTHCHECK below.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as UID 1000. Using the same UID here keeps
# one image valid on HF, Render and a plain VPS.
RUN useradd --create-home --uid 1000 user

WORKDIR /app

# Dependencies first so the 75 MB of model weights below do not invalidate the
# pip layer on every code change.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user . .
# WORKDIR creates /app as root:root 0755, so the unprivileged user cannot create
# db.sqlite3 in it and `manage.py migrate` exits 1. Everything the app writes
# (database, collected static, uploads) lives under /app, so hand it over.
RUN mkdir -p /app/media /app/staticfiles \
    && chmod +x /app/entrypoint.sh \
    && chown -R user:user /app

USER user

EXPOSE 7860

HEALTHCHECK --interval=60s --timeout=5s --start-period=90s --retries=3 \
    CMD curl -fsS http://127.0.0.1:7860/healthz/ || exit 1

CMD ["./entrypoint.sh"]