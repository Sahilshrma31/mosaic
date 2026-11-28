# Mosaic as a container: the public demo by default (sample data, no writes, JSON logs).
#   docker build -t mosaic .
#   docker run -p 8000:8000 -e GEMINI_API_KEY=... mosaic
# The compiled frontend (static/*.js) is committed, so the image needs no Node.js.
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MOSAIC_DATA=mock \
    MOSAIC_DEMO=1 \
    LOG_FORMAT=json \
    PORT=8000

WORKDIR /app

# Dependencies first, in their own layer: a code change then rebuilds in seconds, because
# Docker reuses the cached layer with the installed packages.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# Run as an unprivileged user. It owns /app because the SQLite memory file is written there.
RUN useradd --create-home --uid 10001 mosaic && chown -R mosaic /app
USER mosaic

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=30s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/healthz')"

# --proxy-headers: behind a platform's proxy, request.client is the visitor's IP (from
# X-Forwarded-For), which the per-client rate limit needs. Only safe behind such a proxy:
# exposed directly, a client could send its own X-Forwarded-For to dodge the limit.
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port \"$PORT\" --proxy-headers --forwarded-allow-ips='*'"]
