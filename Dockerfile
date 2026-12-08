# =====================================================================
# Stage 1: lean, non-root FastAPI backend
#   Build with:  docker build --target api -t propval-api:1.0.0 .
# =====================================================================
FROM python:3.11-slim AS api

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first, so this layer is cached until requirements change
COPY requirements.txt requirements-api.txt ./
RUN pip install -r requirements-api.txt

# Only what the API needs: the app code and the champion model artifacts
COPY app/ ./app/
COPY artifacts/champion/ ./artifacts/champion/

# Non-root user; /app must be writable so the audit log can be created
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/artifacts \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]


# =====================================================================
# Stage 2 (LAST, so it is the default): Astro Runtime for Airflow.
# Keep this as the final stage so `astro dev start` keeps working.
# =====================================================================
FROM astrocrpublic.azurecr.io/runtime:3.4-1