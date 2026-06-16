# FastAPI prediction service for the finlib signal model.
# Build context is the forecast/ directory:
#   docker build -t finlib-serve forecast
#   docker run --rm -p 8000:8000 finlib-serve
#   curl localhost:8000/health
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/model.joblib

# Install dependencies first for better layer caching.
COPY requirements.txt requirements-serve.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-serve.txt

# Application code.
COPY src ./src
COPY scripts ./scripts

# Bake a default model trained on a deterministic synthetic series so the
# container is self-contained and starts with no network access.
RUN python scripts/train_model.py --synthetic --out /app/model.joblib

EXPOSE 8000

# Container-level health check hits the liveness endpoint.
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
