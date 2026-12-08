FROM python:3.12-slim

WORKDIR /app

# libgomp1 is required by faiss-cpu OpenMP runtime on Debian slim; curl is used by HEALTHCHECK.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Lightweight CPU serving dependencies (excludes 2.6GB offline PyTorch/CUDA training stack).
RUN pip install --no-cache-dir \
    "fastapi>=0.115.0" \
    "uvicorn[standard]>=0.32.0" \
    "pydantic>=2.10.0" \
    "pydantic-settings>=2.6.0" \
    "redis>=5.2.0" \
    "qdrant-client>=1.12.0" \
    "faiss-cpu>=1.9.0" \
    "onnxruntime>=1.20.0" \
    "numpy>=2.0.0,<2.3" \
    "polars>=1.18.0" \
    "pyarrow>=18.0.0" \
    "prometheus-client>=0.21.0"

COPY ml/__init__.py /app/ml/__init__.py
COPY ml/schemas.py /app/ml/schemas.py
COPY backend /app/backend

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    KMP_DUPLICATE_LIB_OK=TRUE

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --retries=5 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
