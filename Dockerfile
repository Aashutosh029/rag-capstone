FROM python:3.11-slim

WORKDIR /app

# System deps needed by psycopg2-binary's underlying libpq and by
# FlagEmbedding/torch's build chain -- kept minimal since this is CPU-only.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev \
    gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Upgrade pip for robust wheel downloading and hash validation
RUN pip install --no-cache-dir --upgrade pip

# Install CPU-only PyTorch first (~180MB) to prevent pulling ~2.5GB of unused CUDA packages
RUN pip install --no-cache-dir --default-timeout=1000 torch --index-url https://download.pytorch.org/whl/cpu

# Install remaining application dependencies
RUN pip install --no-cache-dir --default-timeout=1000 -r requirements.txt


COPY . .

# Enforce offline mode at runtime – any accidental HF network call will
# fail fast instead of hanging on retries.
ENV TRANSFORMERS_OFFLINE=1
ENV HF_DATASETS_OFFLINE=1

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
