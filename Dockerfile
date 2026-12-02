FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System libraries needed by LightGBM/XGBoost (libgomp1)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY app ./app
COPY artifacts ./artifacts
COPY data/processed ./data/processed

RUN pip install --upgrade pip && pip install --no-cache-dir .

EXPOSE 8000 8501

CMD ["uvicorn", "energy_forecast.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
