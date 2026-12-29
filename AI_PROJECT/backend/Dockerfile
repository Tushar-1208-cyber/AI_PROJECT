FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FLASK_DEBUG=false \
    PORT=7860 \
    MODEL_PATH=/app/models/best_efficientnetb0_multiclass_candidate.keras

WORKDIR /app/backend

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY AI_PROJECT/backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY AI_PROJECT/backend/ /app/backend/

RUN mkdir -p /app/models /app/data && chmod -R 777 /app/models /app/data

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; port=os.environ.get('PORT','7860'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=5)" || exit 1

CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-7860} --workers 1 --threads 4 --timeout 120 app:app"]
