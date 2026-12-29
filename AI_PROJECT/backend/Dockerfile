FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FLASK_DEBUG=false \
    PORT=5000 \
    MODEL_PATH=/app/best_efficientnetb0_multiclass_candidate.keras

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
COPY AI_PROJECT/best_efficientnetb0.h5 /app/best_efficientnetb0.h5
COPY AI_PROJECT/best_efficientnetb0_multiclass_candidate.keras /app/best_efficientnetb0_multiclass_candidate.keras

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=5)" || exit 1

CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "--threads", "4", "--timeout", "120", "app:app"]
