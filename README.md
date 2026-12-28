# AgriPest — AI-Powered Pest Detection for Farmers

AgriPest is a bilingual (English / Hindi) agricultural pest identification web application with a hardened Python/Flask backend, EfficientNetB0 inference pipeline, server-side Gemini Vision integration, structured insect metadata, confidence dashboard, Grad-CAM explainability, crop-aware guidance, and IndexedDB prediction history.

## Project Structure

```
AI_PROJECT-main/
├── AI_PROJECT/
│   ├── ai/                        # Frontend (HTML, CSS, JS, config, tests)
│   ├── backend/                   # Flask API, ML pipeline, metadata, tests, Dockerfile
│   │   ├── app.py                 # Hardened Flask app factory & endpoints
│   │   ├── ml_pipeline.py         # Image validation, preprocessing, model inspection, Grad-CAM
│   │   ├── gemini_service.py      # Server-side Gemini Vision API proxy
│   │   ├── insect_metadata.py     # Bilingual metadata for all 10 insect classes
│   │   ├── train_multiclass.py    # Reproducible 10-class EfficientNetB0 training script
│   │   ├── requirements.txt       # Pinned Python dependencies
│   │   └── Dockerfile             # Production backend container
│   └── best_efficientnetb0.h5     # Original model artifact (binary sigmoid head)
├── .env.example                   # Environment configuration template
├── .gitignore                     # Excludes venv, .env, caches, artifacts
├── docker-compose.yml             # Backend + Nginx frontend deployment
├── CODEBASE_AUDIT.md              # Full audit findings & resolutions
├── API_DOCUMENTATION.md           # REST API reference
├── MODEL_DOCUMENTATION.md         # Model architecture & training notes
└── SECURITY.md                    # Security controls & key rotation notice
```

## Local Setup & Startup

### 1. Backend
```bash
cd AI_PROJECT/backend
pip install -r requirements.txt
# Optional: set GEMINI_API_KEY in environment or .env for Gemini Vision fallback
python app.py
```
Production WSGI startup (Windows):
```bash
waitress-serve --host=0.0.0.0 --port=5000 app:app
```
Production WSGI startup (Linux/macOS):
```bash
gunicorn --bind 0.0.0.0:5000 --workers 2 --threads 4 app:app
```

### 2. Frontend
```bash
cd AI_PROJECT/ai
python -m http.server 8000
```
Open `http://localhost:8000` in your browser. To point the frontend to a non-default backend URL, pass `?apiBaseUrl=https://your-api-host` or set `window.AGRIPEST_API_BASE_URL`.

## Running Automated Tests

Backend tests (`pytest`, mocked model & Gemini API):
```bash
pytest AI_PROJECT/backend/tests/test_api.py -v
```

Frontend tests (`node --test`, Node 18+):
```bash
node --test AI_PROJECT/ai/tests/frontend.test.mjs
```

## Docker Deployment
```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY
docker compose up --build
```
- Frontend: `http://localhost:8000`
- Backend: `http://localhost:5000` (health check at `/health`, readiness at `/ready`)
- Recommended memory limit: `2 GB` for TensorFlow/Keras inference.
