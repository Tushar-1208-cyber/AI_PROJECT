# AgriPest — AI-Powered Pest Detection & Crop Protection Platform

AgriPest is a bilingual (**English / Hindi**) Progressive Web App (PWA) for farmers combining **10-class EfficientNetB0 insect classification**, **Gemini Vision verification & crop disease screening**, **Integrated Pest Management (IPM) treatment advice**, **Open-Meteo weather-based pest risk alerts**, **browser-native voice AI**, and **offline PWA persistence**.

Live Application:
- **Frontend (Vercel):** https://agripest-ai.vercel.app
- **Backend API (Hugging Face Spaces):** https://tushargupta1234-agripest-api.hf.space

---

## Core Features

1. **10-Class Insect Detection & Explainability**
   - EfficientNetB0 (`224x224` RGB) classifier trained on 10 classes (`Ant`, `Aphid`, `Bee`, `Beetle`, `Butterfly`, `Caterpillar`, `Grasshopper`, `Ladybug`, `Moth`, `Spider`).
   - Hybrid Gemini Vision verification to reject non-insect images and flag uncertain predictions instead of fabricating results.
   - Top-3 confidence breakdown and Grad-CAM visual attention overlays.
2. **AI Crop Disease Detection (`#disease`)**
   - Separate Gemini Vision screening workflow for crop/leaf images (`Tomato`, `Potato`, `Rice`, `Wheat`, `Maize`, `Cotton`, `Chilli`, or auto-detect).
   - Distinguishes healthy leaves, pest damage, diseases, and non-plant/ambiguous images with bilingual EN/HI output.
3. **AI Treatment & Prevention Advisor (`#advisor`)**
   - IPM-first guidance triggered directly from insect or crop disease results (`Immediate Actions`, `Treatment Recommendations`, `Natural & Non-Chemical Methods`, `Prevention`, `Monitoring`, `Safety Precautions`, `When to Consult an Expert`).
   - Deterministic safety guards prevent unnecessary treatment on healthy crops or unconfirmed/uncertain targets, and never invent chemical dosages.
4. **Weather-Based Pest Risk Alerts (`#weather`)**
   - Live weather & 5-day forecast via **Open-Meteo** (CC BY 4.0, free non-commercial tier, no API key required) using manual city/district/state lookup or optional browser geolocation.
   - Screens potential weather-driven pest/disease favorability (`Low`, `Moderate`, `High`, `Uncertain`) without claiming confirmed outbreaks, with deduplicated alert persistence.
5. **Voice-Based AI Assistant (`#assistant`) & Offline Mode (PWA)**
   - Browser-native Web Speech API (`SpeechRecognition` + `speechSynthesis`) for EN/HI dictation, editable text questions, and spoken playback.
   - Installable PWA (`manifest.webmanifest`, `sw.js`, `offline.html`) with IndexedDB caching of saved identifications, treatment advice, weather alerts, and assistant chats, plus an offline action queue that syncs on reconnection.

---

## Architecture & Tech Stack

- **Frontend:** Vanilla HTML5, CSS3, ES6 JavaScript (`AI_PROJECT/ai/`), PWA Service Worker + IndexedDB (`AgriPestDB` v2).
- **Backend:** Python 3.11, Flask, Flask-CORS, TensorFlow 2.16.1 / Keras 3, Pillow (`AI_PROJECT/backend/`).
- **Persistence:** SQLite (`data/agripest.db`, automatic schema migrations `v1`–`v4`, online backups, ZIP export/import) locally; **Neon PostgreSQL** via `DATABASE_URL` in production.
- **Zero-Cost Hosting (₹0):** Vercel Hobby (frontend) + Hugging Face Spaces (Docker/Gradio WSGI middleware `app_hf.py`) + Neon Free Tier (PostgreSQL) + Open-Meteo Free Tier + GitHub Actions CI/CD.

---

## Local Setup & Windows Startup (`start.ps1`)

1. Install Python 3.11 dependencies:
   ```powershell
   cd AI_PROJECT\backend
   py -3.11 -m pip install -r requirements.txt
   ```
2. Optional: copy `.env.example` to `.env` in the repository root and configure environment variables:
   - `GEMINI_API_KEY` — Server-side Google Gemini API key (never committed or exposed to the frontend).
   - `GEMINI_MODEL` — Optional override (defaults to `gemini-3.5-flash-lite`).
   - `DATABASE_URL` — Optional PostgreSQL connection string (omit locally to use SQLite).
   - `MODEL_PATH` / `MODEL_DOWNLOAD_URL` — Path or startup download URL for the 10-class `.keras` model.
   - `CORS_ORIGINS` — Comma-separated allowed frontend origins.
   - `RATE_LIMIT_PER_MINUTE` — Per-IP rate limit (default `60`).
3. Start both servers cleanly on Windows PowerShell:
   ```powershell
   .\start.ps1
   ```
   - Frontend: `http://localhost:8000`
   - Backend health check: `http://127.0.0.1:5000/health`

---

## Key Backend API Endpoints

- `GET /health` & `GET /ready` — Model capabilities, Gemini readiness, and supported classes.
- `POST /analyze` — Hybrid 10-class insect classification + Gemini verification + Grad-CAM.
- `POST /analyze-disease` — Gemini Vision crop disease screening (isolated from insect CNN).
- `GET / POST /api/treatment-advice` & `GET / DELETE /api/treatment-advice/<id>` — IPM treatment advice generation & persistence.
- `GET / POST /api/weather-risk` & `GET / DELETE /api/weather-risk/<id>` — Open-Meteo weather fetch, pest risk assessment, & deduplicated alerts.
- `GET / POST / DELETE /api/assistant` & `DELETE /api/assistant/<id>` — Bilingual agricultural assistant Q&A & chat history.
- `GET / DELETE /api/identifications`, `POST /api/identifications/sync`, `GET / PUT /api/preferences`, `GET /api/data/export?format=zip`, `POST /api/data/import`, `POST /api/data/backup`.

---

## Running Automated Tests

- **Backend (`pytest`, 33 tests):**
  ```powershell
  py -3.11 -m pytest AI_PROJECT\backend\tests\test_api.py -v
  ```
- **Frontend (`node --test`, 17 tests, Node 18+):**
  ```powershell
  node --test AI_PROJECT\ai\tests\frontend.test.mjs
  ```

---

## Known Limitations & Free-Tier Notes

- **Offline Mode:** Previously saved history, treatment advice, weather alerts, assistant conversations, and cached static assets/images work offline. Live AI inference, Gemini verification, and weather updates require an active internet connection.
- **Voice Features:** Browser `SpeechRecognition` and `speechSynthesis` depend on browser/OS speech support and microphone permissions; unsupported browsers fall back to text input and readable responses.
- **Dataset / Model Scope:** Local CNN classification covers 10 insect classes (`Ant`, `Aphid`, `Bee`, `Beetle`, `Butterfly`, `Caterpillar`, `Grasshopper`, `Ladybug`, `Moth`, `Spider`). In the Phase 4 evaluation, the held-out Aphid test split had 5 independent source photographs and Ant had 15.
- **Free-Tier Hosting:** Open-Meteo free tier is strictly for non-commercial/educational use; Hugging Face Spaces free tier may cold-start after inactivity.
