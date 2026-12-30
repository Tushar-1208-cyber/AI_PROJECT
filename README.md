# AgriPest — AI-Powered Crop Protection & Pest Advisory Platform

[![Live Frontend](https://img.shields.io/badge/Frontend-Vercel%20PWA-1E4D2B?style=flat-square)](https://agripest-ai.vercel.app)
[![Backend API](https://img.shields.io/badge/Backend-Hugging%20Face%20Spaces-2563eb?style=flat-square)](https://tushargupta1234-agripest-api.hf.space/health)
[![Backend Tests](https://img.shields.io/badge/Backend%20Tests-33%20Passed-16a34a?style=flat-square)](#testing-results)
[![Frontend Tests](https://img.shields.io/badge/Frontend%20Tests-17%20Passed-16a34a?style=flat-square)](#testing-results)
[![Hosting Budget](https://img.shields.io/badge/Hosting%20Budget-%E2%82%B90%20Free%20Tier-059669?style=flat-square)](#deployment-architecture)

AgriPest is a bilingual (**English / Hindi**) Progressive Web App (PWA) built to help farmers identify agricultural insects, screen crop leaf diseases, receive safe Integrated Pest Management (IPM) treatment advice, monitor weather-driven pest risks, ask questions via voice or text, and access saved records offline.

- **Live Web App:** https://agripest-ai.vercel.app
- **Live Backend Health:** https://tushargupta1234-agripest-api.hf.space/health

---

## Problem Statement

Smallholder farmers often face delayed or inaccurate pest and crop disease identification, language barriers in technical agronomy tools, unsafe or unverified chemical spray advice, and unreliable rural internet connectivity. AgriPest addresses these gaps in a single zero-cost, mobile-responsive bilingual web application with strict safety guards against fabricated diagnoses or chemical dosages.

---

## Complete Feature List

1. **10-Class Insect Detection & Explainability (`#identify`)**
   - Trained EfficientNetB0 (`224x224` RGB) classifier covering `Ant`, `Aphid`, `Bee`, `Beetle`, `Butterfly`, `Caterpillar`, `Grasshopper`, `Ladybug`, `Moth`, and `Spider`.
   - Hybrid server-side **Gemini Vision verification** to reject non-insect images and flag uncertain cases rather than fabricating insect labels.
   - Top-3 class probability bars and **Grad-CAM** visual attention overlays.
2. **AI Crop Disease Detection (`#disease`)**
   - Separate Gemini Vision screening workflow (never routed through the insect CNN) supporting `Tomato`, `Potato`, `Rice`, `Wheat`, `Maize`, `Cotton`, `Chilli`, and auto-detection.
   - Distinguishes healthy crops, pest damage, diseases, and non-plant/ambiguous images with bilingual EN/HI output.
3. **AI Treatment & Prevention Advisor (`#advisor`)**
   - Context-aware IPM recommendations triggered directly from insect or crop disease results (`Immediate Actions`, `Treatment Recommendations`, `Natural & Non-Chemical Methods`, `Prevention`, `Monitoring`, `Safety Precautions`, `When to Consult an Expert`).
   - Deterministic safety guards prevent unnecessary treatment on healthy crops or uncertain targets and prohibit invented chemical dosages.
4. **Weather-Based Pest Risk Alerts (`#weather`)**
   - Real-time weather and 5-day forecast via **Open-Meteo** (CC BY 4.0, free non-commercial tier, no API key required) using manual city/district/state search or optional browser geolocation.
   - Classifies potential weather-driven pest/disease favorability (`Low`, `Moderate`, `High`, `Uncertain`) with SHA-256 deduplicated alert persistence.
5. **Voice-Based AI Assistant (`#assistant`) & Offline Mode PWA**
   - Browser-native Web Speech API (`SpeechRecognition` + `speechSynthesis`) for EN/HI dictation, editable text questions, and spoken playback with Play/Pause/Stop controls.
   - Installable PWA (`manifest.webmanifest`, `sw.js`, `offline.html`) with IndexedDB (`AgriPestDB` v2) caching of saved records and an offline action queue that syncs automatically upon reconnection.

---

## Screenshots

| Main Dashboard | Insect Detection & Grad-CAM |
| :---: | :---: |
| ![Main Dashboard](docs/screenshots/01-dashboard.png) | ![Insect Detection](docs/screenshots/02-insect-detection.png) |

| Crop Disease Detection | Treatment & Prevention Advisor |
| :---: | :---: |
| ![Crop Disease Detection](docs/screenshots/03-crop-disease.png) | ![Treatment Advisor](docs/screenshots/04-treatment-advisor.png) |

| Weather-Based Pest Risk | Voice-Based AI Assistant |
| :---: | :---: |
| ![Weather Risk Dashboard](docs/screenshots/05-weather-risk.png) | ![Voice AI Assistant](docs/screenshots/06-voice-assistant.png) |

| Offline Mode (Network Disabled) | Mobile Responsive View |
| :---: | :---: |
| ![Offline Mode](docs/screenshots/07-offline-mode.png) | ![Mobile Responsive](docs/screenshots/08-mobile-responsive.png) |

---

## System Architecture

![AgriPest System Architecture](docs/architecture.svg)

See [docs/architecture.md](docs/architecture.md) for the Mermaid diagram and component-level breakdown.

---

## Technology Stack

- **Frontend PWA:** HTML5, CSS3, ES6 JavaScript, Service Worker (`sw.js`), Web App Manifest, IndexedDB (`AgriPestDB` v2), Web Speech API.
- **Backend API:** Python 3.11, Flask, Flask-CORS, Waitress / Gunicorn, `a2wsgi` + Gradio middleware (`app_hf.py`).
- **AI / ML:** TensorFlow 2.16.1, Keras 3 (EfficientNetB0), Pillow, Google Gemini Vision & Text API (`gemini-3.5-flash-lite`, server-side only).
- **Weather:** Open-Meteo Geocoding & Forecast APIs (CC BY 4.0).
- **Databases:** SQLite (local, migrations `v1`–`v4` with pre-migration backups & ZIP export/import) and Neon PostgreSQL (production via `DATABASE_URL`).
- **Testing & CI/CD:** `pytest` (33 backend tests), `node --test` (17 frontend tests), GitHub Actions (`deploy-hf-space.yml`), Vercel, Hugging Face Spaces.

---

## AI/ML & Database Architecture

- **10-Class EfficientNetB0 Pipeline (`AI_PROJECT/backend/ml_pipeline.py`):** Loads `best_efficientnetb0_multiclass_candidate.keras` once at startup, validates `224x224x3` input and 10-class softmax output, computes normalized entropy for uncertainty flagging, and generates Grad-CAM heatmaps. The legacy binary model (`AI_PROJECT/best_efficientnetb0.h5`) is preserved untouched and rejected for multiclass inference.
- **Gemini Integration (`AI_PROJECT/backend/gemini_service.py`):** Server-side proxy with bounded retries (`3` retries with exponential backoff on transient `500`/`502`/`503`/`504`), strict JSON schema parsing, and bilingual EN/HI output.
- **Database Schema (`AI_PROJECT/backend/storage.py`):**
  - `identifications` — insect & crop disease analyses linked to deduplicated SHA-256 uploaded images (`stored_images` / `data/uploads/`).
  - `treatment_advice` — IPM recommendations linked to `identification_id`.
  - `weather_alerts` — weather snapshots and risk assessments deduplicated by `condition_signature`.
  - `assistant_messages` — bilingual Voice AI Q&A history.
  - `preferences` — persisted UI language, default crop, and plant part.

---

## API Documentation

| Method & Endpoint | Purpose |
| :--- | :--- |
| `GET /health`, `GET /ready` | Model capabilities, Gemini readiness, and supported classes |
| `POST /analyze` | Hybrid 10-class insect classification + Gemini verification + Grad-CAM |
| `POST /analyze-disease` | Gemini Vision crop disease screening (isolated from insect CNN) |
| `GET`, `POST /api/treatment-advice` | Generate and list persisted IPM treatment advice |
| `GET`, `DELETE /api/treatment-advice/<id>` | View or delete a saved treatment advice record |
| `GET`, `POST /api/weather-risk` | Fetch Open-Meteo weather, assess crop pest risk, list alerts |
| `GET`, `DELETE /api/weather-risk/<id>` | View or delete a saved weather alert |
| `GET`, `POST`, `DELETE /api/assistant` | Submit Voice/Text AI question, list or clear chat history |
| `GET`, `DELETE /api/identifications` | List or clear saved insect/disease identifications |
| `GET`, `PUT /api/preferences` | Persist language, crop, and plant-part preferences |
| `GET /api/data/export?format=zip`, `POST /api/data/import`, `POST /api/data/backup` | Full ZIP/JSON backup, restore, and SQLite online backup |

---

## Local Setup & Windows Startup (`start.ps1`)

1. Install Python 3.11 dependencies:
   ```powershell
   cd AI_PROJECT\backend
   py -3.11 -m pip install -r requirements.txt
   ```
2. Optional: copy `.env.example` to `.env` in the repository root and set environment variables (never commit `.env`):
   - `GEMINI_API_KEY` — Google Gemini API key (server-side only).
   - `GEMINI_MODEL` — Optional model override (default `gemini-3.5-flash-lite`).
   - `DATABASE_URL` — Optional PostgreSQL URL (omit locally to use SQLite).
   - `MODEL_PATH` / `MODEL_DOWNLOAD_URL` — Local path or startup download URL for the 10-class `.keras` model.
   - `CORS_ORIGINS` — Allowed frontend origins.
   - `RATE_LIMIT_PER_MINUTE` — Per-IP rate limit (default `60`).
3. Start both servers using `start.ps1`:
   ```powershell
   .\start.ps1
   ```
   - Frontend: `http://localhost:8000`
   - Backend health check: `http://127.0.0.1:5000/health`

---

## Deployment Architecture (₹0 Budget)

- **Frontend:** Deployed automatically from `main` to **Vercel** (Hobby plan, `AI_PROJECT/ai/`).
- **Backend:** Synced automatically from `main` to **Hugging Face Spaces** via `.github/workflows/deploy-hf-space.yml` (excluding secrets, datasets, databases, and model weights; weights are fetched at startup from Hugging Face Model Hub via `MODEL_DOWNLOAD_URL`).
- **Database:** **Neon PostgreSQL** free tier connected via private `DATABASE_URL` Space secret.
- **Weather:** **Open-Meteo** free non-commercial tier (CC BY 4.0).

---

## Testing Results

- **Backend (`py -3.11 -m pytest AI_PROJECT\backend\tests\test_api.py -v`):** **33 passed, 0 failed**.
- **Frontend (`node --test AI_PROJECT\ai\tests\frontend.test.mjs`):** **17 passed, 0 failed**.

---

## Known Limitations

- **Offline Mode:** Previously saved history, treatment advice, weather alerts, assistant chats, and cached images/assets work offline; live AI inference, Gemini verification, and weather updates require internet connectivity.
- **Web Speech API:** Browser `SpeechRecognition` and `speechSynthesis` depend on browser/OS voice support and microphone permissions; unsupported browsers fall back to text input and readable responses.
- **Dataset Scope:** The 10-class CNN covers 10 insect classes; in the Phase 4 evaluation, the held-out Aphid test split had 5 independent source photographs and Ant had 15.
- **Free-Tier Constraints:** Open-Meteo free tier is strictly for non-commercial/educational use; Hugging Face Spaces free tier may cold-start after inactivity.
