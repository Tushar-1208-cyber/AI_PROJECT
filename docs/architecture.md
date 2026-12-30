# AgriPest System Architecture

![AgriPest System Architecture](./architecture.svg)

## High-Level Flow (Mermaid)

```mermaid
flowchart LR
    subgraph Client["Frontend PWA (Vercel)"]
        UI["HTML5 / CSS3 / ES6 JS\nEN & HI + Web Speech API"]
        SW["Service Worker (sw.js)\nStatic Shell & Image Cache"]
        IDB["IndexedDB (AgriPestDB v2)\nSaved Data & Offline Queue"]
    end

    subgraph Backend["Flask API (Hugging Face Spaces)"]
        API["app.py + app_hf.py\nCORS, Rate Limiter, Validation"]
        ML["ml_pipeline.py\nPreprocess & Grad-CAM"]
        GEM["gemini_service.py\nBounded Retries & IPM Guards"]
        WX["weather_service.py\nOpen-Meteo Client"]
        ST["storage.py\nMigrations v1–v4, ZIP Export"]
    end

    subgraph External["Models, APIs & Databases"]
        CNN["EfficientNetB0 10-Class\n(.keras on HF Model Hub)"]
        GAPI["Google Gemini AI\n(Server-Side Key)"]
        OM["Open-Meteo API\n(CC BY 4.0, Free Tier)"]
        DB["SQLite (Local) /\nNeon PostgreSQL (Prod)"]
    end

    subgraph CICD["GitHub CI/CD"]
        GH["GitHub main"]
        GHA["GitHub Actions\ndeploy-hf-space.yml"]
    end

    UI <--> SW
    UI <--> IDB
    UI -->|HTTPS JSON / Multipart| API
    API --> ML --> CNN
    API --> GEM --> GAPI
    API --> WX --> OM
    API --> ST --> DB
    GH -->|Auto-Deploy| Client
    GH --> GHA -->|Sync Backend| Backend
```

## Component Responsibilities

1. **Frontend PWA (`AI_PROJECT/ai/` on Vercel):**
   - Responsive dashboard supporting English & Hindi (`data-en` / `data-hi` + dynamic translation blocks).
   - `sw.js` pre-caches static assets (`agripest-static-v16`) and caches `/api/uploads/*` images (`agripest-images-v1`) while never caching sensitive API responses.
   - `AgriPestDB` (IndexedDB v2) stores predictions, treatment advice, weather alerts, assistant chats, and the offline action queue (`OfflineQueue`) with `dedup_key` duplicate prevention.
2. **Backend (`AI_PROJECT/backend/` on Hugging Face Spaces):**
   - `app_hf.py` wraps Flask (`app.py`) via `a2wsgi` alongside Gradio for Hugging Face ZeroGPU Space hosting.
   - `ml_pipeline.py` runs `224x224` RGB EfficientNetB0 inference across 10 insect classes with entropy uncertainty checks and Grad-CAM heatmaps.
   - `gemini_service.py` executes server-side Gemini Vision & Text requests with 3 bounded retries and deterministic IPM safety guards.
   - `weather_service.py` queries Open-Meteo Geocoding and 5-day Forecast APIs with staleness validation.
   - `storage.py` manages SQLite locally and Neon PostgreSQL in production (`DATABASE_URL`), with schema migrations `v1`–`v4`, online backups, and ZIP export/import.
