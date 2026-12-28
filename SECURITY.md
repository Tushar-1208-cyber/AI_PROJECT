# Security Policy & Hardening Summary

## External Action Required (Exposed Key Rotation)
- A `GEMINI_API_KEY` was previously hardcoded in `AI_PROJECT/ai/config.js`.
- **Action Required:** The repository/account owner must **revoke and rotate** that exposed key in Google AI Studio immediately and place the new key in `.env` (server-side only).

## Implemented Security Controls
- **Zero Client-Side Secrets:** `config.js` contains no API keys; Gemini requests are proxied through `POST /predict-gemini` and `POST /analyze` on the Flask backend.
- **Environment Configuration:** Secrets and CORS origins are loaded from environment variables (`.env.example` provided; `.env` is gitignored).
- **Upload Hardening:** `MAX_CONTENT_LENGTH` (default 10 MB), Pillow `verify()` integrity checks, format allowlist (`JPEG`, `PNG`, `WEBP`, `BMP`, `GIF`), `Image.MAX_IMAGE_PIXELS` decompression-bomb guard, strict base64 validation, and EXIF orientation normalization.
- **Abuse & Error Protection:** Per-IP sliding-window rate limiter (`429`), configurable `CORS_ORIGINS`, `FLASK_DEBUG=false` by default, and sanitized JSON error responses (no stack traces leaked to clients).
