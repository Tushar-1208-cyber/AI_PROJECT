# AgriPest API Documentation

Base URL (local): `http://localhost:5000`

## 1. `GET /health`
Returns server status, model load state, model capability inspection, and Gemini configuration status.
- **200 OK**:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "multiclass_ready": false,
  "model_capabilities": {
    "input_shape": [null, 224, 224, 3],
    "output_shape": [null, 1],
    "is_binary_model": true,
    "multiclass_ready": false
  },
  "gemini_configured": false,
  "supported_classes": ["Aphid", "Ladybug", "Caterpillar", "Beetle", "Grasshopper", "Spider", "Ant", "Bee", "Butterfly", "Moth"]
}
```

## 2. `GET /ready`
Readiness probe returning `200 OK` if either a verified 10-class model is ready OR `GEMINI_API_KEY` is configured on the server; otherwise `503 Service Unavailable`.

## 3. `GET /metadata?lang=en|hi`
Returns verified bilingual agricultural metadata for all 10 supported insect classes.

## 4. `POST /predict` & `POST /predict-detailed`
Runs local EfficientNetB0 inference. Accepts `multipart/form-data` (`image` file) or `application/json` (`{"image": "<base64>", "lang": "en|hi", "crop": "...", "plant_part": "...", "include_gradcam": true}`).
- **200 OK**: Validated multiclass prediction (with `top_predictions`, `is_uncertain`, `normalized_entropy`, bilingual `translations`, and optional `gradcam_overlay`).
- **400 Bad Request**: Missing/empty/corrupted image or invalid base64.
- **413 Payload Too Large**: Upload exceeds `MAX_UPLOAD_MB` (default `10` MB) or decompression-bomb pixel limit.
- **415 Unsupported Media Type**: Image format not in `JPEG`, `PNG`, `WEBP`, `BMP`, `GIF`.
- **422 Unprocessable Entity**: Loaded model is binary `(None, 1)` or mismatches the 10-class head.
- **429 Too Many Requests**: Per-IP rate limit exceeded.
- **503 Service Unavailable**: Model file not loaded.

## 5. `POST /predict-gemini`
Server-side Gemini Vision identification proxy (reads `GEMINI_API_KEY` from environment). Never exposes credentials to clients.

## 6. `POST /analyze`
Unified endpoint used by the frontend: runs verified multiclass local inference if `multiclass_ready` is `true`, otherwise falls back to server-side Gemini Vision (`/predict-gemini`).
