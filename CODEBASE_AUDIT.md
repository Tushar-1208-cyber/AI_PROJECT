# AgriPest Codebase & Model Audit

## 1. Executive Summary
An end-to-end audit of `AI_PROJECT-main` was performed across the backend (`app.py`, `requirements.txt`), model artifact (`best_efficientnetb0.h5`), and frontend (`index.html`, `script.js`, `styles.css`, `config.js`). Several **critical** issues were identified, most notably a **model architecture mismatch** (the saved model is a binary sigmoid classifier, not a 10-class classifier), **double pixel normalization**, a **client-side exposed Gemini API key**, **fabricated fallback predictions**, and **Keras 2 vs. Keras 3 incompatibility**.

---

## 2. Model Architecture Audit (`AI_PROJECT/best_efficientnetb0.h5`)

Inspected directly via `h5py` and `keras` (Keras 3):
- **Saved Framework:** Keras `3.12.0` (`tensorflow` backend)
- **Model Class:** `Functional` (`242` layers)
- **Input Shape:** `(None, 224, 224, 3)` (`float32`)
- **Internal Preprocessing Layers:**
  - `rescaling` (`scale=1/255.0`, `offset=0.0`)
  - `normalization` (ImageNet mean/variance)
  - `rescaling_1` (per-channel EfficientNet scaling)
  - **Finding:** The model expects raw `[0, 255]` RGB pixel values.
- **Final Layers:**
  - `global_average_pooling2d` -> `dense` (`128` units, `relu`) -> `dropout` (`0.3`) -> `dense_1` (`1` unit, `sigmoid`)
- **Output Shape:** `(None, 1)`
- **Training Config:** `loss="binary_crossentropy"`, `optimizer=Adam(lr=5e-5)`, `metrics=["accuracy"]`.
- **Dataset & Training Code:** **Not present** in the repository. No class-index mapping file exists.

### Critical Impact
1. **Binary vs. 10-Class Mismatch:** `app.py` expects 10 classes (`CLASS_NAMES`) and runs `np.argmax(predictions[0])` on a `(1,)` output vector. `argmax` on a 1-element array always returns `0`, causing **every image to be classified as `Aphid` (`CLASS_NAMES[0]`)**.
2. **Double Normalization:** `app.py` divides image pixels by `255.0` before calling `model.predict()`, even though the model already has an internal `1/255.0` `Rescaling` layer. Input pixels are squashed to `[0, 0.00392]`.
3. **Keras 2 Incompatibility:** `requirements.txt` pins `tensorflow==2.15.0` (Keras 2), which cannot deserialize Keras 3's `batch_shape` or `DTypePolicy` configs.

---

## 3. Security & Backend Findings (`AI_PROJECT/backend/app.py` & `ai/config.js`)

| Severity | Finding | Location | Resolution |
|---|---|---|---|
| **Critical** | Hardcoded `GEMINI_API_KEY` in client-side JS | `ai/config.js` | Remove from frontend; move Gemini calls to Flask backend via `GEMINI_API_KEY` env var. **Owner must revoke/rotate the exposed key.** |
| **Critical** | Flask `debug=True` enabled in `app.run()` | `backend/app.py` | Disable debug by default; control via `FLASK_DEBUG` env var; use Gunicorn/Waitress in production. |
| **High** | `load_model()` only called under `if __name__ == '__main__':` | `backend/app.py` | Initialize model at app factory/startup so WSGI servers load it. |
| **High** | No request size limit, rate limiting, or image verification | `backend/app.py` | Add `MAX_CONTENT_LENGTH`, Pillow `verify()`, `Image.MAX_IMAGE_PIXELS` bomb guard, base64 validation, and rate limiting. |
| **High** | Unrestricted `CORS(app)` | `backend/app.py` | Configure allowed origins via `CORS_ORIGINS` env var. |
| **Medium** | `insect_info` only defines 3 of 10 classes | `backend/app.py` | Create a complete, structured bilingual metadata module for all 10 classes. |
| **Medium** | Stack traces / raw exceptions leaked in JSON error responses | `backend/app.py` | Log diagnostics server-side; return safe error messages with proper HTTP codes (`400`, `413`, `415`, `429`, `500`, `503`). |

---

## 4. Frontend Findings (`AI_PROJECT/ai/`)

| Severity | Finding | Location | Resolution |
|---|---|---|---|
| **Critical** | `useFallbackData()` returns **random** insect predictions on API failure | `script.js` | Remove random fallback completely; show clear bilingual error and Retry button. |
| **High** | Remove button hides `#previewArea` without restoring `.upload-buttons` | `script.js` | Restore `.upload-buttons`, clear `#imageInput.value`, clear `#results`. |
| **High** | Selecting a new image leaves previous `#results` visible | `script.js` | Reset/hide `#results` on new image selection. |
| **High** | `switchLanguage()` breaks on Hindi->English labels and overwrites dynamic result fields | `script.js`, `index.html` | Remove `data-en`/`data-hi` from dynamic value containers; re-render stored prediction state in the active language. |
| **Medium** | Broken `#about` navigation anchor | `index.html` | Add `id="about"` to the Problem/Solution section or dedicated About section. |
| **Medium** | Missing file-size/type validation, `FileReader.onerror`, `canvas.toBlob` null check | `script.js` | Add client-side size/MIME checks and robust error handlers. |
| **Medium** | Hardcoded `http://localhost:5000` backend URL | `config.js` | Support configurable `API_BASE_URL` (query/window override, same-origin, or localhost fallback). |

---

## 5. Missing Prerequisites / Blockers
- **Labeled 10-Class Dataset & Training Script:** Not present in the repository. A genuine 10-class EfficientNetB0 model cannot be retrained without the labeled dataset. Until a verified 10-class model is supplied, the backend will **validate the model output shape** and refuse to map a binary `(None, 1)` output onto 10 classes, while still supporting Gemini-based identification (via backend proxy) and all UI/metadata/history features.
