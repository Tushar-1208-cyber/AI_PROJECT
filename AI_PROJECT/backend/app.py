"""AgriPest Flask Backend API with hardened validation, model verification, and Gemini proxy."""

from collections import defaultdict, deque
import io
import logging
import os
import threading
import time
from typing import Any, Deque, Dict, Optional, Tuple

from flask import Flask, jsonify, request
from flask_cors import CORS
from PIL import Image
from werkzeug.exceptions import RequestEntityTooLarge

from gemini_service import GeminiServiceError, identify_with_gemini
from insect_metadata import CLASS_NAMES, INSECT_METADATA, get_insect_metadata
from ml_pipeline import (
    ImageValidationError,
    decode_base64_image,
    generate_gradcam_overlay_base64,
    inspect_model_capabilities,
    predict_multiclass,
    validate_and_load_image,
)

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("agripest.backend")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = os.path.normpath(os.path.join(BASE_DIR, "..", "best_efficientnetb0.h5"))


def _load_dotenv_if_present() -> None:
    """Load key=value pairs from project root .env if present (without overriding existing env vars)."""
    env_path = os.path.normpath(os.path.join(BASE_DIR, "..", "..", ".env"))
    if not os.path.isfile(env_path):
        return
    try:
        with open(env_path, "r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = val
    except OSError:
        logger.warning("Could not read .env file at %s", env_path)


_load_dotenv_if_present()


class RateLimiter:
    """Thread-safe in-memory sliding-window rate limiter per client IP."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def is_allowed(self, key: str) -> bool:
        if self.max_requests <= 0:
            return True
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._hits[key]
            while q and q[0] < cutoff:
                q.popleft()
            if not q:
                del self._hits[key]
                q = self._hits[key]
            if len(q) >= self.max_requests:
                return False
            q.append(now)
            return True


class ModelCapabilityError(ValueError):
    """Raised when the loaded model architecture does not support the requested task."""


def _load_keras_model(model_path: str) -> Tuple[Optional[Any], Optional[Dict[str, Any]], Optional[str]]:
    """Load Keras model and inspect its architecture/capabilities."""
    if not model_path or not os.path.exists(model_path):
        msg = f"Model file not found at {model_path}"
        logger.warning(msg)
        return None, None, msg

    try:
        import keras

        loaded = keras.models.load_model(model_path, compile=False)
        caps = inspect_model_capabilities(loaded, CLASS_NAMES)
        logger.info("Loaded model from %s | capabilities=%s", model_path, caps)
        if not caps.get("multiclass_ready"):
            logger.warning("Model capability mismatch: %s", caps.get("mismatch_reason"))
        return loaded, caps, None
    except Exception as exc:
        logger.exception("Failed to load model from %s", model_path)
        return None, None, f"Failed to load model: {type(exc).__name__}"


def _extract_image_and_options() -> Tuple[Image.Image, str, Dict[str, Any]]:
    """Extract and validate image bytes + metadata options from multipart or JSON request."""
    lang = "en"
    crop = None
    plant_part = None
    include_gradcam = False

    if request.content_type and "multipart/form-data" in request.content_type:
        if "image" not in request.files:
            raise ImageValidationError("No image file provided in 'image' field.", 400)
        file_storage = request.files["image"]
        if not file_storage or file_storage.filename == "":
            raise ImageValidationError("Empty image filename.", 400)
        image_bytes = file_storage.read()
        lang = request.form.get("lang", "en")
        crop = request.form.get("crop")
        plant_part = request.form.get("plant_part")
        include_gradcam = request.form.get("include_gradcam", "false").lower() == "true"
    elif request.is_json:
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or "image" not in body:
            raise ImageValidationError("JSON body must include a base64 'image' field.", 400)
        image_bytes = decode_base64_image(body["image"])
        lang = str(body.get("lang", "en"))
        crop = body.get("crop")
        plant_part = body.get("plant_part")
        include_gradcam = bool(body.get("include_gradcam", False))
    else:
        raise ImageValidationError(
            "Request must be multipart/form-data or application/json with an 'image' field.",
            400,
        )

    image = validate_and_load_image(image_bytes)
    opts = {
        "lang": "hi" if lang == "hi" else "en",
        "crop": str(crop).strip()[:80] if crop else None,
        "plant_part": str(plant_part).strip()[:80] if plant_part else None,
        "include_gradcam": include_gradcam,
    }
    return image, opts["lang"], opts


def _image_to_jpeg_base64(image: Image.Image, max_dim: int = 1024) -> str:
    """Encode a validated PIL RGB image to base64 JPEG for backend Gemini requests."""
    import base64

    img = image.copy()
    if img.width > max_dim or img.height > max_dim:
        img.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def create_app(test_config: Optional[Dict[str, Any]] = None) -> Flask:
    """Application factory for development, WSGI production, and unit tests."""
    app = Flask(__name__)

    max_upload_mb = int(os.environ.get("MAX_UPLOAD_MB", "10"))
    app.config["MAX_CONTENT_LENGTH"] = max_upload_mb * 1024 * 1024
    app.config["MODEL_PATH"] = os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH)
    app.config["CONFIDENCE_THRESHOLD"] = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.60"))

    if test_config:
        app.config.update(test_config)

    raw_origins = os.environ.get(
        "CORS_ORIGINS",
        "http://localhost:8000,http://127.0.0.1:8000,http://localhost:5501,http://127.0.0.1:5501",
    )
    allowed_origins = "*" if raw_origins.strip() == "*" else [o.strip() for o in raw_origins.split(",") if o.strip()]
    CORS(app, resources={r"/*": {"origins": allowed_origins}})

    rate_limit = int(os.environ.get("RATE_LIMIT_PER_MINUTE", "60"))
    limiter = RateLimiter(max_requests=rate_limit, window_seconds=60)

    if app.config.get("SKIP_MODEL_LOAD"):
        model, capabilities, load_error = None, None, "Model loading skipped by configuration."
    elif "PRELOADED_MODEL" in app.config:
        model = app.config["PRELOADED_MODEL"]
        capabilities = inspect_model_capabilities(model, CLASS_NAMES) if model is not None else None
        load_error = None if model is not None else "No model loaded."
    else:
        model, capabilities, load_error = _load_keras_model(app.config["MODEL_PATH"])

    app.extensions["ml_state"] = {
        "model": model,
        "capabilities": capabilities,
        "load_error": load_error,
    }

    @app.before_request
    def _enforce_rate_limit():
        if request.path in ("/health", "/ready"):
            return None
        client_ip = request.headers.get("X-Forwarded-For", request.remote_addr or "unknown").split(",")[0].strip()
        if not limiter.is_allowed(client_ip):
            return jsonify({"error": "Rate limit exceeded", "message": "Too many requests. Please slow down."}), 429
        return None

    @app.errorhandler(RequestEntityTooLarge)
    def _handle_too_large(_err):
        return jsonify({"error": "Payload too large", "message": f"Maximum upload size is {max_upload_mb} MB."}), 413

    @app.route("/health", methods=["GET"])
    def health():
        state = app.extensions["ml_state"]
        caps = state["capabilities"] or {}
        gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
        gemini_configured = bool(gemini_key and gemini_key != "YOUR_GEMINI_API_KEY_HERE")
        return jsonify(
            {
                "status": "healthy",
                "model_loaded": state["model"] is not None,
                "multiclass_ready": bool(caps.get("multiclass_ready", False)),
                "model_capabilities": caps if state["model"] is not None else None,
                "model_error": state["load_error"] if state["model"] is None else caps.get("mismatch_reason"),
                "gemini_configured": gemini_configured,
                "supported_classes": CLASS_NAMES,
            }
        ), 200

    @app.route("/ready", methods=["GET"])
    def ready():
        state = app.extensions["ml_state"]
        caps = state["capabilities"] or {}
        gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
        gemini_configured = bool(gemini_key and gemini_key != "YOUR_GEMINI_API_KEY_HERE")
        is_ready = bool(caps.get("multiclass_ready")) or gemini_configured
        code = 200 if is_ready else 503
        return jsonify(
            {
                "ready": is_ready,
                "multiclass_model_ready": bool(caps.get("multiclass_ready", False)),
                "gemini_ready": gemini_configured,
            }
        ), code

    @app.route("/metadata", methods=["GET"])
    def metadata():
        lang = "hi" if request.args.get("lang") == "hi" else "en"
        return jsonify({"classes": CLASS_NAMES, "metadata": {c: INSECT_METADATA[c][lang] for c in CLASS_NAMES}}), 200

    def _run_local_prediction(image: Image.Image, lang: str, opts: Dict[str, Any]) -> Dict[str, Any]:
        state = app.extensions["ml_state"]
        mdl = state["model"]
        caps = state["capabilities"]
        if mdl is None or caps is None:
            raise RuntimeError("MODEL_UNAVAILABLE")
        if not caps.get("multiclass_ready"):
            raise ModelCapabilityError(caps.get("mismatch_reason") or "MODEL_CAPABILITY_MISMATCH")

        pred = predict_multiclass(
            mdl,
            image,
            caps,
            CLASS_NAMES,
            confidence_threshold=app.config["CONFIDENCE_THRESHOLD"],
        )
        gradcam_uri = None
        if opts.get("include_gradcam") and not pred["is_uncertain"]:
            cls_idx = CLASS_NAMES.index(pred["raw_top_class"])
            gradcam_uri = generate_gradcam_overlay_base64(mdl, image, caps, cls_idx)

        return {"prediction": pred, "gradcam_overlay": gradcam_uri}

    @app.route("/predict", methods=["POST"])
    def predict():
        try:
            image, lang, opts = _extract_image_and_options()
            res = _run_local_prediction(image, lang, opts)
            pred = res["prediction"]
            return jsonify(
                {
                    "success": True,
                    "prediction": {
                        "name": pred["predicted_class"],
                        "confidence": pred["confidence"],
                        "top_predictions": pred["top_predictions"],
                        "is_uncertain": pred["is_uncertain"],
                        "normalized_entropy": pred["normalized_entropy"],
                    },
                    "model_type": "custom_efficientnetb0",
                }
            ), 200
        except RequestEntityTooLarge:
            raise
        except ImageValidationError as exc:
            return jsonify({"error": "Invalid image", "message": str(exc)}), exc.status_code
        except RuntimeError:
            return jsonify({"error": "Model unavailable", "message": "No model is currently loaded on the server."}), 503
        except ModelCapabilityError as exc:
            return jsonify({"error": "Model capability mismatch", "message": str(exc)}), 422
        except Exception:
            logger.exception("Unhandled error in /predict")
            return jsonify({"error": "Prediction failed", "message": "Internal server error during prediction."}), 500

    @app.route("/predict-detailed", methods=["POST"])
    def predict_detailed():
        try:
            image, lang, opts = _extract_image_and_options()
            res = _run_local_prediction(image, lang, opts)
            pred = res["prediction"]

            if pred["is_uncertain"]:
                return jsonify(
                    {
                        "success": True,
                        "is_uncertain": True,
                        "is_insect": False,
                        "name": "अज्ञात / अनिश्चित छवि" if lang == "hi" else "Unknown / Uncertain Image",
                        "scientific": "N/A",
                        "family": "N/A",
                        "habitat": "N/A",
                        "harmful": "अनिश्चित" if lang == "hi" else "Uncertain",
                        "recommendation": (
                            "मॉडल को इस छवि पर पर्याप्त विश्वास नहीं है। कृपया कीट की स्पष्ट, नजदीकी फोटो लें।"
                            if lang == "hi"
                            else "Confidence is too low or image is out-of-distribution. Please capture a clearer close-up of the insect."
                        ),
                        "prevention": "",
                        "description": (
                            "छवि किसी ज्ञात कीट वर्ग से स्पष्ट रूप से मेल नहीं खाती।"
                            if lang == "hi"
                            else "The image does not match any supported insect class with sufficient confidence."
                        ),
                        "confidence": pred["confidence"],
                        "top_predictions": pred["top_predictions"],
                        "normalized_entropy": pred["normalized_entropy"],
                        "model_type": "custom_efficientnetb0",
                    }
                ), 200

            cls_name = pred["raw_top_class"]
            meta_en = get_insect_metadata(cls_name, "en", opts.get("crop"), opts.get("plant_part"))
            meta_hi = get_insect_metadata(cls_name, "hi", opts.get("crop"), opts.get("plant_part"))
            active_meta = meta_hi if lang == "hi" else meta_en

            return jsonify(
                {
                    "success": True,
                    "is_uncertain": False,
                    "is_insect": True,
                    "class_key": cls_name,
                    **active_meta,
                    "translations": {"en": meta_en, "hi": meta_hi},
                    "confidence": pred["confidence"],
                    "top_predictions": pred["top_predictions"],
                    "normalized_entropy": pred["normalized_entropy"],
                    "gradcam_overlay": res["gradcam_overlay"],
                    "model_type": "custom_efficientnetb0",
                }
            ), 200
        except RequestEntityTooLarge:
            raise
        except ImageValidationError as exc:
            return jsonify({"error": "Invalid image", "message": str(exc)}), exc.status_code
        except RuntimeError:
            return jsonify({"error": "Model unavailable", "message": "No model is currently loaded on the server."}), 503
        except ModelCapabilityError as exc:
            return jsonify({"error": "Model capability mismatch", "message": str(exc)}), 422
        except Exception:
            logger.exception("Unhandled error in /predict-detailed")
            return jsonify({"error": "Prediction failed", "message": "Internal server error during prediction."}), 500

    @app.route("/predict-gemini", methods=["POST"])
    def predict_gemini():
        try:
            image, lang, opts = _extract_image_and_options()
            b64 = _image_to_jpeg_base64(image)
            result = identify_with_gemini(
                b64,
                lang=lang,
                crop=opts.get("crop"),
                plant_part=opts.get("plant_part"),
            )
            return jsonify({"success": True, **result}), 200
        except RequestEntityTooLarge:
            raise
        except ImageValidationError as exc:
            return jsonify({"error": "Invalid image", "message": str(exc)}), exc.status_code
        except GeminiServiceError as exc:
            return jsonify({"error": exc.code, "message": str(exc)}), exc.status_code
        except Exception:
            logger.exception("Unhandled error in /predict-gemini")
            return jsonify({"error": "Gemini identification failed", "message": "Internal server error."}), 500

    @app.route("/analyze", methods=["POST"])
    def analyze():
        """Unified analysis endpoint: uses verified multiclass model when ready, or server-side Gemini fallback."""
        try:
            image, lang, opts = _extract_image_and_options()
            state = app.extensions["ml_state"]
            caps = state["capabilities"] or {}

            if state["model"] is not None and caps.get("multiclass_ready"):
                res = _run_local_prediction(image, lang, opts)
                pred = res["prediction"]
                if pred["is_uncertain"]:
                    return jsonify(
                        {
                            "success": True,
                            "is_uncertain": True,
                            "is_insect": False,
                            "name": "अज्ञात / अनिश्चित छवि" if lang == "hi" else "Unknown / Uncertain Image",
                            "scientific": "N/A",
                            "family": "N/A",
                            "habitat": "N/A",
                            "harmful": "अनिश्चित" if lang == "hi" else "Uncertain",
                            "recommendation": (
                                "छवि स्पष्ट नहीं है या यह ज्ञात कीट नहीं है। कृपया स्पष्ट फोटो के साथ पुनः प्रयास करें।"
                                if lang == "hi"
                                else "Confidence is too low or image is unrelated. Please try again with a clearer insect photo."
                            ),
                            "prevention": "",
                            "description": (
                                "पर्याप्त विश्वास के साथ किसी कीट की पहचान नहीं हो सकी।"
                                if lang == "hi"
                                else "Could not confidently match this image to any supported insect class."
                            ),
                            "confidence": pred["confidence"],
                            "top_predictions": pred["top_predictions"],
                            "normalized_entropy": pred["normalized_entropy"],
                            "model_type": "custom_efficientnetb0",
                        }
                    ), 200

                cls_name = pred["raw_top_class"]
                meta_en = get_insect_metadata(cls_name, "en", opts.get("crop"), opts.get("plant_part"))
                meta_hi = get_insect_metadata(cls_name, "hi", opts.get("crop"), opts.get("plant_part"))
                active_meta = meta_hi if lang == "hi" else meta_en
                return jsonify(
                    {
                        "success": True,
                        "is_uncertain": False,
                        "is_insect": True,
                        "class_key": cls_name,
                        **active_meta,
                        "translations": {"en": meta_en, "hi": meta_hi},
                        "confidence": pred["confidence"],
                        "top_predictions": pred["top_predictions"],
                        "normalized_entropy": pred["normalized_entropy"],
                        "gradcam_overlay": res["gradcam_overlay"],
                        "model_type": "custom_efficientnetb0",
                    }
                ), 200

            # Local model is missing or binary-only; use server-side Gemini Vision API
            b64 = _image_to_jpeg_base64(image)
            gemini_res = identify_with_gemini(
                b64,
                lang=lang,
                crop=opts.get("crop"),
                plant_part=opts.get("plant_part"),
            )
            gemini_res["local_model_note"] = caps.get("mismatch_reason") or state.get("load_error")
            return jsonify({"success": True, **gemini_res}), 200
        except RequestEntityTooLarge:
            raise
        except ImageValidationError as exc:
            return jsonify({"error": "Invalid image", "message": str(exc)}), exc.status_code
        except GeminiServiceError as exc:
            return jsonify({"error": exc.code, "message": str(exc)}), exc.status_code
        except Exception:
            logger.exception("Unhandled error in /analyze")
            return jsonify({"error": "Analysis failed", "message": "Internal server error."}), 500

    return app


app = create_app()

if __name__ == "__main__":
    debug_enabled = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    port = int(os.environ.get("PORT", "5000"))
    host = os.environ.get("HOST", "0.0.0.0")
    logger.info("Starting AgriPest Flask server on %s:%s (debug=%s)", host, port, debug_enabled)
    app.run(debug=debug_enabled, host=host, port=port)
