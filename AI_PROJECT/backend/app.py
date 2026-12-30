"""AgriPest Flask Backend API with hardened validation, model verification, and Gemini proxy."""

from collections import defaultdict, deque
import io
import logging
import os
import threading
import time
from typing import Any, Deque, Dict, Optional, Tuple

from flask import Flask, Response, jsonify, request, send_from_directory
from flask_cors import CORS
from PIL import Image
from werkzeug.exceptions import RequestEntityTooLarge

from gemini_service import (
    GeminiServiceError,
    ask_agricultural_assistant_with_gemini,
    assess_weather_pest_risk_with_gemini,
    generate_treatment_advice_with_gemini,
    identify_crop_disease_with_gemini,
    identify_with_gemini,
)
from insect_metadata import CLASS_NAMES, INSECT_METADATA, get_insect_metadata
from ml_pipeline import (
    ImageValidationError,
    decode_base64_image,
    generate_gradcam_overlay_base64,
    inspect_model_capabilities,
    load_class_names,
    predict_multiclass,
    validate_and_load_image,
)
from storage import PersistentStore, StorageError
from weather_service import SUPPORTED_WEATHER_CROPS, WeatherServiceError, get_weather_for_location

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("agripest.backend")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CLASS_NAMES_PATH = os.path.join(BASE_DIR, "class_names.json")
MODEL_CLASS_NAMES = load_class_names(DEFAULT_CLASS_NAMES_PATH, CLASS_NAMES)
DEFAULT_CANDIDATE_MODEL_PATH = os.path.normpath(
    os.path.join(BASE_DIR, "..", "best_efficientnetb0_multiclass_candidate.keras")
)
DEFAULT_MODEL_PATH = DEFAULT_CANDIDATE_MODEL_PATH
FRONTEND_DIR = os.path.normpath(os.path.join(BASE_DIR, "..", "ai"))
SAFE_FRONTEND_FILES = {
    "index.html",
    "styles.css",
    "script.js",
    "config.js",
    "manifest.webmanifest",
    "offline.html",
    "sw.js",
}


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


def _download_model_if_configured(model_path: str) -> None:
    """Optionally download the 10-class model to MODEL_PATH once at startup if MODEL_DOWNLOAD_URL is set."""
    download_url = os.environ.get("MODEL_DOWNLOAD_URL", "").strip()
    if not download_url or not model_path or os.path.exists(model_path):
        return
    import urllib.request

    parent = os.path.dirname(os.path.abspath(model_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{model_path}.download.tmp"
    logger.info("Downloading 10-class model to %s ...", model_path)
    try:
        urllib.request.urlretrieve(download_url, tmp_path)
        os.replace(tmp_path, model_path)
        logger.info("Downloaded 10-class model successfully.")
    except Exception as exc:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        logger.warning("Failed to download model from MODEL_DOWNLOAD_URL: %s", type(exc).__name__)


def _load_keras_model(
    model_path: str, class_names: Optional[list] = None
) -> Tuple[Optional[Any], Optional[Dict[str, Any]], Optional[str]]:
    """Load Keras model and inspect its architecture/capabilities."""
    expected_classes = class_names or MODEL_CLASS_NAMES
    _download_model_if_configured(model_path)
    if not model_path or not os.path.exists(model_path):
        msg = f"Model file not found at {os.path.basename(model_path or '')}"
        logger.warning("Model file not found at %s", model_path)
        return None, None, msg

    try:
        import inspect
        import keras

        for init_name in ("VarianceScaling", "GlorotUniform", "GlorotNormal", "HeNormal", "HeUniform"):
            init_cls = getattr(getattr(keras, "initializers", None), init_name, None)
            if init_cls is not None:
                sig = inspect.signature(init_cls.__init__)
                if "input_axes" not in sig.parameters:
                    orig_init = init_cls.__init__

                    def _make_compat_init(fn):
                        def _compat_init(self, *args, **kwargs):
                            kwargs.pop("input_axes", None)
                            kwargs.pop("output_axes", None)
                            return fn(self, *args, **kwargs)
                        return _compat_init

                    init_cls.__init__ = _make_compat_init(orig_init)

        bn_cls = getattr(getattr(keras, "layers", None), "BatchNormalization", None)
        if bn_cls is not None:
            bn_sig = inspect.signature(bn_cls.__init__)
            if "renorm" not in bn_sig.parameters:
                orig_bn_init = bn_cls.__init__

                def _compat_bn_init(self, *args, **kwargs):
                    kwargs.pop("renorm", None)
                    kwargs.pop("renorm_clipping", None)
                    kwargs.pop("renorm_momentum", None)
                    return orig_bn_init(self, *args, **kwargs)

                bn_cls.__init__ = _compat_bn_init

        dense_cls = getattr(getattr(keras, "layers", None), "Dense", None)
        if dense_cls is not None:
            dense_sig = inspect.signature(dense_cls.__init__)
            if "quantization_config" not in dense_sig.parameters:
                orig_dense_init = dense_cls.__init__

                def _compat_dense_init(self, *args, **kwargs):
                    kwargs.pop("quantization_config", None)
                    return orig_dense_init(self, *args, **kwargs)

                dense_cls.__init__ = _compat_dense_init

        loaded = keras.models.load_model(model_path, compile=False)
        caps = inspect_model_capabilities(loaded, expected_classes)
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


def _image_to_jpeg_bytes(image: Image.Image, max_dim: int = 1024) -> bytes:
    """Encode a validated PIL RGB image to JPEG bytes for persistent storage and Gemini requests."""
    img = image.copy()
    if img.width > max_dim or img.height > max_dim:
        img.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _image_to_jpeg_base64(image: Image.Image, max_dim: int = 1024) -> str:
    """Encode a validated PIL RGB image to base64 JPEG for backend Gemini requests."""
    import base64

    return base64.b64encode(_image_to_jpeg_bytes(image, max_dim=max_dim)).decode("ascii")


def create_app(test_config: Optional[Dict[str, Any]] = None) -> Flask:
    """Application factory for development, WSGI production, and unit tests."""
    app = Flask(__name__)

    max_upload_mb = int(os.environ.get("MAX_UPLOAD_MB", "10"))
    app.config["MAX_CONTENT_LENGTH"] = max_upload_mb * 1024 * 1024
    app.config["MODEL_PATH"] = os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH)
    app.config["CONFIDENCE_THRESHOLD"] = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.60"))
    app.config["VERIFY_NON_INSECT_WITH_GEMINI"] = (
        os.environ.get("VERIFY_NON_INSECT_WITH_GEMINI", "true").lower() == "true"
    )
    app.config["CLASS_NAMES"] = MODEL_CLASS_NAMES

    if test_config:
        app.config.update(test_config)

    active_class_names = list(app.config["CLASS_NAMES"])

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
        capabilities = inspect_model_capabilities(model, active_class_names) if model is not None else None
        load_error = None if model is not None else "No model loaded."
    else:
        model, capabilities, load_error = _load_keras_model(app.config["MODEL_PATH"], active_class_names)

    app.extensions["ml_state"] = {
        "model": model,
        "capabilities": capabilities,
        "load_error": load_error,
        "class_names": active_class_names,
    }
    store = PersistentStore(
        data_dir=app.config.get("DATA_DIR"),
        db_path=app.config.get("DB_PATH"),
    )
    app.extensions["store"] = store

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

    def _is_gemini_configured() -> bool:
        gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
        return bool(gemini_key and gemini_key != "YOUR_GEMINI_API_KEY_HERE")

    @app.route("/health", methods=["GET"])
    def health():
        state = app.extensions["ml_state"]
        caps = state["capabilities"] or {}
        gemini_configured = _is_gemini_configured()
        return jsonify(
            {
                "status": "healthy",
                "model_loaded": state["model"] is not None,
                "model_file": os.path.basename(app.config["MODEL_PATH"]) if app.config.get("MODEL_PATH") else None,
                "multiclass_ready": bool(caps.get("multiclass_ready", False)),
                "model_capabilities": caps if state["model"] is not None else None,
                "model_error": state["load_error"] if state["model"] is None else caps.get("mismatch_reason"),
                "gemini_configured": gemini_configured,
                "supported_classes": state["class_names"],
            }
        ), 200

    @app.route("/ready", methods=["GET"])
    def ready():
        state = app.extensions["ml_state"]
        caps = state["capabilities"] or {}
        gemini_configured = _is_gemini_configured()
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
        cnames = app.extensions["ml_state"]["class_names"]
        return jsonify({"classes": cnames, "metadata": {c: INSECT_METADATA[c][lang] for c in cnames}}), 200

    def _run_local_prediction(image: Image.Image, lang: str, opts: Dict[str, Any]) -> Dict[str, Any]:
        state = app.extensions["ml_state"]
        mdl = state["model"]
        caps = state["capabilities"]
        cnames = state["class_names"]
        if mdl is None or caps is None:
            raise RuntimeError("MODEL_UNAVAILABLE")
        if not caps.get("multiclass_ready"):
            raise ModelCapabilityError(caps.get("mismatch_reason") or "MODEL_CAPABILITY_MISMATCH")

        pred = predict_multiclass(
            mdl,
            image,
            caps,
            cnames,
            confidence_threshold=app.config["CONFIDENCE_THRESHOLD"],
        )
        gradcam_uri = None
        if opts.get("include_gradcam") and not pred["is_uncertain"]:
            cls_idx = cnames.index(pred["raw_top_class"])
            gradcam_uri = generate_gradcam_overlay_base64(mdl, image, caps, cls_idx)

        return {"prediction": pred, "gradcam_overlay": gradcam_uri}

    def _build_uncertain_payload(
        lang: str,
        pred: Dict[str, Any],
        verification_status: str = "uncertain",
        verification_failed: bool = False,
    ) -> Dict[str, Any]:
        en_block = {
            "name": "Uncertain Identification (Verification Unavailable)"
            if verification_failed
            else "Unknown / Uncertain Image",
            "scientific": "N/A",
            "family": "N/A",
            "habitat": "N/A",
            "harmful": "Uncertain / N/A",
            "status_code": "unknown",
            "recommendation": (
                "Automatic insect verification is temporarily unavailable. Please retry in a moment."
                if verification_failed
                else "Confidence is too low or the image is out-of-distribution. Please capture a clearer close-up of the insect."
            ),
            "prevention": "",
            "description": (
                "Local prediction could not be verified as an insect because the verification service failed."
                if verification_failed
                else "The image does not match any supported insect class with sufficient confidence."
            ),
        }
        hi_block = {
            "name": "अनिश्चित पहचान (सत्यापन उपलब्ध नहीं)"
            if verification_failed
            else "अज्ञात / अनिश्चित छवि",
            "scientific": "N/A",
            "family": "N/A",
            "habitat": "N/A",
            "harmful": "अनिश्चित / लागू नहीं",
            "status_code": "unknown",
            "recommendation": (
                "स्वचालित कीट सत्यापन सेवा अस्थायी रूप से अनुपलब्ध है। कृपया थोड़ी देर बाद पुनः प्रयास करें।"
                if verification_failed
                else "मॉडल को इस छवि पर पर्याप्त विश्वास नहीं है। कृपया कीट की स्पष्ट, नजदीकी फोटो लें।"
            ),
            "prevention": "",
            "description": (
                "सत्यापन सेवा विफल होने के कारण इस छवि की कीट के रूप में पुष्टि नहीं हो सकी।"
                if verification_failed
                else "छवि किसी ज्ञात कीट वर्ग से स्पष्ट रूप से मेल नहीं खाती।"
            ),
        }
        active = hi_block if lang == "hi" else en_block
        return {
            "success": True,
            "is_uncertain": True,
            "is_insect": False,
            "verification_status": verification_status,
            **active,
            "translations": {"en": en_block, "hi": hi_block},
            "confidence": pred["confidence"],
            "top_predictions": pred["top_predictions"],
            "normalized_entropy": pred["normalized_entropy"],
            "model_type": "custom_efficientnetb0",
        }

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
                return jsonify(_build_uncertain_payload(lang, pred, verification_status="uncertain")), 200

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
                jpeg_bytes = _image_to_jpeg_bytes(image)
                import base64 as _b64

                gemini_configured = _is_gemini_configured()
                verify_non_insect = bool(app.config.get("VERIFY_NON_INSECT_WITH_GEMINI", True))

                def _persist_and_return(payload: Dict[str, Any]) -> Tuple[Response, int]:
                    try:
                        saved = store.save_identification(
                            result=payload,
                            image_bytes=jpeg_bytes,
                            image_format="JPEG",
                            crop=opts.get("crop"),
                            plant_part=opts.get("plant_part"),
                            lang=lang,
                        )
                        payload["record_id"] = saved["id"]
                        payload["image_url"] = saved["image_url"]
                    except StorageError as exc:
                        logger.warning("Could not persist /analyze record: %s", exc)
                    return jsonify(payload), 200

                if not pred["is_uncertain"]:
                    gemini_verified = False
                    if gemini_configured and verify_non_insect:
                        try:
                            g_res = identify_with_gemini(
                                _b64.b64encode(jpeg_bytes).decode("ascii"),
                                lang=lang,
                                crop=opts.get("crop"),
                                plant_part=opts.get("plant_part"),
                            )
                            if g_res.get("is_insect") is False:
                                g_res["verification_status"] = "verified_non_insect"
                                g_res["is_verified_insect"] = False
                                g_res["is_uncertain"] = False
                                g_res["top_predictions"] = []
                                g_res["model_type"] = "hybrid_efficientnetb0_gemini_verified"
                                return _persist_and_return({"success": True, **g_res})
                            gemini_verified = True
                        except GeminiServiceError as exc:
                            logger.warning("Gemini verification failed on confident prediction: %s", exc)
                            return _persist_and_return(
                                _build_uncertain_payload(
                                    lang,
                                    pred,
                                    verification_status="uncertain_verification_failed",
                                    verification_failed=True,
                                )
                            )

                    cls_name = pred["raw_top_class"]
                    meta_en = get_insect_metadata(cls_name, "en", opts.get("crop"), opts.get("plant_part"))
                    meta_hi = get_insect_metadata(cls_name, "hi", opts.get("crop"), opts.get("plant_part"))
                    if not gemini_verified:
                        unverified_en = (
                            "Unverified local CNN match (Gemini non-insect verification unavailable; "
                            "non-insect images cannot be ruled out)."
                        )
                        unverified_hi = (
                            "असत्यापित लोकल CNN मिलान (Gemini गैर-कीट सत्यापन उपलब्ध नहीं है; "
                            "गैर-कीट छवियों की संभावना से इंकार नहीं किया जा सकता)।"
                        )
                        meta_en = {
                            **meta_en,
                            "verification_notice": unverified_en,
                            "description": f"{unverified_en} {meta_en.get('description', '')}".strip(),
                        }
                        meta_hi = {
                            **meta_hi,
                            "verification_notice": unverified_hi,
                            "description": f"{unverified_hi} {meta_hi.get('description', '')}".strip(),
                        }
                    active_meta = meta_hi if lang == "hi" else meta_en
                    return _persist_and_return(
                        {
                            "success": True,
                            "is_uncertain": False,
                            "is_insect": True,
                            "is_verified_insect": gemini_verified,
                            "verification_status": (
                                "recognized_insect" if gemini_verified else "unverified_local_prediction"
                            ),
                            "gemini_verified": gemini_verified,
                            "class_key": cls_name,
                            **active_meta,
                            "translations": {"en": meta_en, "hi": meta_hi},
                            "confidence": pred["confidence"],
                            "top_predictions": pred["top_predictions"],
                            "normalized_entropy": pred["normalized_entropy"],
                            "gradcam_overlay": res["gradcam_overlay"],
                            "model_type": "custom_efficientnetb0",
                        }
                    )

                # Local prediction is uncertain / low-confidence -> verify/fallback via Gemini if configured
                if gemini_configured:
                    try:
                        g_res = identify_with_gemini(
                            _b64.b64encode(jpeg_bytes).decode("ascii"),
                            lang=lang,
                            crop=opts.get("crop"),
                            plant_part=opts.get("plant_part"),
                        )
                        if g_res.get("is_insect") is False:
                            g_res["verification_status"] = "verified_non_insect"
                            g_res["is_uncertain"] = False
                            g_res["top_predictions"] = []
                            g_res["model_type"] = "hybrid_efficientnetb0_gemini_verified"
                        else:
                            g_res["verification_status"] = "gemini_fallback_from_uncertain"
                            g_res["local_model_uncertain"] = True
                            g_res["top_predictions"] = pred["top_predictions"]
                        return _persist_and_return({"success": True, **g_res})
                    except GeminiServiceError as exc:
                        logger.warning("Gemini fallback failed on uncertain prediction: %s", exc)

                return _persist_and_return(_build_uncertain_payload(lang, pred, verification_status="uncertain"))

            # Local model is missing or binary-only; use server-side Gemini Vision API
            jpeg_bytes = _image_to_jpeg_bytes(image)
            import base64 as _b64

            gemini_res = identify_with_gemini(
                _b64.b64encode(jpeg_bytes).decode("ascii"),
                lang=lang,
                crop=opts.get("crop"),
                plant_part=opts.get("plant_part"),
            )
            gemini_res["local_model_note"] = caps.get("mismatch_reason") or state.get("load_error")
            response_payload = {"success": True, **gemini_res}
            try:
                saved = store.save_identification(
                    result=response_payload,
                    image_bytes=jpeg_bytes,
                    image_format="JPEG",
                    crop=opts.get("crop"),
                    plant_part=opts.get("plant_part"),
                    lang=lang,
                )
                response_payload["record_id"] = saved["id"]
                response_payload["image_url"] = saved["image_url"]
            except StorageError as exc:
                logger.warning("Could not persist /analyze record: %s", exc)
            return jsonify(response_payload), 200
        except RequestEntityTooLarge:
            raise
        except ImageValidationError as exc:
            return jsonify({"error": "Invalid image", "message": str(exc)}), exc.status_code
        except GeminiServiceError as exc:
            return jsonify({"error": exc.code, "message": str(exc)}), exc.status_code
        except Exception:
            logger.exception("Unhandled error in /analyze")
            return jsonify({"error": "Analysis failed", "message": "Internal server error."}), 500

    @app.route("/analyze-disease", methods=["POST"])
    def analyze_disease():
        """Dedicated Crop Disease Detection endpoint using server-side Gemini Vision (never insect CNN)."""
        try:
            image, lang, opts = _extract_image_and_options()
            jpeg_bytes = _image_to_jpeg_bytes(image)
            import base64 as _b64

            disease_res = identify_crop_disease_with_gemini(
                _b64.b64encode(jpeg_bytes).decode("ascii"),
                lang=lang,
                crop=opts.get("crop"),
                plant_part=opts.get("plant_part"),
            )
            response_payload = {"success": True, **disease_res}
            try:
                saved = store.save_identification(
                    result=response_payload,
                    image_bytes=jpeg_bytes,
                    image_format="JPEG",
                    crop=opts.get("crop") or disease_res.get("crop_name"),
                    plant_part=opts.get("plant_part"),
                    lang=lang,
                )
                response_payload["record_id"] = saved["id"]
                response_payload["image_url"] = saved["image_url"]
            except StorageError as exc:
                logger.warning("Could not persist /analyze-disease record: %s", exc)
            return jsonify(response_payload), 200
        except RequestEntityTooLarge:
            raise
        except ImageValidationError as exc:
            return jsonify({"error": "Invalid image", "message": str(exc)}), exc.status_code
        except GeminiServiceError as exc:
            return jsonify({"error": exc.code, "message": str(exc)}), exc.status_code
        except Exception:
            logger.exception("Unhandled error in /analyze-disease")
            return jsonify({"error": "Disease analysis failed", "message": "Internal server error."}), 500

    @app.route("/api/preferences", methods=["GET", "PUT"])
    def api_preferences():
        try:
            if request.method == "GET":
                return jsonify({"success": True, "preferences": store.get_preferences()}), 200
            body = request.get_json(silent=True)
            if not isinstance(body, dict):
                return jsonify({"error": "Invalid request", "message": "JSON object required."}), 400
            updated = store.update_preferences(body)
            return jsonify({"success": True, "preferences": updated}), 200
        except StorageError as exc:
            return jsonify({"error": "Storage error", "message": str(exc)}), 500

    @app.route("/api/identifications", methods=["GET", "DELETE"])
    def api_identifications():
        try:
            if request.method == "GET":
                return jsonify({"success": True, "identifications": store.list_identifications()}), 200
            deleted = store.clear_identifications()
            return jsonify({"success": True, "deleted_count": deleted}), 200
        except StorageError as exc:
            return jsonify({"error": "Storage error", "message": str(exc)}), 500

    @app.route("/api/identifications/<int:record_id>", methods=["GET", "DELETE"])
    def api_identification_item(record_id: int):
        try:
            if request.method == "GET":
                item = store.get_identification(record_id)
                if not item:
                    return jsonify({"error": "Not found", "message": "Identification record not found."}), 404
                return jsonify({"success": True, "identification": item}), 200
            removed = store.delete_identification(record_id)
            if not removed:
                return jsonify({"error": "Not found", "message": "Identification record not found."}), 404
            return jsonify({"success": True}), 200
        except StorageError as exc:
            return jsonify({"error": "Storage error", "message": str(exc)}), 500

    @app.route("/api/treatment-advice", methods=["GET", "POST"])
    def api_treatment_advice():
        try:
            if request.method == "GET":
                ident_id = request.args.get("identification_id", type=int)
                items = store.list_treatment_advice(identification_id=ident_id)
                return jsonify({"success": True, "advice_list": items}), 200

            body = request.get_json(silent=True)
            if not isinstance(body, dict):
                return jsonify({"error": "Invalid request", "message": "JSON object required."}), 400

            source_type = str(body.get("source_type") or "insect").strip().lower()
            if source_type not in {"insect", "crop_disease"}:
                return jsonify({"error": "Invalid source_type", "message": "source_type must be 'insect' or 'crop_disease'."}), 400

            target_name = str(body.get("target_name") or "").strip()
            is_uncertain = bool(body.get("is_uncertain", False))
            is_healthy = bool(body.get("is_healthy", False))
            if not target_name and not is_uncertain and not is_healthy:
                return jsonify({"error": "Missing target_name", "message": "Pest or disease target_name is required."}), 400

            lang = "hi" if str(body.get("lang") or "en").strip().lower() == "hi" else "en"
            raw_conf = body.get("confidence")
            conf_val = None
            if raw_conf is not None and raw_conf != "":
                try:
                    conf_val = float(raw_conf)
                    if conf_val > 1.0 and conf_val <= 100.0:
                        conf_val = conf_val / 100.0
                except (TypeError, ValueError):
                    return jsonify({"error": "Invalid confidence", "message": "confidence must be numeric."}), 400

            ident_id = body.get("identification_id")
            if ident_id is not None and ident_id != "":
                try:
                    ident_id = int(ident_id)
                except (TypeError, ValueError):
                    return jsonify({"error": "Invalid identification_id", "message": "identification_id must be an integer."}), 400
            else:
                ident_id = None

            advice_res = generate_treatment_advice_with_gemini(
                source_type=source_type,
                target_name=target_name,
                crop=body.get("crop"),
                plant_part=body.get("plant_part"),
                severity=body.get("severity"),
                symptoms=body.get("symptoms"),
                analysis_details=body.get("analysis_details"),
                confidence=conf_val,
                is_uncertain=is_uncertain,
                is_healthy=is_healthy,
                is_insect=body.get("is_insect"),
                is_plant=body.get("is_plant"),
                lang=lang,
            )

            saved_record = None
            try:
                saved_record = store.save_treatment_advice(
                    advice=advice_res,
                    identification_id=ident_id,
                    source_type=source_type,
                    crop=body.get("crop"),
                    target_name=target_name or ("Healthy Crop" if is_healthy else "Uncertain"),
                    severity=body.get("severity"),
                    lang=lang,
                    is_uncertain=bool(advice_res.get("is_uncertain")),
                    is_healthy=bool(advice_res.get("is_healthy")),
                )
            except StorageError as exc:
                logger.warning("Could not persist treatment advice: %s", exc)

            return jsonify(
                {
                    "success": True,
                    "advice_id": saved_record["id"] if saved_record else None,
                    "identification_id": ident_id,
                    "source_type": source_type,
                    "target_name": target_name or ("Healthy Crop" if is_healthy else "Uncertain"),
                    "crop": str(body.get("crop") or "").strip(),
                    "severity": str(body.get("severity") or "").strip(),
                    **advice_res,
                }
            ), 200
        except GeminiServiceError as exc:
            return jsonify({"error": exc.code, "message": str(exc)}), exc.status_code
        except StorageError as exc:
            return jsonify({"error": "Storage error", "message": str(exc)}), 500
        except Exception:
            logger.exception("Unhandled error in /api/treatment-advice")
            return jsonify({"error": "Advice generation failed", "message": "Internal server error."}), 500

    @app.route("/api/treatment-advice/<int:advice_id>", methods=["GET", "DELETE"])
    def api_treatment_advice_item(advice_id: int):
        try:
            if request.method == "GET":
                item = store.get_treatment_advice(advice_id)
                if not item:
                    return jsonify({"error": "Not found", "message": "Treatment advice record not found."}), 404
                return jsonify({"success": True, "advice_record": item}), 200
            removed = store.delete_treatment_advice(advice_id)
            if not removed:
                return jsonify({"error": "Not found", "message": "Treatment advice record not found."}), 404
            return jsonify({"success": True}), 200
        except StorageError as exc:
            return jsonify({"error": "Storage error", "message": str(exc)}), 500

    @app.route("/api/weather-risk", methods=["GET", "POST"])
    def api_weather_risk():
        try:
            if request.method == "GET":
                return jsonify({"success": True, "alerts": store.list_weather_alerts()}), 200

            body = request.get_json(silent=True)
            if not isinstance(body, dict):
                return jsonify({"error": "Invalid request", "message": "JSON object required."}), 400

            crop = str(body.get("crop") or "").strip()
            if not crop:
                return jsonify({"error": "Missing crop", "message": "Please select a crop for pest risk assessment."}), 400
            if crop not in SUPPORTED_WEATHER_CROPS:
                return jsonify(
                    {
                        "error": "Unsupported crop",
                        "message": f"Supported crops: {', '.join(SUPPORTED_WEATHER_CROPS)}.",
                    }
                ), 400

            lang = "hi" if str(body.get("lang") or "en").strip().lower() == "hi" else "en"
            location_name = str(body.get("location") or "").strip() or None
            lat_raw = body.get("latitude")
            lon_raw = body.get("longitude")
            lat_val = None
            lon_val = None
            if lat_raw is not None and lon_raw is not None and lat_raw != "" and lon_raw != "":
                try:
                    lat_val = float(lat_raw)
                    lon_val = float(lon_raw)
                except (TypeError, ValueError):
                    return jsonify({"error": "Invalid coordinates", "message": "Latitude and longitude must be numeric."}), 400

            weather_data = get_weather_for_location(
                location_name=location_name,
                latitude=lat_val,
                longitude=lon_val,
            )

            gemini_available = True
            gemini_error = None
            try:
                assessment = assess_weather_pest_risk_with_gemini(weather_data, crop=crop, lang=lang)
            except GeminiServiceError as exc:
                gemini_available = False
                gemini_error = exc.code
                en_unavail = {
                    "risk_level": "Uncertain",
                    "risk_code": "uncertain",
                    "summary": f"Live weather retrieved, but AI risk assessment is currently unavailable ({exc.code}).",
                    "potential_risks": ["Uncertain — AI risk assessment is temporarily unavailable."],
                    "contributing_weather": [
                        f"Temp {weather_data['current'].get('temperature_c')}°C, Humidity {weather_data['current'].get('humidity_pct')}%"
                    ],
                    "preventive_actions": ["Continue routine field scouting based on observed humidity and rainfall."],
                    "monitoring_recommendations": ["Inspect crop leaves directly in the field."],
                    "when_to_consult_expert": "Consult your local Krishi Vigyan Kendra (KVK) if symptoms appear.",
                    "disclaimer": "Weather data is live from Open-Meteo (CC BY 4.0); AI risk interpretation is unavailable.",
                }
                hi_unavail = {
                    "risk_level": "अनिश्चित",
                    "risk_code": "uncertain",
                    "summary": f"लाइव मौसम डेटा प्राप्त हुआ है, लेकिन AI जोखिम मूल्यांकन अभी उपलब्ध नहीं है ({exc.code})।",
                    "potential_risks": ["अनिश्चित — AI जोखिम मूल्यांकन अस्थायी रूप से अनुपलब्ध है।"],
                    "contributing_weather": [
                        f"तापमान {weather_data['current'].get('temperature_c')}°C, नमी {weather_data['current'].get('humidity_pct')}%"
                    ],
                    "preventive_actions": ["नमी और वर्षा के अनुसार खेत का नियमित निरीक्षण जारी रखें।"],
                    "monitoring_recommendations": ["खेत में पत्तियों की सीधे जांच करें।"],
                    "when_to_consult_expert": "लक्षण दिखने पर स्थानीय कृषि विज्ञान केंद्र (KVK) से संपर्क करें।",
                    "disclaimer": "मौसम डेटा Open-Meteo (CC BY 4.0) से लाइव है; AI विश्लेषण अनुपलब्ध है।",
                }
                active = hi_unavail if lang == "hi" else en_unavail
                assessment = {
                    "advisory_status": "gemini_unavailable",
                    **active,
                    "translations": {"en": en_unavail, "hi": hi_unavail},
                    "model_type": "weather_only_fallback",
                }

            saved_alert = None
            try:
                saved_alert = store.save_weather_alert(weather_data, assessment, crop=crop, lang=lang)
            except StorageError as exc:
                logger.warning("Could not persist weather alert: %s", exc)

            return jsonify(
                {
                    "success": True,
                    "alert_id": saved_alert["id"] if saved_alert else None,
                    "deduplicated": bool(saved_alert.get("deduplicated")) if saved_alert else False,
                    "crop": crop,
                    "gemini_available": gemini_available,
                    "gemini_error": gemini_error,
                    "weather": weather_data,
                    "assessment": assessment,
                }
            ), 200
        except WeatherServiceError as exc:
            return jsonify({"error": exc.code, "message": str(exc)}), exc.status_code
        except StorageError as exc:
            return jsonify({"error": "Storage error", "message": str(exc)}), 500
        except Exception:
            logger.exception("Unhandled error in /api/weather-risk")
            return jsonify({"error": "Weather risk failed", "message": "Internal server error."}), 500

    @app.route("/api/weather-risk/<int:alert_id>", methods=["GET", "DELETE"])
    def api_weather_risk_item(alert_id: int):
        try:
            if request.method == "GET":
                item = store.get_weather_alert(alert_id)
                if not item:
                    return jsonify({"error": "Not found", "message": "Weather alert record not found."}), 404
                return jsonify({"success": True, "alert": item}), 200
            removed = store.delete_weather_alert(alert_id)
            if not removed:
                return jsonify({"error": "Not found", "message": "Weather alert record not found."}), 404
            return jsonify({"success": True}), 200
        except StorageError as exc:
            return jsonify({"error": "Storage error", "message": str(exc)}), 500

    @app.route("/api/assistant", methods=["GET", "POST", "DELETE"])
    def api_assistant():
        try:
            if request.method == "GET":
                return jsonify({"success": True, "messages": store.list_assistant_messages()}), 200
            if request.method == "DELETE":
                deleted = store.clear_assistant_messages()
                return jsonify({"success": True, "deleted_count": deleted}), 200

            body = request.get_json(silent=True)
            if not isinstance(body, dict):
                return jsonify({"error": "Invalid request", "message": "JSON object required."}), 400

            question = str(body.get("question") or "").strip()
            if not question:
                return jsonify({"error": "EMPTY_QUESTION", "message": "Please enter or speak a question first."}), 400
            if len(question) > 1500:
                return jsonify({"error": "QUESTION_TOO_LONG", "message": "Question must be 1500 characters or fewer."}), 400

            lang = "hi" if str(body.get("lang") or "en").strip().lower() == "hi" else "en"
            ctx = body.get("context") if isinstance(body.get("context"), dict) else None
            history = body.get("history") if isinstance(body.get("history"), list) else None

            reply = ask_agricultural_assistant_with_gemini(
                question=question,
                lang=lang,
                context=ctx,
                history=history,
            )

            ctx_summary = ""
            if isinstance(ctx, dict):
                parts = [str(ctx.get(k) or "").strip() for k in ("crop", "last_insect", "last_disease") if ctx.get(k)]
                ctx_summary = " · ".join(parts)

            saved_msg = None
            try:
                saved_msg = store.save_assistant_message(
                    question=question,
                    payload=reply,
                    lang=lang,
                    context_summary=ctx_summary,
                )
            except StorageError as exc:
                logger.warning("Could not persist assistant message: %s", exc)

            return jsonify(
                {
                    "success": True,
                    "message_id": saved_msg["id"] if saved_msg else None,
                    "question": question,
                    "context_summary": ctx_summary,
                    "timestamp": saved_msg["timestamp"] if saved_msg else int(time.time() * 1000),
                    **reply,
                }
            ), 200
        except GeminiServiceError as exc:
            return jsonify({"error": exc.code, "message": str(exc)}), exc.status_code
        except StorageError as exc:
            return jsonify({"error": "Storage error", "message": str(exc)}), 500
        except Exception:
            logger.exception("Unhandled error in /api/assistant")
            return jsonify({"error": "Assistant failed", "message": "Internal server error."}), 500

    @app.route("/api/assistant/<int:msg_id>", methods=["DELETE"])
    def api_assistant_item(msg_id: int):
        try:
            removed = store.delete_assistant_message(msg_id)
            if not removed:
                return jsonify({"error": "Not found", "message": "Assistant message not found."}), 404
            return jsonify({"success": True}), 200
        except StorageError as exc:
            return jsonify({"error": "Storage error", "message": str(exc)}), 500

    @app.route("/api/identifications/sync", methods=["POST"])
    def api_identifications_sync():
        """Safely migrate existing browser IndexedDB records into SQLite without duplicates."""
        try:
            body = request.get_json(silent=True)
            records = body.get("records") if isinstance(body, dict) else None
            if not isinstance(records, list):
                return jsonify({"error": "Invalid request", "message": "'records' list required."}), 400
            synced = []
            for item in records:
                if not isinstance(item, dict) or not isinstance(item.get("result"), dict):
                    continue
                img_bytes = None
                thumb = item.get("thumbnail")
                if isinstance(thumb, str) and thumb.startswith("data:image/"):
                    try:
                        img_bytes = decode_base64_image(thumb)
                    except ImageValidationError:
                        img_bytes = None
                uid = str(item.get("client_uid") or f"idb:{item.get('id', '')}:{item.get('timestamp', 0)}")
                saved = store.save_identification(
                    result=item["result"],
                    image_bytes=img_bytes,
                    image_format="JPEG",
                    crop=item.get("crop", ""),
                    plant_part=item.get("plant_part", ""),
                    lang=item.get("lang", "en"),
                    created_at_ms=item.get("timestamp"),
                    client_uid=uid,
                )
                synced.append(saved)
            return jsonify({"success": True, "synced_count": len(synced), "identifications": store.list_identifications()}), 200
        except StorageError as exc:
            return jsonify({"error": "Storage error", "message": str(exc)}), 500

    @app.route("/api/uploads/<path:filename>", methods=["GET"])
    def api_uploads(filename: str):
        safe_name = os.path.basename(filename)
        local_file = store.uploads_dir / safe_name
        if local_file.is_file():
            return send_from_directory(str(store.uploads_dir), safe_name)
        img_bytes = store.get_image_bytes(safe_name)
        if img_bytes is not None:
            ext = os.path.splitext(safe_name)[1].lower()
            mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp", ".bmp": "image/bmp", ".gif": "image/gif"}
            return Response(img_bytes, mimetype=mime_map.get(ext, "image/jpeg"))
        return jsonify({"error": "Not found", "message": "Uploaded image not found."}), 404

    @app.route("/api/data/export", methods=["GET"])
    def api_data_export():
        try:
            fmt = request.args.get("format", "json").lower()
            if fmt == "zip":
                zip_bytes = store.export_zip_bytes()
                return Response(
                    zip_bytes,
                    mimetype="application/zip",
                    headers={"Content-Disposition": "attachment; filename=agripest-backup.zip"},
                )
            return jsonify({"success": True, **store.export_all()}), 200
        except StorageError as exc:
            return jsonify({"error": "Storage error", "message": str(exc)}), 500

    @app.route("/api/data/import", methods=["POST"])
    def api_data_import():
        try:
            if request.content_type and "multipart/form-data" in request.content_type:
                if "file" not in request.files:
                    return jsonify({"error": "Invalid request", "message": "No file uploaded in 'file' field."}), 400
                uploaded = request.files["file"]
                raw_bytes = uploaded.read()
                if (uploaded.filename or "").lower().endswith(".zip") or raw_bytes[:2] == b"PK":
                    summary = store.import_zip_bytes(raw_bytes)
                else:
                    import json as _json

                    summary = store.import_bundle(_json.loads(raw_bytes.decode("utf-8")))
                return jsonify({"success": True, **summary, "preferences": store.get_preferences()}), 200

            body = request.get_json(silent=True)
            if not isinstance(body, dict):
                return jsonify({"error": "Invalid request", "message": "JSON backup bundle or ZIP file required."}), 400
            summary = store.import_bundle(body)
            return jsonify({"success": True, **summary, "preferences": store.get_preferences()}), 200
        except (StorageError, ValueError, UnicodeDecodeError) as exc:
            return jsonify({"error": "Storage error", "message": str(exc)}), 400

    @app.route("/api/data/backup", methods=["POST"])
    def api_data_backup():
        try:
            backup_path = store.create_backup(prefix="manual")
            return jsonify({"success": True, "backup_filename": os.path.basename(backup_path)}), 200
        except StorageError as exc:
            return jsonify({"error": "Storage error", "message": str(exc)}), 500

    if os.environ.get("SERVE_FRONTEND", "true").lower() == "true" and os.path.isdir(FRONTEND_DIR):

        @app.route("/", methods=["GET"])
        def serve_index():
            return send_from_directory(FRONTEND_DIR, "index.html")

        @app.route("/<path:asset_path>", methods=["GET"])
        def serve_frontend_asset(asset_path: str):
            norm = asset_path.replace("\\", "/").lstrip("/")
            if norm in SAFE_FRONTEND_FILES or (norm.startswith("assets/") and ".." not in norm):
                return send_from_directory(FRONTEND_DIR, norm)
            return jsonify({"error": "Not found", "message": "Resource not found."}), 404

    return app


app = create_app()

if __name__ == "__main__":
    debug_enabled = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    port = int(os.environ.get("PORT", "5000"))
    host = os.environ.get("HOST", "0.0.0.0")
    logger.info("Starting AgriPest Flask server on %s:%s (debug=%s)", host, port, debug_enabled)
    app.run(debug=debug_enabled, host=host, port=port)
