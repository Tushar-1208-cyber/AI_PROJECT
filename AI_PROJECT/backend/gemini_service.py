"""Server-side Gemini Vision API integration (keeps API key off the client)."""

import json
import logging
import os
import re
import time
from typing import Any, Dict, Optional

import requests

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
DEFAULT_TIMEOUT_SECONDS = float(os.environ.get("GEMINI_TIMEOUT_SECONDS", "25"))
MAX_TRANSIENT_RETRIES = 3
TRANSIENT_STATUS_CODES = {500, 502, 503, 504}


class GeminiServiceError(Exception):
    """Raised when Gemini API call fails or is misconfigured."""

    def __init__(self, message: str, status_code: int = 502, code: str = "GEMINI_ERROR"):
        super().__init__(message)
        self.status_code = status_code
        self.code = code


def _extract_json_object(text: str) -> Dict[str, Any]:
    """Parse JSON from model response, stripping markdown fences if present."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{[\s\S]*\}", cleaned)
    raw_json = match.group(0) if match else cleaned
    parsed = json.loads(raw_json)
    if not isinstance(parsed, dict):
        raise ValueError("Gemini response JSON must be an object.")
    return parsed


def _safe_upstream_error_detail(resp: requests.Response) -> str:
    """Extract sanitized error message from Gemini response without exposing secrets."""
    try:
        err_obj = resp.json().get("error", {})
        msg = str(err_obj.get("message") or "").strip()
        status = str(err_obj.get("status") or "").strip()
        return f"{status}: {msg}" if status and msg else (msg or status or f"HTTP {resp.status_code}")
    except Exception:
        return f"HTTP {resp.status_code}"


def identify_with_gemini(
    image_base64: str,
    lang: str = "en",
    crop: Optional[str] = None,
    plant_part: Optional[str] = None,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Call Gemini API from the backend with bounded retries for transient 503/5xx errors."""
    key = (api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")).strip()
    if not key or key == "YOUR_GEMINI_API_KEY_HERE":
        raise GeminiServiceError(
            "GEMINI_API_KEY is not configured on the server.",
            status_code=503,
            code="GEMINI_NOT_CONFIGURED",
        )

    model = (model_name or DEFAULT_GEMINI_MODEL).strip()
    crop_ctx = f" Crop context: {crop.strip()}." if crop and crop.strip() else ""
    part_ctx = f" Affected plant part: {plant_part.strip()}." if plant_part and plant_part.strip() else ""

    prompt = (
        "This is an agricultural pest identification system. Analyze the image."
        f"{crop_ctx}{part_ctx} "
        "If the image does NOT show an insect/arachnid or is too blurry/unrelated to identify, set is_insect to false, "
        "en.name to 'Unknown / Not an Insect', and hi.name to 'अज्ञात / कीट नहीं है'. "
        "Keep 'scientific' in standard Latin taxonomy (do NOT translate Latin scientific names). "
        "Do NOT invent chemical pesticide dosages; provide safe general Integrated Pest Management (IPM) guidance "
        "and advise consulting local agricultural extension services. "
        "Return ONLY a single valid JSON object containing BOTH English ('en') and Hindi ('hi') translations:\n"
        '{"is_insect": true, "scientific": "...", "status_code": "harmful|beneficial|variable|unknown", '
        '"en": {"name": "...", "family": "...", "habitat": "...", "harmful": "Yes - Harmful / No - Beneficial / Variable", "recommendation": "...", "prevention": "...", "description": "..."}, '
        '"hi": {"name": "...", "family": "...", "habitat": "...", "harmful": "हाँ - हानिकारक / नहीं - लाभकारी / प्रजाति पर निर्भर", "recommendation": "...", "prevention": "...", "description": "..."}}'
    )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": image_base64}},
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 1024,
            "responseMimeType": "application/json",
        },
    }

    resp: Optional[requests.Response] = None
    last_detail = ""
    for attempt in range(MAX_TRANSIENT_RETRIES + 1):
        try:
            resp = requests.post(
                url,
                headers={"Content-Type": "application/json", "x-goog-api-key": key},
                json=payload,
                timeout=DEFAULT_TIMEOUT_SECONDS,
            )
        except requests.Timeout as exc:
            logger.warning("Gemini API timeout (attempt %d/%d)", attempt + 1, MAX_TRANSIENT_RETRIES + 1)
            if attempt < MAX_TRANSIENT_RETRIES:
                time.sleep(2 ** attempt)
                continue
            raise GeminiServiceError("Gemini API request timed out. Please try again.", status_code=504, code="GEMINI_TIMEOUT") from exc
        except requests.RequestException as exc:
            logger.warning("Gemini network error (attempt %d/%d): %s", attempt + 1, MAX_TRANSIENT_RETRIES + 1, type(exc).__name__)
            if attempt < MAX_TRANSIENT_RETRIES:
                time.sleep(2 ** attempt)
                continue
            raise GeminiServiceError("Failed to reach Gemini API. Please try again.", status_code=502, code="GEMINI_NETWORK_ERROR") from exc

        if resp.ok:
            break

        last_detail = _safe_upstream_error_detail(resp)
        logger.warning(
            "Gemini API error status=%s (attempt %d/%d): %s",
            resp.status_code,
            attempt + 1,
            MAX_TRANSIENT_RETRIES + 1,
            last_detail,
        )

        if resp.status_code in TRANSIENT_STATUS_CODES and attempt < MAX_TRANSIENT_RETRIES:
            time.sleep(2 ** attempt)
            continue
        break

    assert resp is not None
    if resp.status_code == 429:
        raise GeminiServiceError("Gemini API rate limit exceeded. Please try again later.", status_code=429, code="GEMINI_RATE_LIMIT")
    if resp.status_code in (400, 401, 403):
        raise GeminiServiceError("Gemini API rejected the server credentials or request.", status_code=502, code="GEMINI_AUTH_ERROR")
    if resp.status_code == 503:
        raise GeminiServiceError(
            "Gemini AI service is temporarily overloaded (503). Please wait a few seconds and click Retry.",
            status_code=503,
            code="GEMINI_TEMPORARY_UNAVAILABLE",
        )
    if not resp.ok:
        raise GeminiServiceError(f"Gemini API returned status {resp.status_code}.", status_code=502, code="GEMINI_UPSTREAM_ERROR")

    try:
        body = resp.json()
        parts = body["candidates"][0]["content"]["parts"]
        text = "".join(str(p.get("text", "")) for p in parts if not p.get("thought"))
        parsed = _extract_json_object(text)
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
        logger.warning("Gemini response parsing failed: %s", exc)
        raise GeminiServiceError("Invalid response format from Gemini API.", status_code=502, code="GEMINI_PARSE_ERROR") from exc

    is_insect = bool(parsed.get("is_insect", True))
    scientific = str(parsed.get("scientific") or "N/A")
    status_code = "unknown" if not is_insect else str(parsed.get("status_code") or "").lower()

    def _build_lang_block(block: Any, fallback_block: Dict[str, Any], lang_key: str) -> Dict[str, Any]:
        src = block if isinstance(block, dict) else {}
        default_unknown = "अज्ञात / कीट नहीं है" if lang_key == "hi" else "Unknown / Not an Insect"
        default_insect = "अज्ञात कीट" if lang_key == "hi" else "Unknown Insect"
        default_rec = (
            "सटीक पहचान और प्रबंधन के लिए स्थानीय कृषि विशेषज्ञ से परामर्श करें।"
            if lang_key == "hi"
            else "Consult a local agricultural extension officer."
        )
        default_desc = "कोई विवरण उपलब्ध नहीं है।" if lang_key == "hi" else "No description available."
        if not is_insect:
            harmful_val = "अनिश्चित / लागू नहीं" if lang_key == "hi" else "Uncertain / N/A"
        else:
            harmful_val = str(src.get("harmful") or fallback_block.get("harmful") or ("अज्ञात" if lang_key == "hi" else "Unknown"))
        return {
            "name": str(src.get("name") or fallback_block.get("name") or (default_unknown if not is_insect else default_insect)),
            "scientific": scientific,
            "family": str(src.get("family") or fallback_block.get("family") or "N/A"),
            "habitat": str(src.get("habitat") or fallback_block.get("habitat") or "N/A"),
            "harmful": harmful_val,
            "status_code": status_code,
            "recommendation": str(src.get("recommendation") or fallback_block.get("recommendation") or default_rec),
            "prevention": str(src.get("prevention") or fallback_block.get("prevention") or ""),
            "description": str(src.get("description") or fallback_block.get("description") or default_desc),
        }

    # Support both bilingual {"en": ..., "hi": ...} and legacy flat JSON responses
    en_block = _build_lang_block(parsed.get("en"), parsed, "en")
    hi_block = _build_lang_block(parsed.get("hi"), en_block, "hi")
    active = hi_block if lang == "hi" else en_block

    return {
        "is_insect": is_insect,
        **active,
        "translations": {"en": en_block, "hi": hi_block},
        "model_type": f"gemini:{model}",
    }
