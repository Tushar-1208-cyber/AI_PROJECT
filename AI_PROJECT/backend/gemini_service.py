"""Server-side Gemini Vision API integration (keeps API key off the client)."""

import json
import logging
import os
import re
from typing import Any, Dict, Optional

import requests

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
DEFAULT_TIMEOUT_SECONDS = float(os.environ.get("GEMINI_TIMEOUT_SECONDS", "25"))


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


def identify_with_gemini(
    image_base64: str,
    lang: str = "en",
    crop: Optional[str] = None,
    plant_part: Optional[str] = None,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Call Gemini API from the backend to identify an insect or flag non-insect images."""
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

    if lang == "hi":
        prompt = (
            "यह एक कृषि कीट पहचान प्रणाली है। इस छवि का विश्लेषण करें।"
            f"{crop_ctx}{part_ctx} "
            "यदि छवि में कोई कीट या मकड़ी नहीं है (या छवि बहुत धुंधली/अस्पष्ट है), तो is_insect को false रखें और name में 'Unknown / Not an Insect' लिखें। "
            "रासायनिक कीटनाशकों की खुराक (dosage) का अनुमान न लगाएं; केवल सामान्य एकीकृत कीट प्रबंधन (IPM) और स्थानीय कृषि सलाहकार से परामर्श की सिफारिश दें। "
            "केवल वैध JSON लौटाएं:\n"
            '{"is_insect": true, "name": "...", "scientific": "...", "family": "...", '
            '"habitat": "...", "harmful": "हाँ - हानिकारक / नहीं - लाभकारी / प्रजाति पर निर्भर", '
            '"recommendation": "...", "prevention": "...", "description": "..."}'
        )
    else:
        prompt = (
            "This is an agricultural pest identification system. Analyze the image."
            f"{crop_ctx}{part_ctx} "
            "If the image does NOT show an insect/arachnid or is too blurry/unrelated to identify, set is_insect to false and name to 'Unknown / Not an Insect'. "
            "Do NOT invent chemical pesticide dosages; provide safe general Integrated Pest Management (IPM) guidance and advise consulting local agricultural extension services. "
            "Return ONLY valid JSON with these keys:\n"
            '{"is_insect": true, "name": "...", "scientific": "...", "family": "...", '
            '"habitat": "...", "harmful": "Yes - Harmful / No - Beneficial / Variable", '
            '"recommendation": "...", "prevention": "...", "description": "..."}'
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
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1024},
    }

    try:
        resp = requests.post(
            url,
            headers={"Content-Type": "application/json", "x-goog-api-key": key},
            json=payload,
            timeout=DEFAULT_TIMEOUT_SECONDS,
        )
    except requests.Timeout as exc:
        raise GeminiServiceError("Gemini API request timed out.", status_code=504, code="GEMINI_TIMEOUT") from exc
    except requests.RequestException as exc:
        logger.warning("Gemini network error: %s", type(exc).__name__)
        raise GeminiServiceError("Failed to reach Gemini API.", status_code=502, code="GEMINI_NETWORK_ERROR") from exc

    if resp.status_code == 429:
        raise GeminiServiceError("Gemini API rate limit exceeded. Please try again later.", status_code=429, code="GEMINI_RATE_LIMIT")
    if resp.status_code in (400, 401, 403):
        raise GeminiServiceError("Gemini API rejected the server credentials or request.", status_code=502, code="GEMINI_AUTH_ERROR")
    if not resp.ok:
        raise GeminiServiceError(f"Gemini API returned status {resp.status_code}.", status_code=502, code="GEMINI_UPSTREAM_ERROR")

    try:
        body = resp.json()
        text = body["candidates"][0]["content"]["parts"][0]["text"]
        parsed = _extract_json_object(text)
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
        logger.warning("Gemini response parsing failed: %s", exc)
        raise GeminiServiceError("Invalid response format from Gemini API.", status_code=502, code="GEMINI_PARSE_ERROR") from exc

    is_insect = bool(parsed.get("is_insect", True))
    return {
        "is_insect": is_insect,
        "name": str(parsed.get("name") or ("Unknown / Not an Insect" if not is_insect else "Unknown Insect")),
        "scientific": str(parsed.get("scientific") or "N/A"),
        "family": str(parsed.get("family") or "N/A"),
        "habitat": str(parsed.get("habitat") or "N/A"),
        "harmful": str(parsed.get("harmful") or "Unknown"),
        "recommendation": str(parsed.get("recommendation") or "Consult a local agricultural extension officer."),
        "prevention": str(parsed.get("prevention") or ""),
        "description": str(parsed.get("description") or "No description available."),
        "model_type": f"gemini:{model}",
    }
