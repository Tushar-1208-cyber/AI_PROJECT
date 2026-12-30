"""Server-side Gemini Vision API integration (keeps API key off the client)."""

import json
import logging
import os
import re
import time
from typing import Any, Dict, Optional, Tuple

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


def _post_gemini_json(
    parts: Any,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    max_output_tokens: int = 1024,
) -> Tuple[Dict[str, Any], str]:
    """Call Gemini generateContent API with bounded retries and return (parsed_json, model_used)."""
    key = (api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")).strip()
    if not key or key == "YOUR_GEMINI_API_KEY_HERE":
        raise GeminiServiceError(
            "GEMINI_API_KEY is not configured on the server.",
            status_code=503,
            code="GEMINI_NOT_CONFIGURED",
        )

    model = (model_name or DEFAULT_GEMINI_MODEL).strip()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": max_output_tokens,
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

    return parsed, model


def _call_gemini_vision_json(
    prompt: str,
    image_base64: str,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> Tuple[Dict[str, Any], str]:
    """Call Gemini Vision API with prompt + JPEG image and return (parsed_json, model_used)."""
    return _post_gemini_json(
        parts=[
            {"text": prompt},
            {"inline_data": {"mime_type": "image/jpeg", "data": image_base64}},
        ],
        api_key=api_key,
        model_name=model_name,
        max_output_tokens=1024,
    )


def identify_with_gemini(
    image_base64: str,
    lang: str = "en",
    crop: Optional[str] = None,
    plant_part: Optional[str] = None,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Call Gemini API from the backend with bounded retries for transient 503/5xx errors."""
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

    parsed, model = _call_gemini_vision_json(prompt, image_base64, api_key=api_key, model_name=model_name)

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


def identify_crop_disease_with_gemini(
    image_base64: str,
    lang: str = "en",
    crop: Optional[str] = None,
    plant_part: Optional[str] = None,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Analyze a crop/leaf image for plant diseases using Gemini Vision (never uses insect CNN)."""
    crop_ctx = f" User-selected crop: {crop.strip()}." if crop and crop.strip() else ""
    part_ctx = f" Affected plant part: {plant_part.strip()}." if plant_part and plant_part.strip() else ""

    prompt = (
        "You are an agricultural plant pathology assistant. Analyze this crop/leaf image for plant diseases."
        f"{crop_ctx}{part_ctx} "
        "Initially supported focus crops include Tomato, Potato, Rice, Wheat, Maize, Cotton, and Chilli, "
        "though other clearly visible crops may be noted cautiously. "
        "CRITICAL SAFETY RULES:\n"
        "1. If the image does NOT show a plant, crop, leaf, stem, or fruit, OR is too blurry/ambiguous to inspect, "
        "set is_plant to false, is_healthy to false, is_uncertain to true, severity_code to 'uncertain', "
        "en.disease_name to 'Unknown / Not a Plant Image', and hi.disease_name to 'अज्ञात / पौधे की छवि नहीं है'.\n"
        "2. If the plant/leaf appears healthy with no clear disease symptoms, set is_plant to true, is_healthy to true, "
        "is_uncertain to false, severity_code to 'healthy', en.disease_name to 'Healthy Crop / No Disease Detected', "
        "and hi.disease_name to 'स्वस्थ फसल / कोई रोग नहीं दिखा'.\n"
        "3. Never invent disease names when visual evidence is insufficient; set is_uncertain to true and severity_code to 'uncertain'.\n"
        "4. Do NOT invent chemical fungicide/pesticide dosages. Give safe general IPM and diagnostic next steps "
        "(such as consulting a local agricultural extension officer / Krishi Vigyan Kendra).\n"
        "5. Keep scientific pathogen names in Latin (do not translate Latin names).\n"
        "Return ONLY a single valid JSON object with BOTH English ('en') and Hindi ('hi') translations:\n"
        '{"is_plant": true, "is_healthy": false, "is_uncertain": false, '
        '"severity_code": "low|moderate|high|healthy|uncertain", '
        '"scientific": "Latin pathogen name or N/A", '
        '"en": {"crop_name": "...", "disease_name": "...", "disease_category": "Fungal|Bacterial|Viral|Nutrient Deficiency|Pest Damage|Healthy|Uncertain", '
        '"symptoms": "...", "causes": "...", "severity": "Low|Moderate|High|Healthy|Uncertain", '
        '"confidence_note": "...", "next_steps": "..."}, '
        '"hi": {"crop_name": "...", "disease_name": "...", "disease_category": "...", '
        '"symptoms": "...", "causes": "...", "severity": "कम|मध्यम|गंभीर|स्वस्थ|अनिश्चित", '
        '"confidence_note": "...", "next_steps": "..."}}'
    )

    parsed, model = _call_gemini_vision_json(prompt, image_base64, api_key=api_key, model_name=model_name)

    is_plant = bool(parsed.get("is_plant", True))
    is_healthy = bool(parsed.get("is_healthy", False)) and is_plant
    is_uncertain = bool(parsed.get("is_uncertain", False)) or (not is_plant)
    raw_sev = str(parsed.get("severity_code") or "uncertain").strip().lower()
    if not is_plant or is_uncertain:
        severity_code = "uncertain"
    elif is_healthy:
        severity_code = "healthy"
    elif raw_sev in ("low", "moderate", "high"):
        severity_code = raw_sev
    else:
        severity_code = "uncertain"

    scientific = str(parsed.get("scientific") or "N/A")

    sev_en_map = {"low": "Low", "moderate": "Moderate", "high": "High", "healthy": "Healthy", "uncertain": "Uncertain"}
    sev_hi_map = {"low": "कम", "moderate": "मध्यम", "high": "गंभीर", "healthy": "स्वस्थ", "uncertain": "अनिश्चित"}
    status_code_map = {"low": "variable", "moderate": "harmful", "high": "harmful", "healthy": "beneficial", "uncertain": "unknown"}

    def _build_disease_lang(block: Any, fallback_block: Dict[str, Any], lang_key: str) -> Dict[str, Any]:
        src = block if isinstance(block, dict) else {}
        if not is_plant:
            default_disease = "अज्ञात / पौधे की छवि नहीं है" if lang_key == "hi" else "Unknown / Not a Plant Image"
            default_crop = "लागू नहीं" if lang_key == "hi" else "N/A"
            default_cat = "अनिश्चित" if lang_key == "hi" else "Uncertain"
        elif is_healthy:
            default_disease = "स्वस्थ फसल / कोई रोग नहीं दिखा" if lang_key == "hi" else "Healthy Crop / No Disease Detected"
            default_crop = crop.strip() if crop and crop.strip() else ("पहचाना गया पौधा" if lang_key == "hi" else "Identified Crop")
            default_cat = "स्वस्थ" if lang_key == "hi" else "Healthy"
        elif is_uncertain:
            default_disease = "अनिश्चित / अस्पष्ट रोग लक्षण" if lang_key == "hi" else "Uncertain / Ambiguous Symptoms"
            default_crop = crop.strip() if crop and crop.strip() else ("अनिश्चित" if lang_key == "hi" else "Uncertain")
            default_cat = "अनिश्चित" if lang_key == "hi" else "Uncertain"
        else:
            default_disease = "अज्ञात फसल रोग" if lang_key == "hi" else "Unidentified Crop Disease"
            default_crop = crop.strip() if crop and crop.strip() else ("अनिश्चित" if lang_key == "hi" else "Uncertain")
            default_cat = "अनिश्चित" if lang_key == "hi" else "Uncertain"

        sev_label = sev_hi_map[severity_code] if lang_key == "hi" else sev_en_map[severity_code]
        default_steps = (
            "प्रभावित पत्तियों की नजदीकी जांच करें और सटीक निदान के लिए स्थानीय कृषि विज्ञान केंद्र (KVK) या कृषि विशेषज्ञ से सलाह लें।"
            if lang_key == "hi"
            else "Inspect affected leaves closely and consult your local agricultural extension officer or Krishi Vigyan Kendra for confirmed diagnosis."
        )
        default_sym = "कोई स्पष्ट रोग लक्षण नहीं।" if (is_healthy and lang_key == "hi") else (
            "No visible disease symptoms." if is_healthy else ("अस्पष्ट या अपर्याप्त लक्षण।" if lang_key == "hi" else "Unclear or insufficient visual symptoms.")
        )
        default_causes = "लागू नहीं" if is_healthy else ("अनिश्चित" if lang_key == "hi" else "Uncertain")
        default_conf = (
            "सीमित दृश्य साक्ष्य — केवल प्रारंभिक मार्गदर्शन के लिए उपयोग करें।"
            if lang_key == "hi"
            else "Visual screening only — confirm locally before treatment."
        )

        disease_name = str(src.get("disease_name") or fallback_block.get("disease_name") or default_disease)
        crop_name = str(src.get("crop_name") or fallback_block.get("crop_name") or default_crop)
        disease_category = str(src.get("disease_category") or fallback_block.get("disease_category") or default_cat)
        symptoms = str(src.get("symptoms") or fallback_block.get("symptoms") or default_sym)
        causes = str(src.get("causes") or fallback_block.get("causes") or default_causes)
        confidence_note = str(src.get("confidence_note") or fallback_block.get("confidence_note") or default_conf)
        next_steps = str(src.get("next_steps") or fallback_block.get("next_steps") or default_steps)

        return {
            "crop_name": crop_name,
            "disease_name": disease_name,
            "disease_category": disease_category,
            "symptoms": symptoms,
            "causes": causes,
            "severity": sev_label,
            "severity_code": severity_code,
            "confidence_note": confidence_note,
            "next_steps": next_steps,
            # Compatibility fields for shared history & localization
            "name": disease_name,
            "scientific": scientific,
            "harmful": f"{('गंभीरता' if lang_key == 'hi' else 'Severity')}: {sev_label}",
            "status_code": status_code_map[severity_code],
            "recommendation": next_steps,
            "description": symptoms,
        }

    en_block = _build_disease_lang(parsed.get("en"), parsed, "en")
    hi_block = _build_disease_lang(parsed.get("hi"), en_block, "hi")
    active = hi_block if lang == "hi" else en_block

    return {
        "analysis_type": "crop_disease",
        "is_plant": is_plant,
        "is_healthy": is_healthy,
        "is_uncertain": is_uncertain,
        "is_insect": False,
        "severity_code": severity_code,
        **active,
        "translations": {"en": en_block, "hi": hi_block},
        "model_type": f"gemini_disease:{model}",
    }


def _normalize_advice_list(val: Any, fallback: list) -> list:
    if isinstance(val, list):
        cleaned = [str(item).strip() for item in val if str(item).strip()]
        if cleaned:
            return cleaned[:6]
    elif isinstance(val, str) and val.strip():
        return [val.strip()]
    return list(fallback)


def generate_treatment_advice_with_gemini(
    source_type: str,
    target_name: str,
    crop: Optional[str] = None,
    plant_part: Optional[str] = None,
    severity: Optional[str] = None,
    symptoms: Optional[str] = None,
    analysis_details: Optional[str] = None,
    confidence: Optional[float] = None,
    is_uncertain: bool = False,
    is_healthy: bool = False,
    is_insect: Optional[bool] = None,
    is_plant: Optional[bool] = None,
    lang: str = "en",
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate IPM-first, safety-guarded agricultural treatment & prevention advice."""
    src_type = "crop_disease" if str(source_type).strip().lower() == "crop_disease" else "insect"
    clean_target = str(target_name or "").strip()
    clean_crop = str(crop or "").strip()
    clean_part = str(plant_part or "").strip()
    clean_sev = str(severity or "").strip()
    clean_sym = str(symptoms or "").strip()
    clean_details = str(analysis_details or "").strip()

    uncertain_flag = bool(is_uncertain) or not clean_target
    if src_type == "insect" and is_insect is False:
        uncertain_flag = True
    if src_type == "crop_disease" and is_plant is False:
        uncertain_flag = True
    if clean_target.lower() in {"unknown", "uncertain", "not an insect", "unknown / not a plant image"}:
        uncertain_flag = True

    # Safety Guard 1: Healthy crop -> do NOT unnecessarily recommend treatment
    if is_healthy and not uncertain_flag:
        en_healthy = {
            "summary": "The crop appears healthy with no clear disease or pest damage detected. No chemical or curative treatment is recommended.",
            "immediate_actions": [
                "Do not apply pesticides or fungicides unnecessarily when the plant shows no active symptoms.",
                "Continue routine visual scouting once or twice a week."
            ],
            "treatment_recommendations": [
                "No curative treatment is required at this time."
            ],
            "natural_methods": [
                "Maintain beneficial garden/field biodiversity (ladybugs, hoverflies, spiders) by avoiding broad-spectrum sprays.",
                "Support plant vigor with balanced watering and organic compost/mulch as appropriate for your soil."
            ],
            "prevention_methods": [
                "Ensure proper spacing and airflow around plants to reduce humidity buildup.",
                "Water at the base of the plant rather than overhead foliage when possible.",
                "Keep field borders clean of weeds and decayed plant debris."
            ],
            "monitoring_instructions": [
                "Inspect the undersides of young and lower leaves weekly for early spots, curling, or sap-sucking insects.",
                "Re-scan with AgriPest if new spots, wilting, or pest clusters appear."
            ],
            "safety_precautions": [
                "Avoid preventive chemical spraying on healthy plants, as it can harm beneficial insects and increase costs."
            ],
            "when_to_consult_expert": "Consult your local agricultural extension officer or Krishi Vigyan Kendra (KVK) if unexpected yellowing, wilting, or leaf spots develop later.",
            "disclaimer": "AI screening indicates a healthy plant. Always verify field conditions locally before applying any agricultural input."
        }
        hi_healthy = {
            "summary": "फसल स्वस्थ दिखाई दे रही है और किसी स्पष्ट रोग या कीट क्षति के लक्षण नहीं हैं। अभी किसी रासायनिक या उपचारात्मक छिड़काव की आवश्यकता नहीं है।",
            "immediate_actions": [
                "बिना लक्षणों के अनावश्यक कीटनाशक या फफूंदनाशी का छिड़काव न करें।",
                "सप्ताह में एक या दो बार फसल की सामान्य निगरानी जारी रखें।"
            ],
            "treatment_recommendations": [
                "वर्तमान में किसी उपचार की आवश्यकता नहीं है।"
            ],
            "natural_methods": [
                "अनावश्यक रासायनिक छिड़काव से बचकर खेत में लाभकारी कीटों (जैसे लेडीबग, मकड़ियां) को सुरक्षित रखें।",
                "मिट्टी की नमी और जैविक खाद/कम्पोस्ट का संतुलित प्रबंधन बनाए रखें।"
            ],
            "prevention_methods": [
                "पौधों के बीच उचित दूरी और हवा का प्रवाह बनाए रखें।",
                "संभव हो तो पत्तियों के ऊपर के बजाय पौधे की जड़ के पास सिंचाई करें।",
                "खेत की मेड़ों को खरपतवार और सड़े हुए पौधों के अवशेषों से साफ रखें।"
            ],
            "monitoring_instructions": [
                "हर सप्ताह नई और निचली पत्तियों के निचले हिस्से की जांच करें।",
                "यदि नए धब्बे, मुरझाना या कीटों का समूह दिखे तो AgriPest से दोबारा जांच करें।"
            ],
            "safety_precautions": [
                "स्वस्थ फसल पर अनावश्यक रासायनिक छिड़काव से बचें; इससे मित्र कीटों को नुकसान और खर्च बढ़ता है।"
            ],
            "when_to_consult_expert": "यदि बाद में पत्तियों का पीला पड़ना, मुरझाना या धब्बे दिखाई दें तो स्थानीय कृषि विज्ञान केंद्र (KVK) या कृषि अधिकारी से संपर्क करें।",
            "disclaimer": "AI जांच में पौधा स्वस्थ दिखा है। किसी भी कृषि इनपुट के उपयोग से पहले खेत की वास्तविक स्थिति की पुष्टि करें।"
        }
        active = hi_healthy if lang == "hi" else en_healthy
        return {
            "advisory_status": "healthy_no_treatment",
            "is_uncertain": False,
            "is_healthy": True,
            **active,
            "translations": {"en": en_healthy, "hi": hi_healthy},
            "model_type": "safety_guard_healthy",
        }

    # Safety Guard 2: Uncertain / unidentified pest or disease -> require confirmation before treatment
    if uncertain_flag:
        en_uncertain = {
            "summary": "Identification is uncertain or could not be confirmed as a specific pest or crop disease. Do NOT apply treatments until the issue is verified.",
            "immediate_actions": [
                "Pause any pesticide or fungicide application until you confirm what is affecting the crop.",
                "Capture a clearer, well-lit close-up photo focused directly on the insect or affected leaf."
            ],
            "treatment_recommendations": [
                "Treatment cannot be safely recommended without a confirmed identification. Misidentifying a pest or disease can waste money and harm beneficial organisms."
            ],
            "natural_methods": [
                "Keep the crop well-aerated and remove visibly dead or severely decayed debris only after checking it is not caused by a beneficial organism."
            ],
            "prevention_methods": [
                "Maintain clean field hygiene and inspect neighboring plants to see whether symptoms are spreading."
            ],
            "monitoring_instructions": [
                "Check 5-10 neighboring plants over the next 2-3 days to note whether damage is spreading, stationary, or caused by weather/water stress."
            ],
            "safety_precautions": [
                "Never spray broad-spectrum chemicals on an unconfirmed problem.",
                "Do not mix unverified home remedies or unknown chemicals."
            ],
            "when_to_consult_expert": "Show the plant sample or clear close-up photos to your local agricultural extension officer or Krishi Vigyan Kendra (KVK) before taking treatment action.",
            "disclaimer": "AI could not reliably confirm the pest or disease. Confirm locally before any treatment."
        }
        hi_uncertain = {
            "summary": "पहचान अनिश्चित है या किसी विशिष्ट कीट/रोग की पुष्टि नहीं हो सकी। सटीक पुष्टि से पहले कोई भी उपचार न करें।",
            "immediate_actions": [
                "समस्या की पुष्टि होने तक किसी भी कीटनाशक या फफूंदनाशी का छिड़काव रोकें।",
                "अच्छी रोशनी में कीट या प्रभावित पत्ती की स्पष्ट, नजदीकी फोटो लेकर दोबारा जांच करें।"
            ],
            "treatment_recommendations": [
                "पुष्ट पहचान के बिना सुरक्षित उपचार की सलाह नहीं दी जा सकती। गलत पहचान से अनावश्यक खर्च और मित्र कीटों को नुकसान हो सकता है।"
            ],
            "natural_methods": [
                "फसल में हवा का संचार बनाए रखें और केवल जांच के बाद ही अत्यधिक सड़े-गले हिस्से हटाएं।"
            ],
            "prevention_methods": [
                "खेत में स्वच्छता रखें और देखें कि क्या आसपास के पौधों में भी यही लक्षण फैल रहे हैं।"
            ],
            "monitoring_instructions": [
                "अगले 2-3 दिनों में 5-10 आसपास के पौधों का निरीक्षण करें कि लक्षण बढ़ रहे हैं या मौसम/सिंचाई के कारण हैं।"
            ],
            "safety_precautions": [
                "अपुष्ट समस्या पर कभी भी रासायनिक छिड़काव न करें।",
                "असत्यापित घरेलू नुस्खे या अज्ञात रसायन न मिलाएं।"
            ],
            "when_to_consult_expert": "उपचार शुरू करने से पहले प्रभावित पौधे का नमूना या स्पष्ट फोटो स्थानीय कृषि अधिकारी या कृषि विज्ञान केंद्र (KVK) को दिखाएं।",
            "disclaimer": "AI कीट या रोग की निश्चित पुष्टि नहीं कर सका। उपचार से पहले स्थानीय स्तर पर पुष्टि अवश्य करें।"
        }
        active = hi_uncertain if lang == "hi" else en_uncertain
        return {
            "advisory_status": "uncertain_confirm_first",
            "is_uncertain": True,
            "is_healthy": False,
            **active,
            "translations": {"en": en_uncertain, "hi": hi_uncertain},
            "model_type": "safety_guard_uncertain",
        }

    # Confirmed pest or disease -> call Gemini for IPM-first structured advice
    conf_str = f"{confidence * 100:.1f}%" if isinstance(confidence, (int, float)) else "Not quantified"
    prompt = (
        "You are an agricultural Integrated Pest Management (IPM) advisor for farmers.\n"
        f"Detection Type: {'Crop Disease' if src_type == 'crop_disease' else 'Insect / Pest'}\n"
        f"Identified Target: {clean_target}\n"
        f"Crop: {clean_crop or 'Not specified'}\n"
        f"Affected Part: {clean_part or 'Not specified'}\n"
        f"Severity / Status: {clean_sev or 'Not specified'}\n"
        f"Symptoms / Notes: {clean_sym or 'Not specified'}\n"
        f"Additional Context: {clean_details or 'None'}\n"
        f"AI Confidence: {conf_str}\n\n"
        "STRICT AGRICULTURAL SAFETY RULES:\n"
        "1. Prioritize Integrated Pest Management (IPM): cultural, mechanical, and biological/natural methods FIRST.\n"
        "2. NEVER invent pesticide/fungicide brand names, chemical dosages, concentrations, mixing ratios, or spray intervals.\n"
        "3. If mentioning chemical options at all, state ONLY that farmers should use locally government-approved products and strictly follow the official product label and local KVK / agricultural extension advice.\n"
        "4. NEVER recommend dangerous or unverified home remedies (no bleach, kerosene, detergent-fuel mixes, etc.).\n"
        "5. Do NOT guarantee 100% treatment effectiveness; clearly communicate that field verification is important.\n"
        "6. If the detected insect is beneficial (e.g., Ladybug, Bee), advise protecting it and NOT spraying.\n"
        "Return ONLY a single valid JSON object with BOTH English ('en') and Hindi ('hi') blocks:\n"
        '{"en": {"summary": "...", '
        '"immediate_actions": ["...", "..."], '
        '"treatment_recommendations": ["...", "..."], '
        '"natural_methods": ["...", "..."], '
        '"prevention_methods": ["...", "..."], '
        '"monitoring_instructions": ["...", "..."], '
        '"safety_precautions": ["...", "..."], '
        '"when_to_consult_expert": "...", '
        '"disclaimer": "..."}, '
        '"hi": {"summary": "...", '
        '"immediate_actions": ["...", "..."], '
        '"treatment_recommendations": ["...", "..."], '
        '"natural_methods": ["...", "..."], '
        '"prevention_methods": ["...", "..."], '
        '"monitoring_instructions": ["...", "..."], '
        '"safety_precautions": ["...", "..."], '
        '"when_to_consult_expert": "...", '
        '"disclaimer": "..."}}'
    )

    parsed, model = _post_gemini_json(
        parts=[{"text": prompt}],
        api_key=api_key,
        model_name=model_name,
        max_output_tokens=1600,
    )

    def _build_advice_lang(block: Any, fallback_block: Dict[str, Any], lang_key: str) -> Dict[str, Any]:
        src = block if isinstance(block, dict) else {}
        is_hi = lang_key == "hi"
        def_summary = (
            f"{clean_target} के लिए एकीकृत कीट/रोग प्रबंधन (IPM) पर आधारित प्रारंभिक सलाह।"
            if is_hi
            else f"Preliminary Integrated Pest Management (IPM) guidance for {clean_target}."
        )
        def_imm = ["प्रभावित पौधों की तुरंत जांच करें और नुकसान की सीमा नोट करें।"] if is_hi else ["Inspect affected plants immediately and assess how widespread the issue is."]
        def_treat = ["गैर-रासायनिक और जैविक तरीकों को प्राथमिकता दें; आवश्यकता होने पर केवल स्थानीय रूप से स्वीकृत उत्पाद और आधिकारिक लेबल निर्देशों का पालन करें।"] if is_hi else ["Prioritize mechanical and biological IPM controls first; if intervention is needed, use only locally approved products and follow official label directions."]
        def_nat = ["मित्र कीटों को सुरक्षित रखें और अत्यधिक प्रभावित हिस्सों को सावधानीपूर्वक हटाएं।"] if is_hi else ["Preserve beneficial predators and carefully remove heavily affected plant parts away from healthy crops."]
        def_prev = ["फसल चक्र, उचित दूरी और खेत की स्वच्छता अपनाएं।"] if is_hi else ["Practice crop rotation, proper plant spacing, and clean field sanitation."]
        def_mon = ["अगले 5-7 दिनों तक पत्तियों के निचले हिस्से और नए लक्षणों की नियमित निगरानी करें।"] if is_hi else ["Scout leaf undersides and new growth every 3-5 days to track whether the issue increases or stabilizes."]
        def_safe = ["किसी भी कृषि इनपुट के उपयोग से पहले आधिकारिक लेबल पढ़ें और सुरक्षा उपकरण पहनें।"] if is_hi else ["Always read official product labels, wear protective gear if handling inputs, and never invent chemical dosages."]
        def_expert = "यदि प्रकोप तेजी से बढ़ रहा हो या पहचान में संदेह हो तो स्थानीय कृषि विज्ञान केंद्र (KVK) या कृषि अधिकारी से परामर्श करें।" if is_hi else "Consult your local agricultural extension officer or Krishi Vigyan Kendra (KVK) if symptoms spread rapidly or before applying any chemical control."
        def_disc = "यह AI द्वारा दी गई प्रारंभिक IPM सलाह है और उपचार की गारंटी नहीं देती; खेत में लागू करने से पहले स्थानीय विशेषज्ञ से पुष्टि करें।" if is_hi else "This is AI-assisted IPM guidance and does not guarantee outcomes. Confirm field diagnosis locally and follow official labels."

        return {
            "summary": str(src.get("summary") or fallback_block.get("summary") or def_summary),
            "immediate_actions": _normalize_advice_list(src.get("immediate_actions"), fallback_block.get("immediate_actions") or def_imm),
            "treatment_recommendations": _normalize_advice_list(src.get("treatment_recommendations"), fallback_block.get("treatment_recommendations") or def_treat),
            "natural_methods": _normalize_advice_list(src.get("natural_methods"), fallback_block.get("natural_methods") or def_nat),
            "prevention_methods": _normalize_advice_list(src.get("prevention_methods"), fallback_block.get("prevention_methods") or def_prev),
            "monitoring_instructions": _normalize_advice_list(src.get("monitoring_instructions"), fallback_block.get("monitoring_instructions") or def_mon),
            "safety_precautions": _normalize_advice_list(src.get("safety_precautions"), fallback_block.get("safety_precautions") or def_safe),
            "when_to_consult_expert": str(src.get("when_to_consult_expert") or fallback_block.get("when_to_consult_expert") or def_expert),
            "disclaimer": str(src.get("disclaimer") or fallback_block.get("disclaimer") or def_disc),
        }

    en_block = _build_advice_lang(parsed.get("en"), parsed, "en")
    hi_block = _build_advice_lang(parsed.get("hi"), en_block, "hi")
    active = hi_block if lang == "hi" else en_block

    return {
        "advisory_status": "ipm_advice_ready",
        "is_uncertain": False,
        "is_healthy": False,
        **active,
        "translations": {"en": en_block, "hi": hi_block},
        "model_type": f"gemini_advisor:{model}",
    }


def assess_weather_pest_risk_with_gemini(
    weather_data: Optional[Dict[str, Any]],
    crop: str,
    lang: str = "en",
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Assess potential crop pest/disease risk from real Open-Meteo weather data using Gemini."""
    clean_crop = str(crop or "").strip() or "General Crop"
    if (
        not isinstance(weather_data, dict)
        or not isinstance(weather_data.get("current"), dict)
        or weather_data.get("is_incomplete")
        or weather_data.get("is_stale")
    ):
        reason_en = (
            "Weather data is stale and cannot be treated as current."
            if isinstance(weather_data, dict) and weather_data.get("is_stale")
            else "Weather data is missing or incomplete."
        )
        reason_hi = (
            "मौसम डेटा पुराना (stale) है और वर्तमान स्थिति के रूप में उपयोग नहीं किया जा सकता।"
            if isinstance(weather_data, dict) and weather_data.get("is_stale")
            else "मौसम डेटा उपलब्ध नहीं है या अधूरा है।"
        )
        en_unc = {
            "risk_level": "Uncertain",
            "risk_code": "uncertain",
            "summary": f"{reason_en} Pest risk cannot be assessed reliably without fresh weather readings.",
            "potential_risks": ["Uncertain — fresh weather data is required before estimating weather-driven pest or disease risk."],
            "contributing_weather": [reason_en],
            "preventive_actions": ["Refresh weather data and perform visual field scouting before taking preventive action."],
            "monitoring_recommendations": ["Inspect crop leaves and stems directly in the field."],
            "when_to_consult_expert": "Consult your local Krishi Vigyan Kendra (KVK) or agricultural officer if you observe active crop damage.",
            "disclaimer": "Weather conditions never confirm an actual pest or disease outbreak. No chemical sprays are recommended from uncertain data.",
        }
        hi_unc = {
            "risk_level": "अनिश्चित",
            "risk_code": "uncertain",
            "summary": f"{reason_hi} ताज़ा मौसम डेटा के बिना कीट जोखिम का सटीक आकलन संभव नहीं है।",
            "potential_risks": ["अनिश्चित — मौसम आधारित कीट या रोग जोखिम जानने के लिए ताज़ा मौसम डेटा आवश्यक है।"],
            "contributing_weather": [reason_hi],
            "preventive_actions": ["ताज़ा मौसम डेटा रिफ्रेश करें और खेत में प्रत्यक्ष निरीक्षण करें।"],
            "monitoring_recommendations": ["खेत में फसल की पत्तियों और तने की सीधे जांच करें।"],
            "when_to_consult_expert": "यदि फसल में वास्तविक नुकसान दिखे तो स्थानीय कृषि विज्ञान केंद्र (KVK) या कृषि अधिकारी से संपर्क करें।",
            "disclaimer": "मौसम की स्थिति किसी वास्तविक कीट या रोग प्रकोप की पुष्टि नहीं करती। अनिश्चित डेटा पर रासायनिक छिड़काव की सलाह नहीं दी जाती।",
        }
        active = hi_unc if lang == "hi" else en_unc
        return {
            "advisory_status": "weather_risk_uncertain",
            **active,
            "translations": {"en": en_unc, "hi": hi_unc},
            "model_type": "safety_guard_weather_uncertain",
        }

    cur = weather_data["current"]
    forecast_lines = []
    for day in (weather_data.get("forecast") or [])[:5]:
        forecast_lines.append(
            f"- {day.get('date')}: {day.get('condition_en')}, "
            f"min {day.get('temp_min_c')}°C / max {day.get('temp_max_c')}°C, "
            f"rain {day.get('precipitation_mm')} mm ({day.get('precipitation_probability_pct')}% prob), "
            f"wind {day.get('wind_max_kmh')} km/h"
        )

    prompt = (
        "You are an agricultural Integrated Pest Management (IPM) meteorologist advising farmers.\n"
        f"Selected Crop: {clean_crop}\n"
        f"Location: {weather_data.get('location_name', 'Unknown')}\n"
        f"Observed Time: {weather_data.get('observed_time', 'Unknown')}\n"
        f"Current Weather: {cur.get('condition_en')}, Temp {cur.get('temperature_c')}°C, "
        f"Humidity {cur.get('humidity_pct')}%, Rainfall {cur.get('rainfall_mm')} mm, "
        f"Precip Prob {cur.get('precipitation_probability_pct')}%, Wind {cur.get('wind_speed_kmh')} km/h\n"
        "Upcoming Forecast:\n"
        + ("\n".join(forecast_lines) if forecast_lines else "- No multi-day forecast")
        + "\n\nSTRICT AGRICULTURAL SAFETY RULES:\n"
        "1. Weather indicates POTENTIAL pest/disease favorability ONLY. NEVER claim an actual outbreak is confirmed.\n"
        "2. Assess risk_code strictly as one of: low, moderate, high, uncertain.\n"
        "3. Prioritize Integrated Pest Management (IPM) and non-chemical preventive measures (drainage, spacing, traps, scouting).\n"
        "4. NEVER invent pesticide/fungicide brand names, chemical dosages, concentrations, or spray intervals.\n"
        "5. Do NOT guarantee pest outbreaks or recommend unnecessary chemical spraying.\n"
        "Return ONLY a single valid JSON object with BOTH English ('en') and Hindi ('hi') translations:\n"
        '{"risk_code": "low|moderate|high|uncertain", '
        '"en": {"summary": "...", "potential_risks": ["...", "..."], "contributing_weather": ["...", "..."], '
        '"preventive_actions": ["...", "..."], "monitoring_recommendations": ["...", "..."], '
        '"when_to_consult_expert": "...", "disclaimer": "..."}, '
        '"hi": {"summary": "...", "potential_risks": ["...", "..."], "contributing_weather": ["...", "..."], '
        '"preventive_actions": ["...", "..."], "monitoring_recommendations": ["...", "..."], '
        '"when_to_consult_expert": "...", "disclaimer": "..."}}'
    )

    parsed, model = _post_gemini_json(
        parts=[{"text": prompt}],
        api_key=api_key,
        model_name=model_name,
        max_output_tokens=1400,
    )

    raw_code = str(parsed.get("risk_code") or "uncertain").strip().lower()
    risk_code = raw_code if raw_code in {"low", "moderate", "high", "uncertain"} else "uncertain"
    risk_en_map = {"low": "Low", "moderate": "Moderate", "high": "High", "uncertain": "Uncertain"}
    risk_hi_map = {"low": "कम", "moderate": "मध्यम", "high": "उच्च", "uncertain": "अनिश्चित"}

    def _build_risk_lang(block: Any, fallback_block: Dict[str, Any], lang_key: str) -> Dict[str, Any]:
        src = block if isinstance(block, dict) else {}
        is_hi = lang_key == "hi"
        r_label = risk_hi_map[risk_code] if is_hi else risk_en_map[risk_code]
        def_sum = (
            f"{clean_crop} के लिए वर्तमान और आगामी मौसम के आधार पर संभावित कीट/रोग जोखिम: {r_label}।"
            if is_hi
            else f"Weather-based potential pest/disease risk for {clean_crop}: {r_label}."
        )
        def_risks = ["मौसम के अनुकूल होने पर संभावित कीट/फफूंद गतिविधि पर नजर रखें।"] if is_hi else ["Monitor for weather-favored pests or foliar diseases; weather alone does not confirm an outbreak."]
        def_wx = [f"तापमान {cur.get('temperature_c')}°C, नमी {cur.get('humidity_pct')}%"] if is_hi else [f"Temperature {cur.get('temperature_c')}°C, Humidity {cur.get('humidity_pct')}%"]
        def_prev = ["खेत में जल निकासी, उचित हवा का प्रवाह और स्वच्छता बनाए रखें।"] if is_hi else ["Maintain good field drainage, airflow, and weed-free borders."]
        def_mon = ["अगले 3-5 दिनों तक पत्तियों के निचले हिस्से की नियमित जांच करें।"] if is_hi else ["Scout leaf undersides and new shoots every 2-3 days over the forecast period."]
        def_exp = "वास्तविक क्षति दिखने पर स्थानीय कृषि विज्ञान केंद्र (KVK) या कृषि अधिकारी से परामर्श करें।" if is_hi else "Consult your local agricultural extension officer or Krishi Vigyan Kendra (KVK) if actual symptoms appear."
        def_disc = "मौसम आधारित जोखिम केवल प्रारंभिक चेतावनी है, प्रकोप की पुष्टि नहीं। बिना लक्षणों के अनावश्यक रासायनिक छिड़काव न करें।" if is_hi else "Weather-based risk indicates potential favorability, not a confirmed outbreak. Avoid unnecessary chemical spraying without field confirmation."

        return {
            "risk_level": r_label,
            "risk_code": risk_code,
            "summary": str(src.get("summary") or fallback_block.get("summary") or def_sum),
            "potential_risks": _normalize_advice_list(src.get("potential_risks"), fallback_block.get("potential_risks") or def_risks),
            "contributing_weather": _normalize_advice_list(src.get("contributing_weather"), fallback_block.get("contributing_weather") or def_wx),
            "preventive_actions": _normalize_advice_list(src.get("preventive_actions"), fallback_block.get("preventive_actions") or def_prev),
            "monitoring_recommendations": _normalize_advice_list(src.get("monitoring_recommendations"), fallback_block.get("monitoring_recommendations") or def_mon),
            "when_to_consult_expert": str(src.get("when_to_consult_expert") or fallback_block.get("when_to_consult_expert") or def_exp),
            "disclaimer": str(src.get("disclaimer") or fallback_block.get("disclaimer") or def_disc),
        }

    en_block = _build_risk_lang(parsed.get("en"), parsed, "en")
    hi_block = _build_risk_lang(parsed.get("hi"), en_block, "hi")
    active = hi_block if lang == "hi" else en_block

    return {
        "advisory_status": "weather_risk_ready",
        **active,
        "translations": {"en": en_block, "hi": hi_block},
        "model_type": f"gemini_weather_risk:{model}",
    }


def ask_agricultural_assistant_with_gemini(
    question: str,
    lang: str = "en",
    context: Optional[Dict[str, Any]] = None,
    history: Optional[list] = None,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Answer farmer questions about pests, diseases, IPM, or weather risks via Gemini."""
    clean_q = str(question or "").strip()
    if not clean_q:
        raise GeminiServiceError("Please enter or speak a question first.", status_code=400, code="EMPTY_QUESTION")

    safe_ctx = {}
    if isinstance(context, dict):
        for k in ("crop", "last_insect", "last_disease", "last_weather_risk", "last_weather_condition"):
            val = str(context.get(k) or "").strip()
            if val:
                safe_ctx[k] = val[:160]

    ctx_lines = [f"- {k}: {v}" for k, v in safe_ctx.items()]
    hist_lines = []
    if isinstance(history, list):
        for item in history[-3:]:
            if isinstance(item, dict) and item.get("question") and item.get("answer"):
                hist_lines.append(f"Farmer: {str(item['question'])[:180]}\nAssistant: {str(item['answer'])[:220]}")

    prompt = (
        "You are AgriPest Voice AI, a helpful, safety-conscious agricultural assistant for farmers.\n"
        f"Farmer Question: {clean_q}\n"
        + ("Current AgriPest Session Context (use only if relevant):\n" + "\n".join(ctx_lines) + "\n" if ctx_lines else "")
        + ("Recent Conversation:\n" + "\n".join(hist_lines) + "\n" if hist_lines else "")
        + "\nSTRICT AGRICULTURAL SAFETY RULES:\n"
        "1. Answer clearly, concisely, and practically so it is easy to read and listen to via speech synthesis.\n"
        "2. Prioritize Integrated Pest Management (IPM), field scouting, and non-chemical prevention.\n"
        "3. NEVER invent pesticide/fungicide names, chemical dosages, concentrations, mixing ratios, or spray intervals.\n"
        "4. Direct any chemical control questions to locally government-approved products, official product labels, and local Krishi Vigyan Kendra (KVK) / agricultural extension officers.\n"
        "5. Never fabricate agricultural facts. If information is insufficient or uncertain, state uncertainty clearly (is_uncertain: true).\n"
        "6. Do NOT use markdown bullets/asterisks in 'answer' so text-to-speech reads it naturally.\n"
        "Return ONLY a single valid JSON object with BOTH English ('en') and Hindi ('hi') translations:\n"
        '{"is_uncertain": false, '
        '"en": {"answer": "...", "follow_up_tips": ["...", "..."]}, '
        '"hi": {"answer": "...", "follow_up_tips": ["...", "..."]}}'
    )

    parsed, model = _post_gemini_json(
        parts=[{"text": prompt}],
        api_key=api_key,
        model_name=model_name,
        max_output_tokens=1100,
    )

    is_uncertain = bool(parsed.get("is_uncertain", False))

    def _build_asst_lang(block: Any, fallback_block: Dict[str, Any], lang_key: str) -> Dict[str, Any]:
        src = block if isinstance(block, dict) else {}
        is_hi = lang_key == "hi"
        def_ans = (
            "इस विषय पर सटीक मार्गदर्शन के लिए कृपया फसल का नाम और लक्षण बताएं, या अपने स्थानीय कृषि विज्ञान केंद्र (KVK) से परामर्श करें।"
            if is_hi
            else "Please share the crop name and visible symptoms for better guidance, or consult your local Krishi Vigyan Kendra (KVK) for field-verified advice."
        )
        def_tips = (
            ["फसल और प्रभावित भाग की स्पष्ट फोटो लेकर जांच करें।"]
            if is_hi
            else ["Capture a clear close-up photo of the crop or insect for screening."]
        )
        return {
            "answer": str(src.get("answer") or fallback_block.get("answer") or def_ans).strip(),
            "follow_up_tips": _normalize_advice_list(src.get("follow_up_tips"), fallback_block.get("follow_up_tips") or def_tips),
        }

    en_block = _build_asst_lang(parsed.get("en"), parsed, "en")
    hi_block = _build_asst_lang(parsed.get("hi"), en_block, "hi")
    active = hi_block if lang == "hi" else en_block

    return {
        "advisory_status": "assistant_reply_ready",
        "is_uncertain": is_uncertain,
        **active,
        "translations": {"en": en_block, "hi": hi_block},
        "model_type": f"gemini_assistant:{model}",
    }
