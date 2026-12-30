"""Free Open-Meteo Weather & Geocoding integration for AgriPest (CC BY 4.0, no API key required)."""

from datetime import datetime, timezone
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import requests

logger = logging.getLogger("agripest.weather")

OPEN_METEO_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
DEFAULT_WEATHER_TIMEOUT = float(os.environ.get("WEATHER_TIMEOUT_SECONDS", "12"))
STALE_WEATHER_MAX_AGE_SECONDS = int(os.environ.get("WEATHER_STALE_MAX_SECONDS", str(6 * 3600)))

SUPPORTED_WEATHER_CROPS = (
    "Tomato",
    "Potato",
    "Rice",
    "Wheat",
    "Maize",
    "Cotton",
    "Chilli",
)

WMO_WEATHER_DESCRIPTIONS: Dict[int, Tuple[str, str]] = {
    0: ("Clear sky", "साफ आसमान"),
    1: ("Mainly clear", "मुख्यतः साफ"),
    2: ("Partly cloudy", "आंशिक बादल"),
    3: ("Overcast", "घने बादल"),
    45: ("Fog", "कोहरा"),
    48: ("Depositing rime fog", "घना कोहरा"),
    51: ("Light drizzle", "हल्की बूंदाबांदी"),
    53: ("Moderate drizzle", "मध्यम बूंदाबांदी"),
    55: ("Dense drizzle", "तेज बूंदाबांदी"),
    61: ("Slight rain", "हल्की बारिश"),
    63: ("Moderate rain", "मध्यम बारिश"),
    65: ("Heavy rain", "भारी बारिश"),
    71: ("Slight snow", "हल्की बर्फबारी"),
    80: ("Slight rain showers", "हल्की बौछारें"),
    81: ("Moderate rain showers", "मध्यम बौछारें"),
    82: ("Violent rain showers", "तेज बौछारें"),
    95: ("Thunderstorm", "आंधी-तूफान"),
    96: ("Thunderstorm with slight hail", "ओलावृष्टि के साथ आंधी"),
    99: ("Thunderstorm with heavy hail", "भारी ओलावृष्टि के साथ आंधी"),
}


class WeatherServiceError(Exception):
    """Raised when geocoding or weather API fails or returns invalid data."""

    def __init__(self, message: str, status_code: int = 502, code: str = "WEATHER_ERROR"):
        super().__init__(message)
        self.status_code = status_code
        self.code = code


def describe_wmo_code(code: Optional[int], lang: str = "en") -> str:
    if code is None:
        return "अज्ञात मौसम" if lang == "hi" else "Unknown conditions"
    pair = WMO_WEATHER_DESCRIPTIONS.get(int(code))
    if pair:
        return pair[1] if lang == "hi" else pair[0]
    if int(code) >= 80:
        return "बारिश / तूफान" if lang == "hi" else "Showers / Storm"
    if int(code) >= 50:
        return "वर्षा / नमी" if lang == "hi" else "Rain / Drizzle"
    return "बादल छाए हुए" if lang == "hi" else "Cloudy"


def geocode_location(location_name: str, timeout: float = DEFAULT_WEATHER_TIMEOUT) -> Dict[str, Any]:
    """Resolve a city/district/state query via Open-Meteo Geocoding API."""
    query = str(location_name or "").strip()
    if len(query) < 2:
        raise WeatherServiceError("Please enter a valid city, district, or state name.", status_code=400, code="INVALID_LOCATION")

    try:
        resp = requests.get(
            OPEN_METEO_GEOCODE_URL,
            params={"name": query, "count": 1, "language": "en", "format": "json"},
            timeout=timeout,
        )
    except requests.Timeout as exc:
        raise WeatherServiceError("Location lookup timed out. Please try again.", status_code=504, code="WEATHER_TIMEOUT") from exc
    except requests.RequestException as exc:
        raise WeatherServiceError("Failed to reach Open-Meteo geocoding service.", status_code=502, code="WEATHER_NETWORK_ERROR") from exc

    if not resp.ok:
        raise WeatherServiceError(f"Geocoding API returned status {resp.status_code}.", status_code=502, code="WEATHER_UPSTREAM_ERROR")

    try:
        data = resp.json()
    except ValueError as exc:
        raise WeatherServiceError("Invalid response from geocoding service.", status_code=502, code="WEATHER_INVALID_RESPONSE") from exc

    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, list) or not results:
        raise WeatherServiceError(f"Could not find location '{query}'. Try a nearby city or district.", status_code=404, code="LOCATION_NOT_FOUND")

    top = results[0]
    lat = top.get("latitude")
    lon = top.get("longitude")
    if not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)):
        raise WeatherServiceError("Geocoding result missing coordinates.", status_code=502, code="WEATHER_INVALID_RESPONSE")

    parts = [str(top.get(k) or "").strip() for k in ("name", "admin1", "country") if top.get(k)]
    display_name = ", ".join(dict.fromkeys(parts)) or query

    return {
        "display_name": display_name,
        "latitude": float(lat),
        "longitude": float(lon),
    }


def _check_weather_freshness(observed_iso: Optional[str]) -> bool:
    """Return True if weather timestamp is plausibly stale (older than STALE_WEATHER_MAX_AGE_SECONDS)."""
    if not observed_iso:
        return True
    try:
        cleaned = str(observed_iso).strip()
        if len(cleaned) == 16:  # YYYY-MM-DDTHH:MM from Open-Meteo without tz
            parsed = datetime.fromisoformat(cleaned).replace(tzinfo=timezone.utc)
        else:
            parsed = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
        age_sec = (datetime.now(timezone.utc) - parsed).total_seconds()
        return age_sec > STALE_WEATHER_MAX_AGE_SECONDS
    except Exception:
        return False


def fetch_open_meteo_weather(
    latitude: float,
    longitude: float,
    location_label: Optional[str] = None,
    timeout: float = DEFAULT_WEATHER_TIMEOUT,
) -> Dict[str, Any]:
    """Fetch current weather + 5-day forecast from Open-Meteo Forecast API."""
    if not (-90.0 <= float(latitude) <= 90.0) or not (-180.0 <= float(longitude) <= 180.0):
        raise WeatherServiceError("Invalid latitude or longitude coordinates.", status_code=400, code="INVALID_COORDINATES")

    params = {
        "latitude": round(float(latitude), 4),
        "longitude": round(float(longitude), 4),
        "current": "temperature_2m,relative_humidity_2m,precipitation,rain,wind_speed_10m,weather_code",
        "hourly": "precipitation_probability",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max,wind_speed_10m_max",
        "forecast_days": 5,
        "timezone": "auto",
    }

    try:
        resp = requests.get(OPEN_METEO_FORECAST_URL, params=params, timeout=timeout)
    except requests.Timeout as exc:
        raise WeatherServiceError("Weather service timed out. Please try again.", status_code=504, code="WEATHER_TIMEOUT") from exc
    except requests.RequestException as exc:
        raise WeatherServiceError("Failed to reach Open-Meteo weather service.", status_code=502, code="WEATHER_NETWORK_ERROR") from exc

    if not resp.ok:
        raise WeatherServiceError(f"Weather API returned status {resp.status_code}.", status_code=502, code="WEATHER_UPSTREAM_ERROR")

    try:
        data = resp.json()
    except ValueError as exc:
        raise WeatherServiceError("Weather API returned invalid JSON.", status_code=502, code="WEATHER_INVALID_RESPONSE") from exc

    if not isinstance(data, dict) or not isinstance(data.get("current"), dict) or not isinstance(data.get("daily"), dict):
        raise WeatherServiceError("Weather API response is missing required current/daily fields.", status_code=502, code="WEATHER_INVALID_RESPONSE")

    current = data["current"]
    daily = data["daily"]
    hourly = data.get("hourly") if isinstance(data.get("hourly"), dict) else {}

    temp_c = current.get("temperature_2m")
    humidity = current.get("relative_humidity_2m")
    wind_kmh = current.get("wind_speed_10m")
    rain_mm = current.get("precipitation")
    if rain_mm is None:
        rain_mm = current.get("rain")
    w_code = current.get("weather_code")
    observed_time = current.get("time")

    precip_prob = None
    hourly_probs = hourly.get("precipitation_probability")
    if isinstance(hourly_probs, list) and hourly_probs:
        first_valid = next((p for p in hourly_probs[:3] if isinstance(p, (int, float))), None)
        precip_prob = first_valid

    daily_times = daily.get("time") or []
    daily_codes = daily.get("weather_code") or []
    daily_tmax = daily.get("temperature_2m_max") or []
    daily_tmin = daily.get("temperature_2m_min") or []
    daily_rain = daily.get("precipitation_sum") or []
    daily_prob = daily.get("precipitation_probability_max") or []
    daily_wind = daily.get("wind_speed_10m_max") or []

    if precip_prob is None and isinstance(daily_prob, list) and daily_prob and isinstance(daily_prob[0], (int, float)):
        precip_prob = daily_prob[0]

    forecast: List[Dict[str, Any]] = []
    for idx, day_str in enumerate(daily_times[:5]):
        code_i = daily_codes[idx] if idx < len(daily_codes) else None
        forecast.append(
            {
                "date": str(day_str),
                "weather_code": code_i,
                "condition_en": describe_wmo_code(code_i, "en"),
                "condition_hi": describe_wmo_code(code_i, "hi"),
                "temp_max_c": daily_tmax[idx] if idx < len(daily_tmax) else None,
                "temp_min_c": daily_tmin[idx] if idx < len(daily_tmin) else None,
                "precipitation_mm": daily_rain[idx] if idx < len(daily_rain) else None,
                "precipitation_probability_pct": daily_prob[idx] if idx < len(daily_prob) else None,
                "wind_max_kmh": daily_wind[idx] if idx < len(daily_wind) else None,
            }
        )

    is_incomplete = temp_c is None or humidity is None or not forecast
    is_stale = _check_weather_freshness(observed_time)
    fetched_at = datetime.now(timezone.utc).isoformat()
    forecast_period = f"{forecast[0]['date']} to {forecast[-1]['date']}" if forecast else "N/A"

    return {
        "provider": "Open-Meteo",
        "license": "CC BY 4.0",
        "location_name": location_label or f"{round(float(latitude), 3)}, {round(float(longitude), 3)}",
        "latitude": round(float(latitude), 4),
        "longitude": round(float(longitude), 4),
        "timezone": str(data.get("timezone") or "UTC"),
        "observed_time": str(observed_time or ""),
        "fetched_at": fetched_at,
        "forecast_period": forecast_period,
        "is_incomplete": is_incomplete,
        "is_stale": is_stale,
        "current": {
            "temperature_c": temp_c,
            "humidity_pct": humidity,
            "rainfall_mm": rain_mm if rain_mm is not None else 0.0,
            "precipitation_probability_pct": precip_prob,
            "wind_speed_kmh": wind_kmh,
            "weather_code": w_code,
            "condition_en": describe_wmo_code(w_code, "en"),
            "condition_hi": describe_wmo_code(w_code, "hi"),
        },
        "forecast": forecast,
    }


def get_weather_for_location(
    location_name: Optional[str] = None,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
) -> Dict[str, Any]:
    """Resolve either manual location text or explicit lat/lon coordinates and fetch Open-Meteo weather."""
    if latitude is not None and longitude is not None:
        label = str(location_name or "").strip() or f"GPS ({round(float(latitude), 3)}, {round(float(longitude), 3)})"
        return fetch_open_meteo_weather(float(latitude), float(longitude), location_label=label)

    if location_name and str(location_name).strip():
        geo = geocode_location(str(location_name))
        return fetch_open_meteo_weather(geo["latitude"], geo["longitude"], location_label=geo["display_name"])

    raise WeatherServiceError(
        "Please enter a location (city, district, or state) or allow browser location access.",
        status_code=400,
        code="MISSING_LOCATION",
    )
