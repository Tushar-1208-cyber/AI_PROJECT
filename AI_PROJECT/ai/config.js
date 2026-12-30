// AgriPest Frontend Configuration
// No API secrets are stored in client-side code. All AI & Gemini calls go through the Flask backend.

(function (globalScope) {
    const queryParams = typeof window !== 'undefined'
        ? new URLSearchParams(window.location.search)
        : null;

    const overrideUrl =
        (queryParams && queryParams.get('apiBaseUrl')) ||
        (typeof window !== 'undefined' && window.AGRIPEST_API_BASE_URL) ||
        null;

    const PRODUCTION_BACKEND_URL = 'https://tushargupta1234-agripest-api.hf.space';

    const isLocalHost =
        typeof window !== 'undefined' &&
        window.location &&
        (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1');

    const defaultApiUrl =
        typeof window !== 'undefined' && window.location
            ? (isLocalHost
                ? (window.location.port === '5000' ? window.location.origin : 'http://localhost:5000')
                : PRODUCTION_BACKEND_URL)
            : 'http://localhost:5000';

    const API_BASE_URL = (overrideUrl || defaultApiUrl).replace(/\/+$/, '');

    const config = {
        API_BASE_URL,
        ANALYZE_URL: `${API_BASE_URL}/analyze`,
        DISEASE_ANALYZE_URL: `${API_BASE_URL}/analyze-disease`,
        PREDICT_DETAILED_URL: `${API_BASE_URL}/predict-detailed`,
        GEMINI_PROXY_URL: `${API_BASE_URL}/predict-gemini`,
        HEALTH_URL: `${API_BASE_URL}/health`,
        METADATA_URL: `${API_BASE_URL}/metadata`,
        PREFERENCES_URL: `${API_BASE_URL}/api/preferences`,
        IDENTIFICATIONS_URL: `${API_BASE_URL}/api/identifications`,
        IDENTIFICATIONS_SYNC_URL: `${API_BASE_URL}/api/identifications/sync`,
        TREATMENT_ADVICE_URL: `${API_BASE_URL}/api/treatment-advice`,
        WEATHER_RISK_URL: `${API_BASE_URL}/api/weather-risk`,
        ASSISTANT_URL: `${API_BASE_URL}/api/assistant`,
        DATA_EXPORT_URL: `${API_BASE_URL}/api/data/export`,
        DATA_IMPORT_URL: `${API_BASE_URL}/api/data/import`,
        DATA_BACKUP_URL: `${API_BASE_URL}/api/data/backup`,
        MAX_FILE_SIZE_MB: 10,
        MAX_FILE_SIZE_BYTES: 10 * 1024 * 1024,
        ALLOWED_MIME_TYPES: ['image/jpeg', 'image/png', 'image/webp', 'image/bmp', 'image/gif']
    };

    if (typeof window !== 'undefined') {
        window.AGRIPEST_CONFIG = config;
    }
    if (typeof module !== 'undefined' && module.exports) {
        module.exports = config;
    }
})(typeof window !== 'undefined' ? window : globalThis);
