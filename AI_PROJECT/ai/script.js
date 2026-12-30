// AgriPest Frontend Application Logic
// Handles language switching, image upload/camera capture, backend API calls,
// confidence dashboard, Grad-CAM display, and IndexedDB prediction history.

(function (globalScope) {
    'use strict';

    let currentLang = 'en';
    let lastPredictionResult = null;
    let lastAnalyzedImageSrc = '';
    let lastDiseaseResult = null;
    let lastDiseaseImageSrc = '';
    let lastAdvisorResult = null;
    let lastAdvisorContext = null;
    let cachedSavedAdvice = null;
    let lastWeatherResult = null;
    let lastWeatherCoords = null;
    let cachedWeatherAlerts = null;
    let cachedAssistantMessages = null;
    let lastAssistantAnswerText = '';
    let activeRecognition = null;
    let isListening = false;
    let lastHealthStatus = null;
    let activeAnalysisController = null;
    let activeDiseaseController = null;
    let activeAdvisorController = null;
    let activeWeatherController = null;
    let activeAssistantController = null;
    let deferredInstallPrompt = null;
    let isSyncingQueue = false;
    let listenersBound = false;
    let cachedHistoryItems = null;
    let preferenceSaveSeq = 0;
    let preferenceUserModified = false;
    let activePreferenceController = null;

    const CLASS_LABELS_HI = {
        Ant: 'चींटी (Ant)',
        Aphid: 'एफिड / माहू (Aphid)',
        Bee: 'मधुमक्खी (Bee)',
        Beetle: 'भृंग (Beetle)',
        Butterfly: 'तितली (Butterfly)',
        Caterpillar: 'इल्ली / कैटरपिलर (Caterpillar)',
        Grasshopper: 'टिड्डा (Grasshopper)',
        Ladybug: 'लेडीबग (Ladybug)',
        Moth: 'पतंगा (Moth)',
        Spider: 'मकड़ी (Spider)'
    };

    function translateClassLabel(className, lang) {
        const key = String(className || '').trim();
        if (lang === 'hi' && CLASS_LABELS_HI[key]) {
            return CLASS_LABELS_HI[key];
        }
        return key;
    }

    const UI_STRINGS = {
        en: {
            title: 'AgriPest - AI-Powered Pest Detection for Farmers',
            analyzing: 'Analyzing...',
            analyze: 'Analyze Insect',
            invalidFileType: 'Unsupported file format. Please select a JPEG, PNG, WEBP, BMP, or GIF image.',
            fileTooLarge: 'Image is too large. Maximum allowed size is 10 MB.',
            fileReadError: 'Could not read the selected image file. Please try another file.',
            noImage: 'Please upload or capture an image first.',
            cameraFallbackError: 'Camera access failed. Please upload an image file instead.',
            cameraCaptureError: 'Failed to capture photo from camera. Please try again.',
            analysisFailed: 'Identification failed. Please check that the backend server is running and try again.',
            geminiBusy: 'Gemini AI service is temporarily busy (503). Please wait a few seconds and click Retry.',
            unknownStatus: 'Unknown / Uncertain',
            confidenceSuffix: 'confidence',
            gradcamUnavailable: 'Grad-CAM heatmap is available only when a verified multiclass CNN model is active.',
            viewRecord: 'View',
            deleteRecord: 'Delete',
            historyError: 'Could not access local browser history storage.',
            confirmClearHistory: 'Clear all saved identification history?',
            previewAlt: 'Preview',
            insectAlt: 'Insect',
            gradcamOrigAlt: 'Original input',
            gradcamOverlayAlt: 'Grad-CAM heatmap overlay',
            exportSuccess: 'Data exported successfully.',
            importSuccess: 'Data imported successfully.',
            importError: 'Failed to import backup JSON file.',
            backupSuccess: 'Database backup created successfully.',
            storageError: 'Could not save or load persistent storage.',
            statusOffline: 'Backend server is not reachable. Start the backend (app.py or start.ps1) to enable identification.',
            statusSetupNeeded: 'Local model is binary-only (10-class model not yet trained) and GEMINI_API_KEY is not set in .env. UI, Crop selection, History, and Language toggle work; add GEMINI_API_KEY to .env for live identification.',
            statusGeminiReady: 'Connected (Gemini Vision Mode): Live identification is ready. Note: Local model is binary-only, so confidence bars and Grad-CAM are disabled.',
            statusFullReady: 'Connected: Verified 10-class local model and full dashboard are ready.',
            analyzeDisease: 'Analyze Crop Disease',
            analyzingDisease: 'Analyzing crop...',
            diseaseFailed: 'Disease analysis failed. Please check that the backend server is running and try again.',
            diseaseAlt: 'Crop leaf',
            typeInsect: 'Insect',
            typeDisease: 'Crop Disease',
            adviceFailed: 'Could not generate treatment advice. Please check that the backend server is running and try again.',
            adviceUnavailable: 'Gemini AI service is not configured or temporarily unavailable for generating treatment advice.',
            adviceNoContext: 'Please run an insect identification or crop disease check first.',
            weatherMissingLocation: 'Please enter a city, district, or state, or click "Use My Location".',
            weatherGeoDenied: 'Location permission denied or unavailable. Please enter your city, district, or state manually.',
            weatherGeoUnsupported: 'Browser geolocation is not supported. Please enter your location manually.',
            weatherFailed: 'Could not fetch weather or pest risk assessment. Please try again.',
            weatherLocating: 'Requesting browser location...',
            assistantEmptyQuestion: 'Please type or speak a farming question first.',
            assistantMicUnsupported: 'Voice input (Web Speech API) is not supported in this browser. Please type your question.',
            assistantMicDenied: 'Microphone permission was denied or is unavailable. Please type your question.',
            assistantMicError: 'Could not recognize speech clearly. Please try again or type your question.',
            assistantFailed: 'Assistant request failed. Please check that the backend server is running and try again.',
            assistantTtsUnsupported: 'Voice playback is unavailable in this browser; you can read the full text below.',
            assistantStatusReady: 'Ready',
            assistantStatusListening: 'Listening...',
            assistantStatusProcessing: 'Processing...',
            assistantStatusSpeaking: 'Speaking...',
            assistantConfirmClear: 'Clear all assistant conversation history?',
            offlineLiveAiUnavailable: 'You are offline. Live AI analysis requires internet connectivity, but your saved records remain viewable below.',
            offlineQueuedAdvice: 'You are offline. Treatment advice request queued and will sync automatically when internet returns.',
            offlineQueuedWeather: 'You are offline. Weather risk request queued and will sync automatically when internet returns.',
            offlineQueuedAssistant: 'You are offline. Your question was queued and will be sent automatically when internet returns.',
            offlineQueuePendingLabel: 'pending',
            offlineSyncing: 'Syncing queued actions...',
            offlineSyncSuccess: 'Queued actions synced successfully.',
            offlineSyncPartialFail: 'Some queued actions failed to sync. Click Sync Now to retry.',
            offlineSwUpdated: 'AgriPest offline cache updated for the latest version.'
        },
        hi: {
            title: 'AgriPest - किसानों के लिए AI-संचालित कीट पहचान',
            analyzing: 'विश्लेषण कर रहे हैं...',
            analyze: 'कीट का विश्लेषण करें',
            invalidFileType: 'असमर्थित फ़ाइल प्रारूप। कृपया JPEG, PNG, WEBP, BMP, या GIF छवि चुनें।',
            fileTooLarge: 'छवि बहुत बड़ी है। अधिकतम अनुमत आकार 10 MB है।',
            fileReadError: 'चयनित छवि फ़ाइल पढ़ने में समस्या हुई। कृपया दूसरी फ़ाइल चुनें।',
            noImage: 'कृपया पहले एक छवि अपलोड या कैप्चर करें।',
            cameraFallbackError: 'कैमरा उपलब्ध नहीं है। कृपया फ़ाइल अपलोड का उपयोग करें।',
            cameraCaptureError: 'कैमरे से फोटो लेने में त्रुटि हुई। कृपया पुनः प्रयास करें।',
            analysisFailed: 'पहचान विफल रही। कृपया जांचें कि बैकएंड सर्वर चल रहा है और पुनः प्रयास करें।',
            geminiBusy: 'Gemini AI सेवा अभी अस्थायी रूप से व्यस्त है (503)। कृपया कुछ सेकंड प्रतीक्षा करें और पुनः प्रयास (Retry) पर क्लिक करें।',
            unknownStatus: 'अज्ञात / अनिश्चित',
            confidenceSuffix: 'विश्वास',
            gradcamUnavailable: 'Grad-CAM हीटमैप केवल सत्यापित मल्टीक्लास CNN मॉडल सक्रिय होने पर उपलब्ध है।',
            viewRecord: 'देखें',
            deleteRecord: 'हटाएं',
            historyError: 'ब्राउज़र इतिहास संग्रह तक पहुंचने में समस्या हुई।',
            confirmClearHistory: 'क्या आप सभी सहेजे गए पहचान रिकॉर्ड साफ़ करना चाहते हैं?',
            previewAlt: 'पूर्वावलोकन',
            insectAlt: 'कीट',
            gradcamOrigAlt: 'मूल छवि',
            gradcamOverlayAlt: 'Grad-CAM हीटमैप ओवरले',
            exportSuccess: 'डेटा सफलतापूर्वक निर्यात हो गया।',
            importSuccess: 'डेटा सफलतापूर्वक आयात हो गया।',
            importError: 'बैकअप JSON फ़ाइल आयात करने में त्रुटि हुई।',
            backupSuccess: 'डेटाबेस बैकअप सफलतापूर्वक बन गया।',
            storageError: 'स्थायी संग्रह (Storage) से डेटा पढ़ने या सहेजने में समस्या हुई।',
            statusOffline: 'बैकएंड सर्वर उपलब्ध नहीं है। पहचान शुरू करने के लिए बैकएंड (app.py या start.ps1) चलाएं।',
            statusSetupNeeded: 'लोकल मॉडल केवल बाइनरी है (10-वर्ग मॉडल उपलब्ध नहीं) और .env में GEMINI_API_KEY सेट नहीं है। UI, फसल चयन, इतिहास और भाषा स्विच काम करते हैं; लाइव पहचान के लिए .env में GEMINI_API_KEY जोड़ें।',
            statusGeminiReady: 'कनेक्टेड (Gemini Vision मोड): लाइव पहचान तैयार है। नोट: लोकल मॉडल बाइनरी होने के कारण कॉन्फिडेंस बार और Grad-CAM बंद हैं।',
            statusFullReady: 'कनेक्टेड: सत्यापित 10-वर्ग लोकल मॉडल और पूरा डैशबोर्ड तैयार है।',
            analyzeDisease: 'फसल रोग का विश्लेषण करें',
            analyzingDisease: 'फसल का विश्लेषण कर रहे हैं...',
            diseaseFailed: 'फसल रोग विश्लेषण विफल रहा। कृपया जांचें कि बैकएंड सर्वर चल रहा है और पुनः प्रयास करें।',
            diseaseAlt: 'फसल की पत्ती',
            typeInsect: 'कीट',
            typeDisease: 'फसल रोग',
            adviceFailed: 'उपचार सलाह तैयार करने में विफल। कृपया जांचें कि बैकएंड सर्वर चल रहा है और पुनः प्रयास करें।',
            adviceUnavailable: 'उपचार सलाह तैयार करने के लिए Gemini AI सेवा अभी उपलब्ध नहीं है।',
            adviceNoContext: 'कृपया पहले कीट पहचान या फसल रोग जांच चलाएं।',
            weatherMissingLocation: 'कृपया शहर, जिला या राज्य का नाम दर्ज करें, या "मेरा स्थान उपयोग करें" चुनें।',
            weatherGeoDenied: 'स्थान की अनुमति अस्वीकृत या अनुपलब्ध है। कृपया अपना शहर, जिला या राज्य मैन्युअल रूप से दर्ज करें।',
            weatherGeoUnsupported: 'ब्राउज़र जियोलोकेशन समर्थित नहीं है। कृपया अपना स्थान मैन्युअल रूप से दर्ज करें।',
            weatherFailed: 'मौसम या कीट जोखिम आकलन प्राप्त नहीं हो सका। कृपया पुनः प्रयास करें।',
            weatherLocating: 'ब्राउज़र स्थान प्राप्त किया जा रहा है...',
            assistantEmptyQuestion: 'कृपया पहले खेती से जुड़ा कोई प्रश्न लिखें या बोलें।',
            assistantMicUnsupported: 'इस ब्राउज़र में वॉइस इनपुट (Web Speech API) समर्थित नहीं है। कृपया प्रश्न लिखें।',
            assistantMicDenied: 'माइक्रोफ़ोन की अनुमति अस्वीकृत या अनुपलब्ध है। कृपया अपना प्रश्न लिखें।',
            assistantMicError: 'आवाज़ स्पष्ट रूप से समझ नहीं आई। कृपया पुनः प्रयास करें या लिखें।',
            assistantFailed: 'सहायक से उत्तर प्राप्त नहीं हो सका। कृपया बैकएंड सर्वर की जांच करें और पुनः प्रयास करें।',
            assistantTtsUnsupported: 'इस ब्राउज़र में वॉइस प्लेबैक उपलब्ध नहीं है; आप नीचे पूरा उत्तर पढ़ सकते हैं।',
            assistantStatusReady: 'तैयार',
            assistantStatusListening: 'सुन रहे हैं...',
            assistantStatusProcessing: 'प्रोसेस हो रहा है...',
            assistantStatusSpeaking: 'बोल रहे हैं...',
            assistantConfirmClear: 'क्या आप सहायक बातचीत का पूरा इतिहास साफ़ करना चाहते हैं?',
            offlineLiveAiUnavailable: 'आप अभी ऑफ़लाइन हैं। लाइव AI विश्लेषण के लिए इंटरनेट आवश्यक है, लेकिन आप पहले से सहेजे गए रिकॉर्ड नीचे देख सकते हैं।',
            offlineQueuedAdvice: 'आप ऑफ़लाइन हैं। उपचार सलाह अनुरोध कतार (Queue) में सहेजा गया है और इंटरनेट आने पर सिंक होगा।',
            offlineQueuedWeather: 'आप ऑफ़लाइन हैं। मौसम जोखिम अनुरोध कतार (Queue) में सहेजा गया है और इंटरनेट आने पर सिंक होगा।',
            offlineQueuedAssistant: 'आप ऑफ़लाइन हैं। आपका प्रश्न कतार में सहेजा गया है और इंटरनेट आने पर स्वतः भेजा जाएगा।',
            offlineQueuePendingLabel: 'लंबित',
            offlineSyncing: 'कतारबद्ध कार्य सिंक हो रहे हैं...',
            offlineSyncSuccess: 'कतारबद्ध कार्य सफलतापूर्वक सिंक हो गए।',
            offlineSyncPartialFail: 'कुछ कार्य सिंक नहीं हो सके। पुनः प्रयास के लिए अभी सिंक करें दबाएं।',
            offlineSwUpdated: 'नए संस्करण के लिए AgriPest ऑफ़लाइन कैश अपडेट हो गया है।'
        }
    };

    function getConfig() {
        return (typeof window !== 'undefined' && window.AGRIPEST_CONFIG) || {
            ANALYZE_URL: 'http://localhost:5000/analyze',
            MAX_FILE_SIZE_BYTES: 10 * 1024 * 1024,
            ALLOWED_MIME_TYPES: ['image/jpeg', 'image/png', 'image/webp', 'image/bmp', 'image/gif']
        };
    }

    function t(key) {
        return (UI_STRINGS[currentLang] && UI_STRINGS[currentLang][key]) || UI_STRINGS.en[key] || key;
    }

    function validateImageFile(file, cfg = getConfig()) {
        if (!file) {
            return { valid: false, errorKey: 'noImage' };
        }
        const allowed = cfg.ALLOWED_MIME_TYPES || ['image/jpeg', 'image/png', 'image/webp', 'image/bmp', 'image/gif'];
        if (!file.type || !allowed.includes(file.type.toLowerCase())) {
            return { valid: false, errorKey: 'invalidFileType' };
        }
        const maxBytes = cfg.MAX_FILE_SIZE_BYTES || 10 * 1024 * 1024;
        if (typeof file.size === 'number' && file.size > maxBytes) {
            return { valid: false, errorKey: 'fileTooLarge' };
        }
        return { valid: true, errorKey: null };
    }

    // IndexedDB Prediction History Wrapper (v2 preserves existing predictions and adds offline stores)
    const HistoryStore = {
        DB_NAME: 'AgriPestDB',
        STORE_NAME: 'predictions',
        DB_VERSION: 2,

        open() {
            return new Promise((resolve, reject) => {
                if (typeof indexedDB === 'undefined') {
                    reject(new Error('IndexedDB unavailable'));
                    return;
                }
                const req = indexedDB.open(this.DB_NAME, this.DB_VERSION);
                req.onupgradeneeded = (e) => {
                    const db = e.target.result;
                    if (!db.objectStoreNames.contains(this.STORE_NAME)) {
                        const store = db.createObjectStore(this.STORE_NAME, { keyPath: 'id', autoIncrement: true });
                        store.createIndex('timestamp', 'timestamp', { unique: false });
                    }
                    ['saved_advice', 'saved_weather', 'saved_assistant'].forEach((name) => {
                        if (!db.objectStoreNames.contains(name)) {
                            db.createObjectStore(name, { keyPath: 'id' });
                        }
                    });
                    if (!db.objectStoreNames.contains('offline_queue')) {
                        const qStore = db.createObjectStore('offline_queue', { keyPath: 'id', autoIncrement: true });
                        qStore.createIndex('dedup_key', 'dedup_key', { unique: false });
                    }
                };
                req.onsuccess = () => resolve(req.result);
                req.onerror = () => reject(req.error || new Error('Failed to open IndexedDB'));
            });
        },

        async add(record) {
            const db = await this.open();
            return new Promise((resolve, reject) => {
                const tx = db.transaction(this.STORE_NAME, 'readwrite');
                tx.oncomplete = () => db.close && db.close();
                const store = tx.objectStore(this.STORE_NAME);
                const req = store.add(record);
                req.onsuccess = () => resolve(req.result);
                req.onerror = () => reject(req.error || new Error('Failed to save record'));
            });
        },

        async getAll() {
            const db = await this.open();
            return new Promise((resolve, reject) => {
                const tx = db.transaction(this.STORE_NAME, 'readonly');
                tx.oncomplete = () => db.close && db.close();
                const store = tx.objectStore(this.STORE_NAME);
                const req = store.getAll();
                req.onsuccess = () => {
                    const items = (req.result || []).sort((a, b) => (b.timestamp || 0) - (a.timestamp || 0));
                    resolve(items);
                };
                req.onerror = () => reject(req.error || new Error('Failed to read records'));
            });
        },

        async remove(id) {
            const db = await this.open();
            return new Promise((resolve, reject) => {
                const tx = db.transaction(this.STORE_NAME, 'readwrite');
                tx.oncomplete = () => db.close && db.close();
                const req = tx.objectStore(this.STORE_NAME).delete(id);
                req.onsuccess = () => resolve();
                req.onerror = () => reject(req.error || new Error('Failed to delete record'));
            });
        },

        async removeByRecordOrTimestamp(sqlId, timestamp) {
            const db = await this.open();
            const items = await this.getAll();
            const toDelete = items.filter(
                (r) => r.id === sqlId || r.record_id === sqlId || (timestamp && r.timestamp === timestamp)
            );
            if (!toDelete.length) {
                db.close && db.close();
                return;
            }
            return new Promise((resolve, reject) => {
                const tx = db.transaction(this.STORE_NAME, 'readwrite');
                tx.oncomplete = () => db.close && db.close();
                const store = tx.objectStore(this.STORE_NAME);
                toDelete.forEach((r) => store.delete(r.id));
                tx.oncomplete = () => {
                    db.close && db.close();
                    resolve();
                };
                tx.onerror = () => reject(tx.error || new Error('Failed to delete matching records'));
            });
        },

        async markSynced(ids, sqlMap) {
            if (!ids.length) return;
            const db = await this.open();
            const items = await this.getAll();
            return new Promise((resolve, reject) => {
                const tx = db.transaction(this.STORE_NAME, 'readwrite');
                const store = tx.objectStore(this.STORE_NAME);
                items.forEach((r) => {
                    if (ids.includes(r.id)) {
                        store.put({
                            ...r,
                            synced: true,
                            record_id: (sqlMap && sqlMap[r.timestamp]) || r.record_id || null
                        });
                    }
                });
                tx.oncomplete = () => {
                    db.close && db.close();
                    resolve();
                };
                tx.onerror = () => reject(tx.error || new Error('Failed to mark synced'));
            });
        },

        async clear() {
            const db = await this.open();
            return new Promise((resolve, reject) => {
                const tx = db.transaction(this.STORE_NAME, 'readwrite');
                tx.oncomplete = () => db.close && db.close();
                const req = tx.objectStore(this.STORE_NAME).clear();
                req.onsuccess = () => resolve();
                req.onerror = () => reject(req.error || new Error('Failed to clear records'));
            });
        }
    };

    const PREFS_STORAGE_KEY = 'agripest_preferences_v1';

    const OfflineCache = {
        async putAll(storeName, items) {
            const safeItems = Array.isArray(items) ? items : [];
            try {
                if (typeof localStorage !== 'undefined') {
                    localStorage.setItem(`agripest_cache_${storeName}`, JSON.stringify(safeItems));
                }
            } catch (_err) {}
            try {
                const db = await HistoryStore.open();
                if (!db.objectStoreNames || !db.objectStoreNames.contains(storeName)) {
                    db.close && db.close();
                    return;
                }
                await new Promise((resolve, reject) => {
                    const tx = db.transaction(storeName, 'readwrite');
                    const store = tx.objectStore(storeName);
                    store.clear();
                    safeItems.forEach((item) => {
                        if (item && item.id !== undefined) store.put(item);
                    });
                    tx.oncomplete = () => { db.close && db.close(); resolve(); };
                    tx.onerror = () => reject(tx.error);
                });
            } catch (_err) {}
        },

        async getAll(storeName) {
            try {
                const db = await HistoryStore.open();
                if (db.objectStoreNames && db.objectStoreNames.contains(storeName)) {
                    const rows = await new Promise((resolve, reject) => {
                        const tx = db.transaction(storeName, 'readonly');
                        const req = tx.objectStore(storeName).getAll();
                        tx.oncomplete = () => db.close && db.close();
                        req.onsuccess = () => resolve(req.result || []);
                        req.onerror = () => reject(req.error);
                    });
                    if (rows.length > 0) return rows;
                } else {
                    db.close && db.close();
                }
            } catch (_err) {}
            try {
                if (typeof localStorage !== 'undefined') {
                    const raw = localStorage.getItem(`agripest_cache_${storeName}`);
                    if (raw) {
                        const parsed = JSON.parse(raw);
                        if (Array.isArray(parsed)) return parsed;
                    }
                }
            } catch (_err) {}
            return [];
        }
    };

    const OFFLINE_QUEUE_KEY = 'agripest_offline_queue_v1';
    const OfflineQueue = {
        _loadFallback() {
            try {
                if (typeof localStorage !== 'undefined') {
                    const raw = localStorage.getItem(OFFLINE_QUEUE_KEY);
                    const parsed = raw ? JSON.parse(raw) : [];
                    return Array.isArray(parsed) ? parsed : [];
                }
            } catch (_err) {}
            return [];
        },
        _saveFallback(items) {
            try {
                if (typeof localStorage !== 'undefined') {
                    localStorage.setItem(OFFLINE_QUEUE_KEY, JSON.stringify(items));
                }
            } catch (_err) {}
        },
        async list() {
            return this._loadFallback();
        },
        async enqueue(action) {
            if (!action || !action.endpoint || !action.dedup_key) return { queued: false, duplicate: false };
            const items = this._loadFallback();
            if (items.some((it) => it.dedup_key === action.dedup_key && it.status !== 'synced')) {
                return { queued: false, duplicate: true };
            }
            const entry = {
                id: `${Date.now()}_${Math.random().toString(36).slice(2, 8)}`,
                dedup_key: String(action.dedup_key),
                action_type: String(action.action_type || 'request'),
                endpoint: String(action.endpoint),
                method: String(action.method || 'POST'),
                body: action.body || {},
                status: 'pending',
                last_error: '',
                created_at: Date.now()
            };
            items.push(entry);
            this._saveFallback(items);
            return { queued: true, duplicate: false, item: entry };
        },
        async remove(id) {
            const items = this._loadFallback().filter((it) => it.id !== id);
            this._saveFallback(items);
        },
        async markFailed(id, errMsg) {
            const items = this._loadFallback().map((it) =>
                it.id === id ? { ...it, status: 'failed', last_error: String(errMsg || 'Sync failed') } : it
            );
            this._saveFallback(items);
        },
        async clear() {
            this._saveFallback([]);
        }
    };

    function isAppOffline() {
        return typeof navigator !== 'undefined' && navigator.onLine === false;
    }

    function showOfflineQueueBanner(message, isError = false) {
        const banner = document.getElementById('offlineQueueBanner');
        if (!banner) return;
        if (!message) {
            banner.style.display = 'none';
            return;
        }
        banner.className = `system-status-banner ${isError ? 'offline' : 'info'}`;
        banner.textContent = message;
        banner.style.display = 'block';
    }

    async function updateNetworkStatusUI() {
        const offline = isAppOffline();
        const badge = document.getElementById('networkStatusBadge');
        const note = document.getElementById('offlineFeatureNote');
        const qCountEl = document.getElementById('offlineQueueCount');
        const syncBtn = document.getElementById('syncQueueBtn');

        if (badge) {
            badge.className = `network-pill ${offline ? 'offline' : 'online'}`;
            badge.textContent = offline
                ? (currentLang === 'hi' ? 'ऑफ़लाइन' : 'Offline')
                : (currentLang === 'hi' ? 'ऑनलाइन' : 'Online');
        }
        if (note) {
            note.style.display = offline ? 'inline' : 'none';
        }
        const pending = await OfflineQueue.list();
        if (qCountEl) {
            if (pending.length > 0) {
                qCountEl.textContent = `${pending.length} ${t('offlineQueuePendingLabel')}`;
                qCountEl.style.display = 'inline-block';
            } else {
                qCountEl.style.display = 'none';
            }
        }
        if (syncBtn) {
            syncBtn.style.display = (!offline && pending.length > 0) ? 'inline-block' : 'none';
        }
    }

    async function processOfflineQueue() {
        if (isAppOffline() || isSyncingQueue || typeof fetch !== 'function') return { synced: 0, failed: 0 };
        const pending = await OfflineQueue.list();
        if (!pending.length) {
            await updateNetworkStatusUI();
            return { synced: 0, failed: 0 };
        }

        isSyncingQueue = true;
        showOfflineQueueBanner(t('offlineSyncing'), false);
        let synced = 0;
        let failed = 0;

        try {
            for (const item of pending) {
                try {
                    const resp = await fetch(item.endpoint, {
                        method: item.method || 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify(item.body || {})
                    });
                    if (!resp.ok) {
                        throw new Error(`HTTP ${resp.status}`);
                    }
                    await OfflineQueue.remove(item.id);
                    synced += 1;
                } catch (err) {
                    failed += 1;
                    await OfflineQueue.markFailed(item.id, err && err.message ? err.message : 'Sync failed');
                }
            }
            if (synced > 0) {
                renderSavedAdviceList();
                renderSavedWeatherAlerts();
                renderAssistantHistory();
            }
            if (failed > 0) {
                showOfflineQueueBanner(t('offlineSyncPartialFail'), true);
            } else if (synced > 0) {
                showOfflineQueueBanner(`${t('offlineSyncSuccess')} (${synced})`, false);
            }
        } finally {
            isSyncingQueue = false;
            await updateNetworkStatusUI();
        }
        return { synced, failed };
    }

    function registerServiceWorker() {
        if (typeof navigator === 'undefined' || !navigator.serviceWorker || typeof navigator.serviceWorker.register !== 'function') {
            return Promise.resolve(null);
        }
        return navigator.serviceWorker.register('./sw.js')
            .then((reg) => {
                if (reg && typeof reg.addEventListener === 'function') {
                    reg.addEventListener('updatefound', () => {
                        const newWorker = reg.installing;
                        if (newWorker && typeof newWorker.addEventListener === 'function') {
                            newWorker.addEventListener('statechange', () => {
                                if (newWorker.state === 'installed' && navigator.serviceWorker.controller) {
                                    showOfflineQueueBanner(t('offlineSwUpdated'), false);
                                }
                            });
                        }
                    });
                }
                return reg;
            })
            .catch(() => null);
    }

    function saveLocalPreferences(prefs) {
        try {
            if (typeof localStorage !== 'undefined') {
                const existing = loadLocalPreferences();
                localStorage.setItem(PREFS_STORAGE_KEY, JSON.stringify({ ...existing, ...prefs }));
            }
        } catch (_err) {
            // Ignore localStorage quota/private-mode errors
        }
    }

    function loadLocalPreferences() {
        try {
            if (typeof localStorage !== 'undefined') {
                const raw = localStorage.getItem(PREFS_STORAGE_KEY);
                return raw ? JSON.parse(raw) : {};
            }
        } catch (_err) {
            return {};
        }
        return {};
    }

    async function persistPreferences(updates) {
        const seq = ++preferenceSaveSeq;
        preferenceUserModified = true;
        saveLocalPreferences(updates);
        const cfg = getConfig();
        if (!cfg.PREFERENCES_URL || typeof fetch !== 'function') return;
        if (activePreferenceController && typeof activePreferenceController.abort === 'function') {
            try {
                activePreferenceController.abort();
            } catch (_e) {}
        }
        const controller = typeof AbortController === 'function' ? new AbortController() : null;
        activePreferenceController = controller;
        try {
            await fetch(cfg.PREFERENCES_URL, {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                keepalive: true,
                signal: controller ? controller.signal : undefined,
                body: JSON.stringify(updates)
            });
        } catch (_err) {
            // Backend may be offline or superseded by newer preference change; localStorage still preserves latest
        } finally {
            if (seq === preferenceSaveSeq && activePreferenceController === controller) {
                activePreferenceController = null;
            }
        }
    }

    async function loadAndApplyPreferences() {
        const startSeq = preferenceSaveSeq;
        let prefs = loadLocalPreferences();
        const cfg = getConfig();
        if (cfg.PREFERENCES_URL && typeof fetch === 'function') {
            try {
                const resp = await fetch(cfg.PREFERENCES_URL);
                if (resp.ok) {
                    const data = await resp.json();
                    if (data && data.preferences) {
                        if (preferenceUserModified || preferenceSaveSeq !== startSeq) {
                            return loadLocalPreferences();
                        }
                        prefs = { ...prefs, ...data.preferences };
                        saveLocalPreferences(prefs);
                    }
                }
            } catch (_err) {
                // Fall back to localStorage preferences
            }
        }

        if (preferenceUserModified || preferenceSaveSeq !== startSeq) {
            return loadLocalPreferences();
        }

        const cropSel = document.getElementById('cropSelect');
        if (cropSel && typeof prefs.default_crop === 'string') {
            cropSel.value = prefs.default_crop;
        }
        const partSel = document.getElementById('plantPartSelect');
        if (partSel && typeof prefs.default_plant_part === 'string') {
            partSel.value = prefs.default_plant_part;
        }
        if (prefs.language === 'hi' || prefs.language === 'en') {
            switchLanguage(prefs.language, false, false);
        }
        return prefs;
    }

    function showHistoryStatus(message, isError = false) {
        const banner = document.getElementById('historyStatusBanner');
        if (!banner) return;
        banner.className = `system-status-banner ${isError ? 'offline' : 'info'}`;
        banner.textContent = message;
        banner.style.display = 'block';
    }

    function switchLanguage(lang, persist = true, refreshHistory = true) {
        currentLang = lang === 'hi' ? 'hi' : 'en';
        if (persist) {
            persistPreferences({ language: currentLang });
        }

        const cropSel = document.getElementById('cropSelect');
        const savedCrop = cropSel ? cropSel.value : '';
        const partSel = document.getElementById('plantPartSelect');
        const savedPart = partSel ? partSel.value : '';
        const diseaseCropSel = document.getElementById('diseaseCropSelect');
        const savedDiseaseCrop = diseaseCropSel ? diseaseCropSel.value : '';
        const diseasePartSel = document.getElementById('diseasePartSelect');
        const savedDiseasePart = diseasePartSel ? diseasePartSel.value : '';
        const weatherCropSel = document.getElementById('weatherCropSelect');
        const savedWeatherCrop = weatherCropSel ? weatherCropSel.value : '';

        document.querySelectorAll('.lang-btn').forEach((btn) => {
            btn.classList.toggle('active', btn.dataset.lang === currentLang);
        });

        document.querySelectorAll('[data-en][data-hi]').forEach((el) => {
            const text = el.getAttribute(currentLang === 'hi' ? 'data-hi' : 'data-en');
            if (text !== null) {
                el.textContent = text;
            }
        });

        document.title = t('title');

        if (cropSel) {
            cropSel.value = savedCrop;
            cropSel.setAttribute('aria-label', currentLang === 'hi' ? 'फसल चुनें' : 'Select crop');
        }
        if (partSel) {
            partSel.value = savedPart;
            partSel.setAttribute('aria-label', currentLang === 'hi' ? 'प्रभावित भाग चुनें' : 'Select affected plant part');
        }
        if (diseaseCropSel) {
            diseaseCropSel.value = savedDiseaseCrop;
            diseaseCropSel.setAttribute('aria-label', currentLang === 'hi' ? 'रोग जांच के लिए फसल चुनें' : 'Select crop for disease check');
        }
        if (diseasePartSel) {
            diseasePartSel.value = savedDiseasePart;
            diseasePartSel.setAttribute('aria-label', currentLang === 'hi' ? 'रोग जांच के लिए प्रभावित भाग चुनें' : 'Select affected plant part for disease check');
        }
        if (weatherCropSel) {
            weatherCropSel.value = savedWeatherCrop || 'Tomato';
            weatherCropSel.setAttribute('aria-label', currentLang === 'hi' ? 'मौसम जोखिम के लिए फसल चुनें' : 'Select crop for weather pest risk');
        }
        const weatherLocInput = document.getElementById('weatherLocationInput');
        if (weatherLocInput) {
            weatherLocInput.setAttribute('placeholder', currentLang === 'hi' ? 'जैसे: नासिक, पुणे, लखनऊ' : 'e.g., Nashik, Pune, Lucknow');
        }
        const assistantInput = document.getElementById('assistantInput');
        if (assistantInput) {
            assistantInput.setAttribute(
                'placeholder',
                currentLang === 'hi'
                    ? 'अपना प्रश्न पूछें (या भेजने से पहले बोलकर संपादित करें)...'
                    : 'Ask a question (or click Speak to dictate and edit before sending)...'
            );
        }
        if (!isListening) {
            setAssistantStatus('assistantStatusReady', 'beneficial');
        }
        updateNetworkStatusUI();

        const previewImg = document.getElementById('previewImage');
        if (previewImg) previewImg.setAttribute('alt', t('previewAlt'));
        const diseasePreviewImg = document.getElementById('diseasePreviewImage');
        if (diseasePreviewImg) diseasePreviewImg.setAttribute('alt', t('previewAlt'));
        const resultImg = document.getElementById('resultImage');
        if (resultImg) resultImg.setAttribute('alt', t('insectAlt'));
        const diseaseResultImg = document.getElementById('diseaseResultImage');
        if (diseaseResultImg) diseaseResultImg.setAttribute('alt', t('diseaseAlt'));
        const gcOrig = document.getElementById('gradcamOriginal');
        if (gcOrig) gcOrig.setAttribute('alt', t('gradcamOrigAlt'));
        const gcOver = document.getElementById('gradcamOverlay');
        if (gcOver) gcOver.setAttribute('alt', t('gradcamOverlayAlt'));
        const problemImg = document.getElementById('problemFieldImg');
        if (problemImg) {
            problemImg.setAttribute('alt', currentLang === 'hi' ? 'कृषि कीटों से प्रभावित फसल की पत्ती' : 'Crop leaf affected by agricultural pests');
        }
        const solutionImg = document.getElementById('solutionImg');
        if (solutionImg) {
            solutionImg.setAttribute('alt', currentLang === 'hi' ? 'AI कीट पहचान स्मार्टफोन से फसल की पत्ती की जांच करते किसान' : 'Farmer inspecting crop leaf with AI pest detection smartphone');
        }
        const aphidImg = document.getElementById('galleryAphidImg');
        if (aphidImg) {
            aphidImg.setAttribute('alt', currentLang === 'hi' ? 'फसल के तने और पत्ती पर हरे एफिड' : 'Green aphids feeding on a crop stem and leaf');
        }
        const ladyImg = document.getElementById('galleryLadybugImg');
        if (ladyImg) {
            ladyImg.setAttribute('alt', currentLang === 'hi' ? 'हरी पत्ती पर सात-धब्बेदार लेडीबग' : 'Seven-spotted ladybug resting on a green leaf');
        }
        const catImg = document.getElementById('galleryCaterpillarImg');
        if (catImg) {
            catImg.setAttribute('alt', currentLang === 'hi' ? 'फसल की पत्ती पर हरा कैटरपिलर' : 'Green agricultural caterpillar on a crop leaf');
        }
        const mobileBtn = document.getElementById('mobileMenuBtn');
        if (mobileBtn) {
            mobileBtn.setAttribute('aria-label', currentLang === 'hi' ? 'नेविगेशन मेनू खोलें या बंद करें' : 'Toggle navigation menu');
        }

        const analyzeBtn = document.getElementById('analyzeBtn');
        if (analyzeBtn && !analyzeBtn.disabled) {
            analyzeBtn.textContent = t('analyze');
        }
        const diseaseAnalyzeBtn = document.getElementById('diseaseAnalyzeBtn');
        if (diseaseAnalyzeBtn && !diseaseAnalyzeBtn.disabled) {
            diseaseAnalyzeBtn.textContent = t('analyzeDisease');
        }

        if (lastPredictionResult) {
            renderPredictionResult(lastPredictionResult, lastAnalyzedImageSrc);
        }
        if (lastDiseaseResult) {
            renderDiseaseResult(lastDiseaseResult, lastDiseaseImageSrc);
        }
        if (lastAdvisorResult) {
            renderTreatmentAdvice(lastAdvisorResult, lastAdvisorContext);
        }
        if (lastWeatherResult) {
            renderWeatherRiskResult(lastWeatherResult);
        }
        if (lastHealthStatus !== null) {
            renderSystemStatus(lastHealthStatus);
        }
        if (refreshHistory) {
            renderHistoryList({ useCacheOnly: Array.isArray(cachedHistoryItems) });
            if (Array.isArray(cachedSavedAdvice)) {
                renderSavedAdviceList({ useCacheOnly: true });
            }
            if (Array.isArray(cachedWeatherAlerts)) {
                renderSavedWeatherAlerts({ useCacheOnly: true });
            }
            if (Array.isArray(cachedAssistantMessages)) {
                renderAssistantHistory({ useCacheOnly: true });
            }
        }
    }

    function renderSystemStatus(health) {
        lastHealthStatus = health;
        const banner = document.getElementById('systemStatusBanner');
        if (!banner) return;

        if (!health || health.offline) {
            banner.className = 'system-status-banner offline';
            banner.textContent = t('statusOffline');
            banner.style.display = 'block';
            return;
        }
        if (health.multiclass_ready) {
            banner.className = 'system-status-banner info';
            banner.textContent = t('statusFullReady');
            banner.style.display = 'block';
            return;
        }
        if (health.gemini_configured) {
            banner.className = 'system-status-banner info';
            banner.textContent = t('statusGeminiReady');
            banner.style.display = 'block';
            return;
        }
        banner.className = 'system-status-banner warn';
        banner.textContent = t('statusSetupNeeded');
        banner.style.display = 'block';
    }

    async function checkBackendHealth() {
        const cfg = getConfig();
        if (!cfg.HEALTH_URL || typeof fetch !== 'function') return;
        try {
            const resp = await fetch(cfg.HEALTH_URL);
            if (!resp.ok) {
                renderSystemStatus({ offline: true });
                return;
            }
            const data = await resp.json();
            renderSystemStatus(data);
        } catch (_err) {
            renderSystemStatus({ offline: true });
        }
    }

    function showInlineError(message) {
        const banner = document.getElementById('inlineErrorBanner');
        const textEl = document.getElementById('inlineErrorText');
        if (banner && textEl) {
            textEl.textContent = message;
            banner.style.display = 'flex';
        }
    }

    function hideInlineError() {
        const banner = document.getElementById('inlineErrorBanner');
        if (banner) {
            banner.style.display = 'none';
        }
    }

    function resetSelectionState() {
        if (activeAnalysisController) {
            activeAnalysisController.abort();
            activeAnalysisController = null;
        }
        lastPredictionResult = null;
        lastAnalyzedImageSrc = '';

        const imageInput = document.getElementById('imageInput');
        if (imageInput) imageInput.value = '';

        const previewImage = document.getElementById('previewImage');
        if (previewImage) previewImage.removeAttribute('src');

        const previewArea = document.getElementById('previewArea');
        if (previewArea) previewArea.style.display = 'none';

        const uploadButtons = document.getElementById('uploadButtons') || document.querySelector('.upload-buttons');
        if (uploadButtons) uploadButtons.style.display = 'flex';

        const resultsSection = document.getElementById('results');
        if (resultsSection) resultsSection.style.display = 'none';

        hideInlineError();
    }

    function handleFileSelect(file) {
        hideInlineError();
        const check = validateImageFile(file);
        if (!check.valid) {
            showInlineError(t(check.errorKey));
            return;
        }

        // Clear any stale prediction before showing new preview
        lastPredictionResult = null;
        const resultsSection = document.getElementById('results');
        if (resultsSection) resultsSection.style.display = 'none';

        const reader = new FileReader();
        reader.onload = (e) => {
            const previewImage = document.getElementById('previewImage');
            const previewArea = document.getElementById('previewArea');
            const uploadButtons = document.getElementById('uploadButtons') || document.querySelector('.upload-buttons');

            if (previewImage) previewImage.src = e.target.result;
            if (previewArea) previewArea.style.display = 'flex';
            if (uploadButtons) uploadButtons.style.display = 'none';
        };
        reader.onerror = () => {
            showInlineError(t('fileReadError'));
        };
        reader.readAsDataURL(file);
    }

    async function openCamera(target = 'insect') {
        const isDisease = target === 'disease';
        const showTargetError = (msg) => (isDisease ? showDiseaseError(msg) : showInlineError(msg));
        if (isDisease) {
            hideDiseaseError();
        } else {
            hideInlineError();
        }
        try {
            if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
                const imageInput = document.getElementById(isDisease ? 'diseaseImageInput' : 'imageInput');
                if (imageInput) {
                    imageInput.setAttribute('capture', 'environment');
                    imageInput.click();
                } else {
                    showTargetError(t('cameraFallbackError'));
                }
                return;
            }

            const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } });

            const modal = document.createElement('div');
            modal.style.cssText = 'position:fixed;inset:0;background:rgba(0,0,0,0.9);z-index:10000;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:1rem;';

            const video = document.createElement('video');
            video.srcObject = stream;
            video.autoplay = true;
            video.playsInline = true;
            video.style.cssText = 'width:100%;max-width:600px;border-radius:10px;';

            const controls = document.createElement('div');
            controls.style.cssText = 'display:flex;gap:1rem;margin-top:1.5rem;';

            const captureBtn = document.createElement('button');
            captureBtn.type = 'button';
            captureBtn.className = 'btn-primary';
            captureBtn.textContent = currentLang === 'hi' ? 'फोटो लें' : 'Capture Photo';

            const cancelBtn = document.createElement('button');
            cancelBtn.type = 'button';
            cancelBtn.className = 'btn-secondary';
            cancelBtn.textContent = currentLang === 'hi' ? 'रद्द करें' : 'Cancel';

            const closeModal = () => {
                stream.getTracks().forEach((track) => track.stop());
                if (modal.parentNode) modal.parentNode.removeChild(modal);
            };

            const modalStatus = document.createElement('p');
            modalStatus.style.cssText = 'color:#FCA5A5;margin-top:0.75rem;font-size:0.95rem;display:none;text-align:center;';

            captureBtn.addEventListener('click', () => {
                if (!video.videoWidth || !video.videoHeight) {
                    modalStatus.textContent = t('cameraCaptureError');
                    modalStatus.style.display = 'block';
                    showTargetError(t('cameraCaptureError'));
                    return;
                }
                modalStatus.style.display = 'none';
                const canvas = document.createElement('canvas');
                canvas.width = video.videoWidth;
                canvas.height = video.videoHeight;
                const ctx = canvas.getContext('2d');
                if (!ctx) {
                    closeModal();
                    showTargetError(t('cameraCaptureError'));
                    return;
                }
                ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
                canvas.toBlob(
                    (blob) => {
                        closeModal();
                        if (!blob) {
                            showTargetError(t('cameraCaptureError'));
                            return;
                        }
                        const file = new File([blob], 'camera-photo.jpg', { type: 'image/jpeg' });
                        if (isDisease) {
                            handleDiseaseFileSelect(file);
                        } else {
                            handleFileSelect(file);
                        }
                    },
                    'image/jpeg',
                    0.9
                );
            });

            cancelBtn.addEventListener('click', closeModal);
            modal.addEventListener('click', (e) => {
                if (e.target === modal) closeModal();
            });

            controls.appendChild(captureBtn);
            controls.appendChild(cancelBtn);
            modal.appendChild(video);
            modal.appendChild(modalStatus);
            modal.appendChild(controls);
            document.body.appendChild(modal);
        } catch (err) {
            showTargetError(t('cameraFallbackError'));
        }
    }

    function showDiseaseError(message) {
        const banner = document.getElementById('diseaseErrorBanner');
        const text = document.getElementById('diseaseErrorText');
        if (banner && text) {
            text.textContent = message;
            banner.style.display = 'flex';
        }
    }

    function hideDiseaseError() {
        const banner = document.getElementById('diseaseErrorBanner');
        if (banner) banner.style.display = 'none';
    }

    function resetDiseaseSelectionState() {
        hideDiseaseError();
        const imageInput = document.getElementById('diseaseImageInput');
        const previewImage = document.getElementById('diseasePreviewImage');
        const previewArea = document.getElementById('diseasePreviewArea');
        const uploadButtons = document.getElementById('diseaseUploadButtons');
        const resultsSection = document.getElementById('diseaseResults');

        if (imageInput) imageInput.value = '';
        if (previewImage) {
            previewImage.removeAttribute('src');
        }
        if (previewArea) previewArea.style.display = 'none';
        if (uploadButtons) uploadButtons.style.display = 'flex';
        if (resultsSection) resultsSection.style.display = 'none';

        lastDiseaseResult = null;
        lastDiseaseImageSrc = '';
    }

    function handleDiseaseFileSelect(file) {
        hideDiseaseError();
        const check = validateImageFile(file);
        if (!check.valid) {
            showDiseaseError(t(check.errorKey));
            return;
        }

        if (typeof FileReader === 'undefined') return;
        const reader = new FileReader();
        reader.onload = (e) => {
            const previewImage = document.getElementById('diseasePreviewImage');
            const previewArea = document.getElementById('diseasePreviewArea');
            const uploadButtons = document.getElementById('diseaseUploadButtons');
            if (previewImage) previewImage.src = e.target.result;
            if (previewArea) previewArea.style.display = 'block';
            if (uploadButtons) uploadButtons.style.display = 'none';
        };
        reader.onerror = () => {
            showDiseaseError(t('fileReadError'));
        };
        reader.readAsDataURL(file);
    }

    function renderDiseaseResult(data, imageSrc) {
        lastDiseaseResult = data;
        lastDiseaseImageSrc = imageSrc;
        const resultsSection = document.getElementById('diseaseResults');
        const resultImage = document.getElementById('diseaseResultImage');
        if (!resultsSection || !resultImage) return;

        const localized = localizeResult(data, currentLang);
        if (imageSrc) {
            resultImage.src = imageSrc;
        }

        const nameEl = document.getElementById('diseaseName');
        const sciEl = document.getElementById('diseaseScientific');
        const badgeEl = document.getElementById('diseaseSeverityBadge');
        const cropEl = document.getElementById('diseaseCropName');
        const catEl = document.getElementById('diseaseCategory');
        const healthyEl = document.getElementById('diseaseHealthyStatus');
        const sevEl = document.getElementById('diseaseSeverity');
        const sympEl = document.getElementById('diseaseSymptoms');
        const causeEl = document.getElementById('diseaseCauses');
        const confEl = document.getElementById('diseaseConfidenceNote');
        const nextEl = document.getElementById('diseaseNextSteps');

        const diseaseLabel = localized.disease_name || localized.name || data.disease_name || data.name || 'Unknown';
        if (nameEl) nameEl.textContent = diseaseLabel;
        if (sciEl) sciEl.textContent = localized.scientific || data.scientific || 'N/A';
        if (cropEl) cropEl.textContent = localized.crop_name || data.crop_name || 'N/A';
        if (catEl) catEl.textContent = localized.disease_category || localized.family || data.disease_category || 'N/A';

        const healthyText = localized.is_healthy === true
            ? (currentLang === 'hi' ? 'स्वस्थ (कोई स्पष्ट रोग नहीं)' : 'Healthy (No obvious disease)')
            : (localized.is_healthy === false && localized.is_plant !== false
                ? (currentLang === 'hi' ? 'रोग के लक्षण मौजूद' : 'Disease symptoms detected')
                : (currentLang === 'hi' ? 'अनिश्चित' : 'Uncertain'));
        if (healthyEl) healthyEl.textContent = healthyText;

        const sevText = localized.severity || localized.harmful || data.severity || t('unknownStatus');
        if (sevEl) sevEl.textContent = sevText;
        if (sympEl) sympEl.textContent = localized.symptoms || localized.description || data.symptoms || '-';
        if (causeEl) causeEl.textContent = localized.causes || localized.habitat || data.causes || '-';
        if (confEl) confEl.textContent = localized.confidence_note || data.confidence_note || '-';
        if (nextEl) nextEl.textContent = localized.next_steps || localized.recommendation || data.next_steps || '-';

        if (badgeEl) {
            const sevCode = localized.severity_code || data.severity_code || 'uncertain';
            badgeEl.className = `status-badge ${sevCode}`;
            badgeEl.textContent = sevText;
            badgeEl.style.display = 'inline-block';
        }

        resultsSection.style.display = 'block';
    }

    function imageToBase64(imageElement) {
        return new Promise((resolve, reject) => {
            const process = () => {
                try {
                    const canvas = document.createElement('canvas');
                    const ctx = canvas.getContext('2d');
                    if (!ctx) {
                        reject(new Error('Canvas context unavailable'));
                        return;
                    }
                    const maxDim = 1024;
                    let width = imageElement.naturalWidth || imageElement.width;
                    let height = imageElement.naturalHeight || imageElement.height;
                    if (!width || !height) {
                        reject(new Error('Invalid image dimensions'));
                        return;
                    }
                    if (width > maxDim || height > maxDim) {
                        const ratio = Math.min(maxDim / width, maxDim / height);
                        width = Math.round(width * ratio);
                        height = Math.round(height * ratio);
                    }
                    canvas.width = width;
                    canvas.height = height;
                    ctx.drawImage(imageElement, 0, 0, width, height);
                    const dataUrl = canvas.toDataURL('image/jpeg', 0.85);
                    const base64Data = dataUrl.split(',')[1];
                    if (!base64Data) {
                        reject(new Error('Empty base64 output'));
                        return;
                    }
                    resolve(base64Data);
                } catch (err) {
                    reject(err);
                }
            };

            if (!imageElement.complete) {
                imageElement.onload = process;
                imageElement.onerror = () => reject(new Error('Image failed to load'));
            } else {
                process();
            }
        });
    }

    const LEGACY_HI_TERMS = {
        'aphid': 'एफिड (माहू / चेपा)',
        'ladybug': 'लेडीबग (सोनपंखी भृंग)',
        'ladybird': 'लेडीबर्ड (सोनपंखी भृंग)',
        'ladybird beetle': 'लेडीबर्ड भृंग',
        'caterpillar': 'कैटरपिलर (इल्ली / सूंडी)',
        'beetle': 'भृंग (बीटल)',
        'grasshopper': 'टिड्डा (ग्रासहॉपर)',
        'spider': 'मकड़ी',
        'ant': 'चींटी',
        'bee': 'मधुमक्खी',
        'butterfly': 'तितली',
        'moth': 'पतंगा (मॉथ)',
        'unknown / not an insect': 'अज्ञात / कीट नहीं है',
        'unknown insect': 'अज्ञात कीट',
        'unknown': 'अज्ञात',
        'yes - harmful': 'हाँ - हानिकारक',
        'no - beneficial': 'नहीं - लाभकारी',
        'variable': 'प्रजाति पर निर्भर',
        'n/a': 'उपलब्ध नहीं',
        'no description available.': 'कोई विवरण उपलब्ध नहीं है।'
    };

    function localizeResult(data, lang) {
        if (data && data.translations && data.translations[lang]) {
            return data.translations[lang];
        }
        if (lang !== 'hi' || !data) {
            return data || {};
        }
        const LEGACY_HI_GROUP_KEYWORDS = [
            ['ladybird', 'लेडीबर्ड'],
            ['ladybug', 'लेडीबग'],
            ['caterpillar', 'इल्ली'],
            ['armyworm', 'इल्ली'],
            ['aphid', 'एफिड'],
            ['beetle', 'भृंग'],
            ['grasshopper', 'टिड्डा'],
            ['butterfly', 'तितली'],
            ['moth', 'पतंगा'],
            ['spider', 'मकड़ी'],
            ['ant', 'चींटी'],
            ['bee', 'मधुमक्खी']
        ];
        const mapTerm = (val) => {
            if (!val) return val;
            const key = String(val).trim().toLowerCase();
            return LEGACY_HI_TERMS[key] || val;
        };
        const mapLegacyName = (val) => {
            if (!val) return val;
            const raw = String(val).trim();
            const key = raw.toLowerCase();
            if (LEGACY_HI_TERMS[key]) return LEGACY_HI_TERMS[key];
            for (const [kw, hiLabel] of LEGACY_HI_GROUP_KEYWORDS) {
                if (new RegExp(`\\b${kw}\\b`, 'i').test(raw)) {
                    return `${hiLabel} (${raw})`;
                }
            }
            return raw;
        };
        return {
            ...data,
            name: mapLegacyName(data.name),
            harmful: mapTerm(data.harmful),
            family: mapTerm(data.family),
            habitat: mapTerm(data.habitat),
            description: mapTerm(data.description)
        };
    }

    function renderPredictionResult(data, imageSrc) {
        lastPredictionResult = data;
        lastAnalyzedImageSrc = imageSrc;
        const resultsSection = document.getElementById('results');
        const resultImage = document.getElementById('resultImage');
        if (!resultsSection || !resultImage) return;

        const localized = localizeResult(data, currentLang);

        resultImage.src = imageSrc;

        const nameEl = document.getElementById('insectName');
        const sciEl = document.getElementById('scientificName');
        const familyEl = document.getElementById('family');
        const habitatEl = document.getElementById('habitat');
        const harmfulEl = document.getElementById('harmful');
        const preventionEl = document.getElementById('prevention');
        const recEl = document.getElementById('recommendation');
        const descEl = document.getElementById('description');
        const badgeEl = document.getElementById('statusBadge');

        if (nameEl) {
            let label = localized.name || data.name || 'Unknown';
            if (typeof data.confidence === 'number' && Number.isFinite(data.confidence)) {
                label += ` (${(data.confidence * 100).toFixed(1)}% ${t('confidenceSuffix')})`;
            }
            nameEl.textContent = label;
        }
        if (sciEl) sciEl.textContent = localized.scientific || data.scientific || 'N/A';
        if (familyEl) familyEl.textContent = localized.family || data.family || 'N/A';
        if (habitatEl) habitatEl.textContent = localized.habitat || data.habitat || 'N/A';
        if (harmfulEl) harmfulEl.textContent = localized.harmful || data.harmful || 'Unknown';
        if (preventionEl) preventionEl.textContent = localized.prevention || data.prevention || '-';
        if (recEl) recEl.textContent = localized.recommendation || data.recommendation || '-';
        if (descEl) descEl.textContent = localized.description || data.description || '-';

        if (badgeEl) {
            const statusCode = localized.status_code || data.status_code || (data.is_insect === false ? 'unknown' : '');
            if (statusCode) {
                badgeEl.className = `status-badge ${statusCode}`;
                let badgeText = localized.harmful || data.harmful || statusCode;
                if (data.verification_status === 'unverified_local_prediction' || (data.is_verified_insect === false && data.is_insect === true)) {
                    badgeText += currentLang === 'hi' ? ' · असत्यापित (लोकल CNN)' : ' · Unverified (Local CNN)';
                }
                badgeEl.textContent = badgeText;
                badgeEl.style.display = 'inline-block';
            } else {
                badgeEl.style.display = 'none';
            }
        }

        // Confidence Dashboard (only rendered for verified multiclass predictions)
        const dashEl = document.getElementById('confidenceDashboard');
        const listEl = document.getElementById('topPredictionsList');
        if (dashEl && listEl) {
            listEl.innerHTML = '';
            if (Array.isArray(data.top_predictions) && data.top_predictions.length > 0) {
                data.top_predictions.slice(0, 3).forEach((item) => {
                    const pct = Math.max(0, Math.min(100, (Number(item.confidence) || 0) * 100));
                    const row = document.createElement('div');
                    row.className = 'pred-bar-row';
                    row.innerHTML = `
                        <span>${escapeHtml(translateClassLabel(item.class, currentLang))}</span>
                        <div class="pred-bar-track"><div class="pred-bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
                        <span>${pct.toFixed(1)}%</span>
                    `;
                    listEl.appendChild(row);
                });
                dashEl.style.display = 'block';
            } else {
                dashEl.style.display = 'none';
            }
        }

        // Grad-CAM Explainability section
        const gradcamSec = document.getElementById('gradcamSection');
        const gradcamGrid = document.getElementById('gradcamGrid');
        const gradcamOrig = document.getElementById('gradcamOriginal');
        const gradcamOverlay = document.getElementById('gradcamOverlay');
        const gradcamNotice = document.getElementById('gradcamNotice');

        if (gradcamSec && gradcamGrid && gradcamNotice) {
            gradcamSec.style.display = 'block';
            if (data.gradcam_overlay && gradcamOrig && gradcamOverlay) {
                gradcamOrig.src = imageSrc;
                gradcamOverlay.src = data.gradcam_overlay;
                gradcamGrid.style.display = 'grid';
                gradcamNotice.style.display = 'none';
            } else {
                gradcamGrid.style.display = 'none';
                gradcamNotice.textContent = t('gradcamUnavailable');
                gradcamNotice.style.display = 'block';
            }
        }

        resultsSection.style.display = 'block';
    }

    function escapeHtml(str) {
        return str
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }

    async function makeThumbnail(src, maxSize = 240) {
        return new Promise((resolve) => {
            const img = new Image();
            img.onload = () => {
                const canvas = document.createElement('canvas');
                const ratio = Math.min(maxSize / img.width, maxSize / img.height, 1);
                canvas.width = Math.round(img.width * ratio);
                canvas.height = Math.round(img.height * ratio);
                const ctx = canvas.getContext('2d');
                if (!ctx) {
                    resolve(src);
                    return;
                }
                ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
                resolve(canvas.toDataURL('image/jpeg', 0.7));
            };
            img.onerror = () => resolve(src);
            img.src = src;
        });
    }

    function resolveRecordImageSrc(item) {
        const cfg = getConfig();
        if (item.image_url) {
            if (item.image_url.startsWith('http') || item.image_url.startsWith('data:')) {
                return item.image_url;
            }
            return `${cfg.API_BASE_URL || ''}${item.image_url}`;
        }
        return item.thumbnail || '';
    }

    async function fetchAuthoritativeHistory() {
        const cfg = getConfig();
        let idbItems = [];
        try {
            idbItems = await HistoryStore.getAll();
        } catch (_err) {
            idbItems = [];
        }

        if (cfg.IDENTIFICATIONS_URL && typeof fetch === 'function') {
            try {
                // Only sync legacy/unsynced IndexedDB records into SQLite without deleting IndexedDB
                const unsynced = idbItems.filter((r) => !r.synced && !r.record_id);
                if (unsynced.length > 0 && cfg.IDENTIFICATIONS_SYNC_URL) {
                    const syncResp = await fetch(cfg.IDENTIFICATIONS_SYNC_URL, {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ records: unsynced })
                    });
                    if (syncResp.ok) {
                        const syncData = await syncResp.json();
                        if (Array.isArray(syncData.identifications)) {
                            const tsMap = {};
                            syncData.identifications.forEach((s) => {
                                if (s && s.timestamp) tsMap[s.timestamp] = s.id;
                            });
                            await HistoryStore.markSynced(unsynced.map((u) => u.id), tsMap).catch(() => {});
                            return syncData.identifications;
                        }
                    }
                }
                const resp = await fetch(cfg.IDENTIFICATIONS_URL);
                if (resp.ok) {
                    const data = await resp.json();
                    if (Array.isArray(data.identifications)) {
                        return data.identifications;
                    }
                }
            } catch (_err) {
                // Backend offline; fall back to IndexedDB
            }
        }
        return idbItems;
    }

    async function renderHistoryList(options = {}) {
        const useCacheOnly = Boolean(options && options.useCacheOnly);
        const listEl = document.getElementById('historyList');
        const emptyEl = document.getElementById('historyEmpty');
        if (!listEl || !emptyEl) return;

        try {
            const items = (useCacheOnly && Array.isArray(cachedHistoryItems))
                ? cachedHistoryItems
                : await fetchAuthoritativeHistory();
            cachedHistoryItems = items;
            listEl.innerHTML = '';
            if (!items.length) {
                emptyEl.style.display = 'block';
                return;
            }
            emptyEl.style.display = 'none';

            items.forEach((item) => {
                const card = document.createElement('div');
                card.className = 'history-card';
                const isDisease = Boolean(item.result && item.result.analysis_type === 'crop_disease');
                const localized = localizeResult(item.result, currentLang);
                const dateStr = new Date(item.timestamp).toLocaleString(currentLang === 'hi' ? 'hi-IN' : 'en-US');
                const confStr = typeof item.result.confidence === 'number'
                    ? ` · ${(item.result.confidence * 100).toFixed(1)}%`
                    : '';
                const imgSrc = resolveRecordImageSrc(item);

                const titleText = isDisease
                    ? (localized.disease_name || localized.name || 'Unknown')
                    : (localized.name || 'Unknown');
                const metaLead = isDisease
                    ? `${localized.crop_name ? localized.crop_name + ' · ' : ''}${localized.severity || localized.harmful || ''}`
                    : `${localized.harmful || ''}${confStr}`;

                const imgHtml = imgSrc
                    ? `<img class="history-thumb" src="${imgSrc}" alt="${escapeHtml(titleText)}">`
                    : `<div class="history-thumb history-thumb-empty" aria-hidden="true" style="display:flex;align-items:center;justify-content:center;font-size:2.2rem;">${isDisease ? '🌿' : '🐛'}</div>`;

                const typePill = `<span class="history-type-pill ${isDisease ? 'disease' : 'insect'}">${escapeHtml(t(isDisease ? 'typeDisease' : 'typeInsect'))}</span>`;

                card.innerHTML = `
                    ${imgHtml}
                    <div class="history-body">
                        ${typePill}
                        <h4>${escapeHtml(titleText)}</h4>
                        <div class="history-meta">${escapeHtml(metaLead)}<br>${escapeHtml(dateStr)}</div>
                    </div>
                    <div class="history-actions">
                        <button type="button" class="btn-primary history-view-btn">${escapeHtml(t('viewRecord'))}</button>
                        <button type="button" class="btn-secondary history-del-btn">${escapeHtml(t('deleteRecord'))}</button>
                    </div>
                `;

                card.querySelector('.history-view-btn').addEventListener('click', () => {
                    if (isDisease) {
                        lastDiseaseResult = item.result;
                        lastDiseaseImageSrc = imgSrc;
                        renderDiseaseResult(item.result, imgSrc);
                        if (item.id) {
                            persistPreferences({ last_viewed_record_id: item.id });
                        }
                        const diseaseResultsSec = document.getElementById('diseaseResults');
                        if (diseaseResultsSec) diseaseResultsSec.scrollIntoView({ behavior: 'smooth' });
                    } else {
                        lastPredictionResult = item.result;
                        lastAnalyzedImageSrc = imgSrc;
                        renderPredictionResult(item.result, imgSrc);
                        if (item.id) {
                            persistPreferences({ last_viewed_record_id: item.id });
                        }
                        const resultsSec = document.getElementById('results');
                        if (resultsSec) resultsSec.scrollIntoView({ behavior: 'smooth' });
                    }
                });

                card.querySelector('.history-del-btn').addEventListener('click', async () => {
                    const cfg = getConfig();
                    if (item.id && cfg.IDENTIFICATIONS_URL && typeof fetch === 'function') {
                        try {
                            await fetch(`${cfg.IDENTIFICATIONS_URL}/${item.id}`, { method: 'DELETE' });
                        } catch (_err) {
                            showHistoryStatus(t('storageError'), true);
                        }
                    }
                    try {
                        if (HistoryStore.removeByRecordOrTimestamp) {
                            await HistoryStore.removeByRecordOrTimestamp(item.id, item.timestamp);
                        } else {
                            await HistoryStore.remove(item.id);
                        }
                    } catch (_err) {}
                    renderHistoryList();
                });

                listEl.appendChild(card);
            });
        } catch (_err) {
            emptyEl.style.display = 'block';
        }
    }

    async function analyzeInsect() {
        hideInlineError();
        const previewImage = document.getElementById('previewImage');
        const analyzeBtn = document.getElementById('analyzeBtn') || document.querySelector('.analyze-btn');

        if (!previewImage || !previewImage.src) {
            showInlineError(t('noImage'));
            return;
        }
        if (isAppOffline()) {
            showInlineError(t('offlineLiveAiUnavailable'));
            return;
        }

        if (activeAnalysisController) {
            activeAnalysisController.abort();
        }
        activeAnalysisController = new AbortController();

        if (analyzeBtn) {
            analyzeBtn.textContent = t('analyzing');
            analyzeBtn.disabled = true;
            analyzeBtn.style.opacity = '0.7';
        }

        try {
            const cfg = getConfig();
            const imageBase64 = await imageToBase64(previewImage);
            const crop = (document.getElementById('cropSelect') && document.getElementById('cropSelect').value) || '';
            const plantPart = (document.getElementById('plantPartSelect') && document.getElementById('plantPartSelect').value) || '';

            const resp = await fetch(cfg.ANALYZE_URL, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                signal: activeAnalysisController.signal,
                body: JSON.stringify({
                    image: imageBase64,
                    lang: currentLang,
                    crop,
                    plant_part: plantPart,
                    include_gradcam: true
                })
            });

            const payload = await resp.json().catch(() => ({}));
            if (!resp.ok || !payload.success) {
                if (resp.status === 503 && payload.error === 'GEMINI_TEMPORARY_UNAVAILABLE') {
                    throw new Error(t('geminiBusy'));
                }
                throw new Error(payload.message || t('analysisFailed'));
            }

            lastPredictionResult = payload;
            lastAnalyzedImageSrc = previewImage.src;
            renderPredictionResult(payload, previewImage.src);

            const resultsSection = document.getElementById('results');
            if (resultsSection) resultsSection.scrollIntoView({ behavior: 'smooth' });

            // Save to IndexedDB history (marked synced if backend already persisted it)
            try {
                const thumb = await makeThumbnail(previewImage.src);
                await HistoryStore.add({
                    timestamp: Date.now(),
                    thumbnail: thumb,
                    record_id: payload.record_id || null,
                    synced: Boolean(payload.record_id),
                    result: payload
                });
                renderHistoryList();
            } catch (_historyErr) {
                // Non-fatal: history storage failure shouldn't break prediction display
            }
        } catch (err) {
            if (err && err.name === 'AbortError') return;
            showInlineError((err && err.message) || t('analysisFailed'));
        } finally {
            activeAnalysisController = null;
            if (analyzeBtn) {
                analyzeBtn.textContent = t('analyze');
                analyzeBtn.disabled = false;
                analyzeBtn.style.opacity = '1';
            }
        }
    }

    async function analyzeCropDisease() {
        hideDiseaseError();
        const previewImage = document.getElementById('diseasePreviewImage');
        const analyzeBtn = document.getElementById('diseaseAnalyzeBtn');

        if (!previewImage || !previewImage.src) {
            showDiseaseError(t('noImage'));
            return;
        }
        if (isAppOffline()) {
            showDiseaseError(t('offlineLiveAiUnavailable'));
            return;
        }

        if (activeDiseaseController) {
            activeDiseaseController.abort();
        }
        activeDiseaseController = new AbortController();

        if (analyzeBtn) {
            analyzeBtn.textContent = t('analyzingDisease');
            analyzeBtn.disabled = true;
            analyzeBtn.style.opacity = '0.7';
        }

        try {
            const cfg = getConfig();
            const endpoint = cfg.DISEASE_ANALYZE_URL || (cfg.API_BASE_URL ? `${cfg.API_BASE_URL}/analyze-disease` : 'http://localhost:5000/analyze-disease');
            const imageBase64 = await imageToBase64(previewImage);
            const crop = (document.getElementById('diseaseCropSelect') && document.getElementById('diseaseCropSelect').value) || '';
            const plantPart = (document.getElementById('diseasePartSelect') && document.getElementById('diseasePartSelect').value) || '';

            const resp = await fetch(endpoint, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                signal: activeDiseaseController.signal,
                body: JSON.stringify({
                    image: imageBase64,
                    lang: currentLang,
                    crop,
                    plant_part: plantPart
                })
            });

            const payload = await resp.json().catch(() => ({}));
            if (!resp.ok || !payload.success) {
                if (resp.status === 503 && payload.error === 'GEMINI_TEMPORARY_UNAVAILABLE') {
                    throw new Error(t('geminiBusy'));
                }
                throw new Error(payload.message || t('diseaseFailed'));
            }

            lastDiseaseResult = payload;
            lastDiseaseImageSrc = previewImage.src;
            renderDiseaseResult(payload, previewImage.src);

            const resultsSection = document.getElementById('diseaseResults');
            if (resultsSection) resultsSection.scrollIntoView({ behavior: 'smooth' });

            try {
                const thumb = await makeThumbnail(previewImage.src);
                await HistoryStore.add({
                    timestamp: Date.now(),
                    thumbnail: thumb,
                    record_id: payload.record_id || null,
                    synced: Boolean(payload.record_id),
                    result: payload
                });
                renderHistoryList();
            } catch (_historyErr) {
                // Non-fatal
            }
        } catch (err) {
            if (err && err.name === 'AbortError') return;
            showDiseaseError((err && err.message) || t('diseaseFailed'));
        } finally {
            activeDiseaseController = null;
            if (analyzeBtn) {
                analyzeBtn.textContent = t('analyzeDisease');
                analyzeBtn.disabled = false;
                analyzeBtn.style.opacity = '1';
            }
        }
    }

    function setupEventListeners() {
        if (listenersBound) return;
        listenersBound = true;

        document.querySelectorAll('.lang-btn').forEach((btn) => {
            btn.addEventListener('click', () => switchLanguage(btn.dataset.lang));
        });

        document.querySelectorAll('.start-btn, .hero-cta').forEach((btn) => {
            btn.addEventListener('click', () => {
                closeMobileMenu();
                const el = document.getElementById('identify');
                if (el) el.scrollIntoView({ behavior: 'smooth' });
            });
        });

        const learnMoreBtn = document.querySelector('.hero-buttons .btn-secondary');
        if (learnMoreBtn) {
            learnMoreBtn.addEventListener('click', () => {
                const about = document.getElementById('about') || document.querySelector('.problem-section');
                if (about) about.scrollIntoView({ behavior: 'smooth' });
            });
        }

        const cameraBtn = document.getElementById('cameraBtn');
        if (cameraBtn) cameraBtn.addEventListener('click', openCamera);

        const uploadPhotoBtn = document.getElementById('uploadPhotoBtn');
        const imageInput = document.getElementById('imageInput');
        if (uploadPhotoBtn && imageInput) {
            uploadPhotoBtn.addEventListener('click', () => imageInput.click());
            imageInput.addEventListener('change', (e) => {
                if (e.target.files && e.target.files[0]) {
                    handleFileSelect(e.target.files[0]);
                }
            });
        }

        const uploadCard = document.querySelector('.upload-card');
        if (uploadCard) {
            uploadCard.addEventListener('dragover', (e) => {
                e.preventDefault();
                uploadCard.style.borderColor = '#50C878';
                uploadCard.style.background = '#F0FDF4';
            });
            uploadCard.addEventListener('dragleave', () => {
                uploadCard.style.borderColor = '#E0E0E0';
                uploadCard.style.background = '#FFFFFF';
            });
            uploadCard.addEventListener('drop', (e) => {
                e.preventDefault();
                uploadCard.style.borderColor = '#E0E0E0';
                uploadCard.style.background = '#FFFFFF';
                const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
                if (file) handleFileSelect(file);
            });
        }

        const analyzeBtn = document.getElementById('analyzeBtn');
        if (analyzeBtn) analyzeBtn.addEventListener('click', analyzeInsect);

        const retryBtn = document.getElementById('retryBtn');
        if (retryBtn) retryBtn.addEventListener('click', analyzeInsect);

        const removeBtn = document.getElementById('removeBtn');
        if (removeBtn) removeBtn.addEventListener('click', resetSelectionState);

        const diseaseImageInput = document.getElementById('diseaseImageInput');
        if (diseaseImageInput) {
            diseaseImageInput.addEventListener('change', (e) => {
                if (e.target.files && e.target.files[0]) {
                    handleDiseaseFileSelect(e.target.files[0]);
                }
            });
        }

        const diseaseUploadPhotoBtn = document.getElementById('diseaseUploadPhotoBtn');
        if (diseaseUploadPhotoBtn && diseaseImageInput) {
            diseaseUploadPhotoBtn.addEventListener('click', () => {
                diseaseImageInput.removeAttribute('capture');
                diseaseImageInput.click();
            });
        }

        const diseaseCameraBtn = document.getElementById('diseaseCameraBtn');
        if (diseaseCameraBtn) {
            diseaseCameraBtn.addEventListener('click', () => openCamera('disease'));
        }

        const diseaseAnalyzeBtn = document.getElementById('diseaseAnalyzeBtn');
        if (diseaseAnalyzeBtn) diseaseAnalyzeBtn.addEventListener('click', analyzeCropDisease);

        const diseaseRetryBtn = document.getElementById('diseaseRetryBtn');
        if (diseaseRetryBtn) diseaseRetryBtn.addEventListener('click', analyzeCropDisease);

        const diseaseRemoveBtn = document.getElementById('diseaseRemoveBtn');
        if (diseaseRemoveBtn) diseaseRemoveBtn.addEventListener('click', resetDiseaseSelectionState);

        const getInsectAdviceBtn = document.getElementById('getInsectAdviceBtn');
        if (getInsectAdviceBtn) {
            getInsectAdviceBtn.addEventListener('click', () => {
                const ctx = buildAdvisorContextFromInsect();
                if (!ctx) {
                    showInlineError(t('adviceNoContext'));
                    return;
                }
                requestTreatmentAdvice(ctx);
            });
        }

        const getDiseaseAdviceBtn = document.getElementById('getDiseaseAdviceBtn');
        if (getDiseaseAdviceBtn) {
            getDiseaseAdviceBtn.addEventListener('click', () => {
                const ctx = buildAdvisorContextFromDisease();
                if (!ctx) {
                    showDiseaseError(t('adviceNoContext'));
                    return;
                }
                requestTreatmentAdvice(ctx);
            });
        }

        const regenerateAdviceBtn = document.getElementById('regenerateAdviceBtn');
        if (regenerateAdviceBtn) {
            regenerateAdviceBtn.addEventListener('click', () => {
                if (lastAdvisorContext) {
                    requestTreatmentAdvice(lastAdvisorContext);
                }
            });
        }

        const advisorRetryBtn = document.getElementById('advisorRetryBtn');
        if (advisorRetryBtn) {
            advisorRetryBtn.addEventListener('click', () => {
                if (lastAdvisorContext) {
                    requestTreatmentAdvice(lastAdvisorContext);
                }
            });
        }

        const advisorClearBtn = document.getElementById('advisorClearBtn');
        if (advisorClearBtn) advisorClearBtn.addEventListener('click', resetAdvisorState);

        const checkWeatherRiskBtn = document.getElementById('checkWeatherRiskBtn');
        if (checkWeatherRiskBtn) checkWeatherRiskBtn.addEventListener('click', () => checkWeatherRisk());

        const refreshWeatherBtn = document.getElementById('refreshWeatherBtn');
        if (refreshWeatherBtn) refreshWeatherBtn.addEventListener('click', () => checkWeatherRisk());

        const weatherRetryBtn = document.getElementById('weatherRetryBtn');
        if (weatherRetryBtn) weatherRetryBtn.addEventListener('click', () => checkWeatherRisk());

        const useLocationBtn = document.getElementById('useLocationBtn');
        if (useLocationBtn) useLocationBtn.addEventListener('click', requestBrowserGeolocation);

        const weatherLocationInput = document.getElementById('weatherLocationInput');
        if (weatherLocationInput) {
            weatherLocationInput.addEventListener('input', () => {
                lastWeatherCoords = null;
            });
        }

        const clearHistoryBtn = document.getElementById('clearHistoryBtn');
        if (clearHistoryBtn) {
            clearHistoryBtn.addEventListener('click', async () => {
                if (typeof window !== 'undefined' && window.confirm && !window.confirm(t('confirmClearHistory'))) {
                    return;
                }
                const cfg = getConfig();
                if (cfg.IDENTIFICATIONS_URL && typeof fetch === 'function') {
                    try {
                        await fetch(cfg.IDENTIFICATIONS_URL, { method: 'DELETE' });
                    } catch (_err) {
                        showHistoryStatus(t('storageError'), true);
                    }
                }
                try {
                    await HistoryStore.clear();
                } catch (_err) {}
                renderHistoryList();
            });
        }

        const cropSel = document.getElementById('cropSelect');
        if (cropSel) {
            cropSel.addEventListener('change', (e) => persistPreferences({ default_crop: e.target.value }));
        }
        const partSel = document.getElementById('plantPartSelect');
        if (partSel) {
            partSel.addEventListener('change', (e) => persistPreferences({ default_plant_part: e.target.value }));
        }

        const exportBtn = document.getElementById('exportDataBtn');
        if (exportBtn) {
            exportBtn.addEventListener('click', async () => {
                const cfg = getConfig();
                const dateStamp = new Date().toISOString().slice(0, 10);
                try {
                    let downloadBlob = null;
                    let filename = `agripest-data-${dateStamp}.zip`;
                    if (cfg.DATA_EXPORT_URL && typeof fetch === 'function') {
                        const resp = await fetch(`${cfg.DATA_EXPORT_URL}?format=zip`);
                        if (resp.ok) {
                            downloadBlob = await resp.blob();
                        }
                    }
                    if (!downloadBlob) {
                        const bundle = {
                            exported_at: new Date().toISOString(),
                            preferences: loadLocalPreferences(),
                            identifications: await HistoryStore.getAll()
                        };
                        downloadBlob = new Blob([JSON.stringify(bundle, null, 2)], { type: 'application/json' });
                        filename = `agripest-data-${dateStamp}.json`;
                    }
                    const url = URL.createObjectURL(downloadBlob);
                    const a = document.createElement('a');
                    a.href = url;
                    a.download = filename;
                    document.body.appendChild(a);
                    a.click();
                    document.body.removeChild(a);
                    setTimeout(() => URL.revokeObjectURL(url), 1000);
                    showHistoryStatus(t('exportSuccess'));
                } catch (_err) {
                    showHistoryStatus(t('storageError'), true);
                }
            });
        }

        const importBtn = document.getElementById('importDataBtn');
        const importInput = document.getElementById('importDataInput');
        if (importBtn && importInput) {
            importBtn.addEventListener('click', () => importInput.click());
            importInput.addEventListener('change', async (e) => {
                const file = e.target.files && e.target.files[0];
                if (!file) return;
                try {
                    const cfg = getConfig();
                    if (cfg.DATA_IMPORT_URL && typeof fetch === 'function') {
                        let resp;
                        if (file.name && file.name.toLowerCase().endsWith('.zip')) {
                            const form = new FormData();
                            form.append('file', file);
                            resp = await fetch(cfg.DATA_IMPORT_URL, { method: 'POST', body: form });
                        } else {
                            const text = await file.text();
                            const parsed = JSON.parse(text);
                            resp = await fetch(cfg.DATA_IMPORT_URL, {
                                method: 'POST',
                                headers: { 'Content-Type': 'application/json' },
                                body: JSON.stringify(parsed)
                            });
                        }
                        if (!resp.ok) throw new Error('Import failed');
                    }
                    await loadAndApplyPreferences();
                    await renderHistoryList();
                    showHistoryStatus(t('importSuccess'));
                } catch (_err) {
                    showHistoryStatus(t('importError'), true);
                } finally {
                    importInput.value = '';
                }
            });
        }

        const backupBtn = document.getElementById('backupDbBtn');
        if (backupBtn) {
            backupBtn.addEventListener('click', async () => {
                const cfg = getConfig();
                try {
                    const resp = await fetch(cfg.DATA_BACKUP_URL, { method: 'POST' });
                    const data = await resp.json().catch(() => ({}));
                    if (!resp.ok || !data.success) throw new Error('Backup failed');
                    showHistoryStatus(`${t('backupSuccess')} (${data.backup_filename})`);
                } catch (_err) {
                    showHistoryStatus(t('storageError'), true);
                }
            });
        }

        document.querySelectorAll('a[href^="#"]').forEach((anchor) => {
            anchor.addEventListener('click', function (e) {
                const targetId = this.getAttribute('href');
                if (!targetId || targetId === '#') return;
                const target = document.querySelector(targetId);
                if (target) {
                    e.preventDefault();
                    closeMobileMenu();
                    target.scrollIntoView({ behavior: 'smooth', block: 'start' });
                }
            });
        });

        const mobileMenuBtn = document.getElementById('mobileMenuBtn');
        const mobileNav = document.getElementById('mobileNav');
        const backdrop = document.getElementById('mobileNavBackdrop');
        if (mobileMenuBtn && mobileNav) {
            mobileMenuBtn.addEventListener('click', () => {
                const isOpen = mobileNav.classList.contains('is-open');
                if (isOpen) closeMobileMenu();
                else openMobileMenu();
            });
        }
        if (backdrop) {
            backdrop.addEventListener('click', closeMobileMenu);
        }
        if (typeof document !== 'undefined') {
            document.addEventListener('keydown', (e) => {
                if (e.key === 'Escape') {
                    const nav = document.getElementById('mobileNav');
                    if (nav && nav.classList.contains('is-open')) {
                        closeMobileMenu(true);
                    }
                }
            });
        }
        if (typeof window !== 'undefined') {
            window.addEventListener('resize', () => {
                if (window.innerWidth > 768) {
                    closeMobileMenu();
                }
            });
        }

        const assistantMicBtn = document.getElementById('assistantMicBtn');
        if (assistantMicBtn) {
            assistantMicBtn.addEventListener('click', () => {
                if (isListening) stopVoiceInput();
                else startVoiceInput();
            });
        }
        const assistantSendBtn = document.getElementById('assistantSendBtn');
        if (assistantSendBtn) assistantSendBtn.addEventListener('click', sendAssistantQuestion);
        const assistantRetryBtn = document.getElementById('assistantRetryBtn');
        if (assistantRetryBtn) assistantRetryBtn.addEventListener('click', sendAssistantQuestion);
        const assistantInput = document.getElementById('assistantInput');
        if (assistantInput) {
            assistantInput.addEventListener('keydown', (e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    sendAssistantQuestion();
                }
            });
        }
        const assistantPlayBtn = document.getElementById('assistantPlayBtn');
        if (assistantPlayBtn) assistantPlayBtn.addEventListener('click', () => speakAssistantText(lastAssistantAnswerText));
        const assistantPauseBtn = document.getElementById('assistantPauseBtn');
        if (assistantPauseBtn) assistantPauseBtn.addEventListener('click', pauseAssistantSpeech);
        const assistantStopBtn = document.getElementById('assistantStopBtn');
        if (assistantStopBtn) assistantStopBtn.addEventListener('click', stopAssistantSpeech);
        const clearAssistantBtn = document.getElementById('clearAssistantBtn');
        if (clearAssistantBtn) clearAssistantBtn.addEventListener('click', clearAssistantHistory);

        const syncQueueBtn = document.getElementById('syncQueueBtn');
        if (syncQueueBtn) syncQueueBtn.addEventListener('click', processOfflineQueue);

        const installAppBtn = document.getElementById('installAppBtn');
        if (installAppBtn) {
            installAppBtn.addEventListener('click', async () => {
                if (!deferredInstallPrompt) return;
                deferredInstallPrompt.prompt();
                await deferredInstallPrompt.userChoice.catch(() => {});
                deferredInstallPrompt = null;
                installAppBtn.style.display = 'none';
            });
        }

        if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
            window.addEventListener('online', () => {
                updateNetworkStatusUI();
                processOfflineQueue();
            });
            window.addEventListener('offline', () => {
                updateNetworkStatusUI();
            });
            window.addEventListener('beforeinstallprompt', (e) => {
                e.preventDefault();
                deferredInstallPrompt = e;
                const btn = document.getElementById('installAppBtn');
                if (btn) btn.style.display = 'inline-block';
            });
        }
    }

    function openMobileMenu() {
        const nav = document.getElementById('mobileNav');
        const btn = document.getElementById('mobileMenuBtn');
        const backdrop = document.getElementById('mobileNavBackdrop');
        if (nav) nav.classList.add('is-open');
        if (btn) btn.setAttribute('aria-expanded', 'true');
        if (backdrop) backdrop.hidden = false;
        if (typeof document !== 'undefined' && document.body && document.body.classList) {
            document.body.classList.add('menu-open');
        }
    }

    function closeMobileMenu(restoreFocus = false) {
        const nav = document.getElementById('mobileNav');
        const btn = document.getElementById('mobileMenuBtn');
        const backdrop = document.getElementById('mobileNavBackdrop');
        if (nav) nav.classList.remove('is-open');
        if (btn) {
            btn.setAttribute('aria-expanded', 'false');
            if (restoreFocus && btn.focus) btn.focus();
        }
        if (backdrop) backdrop.hidden = true;
        if (typeof document !== 'undefined' && document.body && document.body.classList) {
            document.body.classList.remove('menu-open');
        }
    }

    if (typeof document !== 'undefined') {
        document.addEventListener('DOMContentLoaded', async () => {
            switchLanguage('en', false, false);
            setupEventListeners();
            await loadAndApplyPreferences();
            await renderHistoryList();
            renderSavedAdviceList();
            renderSavedWeatherAlerts();
            renderAssistantHistory();
            updateNetworkStatusUI();
            registerServiceWorker();
            checkBackendHealth();
        });
    }

    function showAdvisorError(message) {
        const banner = document.getElementById('advisorErrorBanner');
        const text = document.getElementById('advisorErrorText');
        if (banner && text) {
            text.textContent = message;
            banner.style.display = 'flex';
        }
    }

    function hideAdvisorError() {
        const banner = document.getElementById('advisorErrorBanner');
        if (banner) banner.style.display = 'none';
    }

    function resetAdvisorState() {
        hideAdvisorError();
        lastAdvisorResult = null;
        lastAdvisorContext = null;
        const card = document.getElementById('advisorResultsCard');
        const empty = document.getElementById('advisorEmptyState');
        const regen = document.getElementById('regenerateAdviceBtn');
        const clearBtn = document.getElementById('advisorClearBtn');
        const loading = document.getElementById('advisorLoading');
        if (card) card.style.display = 'none';
        if (empty) empty.style.display = 'block';
        if (regen) regen.style.display = 'none';
        if (clearBtn) clearBtn.style.display = 'none';
        if (loading) loading.style.display = 'none';
    }

    function buildAdvisorContextFromInsect() {
        if (!lastPredictionResult) return null;
        const localized = localizeResult(lastPredictionResult, currentLang);
        const crop = (document.getElementById('cropSelect') && document.getElementById('cropSelect').value) || '';
        const plantPart = (document.getElementById('plantPartSelect') && document.getElementById('plantPartSelect').value) || '';
        return {
            source_type: 'insect',
            identification_id: lastPredictionResult.record_id || null,
            target_name: localized.name || lastPredictionResult.name || 'Unknown',
            crop,
            plant_part: plantPart,
            severity: localized.harmful || lastPredictionResult.harmful || '',
            symptoms: localized.description || lastPredictionResult.description || '',
            analysis_details: localized.recommendation || lastPredictionResult.recommendation || '',
            confidence: typeof lastPredictionResult.confidence === 'number' ? lastPredictionResult.confidence : null,
            is_uncertain: Boolean(lastPredictionResult.is_uncertain || lastPredictionResult.is_insect === false),
            is_healthy: false,
            is_insect: lastPredictionResult.is_insect !== false,
            is_plant: null
        };
    }

    function buildAdvisorContextFromDisease() {
        if (!lastDiseaseResult) return null;
        const localized = localizeResult(lastDiseaseResult, currentLang);
        const cropSel = (document.getElementById('diseaseCropSelect') && document.getElementById('diseaseCropSelect').value) || '';
        const plantPart = (document.getElementById('diseasePartSelect') && document.getElementById('diseasePartSelect').value) || '';
        return {
            source_type: 'crop_disease',
            identification_id: lastDiseaseResult.record_id || null,
            target_name: localized.disease_name || localized.name || lastDiseaseResult.disease_name || 'Unknown',
            crop: localized.crop_name || cropSel || '',
            plant_part: plantPart,
            severity: localized.severity || lastDiseaseResult.severity || '',
            symptoms: localized.symptoms || lastDiseaseResult.symptoms || '',
            analysis_details: localized.causes || lastDiseaseResult.causes || '',
            confidence: null,
            is_uncertain: Boolean(lastDiseaseResult.is_uncertain || lastDiseaseResult.is_plant === false),
            is_healthy: Boolean(lastDiseaseResult.is_healthy),
            is_insect: false,
            is_plant: lastDiseaseResult.is_plant !== false
        };
    }

    function renderAdviceListItems(listId, items) {
        const ul = document.getElementById(listId);
        if (!ul) return;
        ul.innerHTML = '';
        const arr = Array.isArray(items) ? items : (items ? [String(items)] : []);
        arr.forEach((entry) => {
            const li = document.createElement('li');
            li.textContent = String(entry);
            ul.appendChild(li);
        });
    }

    function renderTreatmentAdvice(data, context = null) {
        lastAdvisorResult = data;
        if (context) lastAdvisorContext = context;
        const card = document.getElementById('advisorResultsCard');
        const empty = document.getElementById('advisorEmptyState');
        const regen = document.getElementById('regenerateAdviceBtn');
        const clearBtn = document.getElementById('advisorClearBtn');
        if (!card) return;

        const block = (data.translations && data.translations[currentLang]) || data;
        const ctx = context || lastAdvisorContext || {};
        const targetLabel = document.getElementById('advisorTargetLabel');
        const cropLabel = document.getElementById('advisorCropLabel');
        const badge = document.getElementById('advisorStatusBadge');
        const summaryEl = document.getElementById('advisorSummary');
        const expertEl = document.getElementById('advisorExpertText');
        const discEl = document.getElementById('advisorDisclaimer');

        if (targetLabel) {
            targetLabel.textContent = ctx.target_name || data.target_name || '-';
        }
        if (cropLabel) {
            const cropText = ctx.crop || data.crop || (currentLang === 'hi' ? 'सामान्य फसल' : 'General Crop');
            const sevText = ctx.severity || data.severity || '';
            cropLabel.textContent = sevText ? `${cropText} · ${sevText}` : cropText;
        }
        if (badge) {
            if (data.is_healthy) {
                badge.className = 'status-badge healthy';
                badge.textContent = currentLang === 'hi' ? 'स्वस्थ फसल' : 'Healthy Crop';
            } else if (data.is_uncertain) {
                badge.className = 'status-badge uncertain';
                badge.textContent = currentLang === 'hi' ? 'पुष्टि आवश्यक' : 'Confirm First';
            } else {
                badge.className = 'status-badge beneficial';
                badge.textContent = currentLang === 'hi' ? 'IPM सलाह तैयार' : 'IPM Guidance';
            }
            badge.style.display = 'inline-block';
        }
        if (summaryEl) summaryEl.textContent = block.summary || data.summary || '-';
        renderAdviceListItems('advisorImmediateList', block.immediate_actions || data.immediate_actions);
        renderAdviceListItems('advisorTreatmentList', block.treatment_recommendations || data.treatment_recommendations);
        renderAdviceListItems('advisorNaturalList', block.natural_methods || data.natural_methods);
        renderAdviceListItems('advisorPreventionList', block.prevention_methods || data.prevention_methods);
        renderAdviceListItems('advisorMonitoringList', block.monitoring_instructions || data.monitoring_instructions);
        renderAdviceListItems('advisorSafetyList', block.safety_precautions || data.safety_precautions);
        if (expertEl) expertEl.textContent = block.when_to_consult_expert || data.when_to_consult_expert || '-';
        if (discEl) discEl.textContent = block.disclaimer || data.disclaimer || '-';

        if (empty) empty.style.display = 'none';
        card.style.display = 'block';
        if (regen) regen.style.display = 'inline-block';
        if (clearBtn) clearBtn.style.display = 'inline-block';
    }

    async function requestTreatmentAdvice(context) {
        if (!context) {
            showAdvisorError(t('adviceNoContext'));
            return null;
        }
        lastAdvisorContext = context;
        hideAdvisorError();
        if (isAppOffline()) {
            const cfg = getConfig();
            const endpoint = cfg.TREATMENT_ADVICE_URL || (cfg.API_BASE_URL ? `${cfg.API_BASE_URL}/api/treatment-advice` : 'http://localhost:5000/api/treatment-advice');
            await OfflineQueue.enqueue({
                action_type: 'treatment_advice',
                dedup_key: `advice:${context.source_type}:${context.target_name}:${context.crop || ''}`,
                endpoint,
                method: 'POST',
                body: { ...context, lang: currentLang }
            });
            await updateNetworkStatusUI();
            showAdvisorError(t('offlineQueuedAdvice'));
            return { queued: true };
        }
        const loading = document.getElementById('advisorLoading');
        const advisorSec = document.getElementById('advisor');
        if (loading) loading.style.display = 'block';
        if (advisorSec && advisorSec.scrollIntoView) {
            advisorSec.scrollIntoView({ behavior: 'smooth' });
        }

        if (activeAdvisorController) {
            activeAdvisorController.abort();
        }
        activeAdvisorController = new AbortController();

        try {
            const cfg = getConfig();
            const endpoint = cfg.TREATMENT_ADVICE_URL || (cfg.API_BASE_URL ? `${cfg.API_BASE_URL}/api/treatment-advice` : 'http://localhost:5000/api/treatment-advice');
            const resp = await fetch(endpoint, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                signal: activeAdvisorController.signal,
                body: JSON.stringify({ ...context, lang: currentLang })
            });
            const payload = await resp.json().catch(() => ({}));
            if (!resp.ok || !payload.success) {
                if (resp.status === 503 && payload.error === 'GEMINI_NOT_CONFIGURED') {
                    throw new Error(t('adviceUnavailable'));
                }
                if (resp.status === 503 && payload.error === 'GEMINI_TEMPORARY_UNAVAILABLE') {
                    throw new Error(t('geminiBusy'));
                }
                throw new Error(payload.message || t('adviceFailed'));
            }
            renderTreatmentAdvice(payload, context);
            renderSavedAdviceList();
            return payload;
        } catch (err) {
            if (err && err.name === 'AbortError') return null;
            showAdvisorError((err && err.message) || t('adviceFailed'));
            return null;
        } finally {
            activeAdvisorController = null;
            if (loading) loading.style.display = 'none';
        }
    }

    async function renderSavedAdviceList(options = {}) {
        const useCacheOnly = Boolean(options && options.useCacheOnly);
        const listEl = document.getElementById('savedAdviceList');
        const emptyEl = document.getElementById('savedAdviceEmpty');
        if (!listEl || !emptyEl) return;

        try {
            let items = cachedSavedAdvice;
            if (!useCacheOnly || !Array.isArray(items)) {
                const cfg = getConfig();
                const endpoint = cfg.TREATMENT_ADVICE_URL || (cfg.API_BASE_URL ? `${cfg.API_BASE_URL}/api/treatment-advice` : 'http://localhost:5000/api/treatment-advice');
                if (typeof fetch !== 'function') {
                    items = await OfflineCache.getAll('saved_advice');
                } else if (isAppOffline()) {
                    items = await OfflineCache.getAll('saved_advice');
                } else {
                    try {
                        const resp = await fetch(endpoint);
                        const data = resp.ok ? await resp.json() : {};
                        items = Array.isArray(data.advice_list) ? data.advice_list : [];
                        await OfflineCache.putAll('saved_advice', items);
                    } catch (_netErr) {
                        items = await OfflineCache.getAll('saved_advice');
                    }
                }
                cachedSavedAdvice = items;
            }

            listEl.innerHTML = '';
            if (!items.length) {
                emptyEl.style.display = 'block';
                return;
            }
            emptyEl.style.display = 'none';

            items.forEach((rec) => {
                const card = document.createElement('div');
                card.className = 'saved-advice-card';
                const isDisease = rec.source_type === 'crop_disease';
                const dateStr = rec.timestamp ? new Date(rec.timestamp).toLocaleString(currentLang === 'hi' ? 'hi-IN' : 'en-US') : '';
                const cropMeta = rec.crop ? `${rec.crop} · ` : '';
                const pill = `<span class="history-type-pill ${isDisease ? 'disease' : 'insect'}">${escapeHtml(t(isDisease ? 'typeDisease' : 'typeInsect'))}</span>`;
                card.innerHTML = `
                    <div>
                        ${pill}
                        <h4>${escapeHtml(rec.target_name || 'Unknown')}</h4>
                        <div class="saved-advice-meta">${escapeHtml(cropMeta)}${escapeHtml(dateStr)}</div>
                    </div>
                    <div class="history-actions">
                        <button type="button" class="btn-primary saved-advice-view-btn">${escapeHtml(t('viewRecord'))}</button>
                        <button type="button" class="btn-secondary saved-advice-del-btn">${escapeHtml(t('deleteRecord'))}</button>
                    </div>
                `;
                card.querySelector('.saved-advice-view-btn').addEventListener('click', () => {
                    renderTreatmentAdvice(rec.advice || {}, {
                        source_type: rec.source_type,
                        target_name: rec.target_name,
                        crop: rec.crop,
                        severity: rec.severity,
                        identification_id: rec.identification_id
                    });
                    const advisorSec = document.getElementById('advisor');
                    if (advisorSec && advisorSec.scrollIntoView) advisorSec.scrollIntoView({ behavior: 'smooth' });
                });
                card.querySelector('.saved-advice-del-btn').addEventListener('click', async () => {
                    const cfg = getConfig();
                    const endpoint = cfg.TREATMENT_ADVICE_URL || (cfg.API_BASE_URL ? `${cfg.API_BASE_URL}/api/treatment-advice` : 'http://localhost:5000/api/treatment-advice');
                    try {
                        await fetch(`${endpoint}/${rec.id}`, { method: 'DELETE' });
                    } catch (_err) {}
                    renderSavedAdviceList();
                });
                listEl.appendChild(card);
            });
        } catch (_err) {
            emptyEl.style.display = 'block';
        }
    }

    function showWeatherError(message) {
        const banner = document.getElementById('weatherErrorBanner');
        const text = document.getElementById('weatherErrorText');
        if (banner && text) {
            text.textContent = message;
            banner.style.display = 'flex';
        }
    }

    function hideWeatherError() {
        const banner = document.getElementById('weatherErrorBanner');
        if (banner) banner.style.display = 'none';
    }

    function requestBrowserGeolocation() {
        hideWeatherError();
        if (typeof navigator === 'undefined' || !navigator.geolocation || typeof navigator.geolocation.getCurrentPosition !== 'function') {
            showWeatherError(t('weatherGeoUnsupported'));
            return;
        }
        const loading = document.getElementById('weatherLoading');
        if (loading) {
            loading.textContent = t('weatherLocating');
            loading.style.display = 'block';
        }
        navigator.geolocation.getCurrentPosition(
            (pos) => {
                if (loading) loading.style.display = 'none';
                const lat = pos && pos.coords && pos.coords.latitude;
                const lon = pos && pos.coords.longitude;
                if (typeof lat === 'number' && typeof lon === 'number') {
                    lastWeatherCoords = { latitude: lat, longitude: lon };
                    const input = document.getElementById('weatherLocationInput');
                    if (input) input.value = `GPS (${lat.toFixed(3)}, ${lon.toFixed(3)})`;
                    checkWeatherRisk();
                } else {
                    showWeatherError(t('weatherGeoDenied'));
                }
            },
            () => {
                if (loading) loading.style.display = 'none';
                showWeatherError(t('weatherGeoDenied'));
                const input = document.getElementById('weatherLocationInput');
                if (input && input.focus) input.focus();
            },
            { enableHighAccuracy: false, timeout: 10000, maximumAge: 300000 }
        );
    }

    function renderWeatherRiskResult(payload) {
        lastWeatherResult = payload;
        const card = document.getElementById('weatherDashboardCard');
        const refreshBtn = document.getElementById('refreshWeatherBtn');
        if (!card || !payload || !payload.weather || !payload.assessment) return;

        const wx = payload.weather;
        const cur = wx.current || {};
        const assess = payload.assessment;
        const block = (assess.translations && assess.translations[currentLang]) || assess;

        const locEl = document.getElementById('weatherLocationTitle');
        const tsEl = document.getElementById('weatherTimestamp');
        const badgeEl = document.getElementById('weatherRiskBadge');
        const condEl = document.getElementById('weatherConditionText');
        const tempEl = document.getElementById('weatherTempVal');
        const humEl = document.getElementById('weatherHumidityVal');
        const rainEl = document.getElementById('weatherRainVal');
        const windEl = document.getElementById('weatherWindVal');
        const periodEl = document.getElementById('weatherPeriodText');
        const forecastEl = document.getElementById('weatherForecastList');

        if (locEl) {
            const cropLabel = payload.crop || '-';
            locEl.textContent = `${wx.location_name || 'Unknown'} · ${cropLabel}`;
        }
        if (tsEl) {
            const obsLabel = currentLang === 'hi' ? 'मौसम समय' : 'Observed';
            tsEl.textContent = `${obsLabel}: ${wx.observed_time || wx.fetched_at || '-'} (${wx.timezone || 'UTC'})`;
        }
        if (badgeEl) {
            const rCode = block.risk_code || assess.risk_code || 'uncertain';
            badgeEl.className = `status-badge ${rCode}`;
            badgeEl.textContent = block.risk_level || assess.risk_level || rCode;
            badgeEl.style.display = 'inline-block';
        }
        if (condEl) condEl.textContent = currentLang === 'hi' ? (cur.condition_hi || cur.condition_en || '-') : (cur.condition_en || '-');
        if (tempEl) tempEl.textContent = typeof cur.temperature_c === 'number' ? `${cur.temperature_c} °C` : '-';
        if (humEl) humEl.textContent = typeof cur.humidity_pct === 'number' ? `${cur.humidity_pct}%` : '-';
        if (rainEl) {
            const rainStr = typeof cur.rainfall_mm === 'number' ? `${cur.rainfall_mm} mm` : '0 mm';
            const probStr = typeof cur.precipitation_probability_pct === 'number' ? ` (${cur.precipitation_probability_pct}%)` : '';
            rainEl.textContent = `${rainStr}${probStr}`;
        }
        if (windEl) windEl.textContent = typeof cur.wind_speed_kmh === 'number' ? `${cur.wind_speed_kmh} km/h` : '-';
        if (periodEl) periodEl.textContent = wx.forecast_period || '-';

        if (forecastEl) {
            forecastEl.innerHTML = '';
            (wx.forecast || []).slice(0, 5).forEach((day) => {
                const dCard = document.createElement('div');
                dCard.className = 'forecast-day-card';
                const cond = currentLang === 'hi' ? (day.condition_hi || day.condition_en || '-') : (day.condition_en || '-');
                dCard.innerHTML = `
                    <strong>${escapeHtml(day.date || '')}</strong>
                    <span>${escapeHtml(cond)}</span>
                    <span>${escapeHtml(String(day.temp_min_c ?? '-'))}°C – ${escapeHtml(String(day.temp_max_c ?? '-'))}°C</span>
                    <span>${escapeHtml(currentLang === 'hi' ? 'वर्षा' : 'Rain')}: ${escapeHtml(String(day.precipitation_mm ?? 0))} mm (${escapeHtml(String(day.precipitation_probability_pct ?? '-'))}%)</span>
                `;
                forecastEl.appendChild(dCard);
            });
        }

        const sumEl = document.getElementById('weatherRiskSummary');
        const expEl = document.getElementById('weatherExpertText');
        const discEl = document.getElementById('weatherDisclaimer');
        if (sumEl) sumEl.textContent = block.summary || assess.summary || '-';
        renderAdviceListItems('weatherPotentialRisksList', block.potential_risks || assess.potential_risks);
        renderAdviceListItems('weatherContributingList', block.contributing_weather || assess.contributing_weather);
        renderAdviceListItems('weatherPreventiveList', block.preventive_actions || assess.preventive_actions);
        renderAdviceListItems('weatherMonitoringList', block.monitoring_recommendations || assess.monitoring_recommendations);
        if (expEl) expEl.textContent = block.when_to_consult_expert || assess.when_to_consult_expert || '-';
        if (discEl) discEl.textContent = block.disclaimer || assess.disclaimer || '-';

        card.style.display = 'block';
        if (refreshBtn) refreshBtn.style.display = 'inline-block';
    }

    async function checkWeatherRisk() {
        hideWeatherError();
        const locInput = document.getElementById('weatherLocationInput');
        const cropSel = document.getElementById('weatherCropSelect');
        const locationText = locInput ? locInput.value.trim() : '';
        const crop = (cropSel && cropSel.value) || 'Tomato';

        if (!locationText && !lastWeatherCoords) {
            showWeatherError(t('weatherMissingLocation'));
            return null;
        }
        if (isAppOffline()) {
            const cfg = getConfig();
            const endpoint = cfg.WEATHER_RISK_URL || (cfg.API_BASE_URL ? `${cfg.API_BASE_URL}/api/weather-risk` : 'http://localhost:5000/api/weather-risk');
            const body = { crop, lang: currentLang };
            if (lastWeatherCoords) {
                body.latitude = lastWeatherCoords.latitude;
                body.longitude = lastWeatherCoords.longitude;
            } else {
                body.location = locationText;
            }
            await OfflineQueue.enqueue({
                action_type: 'weather_risk',
                dedup_key: `weather:${(locationText || 'gps').toLowerCase()}:${crop}`,
                endpoint,
                method: 'POST',
                body
            });
            await updateNetworkStatusUI();
            showWeatherError(t('offlineQueuedWeather'));
            return { queued: true };
        }

        const loading = document.getElementById('weatherLoading');
        if (loading) {
            loading.textContent = currentLang === 'hi'
                ? 'लाइव मौसम डेटा और संभावित कीट जोखिम का आकलन किया जा रहा है...'
                : 'Fetching live weather and assessing potential pest risk...';
            loading.style.display = 'block';
        }

        if (activeWeatherController) {
            activeWeatherController.abort();
        }
        activeWeatherController = new AbortController();

        try {
            const cfg = getConfig();
            const endpoint = cfg.WEATHER_RISK_URL || (cfg.API_BASE_URL ? `${cfg.API_BASE_URL}/api/weather-risk` : 'http://localhost:5000/api/weather-risk');
            const body = { crop, lang: currentLang };
            if (lastWeatherCoords) {
                body.latitude = lastWeatherCoords.latitude;
                body.longitude = lastWeatherCoords.longitude;
                if (locationText) body.location = locationText;
            } else {
                body.location = locationText;
            }

            const resp = await fetch(endpoint, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                signal: activeWeatherController.signal,
                body: JSON.stringify(body)
            });
            const payload = await resp.json().catch(() => ({}));
            if (!resp.ok || !payload.success) {
                throw new Error(payload.message || t('weatherFailed'));
            }
            renderWeatherRiskResult(payload);
            renderSavedWeatherAlerts();
            return payload;
        } catch (err) {
            if (err && err.name === 'AbortError') return null;
            showWeatherError((err && err.message) || t('weatherFailed'));
            return null;
        } finally {
            activeWeatherController = null;
            if (loading) loading.style.display = 'none';
        }
    }

    async function renderSavedWeatherAlerts(options = {}) {
        const useCacheOnly = Boolean(options && options.useCacheOnly);
        const listEl = document.getElementById('savedWeatherList');
        const emptyEl = document.getElementById('savedWeatherEmpty');
        if (!listEl || !emptyEl) return;

        try {
            let items = cachedWeatherAlerts;
            if (!useCacheOnly || !Array.isArray(items)) {
                const cfg = getConfig();
                const endpoint = cfg.WEATHER_RISK_URL || (cfg.API_BASE_URL ? `${cfg.API_BASE_URL}/api/weather-risk` : 'http://localhost:5000/api/weather-risk');
                if (typeof fetch !== 'function') {
                    items = await OfflineCache.getAll('saved_weather');
                } else if (isAppOffline()) {
                    items = await OfflineCache.getAll('saved_weather');
                } else {
                    try {
                        const resp = await fetch(endpoint);
                        const data = resp.ok ? await resp.json() : {};
                        items = Array.isArray(data.alerts) ? data.alerts : [];
                        await OfflineCache.putAll('saved_weather', items);
                    } catch (_netErr) {
                        items = await OfflineCache.getAll('saved_weather');
                    }
                }
                cachedWeatherAlerts = items;
            }

            listEl.innerHTML = '';
            if (!items.length) {
                emptyEl.style.display = 'block';
                return;
            }
            emptyEl.style.display = 'none';

            items.forEach((rec) => {
                const card = document.createElement('div');
                card.className = 'saved-advice-card';
                const assess = rec.assessment || {};
                const block = (assess.translations && assess.translations[currentLang]) || assess;
                const rLabel = block.risk_level || rec.risk_level || 'Uncertain';
                const rCode = block.risk_code || rec.risk_code || 'uncertain';
                const dateStr = rec.timestamp ? new Date(rec.timestamp).toLocaleString(currentLang === 'hi' ? 'hi-IN' : 'en-US') : '';
                card.innerHTML = `
                    <div>
                        <span class="status-badge ${escapeHtml(rCode)}">${escapeHtml(rLabel)}</span>
                        <h4>${escapeHtml(rec.location_name || 'Unknown')} · ${escapeHtml(rec.crop || '')}</h4>
                        <div class="saved-advice-meta">${escapeHtml(rec.weather_timestamp || '')}<br>${escapeHtml(dateStr)}</div>
                    </div>
                    <div class="history-actions">
                        <button type="button" class="btn-primary saved-weather-view-btn">${escapeHtml(t('viewRecord'))}</button>
                        <button type="button" class="btn-secondary saved-weather-del-btn">${escapeHtml(t('deleteRecord'))}</button>
                    </div>
                `;
                card.querySelector('.saved-weather-view-btn').addEventListener('click', () => {
                    renderWeatherRiskResult({
                        success: true,
                        alert_id: rec.id,
                        crop: rec.crop,
                        weather: rec.weather,
                        assessment: rec.assessment
                    });
                    const wxSec = document.getElementById('weather');
                    if (wxSec && wxSec.scrollIntoView) wxSec.scrollIntoView({ behavior: 'smooth' });
                });
                card.querySelector('.saved-weather-del-btn').addEventListener('click', async () => {
                    const cfg = getConfig();
                    const endpoint = cfg.WEATHER_RISK_URL || (cfg.API_BASE_URL ? `${cfg.API_BASE_URL}/api/weather-risk` : 'http://localhost:5000/api/weather-risk');
                    try {
                        await fetch(`${endpoint}/${rec.id}`, { method: 'DELETE' });
                    } catch (_err) {}
                    renderSavedWeatherAlerts();
                });
                listEl.appendChild(card);
            });
        } catch (_err) {
            emptyEl.style.display = 'block';
        }
    }

    function setAssistantStatus(key, badgeClass = 'beneficial') {
        const badge = document.getElementById('assistantStatusBadge');
        if (!badge) return;
        badge.className = `status-badge ${badgeClass}`;
        badge.textContent = t(key);
    }

    function showAssistantError(message) {
        const banner = document.getElementById('assistantErrorBanner');
        const text = document.getElementById('assistantErrorText');
        if (banner && text) {
            text.textContent = message;
            banner.style.display = 'flex';
        }
    }

    function hideAssistantError() {
        const banner = document.getElementById('assistantErrorBanner');
        if (banner) banner.style.display = 'none';
    }

    function stopVoiceInput() {
        isListening = false;
        const micBtn = document.getElementById('assistantMicBtn');
        if (micBtn && micBtn.classList) micBtn.classList.remove('is-listening');
        if (activeRecognition && typeof activeRecognition.stop === 'function') {
            try { activeRecognition.stop(); } catch (_err) {}
        }
        activeRecognition = null;
        setAssistantStatus('assistantStatusReady', 'beneficial');
    }

    function startVoiceInput() {
        hideAssistantError();
        const SpeechRec = (typeof window !== 'undefined' && (window.SpeechRecognition || window.webkitSpeechRecognition))
            || (typeof globalThis !== 'undefined' && (globalThis.SpeechRecognition || globalThis.webkitSpeechRecognition));
        if (!SpeechRec) {
            showAssistantError(t('assistantMicUnsupported'));
            return false;
        }

        try {
            const rec = new SpeechRec();
            rec.lang = currentLang === 'hi' ? 'hi-IN' : 'en-US';
            rec.continuous = false;
            rec.interimResults = false;
            activeRecognition = rec;
            isListening = true;

            const micBtn = document.getElementById('assistantMicBtn');
            if (micBtn && micBtn.classList) micBtn.classList.add('is-listening');
            setAssistantStatus('assistantStatusListening', 'low');

            rec.onresult = (event) => {
                const transcript = event && event.results && event.results[0] && event.results[0][0]
                    ? String(event.results[0][0].transcript || '').trim()
                    : '';
                const input = document.getElementById('assistantInput');
                if (input && transcript) {
                    input.value = transcript;
                    if (input.focus) input.focus();
                }
                stopVoiceInput();
            };

            rec.onerror = (event) => {
                const errCode = event && event.error ? String(event.error) : '';
                stopVoiceInput();
                if (errCode === 'not-allowed' || errCode === 'service-not-allowed') {
                    showAssistantError(t('assistantMicDenied'));
                } else {
                    showAssistantError(t('assistantMicError'));
                }
            };

            rec.onend = () => {
                if (isListening) stopVoiceInput();
            };

            rec.start();
            return true;
        } catch (_err) {
            stopVoiceInput();
            showAssistantError(t('assistantMicError'));
            return false;
        }
    }

    function updateTtsButtons(speaking, paused = false) {
        const playBtn = document.getElementById('assistantPlayBtn');
        const pauseBtn = document.getElementById('assistantPauseBtn');
        const stopBtn = document.getElementById('assistantStopBtn');
        if (playBtn) playBtn.disabled = !lastAssistantAnswerText || (speaking && !paused);
        if (pauseBtn) pauseBtn.disabled = !speaking;
        if (stopBtn) stopBtn.disabled = !speaking && !paused;
    }

    function speakAssistantText(text) {
        const toSpeak = String(text || lastAssistantAnswerText || '').trim();
        if (!toSpeak) return false;
        const synth = (typeof window !== 'undefined' && window.speechSynthesis) || (typeof globalThis !== 'undefined' && globalThis.speechSynthesis);
        const Utterance = (typeof window !== 'undefined' && window.SpeechSynthesisUtterance) || (typeof globalThis !== 'undefined' && globalThis.SpeechSynthesisUtterance);
        const ttsStatus = document.getElementById('assistantTtsStatus');

        if (!synth || !Utterance) {
            if (ttsStatus) ttsStatus.textContent = t('assistantTtsUnsupported');
            return false;
        }

        if (synth.paused && typeof synth.resume === 'function') {
            synth.resume();
            setAssistantStatus('assistantStatusSpeaking', 'moderate');
            updateTtsButtons(true, false);
            return true;
        }

        try {
            if (typeof synth.cancel === 'function') synth.cancel();
            const utter = new Utterance(toSpeak);
            const targetLang = currentLang === 'hi' ? 'hi-IN' : 'en-US';
            utter.lang = targetLang;
            if (typeof synth.getVoices === 'function') {
                const voices = synth.getVoices() || [];
                const prefix = currentLang === 'hi' ? 'hi' : 'en';
                const match = voices.find((v) => v && v.lang && v.lang.toLowerCase().startsWith(prefix));
                if (match) utter.voice = match;
            }
            utter.onstart = () => {
                setAssistantStatus('assistantStatusSpeaking', 'moderate');
                updateTtsButtons(true, false);
            };
            utter.onend = () => {
                setAssistantStatus('assistantStatusReady', 'beneficial');
                updateTtsButtons(false, false);
            };
            utter.onerror = () => {
                setAssistantStatus('assistantStatusReady', 'beneficial');
                updateTtsButtons(false, false);
                if (ttsStatus) ttsStatus.textContent = t('assistantTtsUnsupported');
            };
            synth.speak(utter);
            setAssistantStatus('assistantStatusSpeaking', 'moderate');
            updateTtsButtons(true, false);
            if (ttsStatus) ttsStatus.textContent = '';
            return true;
        } catch (_err) {
            if (ttsStatus) ttsStatus.textContent = t('assistantTtsUnsupported');
            updateTtsButtons(false, false);
            return false;
        }
    }

    function pauseAssistantSpeech() {
        const synth = (typeof window !== 'undefined' && window.speechSynthesis) || (typeof globalThis !== 'undefined' && globalThis.speechSynthesis);
        if (synth && typeof synth.pause === 'function') {
            synth.pause();
            updateTtsButtons(true, true);
        }
    }

    function stopAssistantSpeech() {
        const synth = (typeof window !== 'undefined' && window.speechSynthesis) || (typeof globalThis !== 'undefined' && globalThis.speechSynthesis);
        if (synth && typeof synth.cancel === 'function') {
            synth.cancel();
        }
        setAssistantStatus('assistantStatusReady', 'beneficial');
        updateTtsButtons(false, false);
    }

    function gatherSafeAssistantContext() {
        const crop = (document.getElementById('cropSelect') && document.getElementById('cropSelect').value)
            || (document.getElementById('diseaseCropSelect') && document.getElementById('diseaseCropSelect').value)
            || (document.getElementById('weatherCropSelect') && document.getElementById('weatherCropSelect').value)
            || '';
        return {
            crop,
            last_insect: lastPredictionResult ? (lastPredictionResult.name || '') : '',
            last_disease: lastDiseaseResult ? (lastDiseaseResult.disease_name || lastDiseaseResult.name || '') : '',
            last_weather_risk: lastWeatherResult && lastWeatherResult.assessment ? (lastWeatherResult.assessment.risk_level || '') : ''
        };
    }

    async function sendAssistantQuestion() {
        hideAssistantError();
        const input = document.getElementById('assistantInput');
        const sendBtn = document.getElementById('assistantSendBtn');
        const question = input ? input.value.trim() : '';

        if (!question) {
            showAssistantError(t('assistantEmptyQuestion'));
            return null;
        }
        if (isAppOffline()) {
            const cfg = getConfig();
            const endpoint = cfg.ASSISTANT_URL || (cfg.API_BASE_URL ? `${cfg.API_BASE_URL}/api/assistant` : 'http://localhost:5000/api/assistant');
            await OfflineQueue.enqueue({
                action_type: 'assistant_question',
                dedup_key: `assistant:${question.toLowerCase()}`,
                endpoint,
                method: 'POST',
                body: { question, lang: currentLang, context: gatherSafeAssistantContext() }
            });
            if (input) input.value = '';
            await updateNetworkStatusUI();
            showAssistantError(t('offlineQueuedAssistant'));
            return { queued: true };
        }

        if (activeAssistantController) activeAssistantController.abort();
        activeAssistantController = new AbortController();

        setAssistantStatus('assistantStatusProcessing', 'low');
        if (sendBtn) sendBtn.disabled = true;

        try {
            const cfg = getConfig();
            const endpoint = cfg.ASSISTANT_URL || (cfg.API_BASE_URL ? `${cfg.API_BASE_URL}/api/assistant` : 'http://localhost:5000/api/assistant');
            const recentHistory = Array.isArray(cachedAssistantMessages)
                ? cachedAssistantMessages.slice(-3).map((m) => ({ question: m.question, answer: m.answer }))
                : [];
            const resp = await fetch(endpoint, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                signal: activeAssistantController.signal,
                body: JSON.stringify({
                    question,
                    lang: currentLang,
                    context: gatherSafeAssistantContext(),
                    history: recentHistory
                })
            });
            const payload = await resp.json().catch(() => ({}));
            if (!resp.ok || !payload.success) {
                if (resp.status === 503 && payload.error === 'GEMINI_TEMPORARY_UNAVAILABLE') {
                    throw new Error(t('geminiBusy'));
                }
                throw new Error(payload.message || t('assistantFailed'));
            }

            if (input) input.value = '';
            const block = (payload.translations && payload.translations[currentLang]) || payload;
            lastAssistantAnswerText = block.answer || payload.answer || '';
            updateTtsButtons(false, false);

            const entry = {
                id: payload.message_id || Date.now(),
                question,
                answer: lastAssistantAnswerText,
                timestamp: payload.timestamp || Date.now(),
                payload
            };
            cachedAssistantMessages = Array.isArray(cachedAssistantMessages) ? [...cachedAssistantMessages, entry] : [entry];
            renderAssistantHistory({ useCacheOnly: true });
            return payload;
        } catch (err) {
            if (err && err.name === 'AbortError') return null;
            showAssistantError((err && err.message) || t('assistantFailed'));
            return null;
        } finally {
            activeAssistantController = null;
            if (sendBtn) sendBtn.disabled = false;
            if (!isListening) setAssistantStatus('assistantStatusReady', 'beneficial');
        }
    }

    async function renderAssistantHistory(options = {}) {
        const useCacheOnly = Boolean(options && options.useCacheOnly);
        const listEl = document.getElementById('assistantChatList');
        const emptyEl = document.getElementById('assistantChatEmpty');
        if (!listEl || !emptyEl) return;

        try {
            let items = cachedAssistantMessages;
            if (!useCacheOnly || !Array.isArray(items)) {
                const cfg = getConfig();
                const endpoint = cfg.ASSISTANT_URL || (cfg.API_BASE_URL ? `${cfg.API_BASE_URL}/api/assistant` : 'http://localhost:5000/api/assistant');
                if (typeof fetch !== 'function') {
                    items = await OfflineCache.getAll('saved_assistant');
                } else if (isAppOffline()) {
                    items = await OfflineCache.getAll('saved_assistant');
                } else {
                    try {
                        const resp = await fetch(endpoint);
                        const data = resp.ok ? await resp.json() : {};
                        items = Array.isArray(data.messages) ? data.messages : [];
                        await OfflineCache.putAll('saved_assistant', items);
                    } catch (_netErr) {
                        items = await OfflineCache.getAll('saved_assistant');
                    }
                }
                cachedAssistantMessages = items;
            }

            listEl.innerHTML = '';
            if (!items.length) {
                emptyEl.style.display = 'block';
                lastAssistantAnswerText = '';
                updateTtsButtons(false, false);
                return;
            }
            emptyEl.style.display = 'none';

            items.forEach((rec) => {
                const payload = rec.payload || {};
                const block = (payload.translations && payload.translations[currentLang]) || payload;
                const answerText = block.answer || rec.answer || '';
                const tips = Array.isArray(block.follow_up_tips) ? block.follow_up_tips : [];
                lastAssistantAnswerText = answerText;

                const card = document.createElement('div');
                card.className = 'assistant-exchange-card';
                const dateStr = rec.timestamp ? new Date(rec.timestamp).toLocaleString(currentLang === 'hi' ? 'hi-IN' : 'en-US') : '';
                const tipsHtml = tips.length
                    ? `<ul class="assistant-tips">${tips.map((tp) => `<li>${escapeHtml(String(tp))}</li>`).join('')}</ul>`
                    : '';
                card.innerHTML = `
                    <div class="assistant-exchange-head">
                        <span>${escapeHtml(dateStr)}</span>
                    </div>
                    <div class="assistant-q">${escapeHtml(currentLang === 'hi' ? 'प्रश्न: ' : 'Q: ')}${escapeHtml(rec.question || '')}</div>
                    <div class="assistant-a">${escapeHtml(answerText)}</div>
                    ${tipsHtml}
                    <div class="assistant-exchange-actions">
                        <button type="button" class="btn-secondary assistant-item-speak-btn">${escapeHtml(currentLang === 'hi' ? '▶ सुनें' : '▶ Listen')}</button>
                        <button type="button" class="btn-secondary assistant-item-del-btn">${escapeHtml(t('deleteRecord'))}</button>
                    </div>
                `;
                card.querySelector('.assistant-item-speak-btn').addEventListener('click', () => {
                    lastAssistantAnswerText = answerText;
                    speakAssistantText(answerText);
                });
                card.querySelector('.assistant-item-del-btn').addEventListener('click', async () => {
                    const cfg = getConfig();
                    const endpoint = cfg.ASSISTANT_URL || (cfg.API_BASE_URL ? `${cfg.API_BASE_URL}/api/assistant` : 'http://localhost:5000/api/assistant');
                    try {
                        await fetch(`${endpoint}/${rec.id}`, { method: 'DELETE' });
                    } catch (_err) {}
                    cachedAssistantMessages = null;
                    renderAssistantHistory();
                });
                listEl.appendChild(card);
            });
            updateTtsButtons(false, false);
        } catch (_err) {
            emptyEl.style.display = 'block';
        }
    }

    async function clearAssistantHistory() {
        stopAssistantSpeech();
        const cfg = getConfig();
        const endpoint = cfg.ASSISTANT_URL || (cfg.API_BASE_URL ? `${cfg.API_BASE_URL}/api/assistant` : 'http://localhost:5000/api/assistant');
        try {
            await fetch(endpoint, { method: 'DELETE' });
        } catch (_err) {}
        cachedAssistantMessages = [];
        lastAssistantAnswerText = '';
        renderAssistantHistory({ useCacheOnly: true });
    }

    const exported = {
        validateImageFile,
        switchLanguage,
        handleFileSelect,
        resetSelectionState,
        analyzeInsect,
        renderPredictionResult,
        handleDiseaseFileSelect,
        resetDiseaseSelectionState,
        analyzeCropDisease,
        renderDiseaseResult,
        buildAdvisorContextFromInsect,
        buildAdvisorContextFromDisease,
        requestTreatmentAdvice,
        renderTreatmentAdvice,
        resetAdvisorState,
        renderSavedAdviceList,
        checkWeatherRisk,
        requestBrowserGeolocation,
        renderWeatherRiskResult,
        renderSavedWeatherAlerts,
        startVoiceInput,
        stopVoiceInput,
        speakAssistantText,
        pauseAssistantSpeech,
        stopAssistantSpeech,
        sendAssistantQuestion,
        renderAssistantHistory,
        clearAssistantHistory,
        isAppOffline,
        updateNetworkStatusUI,
        OfflineCache,
        OfflineQueue,
        processOfflineQueue,
        registerServiceWorker,
        renderSystemStatus,
        checkBackendHealth,
        persistPreferences,
        loadAndApplyPreferences,
        fetchAuthoritativeHistory,
        openMobileMenu,
        closeMobileMenu,
        openCamera,
        HistoryStore,
        getState: () => ({ currentLang, lastPredictionResult, lastAnalyzedImageSrc, lastDiseaseResult, lastDiseaseImageSrc, lastAdvisorResult, lastWeatherResult, isListening, lastAssistantAnswerText })
    };

    if (typeof window !== 'undefined') {
        window.AgriPestApp = exported;
    }
    if (typeof module !== 'undefined' && module.exports) {
        module.exports = exported;
    }
})(typeof window !== 'undefined' ? window : globalThis);
