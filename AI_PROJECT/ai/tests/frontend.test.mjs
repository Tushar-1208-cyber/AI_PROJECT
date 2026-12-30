import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);

function createMockDOM() {
    const elements = new Map();
    const listeners = {};

    function makeEl(id, tag = 'div') {
        const el = {
            id,
            tagName: tag.toUpperCase(),
            style: {},
            dataset: {},
            attributes: {},
            children: [],
            classList: {
                _set: new Set(),
                add(c) { this._set.add(c); },
                remove(c) { this._set.delete(c); },
                toggle(c, force) {
                    if (force === undefined) {
                        if (this._set.has(c)) this._set.delete(c);
                        else this._set.add(c);
                    } else if (force) this._set.add(c);
                    else this._set.delete(c);
                },
                contains(c) { return this._set.has(c); }
            },
            value: '',
            src: '',
            textContent: '',
            innerHTML: '',
            disabled: false,
            complete: true,
            naturalWidth: 100,
            naturalHeight: 100,
            _listeners: {},
            addEventListener(type, fn) {
                this._listeners[type] = this._listeners[type] || [];
                this._listeners[type].push(fn);
            },
            click() {
                (this._listeners.click || []).forEach((fn) => fn({ target: this }));
            },
            getAttribute(k) { return this.attributes[k] ?? null; },
            setAttribute(k, v) { this.attributes[k] = v; },
            removeAttribute(k) { delete this.attributes[k]; if (k === 'src') this.src = ''; },
            appendChild(c) { this.children.push(c); return c; },
            scrollIntoView() {},
            querySelector(sel) {
                if (
                    sel === '.history-view-btn' ||
                    sel === '.history-del-btn' ||
                    sel === '.saved-advice-view-btn' ||
                    sel === '.saved-advice-del-btn' ||
                    sel === '.saved-weather-view-btn' ||
                    sel === '.saved-weather-del-btn' ||
                    sel === '.assistant-item-speak-btn' ||
                    sel === '.assistant-item-del-btn'
                ) {
                    return { addEventListener() {} };
                }
                return null;
            }
        };
        if (id) elements.set(id, el);
        return el;
    }

    const ids = [
        'imageInput', 'previewImage', 'previewArea', 'uploadButtons',
        'results', 'resultImage', 'insectName', 'scientificName',
        'family', 'habitat', 'harmful', 'prevention', 'recommendation',
        'description', 'statusBadge', 'confidenceDashboard', 'topPredictionsList',
        'gradcamSection', 'gradcamGrid', 'gradcamOriginal', 'gradcamOverlay', 'gradcamNotice',
        'inlineErrorBanner', 'inlineErrorText', 'retryBtn', 'analyzeBtn', 'removeBtn',
        'cropSelect', 'plantPartSelect', 'historyList', 'historyEmpty', 'clearHistoryBtn',
        'cameraBtn', 'uploadPhotoBtn', 'systemStatusBanner',
        'mobileMenuBtn', 'mobileNav', 'mobileNavBackdrop',
        'diseaseCropSelect', 'diseasePartSelect', 'diseaseImageInput',
        'diseaseUploadButtons', 'diseasePreviewArea', 'diseasePreviewImage',
        'diseaseAnalyzeBtn', 'diseaseRetryBtn', 'diseaseRemoveBtn',
        'diseaseErrorBanner', 'diseaseErrorText', 'diseaseResults',
        'diseaseResultImage', 'diseaseName', 'diseaseScientific',
        'diseaseSeverityBadge', 'diseaseCropName', 'diseaseCategory',
        'diseaseHealthyStatus', 'diseaseSeverity', 'diseaseSymptoms',
        'diseaseCauses', 'diseaseConfidenceNote', 'diseaseNextSteps',
        'diseaseCameraBtn', 'diseaseUploadPhotoBtn',
        'getInsectAdviceBtn', 'getDiseaseAdviceBtn', 'regenerateAdviceBtn',
        'advisorClearBtn', 'advisorEmptyState', 'advisorLoading',
        'advisorErrorBanner', 'advisorErrorText', 'advisorRetryBtn',
        'advisorResultsCard', 'advisorTargetLabel', 'advisorCropLabel',
        'advisorStatusBadge', 'advisorSummary', 'advisorImmediateList',
        'advisorTreatmentList', 'advisorNaturalList', 'advisorPreventionList',
        'advisorMonitoringList', 'advisorSafetyList', 'advisorExpertText',
        'advisorDisclaimer', 'savedAdviceList', 'savedAdviceEmpty',
        'weatherLocationInput', 'weatherCropSelect', 'checkWeatherRiskBtn',
        'refreshWeatherBtn', 'useLocationBtn', 'weatherLoading',
        'weatherErrorBanner', 'weatherErrorText', 'weatherRetryBtn',
        'weatherDashboardCard', 'weatherLocationTitle', 'weatherTimestamp',
        'weatherRiskBadge', 'weatherConditionText', 'weatherTempVal',
        'weatherHumidityVal', 'weatherRainVal', 'weatherWindVal',
        'weatherPeriodText', 'weatherForecastList', 'weatherRiskSummary',
        'weatherPotentialRisksList', 'weatherContributingList',
        'weatherPreventiveList', 'weatherMonitoringList',
        'weatherExpertText', 'weatherDisclaimer', 'savedWeatherList', 'savedWeatherEmpty',
        'assistantStatusBadge', 'clearAssistantBtn', 'assistantMicBtn',
        'assistantInput', 'assistantSendBtn', 'assistantPlayBtn',
        'assistantPauseBtn', 'assistantStopBtn', 'assistantTtsStatus',
        'assistantErrorBanner', 'assistantErrorText', 'assistantRetryBtn',
        'assistantChatEmpty', 'assistantChatList',
        'offlineStatusBar', 'networkStatusBadge', 'offlineFeatureNote',
        'offlineQueueCount', 'syncQueueBtn', 'installAppBtn',
        'installHelpText', 'offlineQueueBanner'
    ];
    ids.forEach((id) => makeEl(id));

    const langEn = makeEl('langEn', 'button');
    langEn.dataset.lang = 'en';
    const langHi = makeEl('langHi', 'button');
    langHi.dataset.lang = 'hi';

    const doc = {
        title: '',
        body: makeEl('body', 'body'),
        getElementById(id) { return elements.get(id) || null; },
        querySelector(sel) {
            if (sel === '.upload-buttons') return elements.get('uploadButtons');
            if (sel === '.analyze-btn') return elements.get('analyzeBtn');
            return null;
        },
        querySelectorAll(sel) {
            if (sel === '.lang-btn') return [langEn, langHi];
            return [];
        },
        createElement(tag) {
            if (tag === 'canvas') {
                return {
                    width: 0,
                    height: 0,
                    getContext() { return { drawImage() {} }; },
                    toDataURL() { return 'data:image/jpeg;base64,ZmFrZQ=='; },
                    toBlob(cb) { cb(null); }
                };
            }
            return makeEl(null, tag);
        },
        addEventListener(type, fn) {
            listeners[type] = listeners[type] || [];
            listeners[type].push(fn);
        }
    };

    return { doc, elements };
}

function loadAppWithMocks(fetchImpl) {
    const { doc, elements } = createMockDOM();
    const store = [];
    globalThis.window = {
        AGRIPEST_CONFIG: {
            ANALYZE_URL: 'http://localhost:5000/analyze',
            HEALTH_URL: 'http://localhost:5000/health',
            PREFERENCES_URL: 'http://localhost:5000/api/preferences',
            IDENTIFICATIONS_URL: 'http://localhost:5000/api/identifications',
            IDENTIFICATIONS_SYNC_URL: 'http://localhost:5000/api/identifications/sync',
            MAX_FILE_SIZE_BYTES: 10 * 1024 * 1024,
            ALLOWED_MIME_TYPES: ['image/jpeg', 'image/png', 'image/webp', 'image/bmp', 'image/gif']
        },
        confirm: () => true
    };
    globalThis.document = doc;
    globalThis.fetch = fetchImpl;
    globalThis.FileReader = class {
        readAsDataURL(file) {
            if (file && file.failRead) {
                this.onerror && this.onerror(new Error('read fail'));
                return;
            }
            this.onload && this.onload({ target: { result: 'data:image/png;base64,ZmFrZQ==' } });
        }
    };
    globalThis.Image = class {
        constructor() { this.width = 100; this.height = 100; }
        set src(_v) { setTimeout(() => this.onload && this.onload(), 0); }
    };
    globalThis.indexedDB = {
        open() {
            const req = {};
            setTimeout(() => {
                req.result = {
                    objectStoreNames: { contains: () => true },
                    transaction() {
                        return {
                            objectStore() {
                                return {
                                    add(rec) {
                                        const r = {};
                                        const item = { ...rec, id: store.length + 1 };
                                        store.push(item);
                                        setTimeout(() => { r.result = item.id; r.onsuccess && r.onsuccess(); }, 0);
                                        return r;
                                    },
                                    getAll() {
                                        const r = {};
                                        setTimeout(() => { r.result = [...store]; r.onsuccess && r.onsuccess(); }, 0);
                                        return r;
                                    },
                                    delete(id) {
                                        const r = {};
                                        const idx = store.findIndex((x) => x.id === id);
                                        if (idx >= 0) store.splice(idx, 1);
                                        setTimeout(() => { r.onsuccess && r.onsuccess(); }, 0);
                                        return r;
                                    },
                                    clear() {
                                        const r = {};
                                        store.length = 0;
                                        setTimeout(() => { r.onsuccess && r.onsuccess(); }, 0);
                                        return r;
                                    }
                                };
                            }
                        };
                    }
                };
                req.onsuccess && req.onsuccess();
            }, 0);
            return req;
        }
    };

    delete require.cache[require.resolve('../script.js')];
    const app = require('../script.js');
    return { app, elements, store };
}

test('validateImageFile rejects invalid type and oversized files', () => {
    const { app } = loadAppWithMocks(async () => ({}));
    assert.equal(app.validateImageFile(null).errorKey, 'noImage');
    assert.equal(app.validateImageFile({ type: 'application/pdf', size: 100 }).errorKey, 'invalidFileType');
    assert.equal(app.validateImageFile({ type: 'image/png', size: 20 * 1024 * 1024 }).errorKey, 'fileTooLarge');
    assert.equal(app.validateImageFile({ type: 'image/png', size: 1024 }).valid, true);
});

test('image selection, remove image restores uploadButtons, and same image can be re-selected', () => {
    const { app, elements } = loadAppWithMocks(async () => ({}));
    const file = { type: 'image/png', size: 512 };
    app.handleFileSelect(file);

    assert.equal(elements.get('previewArea').style.display, 'flex');
    assert.equal(elements.get('uploadButtons').style.display, 'none');

    elements.get('imageInput').value = 'C:\\fakepath\\bug.png';
    app.resetSelectionState();

    assert.equal(elements.get('imageInput').value, '');
    assert.equal(elements.get('previewArea').style.display, 'none');
    assert.equal(elements.get('uploadButtons').style.display, 'flex');
    assert.equal(elements.get('results').style.display, 'none');

    // Re-selecting same file works
    app.handleFileSelect(file);
    assert.equal(elements.get('previewArea').style.display, 'flex');
});

test('failed API request shows inline error without fabricating prediction, and retry succeeds', async () => {
    let calls = 0;
    const { app, elements } = loadAppWithMocks(async () => {
        calls += 1;
        if (calls === 1) {
            return { ok: false, json: async () => ({ success: false, message: 'Backend down' }) };
        }
        return {
            ok: true,
            json: async () => ({
                success: true,
                is_insect: true,
                name: 'Ladybug',
                scientific: 'Coccinellidae',
                family: 'Coccinellidae',
                habitat: 'Gardens',
                harmful: 'No - Beneficial',
                prevention: 'Plant flowers',
                recommendation: 'Protect',
                description: 'Beneficial beetle',
                confidence: 0.92,
                top_predictions: [{ class: 'Ladybug', confidence: 0.92 }],
                translations: {
                    en: { name: 'Ladybug', scientific: 'Coccinellidae', harmful: 'No - Beneficial' },
                    hi: { name: 'लेडीबग', scientific: 'Coccinellidae', harmful: 'नहीं - लाभकारी' }
                }
            })
        };
    });

    app.handleFileSelect({ type: 'image/png', size: 512 });
    await app.analyzeInsect();

    // Error shown, results NOT shown, no fake random insect
    assert.equal(elements.get('inlineErrorBanner').style.display, 'flex');
    assert.equal(elements.get('results').style.display, 'none');

    // Retry succeeds
    await app.analyzeInsect();
    assert.equal(elements.get('inlineErrorBanner').style.display, 'none');
    assert.equal(elements.get('results').style.display, 'block');
    assert.match(elements.get('insectName').textContent, /Ladybug/);

    // Language switch preserves prediction in Hindi
    app.switchLanguage('hi');
    assert.match(elements.get('insectName').textContent, /लेडीबग/);
});

test('selecting a new image clears stale prediction', async () => {
    const { app, elements } = loadAppWithMocks(async () => ({
        ok: true,
        json: async () => ({ success: true, name: 'Aphid', scientific: 'Aphidoidea' })
    }));
    app.handleFileSelect({ type: 'image/png', size: 512 });
    await app.analyzeInsect();
    assert.equal(elements.get('results').style.display, 'block');

    app.handleFileSelect({ type: 'image/jpeg', size: 600 });
    assert.equal(elements.get('results').style.display, 'none');
    assert.equal(app.getState().lastPredictionResult, null);
});

test('IndexedDB history add, list, and delete work', async () => {
    const { app, store } = loadAppWithMocks(async () => ({}));
    const id = await app.HistoryStore.add({ timestamp: Date.now(), thumbnail: 'data:...', result: { name: 'Bee' } });
    let items = await app.HistoryStore.getAll();
    assert.equal(items.length, 1);
    await app.HistoryStore.remove(id);
    items = await app.HistoryStore.getAll();
    assert.equal(items.length, 0);
    assert.equal(store.length, 0);
});

test('system status banner clearly communicates missing Gemini key and binary model', async () => {
    const { app, elements } = loadAppWithMocks(async () => ({
        ok: true,
        json: async () => ({ multiclass_ready: false, gemini_configured: false })
    }));
    await app.checkBackendHealth();
    const banner = elements.get('systemStatusBanner');
    assert.equal(banner.style.display, 'block');
    assert.equal(banner.className, 'system-status-banner warn');
    assert.match(banner.textContent, /GEMINI_API_KEY/);

    app.switchLanguage('hi');
    assert.match(banner.textContent, /GEMINI_API_KEY/);
    assert.match(banner.textContent, /बाइनरी/);
});

test('regression: upload-card::before has pointer-events: none and crop/plantPart are sent to /analyze', async () => {
    const __dirname = path.dirname(fileURLToPath(import.meta.url));
    const css = fs.readFileSync(path.join(__dirname, '..', 'styles.css'), 'utf8');
    const beforeMatch = css.match(/\.upload-card::before\s*\{[\s\S]*?\}/);
    assert.ok(beforeMatch, '.upload-card::before rule should exist');
    assert.match(beforeMatch[0], /pointer-events:\s*none\s*;/);

    let capturedBody = null;
    const { app, elements } = loadAppWithMocks(async (_url, opts) => {
        capturedBody = JSON.parse(opts.body);
        return { ok: true, json: async () => ({ success: true, name: 'Aphid' }) };
    });

    elements.get('cropSelect').value = 'Wheat';
    elements.get('plantPartSelect').value = 'Leaves';
    app.handleFileSelect({ type: 'image/png', size: 512 });
    await app.analyzeInsect();

    assert.equal(capturedBody.crop, 'Wheat');
    assert.equal(capturedBody.plant_part, 'Leaves');
});

test('localization preserves selections and translates Ladybird, Caterpillar, Unknown, and legacy history', async () => {
    const { app, elements } = loadAppWithMocks(async () => ({}));
    elements.get('cropSelect').value = 'Wheat';
    elements.get('plantPartSelect').value = 'Leaves';

    // 1. Ladybird bilingual result preserves Latin scientific name
    app.renderPredictionResult({
        is_insect: true,
        scientific: 'Coccinella septempunctata',
        translations: {
            en: { name: 'Ladybird', scientific: 'Coccinella septempunctata', harmful: 'No - Beneficial' },
            hi: { name: 'लेडीबर्ड', scientific: 'Coccinella septempunctata', harmful: 'नहीं - लाभकारी' }
        }
    }, 'data:image/png;base64,ZmFrZQ==');

    app.switchLanguage('hi');
    assert.equal(elements.get('cropSelect').value, 'Wheat');
    assert.equal(elements.get('plantPartSelect').value, 'Leaves');
    assert.equal(elements.get('insectName').textContent, 'लेडीबर्ड');
    assert.equal(elements.get('scientificName').textContent, 'Coccinella septempunctata');
    assert.equal(elements.get('resultImage').getAttribute('alt'), 'कीट');
    assert.equal(elements.get('previewImage').getAttribute('alt'), 'पूर्वावलोकन');

    // 2. Legacy English-only saved history entry (Caterpillar) & Unknown result localize to Hindi
    await app.HistoryStore.add({
        timestamp: Date.now(),
        thumbnail: 'data:...',
        result: { name: 'Caterpillar', harmful: 'Yes - Harmful', scientific: 'Lepidoptera' }
    });
    app.renderPredictionResult({
        is_insect: false,
        name: 'Unknown / Not an Insect',
        scientific: 'N/A',
        harmful: 'Unknown'
    }, 'data:image/png;base64,ZmFrZQ==');
    assert.equal(elements.get('insectName').textContent, 'अज्ञात / कीट नहीं है');
    assert.equal(elements.get('harmful').textContent, 'अज्ञात');

    app.switchLanguage('en');
    assert.equal(elements.get('insectName').textContent, 'Unknown / Not an Insect');
    assert.equal(elements.get('resultImage').getAttribute('alt'), 'Insect');
});

test('preferences restore on reload and IndexedDB sync preserves local records', async () => {
    let syncedPayload = null;
    const { app, elements, store } = loadAppWithMocks(async (url, opts) => {
        if (url.endsWith('/api/preferences')) {
            return {
                ok: true,
                json: async () => ({
                    success: true,
                    preferences: { language: 'hi', default_crop: 'Tomato', default_plant_part: 'Leaves' }
                })
            };
        }
        if (url.endsWith('/api/identifications/sync')) {
            syncedPayload = JSON.parse(opts.body);
            return { ok: true, json: async () => ({ success: true, identifications: syncedPayload.records }) };
        }
        return { ok: true, json: async () => ({}) };
    });

    await app.HistoryStore.add({ timestamp: 1700000000000, thumbnail: 'data:image/png;base64,ZmFrZQ==', result: { name: 'Bee' } });
    await app.loadAndApplyPreferences();

    assert.equal(app.getState().currentLang, 'hi');
    assert.equal(elements.get('cropSelect').value, 'Tomato');
    assert.equal(elements.get('plantPartSelect').value, 'Leaves');

    const history = await app.fetchAuthoritativeHistory();
    assert.equal(history.length, 1);
    assert.equal(syncedPayload.records.length, 1);
    // Existing IndexedDB record was NOT deleted during sync
    assert.equal(store.length, 1);

    // Calling fetchAuthoritativeHistory again must NOT re-sync already-synced records
    syncedPayload = null;
    store[0].synced = true;
    await app.fetchAuthoritativeHistory();
    assert.equal(syncedPayload, null);
});

test('mobile navigation menu opens, closes, locks body scroll, and gallery/solution assets exist', () => {
    const __dirname = path.dirname(fileURLToPath(import.meta.url));
    const assetsDir = path.join(__dirname, '..', 'assets');
    for (const f of ['aphid.jpg', 'ladybug.jpg', 'caterpillar.jpg', 'problem-crop-pest.jpg', 'solution-ai-scouting.svg']) {
        assert.ok(fs.existsSync(path.join(assetsDir, f)), `Missing asset: ${f}`);
    }

    const { app, elements } = loadAppWithMocks(async () => ({}));
    app.openMobileMenu();
    assert.equal(elements.get('mobileNav').classList.contains('is-open'), true);
    assert.equal(elements.get('mobileMenuBtn').getAttribute('aria-expanded'), 'true');
    assert.equal(elements.get('mobileNavBackdrop').hidden, false);
    assert.equal(globalThis.document.body.classList.contains('menu-open'), true);

    app.closeMobileMenu();
    assert.equal(elements.get('mobileNav').classList.contains('is-open'), false);
    assert.equal(elements.get('mobileMenuBtn').getAttribute('aria-expanded'), 'false');
    assert.equal(elements.get('mobileNavBackdrop').hidden, true);
    assert.equal(globalThis.document.body.classList.contains('menu-open'), false);
});

test('P2 & P3: switchLanguage with refreshHistory=false skips history fetch, and empty camera frame is blocked', async () => {
    let historyFetches = 0;
    const { app, elements } = loadAppWithMocks(async (url) => {
        if (url.endsWith('/api/identifications')) historyFetches += 1;
        return { ok: true, json: async () => ({ success: true, identifications: [] }) };
    });

    app.switchLanguage('hi', false, false);
    assert.equal(historyFetches, 0);

    // Mock navigator.mediaDevices.getUserMedia returning a stream with 0x0 video dimensions
    let trackStopped = false;
    Object.defineProperty(globalThis, 'navigator', {
        configurable: true,
        value: {
            mediaDevices: {
                getUserMedia: async () => ({
                    getTracks: () => [{ stop: () => { trackStopped = true; } }]
                })
            }
        }
    });

    await app.openCamera();
    const modal = globalThis.document.body.children.find((c) => c.tagName === 'DIV');
    assert.ok(modal, 'Camera modal should be appended');
    const controls = modal.children.find((c) => c.children && c.children.length === 2);
    const captureBtn = controls.children[0];
    const cancelBtn = controls.children[1];

    // Video has 0x0 dimensions by default -> Capture must fail safely without previewing
    captureBtn.click();
    assert.equal(elements.get('previewArea').style.display, undefined);
    assert.equal(elements.get('inlineErrorBanner').style.display, 'flex');

    // Modal remains open and cancelable
    cancelBtn.click();
    assert.equal(trackStopped, true);
});

test('Phase 5.1: Hindi top-3 labels, immediate cached history translation, unverified badge, and preference race guard', async () => {
    let historyFetches = 0;
    const abortedSignals = [];
    const { app, elements } = loadAppWithMocks(async (url, opts = {}) => {
        if (url.endsWith('/api/identifications')) {
            historyFetches += 1;
            return {
                ok: true,
                json: async () => ({
                    success: true,
                    identifications: [
                        {
                            id: 101,
                            timestamp: 1735450000000,
                            result: {
                                is_insect: true,
                                name: 'Ladybug (Ladybird Beetle)',
                                scientific: 'Coccinellidae',
                                harmful: 'No - Beneficial',
                                status_code: 'beneficial',
                                confidence: 0.99,
                                translations: {
                                    en: { name: 'Ladybug (Ladybird Beetle)', harmful: 'No - Beneficial', status_code: 'beneficial' },
                                    hi: { name: 'लेडीबग (सोनपंखी भृंग)', harmful: 'नहीं - लाभकारी', status_code: 'beneficial' }
                                }
                            }
                        }
                    ]
                })
            };
        }
        if (url.endsWith('/api/preferences') && opts.method === 'PUT') {
            if (opts.signal) {
                opts.signal.addEventListener('abort', () => abortedSignals.push(true));
            }
            return { ok: true, json: async () => ({ success: true, preferences: JSON.parse(opts.body) }) };
        }
        return { ok: true, json: async () => ({ success: true, preferences: { language: 'hi' } }) };
    });

    app.switchLanguage('en', false, true);
    await new Promise((r) => setTimeout(r, 100));
    assert.equal(historyFetches, 1);
    assert.ok(elements.get('historyList').children[0].innerHTML.includes('Ladybug (Ladybird Beetle)'));

    app.renderPredictionResult({
        is_insect: true,
        is_verified_insect: false,
        verification_status: 'unverified_local_prediction',
        name: 'Ladybug (Ladybird Beetle)',
        scientific: 'Coccinellidae',
        harmful: 'No - Beneficial',
        status_code: 'beneficial',
        confidence: 1.0,
        top_predictions: [
            { class: 'Ladybug', confidence: 1.0 },
            { class: 'Beetle', confidence: 0.0 },
            { class: 'Butterfly', confidence: 0.0 }
        ],
        translations: {
            en: { name: 'Ladybug (Ladybird Beetle)', harmful: 'No - Beneficial', status_code: 'beneficial' },
            hi: { name: 'लेडीबग (सोनपंखी भृंग)', harmful: 'नहीं - लाभकारी', status_code: 'beneficial' }
        }
    }, 'data:image/png;base64,ZmFrZQ==');

    assert.ok(elements.get('statusBadge').textContent.includes('Unverified (Local CNN)'));

    // Switching to Hindi updates top-3 labels, unverified badge, and cached history WITHOUT extra fetch
    app.switchLanguage('hi');
    assert.equal(historyFetches, 1);
    const rowsHtml = elements.get('topPredictionsList').children.map((c) => c.innerHTML).join('\n');
    assert.ok(rowsHtml.includes('लेडीबग (Ladybug)'));
    assert.ok(rowsHtml.includes('भृंग (Beetle)'));
    assert.ok(rowsHtml.includes('100.0%'));
    assert.ok(elements.get('statusBadge').textContent.includes('असत्यापित (लोकल CNN)'));
    const histChildren = elements.get('historyList').children;
    assert.ok(histChildren[histChildren.length - 1].innerHTML.includes('लेडीबग (सोनपंखी भृंग)'));

    // Rapid HI -> EN switch aborts superseded PUT and keeps latest 'en' even if stale GET resolves
    app.switchLanguage('hi');
    app.switchLanguage('en');
    assert.ok(abortedSignals.length >= 1);
    await app.loadAndApplyPreferences();
    assert.equal(app.getState().currentLang, 'en');

    // Legacy free-text titles without translations.hi.name get safe Hindi group prefix without altering original name
    app.switchLanguage('hi');
    app.renderPredictionResult({ name: 'Seven-spot Ladybird', harmful: 'No - Beneficial' }, 'data:image/png;base64,ZmFrZQ==');
    assert.equal(elements.get('insectName').textContent, 'लेडीबर्ड (Seven-spot Ladybird)');
    app.renderPredictionResult({ name: 'Armyworm / Cereal Leaf Caterpillar', harmful: 'Yes - Harmful' }, 'data:image/png;base64,ZmFrZQ==');
    assert.equal(elements.get('insectName').textContent, 'इल्ली (Armyworm / Cereal Leaf Caterpillar)');
    app.renderPredictionResult({ name: 'Exotic Scarab XYZ', harmful: 'Variable' }, 'data:image/png;base64,ZmFrZQ==');
    assert.equal(elements.get('insectName').textContent, 'Exotic Scarab XYZ');
});

test('Crop Disease Detection: upload, /analyze-disease request, bilingual EN/HI render, and history routing', async () => {
    let postedUrl = '';
    let postedBody = null;
    const diseasePayload = {
        success: true,
        analysis_type: 'crop_disease',
        is_plant: true,
        is_healthy: false,
        is_uncertain: false,
        crop_name: 'Tomato',
        disease_name: 'Early Blight',
        scientific: 'Alternaria solani',
        disease_category: 'Fungal',
        symptoms: 'Dark concentric spots on leaves.',
        causes: 'Alternaria solani fungus.',
        severity: 'Moderate',
        severity_code: 'moderate',
        confidence_note: 'High visual match.',
        next_steps: 'Remove affected leaves and consult an agronomist.',
        translations: {
            en: {
                crop_name: 'Tomato',
                disease_name: 'Early Blight',
                scientific: 'Alternaria solani',
                disease_category: 'Fungal',
                symptoms: 'Dark concentric spots on leaves.',
                causes: 'Alternaria solani fungus.',
                severity: 'Moderate',
                severity_code: 'moderate',
                confidence_note: 'High visual match.',
                next_steps: 'Remove affected leaves and consult an agronomist.',
                is_plant: true,
                is_healthy: false,
                is_uncertain: false
            },
            hi: {
                crop_name: 'टमाटर',
                disease_name: 'अगेती झुलसा (Early Blight)',
                scientific: 'Alternaria solani',
                disease_category: 'फफूंद जनित',
                symptoms: 'पत्तियों पर गहरे संकेंद्रित धब्बे।',
                causes: 'Alternaria solani फफूंद।',
                severity: 'मध्यम',
                severity_code: 'moderate',
                confidence_note: 'लक्षणों से मजबूत मिलान।',
                next_steps: 'संक्रमित पत्तियां हटाएं और कृषि विशेषज्ञ से सलाह लें।',
                is_plant: true,
                is_healthy: false,
                is_uncertain: false
            }
        }
    };

    const { app, elements } = loadAppWithMocks(async (url, opts = {}) => {
        if (url.endsWith('/analyze-disease')) {
            postedUrl = url;
            postedBody = JSON.parse(opts.body);
            return { ok: true, status: 200, json: async () => diseasePayload };
        }
        if (url.endsWith('/api/identifications')) {
            return {
                ok: true,
                json: async () => ({
                    identifications: [
                        { id: 42, timestamp: 1700000000000, result: diseasePayload }
                    ]
                })
            };
        }
        return { ok: true, json: async () => ({ success: true }) };
    });

    elements.get('diseaseCropSelect').value = 'Tomato';
    elements.get('diseasePartSelect').value = 'Leaf';

    const fakeFile = { type: 'image/png', size: 2048, name: 'leaf.png' };
    app.handleDiseaseFileSelect(fakeFile);
    assert.equal(elements.get('diseasePreviewArea').style.display, 'block');
    assert.equal(elements.get('diseaseUploadButtons').style.display, 'none');

    await app.analyzeCropDisease();
    assert.ok(postedUrl.endsWith('/analyze-disease'));
    assert.equal(postedBody.crop, 'Tomato');
    assert.equal(postedBody.plant_part, 'Leaf');
    assert.equal(elements.get('diseaseResults').style.display, 'block');
    assert.equal(elements.get('diseaseName').textContent, 'Early Blight');
    assert.equal(elements.get('diseaseSeverityBadge').className, 'status-badge moderate');
    assert.equal(elements.get('diseaseCropName').textContent, 'Tomato');

    // Switch to Hindi: disease result translates and crop/part dropdowns preserve selection
    app.switchLanguage('hi', false, false);
    assert.equal(elements.get('diseaseCropSelect').value, 'Tomato');
    assert.equal(elements.get('diseasePartSelect').value, 'Leaf');
    assert.equal(elements.get('diseaseName').textContent, 'अगेती झुलसा (Early Blight)');
    assert.equal(elements.get('diseaseCropName').textContent, 'टमाटर');
    assert.equal(elements.get('diseaseSeverityBadge').textContent, 'मध्यम');
    assert.equal(elements.get('diseaseAnalyzeBtn').textContent, 'फसल रोग का विश्लेषण करें');

    // History card displays disease pill and resets cleanly
    await new Promise((r) => setTimeout(r, 60));
    const histChildren = elements.get('historyList').children;
    assert.equal(histChildren.length, 1);
    assert.ok(histChildren[0].innerHTML.includes('history-type-pill disease'));
    app.resetDiseaseSelectionState();
    assert.equal(elements.get('diseaseResults').style.display, 'none');
    assert.equal(elements.get('diseasePreviewArea').style.display, 'none');
});

test('AI Treatment & Prevention Advisor: insect/disease context, EN/HI render, and saved advice', async () => {
    let postedAdviceUrl = '';
    let postedAdviceBody = null;
    const advicePayload = {
        success: true,
        advice_id: 99,
        advisory_status: 'ipm_advice_ready',
        is_uncertain: false,
        is_healthy: false,
        target_name: 'Aphid',
        crop: 'Tomato',
        severity: 'Yes - Harmful',
        summary: 'IPM guidance for Aphids.',
        immediate_actions: ['Inspect leaf undersides.'],
        treatment_recommendations: ['Use mechanical water spray first.'],
        natural_methods: ['Protect ladybugs.'],
        prevention_methods: ['Avoid excess nitrogen.'],
        monitoring_instructions: ['Check twice weekly.'],
        safety_precautions: ['Follow official labels.'],
        when_to_consult_expert: 'Consult KVK if severe.',
        disclaimer: 'Confirm locally before treatment.',
        translations: {
            en: {
                summary: 'IPM guidance for Aphids.',
                immediate_actions: ['Inspect leaf undersides.'],
                treatment_recommendations: ['Use mechanical water spray first.'],
                natural_methods: ['Protect ladybugs.'],
                prevention_methods: ['Avoid excess nitrogen.'],
                monitoring_instructions: ['Check twice weekly.'],
                safety_precautions: ['Follow official labels.'],
                when_to_consult_expert: 'Consult KVK if severe.',
                disclaimer: 'Confirm locally before treatment.'
            },
            hi: {
                summary: 'माहू के लिए IPM सलाह।',
                immediate_actions: ['पत्तियों के निचले हिस्से की जांच करें।'],
                treatment_recommendations: ['पहले पानी की धार का उपयोग करें।'],
                natural_methods: ['लेडीबग को सुरक्षित रखें।'],
                prevention_methods: ['अत्यधिक नाइट्रोजन से बचें।'],
                monitoring_instructions: ['सप्ताह में दो बार जांच करें।'],
                safety_precautions: ['आधिकारिक लेबल का पालन करें।'],
                when_to_consult_expert: 'गंभीर होने पर KVK से पूछें।',
                disclaimer: 'उपचार से पहले स्थानीय पुष्टि करें।'
            }
        }
    };

    const { app, elements } = loadAppWithMocks(async (url, opts = {}) => {
        if (url.endsWith('/api/treatment-advice') && opts.method === 'POST') {
            postedAdviceUrl = url;
            postedAdviceBody = JSON.parse(opts.body);
            return { ok: true, status: 200, json: async () => advicePayload };
        }
        if (url.endsWith('/api/treatment-advice')) {
            return {
                ok: true,
                json: async () => ({
                    success: true,
                    advice_list: [
                        { id: 99, source_type: 'insect', target_name: 'Aphid', crop: 'Tomato', timestamp: 1700000000000, advice: advicePayload }
                    ]
                })
            };
        }
        return { ok: true, json: async () => ({ success: true }) };
    });

    elements.get('cropSelect').value = 'Tomato';
    app.renderPredictionResult({
        record_id: 12,
        is_insect: true,
        is_uncertain: false,
        name: 'Aphid',
        harmful: 'Yes - Harmful',
        description: 'Small sap-sucking pest',
        recommendation: 'Encourage natural predators'
    }, 'data:image/png;base64,ZmFrZQ==');

    const ctx = app.buildAdvisorContextFromInsect();
    assert.equal(ctx.source_type, 'insect');
    assert.equal(ctx.identification_id, 12);
    assert.equal(ctx.crop, 'Tomato');

    await app.requestTreatmentAdvice(ctx);
    assert.ok(postedAdviceUrl.endsWith('/api/treatment-advice'));
    assert.equal(postedAdviceBody.target_name, 'Aphid');
    assert.equal(elements.get('advisorResultsCard').style.display, 'block');
    assert.equal(elements.get('advisorSummary').textContent, 'IPM guidance for Aphids.');
    assert.equal(elements.get('advisorImmediateList').children.length, 1);

    app.switchLanguage('hi', false, false);
    assert.equal(elements.get('advisorSummary').textContent, 'माहू के लिए IPM सलाह।');
    assert.equal(elements.get('advisorExpertText').textContent, 'गंभीर होने पर KVK से पूछें।');

    await new Promise((r) => setTimeout(r, 20));
    assert.equal(elements.get('savedAdviceList').children.length, 1);

    app.resetAdvisorState();
    assert.equal(elements.get('advisorResultsCard').style.display, 'none');
    assert.equal(elements.get('advisorEmptyState').style.display, 'block');
});

test('Weather-Based Pest Risk Alerts: manual location, denied geolocation, EN/HI, and saved alerts', async () => {
    let postedWeatherBody = null;
    const weatherPayload = {
        success: true,
        alert_id: 77,
        deduplicated: false,
        crop: 'Tomato',
        gemini_available: true,
        weather: {
            provider: 'Open-Meteo',
            license: 'CC BY 4.0',
            location_name: 'Pune, Maharashtra, India',
            timezone: 'Asia/Kolkata',
            observed_time: '2026-12-30T16:00',
            forecast_period: '2026-12-30 to 2027-01-03',
            current: {
                temperature_c: 26,
                humidity_pct: 78,
                rainfall_mm: 2.1,
                precipitation_probability_pct: 60,
                wind_speed_kmh: 10,
                condition_en: 'Slight rain',
                condition_hi: 'हल्की बारिश'
            },
            forecast: [
                { date: '2026-12-30', condition_en: 'Slight rain', condition_hi: 'हल्की बारिश', temp_min_c: 20, temp_max_c: 28, precipitation_mm: 2.1, precipitation_probability_pct: 60 },
                { date: '2026-12-31', condition_en: 'Partly cloudy', condition_hi: 'आंशिक बादल', temp_min_c: 19, temp_max_c: 27, precipitation_mm: 0, precipitation_probability_pct: 10 }
            ]
        },
        assessment: {
            risk_level: 'Moderate',
            risk_code: 'moderate',
            summary: 'Moderate weather-based fungal risk for Tomato.',
            potential_risks: ['Early blight favorability'],
            contributing_weather: ['78% humidity'],
            preventive_actions: ['Improve airflow.'],
            monitoring_recommendations: ['Inspect lower leaves.'],
            when_to_consult_expert: 'Contact KVK if lesions appear.',
            disclaimer: 'Potential risk only, not a confirmed outbreak.',
            translations: {
                en: {
                    risk_level: 'Moderate',
                    risk_code: 'moderate',
                    summary: 'Moderate weather-based fungal risk for Tomato.',
                    potential_risks: ['Early blight favorability'],
                    contributing_weather: ['78% humidity'],
                    preventive_actions: ['Improve airflow.'],
                    monitoring_recommendations: ['Inspect lower leaves.'],
                    when_to_consult_expert: 'Contact KVK if lesions appear.',
                    disclaimer: 'Potential risk only, not a confirmed outbreak.'
                },
                hi: {
                    risk_level: 'मध्यम',
                    risk_code: 'moderate',
                    summary: 'टमाटर के लिए मध्यम मौसम-आधारित फफूंद जोखिम।',
                    potential_risks: ['अगेती झुलसा अनुकूल स्थिति'],
                    contributing_weather: ['78% नमी'],
                    preventive_actions: ['हवा का प्रवाह बढ़ाएं।'],
                    monitoring_recommendations: ['निचली पत्तियों की जांच करें।'],
                    when_to_consult_expert: 'धब्बे दिखने पर KVK से संपर्क करें।',
                    disclaimer: 'यह केवल संभावित जोखिम है।'
                }
            }
        }
    };

    const { app, elements } = loadAppWithMocks(async (url, opts = {}) => {
        if (url.endsWith('/api/weather-risk') && opts.method === 'POST') {
            postedWeatherBody = JSON.parse(opts.body);
            return { ok: true, status: 200, json: async () => weatherPayload };
        }
        if (url.endsWith('/api/weather-risk')) {
            return {
                ok: true,
                json: async () => ({
                    success: true,
                    alerts: [
                        {
                            id: 77,
                            location_name: 'Pune, Maharashtra, India',
                            crop: 'Tomato',
                            risk_level: 'Moderate',
                            risk_code: 'moderate',
                            weather_timestamp: '2026-12-30T16:00',
                            timestamp: 1700000000000,
                            weather: weatherPayload.weather,
                            assessment: weatherPayload.assessment
                        }
                    ]
                })
            };
        }
        return { ok: true, json: async () => ({ success: true }) };
    });

    // Missing location shows inline error
    await app.checkWeatherRisk();
    assert.equal(elements.get('weatherErrorBanner').style.display, 'flex');

    // Denied browser geolocation handled gracefully
    Object.defineProperty(globalThis, 'navigator', {
        configurable: true,
        value: {
            geolocation: {
                getCurrentPosition: (_ok, err) => err(new Error('Permission denied'))
            }
        }
    });
    app.requestBrowserGeolocation();
    assert.equal(elements.get('weatherErrorBanner').style.display, 'flex');
    assert.ok(elements.get('weatherErrorText').textContent.includes('Location permission denied'));

    // Manual location + crop selection -> renders weather & risk
    elements.get('weatherLocationInput').value = 'Pune';
    elements.get('weatherCropSelect').value = 'Tomato';
    await app.checkWeatherRisk();
    assert.equal(postedWeatherBody.location, 'Pune');
    assert.equal(postedWeatherBody.crop, 'Tomato');
    assert.equal(elements.get('weatherDashboardCard').style.display, 'block');
    assert.equal(elements.get('weatherRiskBadge').textContent, 'Moderate');
    assert.equal(elements.get('weatherForecastList').children.length, 2);

    // Hindi switching preserves crop and translates weather risk card
    app.switchLanguage('hi', false, false);
    assert.equal(elements.get('weatherCropSelect').value, 'Tomato');
    assert.equal(elements.get('weatherRiskBadge').textContent, 'मध्यम');
    assert.equal(elements.get('weatherRiskSummary').textContent, 'टमाटर के लिए मध्यम मौसम-आधारित फफूंद जोखिम।');

    await new Promise((r) => setTimeout(r, 20));
    assert.equal(elements.get('savedWeatherList').children.length, 1);
});

test('Voice-Based AI Assistant: EN/HI speech input, mic errors, TTS playback, EN/HI chat, and clear', async () => {
    let postedAssistantBody = null;
    let deletedAll = false;
    const assistantPayload = {
        success: true,
        message_id: 301,
        question: 'How to prevent aphids?',
        answer: 'Inspect leaf undersides and protect ladybugs.',
        is_uncertain: false,
        follow_up_tips: ['Scout twice weekly.'],
        translations: {
            en: {
                answer: 'Inspect leaf undersides and protect ladybugs.',
                follow_up_tips: ['Scout twice weekly.']
            },
            hi: {
                answer: 'पत्तियों के निचले हिस्से की जांच करें और लेडीबग को सुरक्षित रखें।',
                follow_up_tips: ['सप्ताह में दो बार जांच करें।']
            }
        }
    };

    const { app, elements } = loadAppWithMocks(async (url, opts = {}) => {
        if (url.endsWith('/api/assistant') && opts.method === 'POST') {
            postedAssistantBody = JSON.parse(opts.body);
            return { ok: true, status: 200, json: async () => assistantPayload };
        }
        if (url.endsWith('/api/assistant') && opts.method === 'DELETE') {
            deletedAll = true;
            return { ok: true, json: async () => ({ success: true, deleted_count: 1 }) };
        }
        if (url.endsWith('/api/assistant')) {
            return { ok: true, json: async () => ({ success: true, messages: [] }) };
        }
        return { ok: true, json: async () => ({ success: true }) };
    });

    // 1. Unsupported browser for SpeechRecognition
    delete globalThis.SpeechRecognition;
    delete globalThis.webkitSpeechRecognition;
    delete globalThis.window.SpeechRecognition;
    delete globalThis.window.webkitSpeechRecognition;
    assert.equal(app.startVoiceInput(), false);
    assert.equal(elements.get('assistantErrorBanner').style.display, 'flex');

    // 2. Mock SpeechRecognition: permission denied + EN + HI voice recognition
    let lastRecInstance = null;
    globalThis.window.SpeechRecognition = class {
        constructor() { lastRecInstance = this; }
        start() {}
        stop() {}
    };

    assert.equal(app.startVoiceInput(), true);
    assert.equal(lastRecInstance.lang, 'en-US');
    lastRecInstance.onerror({ error: 'not-allowed' });
    assert.ok(elements.get('assistantErrorText').textContent.includes('Microphone permission'));

    app.startVoiceInput();
    lastRecInstance.onresult({ results: [[{ transcript: 'How to prevent aphids?' }]] });
    assert.equal(elements.get('assistantInput').value, 'How to prevent aphids?');

    app.switchLanguage('hi', false, false);
    app.startVoiceInput();
    assert.equal(lastRecInstance.lang, 'hi-IN');
    lastRecInstance.onresult({ results: [[{ transcript: 'माहू से बचाव कैसे करें?' }]] });
    assert.equal(elements.get('assistantInput').value, 'माहू से बचाव कैसे करें?');

    // 3. Empty input validation
    app.switchLanguage('en', false, false);
    elements.get('assistantInput').value = '   ';
    await app.sendAssistantQuestion();
    assert.equal(elements.get('assistantErrorBanner').style.display, 'flex');

    // 4. Text question -> API POST -> chat list render
    elements.get('assistantInput').value = 'How to prevent aphids?';
    await app.sendAssistantQuestion();
    assert.equal(postedAssistantBody.question, 'How to prevent aphids?');
    assert.equal(elements.get('assistantChatList').children.length, 1);
    assert.equal(elements.get('assistantPlayBtn').disabled, false);

    // 5. SpeechSynthesis unavailable handled gracefully
    delete globalThis.speechSynthesis;
    delete globalThis.window.speechSynthesis;
    assert.equal(app.speakAssistantText(), false);
    assert.ok(elements.get('assistantTtsStatus').textContent.includes('Voice playback is unavailable'));

    // 6. SpeechSynthesis Play / Pause / Stop
    let spokenText = '';
    let pausedCalled = false;
    let canceledCalled = false;
    globalThis.window.SpeechSynthesisUtterance = class {
        constructor(txt) { this.text = txt; }
    };
    globalThis.window.speechSynthesis = {
        paused: false,
        getVoices: () => [{ lang: 'en-US' }, { lang: 'hi-IN' }],
        speak: (u) => { spokenText = u.text; },
        pause: () => { pausedCalled = true; },
        cancel: () => { canceledCalled = true; }
    };
    assert.equal(app.speakAssistantText(), true);
    assert.ok(spokenText.includes('ladybugs'));
    app.pauseAssistantSpeech();
    assert.equal(pausedCalled, true);
    app.stopAssistantSpeech();
    assert.equal(canceledCalled, true);

    // 7. Switching to Hindi updates chat card answer immediately, and Clear deletes all
    app.switchLanguage('hi', false, true);
    assert.ok(elements.get('assistantChatList').children.some((c) => c.innerHTML.includes('लेडीबग')));
    await app.clearAssistantHistory();
    assert.equal(deletedAll, true);
    assert.equal(elements.get('assistantChatEmpty').style.display, 'block');
});

test('Offline Mode & PWA: manifest, sw.js, registration, offline saved data, queue dedup, and sync', async () => {
    const aiDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
    const manifest = JSON.parse(fs.readFileSync(path.join(aiDir, 'manifest.webmanifest'), 'utf8'));
    assert.equal(manifest.display, 'standalone');
    assert.ok(manifest.icons.some((ic) => ic.sizes === '192x192' && fs.existsSync(path.join(aiDir, ic.src))));
    assert.ok(manifest.icons.some((ic) => ic.sizes === '512x512' && fs.existsSync(path.join(aiDir, ic.src))));
    assert.ok(fs.existsSync(path.join(aiDir, 'offline.html')));
    const swSrc = fs.readFileSync(path.join(aiDir, 'sw.js'), 'utf8');
    assert.ok(swSrc.includes('agripest-static-v16'));
    assert.ok(swSrc.includes('isSensitiveOrDynamicApi'));

    let registeredSw = '';
    const syncedEndpoints = [];
    const { app, elements } = loadAppWithMocks(async (url, opts = {}) => {
        if (opts.method === 'POST') {
            syncedEndpoints.push(url);
            return { ok: true, status: 200, json: async () => ({ success: true, answer: 'Synced answer' }) };
        }
        if (url.endsWith('/api/treatment-advice')) {
            return { ok: true, json: async () => ({ success: true, advice_list: [{ id: 1, source_type: 'insect', target_name: 'Aphid', crop: 'Tomato', advice: { summary: 'IPM' } }] }) };
        }
        if (url.endsWith('/api/weather-risk')) {
            return { ok: true, json: async () => ({ success: true, alerts: [{ id: 2, location_name: 'Pune', crop: 'Tomato', risk_level: 'Low', risk_code: 'low', weather: {}, assessment: {} }] }) };
        }
        if (url.endsWith('/api/assistant')) {
            return { ok: true, json: async () => ({ success: true, messages: [{ id: 3, question: 'Q1', answer: 'A1', payload: {} }] }) };
        }
        return { ok: true, json: async () => ({ success: true }) };
    });

    // Simple in-memory localStorage mock for queue & offline cache persistence
    const lsMap = new Map();
    globalThis.localStorage = {
        getItem: (k) => (lsMap.has(k) ? lsMap.get(k) : null),
        setItem: (k, v) => lsMap.set(k, String(v))
    };

    // Prime online caches first
    await app.renderSavedAdviceList();
    await app.renderSavedWeatherAlerts();
    await app.renderAssistantHistory();

    // Service Worker registration
    Object.defineProperty(globalThis, 'navigator', {
        configurable: true,
        value: {
            onLine: false,
            serviceWorker: {
                register: async (swPath) => {
                    registeredSw = swPath;
                    return { addEventListener() {} };
                }
            }
        }
    });
    await app.registerServiceWorker();
    assert.equal(registeredSw, './sw.js');

    // Offline status indicator in EN & HI
    await app.updateNetworkStatusUI();
    assert.equal(elements.get('networkStatusBadge').textContent, 'Offline');
    assert.equal(elements.get('offlineFeatureNote').style.display, 'inline');
    app.switchLanguage('hi', false, false);
    assert.equal(elements.get('networkStatusBadge').textContent, 'ऑफ़लाइन');
    app.switchLanguage('en', false, false);

    // Offline live AI blocks without fabricating predictions
    elements.get('previewImage').src = 'data:image/png;base64,ZmFrZQ==';
    await app.analyzeInsect();
    assert.ok(elements.get('inlineErrorText').textContent.includes('offline'));

    // Saved advice, weather, and assistant messages remain viewable offline
    await app.renderSavedAdviceList({ useCacheOnly: false });
    await app.renderSavedWeatherAlerts({ useCacheOnly: false });
    await app.renderAssistantHistory({ useCacheOnly: false });
    assert.equal(elements.get('savedAdviceList').children.length >= 1, true);
    assert.equal(elements.get('savedWeatherList').children.length >= 1, true);
    assert.equal(elements.get('assistantChatList').children.length >= 1, true);

    // Queue actions offline + duplicate prevention
    elements.get('assistantInput').value = 'How to manage aphids?';
    const q1 = await app.sendAssistantQuestion();
    assert.equal(q1.queued, true);
    elements.get('assistantInput').value = 'How to manage aphids?';
    const q2 = await app.sendAssistantQuestion();
    assert.equal(q2.queued, true);
    const pendingList = await app.OfflineQueue.list();
    assert.equal(pendingList.length, 1);

    // Reconnect and sync
    Object.defineProperty(globalThis, 'navigator', {
        configurable: true,
        value: { onLine: true, serviceWorker: globalThis.navigator.serviceWorker }
    });
    const syncRes = await app.processOfflineQueue();
    assert.equal(syncRes.synced, 1);
    assert.equal(syncRes.failed, 0);
    assert.equal((await app.OfflineQueue.list()).length, 0);
    assert.equal(syncedEndpoints.length, 1);
});
