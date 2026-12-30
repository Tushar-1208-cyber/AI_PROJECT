/* AgriPest Progressive Web App Service Worker (v16) */

const CACHE_VERSION = 'agripest-static-v16';
const IMAGE_CACHE = 'agripest-images-v1';

const PRECACHE_URLS = [
    './',
    './index.html',
    './offline.html',
    './styles.css?v=16',
    './config.js?v=16',
    './script.js?v=16',
    './manifest.webmanifest',
    './assets/icon-192.png',
    './assets/icon-512.png',
    './assets/aphid.jpg',
    './assets/ladybug.jpg',
    './assets/caterpillar.jpg',
    './assets/problem-crop-pest.jpg',
    './assets/solution-ai-scouting.svg'
];

self.addEventListener('install', (event) => {
    event.waitUntil(
        caches.open(CACHE_VERSION)
            .then((cache) => cache.addAll(PRECACHE_URLS))
            .then(() => self.skipWaiting())
    );
});

self.addEventListener('activate', (event) => {
    event.waitUntil(
        caches.keys()
            .then((keys) => Promise.all(
                keys
                    .filter((key) => key.startsWith('agripest-static-') && key !== CACHE_VERSION)
                    .map((key) => caches.delete(key))
            ))
            .then(() => self.clients.claim())
    );
});

function isSafeUploadedImageRequest(request, url) {
    if (request.method !== 'GET') return false;
    if (request.headers && request.headers.has('Authorization')) return false;
    return url.pathname.includes('/api/uploads/');
}

function isSensitiveOrDynamicApi(url) {
    const p = url.pathname;
    if (p.includes('/api/uploads/')) return false;
    return (
        p.startsWith('/api/') ||
        p.endsWith('/analyze') ||
        p.endsWith('/analyze-disease') ||
        p.endsWith('/predict') ||
        p.endsWith('/predict-detailed') ||
        p.endsWith('/predict-gemini') ||
        p.endsWith('/health') ||
        p.endsWith('/ready') ||
        p.endsWith('/metadata')
    );
}

self.addEventListener('fetch', (event) => {
    const { request } = event;
    if (request.method !== 'GET') return;

    const url = new URL(request.url);

    // 1. Cached uploaded identification images (network-first, fallback to IMAGE_CACHE)
    if (isSafeUploadedImageRequest(request, url)) {
        event.respondWith(
            fetch(request)
                .then((resp) => {
                    if (resp && resp.ok) {
                        const copy = resp.clone();
                        caches.open(IMAGE_CACHE).then((cache) => cache.put(request, copy)).catch(() => {});
                    }
                    return resp;
                })
                .catch(() => caches.open(IMAGE_CACHE).then((cache) => cache.match(request)))
        );
        return;
    }

    // 2. Never cache API responses, credentials, or live AI endpoints
    if (isSensitiveOrDynamicApi(url)) {
        return;
    }

    // 3. Page navigations: network-first, fallback to cached index.html, then offline.html
    if (request.mode === 'navigate') {
        event.respondWith(
            fetch(request)
                .then((resp) => {
                    if (resp && resp.ok && url.origin === self.location.origin) {
                        const copy = resp.clone();
                        caches.open(CACHE_VERSION).then((cache) => cache.put('./index.html', copy)).catch(() => {});
                    }
                    return resp;
                })
                .catch(() => caches.match('./index.html').then((cached) => cached || caches.match('./offline.html')))
        );
        return;
    }

    // 4. Same-origin static assets: cache-first with network fallback
    if (url.origin === self.location.origin) {
        event.respondWith(
            caches.match(request).then((cached) => {
                if (cached) return cached;
                return fetch(request).then((resp) => {
                    if (resp && resp.ok && resp.type === 'basic') {
                        const copy = resp.clone();
                        caches.open(CACHE_VERSION).then((cache) => cache.put(request, copy)).catch(() => {});
                    }
                    return resp;
                });
            })
        );
    }
});
