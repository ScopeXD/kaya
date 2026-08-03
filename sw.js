/* Posture Coach — minimal service worker.
 * Caches the app shell so the home-screen app opens instantly and survives a
 * flaky connection. The MoveNet model is loaded from a CDN and needs network
 * on first run; after that the browser caches it normally. */
const CACHE = 'posture-coach-v1';
const SHELL = [
  './',
  './index.html',
  './css/styles.css',
  './js/poses.js',
  './js/filter.js',
  './js/voice.js',
  './js/app.js',
  './manifest.json'
];

self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', (e) => {
  e.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (e) => {
  const url = new URL(e.request.url);
  if (url.origin !== location.origin) return; // let CDN/model requests pass through
  e.respondWith(
    caches.match(e.request).then((hit) => hit || fetch(e.request))
  );
});
