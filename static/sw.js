const CACHE_NAME = 'cropguard-v1';
const ASSETS = [
    '/',
    '/tips',
    '/static/style.css', // Ensure this matches your CSS filename
    // Add paths to your logo or main images here
];

self.addEventListener('install', (event) => {
    event.waitUntil(
        caches.open(CACHE_NAME).then((cache) => cache.addAll(ASSETS))
    );
});

self.addEventListener('fetch', (event) => {
    event.respondWith(
        caches.match(event.request).then((response) => {
            return response || fetch(event.request);
        })
    );
});