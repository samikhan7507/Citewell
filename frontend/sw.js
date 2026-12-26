// CiteWell service worker: caches the app shell so it opens instantly and offline
// (answers still need the network). API calls are never cached.
const CACHE = "citewell-shell-v3";
const SHELL = [
  "./", "./index.html", "./config.js", "./manifest.webmanifest",
  "./css/styles.css", "./js/api.js", "./js/render.js", "./js/app.js",
  "./icons/logo.svg", "./icons/icon-192.png", "./icons/icon-512.png",
];

self.addEventListener("install", (event) => {
  event.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  const url = new URL(req.url);
  if (req.method !== "GET" || url.origin !== self.location.origin) return; // API + Google: network only
  // config.js changes per deployment, so always try the network first for it and for the page itself.
  const networkFirst = url.pathname.endsWith("config.js") || req.mode === "navigate";
  if (networkFirst) {
    event.respondWith(fetch(req).then((res) => {
      const copy = res.clone();
      caches.open(CACHE).then((c) => c.put(req, copy));
      return res;
    }).catch(() => caches.match(req).then((hit) => hit || caches.match("./index.html"))));
    return;
  }
  event.respondWith(caches.match(req).then((hit) => hit || fetch(req)));
});
