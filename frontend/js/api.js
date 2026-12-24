// Thin client for the CiteWell API: token storage, timeouts, and friendly errors.
(function () {
  "use strict";
  const BASE = (window.CITEWELL_API || "").replace(/\/+$/, "");
  const TOKEN_KEY = "citewell.token";
  const USER_KEY = "citewell.user";
  const GROQ_KEY = "citewell.groqKey"; // sessionStorage only: gone when the tab closes

  class ApiError extends Error {
    constructor(status, message) { super(message); this.status = status; }
  }

  const Session = {
    get token() { try { return localStorage.getItem(TOKEN_KEY); } catch (e) { return null; } },
    get user() { try { return JSON.parse(localStorage.getItem(USER_KEY) || "null"); } catch (e) { return null; } },
    save(token, user) { try { localStorage.setItem(TOKEN_KEY, token); localStorage.setItem(USER_KEY, JSON.stringify(user)); } catch (e) { /* private mode */ } },
    clear() { try { localStorage.removeItem(TOKEN_KEY); localStorage.removeItem(USER_KEY); } catch (e) { /* ignore */ } },
    get groqKey() { try { return sessionStorage.getItem(GROQ_KEY) || ""; } catch (e) { return ""; } },
    setGroqKey(v) { try { v ? sessionStorage.setItem(GROQ_KEY, v) : sessionStorage.removeItem(GROQ_KEY); } catch (e) { /* ignore */ } },
  };

  async function request(path, opts) {
    const o = Object.assign({ method: "GET", auth: true, timeoutMs: 90000 }, opts || {});
    const headers = Object.assign({}, o.headers);
    if (o.auth && Session.token) headers["Authorization"] = "Bearer " + Session.token;
    let body;
    if (o.form) body = o.form;
    else if (o.body !== undefined) { headers["Content-Type"] = "application/json"; body = JSON.stringify(o.body); }

    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), o.timeoutMs);
    let res;
    try {
      res = await fetch(BASE + path, { method: o.method, headers, body, signal: ctl.signal });
    } catch (e) {
      throw new ApiError(0, e.name === "AbortError"
        ? "The server took too long to answer. If it was asleep, try again in a few seconds."
        : "Can't reach the server. Check your connection and try again.");
    } finally { clearTimeout(timer); }

    if (o.raw && res.ok) return res;
    let data = null;
    try { data = await res.json(); } catch (e) { /* not JSON */ }
    if (!res.ok) {
      let msg = (data && (typeof data.detail === "string" ? data.detail : null)) || "Something went wrong (" + res.status + ").";
      if (res.status === 422) msg = "That request wasn't valid. Please check what you typed.";
      if (res.status === 401 && o.auth) { Session.clear(); window.dispatchEvent(new Event("citewell:signed-out")); msg = "Your session ended. Please sign in again."; }
      throw new ApiError(res.status, msg);
    }
    return data;
  }

  window.Api = {
    ApiError, Session, base: BASE,
    health: () => request("/health", { auth: false, timeoutMs: 8000 }),
    config: () => request("/api/config", { auth: false, timeoutMs: 20000 }),
    login: (email, password) => request("/api/auth/login", { method: "POST", auth: false, body: { email, password } }),
    google: (credential) => request("/api/auth/google", { method: "POST", auth: false, body: { credential } }),
    guest: () => request("/api/auth/guest", { method: "POST", auth: false }),
    me: () => request("/api/auth/me"),
    upload: (files) => { const f = new FormData(); files.forEach((x) => f.append("files", x, x.name)); return request("/api/uploads", { method: "POST", form: f, timeoutMs: 180000 }); },
    deleteUpload: (id) => request("/api/uploads/" + encodeURIComponent(id), { method: "DELETE" }),
    ask: (payload) => request("/api/ask", { method: "POST", body: payload, headers: Session.groqKey ? { "X-Groq-Key": Session.groqKey } : {}, timeoutMs: 120000 }),
    feedback: (answer_id, rating) => request("/api/feedback", { method: "POST", body: { answer_id, rating } }),
    adminStats: () => request("/api/admin/stats"),
    adminUsers: () => request("/api/admin/users"),
    adminFeedback: () => request("/api/admin/feedback?limit=200"),
    adminCsv: () => request("/api/admin/feedback.csv", { raw: true }),
  };
})();
