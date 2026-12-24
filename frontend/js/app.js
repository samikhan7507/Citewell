// CiteWell front end: sign-in, asking, uploads, admin. No framework, no build step.
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const R = window.Render, A = window.Api;
  const VIEWS = ["view-login", "view-app", "view-admin"];
  const state = { config: null, mode: "sample", upload: null, ready: false, busy: false, installEvent: null, pollTimer: null };

  // ------------------------------------------------------------------ small helpers
  function show(view) { VIEWS.forEach((v) => { $(v).hidden = v !== view; }); window.scrollTo(0, 0); }
  function setError(el, message) { el.textContent = message || ""; el.hidden = !message; }
  let toastTimer;
  function toast(message) {
    const t = $("toast"); t.textContent = message; t.hidden = false;
    clearTimeout(toastTimer); toastTimer = setTimeout(() => { t.hidden = true; }, 4000);
  }
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const isAdminRoute = () => location.hash === "#/admin";
  const isIOS = () => /iphone|ipad|ipod/i.test(navigator.userAgent) && !window.MSStream;
  const isStandalone = () => window.matchMedia("(display-mode: standalone)").matches || navigator.standalone === true;

  // ------------------------------------------------------------------ server wake-up
  // Free hosts put idle servers to sleep; the first request can take up to a minute.
  async function loadConfig(onWaiting) {
    for (let attempt = 0; attempt < 25; attempt++) {
      try { return await A.config(); }
      catch (e) { if (onWaiting) onWaiting(); await sleep(3000); }
    }
    throw new A.ApiError(0, "The server is not responding. Please try again in a minute.");
  }

  function pollReady() {
    clearInterval(state.pollTimer);
    const banner = $("banner");
    const check = async () => {
      try {
        const h = await A.health();
        state.ready = !!h.ready;
        if (h.state === "error") { banner.textContent = "The server could not start its search model. The admin should check the logs."; banner.hidden = false; clearInterval(state.pollTimer); }
        else if (h.ready) { banner.hidden = true; clearInterval(state.pollTimer); }
        else { banner.textContent = "Warming up the search model. The first start can take up to a minute…"; banner.hidden = false; }
      } catch (e) { banner.textContent = "Waking the server up. This can take up to a minute on the first visit…"; banner.hidden = false; }
      $("ask-btn").disabled = !state.ready;
    };
    check(); state.pollTimer = setInterval(check, 3000);
  }

  // ------------------------------------------------------------------ login
  function initGoogleButton() {
    const slot = $("google-slot"), missing = $("google-missing");
    const cid = state.config && state.config.google_client_id;
    slot.innerHTML = "";
    if (!cid) { slot.hidden = true; missing.hidden = false; return; }
    slot.hidden = false; missing.hidden = true;
    let tries = 0;
    const render = () => {
      if (window.google && window.google.accounts && window.google.accounts.id) {
        window.google.accounts.id.initialize({ client_id: cid, callback: onGoogleCredential, auto_select: false, ux_mode: "popup" });
        const width = Math.min(340, Math.max(220, slot.clientWidth || 320));
        window.google.accounts.id.renderButton(slot, { theme: "outline", size: "large", shape: "pill", text: "continue_with", logo_alignment: "left", width });
      } else if (tries++ < 40) setTimeout(render, 250);
      else { slot.hidden = true; missing.textContent = "Google sign-in could not load. Check your connection or use the options below."; missing.hidden = false; }
    };
    render();
  }

  async function onGoogleCredential(response) {
    setError($("login-error"), "");
    try { finishLogin(await A.google(response.credential)); }
    catch (e) { setError($("login-error"), e.message); }
  }

  function finishLogin(result) { A.Session.save(result.token, result.user); state.upload = null; route(); }

  async function showLogin(notice) {
    show("view-login");
    setError($("login-error"), notice || "");
    $("guest-btn").hidden = !(state.config && state.config.allow_guest);
    $("admin-details").hidden = !(state.config && state.config.admin_login);
    initGoogleButton();
  }

  // ------------------------------------------------------------------ routing
  async function route() {
    if (!A.Session.token) return showLogin();
    let me;
    try { me = await A.me(); }
    catch (e) { if (e.status === 401) return showLogin("Your session ended. Please sign in again."); me = null; }
    const user = (me && me.user) || A.Session.user;
    if (!user) return showLogin();
    if (isAdminRoute() && user.role === "admin") return showAdmin();
    showApp(user, me);
  }

  // ------------------------------------------------------------------ app view
  function showApp(user, me) {
    show("view-app");
    $("who").textContent = user.role === "guest" ? "Guest" : (user.name || user.email);
    $("admin-link").hidden = user.role !== "admin";
    $("install-btn").hidden = isStandalone() || !(state.installEvent || isIOS());
    $("api-docs-link").href = A.base + "/docs";
    $("version").textContent = state.config && state.config.version ? "v" + state.config.version : "";
    renderQuota(me ? me.questions_remaining : null);
    state.canUpload = me ? me.can_upload : user.role !== "guest";
    const cfg = state.config || {};
    $("question").maxLength = cfg.max_question_chars || 1000;
    renderExamples();
    setMode(state.mode);
    pollReady();
  }

  function renderQuota(remaining) {
    $("quota").textContent = remaining == null ? "" : remaining + " free question" + (remaining === 1 ? "" : "s") + " left today";
  }

  function renderExamples() {
    const box = $("examples"); box.innerHTML = "";
    const examples = (state.config && state.config.example_questions) || [];
    if (state.mode !== "sample" || $("results").children.length) return;
    examples.forEach((q) => {
      const b = document.createElement("button");
      b.type = "button"; b.className = "chip"; b.textContent = q;
      b.addEventListener("click", () => { $("question").value = q; autosize(); ask(); });
      box.appendChild(b);
    });
  }

  function setMode(mode) {
    state.mode = mode;
    $("tab-sample").setAttribute("aria-selected", String(mode === "sample"));
    $("tab-upload").setAttribute("aria-selected", String(mode === "upload"));
    $("upload-card").hidden = mode !== "upload";
    $("upload-guest").hidden = !(mode === "upload" && !state.canUpload);
    $("drop").hidden = !state.canUpload; 
    $("results").innerHTML = "";
    renderExamples();
    const names = ((state.config && state.config.sample_documents) || []).map(R.friendlyDocName);
    $("status").textContent = mode === "sample"
      ? (names.length ? "Searching " + names.length + " sample documents: " + names.join(", ") + "." : "")
      : state.upload ? "Searching " + state.upload.files.length + " file" + (state.upload.files.length === 1 ? "" : "s") + " (" + state.upload.num_chunks + " passages, " + state.upload.num_tables + " tables)."
      : "No documents yet. Add PDF or Word files above.";
  }

  // ------------------------------------------------------------------ uploads
  async function handleFiles(fileList) {
    const cfg = state.config || {}, files = Array.from(fileList || []);
    setError($("upload-error"), "");
    if (!files.length) return;
    if (files.length > (cfg.max_upload_files || 5)) return setError($("upload-error"), "Upload at most " + cfg.max_upload_files + " files at a time.");
    const tooBig = files.find((f) => f.size > (cfg.max_upload_mb || 50) * 1024 * 1024);
    if (tooBig) return setError($("upload-error"), tooBig.name + " is larger than " + cfg.max_upload_mb + " MB.");
    const list = $("file-list"); list.innerHTML = "";
    files.forEach((f) => { const li = document.createElement("li"); li.textContent = f.name; list.appendChild(li); });
    $("upload-hint").textContent = "Reading your documents… this can take a moment.";
    $("drop").style.opacity = ".6";
    try {
      if (state.upload) A.deleteUpload(state.upload.session_id).catch(() => {});
      state.upload = await A.upload(files);
      (state.upload.skipped || []).forEach((s) => toast(s.name + " was skipped. " + s.reason));
      list.innerHTML = "";
      state.upload.files.forEach((n) => { const li = document.createElement("li"); li.textContent = "✓ " + n; list.appendChild(li); });
      setMode("upload");
    } catch (e) { state.upload = null; setError($("upload-error"), e.message); }
    finally { $("upload-hint").textContent = "or drop them here"; $("drop").style.opacity = ""; $("file-input").value = ""; }
  }

  // ------------------------------------------------------------------ asking
  function autosize() { const t = $("question"); t.style.height = "auto"; t.style.height = Math.min(t.scrollHeight, 180) + "px"; }

  async function ask() {
    const input = $("question"), question = input.value.trim();
    if (!question || state.busy) return;
    if (!state.ready) return toast("The server is still warming up. Try again in a few seconds.");
    if (state.mode === "upload" && !state.upload) return toast("Add your documents first.");
    state.busy = true; $("ask-btn").disabled = true;
    $("examples").innerHTML = "";

    const box = document.createElement("div");
    box.className = "exchange card";
    box.innerHTML = '<div class="q-bubble"></div><div class="skeleton"></div><div class="skeleton" style="width:80%"></div><div class="skeleton" style="width:60%"></div>';
    box.querySelector(".q-bubble").textContent = question;
    $("results").prepend(box);
    input.value = ""; autosize();

    try {
      const r = await A.ask({ question, mode: state.mode, session_id: state.mode === "upload" ? state.upload.session_id : null });
      box.innerHTML = '<div class="q-bubble"></div><div class="answer">' + R.formatAnswer(r.answer) + "</div>" + R.evidenceHtml(r.evidence) +
        '<div class="rate" data-answer="' + R.escapeHtml(r.answer_id) + '"><span>Was this helpful?</span>' +
        '<button class="btn ghost small" data-rate="up" type="button">Helpful</button><button class="btn ghost small" data-rate="down" type="button">Not helpful</button></div>' +
        '<div class="meta">' + R.escapeHtml((r.model || "") + (r.timings_ms ? " · " + (r.timings_ms.total / 1000).toFixed(1) + " s" : "")) + "</div>";
      box.querySelector(".q-bubble").textContent = question;
      renderQuota(r.questions_remaining);
    } catch (e) {
      if (e.status === 404 && state.mode === "upload") { state.upload = null; setMode("upload"); }
      box.innerHTML = '<div class="q-bubble"></div><div class="error" role="alert" style="margin:0"></div>';
      box.querySelector(".q-bubble").textContent = question;
      box.querySelector(".error").textContent = e.message;
    } finally { state.busy = false; $("ask-btn").disabled = !state.ready; }
  }

  function onResultsClick(event) {
    const ref = event.target.closest("sup.ref");
    if (ref) {
      const target = ref.closest(".exchange").querySelector('.src-item[data-n="' + ref.dataset.ref + '"]');
      if (target) { target.open = true; target.scrollIntoView({ behavior: "smooth", block: "center" }); }
      return;
    }
    const btn = event.target.closest("[data-rate]");
    if (!btn) return;
    const holder = btn.closest(".rate");
    holder.innerHTML = "<span>Thanks, your feedback was recorded.</span>";
    A.feedback(holder.dataset.answer, btn.dataset.rate).catch((e) => { holder.innerHTML = "<span>Your feedback could not be saved.</span>"; toast(e.message); });
  }

  // ------------------------------------------------------------------ admin
  async function showAdmin() {
    show("view-admin"); setError($("admin-error"), "");
    try {
      const [stats, fb, users] = await Promise.all([A.adminStats(), A.adminFeedback(), A.adminUsers()]);
      const cards = [
        ["Users", stats.users], ["Questions today", stats.questions_today], ["Helpful", stats.feedback.up], ["Not helpful", stats.feedback.down],
        ["Indexed passages", stats.indexed_chunks], ["Active uploads", stats.active_upload_sessions], ["Server", stats.engine_state],
      ];
      $("admin-stats").innerHTML = cards.map((c) => '<div class="stat"><b>' + R.escapeHtml(c[1]) + "</b><span>" + R.escapeHtml(c[0]) + "</span></div>").join("") +
        '<div class="stat" style="grid-column:1/-1"><span>Models: ' + R.escapeHtml(stats.llm_model) + " · " + R.escapeHtml(stats.embedding_model) + " · v" + R.escapeHtml(stats.version) + "</span></div>";
      $("fb-rows").innerHTML = fb.feedback.map((r) => "<tr><td>" + R.escapeHtml(R.formatDate(r.timestamp)) + '</td><td><span class="pill ' + R.escapeHtml(r.rating) + '">' + R.escapeHtml(r.rating) +
        "</span></td><td>" + R.escapeHtml(r.mode) + "</td><td>" + R.escapeHtml(r.user_email || "guest") + '</td><td class="wrap">' + R.escapeHtml(r.question) + '</td><td class="wrap">' + R.escapeHtml(R.tidyExcerpt(r.answer, 240)) + "</td></tr>").join("") || '<tr><td colspan="6">No feedback yet.</td></tr>';
      $("user-rows").innerHTML = users.users.map((u) => "<tr><td>" + R.escapeHtml(u.email) + "</td><td>" + R.escapeHtml(u.name) + '</td><td><span class="pill">' + R.escapeHtml(u.role) + "</span></td><td>" +
        R.escapeHtml(u.provider) + "</td><td>" + R.escapeHtml(R.formatDate(u.created_at)) + "</td><td>" + R.escapeHtml(R.formatDate(u.last_login)) + "</td></tr>").join("");
    } catch (e) { setError($("admin-error"), e.message); }
  }

  async function downloadCsv() {
    try {
      const res = await A.adminCsv(), blob = await res.blob(), url = URL.createObjectURL(blob);
      const a = document.createElement("a"); a.href = url; a.download = "citewell-feedback.csv"; document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (e) { toast(e.message); }
  }

  // ------------------------------------------------------------------ session + install
  function signOut(message) {
    if (state.upload) A.deleteUpload(state.upload.session_id).catch(() => {});
    state.upload = null; A.Session.clear(); location.hash = ""; $("results").innerHTML = "";
    if (window.google && window.google.accounts) window.google.accounts.id.disableAutoSelect();
    showLogin(message);
  }

  function setupInstall() {
    window.addEventListener("beforeinstallprompt", (e) => { e.preventDefault(); state.installEvent = e; $("install-btn").hidden = isStandalone(); });
    window.addEventListener("appinstalled", () => { state.installEvent = null; $("install-btn").hidden = true; toast("CiteWell was installed."); });
    $("install-btn").addEventListener("click", async () => {
      if (state.installEvent) { state.installEvent.prompt(); await state.installEvent.userChoice; state.installEvent = null; $("install-btn").hidden = true; }
      else if (isIOS()) toast("On iPhone: tap Share, then Add to Home Screen.");
    });
  }

  // ------------------------------------------------------------------ wiring
  function wire() {
    $("admin-form").addEventListener("submit", async (e) => {
      e.preventDefault(); setError($("login-error"), "");
      const btn = $("admin-submit"); btn.disabled = true;
      try { finishLogin(await A.login($("admin-email").value, $("admin-password").value)); $("admin-password").value = ""; }
      catch (err) { setError($("login-error"), err.message); }
      finally { btn.disabled = false; }
    });
    $("guest-btn").addEventListener("click", async () => {
      setError($("login-error"), "");
      try { finishLogin(await A.guest()); } catch (err) { setError($("login-error"), err.message); }
    });
    $("logout-btn").addEventListener("click", () => signOut());
    $("admin-logout").addEventListener("click", () => signOut());
    $("admin-link").addEventListener("click", () => { location.hash = "#/admin"; });
    $("admin-back").addEventListener("click", () => { location.hash = ""; });
    window.addEventListener("hashchange", () => { if (A.Session.token) route(); });
    window.addEventListener("citewell:signed-out", () => showLogin("Your session ended. Please sign in again."));
    $("tab-sample").addEventListener("click", () => setMode("sample"));
    $("tab-upload").addEventListener("click", () => setMode("upload"));
    $("file-input").addEventListener("change", (e) => handleFiles(e.target.files));
    const drop = $("drop");
    ["dragenter", "dragover"].forEach((n) => drop.addEventListener(n, (e) => { e.preventDefault(); drop.classList.add("over"); }));
    ["dragleave", "drop"].forEach((n) => drop.addEventListener(n, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
    drop.addEventListener("drop", (e) => handleFiles(e.dataTransfer.files));
    $("ask-btn").addEventListener("click", ask);
    $("question").addEventListener("input", autosize);
    $("question").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(); } });
    $("results").addEventListener("click", onResultsClick);
    $("csv-btn").addEventListener("click", downloadCsv);
    $("settings-btn").addEventListener("click", () => { $("groq-key").value = A.Session.groqKey; $("settings").showModal(); });
    $("groq-save").addEventListener("click", () => { A.Session.setGroqKey($("groq-key").value.trim()); toast(A.Session.groqKey ? "Your key is set for this tab." : "Key removed."); });
    $("groq-clear").addEventListener("click", () => { A.Session.setGroqKey(""); $("groq-key").value = ""; toast("Key removed."); });
    setupInstall();
  }

  async function boot() {
    if ("serviceWorker" in navigator && location.protocol !== "file:") navigator.serviceWorker.register("sw.js").catch(() => {});
    wire();
    show("view-login");
    $("login-error").textContent = ""; 
    try {
      state.config = await loadConfig(() => setError($("login-error"), "Waking the server up. This can take up to a minute on the first visit…"));
      setError($("login-error"), "");
    } catch (e) { setError($("login-error"), e.message); state.config = { allow_guest: false }; return showLogin(e.message); }
    route();
  }

  document.addEventListener("DOMContentLoaded", boot);
})();
