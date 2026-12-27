// CiteWell front end: sign-in, sidebar navigation, asking, uploads, admin. No framework, no build step.
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const R = window.Render, A = window.Api;
  const state = { config: null, user: null, canUpload: false, route: "sample", upload: null, ready: false, busy: false, installEvent: null, pollTimer: null };

  const DOC_INFO = {
    "sample_lease_agreement.pdf": "Rent, term, pets, repairs and termination.",
    "sample_loan_agreement.pdf": "Principal, interest rate, payments and default.",
    "sample_10k_excerpt.pdf": "Sample Corp. results for fiscal 2024.",
    "sample_financial_statements.pdf": "Beacon Industries income statement and balance sheet.",
  };

  // ------------------------------------------------------------------ helpers
  function show(view) { ["view-login", "view-app"].forEach((v) => { $(v).hidden = v !== view; }); }
  function setAlert(el, message) { el.textContent = message || ""; el.hidden = !message; }
  let toastTimer;
  function toast(message) {
    const t = $("toast"); t.textContent = message; t.hidden = false;
    clearTimeout(toastTimer); toastTimer = setTimeout(() => { t.hidden = true; }, 4000);
  }
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const isIOS = () => /iphone|ipad|ipod/i.test(navigator.userAgent) && !window.MSStream;
    const isStandalone = () => window.matchMedia("(display-mode: standalone)").matches || navigator.standalone === true;
  const docUrl = (name) => A.base + "/api/samples/" + encodeURIComponent(name);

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

  // ------------------------------------------------------------------ sign in
  function initGoogleButton() {
    const slot = $("google-slot"), missing = $("google-missing");
    const cid = state.config && state.config.google_client_id;
    slot.innerHTML = "";
    if (!cid) { slot.hidden = true; missing.hidden = false; return; }
    slot.hidden = false; missing.hidden = true;
    let tries = 0;
    const draw = () => {
      if (window.google && window.google.accounts && window.google.accounts.id) {
        window.google.accounts.id.initialize({ client_id: cid, callback: onGoogleCredential, auto_select: false, ux_mode: "popup" });
        const width = Math.min(356, Math.max(220, slot.clientWidth || 320));
        window.google.accounts.id.renderButton(slot, { theme: "outline", size: "large", shape: "pill", text: "continue_with", logo_alignment: "left", width });
      } else if (tries++ < 40) setTimeout(draw, 250);
      else { slot.hidden = true; missing.textContent = "Google sign-in could not load. Check your connection or use the options below."; missing.hidden = false; }
    };
    draw();
  }

  async function onGoogleCredential(response) {
    setAlert($("login-error"), "");
    try { finishLogin(await A.google(response.credential)); }
    catch (e) { setAlert($("login-error"), e.message); }
  }

  function finishLogin(result) { A.Session.save(result.token, result.user); state.upload = null; route(); }

  function showLogin(notice) {
    show("view-login");
    setAlert($("login-error"), notice || "");
    const cfg = state.config || {};
    $("guest-btn").hidden = !cfg.allow_guest;
    $("admin-form").hidden = !cfg.admin_login;
    $("login-divider").hidden = !cfg.admin_login;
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
    showApp(user, me);
  }

  function currentRoute() { const h = location.hash; return h === "#/admin" ? "admin" : h === "#/mine" ? "mine" : "sample"; }

  function showApp(user, me) {
    state.user = user;
    state.canUpload = me ? me.can_upload : user.role !== "guest";
    show("view-app");
    const label = user.role === "guest" ? "Guest" : (user.name || user.email || "User");
    $("who-name").textContent = label;
    $("who-role").textContent = user.role === "admin" ? "Administrator" : user.role === "guest" ? "Guest session" : "Signed in with Google";
    $("avatar").textContent = (label.trim().charAt(0) || "?").toUpperCase();
    $("nav-admin").hidden = user.role !== "admin";
    $("api-docs-link").href = A.base + "/docs";
    $("version").textContent = state.config && state.config.version ? "v" + state.config.version : "";
    $("question").maxLength = (state.config && state.config.max_question_chars) || 1000;
    renderSampleDocs();
    renderQuota(me ? me.questions_remaining : null);
    updateInstall();
    pollReady();
    applyRoute();
  }

  function applyRoute() {
    if (!state.user) return;
    let r = currentRoute();
    if (r === "admin" && state.user.role !== "admin") { location.hash = "#/"; return; }
    state.route = r;
    [["sample", "nav-sample"], ["mine", "nav-mine"], ["admin", "nav-admin"]].forEach(([name, id]) => {
      const el = $(id); el.classList.toggle("active", name === r);
      if (name === r) el.setAttribute("aria-current", "page"); else el.removeAttribute("aria-current");
    });
    closeMenu(); window.scrollTo(0, 0);
    if (r === "admin") { $("panel-ask").hidden = true; $("panel-admin").hidden = false; loadAdmin(); }
    else { $("panel-admin").hidden = true; $("panel-ask").hidden = false; renderAsk(); }
  }

  // ------------------------------------------------------------------ ask panel
  function renderQuota(remaining) {
    $("quota").textContent = remaining == null ? "" : remaining + " free question" + (remaining === 1 ? "" : "s") + " left today";
  }

  function renderSampleDocs() {
    const names = (state.config && state.config.sample_documents) || [];
    $("docs-card").innerHTML = names.map((name) =>
      '<div class="doc"><div class="doc-ico"><svg class="ico"><use href="#i-pdf"/></svg></div><div class="doc-body">' +
      '<div class="doc-title">' + R.escapeHtml(R.friendlyDocName(name)) + "</div>" +
      '<div class="doc-desc">' + R.escapeHtml(DOC_INFO[name] || "Sample document.") + "</div>" +
      '<a class="doc-open" href="' + R.escapeHtml(docUrl(name)) + '" target="_blank" rel="noopener">Open document<svg class="ico"><use href="#i-external"/></svg></a>' +
      "</div></div>").join("");
  }

  function renderExamples() {
    const box = $("examples"); box.innerHTML = "";
    if (state.route !== "sample" || $("results").children.length) return;
    ((state.config && state.config.example_questions) || []).forEach((q) => {
      const b = document.createElement("button");
      b.type = "button"; b.className = "chip"; b.textContent = q;
      b.addEventListener("click", () => { $("question").value = q; autosize(); ask(); });
      box.appendChild(b);
    });
  }

  function renderAsk() {
    const sample = state.route === "sample";
    $("ask-title").textContent = sample ? "Sample documents" : "My documents";
    $("docs-card").hidden = !sample;
    $("upload-card").hidden = sample;
    $("upload-guest").hidden = !(!sample && !state.canUpload);
    $("drop").hidden = !state.canUpload;
    $("question").placeholder = sample ? "Ask a question about the sample documents" : "Ask a question about your documents";
    if (sample) $("ask-sub").textContent = "Read any of these, or ask a question below. Every answer shows the passage it came from.";
    else if (state.upload) $("ask-sub").textContent = "Searching " + state.upload.files.length + " file" + (state.upload.files.length === 1 ? "" : "s") + " (" + state.upload.num_chunks + " passages, " + state.upload.num_tables + " tables). Files stay in memory and are never saved.";
    else $("ask-sub").textContent = "Add PDF or Word files, then ask about them. Files stay in memory and are never saved.";
    $("results").innerHTML = "";
    renderExamples();
  }

  async function handleFiles(fileList) {
    const cfg = state.config || {}, files = Array.from(fileList || []);
    setAlert($("upload-error"), "");
    if (!files.length) return;
    if (files.length > (cfg.max_upload_files || 5)) return setAlert($("upload-error"), "Upload at most " + cfg.max_upload_files + " files at a time.");
    const tooBig = files.find((f) => f.size > (cfg.max_upload_mb || 50) * 1024 * 1024);
    if (tooBig) return setAlert($("upload-error"), tooBig.name + " is larger than " + cfg.max_upload_mb + " MB.");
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
      renderAsk(); // refreshes the summary line (the file list sits outside what it clears)
    } catch (e) { state.upload = null; setAlert($("upload-error"), e.message); }
    finally { $("upload-hint").textContent = "or drop them here"; $("drop").style.opacity = ""; $("file-input").value = ""; }
  }

  // ------------------------------------------------------------------ asking
  function autosize() { const t = $("question"); t.style.height = "auto"; t.style.height = Math.min(t.scrollHeight, 180) + "px"; }

  async function ask() {
    const input = $("question"), question = input.value.trim();
    if (!question || state.busy) return;
    if (!state.ready) return toast("The server is still warming up. Try again in a few seconds.");
    const mode = state.route === "mine" ? "upload" : "sample";
    if (mode === "upload" && !state.upload) return toast("Add your documents first.");
    state.busy = true; $("ask-btn").disabled = true;
    $("examples").innerHTML = "";

    const box = document.createElement("div");
    box.className = "exchange card";
    box.innerHTML = '<div class="q-bubble"></div><div class="skeleton"></div><div class="skeleton" style="width:80%"></div><div class="skeleton" style="width:60%"></div>';
    box.querySelector(".q-bubble").textContent = question;
    $("results").prepend(box);
    box.scrollIntoView({ behavior: "smooth", block: "start" });
    input.value = ""; autosize();

    try {
      const r = await A.ask({ question, mode, session_id: mode === "upload" ? state.upload.session_id : null });
      const link = mode === "sample" ? (e) => (e.source ? docUrl(e.source) + "#page=" + (e.page || 1) : "") : null;
      box.innerHTML = '<div class="q-bubble"></div><div class="answer">' + R.formatAnswer(r.answer) + "</div>" + R.evidenceHtml(r.evidence, link) +
        '<div class="rate" data-answer="' + R.escapeHtml(r.answer_id) + '"><span>Was this helpful?</span>' +
        '<button class="btn secondary small" data-rate="up" type="button">Helpful</button><button class="btn secondary small" data-rate="down" type="button">Not helpful</button></div>' +
        '<div class="meta">' + R.escapeHtml((r.model || "") + (r.timings_ms ? " · " + (r.timings_ms.total / 1000).toFixed(1) + " s" : "")) + "</div>";
      box.querySelector(".q-bubble").textContent = question;
      renderQuota(r.questions_remaining);
    } catch (e) {
      if (e.status === 404 && mode === "upload") { state.upload = null; renderAsk(); }
      box.innerHTML = '<div class="q-bubble"></div><div class="alert" role="alert" style="margin:0"></div>';
      box.querySelector(".q-bubble").textContent = question;
      box.querySelector(".alert").textContent = e.message;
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
  async function loadAdmin() {
    setAlert($("admin-error"), "");
    try {
      const [stats, fb, users] = await Promise.all([A.adminStats(), A.adminFeedback(), A.adminUsers()]);
      const cards = [
        ["Users", stats.users], ["Questions today", stats.questions_today], ["Helpful", stats.feedback.up], ["Not helpful", stats.feedback.down],
        ["Indexed passages", stats.indexed_chunks], ["Active uploads", stats.active_upload_sessions], ["Server", stats.engine_state],
      ];
      $("admin-stats").innerHTML = cards.map((c) => '<div class="stat"><b>' + R.escapeHtml(c[1]) + "</b><span>" + R.escapeHtml(c[0]) + "</span></div>").join("") +
        '<div class="stat wide"><span>Models: ' + R.escapeHtml(stats.llm_model) + " · " + R.escapeHtml(stats.embedding_model) + " · v" + R.escapeHtml(stats.version) + "</span></div>";
      $("fb-rows").innerHTML = fb.feedback.map((r) => "<tr><td>" + R.escapeHtml(R.formatDate(r.timestamp)) + '</td><td><span class="pill ' + R.escapeHtml(r.rating) + '">' + R.escapeHtml(r.rating) +
        "</span></td><td>" + R.escapeHtml(r.mode) + "</td><td>" + R.escapeHtml(r.user_email || "guest") + '</td><td class="wrap">' + R.escapeHtml(r.question) + '</td><td class="wrap">' + R.escapeHtml(R.tidyExcerpt(String(r.answer || "").replace(/\*\*/g, ""), 240)) + "</td></tr>").join("") || '<tr><td colspan="6">No feedback yet.</td></tr>';
      $("user-rows").innerHTML = users.users.map((u) => "<tr><td>" + R.escapeHtml(u.email) + "</td><td>" + R.escapeHtml(u.name) + '</td><td><span class="pill">' + R.escapeHtml(u.role) + "</span></td><td>" +
        R.escapeHtml(u.provider) + "</td><td>" + R.escapeHtml(R.formatDate(u.created_at)) + "</td><td>" + R.escapeHtml(R.formatDate(u.last_login)) + "</td></tr>").join("");
    } catch (e) { setAlert($("admin-error"), e.message); }
  }

  async function downloadCsv() {
    try {
      const res = await A.adminCsv(), blob = await res.blob(), url = URL.createObjectURL(blob);
      const a = document.createElement("a"); a.href = url; a.download = "citewell-feedback.csv"; document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (e) { toast(e.message); }
  }

  // ------------------------------------------------------------------ session, menu, install
  function signOut(message) {
    if (state.upload) A.deleteUpload(state.upload.session_id).catch(() => {});
    state.upload = null; state.user = null; A.Session.clear(); location.hash = ""; $("results").innerHTML = "";
    clearInterval(state.pollTimer);
    if (window.google && window.google.accounts) window.google.accounts.id.disableAutoSelect();
    showLogin(message);
  }

  function openMenu() { $("view-app").classList.add("menu-open"); $("scrim").hidden = false; }
  function closeMenu() { $("view-app").classList.remove("menu-open"); $("scrim").hidden = true; }

  // ONE install option, shown wherever the app can be installed: laptops (Chrome, Edge), Android, and iPhone/iPad
  // (where it explains Add to Home Screen). It sits in the sidebar, and on the sign-in page before you log in.
  function updateInstall() {
    const canInstall = !isStandalone() && (!!state.installEvent || isIOS());
    $("install-btn").hidden = !canInstall;
    $("install-login").hidden = !canInstall;
  }

  async function runInstall() {
    closeMenu();
    if (state.installEvent) {
      const event = state.installEvent;
      event.prompt();
      try { await event.userChoice; } catch (e) { /* dismissed */ }
      state.installEvent = null; updateInstall();
    } else if (isIOS()) toast("Tap the Share button, then Add to Home Screen.");
  }

  function setupInstall() {
    window.addEventListener("beforeinstallprompt", (e) => { e.preventDefault(); state.installEvent = e; updateInstall(); });
    window.addEventListener("appinstalled", () => { state.installEvent = null; updateInstall(); toast("CiteWell was installed."); });
    $("install-btn").addEventListener("click", runInstall);
    $("install-login").addEventListener("click", runInstall);
    updateInstall();
  }

  // ------------------------------------------------------------------ wiring
  function wire() {
    $("admin-form").addEventListener("submit", async (e) => {
      e.preventDefault(); setAlert($("login-error"), "");
      const btn = $("admin-submit"); btn.disabled = true;
      try { finishLogin(await A.login($("admin-email").value, $("admin-password").value)); $("admin-password").value = ""; }
      catch (err) { setAlert($("login-error"), err.message); }
      finally { btn.disabled = false; }
    });
    $("guest-btn").addEventListener("click", async () => {
      setAlert($("login-error"), "");
      try { finishLogin(await A.guest()); } catch (err) { setAlert($("login-error"), err.message); }
    });
    $("logout-btn").addEventListener("click", () => signOut());
    $("menu-btn").addEventListener("click", openMenu);
    $("scrim").addEventListener("click", closeMenu);
    window.addEventListener("hashchange", () => { if (state.user) applyRoute(); else if (A.Session.token) route(); });
    window.addEventListener("citewell:signed-out", () => { state.user = null; showLogin("Your session ended. Please sign in again."); });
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
    $("settings-btn").addEventListener("click", () => { closeMenu(); $("groq-key").value = A.Session.groqKey; $("settings").showModal(); });
    $("groq-save").addEventListener("click", () => { A.Session.setGroqKey($("groq-key").value.trim()); toast(A.Session.groqKey ? "Your key is set for this tab." : "Key removed."); });
    $("groq-clear").addEventListener("click", () => { A.Session.setGroqKey(""); $("groq-key").value = ""; toast("Key removed."); });
    setupInstall();
  }

  async function boot() {
    if ("serviceWorker" in navigator && location.protocol !== "file:") navigator.serviceWorker.register("sw.js").catch(() => {});
    wire();
    show("view-login");
    try {
      state.config = await loadConfig(() => setAlert($("login-error"), "Waking the server up. This can take up to a minute on the first visit…"));
      setAlert($("login-error"), "");
    } catch (e) { state.config = { allow_guest: false }; return showLogin(e.message); }
    route();
  }

  document.addEventListener("DOMContentLoaded", boot);
})();
