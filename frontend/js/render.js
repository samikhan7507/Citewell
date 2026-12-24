// Pure helpers that turn model output and API data into safe HTML.
// No DOM access, so they can be unit tested in Node (see tests/render.test.js).
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.Render = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  function escapeHtml(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }

  // "Source 2", "Sources 1 and 3", "Source 1, 2" (numbers are 1-2 digits). Works on escaped text too.
  const CITATION = "Sources?\\s+(\\d{1,2}(?:\\s*(?:,|and|&amp;|&)\\s*(?:Source\\s+)?\\d{1,2})*)";
  const CITE_RE = new RegExp(CITATION, "g");
  const PAREN_CITE_RE = new RegExp("[ \\t]*\\(\\s*" + CITATION + "\\s*\\)", "g");

  function numbersIn(text) { return (text.match(/\d{1,2}/g) || []).map(Number); }

  function extractCited(answer) {
    const found = new Set();
    for (const m of String(answer || "").matchAll(CITE_RE)) numbersIn(m[1]).forEach((n) => found.add(n));
    return Array.from(found).sort((a, b) => a - b);
  }

  // Escape first (model output can echo document text), then turn "(Source 2)" into numbered marks.
  function formatAnswer(answer) {
    const marks = (_, group) => numbersIn(group).map((n) => '<sup class="ref" data-ref="' + n + '">' + n + "</sup>").join("");
    return escapeHtml(answer).replace(PAREN_CITE_RE, marks).replace(CITE_RE, marks);
  }

  function friendlyDocName(filename) {
    const stem = String(filename || "").replace(/\.[A-Za-z0-9]+$/, "");
    const words = stem.replace(/[_\-]+/g, " ").trim().replace(/\b10k\b/gi, "10-K");
    return words ? words.charAt(0).toUpperCase() + words.slice(1) : String(filename || "");
  }

  function tidyExcerpt(text, max) {
    const clean = String(text || "").replace(/\n{3,}/g, "\n\n").trim();
    if (!max || clean.length <= max) return clean;
    return clean.slice(0, max).replace(/\s+\S*$/, "") + " …";
  }

  function evidenceHtml(evidence) {
    if (!evidence || !evidence.length) return "";
    const cited = evidence.filter((e) => e.cited).length;
    const title = cited ? "Sources: " + cited + " cited, " + evidence.length + " retrieved" : "Sources: " + evidence.length + " retrieved";
    const items = evidence.map((e) =>
      '<details class="src-item' + (e.cited ? " used" : "") + '" data-n="' + e.n + '"' + (e.cited ? " open" : "") + ">" +
      '<summary><span class="src-num">' + e.n + "</span><span>" + escapeHtml(e.label.replace(/^Source \d+:\s*/, "")) + "</span>" +
      '<span class="src-tag">' + (e.cited ? "used in answer" : "also retrieved") + "</span></summary>" +
      '<div class="src-text">' + escapeHtml(tidyExcerpt(e.text, 1400)) + "</div></details>"
    ).join("");
    return '<div class="sources-title">' + escapeHtml(title) + "</div>" + items;
  }

  function formatDate(iso) {
    if (!iso) return "";
    const d = new Date(iso);
    return isNaN(d) ? "" : d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
  }

  return { escapeHtml, extractCited, formatAnswer, friendlyDocName, tidyExcerpt, evidenceHtml, formatDate };
});
