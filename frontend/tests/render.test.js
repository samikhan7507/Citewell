// Run with: node --test tests/
const test = require("node:test");
const assert = require("node:assert/strict");
const R = require("../js/render.js");

test("escapeHtml neutralises markup and quotes", () => {
  assert.equal(R.escapeHtml('<img src=x onerror="a()">'), "&lt;img src=x onerror=&quot;a()&quot;&gt;");
  assert.equal(R.escapeHtml(null), "");
});

test("extractCited finds single, grouped and ampersand forms", () => {
  assert.deepEqual(R.extractCited("Rent (Source 1). Fee (Source 3)."), [1, 3]);
  assert.deepEqual(R.extractCited("See Sources 1 and 2, Source 4"), [1, 2, 4]);
  assert.deepEqual(R.extractCited("Source 2 & 3"), [2, 3]);
  assert.deepEqual(R.extractCited("nothing cited"), []);
});

test("formatAnswer turns citations into marks and never emits raw HTML", () => {
  const html = R.formatAnswer('Rent is $2,400 (Source 1) <script>alert(1)</script> & more (Sources 2 and 3).');
  assert.ok(html.includes('<sup class="ref" data-ref="1">1</sup>'));
  assert.ok(html.includes('data-ref="2"') && html.includes('data-ref="3"'));
  assert.ok(!html.includes("<script>"));
  assert.ok(html.includes("&lt;script&gt;"));
  assert.ok(!html.includes("(Source"));
});

test("friendlyDocName", () => {
  assert.equal(R.friendlyDocName("sample_lease_agreement.pdf"), "Sample lease agreement");
  assert.equal(R.friendlyDocName("sample_10k_excerpt.pdf"), "Sample 10-K excerpt");
  assert.equal(R.friendlyDocName(""), "");
});

test("evidenceHtml marks cited sources, escapes text, and handles empty input", () => {
  assert.equal(R.evidenceHtml([]), "");
  const html = R.evidenceHtml([
    { n: 1, label: "Source 1: a.pdf, Clause 3", text: "<b>x</b>", cited: true },
    { n: 2, label: "Source 2: b.pdf", text: "y", cited: false },
  ]);
  assert.ok(html.includes("1 cited, 2 retrieved"));
  assert.ok(html.includes("used in answer") && html.includes("also retrieved"));
  assert.ok(html.includes("&lt;b&gt;x&lt;/b&gt;") && !html.includes("<b>x</b>"));
  assert.ok(!html.includes("Source 1: a.pdf"), "the redundant 'Source N:' prefix is removed from the label");
});

test("tidyExcerpt truncates on a word boundary", () => {
  const out = R.tidyExcerpt("word ".repeat(100), 50);
  assert.ok(out.length <= 54 && out.endsWith("…"));
});

test("formatAnswer turns **bold** into <strong> without allowing raw HTML", () => {
  const html = R.formatAnswer("Rent is **$2,400.00**, due **on the 1st** (Source 1). **<b>x</b>**");
  assert.ok(html.includes("<strong>$2,400.00</strong>") && html.includes("<strong>on the 1st</strong>"));
  assert.ok(!html.includes("**") && !html.includes("<b>"));
  assert.ok(html.includes("<strong>&lt;b&gt;x&lt;/b&gt;</strong>"));
});

test("tidyExcerpt joins PDF line wraps but keeps paragraphs and tables", () => {
  assert.equal(R.tidyExcerpt("A late fee\nof $75.00 applies.\n\nNext paragraph", 500), "A late fee of $75.00 applies.\n\nNext paragraph");
  const table = "| a | b |\n|---|---|\n| 1 | 2 |";
  assert.equal(R.tidyExcerpt(table, 500), table);
});

test("evidenceHtml adds an escaped link to the source document only when asked", () => {
  const ev = [{ n: 1, label: "Source 1: a.pdf, page 2", text: "x", cited: true, source: "a b.pdf", page: 2 }];
  assert.ok(!R.evidenceHtml(ev).includes("src-open"));
  const html = R.evidenceHtml(ev, (e) => "https://api.test/api/samples/" + encodeURIComponent(e.source) + "#page=" + e.page + '"><x');
  assert.ok(html.includes('class="src-open"') && html.includes("a%20b.pdf#page=2"));
  assert.ok(html.includes("Open page 2") && !html.includes('"><x'), "the link target is HTML-escaped");
});
