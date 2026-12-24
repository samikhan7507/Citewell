# Architecture and design decisions

## Two deployable units

```
 Browser / phone (installable PWA)                 Render, Fly, any container host
┌───────────────────────────────┐   HTTPS + JSON   ┌────────────────────────────────────────────┐
│ frontend/  (static files)     │ ───────────────► │ backend/  (FastAPI, one container)         │
│  login, ask, upload, admin    │  Bearer token    │  app/       auth, quotas, routes, sessions │
│  no framework, no build step  │ ◄─────────────── │  citewell/  the RAG pipeline (pure Python) │
└───────────────────────────────┘                  │  SQLite: users, feedback, usage            │
        any static host / CDN                      └───────────────┬────────────────────────────┘
                                                                   │ HTTPS
                                                          Groq (language model)
```

The website is plain static files, so it is served from a CDN and loads instantly. Only the API needs a server. They are
separate folders with separate deploys, and they meet only through the JSON API documented at `/docs` on the backend.

## Layers (backend)

| Layer | Package | Responsibility |
|---|---|---|
| HTTP | `app.main` | Routes, auth dependencies, CORS, request logging. No retrieval logic. |
| Web services | `app.security`, `app.users`, `app.google`, `app.limits`, `app.sessions`, `app.engine` | Password hashing and tokens, accounts, Google verification, rate limits and quotas, in-memory upload sessions, model loading. |
| Services | `citewell.services` | Upload validation and indexing, sample-index lifecycle. |
| Core pipeline | `citewell.pipeline` and the stage packages | Ingest, chunk, embed, index, retrieve (dense, keyword, hybrid), generate. |
| Storage | `citewell.vectorstore`, `citewell.storage` | FAISS index (JSON + binary) and the SQLite feedback database. |
| Evaluation | `citewell.evaluation` | Metrics, faithfulness judge, abstention check, bootstrap statistics, runner, labelled test sets. |

Dependencies point one way: `app` -> `citewell.services` -> pipeline stages -> `config`. `citewell` never imports `app`, so
the pipeline is testable and reusable (the CLI scripts use it directly).

## Request flow

1. The browser sends the question with its token. The API checks the token, the question length, and the daily quota
   (guests by IP address, accounts by email).
2. The retriever embeds the question and ranks passages (dense by default; keyword and hybrid are switchable and measured
   by `scripts/run_ablation.py`). Uploads get a relevance floor.
3. The generator builds a labelled context, calls Groq with retry and backoff, and returns the answer and source labels.
4. The API parses which `(Source N)` labels the answer cites and returns answer, evidence (cited or merely retrieved),
   timings and remaining quota.
5. The page turns the citations into numbered marks and shows the passages. A rating refers to a server-side record of
   the answer, so the browser cannot rate or edit text it did not receive.

## Auth and abuse protection

* **Google sign-in** (any visitor): the browser gets a credential from Google's button and posts it. The server verifies it
  with Google, checks it was issued for this app's client id and that the email is verified, then issues its own token.
* **Admin**: one account from `ADMIN_EMAIL` + `ADMIN_PASSWORD`. Only a scrypt hash is stored; the environment is the source
  of truth and is re-applied on every start. Signing in with Google as that email also gives admin rights.
* **Guests** can use the sample documents only. Uploads need Google sign-in because reading documents costs CPU and memory.
* **Tokens** are HS256 JWTs with an expiry, sent in the `Authorization` header (no cookies, so no CSRF surface).
* **Limits**: failed-password lockout per IP and email; guest-token issuance per IP; daily question quotas persisted in
  SQLite so a restart does not reset them; bounded concurrent model work.
* **Privacy**: uploads live only in memory, expire after 30 idle minutes, and are readable only by the account that made
  them. Feedback on an upload stores the rating and settings, never the question, answer or sources.

## Key decisions

**Clause-aware chunking.** Legal clauses are self-contained units. Fixed-size splitting cuts them mid-sentence and produces chunks that are useless or misleading alone. Numbered headers are detected with a conservative regex; long clauses fall back to recursive splitting, and pages with no clauses fall back entirely.

**Tables as markdown chunks with captions.** `pdfplumber` detects real grid structure; each table becomes one markdown chunk, prefixed with a caption listing its line items (embedding models match prose far better than pipe-delimited grids) and any detected heading.

**Table pages are excluded from prose chunking.** `pypdf` flattens a table into a jumbled cell-by-cell dump; indexing it next to the clean table chunk would put a garbled duplicate in competition with the correct one.

**Exact search.** Embeddings are L2-normalised, so inner product is cosine similarity and `IndexFlatIP` is exact. At this corpus size approximate search would add risk for no gain.

**Strict grounding prompt.** The model must answer only from the supplied passages, cite each fact as `(Source N)`, say so when the answer is missing, never invent a unit, and treat document text as data. Citation labels are built into the context before the model sees it, which is far more reliable than inferring provenance afterwards.

**Separate `top_k` for uploads.** `TOP_K=2` was chosen on a 24-chunk corpus; an arbitrary long upload needs more passages, so uploads default to 4 with a light relevance floor.

**JSON, not pickle.** Loading a pickle executes code. The index stores chunks as JSON, writes files atomically, records the embedding model in a manifest, and cross-checks vector and chunk counts on load. A mismatch or an old pickle index triggers a rebuild rather than trust.

**Failures are first-class.** Loaders raise `DocumentLoadError`, uploads raise `UploadError`, generation raises `GenerationError`, each with a message written for the person using the app. Rate limits are retried using the wait time Groq suggests.

**Hybrid retrieval is opt-in.** Embeddings blur exact tokens, and contracts are full of them ("$2,400.00", "Clause 9").
`bm25` ranks by exact terms and `hybrid` fuses both rankings with reciprocal rank fusion. The default stays `dense`
until `run_ablation.py` shows, with confidence intervals, that hybrid helps on your documents. Every mode returns cosine
similarity as the score, so the relevance floor means the same thing everywhere.

**ONNX embeddings in production, PyTorch for research.** The container uses `fastembed` (same MiniLM model, no PyTorch)
so it fits a small instance. Locally, `requirements-full.txt` adds sentence-transformers for the embedding comparison.
`EMBEDDING_BACKEND=auto` picks whichever is installed.

**One worker process.** The embedding model and upload sessions live in the process's memory. Scale up (more CPU/RAM),
or move sessions to Redis and embeddings to a service, before adding workers.

## Known limits

* Scanned PDFs need OCR, which is not included.
* The SQLite file is lost on free hosts that restart (see the README for keeping it).
* Free tiers sleep when idle: the first request can take up to a minute while the model loads. The page says so and retries.
* Uploads are capped (3 files, 15 MB each by default) to protect a small instance.
