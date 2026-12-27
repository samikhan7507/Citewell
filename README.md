<div align="center">

# CiteWell

### Ask your contracts and financial filings anything.<br>Every answer shows exactly where it came from.

[![Live demo](https://img.shields.io/badge/live%20demo-open%20the%20app-FFC83D?style=flat-square&labelColor=26211C)](https://citewell-lyev.onrender.com)
[![API docs](https://img.shields.io/badge/API-interactive%20docs-FFC83D?style=flat-square&labelColor=26211C)](https://citewell-api.onrender.com/docs)
![Python](https://img.shields.io/badge/python-3.11-FFC83D?style=flat-square&labelColor=26211C)
![FastAPI](https://img.shields.io/badge/backend-FastAPI-FFC83D?style=flat-square&labelColor=26211C)
![RAG](https://img.shields.io/badge/search-FAISS%20%2B%20BM25-FFC83D?style=flat-square&labelColor=26211C)
![PWA](https://img.shields.io/badge/app-installable%20PWA-FFC83D?style=flat-square&labelColor=26211C)
![License](https://img.shields.io/badge/license-MIT-FFC83D?style=flat-square&labelColor=26211C)

**[Open the live app](https://citewell-lyev.onrender.com)** · [Screenshots](#screenshots) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Evaluation](#evaluation) · [API](#api) · [Author](#author)

<img src="docs/screenshots/03-cited-answer.png" alt="CiteWell answering a question about a lease, with the cited passage highlighted" width="920">

</div>

## Try it in 30 seconds

1. Open **<https://citewell-lyev.onrender.com>**. The free server sleeps when idle, so the first visit can take up to a minute; the page says so and retries by itself.
2. Click **Continue as guest** (or sign in with Google to upload your own files).
3. Click a suggested question such as *"What is the monthly rent and when is it due?"*.
4. Click a yellow citation mark, or **Open page 1 of the document**, to see the exact passage the answer came from.

## The problem

A generic chatbot answers confidently from memory. For a lease or a loan agreement, a confident wrong number is worse
than no answer. CiteWell answers **only from the documents you give it**, numbers every claim `(Source N)`, shows the
passage behind each number, and says plainly when the answer is not in the documents.

## Features

* **Cited answers.** Numbered marks in the answer link to the exact passages. Passages the answer used are highlighted and separated from ones that were only retrieved, and each one links to the page of the original document.
* **Read the documents.** The four sample documents (a lease, a loan, a 10-K excerpt and financial statements) are listed in the app and open in one click.
* **Built for contracts and filings.** Clause-aware chunking keeps each clause whole; real tables are extracted as tables instead of scrambled text.
* **Honest refusal.** A strict grounding prompt, plus a measured check that unanswerable questions are declined instead of invented.
* **Bring your own documents.** Upload PDF or Word files. They are read in memory for your session and never saved.
* **Sign in with Google**, a private **admin panel** (usage, users, feedback, CSV export), and rate-limited **guest** access.
* **Fast and separate.** A static website plus a FastAPI backend, deployed independently, usable from a phone or laptop through one link, and installable as an app.
* **Measured, not assumed.** Evaluation with confidence intervals, an unanswerable-question set, and an ablation of chunking and retrieval choices.

## Screenshots

**Sign in.** Google, email and password for the admin, or continue as a guest.

<img src="docs/screenshots/01-sign-in.png" alt="Sign-in page with product information on the left and the sign-in card on the right" width="900">

**Sample documents.** Read any of the four documents, or ask a question about them.

<img src="docs/screenshots/02-sample-documents.png" alt="Sample documents page with four document cards and a question box" width="900">

**A cited answer.** The answer, the passage it came from (highlighted), a link to the page of the original document, and the other passage that was retrieved but not used.

<img src="docs/screenshots/03-cited-answer.png" alt="An answer with the cited passage highlighted and an Open page link" width="900">

**My documents.** Upload your own PDF or Word files, then ask about them.

<img src="docs/screenshots/04-my-documents.png" alt="My documents page with a file drop area" width="900">

**Admin panel.** Usage, models and indexed passages (feedback and user tables sit below).

<img src="docs/screenshots/05-admin.png" alt="Admin panel with usage statistics" width="900">

## Tech stack

| Area | Choice |
|---|---|
| Backend | Python 3.11, FastAPI, Uvicorn, Pydantic, SQLite |
| Retrieval | FAISS (dense vectors), BM25 (keywords), reciprocal rank fusion |
| Embeddings | all-MiniLM-L6-v2 via ONNX (`fastembed`) in production, sentence-transformers locally |
| Language model | Groq (`openai/gpt-oss-120b` by default), with retry and backoff |
| Documents | pdfplumber (tables), pypdf, python-docx, clause-aware chunker |
| Auth | Google Sign-In (verified server-side), scrypt-hashed admin password, signed expiring tokens |
| Frontend | Plain HTML, CSS and JavaScript, no build step; installable PWA with a service worker |
| Ops | Docker (non-root, model baked in), Render blueprint, GitHub Actions CI |
| Tests | pytest (backend), Node's built-in runner (frontend) |

## How it works

```
 phone / laptop                       backend (one container)
┌──────────────────┐   JSON + token   ┌──────────────────────────────────────────────────────────┐
│ frontend/        │ ───────────────► │ app/  FastAPI: auth, quotas, routes                      │
│ static PWA       │ ◄─────────────── │ citewell/  load -> chunk -> embed -> FAISS / BM25 ->     │
└──────────────────┘                  │            retrieve -> Groq (grounded, cited) -> answer  │
                                      └──────────────────────────────────────────────────────────┘
```

1. **Ingest.** PDFs and Word files are read page by page; tables are extracted separately so they stay tables.
2. **Chunk.** Contracts are split by clause (`3. RENT.`), so a clause is never cut in half. Other text uses recursive splitting.
3. **Embed and index.** Each chunk becomes a unit vector stored in FAISS, with a keyword index alongside for exact terms like `$2,400.00`.
4. **Retrieve.** The question is embedded and the best passages are found (dense by default; keyword and hybrid are switchable).
5. **Generate.** The model gets only those passages, labelled `Source 1..N`, and must cite them or decline.
6. **Show.** The API reports which sources the answer cites; the page turns them into numbered marks and highlights the passages.

More detail and the reasoning behind each choice: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

You need Python 3.11+ and a free [Groq key](https://console.groq.com/keys).

**1. Backend**
```bash
git clone https://github.com/samikhan7507/citewell.git && cd citewell/backend
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # Windows: copy .env.example .env
# edit .env: set GROQ_API_KEY, JWT_SECRET, ADMIN_EMAIL and ADMIN_PASSWORD
uvicorn app.main:app --reload --port 8000
```
Open <http://localhost:8000/docs> for the interactive API. The first start downloads a ~90 MB search model.

**2. Frontend** (a second terminal)
```bash
cd citewell/frontend
python -m http.server 5173
```
Open <http://localhost:5173>. `frontend/config.js` already points at `http://localhost:8000`.

**Or with Docker:** `cp backend/.env.example backend/.env`, edit it, then `docker compose up --build`.

## Sign-in: Google, admin, guest

| Who | How | Can do |
|---|---|---|
| **Anyone** | **Continue with Google** | Ask about the sample documents and **upload their own**. |
| **Admin** | The email and password form on the sign-in page (`ADMIN_EMAIL` + `ADMIN_PASSWORD`), or Google with that same email | Everything above, plus the **Admin** page: stats, users, feedback, CSV export. |
| **Guest** | *Continue as guest* | Sample documents only, with a smaller daily limit. |

* **Admin account.** Set `ADMIN_EMAIL` and `ADMIN_PASSWORD` in `backend/.env` (or in Render's environment). The password is stored only as a hash and re-applied on every start, so to change it, edit it and restart.
* **Google.** Create a Web OAuth client ([steps](docs/DEPLOY.md#2-google-sign-in-one-time-free)), add your website address under *Authorized JavaScript origins*, and put the Client ID in `GOOGLE_CLIENT_ID` on the **backend** only. The page fetches it from the API, so there is nothing to edit in the frontend.
* **Limits.** `GUEST_DAILY_QUESTIONS` (per IP) and `USER_DAILY_QUESTIONS` (per account). A visitor can paste their own Groq key under **Settings** to lift the limit; it stays in that browser tab and is never stored by the server.

## Deploy (Render)

`render.yaml` creates both services from this repo. Follow [docs/DEPLOY.md](docs/DEPLOY.md): push to GitHub, create the Google client, **New -> Blueprint** on Render, fill in the prompted values, then copy the two URLs across. The same guide explains [how to update a site that is already live](docs/DEPLOY.md#6-updating-a-site-that-is-already-live).

## Install it as an app

Open the website and click **Install app** (in the sidebar, or on the sign-in page). It works on laptops (Chrome, Edge) and Android, and on iPhone it shows the *Share -> Add to Home Screen* steps. The app then opens full screen with its own icon.

## Evaluation

Everything here is reproducible from this repo.

```bash
cd backend
pip install -r requirements-full.txt                   # optional: PyTorch backend and larger embedding models
python scripts/run_ablation.py                         # retrieval only, no API key needed
python scripts/run_eval.py                             # full run: retrieval + answers + faithfulness (uses Groq)
python scripts/run_embedding_comparison.py             # compare embedding models
```

<!-- Paste your results table from `python scripts/run_ablation.py` here:
| Chunking | Retrieval | k | MRR (95% CI) | Recall@k (95% CI) |
|---|---|---|---|---|
-->

**What is measured**

| Metric | Meaning |
|---|---|
| MRR, Recall@k | Does the right passage appear in the top k, and how high? Reported with a 95% bootstrap interval. |
| Faithfulness | An LLM judge checks every claim in an answer against the retrieved passages. |
| Answer contains expected figures | A cheap correctness proxy: the expected number or name appears in the answer. |
| Declined unanswerable questions | 13 questions about topics absent from every document: does it say so instead of inventing? |

**Test data:** 24 answerable questions over four sample documents (a lease, a loan, a 10-K excerpt and financial statements from a second company), plus 13 unanswerable ones. Questions name the company where two documents report the same metric, so each has one defensible answer.

**Be honest about what this can show.** The sample corpus is small (24 passages), so retrieval metrics saturate easily and intervals are wide: a difference smaller than the interval is not evidence. The unanswerable check is a phrase match and the faithfulness judge is a language model, so spot-check flagged answers in `storage/eval_results/`. The next step is a larger public set (for example the CUAD contract dataset or FinanceBench).

## API

Interactive documentation: <https://citewell-api.onrender.com/docs> (or `/docs` on your own backend).

| Method | Path | Who | Purpose |
|---|---|---|---|
| GET | `/health` | public | Liveness and whether the model has finished loading |
| GET | `/api/config` | public | Google client id, limits, example questions |
| GET | `/api/samples/{name}` | public | Open one of the sample documents |
| POST | `/api/auth/login` · `/google` · `/guest` | public | Get a token |
| GET | `/api/auth/me` | token | Profile and questions left today |
| POST | `/api/uploads` · DELETE `/api/uploads/{id}` | Google/admin | Index or remove your own documents |
| POST | `/api/ask` | token | Ask a question; returns answer, evidence, citations, timings |
| POST | `/api/feedback` | token | Rate an answer |
| GET | `/api/admin/stats` · `/users` · `/feedback` · `/feedback.csv` | admin | Admin page data |

## Tests

```bash
cd backend && pip install -r requirements-dev.txt
ruff check .
python -m pytest -m "not integration"          # fast: no model download, no network
python -m pytest                               # everything, including the embedding model
cd ../frontend && npm test                     # citation parsing and HTML escaping
```
Over 200 backend tests cover chunking, tables, retrieval (dense, keyword, hybrid), generation and retry, the index format, evaluation, auth, quotas, privacy and the API endpoints; the frontend has its own unit tests. CI runs lint, tests and a Docker build on every push.

## Design decisions

* **Clause-aware chunking** instead of fixed-size windows, so a rule and its exceptions stay together. `scripts/run_ablation.py` compares it with plain recursive splitting.
* **Hybrid retrieval is opt-in.** Embeddings blur exact tokens such as `$2,400.00`; BM25 catches them. The default stays dense until the ablation shows a gain with confidence intervals.
* **Abstention is a metric.** A set of unanswerable questions checks that the system declines instead of inventing.
* **Privacy by design.** Uploads live in memory, expire after 30 idle minutes and are isolated per account. Feedback on an upload stores the rating, never the question or answer.
* **ONNX embeddings in production.** The same MiniLM model without PyTorch, so the API fits a 512 MB free instance.
* **Two deployable units.** A static site on a CDN and a single API container, joined only by a documented JSON API.

## Project layout

```
CiteWell/
├── backend/                 deployable API (its own Dockerfile and requirements)
│   ├── app/                 FastAPI: routes, auth, users, quotas, sessions, Google check
│   ├── citewell/            the RAG pipeline: ingestion, chunking, embeddings, vectorstore,
│   │                        retrieval (dense/BM25/hybrid), generation, evaluation, storage
│   ├── scripts/             build_index, cli, run_eval, run_ablation, run_embedding_comparison
│   ├── storage/sample_docs/ four sample PDFs
│   └── tests/
├── frontend/                static website and installable PWA (no build step)
│   ├── index.html  css/  js/  icons/  manifest.webmanifest  sw.js  config.js
│   └── tests/
├── docs/                    ARCHITECTURE.md, DEPLOY.md, screenshots/
├── render.yaml              Render blueprint (API + website)
├── docker-compose.yml       run everything locally
└── .github/workflows/ci.yml
```

## Security notes

* Passwords: scrypt, salted, constant-time check; failed-attempt lockout per IP and email.
* Tokens: signed, expiring, sent in a header (no cookies). Google credentials are verified server-side, including the audience.
* Uploads: type, size and page limits; in memory only; isolated per account.
* Model output and document text are HTML-escaped before display. CSV export neutralises spreadsheet formulas.
* The API never logs request bodies or the optional `X-Groq-Key` header.
* Set a long `ADMIN_PASSWORD` and a random `JWT_SECRET` on any public deployment, and never commit `.env`.

## Limitations and next steps

Scanned PDFs need OCR (not included). Free hosts sleep when idle and may lose the SQLite file on restart ([how to keep it](docs/DEPLOY.md#things-to-know-about-the-free-plan)). One worker process holds the model and the upload sessions. This is a retrieval-grounded assistant, not legal or financial advice.

Next: a cross-encoder reranker, evaluation on a larger public set (CUAD, FinanceBench), OCR for scans, Postgres with pgvector and Redis for sessions, streaming answers, and per-claim citation verification.

## Author

**Sami**

[samikhan57705@gmail.com](mailto:samikhan57705@gmail.com) · [LinkedIn](https://www.linkedin.com/in/samikhan07) · [GitHub](https://github.com/samikhan7507) · [Live demo](https://citewell-lyev.onrender.com)

Licensed under the MIT License. See [LICENSE](LICENSE).
