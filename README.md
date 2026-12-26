<div align="center">

# CiteWell

### Ask your contracts and financial filings anything.<br>Every answer shows exactly where it came from.

![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![FAISS](https://img.shields.io/badge/search-FAISS%20%2B%20BM25-0467DF)
![Groq](https://img.shields.io/badge/LLM-Groq-F55036)
![PWA](https://img.shields.io/badge/app-installable%20PWA-0D5C63)
![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)

[**Quick start**](#quick-start) · [**Sign-in**](#sign-in-google-admin-guest) · [**Deploy**](#deploy-render) · [**Evaluation**](#evaluation) · [**API**](#api) · [**Author**](#author)

</div>

**Live demo:** _add your website link here after deploying_ · **API docs:** _your API link_`/docs`

## The problem

Generic chatbots answer confidently from memory. For a lease or a loan agreement a confident wrong number is worse
than no answer. CiteWell answers **only from the documents you give it**, numbers every claim `(Source N)`, shows the
passage each number came from, and says plainly when the answer is not in the documents.

## Features

* **Read the documents.** The sample documents are listed in the app and open in one click; every citation links to
  the page it came from.
* **Cited answers.** Numbered marks in the answer link to the exact passages; passages the answer used are highlighted
  and separated from ones that were only retrieved.
* **Built for contracts and filings.** Clause-aware chunking keeps each clause whole; real tables are extracted as
  tables, not scrambled text.
* **Honest refusal.** Strict grounding prompt, plus a measured check that unanswerable questions are declined.
* **Upload your own PDF or Word files.** Read in memory for your session, never saved.
* **Sign in with Google**, a private **admin panel** (feedback, users, CSV export), and rate-limited **guest** access.
* **Fast and separate.** Static website + FastAPI backend, deployable independently. Installable on phone and laptop.
* **Measured, not assumed.** Evaluation with confidence intervals, an unanswerable-question set, and an ablation of
  chunking and retrieval choices.

## How it works

```
 phone / laptop                       backend (one container)
┌──────────────────┐   JSON + token   ┌──────────────────────────────────────────────────────────┐
│ frontend/        │ ───────────────► │ app/  FastAPI: auth, quotas, routes                      │
│ static PWA       │ ◄─────────────── │ citewell/  load -> chunk -> embed -> FAISS / BM25 ->     │
└──────────────────┘                  │            retrieve -> Groq (grounded, cited) -> answer  │
                                      └──────────────────────────────────────────────────────────┘
```
Details and the reasoning behind each choice: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

You need Python 3.11+ and a free [Groq key](https://console.groq.com/keys).

**1. Backend**
```bash
cd backend
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # Windows: copy .env.example .env
# edit .env: set GROQ_API_KEY, JWT_SECRET, ADMIN_EMAIL and ADMIN_PASSWORD
uvicorn app.main:app --reload --port 8000
```
Open <http://localhost:8000/docs> for the interactive API. The first start downloads a ~90 MB search model.

**2. Frontend** (a second terminal)
```bash
cd frontend
python -m http.server 5173
```
Open <http://localhost:5173>. `frontend/config.js` already points at `http://localhost:8000`.

**Or with Docker:** `cp backend/.env.example backend/.env`, edit it, then `docker compose up --build`.

## Sign-in: Google, admin, guest

| Who | How | Can do |
|---|---|---|
| **Anyone** | **Continue with Google** | Ask about the sample documents and **upload their own**. |
| **You (admin)** | The email and password form on the sign-in page (`ADMIN_EMAIL` + `ADMIN_PASSWORD`), or Google with that same email | Everything above, plus the **admin panel**: stats, users, feedback, CSV export. |
| **Guest** | *Continue as guest* | Sample documents only, with a smaller daily limit. |

* **Admin account.** Set `ADMIN_EMAIL` and `ADMIN_PASSWORD` in `backend/.env` (or in Render's environment). The password is
  stored only as a hash and re-applied on every start, so to change it, edit it and restart. Sign in with the email and
  password, then open **Admin** in the left sidebar.
* **Google.** Create a Web OAuth client (steps in [docs/DEPLOY.md](docs/DEPLOY.md#2-google-sign-in-one-time-free)), add your
  website address under *Authorized JavaScript origins*, and put the Client ID in `GOOGLE_CLIENT_ID` on the **backend**
  only. The page fetches it from the API, so there is nothing to edit in the frontend.
* **Limits.** `GUEST_DAILY_QUESTIONS` (per IP), `USER_DAILY_QUESTIONS` (per account). A visitor can paste their own Groq
  key under **Settings** to lift the limit; it stays in that browser tab and is never stored by the server.

## Deploy (Render)

`render.yaml` creates both services from this repo. Follow [docs/DEPLOY.md](docs/DEPLOY.md): push to GitHub, create the
Google client, **New -> Blueprint** on Render, fill in the prompted values, then copy the two URLs across. You get:

* a **website link** to open on any phone or laptop
* an **API link** (with `/docs`) for the backend

## Use it on your phone

Open the website link. There is one install option per device: **laptop (Chrome/Edge)** use the install icon in the
address bar; **Android** use **Install app** in the menu; **iPhone/Safari** Share -> *Add to Home Screen*. It then opens
full screen with its own icon. The sidebar's **Manifest** link downloads the web app manifest
(`frontend/manifest.webmanifest`), the file that makes the site installable. `render.yaml` is the deployment manifest
for Render.

## Evaluation

Everything below is reproducible from this repo. Run it on your machine and paste your own numbers into the table;
none are claimed here until you have measured them.

```bash
cd backend
pip install -r requirements-full.txt                   # optional: PyTorch backend and larger embedding models
python scripts/run_ablation.py                         # retrieval only, no API key needed
python scripts/run_eval.py                             # full run: retrieval + answers + faithfulness (uses Groq)
python scripts/run_embedding_comparison.py             # compare embedding models
```

**What is measured**

| Metric | Meaning |
|---|---|
| MRR, Recall@k | Does the right passage appear in the top k, and how high? Reported with a 95% bootstrap interval. |
| Faithfulness | An LLM judge checks every claim in an answer against the retrieved passages. |
| Answer contains expected figures | A cheap correctness proxy: the expected number or name appears in the answer. |
| Declined unanswerable questions | 13 questions about topics absent from every document: does it say so instead of inventing? |

**Test data:** 24 answerable questions over four sample documents (a lease, a loan, a 10-K excerpt and a set of
financial statements from a second company), plus 13 unanswerable ones. Questions name the company where two documents
report the same metric, so each has one defensible answer.

**Results** _(fill in from your run)_

| Chunking | Retrieval | k | MRR (95% CI) | Recall@k (95% CI) |
|---|---|---|---|---|
| clause-aware | dense | 2 | — | — |
| clause-aware | hybrid | 2 | — | — |
| recursive | dense | 2 | — | — |

**Be honest about what this can show.** The sample corpus is small (24 passages), so retrieval metrics saturate easily
and intervals are wide: a difference smaller than the interval is not evidence. The unanswerable check is a phrase match
and the faithfulness judge is a language model, so spot-check flagged answers in `storage/eval_results/`. The next step
is a larger public set (for example the CUAD contract dataset or FinanceBench).

## API

Interactive documentation is at `/docs` on the backend.

| Method | Path | Who | Purpose |
|---|---|---|---|
| GET | `/health` | public | Liveness and whether the model has finished loading |
| GET | `/api/config` | public | Google client id, limits, example questions |
| POST | `/api/auth/login` · `/google` · `/guest` | public | Get a token |
| GET | `/api/auth/me` | token | Profile and questions left today |
| POST | `/api/uploads` · DELETE `/api/uploads/{id}` | Google/admin | Index or remove your own documents |
| POST | `/api/ask` | token | Ask a question; returns answer, evidence, citations, timings |
| POST | `/api/feedback` | token | Rate an answer |
| GET | `/api/admin/stats` · `/users` · `/feedback` · `/feedback.csv` | admin | Admin panel data |

## Tests

```bash
cd backend && pip install -r requirements-dev.txt
ruff check .
python -m pytest -m "not integration"          # fast: no model download, no network
python -m pytest                               # everything, including the embedding model
cd ../frontend && npm test                     # citation parsing and HTML escaping
```
Over 200 backend tests cover chunking, tables, retrieval (dense, keyword, hybrid), generation and retry, the index
format, evaluation, auth, quotas, privacy and the API endpoints; the frontend has its own unit tests. CI runs lint, tests
and a Docker build on every push.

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
├── docs/                    ARCHITECTURE.md, DEPLOY.md
├── render.yaml              Render blueprint (API + website)
├── docker-compose.yml       run everything locally
└── .github/workflows/ci.yml
```

## Security notes

* Passwords: scrypt, salted, constant-time check; failed-attempt lockout per IP and email.
* Tokens: signed, expiring, sent in a header (no cookies). Google credentials are verified server-side, including the audience.
* Uploads: type, size and page limits; in memory only; isolated per account; expire after 30 idle minutes.
* Model output and document text are HTML-escaped before display. CSV export neutralises spreadsheet formulas.
* The API never logs request bodies or the optional `X-Groq-Key` header.
* Set a long `ADMIN_PASSWORD` and a random `JWT_SECRET` on any public deployment, and never commit `.env`.

## Limitations

Scanned PDFs need OCR (not included). Free hosts sleep when idle and may lose the SQLite file on restart
([how to keep it](docs/DEPLOY.md#things-to-know-about-the-free-plan)). One worker process holds the model and upload
sessions. This is a retrieval-grounded assistant, not legal or financial advice.

## Author

**Sami**

[samikhan57705@gmail.com](mailto:samikhan57705@gmail.com) · [LinkedIn](https://www.linkedin.com/in/samikhan07)

Licensed under the MIT License. See [LICENSE](LICENSE).
