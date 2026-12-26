"""
CiteWell HTTP API.

    uvicorn app.main:app --host 0.0.0.0 --port 8000

Auth: Google sign-in (any visitor), one admin account (email + password from environment),
and rate-limited guest access to the sample documents. The browser keeps a signed token and
sends it as "Authorization: Bearer ...". No cookies are used.
"""

import csv
import io
import logging
import mimetypes
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import List, Literal, Optional

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from app import __version__, users
from app.engine import Engine
from app.google import GoogleAuthError, verify_google_credential
from app.limits import DailyQuota, SlidingWindowLimiter
from app.security import create_token, decode_token
from app.settings import Settings, load_settings
from citewell import config
from citewell.generation.citations import extract_cited_source_numbers
from citewell.generation.generator import GenerationError
from citewell.ingestion.loaders import SUPPORTED_EXTENSIONS
from citewell.services.demo_index import sample_document_names
from citewell.services.uploads import UploadError, process_uploads
from citewell.storage.feedback import FeedbackEntry, get_all_feedback, get_feedback_summary, log_feedback

logger = logging.getLogger("citewell.api")

EXAMPLE_QUESTIONS = [
    "What is the monthly rent and when is it due?",
    "Can the tenant keep a pet?",
    "What happens if a loan payment is more than 30 days late?",
    "What was net income for fiscal 2024 according to the income statement?",
]

_bearer = HTTPBearer(auto_error=False)


@dataclass
class Principal:
    subject: str  # email for accounts, "guest:<id>" for guests
    name: str
    role: str  # "admin" | "user" | "guest"
    provider: str

    @property
    def is_guest(self) -> bool:
        return self.role == "guest"

    @property
    def email(self) -> str:
        return "" if self.is_guest else self.subject


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=1, max_length=200)


class GoogleLoginRequest(BaseModel):
    credential: str = Field(min_length=10, max_length=4096)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=5000)
    mode: Literal["sample", "upload"] = "sample"
    session_id: Optional[str] = Field(default=None, max_length=64)
    top_k: Optional[int] = Field(default=None, ge=1, le=8)


class FeedbackRequest(BaseModel):
    answer_id: str = Field(min_length=1, max_length=64)
    rating: Literal["up", "down"]


class _Blob:
    """Minimal stand-in for an uploaded file: what process_uploads needs (name, size, getbuffer)."""

    def __init__(self, name: str, data: bytes):
        self.name = name
        self._data = data
        self.size = len(data)

    def getbuffer(self):
        return memoryview(self._data)


def client_ip(request: Request) -> str:
    """The caller's address. Behind a host's proxy (e.g. Render) the first X-Forwarded-For entry."""
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()[:64]
    return request.client.host if request.client else "unknown"


def _csv_safe(value) -> str:
    """Stop spreadsheet formula injection when an admin opens the export in Excel."""
    text = "" if value is None else str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def create_app(settings: Optional[Settings] = None, engine: Optional[Engine] = None) -> FastAPI:
    settings = settings or load_settings()
    engine = engine or Engine(settings)
    quota = DailyQuota()
    login_limiter = SlidingWindowLimiter(settings.login_max_failures, settings.login_window_seconds)
    guest_limiter = SlidingWindowLimiter(settings.guest_tokens_per_hour, 3600)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        config.configure_logging()
        config.ensure_dirs()
        if users.ensure_admin(settings.admin_email, settings.admin_password):
            logger.info("Admin account ready for %s", settings.admin_email)
        else:
            logger.warning("ADMIN_EMAIL / ADMIN_PASSWORD not set: there is no admin account.")
        if not settings.google_client_id:
            logger.warning("GOOGLE_CLIENT_ID not set: Google sign-in is disabled.")
        engine.start_warmup_thread()
        yield

    app = FastAPI(title="CiteWell API", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.frontend_origins,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Groq-Key"],
        allow_credentials=False,
        max_age=600,
    )

    @app.middleware("http")
    async def log_and_harden(request: Request, call_next):
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        # Headers (including X-Groq-Key) and bodies are never logged: only method, path, status, time.
        logger.info("%s %s -> %s in %.0f ms", request.method, request.url.path, response.status_code, (time.perf_counter() - started) * 1000)
        return response

    # ------------------------------------------------------------------ auth plumbing

    def issue(subject: str, role: str, name: str, provider: str) -> dict:
        token = create_token(settings.jwt_secret, subject, role, name, provider, settings.token_ttl_hours * 3600)
        return {
            "token": token,
            "user": {"email": "" if role == "guest" else subject, "name": name, "role": role, "provider": provider},
        }

    def current_user(creds: Optional[HTTPAuthorizationCredentials] = Depends(_bearer)) -> Principal:
        claims = decode_token(settings.jwt_secret, creds.credentials) if creds else None
        if not claims:
            raise HTTPException(status_code=401, detail="Please sign in again.")
        return Principal(claims["sub"], claims.get("name", ""), claims.get("role", "guest"), claims.get("provider", ""))

    def admin_user(user: Principal = Depends(current_user)) -> Principal:
        record = users.get_user(user.subject) if not user.is_guest else None
        if not record or record["role"] != "admin":
            raise HTTPException(status_code=403, detail="Admin access only.")
        return user

    def daily_limit_for(user: Principal) -> int:
        if user.role == "admin":
            return settings.admin_daily_questions
        return settings.guest_daily_questions if user.is_guest else settings.user_daily_questions

    def quota_key(user: Principal, request: Request) -> str:
        # Guests are counted per IP, so requesting a fresh guest token does not reset the allowance.
        return f"ip:{client_ip(request)}" if user.is_guest else user.subject

    # ------------------------------------------------------------------ public

    @app.get("/health")
    def health():
        return {"status": "ok", "ready": engine.ready, "state": engine.state, "version": __version__}

    @app.get("/api/config")
    def public_config():
        return {
            "version": __version__,
            "google_client_id": settings.google_client_id,
            "allow_guest": settings.allow_guest,
            "admin_login": bool(settings.admin_email),
            "max_upload_files": config.MAX_UPLOAD_FILES,
            "max_upload_mb": config.MAX_UPLOAD_MB,
            "max_question_chars": config.MAX_QUESTION_CHARS,
            "accepted_types": list(SUPPORTED_EXTENSIONS),
            "example_questions": EXAMPLE_QUESTIONS,
            "sample_documents": sample_document_names(),
            "guest_daily_questions": settings.guest_daily_questions,
        }

    @app.get("/api/samples/{name}")
    def sample_document(name: str):
        """Open one of the sample documents. Only files that are actually in the sample folder can be requested."""
        if name not in sample_document_names():
            raise HTTPException(status_code=404, detail="That document does not exist.")
        media_type = mimetypes.guess_type(name)[0] or "application/octet-stream"
        return FileResponse(
            config.SAMPLE_DOCS_DIR / name,
            media_type=media_type,
            headers={"Content-Disposition": f'inline; filename="{name}"'},
        )

    # ------------------------------------------------------------------ auth

    @app.post("/api/auth/login")
    def login(body: LoginRequest, request: Request):
        email = users.normalise_email(body.email)
        key = f"{client_ip(request)}|{email}"
        if login_limiter.is_blocked(key):
            raise HTTPException(status_code=429, detail="Too many failed attempts. Please wait a few minutes and try again.")
        user = users.authenticate_password(email, body.password)
        if not user:
            login_limiter.record(key)
            raise HTTPException(status_code=401, detail="Incorrect email or password.")
        login_limiter.reset(key)
        users.record_login(email)
        return issue(user["email"], user["role"], user["name"] or "Admin", "password")

    @app.post("/api/auth/google")
    def google_login(body: GoogleLoginRequest):
        try:
            identity = verify_google_credential(body.credential, settings.google_client_id)
        except GoogleAuthError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        user = users.upsert_google_user(identity.email, identity.name, identity.picture, admin_email=settings.admin_email)
        users.record_login(identity.email)
        return issue(user["email"], user["role"], user["name"], "google")

    @app.post("/api/auth/guest")
    def guest_login(request: Request):
        if not settings.allow_guest:
            raise HTTPException(status_code=403, detail="Guest access is turned off. Please sign in.")
        if not guest_limiter.allow(client_ip(request)):
            raise HTTPException(status_code=429, detail="Too many guest sessions from this network. Please try again later.")
        return issue(f"guest:{uuid.uuid4().hex[:12]}", "guest", "Guest", "guest")

    @app.get("/api/auth/me")
    def me(request: Request, user: Principal = Depends(current_user)):
        limit = daily_limit_for(user)
        return {
            "user": {"email": user.email, "name": user.name, "role": user.role, "provider": user.provider},
            "questions_remaining": quota.remaining(quota_key(user, request), limit),
            "can_upload": not user.is_guest,
        }

    # ------------------------------------------------------------------ documents

    @app.post("/api/uploads")
    def upload_documents(files: List[UploadFile] = File(...), user: Principal = Depends(current_user)):
        if user.is_guest:
            raise HTTPException(status_code=403, detail="Sign in with Google to upload your own documents.")
        if not engine.ready:
            raise HTTPException(status_code=503, detail="The server is still starting up. Try again in a few seconds.")
        limit_bytes = config.MAX_UPLOAD_MB * 1024 * 1024
        blobs = [_Blob(f.filename or "document", f.file.read(limit_bytes + 1)) for f in files[: config.MAX_UPLOAD_FILES + 1]]
        if not engine.jobs.acquire(timeout=60):
            raise HTTPException(status_code=503, detail="The server is busy. Please try again in a moment.")
        try:
            retriever, summary = process_uploads(blobs, engine.embedder)
        except UploadError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception:
            logger.exception("Upload processing failed")
            raise HTTPException(status_code=500, detail="Something went wrong while reading the files.") from None
        finally:
            engine.jobs.release()
        session_id = engine.uploads.add(user.subject, retriever, summary)
        return {
            "session_id": session_id,
            "files": summary.files,
            "num_chunks": summary.num_chunks,
            "num_tables": summary.num_tables,
            "skipped": [{"name": n, "reason": r} for n, r in summary.skipped],
            "expires_minutes": settings.upload_session_ttl_minutes,
        }

    @app.delete("/api/uploads/{session_id}")
    def delete_upload(session_id: str, user: Principal = Depends(current_user)):
        return {"deleted": engine.uploads.delete(user.subject, session_id)}

    # ------------------------------------------------------------------ ask

    @app.post("/api/ask")
    def ask(
        body: AskRequest,
        request: Request,
        user: Principal = Depends(current_user),
        x_groq_key: Optional[str] = Header(default=None),
    ):
        question = body.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="Type a question first.")
        if len(question) > config.MAX_QUESTION_CHARS:
            raise HTTPException(status_code=400, detail=f"Keep questions under {config.MAX_QUESTION_CHARS} characters.")
        if not engine.ready:
            raise HTTPException(status_code=503, detail="The server is still starting up. Try again in a few seconds.")

        if body.mode == "upload":
            if user.is_guest:
                raise HTTPException(status_code=403, detail="Sign in with Google to ask about your own documents.")
            entry = engine.uploads.get(user.subject, body.session_id or "")
            if entry is None:
                raise HTTPException(status_code=404, detail="Your uploaded documents expired. Please upload them again.")
            retriever, default_k, min_score = entry.retriever, config.UPLOAD_TOP_K, config.MIN_RELEVANCE_SCORE
        else:
            retriever, default_k, min_score = engine.demo_retriever, config.TOP_K, None
        top_k = body.top_k or default_k

        own_key = (x_groq_key or "").strip() or None
        key = quota_key(user, request)
        remaining = None
        if not own_key:  # visitors using their own Groq key are not limited
            allowed, remaining = quota.try_consume(key, daily_limit_for(user))
            if not allowed:
                raise HTTPException(
                    status_code=429,
                    detail="You have used today's free questions. "
                    + ("Sign in with Google for more, or " if user.is_guest else "")
                    + "paste your own free Groq key under Settings to continue.",
                )

        try:
            generator = engine.generator(own_key)
            if not engine.jobs.acquire(timeout=60):
                raise HTTPException(status_code=503, detail="The server is busy. Please try again in a moment.")
            try:
                started = time.perf_counter()
                results = retriever.retrieve(question, top_k=top_k, min_score=min_score)
                retrieved_ms = (time.perf_counter() - started) * 1000
                generated = generator.generate(question, results)
                total_ms = (time.perf_counter() - started) * 1000
            finally:
                engine.jobs.release()
        except HTTPException:
            if not own_key:
                quota.refund(key)
            raise
        except (GenerationError, ValueError) as exc:
            if not own_key:
                quota.refund(key)
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except Exception:
            logger.exception("Answering failed")
            if not own_key:
                quota.refund(key)
            raise HTTPException(status_code=500, detail="Something went wrong while answering. Please try again.") from None

        cited = sorted(extract_cited_source_numbers(generated.answer))
        evidence = [
            {
                "n": i,
                "label": label,
                "text": r.chunk.text,
                "score": round(r.score, 4),
                "cited": i in cited,
                "source": r.chunk.source,
                "page": r.chunk.page_number,
            }
            for i, (label, r) in enumerate(zip(generated.sources_used, results), start=1)
        ]
        answer_id = engine.answers.put(
            user.subject,
            {
                "question": question,
                "answer": generated.answer,
                "sources": [e["label"] for e in evidence],
                "mode": body.mode,
                "top_k": top_k,
                "rated": False,
            },
        )
        logger.info("answered mode=%s top_k=%d retrieved=%d retrieval_ms=%.0f total_ms=%.0f model=%s", body.mode, top_k, len(results), retrieved_ms, total_ms, generated.model)
        return {
            "answer_id": answer_id,
            "answer": generated.answer,
            "evidence": evidence,
            "cited": cited,
            "model": generated.model,
            "top_k": top_k,
            "questions_remaining": remaining,
            "timings_ms": {"retrieval": round(retrieved_ms), "total": round(total_ms)},
        }

    @app.post("/api/feedback")
    def feedback(body: FeedbackRequest, user: Principal = Depends(current_user)):
        record = engine.answers.get(user.subject, body.answer_id)
        if record is None:
            raise HTTPException(status_code=404, detail="That answer is no longer available to rate.")
        if record["rated"]:
            return {"ok": True, "already_rated": True}
        log_feedback(
            FeedbackEntry(
                question=record["question"],
                answer=record["answer"],
                sources=record["sources"],
                rating=body.rating,
                mode=record["mode"],
                top_k=record["top_k"],
                user_email=user.email,
            )
        )
        record["rated"] = True
        return {"ok": True, "already_rated": False}

    # ------------------------------------------------------------------ admin

    @app.get("/api/admin/stats")
    def admin_stats(_: Principal = Depends(admin_user)):
        return {
            "users": users.count_users(),
            "feedback": get_feedback_summary(),
            "questions_today": quota.total_today(),
            "active_upload_sessions": len(engine.uploads),
            "engine_state": engine.state,
            "indexed_chunks": len(engine.demo_retriever.vectorstore.chunks) if engine.ready else 0,
            "llm_model": config.GROQ_MODEL,
            "embedding_model": config.EMBEDDING_MODEL,
            "version": __version__,
        }

    @app.get("/api/admin/users")
    def admin_users(_: Principal = Depends(admin_user)):
        return {"users": users.list_users()}

    @app.get("/api/admin/feedback")
    def admin_feedback(limit: int = 100, _: Principal = Depends(admin_user)):
        return {"feedback": get_all_feedback()[: max(1, min(limit, 500))]}

    @app.get("/api/admin/feedback.csv")
    def admin_feedback_csv(_: Principal = Depends(admin_user)):
        rows = get_all_feedback()
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["id", "timestamp", "rating", "mode", "top_k", "user_email", "question", "answer", "sources"])
        for r in rows:
            writer.writerow([_csv_safe(r.get(c)) for c in ("id", "timestamp", "rating", "mode", "top_k", "user_email", "question", "answer", "sources")])
        return Response(
            buffer.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="citewell-feedback.csv"'},
        )

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception):
        logger.exception("Unhandled error", exc_info=exc)
        return JSONResponse(status_code=500, content={"detail": "Something went wrong on the server."})

    app.state.engine = engine
    app.state.settings = settings
    return app


app = create_app()
