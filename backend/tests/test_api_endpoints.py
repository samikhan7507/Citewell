"""
End-to-end API tests with fake search and language-model objects: no model download, no network.
Skipped automatically when FastAPI is not installed.
"""

import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from app import main as api_main  # noqa: E402
from app.engine import Engine  # noqa: E402
from app.settings import Settings  # noqa: E402
from citewell import config  # noqa: E402
from citewell.chunking.chunker import Chunk  # noqa: E402
from citewell.generation.generator import GeneratedAnswer  # noqa: E402
from citewell.retrieval.retriever import RetrievalResult  # noqa: E402

ADMIN_EMAIL, ADMIN_PASSWORD = "boss@example.com", "a-long-admin-password"


class _Store:
    chunks = [Chunk("3. RENT. $2,400.00 monthly.", "lease.pdf", 1, "c0", "clause_aware", {"clause_number": "3"})]


class _Retriever:
    vectorstore = _Store()

    def retrieve(self, question, top_k=None, min_score=None):
        return [RetrievalResult(chunk=_Store.chunks[0], score=0.81)]


class _Generator:
    def generate(self, question, results):
        return GeneratedAnswer(
            answer="Rent is $2,400.00 per month (Source 1).",
            sources_used=["Source 1: lease.pdf, Clause 3 (RENT), page 1"],
            model="fake-model",
        )


def _settings(**over):
    values = dict(jwt_secret="s" * 40, admin_email=ADMIN_EMAIL, admin_password=ADMIN_PASSWORD,
                  google_client_id="client-id", guest_daily_questions=2, user_daily_questions=5,
                  login_max_failures=3, frontend_origins=["http://localhost:5173"])
    values.update(over)
    return Settings(**values)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATABASE_PATH", tmp_path / "api.db")
    settings = _settings()
    engine = Engine(settings, embedder_factory=lambda: object(), demo_factory=lambda embedder: _Retriever())
    engine.generator = lambda user_key=None: _Generator()
    app = api_main.create_app(settings, engine)
    with TestClient(app) as test_client:
        for _ in range(100):  # the model loads on a background thread
            if test_client.get("/health").json()["ready"]:
                break
            time.sleep(0.02)
        yield test_client


def _auth(token):
    return {"Authorization": f"Bearer {token}"}


def _guest(client):
    return client.post("/api/auth/guest").json()["token"]


def _admin(client):
    response = client.post("/api/auth/login", json={"email": ADMIN_EMAIL, "password": ADMIN_PASSWORD})
    assert response.status_code == 200, response.text
    return response.json()["token"]


def test_health_and_public_config(client):
    assert client.get("/health").json()["ready"] is True
    cfg = client.get("/api/config").json()
    assert cfg["google_client_id"] == "client-id" and cfg["allow_guest"] is True and cfg["admin_login"] is True


def test_ask_requires_sign_in(client):
    assert client.post("/api/ask", json={"question": "rent?"}).status_code == 401
    assert client.post("/api/ask", json={"question": "rent?"}, headers=_auth("garbage")).status_code == 401


def test_guest_can_ask_and_gets_cited_evidence(client):
    token = _guest(client)
    response = client.post("/api/ask", json={"question": "What is the rent?"}, headers=_auth(token))
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["cited"] == [1] and body["evidence"][0]["cited"] is True
    assert body["evidence"][0]["text"].startswith("3. RENT") and body["model"] == "fake-model"
    assert (body["evidence"][0]["source"], body["evidence"][0]["page"]) == ("lease.pdf", 1)
    assert body["questions_remaining"] == 1


def test_guest_daily_limit_is_enforced_per_ip_not_per_token(client):
    for _ in range(2):
        assert client.post("/api/ask", json={"question": "q"}, headers=_auth(_guest(client))).status_code == 200
    blocked = client.post("/api/ask", json={"question": "q"}, headers=_auth(_guest(client)))
    assert blocked.status_code == 429


def test_question_validation(client):
    headers = _auth(_guest(client))
    assert client.post("/api/ask", json={"question": "   "}, headers=headers).status_code == 400
    assert client.post("/api/ask", json={"question": "x" * 2000}, headers=headers).status_code == 400
    assert client.post("/api/ask", json={"question": "q", "mode": "upload"}, headers=headers).status_code == 403


def test_guests_cannot_upload(client):
    response = client.post("/api/uploads", files=[("files", ("a.pdf", b"%PDF-1.4", "application/pdf"))], headers=_auth(_guest(client)))
    assert response.status_code == 403


def test_admin_login_success_failure_and_lockout(client):
    assert client.post("/api/auth/login", json={"email": ADMIN_EMAIL, "password": "wrong"}).status_code == 401
    assert client.post("/api/auth/login", json={"email": "nobody@example.com", "password": "x"}).status_code == 401
    assert _admin(client)
    for _ in range(3):
        client.post("/api/auth/login", json={"email": "victim@example.com", "password": "bad"})
    assert client.post("/api/auth/login", json={"email": "victim@example.com", "password": "bad"}).status_code == 429


def test_admin_endpoints_are_admin_only(client):
    for path in ("/api/admin/stats", "/api/admin/users", "/api/admin/feedback", "/api/admin/feedback.csv"):
        assert client.get(path).status_code == 401
        assert client.get(path, headers=_auth(_guest(client))).status_code == 403
    headers = _auth(_admin(client))
    stats = client.get("/api/admin/stats", headers=headers).json()
    assert stats["engine_state"] == "ready" and stats["indexed_chunks"] == 1 and stats["users"] >= 1
    users = client.get("/api/admin/users", headers=headers).json()["users"]
    assert users[0]["email"] == ADMIN_EMAIL and "password_hash" not in users[0]


def test_google_sign_in_creates_user_and_promotes_admin_email(client, monkeypatch):
    from app.google import GoogleAuthError, GoogleIdentity

    def fake_verify(credential, client_id):
        if credential == "bad-credential":
            raise GoogleAuthError("rejected")
        email = ADMIN_EMAIL if credential == "admin-credential" else "visitor@example.com"
        return GoogleIdentity(email=email, name="Name", picture="")

    monkeypatch.setattr(api_main, "verify_google_credential", fake_verify)
    visitor = client.post("/api/auth/google", json={"credential": "visitor-credential"}).json()
    assert visitor["user"]["role"] == "user" and visitor["user"]["provider"] == "google"
    admin = client.post("/api/auth/google", json={"credential": "admin-credential"}).json()
    assert admin["user"]["role"] == "admin"
    assert client.post("/api/auth/google", json={"credential": "bad-credential"}).status_code == 401
    assert client.get("/api/admin/stats", headers=_auth(visitor["token"])).status_code == 403
    assert client.get("/api/admin/stats", headers=_auth(admin["token"])).status_code == 200


def test_feedback_is_recorded_once_and_csv_neutralises_formulas(client):
    token = _guest(client)
    answer = client.post("/api/ask", json={"question": "=HYPERLINK(\"http://evil\")"}, headers=_auth(token)).json()
    first = client.post("/api/feedback", json={"answer_id": answer["answer_id"], "rating": "up"}, headers=_auth(token))
    again = client.post("/api/feedback", json={"answer_id": answer["answer_id"], "rating": "down"}, headers=_auth(token))
    assert first.json()["already_rated"] is False and again.json()["already_rated"] is True
    assert client.post("/api/feedback", json={"answer_id": "nope", "rating": "up"}, headers=_auth(token)).status_code == 404
    other = _guest(client)  # another visitor cannot rate this answer
    assert client.post("/api/feedback", json={"answer_id": answer["answer_id"], "rating": "up"}, headers=_auth(other)).status_code == 404

    admin = _auth(_admin(client))
    stats = client.get("/api/admin/stats", headers=admin).json()
    assert stats["feedback"] == {"up": 1, "down": 0}
    csv_text = client.get("/api/admin/feedback.csv", headers=admin).text
    assert "'=HYPERLINK" in csv_text and ",=HYPERLINK" not in csv_text


def test_cors_allows_only_the_configured_origin(client):
    allowed = client.options("/api/ask", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"})
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5173"
    denied = client.options("/api/ask", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in denied.headers


def test_sample_documents_can_be_opened_but_nothing_else(client):
    from citewell.services.demo_index import sample_document_names

    name = sample_document_names()[0]
    ok = client.get(f"/api/samples/{name}")
    assert ok.status_code == 200 and ok.content[:4] == b"%PDF" and "inline" in ok.headers["content-disposition"]
    for bad in ("nope.pdf", "..%2F.env", "%2e%2e%2f.env", ".env", "sample_lease_agreement.pdf%00"):
        assert client.get(f"/api/samples/{bad}").status_code == 404, bad
