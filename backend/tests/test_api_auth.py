"""Auth building blocks: password hashing, tokens, user store, Google verification, limits, sessions."""

import tempfile
import time
import unittest
from pathlib import Path

from app import users
from app.google import GoogleAuthError, verify_google_credential
from app.limits import DailyQuota, SlidingWindowLimiter
from app.security import create_token, decode_token, hash_password, verify_password
from app.sessions import AnswerLog, UploadSessions
from citewell.generation.citations import extract_cited_source_numbers

SECRET = "x" * 32


class PasswordTests(unittest.TestCase):
    def test_hash_verifies_and_is_salted(self):
        h1, h2 = hash_password("correct horse"), hash_password("correct horse")
        self.assertNotEqual(h1, h2)
        self.assertTrue(verify_password("correct horse", h1))
        self.assertFalse(verify_password("wrong", h1))

    def test_malformed_or_missing_hash_is_rejected(self):
        for bad in (None, "", "plain", "scrypt$1$2", "md5$a$b$c$d$e"):
            self.assertFalse(verify_password("x", bad))


class TokenTests(unittest.TestCase):
    def test_round_trip(self):
        token = create_token(SECRET, "a@b.com", "admin", "Admin", "password", 60)
        claims = decode_token(SECRET, token)
        self.assertEqual((claims["sub"], claims["role"]), ("a@b.com", "admin"))

    def test_wrong_secret_expired_and_garbage_are_rejected(self):
        token = create_token(SECRET, "a@b.com", "user", "A", "google", 60)
        self.assertIsNone(decode_token("y" * 32, token))
        self.assertIsNone(decode_token(SECRET, create_token(SECRET, "a@b.com", "user", "A", "google", -10)))
        self.assertIsNone(decode_token(SECRET, "not.a.token"))

    def test_tampered_payload_is_rejected(self):
        head, body, sig = create_token(SECRET, "a@b.com", "user", "A", "google", 60).split(".")
        forged = create_token(SECRET, "a@b.com", "admin", "A", "google", 60).split(".")[1]
        self.assertIsNone(decode_token(SECRET, f"{head}.{forged}.{sig}"))


class UserStoreTests(unittest.TestCase):
    def setUp(self):
        self.db = Path(tempfile.mkdtemp()) / "t.db"

    def test_admin_login_and_password_rotation(self):
        self.assertTrue(users.ensure_admin("Admin@Example.com", "first-pass", self.db))
        self.assertIsNotNone(users.authenticate_password("admin@example.com", "first-pass", self.db))
        self.assertIsNone(users.authenticate_password("admin@example.com", "nope", self.db))
        self.assertIsNone(users.authenticate_password("nobody@example.com", "first-pass", self.db))
        users.ensure_admin("admin@example.com", "second-pass", self.db)  # environment is the source of truth
        self.assertIsNone(users.authenticate_password("admin@example.com", "first-pass", self.db))
        self.assertIsNotNone(users.authenticate_password("admin@example.com", "second-pass", self.db))
        self.assertEqual(users.get_user("admin@example.com", self.db)["role"], "admin")

    def test_no_admin_configured(self):
        self.assertFalse(users.ensure_admin("", "x", self.db))
        self.assertFalse(users.ensure_admin("a@b.com", "", self.db))

    def test_google_user_roles(self):
        plain = users.upsert_google_user("Some@One.com", "Some", "", admin_email="boss@x.com", db_path=self.db)
        boss = users.upsert_google_user("boss@x.com", "Boss", "", admin_email="boss@x.com", db_path=self.db)
        self.assertEqual((plain["role"], boss["role"]), ("user", "admin"))
        self.assertIsNone(users.authenticate_password("some@one.com", "", self.db))  # no password for google accounts

    def test_listing_never_exposes_hashes(self):
        users.ensure_admin("a@b.com", "pw-pw-pw", self.db)
        rows = users.list_users(self.db)
        self.assertEqual(len(rows), 1)
        self.assertNotIn("password_hash", rows[0])


class GoogleTests(unittest.TestCase):
    def info(self, **over):
        base = {"aud": "cid", "iss": "https://accounts.google.com", "exp": str(int(time.time()) + 600),
                "email": "Me@Example.com", "email_verified": "true", "name": "Me"}
        base.update(over)
        return lambda _credential: base

    def test_valid_credential(self):
        identity = verify_google_credential("c" * 20, "cid", fetch=self.info())
        self.assertEqual(identity.email, "me@example.com")

    def test_rejections(self):
        for override in ({"aud": "other"}, {"iss": "evil.com"}, {"exp": "1"}, {"email_verified": "false"}, {"email": ""}):
            with self.assertRaises(GoogleAuthError, msg=str(override)):
                verify_google_credential("c" * 20, "cid", fetch=self.info(**override))

    def test_unconfigured_or_empty(self):
        with self.assertRaises(GoogleAuthError):
            verify_google_credential("c" * 20, "", fetch=self.info())
        with self.assertRaises(GoogleAuthError):
            verify_google_credential("", "cid", fetch=self.info())


class LimitTests(unittest.TestCase):
    def test_sliding_window_expires(self):
        now = [0.0]
        limiter = SlidingWindowLimiter(2, 10, clock=lambda: now[0])
        self.assertTrue(limiter.allow("k") and limiter.allow("k"))
        self.assertFalse(limiter.allow("k"))
        self.assertTrue(limiter.allow("other"))
        now[0] = 11
        self.assertTrue(limiter.allow("k"))

    def test_failure_counting_and_reset(self):
        limiter = SlidingWindowLimiter(2, 100)
        limiter.record("k")
        limiter.record("k")
        self.assertTrue(limiter.is_blocked("k"))
        limiter.reset("k")
        self.assertFalse(limiter.is_blocked("k"))

    def test_daily_quota(self):
        quota = DailyQuota(Path(tempfile.mkdtemp()) / "q.db")
        self.assertEqual(quota.try_consume("a", 2), (True, 1))
        self.assertEqual(quota.try_consume("a", 2), (True, 0))
        self.assertEqual(quota.try_consume("a", 2), (False, 0))
        quota.refund("a")
        self.assertEqual(quota.remaining("a", 2), 1)
        self.assertEqual(quota.try_consume("b", 0), (True, None))  # 0 = unlimited
        self.assertEqual(quota.total_today(), 1)


class SessionTests(unittest.TestCase):
    def test_owner_isolation_and_expiry(self):
        now = [0.0]
        sessions = UploadSessions(ttl_seconds=10, clock=lambda: now[0])
        sid = sessions.add("alice", object(), None)
        self.assertIsNone(sessions.get("bob", sid))
        self.assertIsNotNone(sessions.get("alice", sid))
        self.assertFalse(sessions.delete("bob", sid))
        now[0] = 11
        self.assertIsNone(sessions.get("alice", sid))

    def test_per_owner_cap_evicts_oldest(self):
        sessions = UploadSessions(max_per_owner=2)
        first = sessions.add("a", 1, None)
        sessions.add("a", 2, None)
        sessions.add("a", 3, None)
        self.assertIsNone(sessions.get("a", first))
        self.assertEqual(len(sessions), 2)

    def test_answer_log_scoped_to_owner(self):
        log = AnswerLog()
        aid = log.put("alice", {"q": 1})
        self.assertIsNotNone(log.get("alice", aid))
        self.assertIsNone(log.get("bob", aid))


class CitationTests(unittest.TestCase):
    def test_extracts_single_and_grouped(self):
        self.assertEqual(extract_cited_source_numbers("Rent is $2,400 (Source 1). Late fee (Source 3)."), {1, 3})
        self.assertEqual(extract_cited_source_numbers("See Sources 1 and 2, also Source 4"), {1, 2, 4})
        self.assertEqual(extract_cited_source_numbers("no citations here"), set())


if __name__ == "__main__":
    unittest.main()
