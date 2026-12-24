"""Feedback about a visitor's private uploads must never store the text of the question or answer."""

import sqlite3
import tempfile
import unittest
from pathlib import Path

from citewell.storage.feedback import PRIVATE_PLACEHOLDER, FeedbackEntry, get_all_feedback, get_feedback_summary, log_feedback


def entry(mode, **over):
    base = dict(question="What is my salary?", answer="Your salary is $99,000 (Source 1).",
                sources=["Source 1: offer_letter.pdf, page 1"], rating="up", mode=mode, top_k=2)
    base.update(over)
    return FeedbackEntry(**base)


class FeedbackPrivacyTests(unittest.TestCase):
    def setUp(self):
        self.db = Path(tempfile.mkdtemp()) / "fb.db"

    def test_sample_feedback_keeps_text_and_user(self):
        log_feedback(entry("sample", user_email="a@b.com"), db_path=self.db)
        row = get_all_feedback(self.db)[0]
        self.assertEqual(row["question"], "What is my salary?")
        self.assertEqual(row["user_email"], "a@b.com")

    def test_upload_feedback_stores_only_rating_and_settings(self):
        log_feedback(entry("upload", user_email="a@b.com"), db_path=self.db)
        row = get_all_feedback(self.db)[0]
        self.assertEqual((row["question"], row["answer"]), (PRIVATE_PLACEHOLDER, PRIVATE_PLACEHOLDER))
        self.assertEqual(row["sources"], "")
        self.assertEqual((row["rating"], row["mode"], row["top_k"]), ("up", "upload", 2))
        with sqlite3.connect(self.db) as conn:  # nothing about the document anywhere in the file
            dump = "\n".join(conn.iterdump())
        for secret in ("99,000", "salary", "offer_letter"):
            self.assertNotIn(secret, dump)
        self.assertEqual(get_feedback_summary(self.db), {"up": 1, "down": 0})

    def test_old_database_without_user_email_is_upgraded(self):
        with sqlite3.connect(self.db) as conn:
            conn.execute(
                "CREATE TABLE feedback (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL, question TEXT NOT NULL, "
                "answer TEXT NOT NULL, sources TEXT NOT NULL, rating TEXT NOT NULL, mode TEXT NOT NULL, top_k INTEGER NOT NULL)"
            )
            conn.execute("INSERT INTO feedback (timestamp, question, answer, sources, rating, mode, top_k) VALUES ('t','q','a','s','up','sample',2)")
        log_feedback(entry("sample", user_email="new@x.com"), db_path=self.db)
        rows = get_all_feedback(self.db)
        self.assertEqual(len(rows), 2)
        self.assertEqual({r["user_email"] for r in rows}, {"", "new@x.com"})


if __name__ == "__main__":
    unittest.main()
