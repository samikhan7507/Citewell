"""Abuse protection: a sliding-window limiter (logins, guest tokens) and a persistent daily quota."""

import sqlite3
import threading
import time
from collections import deque
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Deque, Dict, Optional, Tuple

from citewell import config


class SlidingWindowLimiter:
    """At most `max_events` per `window_seconds` for each key. In memory, thread-safe."""

    def __init__(self, max_events: int, window_seconds: float, clock: Callable[[], float] = time.monotonic):
        self.max_events = max_events
        self.window = window_seconds
        self._clock = clock
        self._events: Dict[str, Deque[float]] = {}
        self._lock = threading.Lock()

    def _trim(self, key: str, now: float) -> Deque[float]:
        events = self._events.setdefault(key, deque())
        while events and now - events[0] >= self.window:
            events.popleft()
        if not events:
            self._events.pop(key, None)
            events = self._events.setdefault(key, deque())
        return events

    def is_blocked(self, key: str) -> bool:
        """True when the key has already used up its allowance (does not count as an event)."""
        with self._lock:
            return len(self._trim(key, self._clock())) >= self.max_events

    def record(self, key: str) -> None:
        with self._lock:
            now = self._clock()
            self._trim(key, now).append(now)

    def allow(self, key: str) -> bool:
        """Record an event if allowed. Returns False (and records nothing) when over the limit."""
        with self._lock:
            now = self._clock()
            events = self._trim(key, now)
            if len(events) >= self.max_events:
                return False
            events.append(now)
            return True

    def reset(self, key: str) -> None:
        with self._lock:
            self._events.pop(key, None)


class DailyQuota:
    """Questions per key per UTC day, kept in SQLite so a restart does not reset it. 0 = unlimited."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path or config.DATABASE_PATH)

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS usage (key TEXT NOT NULL, day TEXT NOT NULL, count INTEGER NOT NULL, "
            "PRIMARY KEY (key, day))"
        )
        return conn

    @staticmethod
    def _today() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def used(self, key: str) -> int:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT count FROM usage WHERE key = ? AND day = ?", (key, self._today())).fetchone()
            return row[0] if row else 0

    def remaining(self, key: str, limit: int) -> Optional[int]:
        """Questions left today, or None when unlimited."""
        return None if limit <= 0 else max(0, limit - self.used(key))

    def try_consume(self, key: str, limit: int) -> Tuple[bool, Optional[int]]:
        """Use one question. Returns (allowed, remaining_after)."""
        if limit <= 0:
            return True, None
        day = self._today()
        with closing(self._connect()) as conn, conn:
            conn.execute("INSERT OR IGNORE INTO usage (key, day, count) VALUES (?, ?, 0)", (key, day))
            cursor = conn.execute(
                "UPDATE usage SET count = count + 1 WHERE key = ? AND day = ? AND count < ?", (key, day, limit)
            )
            allowed = cursor.rowcount == 1
            count = conn.execute("SELECT count FROM usage WHERE key = ? AND day = ?", (key, day)).fetchone()[0]
        return allowed, max(0, limit - count)

    def refund(self, key: str) -> None:
        """Give a question back (used when answering failed through no fault of the visitor)."""
        with closing(self._connect()) as conn, conn:
            conn.execute("UPDATE usage SET count = count - 1 WHERE key = ? AND day = ? AND count > 0", (key, self._today()))

    def total_today(self) -> int:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT COALESCE(SUM(count), 0) FROM usage WHERE day = ?", (self._today(),)).fetchone()
            return row[0]
