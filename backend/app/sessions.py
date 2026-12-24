"""
In-memory stores that live only as long as the server process.

* UploadSessions: a visitor's uploaded documents, as a search index. Never written to disk,
  expires after an idle period, and can only be read by the account that created it.
* AnswerLog: recent answers, so a rating refers to a server-side record instead of trusting
  question/answer text sent back by the browser.
"""

import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Optional


@dataclass
class UploadEntry:
    owner: str
    retriever: Any
    summary: Any
    last_used: float


class UploadSessions:
    def __init__(
        self,
        ttl_seconds: float = 1800,
        max_per_owner: int = 2,
        max_total: int = 20,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.ttl = ttl_seconds
        self.max_per_owner = max_per_owner
        self.max_total = max_total
        self._clock = clock
        self._items: "OrderedDict[str, UploadEntry]" = OrderedDict()
        self._lock = threading.Lock()

    def _expire(self) -> None:
        now = self._clock()
        for key in [k for k, v in self._items.items() if now - v.last_used > self.ttl]:
            del self._items[key]

    def add(self, owner: str, retriever: Any, summary: Any) -> str:
        with self._lock:
            self._expire()
            mine = [k for k, v in self._items.items() if v.owner == owner]
            for key in mine[: max(0, len(mine) - self.max_per_owner + 1)]:
                del self._items[key]
            while len(self._items) >= self.max_total:
                self._items.popitem(last=False)
            session_id = uuid.uuid4().hex
            self._items[session_id] = UploadEntry(owner, retriever, summary, self._clock())
            return session_id

    def get(self, owner: str, session_id: str) -> Optional[UploadEntry]:
        with self._lock:
            self._expire()
            entry = self._items.get(session_id)
            if entry is None or entry.owner != owner:
                return None
            entry.last_used = self._clock()
            self._items.move_to_end(session_id)
            return entry

    def delete(self, owner: str, session_id: str) -> bool:
        with self._lock:
            entry = self._items.get(session_id)
            if entry is None or entry.owner != owner:
                return False
            del self._items[session_id]
            return True

    def __len__(self) -> int:
        with self._lock:
            self._expire()
            return len(self._items)


class AnswerLog:
    def __init__(self, max_items: int = 500):
        self.max_items = max_items
        self._items: "OrderedDict[str, dict]" = OrderedDict()
        self._lock = threading.Lock()

    def put(self, owner: str, record: dict) -> str:
        answer_id = uuid.uuid4().hex[:16]
        with self._lock:
            self._items[answer_id] = {**record, "owner": owner}
            while len(self._items) > self.max_items:
                self._items.popitem(last=False)
        return answer_id

    def get(self, owner: str, answer_id: str) -> Optional[dict]:
        with self._lock:
            record = self._items.get(answer_id)
            return record if record and record["owner"] == owner else None
