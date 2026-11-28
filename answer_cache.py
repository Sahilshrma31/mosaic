"""An in-memory cache of finished answers, for sample data only.

The sample data never changes and "today" is pinned on it, so a question's correct answer
is the same for every visitor. The public demo runs on a free quota of ~80 model requests a
day, and most visitors click the same example questions; caching their answers serves a
repeat in milliseconds with zero model calls, and leaves the quota for new questions.

When it is safe to reuse an answer is decided by the caller (main.py): sample data only
(live mail and Notion change), first turn of a chat only (a follow-up depends on history),
and never an answer with a pending tracker update (its approval id belongs to one chat).
The key also covers the pinned date and the long-term facts, which shape the answer.

One process, one cache: with several server instances each has its own copy, and a shared
store like Redis would be the next step. Entries expire after `ttl_s` and the least recently
used one is dropped when the cache is full, so memory stays bounded.
"""

import copy
import hashlib
import re
import time
from collections import OrderedDict
from collections.abc import Callable
from datetime import date
from typing import Any


def normalize(question: str) -> str:
    """Treat trivially different spellings of a question as the same one.

    "When is my Razorpay interview?" and "  when is my razorpay interview " share a key;
    anything that changes the words ("Razorpay round 2") does not.
    """
    return re.sub(r"\s+", " ", question).strip().rstrip("?!. ").lower()


def make_key(question: str, today: date | None, facts: list[str]) -> str:
    """A cache key for one question asked on one pinned date with one set of long-term facts."""
    raw = "\x1f".join([normalize(question), today.isoformat() if today else "", *facts])
    return hashlib.sha256(raw.encode()).hexdigest()


class AnswerCache:
    """A small LRU cache with a time-to-live. Values are deep-copied in and out, so a caller
    changing a returned answer (e.g. marking it cached) never changes the stored one."""

    def __init__(self, max_entries: int = 256, ttl_s: float = 24 * 3600, clock: Callable[[], float] = time.monotonic):
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self._clock = clock
        self._entries: OrderedDict[str, tuple[float, Any]] = OrderedDict()

    def get(self, key: str) -> Any | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        stored_at, value = entry
        if self._clock() - stored_at > self.ttl_s:
            del self._entries[key]
            return None
        self._entries.move_to_end(key)  # recently used: evicted last
        return copy.deepcopy(value)

    def put(self, key: str, value: Any) -> None:
        self._entries[key] = (self._clock(), copy.deepcopy(value))
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


cache = AnswerCache()
