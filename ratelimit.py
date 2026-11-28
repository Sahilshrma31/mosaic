"""Per-client rate limiting with token buckets, for the endpoints that spend model quota.

Each client (an IP address) has a bucket of `capacity` tokens that refills at `per_minute`
tokens a minute. A question takes one token; an empty bucket means 429 Too Many Requests,
with a Retry-After header saying when the next token arrives. A person asking a few
questions never notices it, while a script firing a hundred can't burn the day's quota.

The daily demo cap in main.py is the global limit; this one is per client, so one visitor
can't use up everyone's share. Buckets live in this process: behind several instances the
same idea moves to Redis (one key per client, refilled with the same arithmetic).
"""

import math
import time
from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class _Bucket:
    tokens: float
    updated: float


class TokenBucketLimiter:
    def __init__(self, capacity: int, per_minute: float, clock: Callable[[], float] = time.monotonic,
                 max_clients: int = 10_000):
        self.capacity = capacity
        self.rate = per_minute / 60  # tokens per second
        self._clock = clock
        self._max_clients = max_clients
        self._buckets: dict[str, _Bucket] = {}

    def take(self, client: str) -> float:
        """Spend one token for `client`. Returns 0 if allowed, else the seconds until a token is free.

        Refilling is computed lazily from the time since the last request, so there's no
        background timer: tokens = min(capacity, tokens + elapsed * rate).
        """
        now = self._clock()
        bucket = self._buckets.get(client)
        if bucket is None:
            if len(self._buckets) >= self._max_clients:
                self._drop_full_buckets(now)
            bucket = self._buckets[client] = _Bucket(tokens=self.capacity, updated=now)
        bucket.tokens = min(self.capacity, bucket.tokens + (now - bucket.updated) * self.rate)
        bucket.updated = now
        if bucket.tokens >= 1:
            bucket.tokens -= 1
            return 0.0
        return (1 - bucket.tokens) / self.rate if self.rate else math.inf

    def _drop_full_buckets(self, now: float) -> None:
        """Forget clients whose bucket has refilled completely: they're indistinguishable from new
        ones, so dropping them loses nothing and keeps memory bounded under many distinct IPs."""
        full_after = self.capacity / self.rate if self.rate else math.inf
        for client in [c for c, b in self._buckets.items() if now - b.updated >= full_after]:
            del self._buckets[client]

    def reset(self) -> None:
        self._buckets.clear()
