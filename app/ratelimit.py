"""In-memory sliding-window rate limits + a global daily LLM-call budget.

A public demo running on free API tiers needs both: per-visitor limits stop one
person from draining the quota, and the global cap guarantees the free tier is
never exceeded even under a traffic spike.
"""
from __future__ import annotations

import time
from collections import defaultdict, deque


class SlidingWindow:
    def __init__(self, limit: int, window_s: float):
        self.limit = limit
        self.window_s = window_s
        self._hits: dict[str, deque] = defaultdict(deque)

    def check(self, key: str, now: float | None = None) -> float:
        """Record a hit; return 0 if allowed, else seconds until the next slot frees up."""
        now = time.time() if now is None else now
        q = self._hits[key]
        while q and q[0] <= now - self.window_s:
            q.popleft()
        if len(q) >= self.limit:
            return round(q[0] + self.window_s - now, 1)
        q.append(now)
        return 0.0

    def remaining(self, key: str, now: float | None = None) -> int:
        now = time.time() if now is None else now
        q = self._hits[key]
        return max(0, self.limit - sum(1 for t in q if t > now - self.window_s))


class DailyBudget:
    def __init__(self, limit: int):
        self.limit = limit
        self._day = ""
        self.used = 0

    def take(self) -> bool:
        day = time.strftime("%Y-%m-%d", time.gmtime())
        if day != self._day:
            self._day, self.used = day, 0
        if self.used >= self.limit:
            return False
        self.used += 1
        return True


class RateLimited(Exception):
    def __init__(self, message: str, retry_after: float):
        super().__init__(message)
        self.retry_after = retry_after
