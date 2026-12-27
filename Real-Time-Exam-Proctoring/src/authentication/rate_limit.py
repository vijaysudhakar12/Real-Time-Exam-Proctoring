"""In-memory login throttling. Use a shared store (e.g. Redis) when running several API workers."""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque


class LoginRateLimiter:
    def __init__(self, max_attempts: int = 5, window_seconds: float = 900, clock=time.monotonic):
        self.max_attempts = max_attempts
        self.window_seconds = window_seconds
        self.clock = clock
        self._failures: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _prune(self, key: str, now: float) -> deque[float]:
        attempts = self._failures[key]
        while attempts and now - attempts[0] > self.window_seconds:
            attempts.popleft()
        return attempts

    def is_locked(self, key: str) -> bool:
        with self._lock:
            return len(self._prune(key.lower(), self.clock())) >= self.max_attempts

    def record_failure(self, key: str) -> None:
        with self._lock:
            now = self.clock()
            self._prune(key.lower(), now).append(now)

    def reset(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key.lower(), None)
