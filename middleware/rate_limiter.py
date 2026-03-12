"""
middleware/rate_limiter.py
===========================
In-memory token bucket rate limiter.
Suitable for demo-scale; replace with Redis for production.
"""

import time
import threading
from collections import defaultdict


class RateLimiter:
    """
    Sliding window rate limiter.
    Tracks request timestamps per IP.
    Thread-safe via a lock.
    """

    def __init__(self, max_requests: int = 30, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._store: dict[str, list[float]] = defaultdict(list)
        self._lock = threading.Lock()

    def check(self, client_id: str) -> tuple[bool, int]:
        """
        Returns (allowed: bool, retry_after_seconds: int).
        If allowed is False, retry_after indicates when to try again.
        """
        now = time.time()
        cutoff = now - self.window_seconds

        with self._lock:
            timestamps = self._store[client_id]

            # Remove expired timestamps
            self._store[client_id] = [t for t in timestamps if t > cutoff]
            timestamps = self._store[client_id]

            if len(timestamps) >= self.max_requests:
                oldest = timestamps[0]
                retry_after = int(self.window_seconds - (now - oldest)) + 1
                return False, retry_after

            self._store[client_id].append(now)
            return True, 0

    def reset(self, client_id: str):
        """For testing purposes."""
        with self._lock:
            self._store.pop(client_id, None)
