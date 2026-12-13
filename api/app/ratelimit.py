from __future__ import annotations

import threading
import time


class RateLimiter:
    """Fixed-window per-client limiter. Enough to keep a free-tier demo healthy."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self._hits: dict[str, tuple[int, int]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        window = int(time.time() // 60)
        with self._lock:
            if len(self._hits) > 10_000:
                self._hits = {k: v for k, v in self._hits.items() if v[0] == window}
            w, n = self._hits.get(key, (window, 0))
            if w != window:
                w, n = window, 0
            if n >= self.per_minute:
                return False
            self._hits[key] = (w, n + 1)
            return True
