import time
import threading
from collections import deque


class RateLimiter:
    # limity OpenF1: 3 zapytania/s i 30/min
    def __init__(self, per_second=3, per_minute=30):
        self.per_second = per_second
        self.per_minute = per_minute
        self._lock = threading.Lock()
        self._history = deque()

    def wait(self):
        with self._lock:
            now = time.monotonic()
            while self._history and self._history[0] < now - 60:
                self._history.popleft()

            if len(self._history) >= self.per_minute:
                time.sleep(self._history[0] + 60 - now)
                now = time.monotonic()

            recent = [t for t in self._history if t >= now - 1.0]
            if len(recent) >= self.per_second:
                time.sleep(max(0, recent[0] + 1.0 - now))

            self._history.append(time.monotonic())
