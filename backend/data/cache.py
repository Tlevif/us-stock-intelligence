"""Caching (in-memory + optional Redis), token-bucket rate limiting, and retry utilities."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from typing import Any

import redis

from config.logging import get_logger

logger = get_logger(__name__)


class TokenBucketRateLimiter:
    """Thread-safe token bucket rate limiter."""

    def __init__(self, rate_per_second: float, capacity: float | None = None) -> None:
        self.rate = max(0.01, rate_per_second)
        self.capacity = capacity if capacity is not None else max(1.0, rate_per_second)
        self.tokens = self.capacity
        self.updated_at = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, tokens: float = 1.0) -> None:
        """Block until the requested number of tokens is available."""
        while True:
            with self._lock:
                now = time.monotonic()
                elapsed = now - self.updated_at
                self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
                self.updated_at = now
                if self.tokens >= tokens:
                    self.tokens -= tokens
                    return
                wait_seconds = (tokens - self.tokens) / self.rate
            time.sleep(min(wait_seconds, 1.0))


def retry_with_backoff[T](
    fn: Callable[[], T],
    max_attempts: int = 3,
    base_delay_seconds: float = 0.5,
    retry_exceptions: tuple[type[Exception], ...] = (Exception,),
) -> T:
    """Execute fn with exponential backoff retries."""
    attempt = 0
    while True:
        attempt += 1
        try:
            return fn()
        except retry_exceptions as exc:
            if attempt >= max_attempts:
                raise
            sleep_for = base_delay_seconds * (2 ** (attempt - 1))
            logger.warning(
                "Retrying operation after error (attempt %d/%d): %s",
                attempt,
                max_attempts,
                exc,
            )
            time.sleep(sleep_for)


class CacheBackend:
    """TTL cache supporting Redis when available with automatic in-memory fallback."""

    def __init__(self, redis_url: str | None = None) -> None:
        self._memory: dict[str, tuple[float, str]] = {}
        self._lock = threading.Lock()
        self._redis: redis.Redis | None = None
        if redis_url:
            try:
                client = redis.Redis.from_url(
                    redis_url,
                    socket_connect_timeout=0.5,
                    socket_timeout=0.5,
                    decode_responses=True,
                )
                client.ping()
                self._redis = client
            except Exception:
                self._redis = None

    @property
    def using_redis(self) -> bool:
        """Return True if backed by a live Redis connection."""
        return self._redis is not None

    def get_json(self, key: str) -> Any | None:
        """Retrieve JSON-serialized value if present and unexpired."""
        if self._redis is not None:
            try:
                raw = self._redis.get(key)
                if raw is not None:
                    return json.loads(raw)
            except Exception:
                pass

        with self._lock:
            entry = self._memory.get(key)
            if entry is None:
                return None
            expires_at, raw = entry
            if time.monotonic() > expires_at:
                self._memory.pop(key, None)
                return None
            return json.loads(raw)

    def set_json(self, key: str, value: Any, ttl_seconds: int = 900) -> None:
        """Store JSON-serializable payload with TTL."""
        serialized = json.dumps(value, default=str)
        if self._redis is not None:
            try:
                self._redis.setex(key, ttl_seconds, serialized)
            except Exception:
                pass
        with self._lock:
            self._memory[key] = (time.monotonic() + ttl_seconds, serialized)

    def clear(self) -> None:
        """Clear in-memory cache entries."""
        with self._lock:
            self._memory.clear()
