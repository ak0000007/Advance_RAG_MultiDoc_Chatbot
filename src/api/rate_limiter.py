"""
Sliding-window request-rate limiter (in-process, asyncio-safe).

Design:
  - One deque per key (tenant:user). Entries are timestamps of recent requests.
  - acquire() pops expired entries, checks length, appends current timestamp.
  - asyncio.Lock per key prevents concurrent coroutines racing the same window.
  - No external dependencies (no Redis). Single-worker deployment assumption.

Configuration (via src/config.settings):
  rate_limit_enabled              — bool, default False (opt-in)
  rate_limit_requests_per_minute  — int,  default 60
"""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict, deque
from typing import Any, Optional
import uuid

from fastapi import HTTPException, Request


class SlidingWindowRateLimiter:
    """
    Per-key sliding-window rate limiter.

    Args:
        requests_per_minute: Max requests allowed in any 60-second window.
        enabled: When False, acquire() is a no-op (default: False).
    """

    def __init__(self, requests_per_minute: int = 60, enabled: bool = False) -> None:
        if requests_per_minute < 1:
            raise ValueError("requests_per_minute must be >= 1")
        self._rpm = requests_per_minute
        self._enabled = enabled
        self._window = 60.0  # seconds
        # Shared state: key → deque of float timestamps
        self._windows: dict[str, deque[float]] = defaultdict(deque)
        # Per-key lock to prevent concurrent mutation
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    def _prune_stale_keys(self, now: float) -> None:
        """Remove keys whose sliding window has completely expired."""
        window_start = now - self._window
        stale = [k for k, q in self._windows.items() if not q or q[-1] <= window_start]
        for k in stale:
            lock = self._locks.get(k)
            if lock is not None and lock.locked():
                continue
            self._windows.pop(k, None)
            self._locks.pop(k, None)

    async def acquire(self, key: str) -> None:
        """
        Attempt to consume one request slot for `key`.

        Raises:
            HTTPException(429) with Retry-After + X-RateLimit-* headers when limit exceeded.
        """
        if not self._enabled:
            return

        now_mono = time.monotonic()
        self._prune_stale_keys(now_mono)

        async with self._locks[key]:
            now = time.monotonic()
            window_start = now - self._window
            q = self._windows[key]

            # Evict expired timestamps
            while q and q[0] <= window_start:
                q.popleft()

            if len(q) >= self._rpm:
                # Oldest entry tells us when a slot opens; X-RateLimit-Reset uses Unix epoch time
                retry_after = max(1, int(q[0] - window_start) + 1)
                reset_epoch = int(time.time() + retry_after)
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded. Please slow down.",
                    headers={
                        "Retry-After": str(retry_after),
                        "X-RateLimit-Limit": str(self._rpm),
                        "X-RateLimit-Remaining": "0",
                        "X-RateLimit-Reset": str(reset_epoch),
                    },
                )

            q.append(now)
            remaining = self._rpm - len(q)
            # Attach informational headers via request state if available
            # (Callers may also read these after acquire returns)
            return remaining  # type: ignore[return-value]  # optional convenience

    @property
    def enabled(self) -> bool:
        return self._enabled

    def reset(self, key: Optional[str] = None) -> None:
        """Test helper — clear state for a key (or all keys if None)."""
        if key is None:
            self._windows.clear()
            self._locks.clear()
        else:
            self._windows.pop(key, None)
            self._locks.pop(key, None)


class PostgresSlidingWindowRateLimiter:
    """
    Multi-worker shared sliding-window rate limiter backed by PostgreSQL.
    Uses transaction-scoped advisory locks (`pg_advisory_xact_lock(hashtext(key))`)
    so concurrent FastAPI/Uvicorn workers share a consistent 60s window.
    """

    def __init__(
        self,
        requests_per_minute: int = 60,
        enabled: bool = False,
        pool: Any = None,
    ) -> None:
        if requests_per_minute < 1:
            raise ValueError("requests_per_minute must be >= 1")
        self._rpm = requests_per_minute
        self._enabled = enabled
        self._window = 60.0
        self._pool = pool
        self._acquire_count = 0
        self._fallback = SlidingWindowRateLimiter(requests_per_minute=requests_per_minute, enabled=enabled)

    async def acquire(self, key: str) -> None:
        if not self._enabled:
            return

        pool = self._pool
        if pool is None:
            from src.api.dependencies import get_db_pool
            pool = get_db_pool()

        if pool is None:
            return await self._fallback.acquire(key)  # type: ignore[func-returns-value]

        from src.audit.log import _get_conn

        self._acquire_count += 1
        async with _get_conn(pool) as conn:
            async with conn.transaction():
                await conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s));", (key,))
                await conn.execute(
                    "DELETE FROM rate_limit_events WHERE rate_key = %s AND created_at <= now() - interval '60 seconds';",
                    (key,),
                )
                if self._acquire_count % 50 == 0:
                    await conn.execute(
                        "DELETE FROM rate_limit_events WHERE created_at <= now() - interval '120 seconds';"
                    )
                cursor = await conn.execute(
                    """
                    SELECT COUNT(*), EXTRACT(EPOCH FROM MIN(created_at)), EXTRACT(EPOCH FROM now())
                    FROM rate_limit_events
                    WHERE rate_key = %s;
                    """,
                    (key,),
                )
                row = await cursor.fetchone()
                count = int(row[0]) if row and row[0] is not None else 0
                oldest_epoch = float(row[1]) if row and row[1] is not None else None
                now_epoch = float(row[2]) if row and row[2] is not None else time.time()

                if count >= self._rpm:
                    retry_after = (
                        max(1, int((oldest_epoch + self._window) - now_epoch) + 1)
                        if oldest_epoch is not None
                        else 60
                    )
                    reset_epoch = int(now_epoch + retry_after)
                    raise HTTPException(
                        status_code=429,
                        detail="Rate limit exceeded. Please slow down.",
                        headers={
                            "Retry-After": str(retry_after),
                            "X-RateLimit-Limit": str(self._rpm),
                            "X-RateLimit-Remaining": "0",
                            "X-RateLimit-Reset": str(reset_epoch),
                        },
                    )

                await conn.execute("INSERT INTO rate_limit_events (rate_key) VALUES (%s);", (key,))
                return self._rpm - (count + 1)  # type: ignore[return-value]

    @property
    def enabled(self) -> bool:
        return self._enabled

    async def areset(self, key: Optional[str] = None) -> None:
        pool = self._pool
        if pool is None:
            from src.api.dependencies import get_db_pool
            pool = get_db_pool()
        if pool is None:
            self._fallback.reset(key)
            return
        from src.audit.log import _get_conn
        async with _get_conn(pool) as conn:
            if key is None:
                await conn.execute("DELETE FROM rate_limit_events;")
            else:
                await conn.execute("DELETE FROM rate_limit_events WHERE rate_key = %s;", (key,))

    def reset(self, key: Optional[str] = None) -> None:
        self._fallback.reset(key)


class RedisSlidingWindowRateLimiter:
    """
    Multi-worker shared sliding-window rate limiter backed by Redis ZSET + Lua.
    Requires optional `redis>=5.0.0` package (`redis.asyncio`).
    """

    _LUA_SLIDING_WINDOW = """
    local key = KEYS[1]
    local now_ms = tonumber(ARGV[1])
    local window_ms = tonumber(ARGV[2])
    local limit = tonumber(ARGV[3])
    local member = ARGV[4]

    redis.call('ZREMRANGEBYSCORE', key, '-inf', now_ms - window_ms)
    local count = redis.call('ZCARD', key)
    if count >= limit then
        local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
        local retry_ms = window_ms
        if oldest and #oldest >= 2 then
            retry_ms = math.max(1000, tonumber(oldest[2]) + window_ms - now_ms)
        end
        return {0, 0, math.ceil(retry_ms / 1000)}
    end
    redis.call('ZADD', key, now_ms, member)
    redis.call('PEXPIRE', key, window_ms + 5000)
    return {1, limit - (count + 1), 0}
    """

    def __init__(
        self,
        requests_per_minute: int = 60,
        enabled: bool = False,
        redis_url: str | None = None,
        client: Any = None,
    ) -> None:
        if requests_per_minute < 1:
            raise ValueError("requests_per_minute must be >= 1")
        self._rpm = requests_per_minute
        self._enabled = enabled
        self._window_ms = 60_000
        self._redis_url = redis_url
        self._client = client
        self._script = None

    def _get_client(self):
        if self._client is not None:
            return self._client
        try:
            import redis.asyncio as aioredis  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "RATE_LIMIT_BACKEND='redis' requires the 'redis' package (`pip install redis>=5.0.0`)."
            ) from exc
        if not self._redis_url:
            raise ValueError("RATE_LIMIT_REDIS_URL must be configured for Redis rate limiting.")
        self._client = aioredis.from_url(self._redis_url, decode_responses=True)
        return self._client

    async def acquire(self, key: str) -> None:
        if not self._enabled:
            return
        client = self._get_client()
        if self._script is None:
            self._script = client.register_script(self._LUA_SLIDING_WINDOW)
        now_ms = int(time.time() * 1000)
        member = f"{now_ms}:{uuid.uuid4().hex}"
        allowed, remaining, retry_after = await self._script(
            keys=[f"rag:ratelimit:{key}"],
            args=[now_ms, self._window_ms, self._rpm, member],
        )
        if not int(allowed):
            retry_s = max(1, int(retry_after))
            reset_epoch = int(time.time() + retry_s)
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please slow down.",
                headers={
                    "Retry-After": str(retry_s),
                    "X-RateLimit-Limit": str(self._rpm),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": str(reset_epoch),
                },
            )
        return int(remaining)  # type: ignore[return-value]

    @property
    def enabled(self) -> bool:
        return self._enabled

    def reset(self, key: Optional[str] = None) -> None:
        return None


# Module-level singleton — reconfigured in app.py lifespan via configure()
_limiter: Optional[SlidingWindowRateLimiter | PostgresSlidingWindowRateLimiter | RedisSlidingWindowRateLimiter] = None


def configure(
    requests_per_minute: int,
    enabled: bool,
    backend: str = "memory",
    pool: Any = None,
    redis_url: str | None = None,
) -> SlidingWindowRateLimiter | PostgresSlidingWindowRateLimiter | RedisSlidingWindowRateLimiter:
    """Create (or replace) the module-level limiter singleton. Call once at startup."""
    global _limiter
    norm_backend = (backend or "memory").strip().lower()
    if norm_backend == "postgres":
        _limiter = PostgresSlidingWindowRateLimiter(
            requests_per_minute=requests_per_minute,
            enabled=enabled,
            pool=pool,
        )
    elif norm_backend == "redis":
        _limiter = RedisSlidingWindowRateLimiter(
            requests_per_minute=requests_per_minute,
            enabled=enabled,
            redis_url=redis_url,
        )
    else:
        _limiter = SlidingWindowRateLimiter(requests_per_minute=requests_per_minute, enabled=enabled)
    return _limiter


def get_limiter() -> SlidingWindowRateLimiter | PostgresSlidingWindowRateLimiter | RedisSlidingWindowRateLimiter:
    """Return the configured singleton (or a disabled no-op if not yet configured)."""
    if _limiter is None:
        return SlidingWindowRateLimiter(enabled=False)
    return _limiter
