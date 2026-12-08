"""Online feature & session store backed by Redis with automatic in-memory fallback."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np
import redis.asyncio as aioredis

from backend.app.core.bandit import CONTEXT_DIM, BanditState

logger = logging.getLogger(__name__)

DEFAULT_TTL_SECONDS = 7200  # 2-hour sliding TTL for public demo sessions.
MAX_SESSION_HISTORY = 50


@dataclass(slots=True)
class SessionSnapshot:
    """Complete online state for a single (domain, session_id) pair."""

    domain: str
    session_id: str
    events: list[dict] = field(default_factory=list)
    user_vec: np.ndarray | None = None
    trajectory: list[dict] = field(default_factory=list)
    seen: set[int] = field(default_factory=set)
    bandit: BanditState = field(default_factory=BanditState.default_prior)
    shown_contexts: dict[int, np.ndarray] = field(default_factory=dict)


@runtime_checkable
class BaseSessionStore(Protocol):
    """Async session state persistence contract."""

    backend_name: str

    async def load(self, domain: str, session_id: str) -> SessionSnapshot: ...

    async def save(self, snapshot: SessionSnapshot) -> None: ...

    async def close(self) -> None: ...


class RedisSessionStore:
    """Pipelined Redis online feature store matching ARCHITECTURE.md key schema."""

    backend_name: str = "redis"

    def __init__(self, client: aioredis.Redis, ttl_seconds: int = DEFAULT_TTL_SECONDS) -> None:
        self._client = client
        self._ttl = ttl_seconds

    @staticmethod
    def _keys(domain: str, session_id: str) -> dict[str, str]:
        return {
            "events": f"sess:{domain}:{session_id}:events",
            "vec": f"sess:{domain}:{session_id}:vec",
            "traj": f"sess:{domain}:{session_id}:traj",
            "seen": f"sess:{domain}:{session_id}:seen",
            "bandit": f"bandit:{domain}:{session_id}:state",
            "ctx": f"sess:{domain}:{session_id}:ctx",
        }

    async def load(self, domain: str, session_id: str) -> SessionSnapshot:
        keys = self._keys(domain, session_id)
        async with self._client.pipeline(transaction=False) as pipe:
            pipe.lrange(keys["events"], 0, MAX_SESSION_HISTORY - 1)
            pipe.get(keys["vec"])
            pipe.lrange(keys["traj"], 0, MAX_SESSION_HISTORY - 1)
            pipe.smembers(keys["seen"])
            pipe.hgetall(keys["bandit"])
            pipe.get(keys["ctx"])
            raw_events, raw_vec, raw_traj, raw_seen, raw_bandit, raw_ctx = await pipe.execute()

        # Events stored newest-first via LPUSH -> reverse to chronological order.
        events = [json.loads(item.decode("utf-8")) for item in reversed(raw_events or [])]
        user_vec = np.frombuffer(raw_vec, dtype=np.float32).copy() if raw_vec is not None else None
        trajectory = [json.loads(item.decode("utf-8")) for item in (raw_traj or [])]
        seen = {int(v.decode("utf-8")) for v in (raw_seen or set())}
        bandit = BanditState.from_bytes_dict(raw_bandit or {})

        shown_contexts: dict[int, np.ndarray] = {}
        if raw_ctx:
            ctx_map = json.loads(raw_ctx.decode("utf-8"))
            shown_contexts = {int(k): np.asarray(v, dtype=np.float32) for k, v in ctx_map.items()}

        return SessionSnapshot(
            domain=domain,
            session_id=session_id,
            events=events,
            user_vec=user_vec,
            trajectory=trajectory,
            seen=seen,
            bandit=bandit,
            shown_contexts=shown_contexts,
        )

    async def save(self, snapshot: SessionSnapshot) -> None:
        keys = self._keys(snapshot.domain, snapshot.session_id)
        trimmed_events = snapshot.events[-MAX_SESSION_HISTORY:]
        trimmed_traj = snapshot.trajectory[-MAX_SESSION_HISTORY:]

        ctx_payload = json.dumps(
            {
                str(iid): np.asarray(vec, dtype=np.float32).reshape(CONTEXT_DIM).tolist()
                for iid, vec in snapshot.shown_contexts.items()
            }
        ).encode("utf-8")

        async with self._client.pipeline(transaction=False) as pipe:
            pipe.delete(keys["events"], keys["traj"], keys["seen"])
            if trimmed_events:
                # LPUSH newest-first so LTRIM 0..49 retains latest events.
                for ev in trimmed_events:
                    pipe.lpush(keys["events"], json.dumps(ev).encode("utf-8"))
                pipe.ltrim(keys["events"], 0, MAX_SESSION_HISTORY - 1)
                pipe.expire(keys["events"], self._ttl)

            if snapshot.user_vec is not None:
                pipe.set(
                    keys["vec"],
                    np.ascontiguousarray(snapshot.user_vec, dtype=np.float32).tobytes(),
                    ex=self._ttl,
                )

            if trimmed_traj:
                for pt in trimmed_traj:
                    pipe.rpush(keys["traj"], json.dumps(pt).encode("utf-8"))
                pipe.ltrim(keys["traj"], -MAX_SESSION_HISTORY, -1)
                pipe.expire(keys["traj"], self._ttl)

            if snapshot.seen:
                pipe.sadd(keys["seen"], *[str(i).encode("utf-8") for i in snapshot.seen])
                pipe.expire(keys["seen"], self._ttl)

            pipe.hset(keys["bandit"], mapping=snapshot.bandit.to_bytes_dict())
            pipe.expire(keys["bandit"], self._ttl)
            pipe.set(keys["ctx"], ctx_payload, ex=self._ttl)
            await pipe.execute()

    async def close(self) -> None:
        await self._client.aclose()


class InMemorySessionStore:
    """Async in-memory session store with TTL eviction for tests & offline fallback."""

    backend_name: str = "memory"

    def __init__(self, ttl_seconds: int = DEFAULT_TTL_SECONDS) -> None:
        self._ttl = ttl_seconds
        self._store: dict[tuple[str, str], tuple[float, SessionSnapshot]] = {}

    def _evict_expired(self, now: float) -> None:
        expired = [k for k, (exp, _) in self._store.items() if exp <= now]
        for k in expired:
            del self._store[k]

    async def load(self, domain: str, session_id: str) -> SessionSnapshot:
        now = time.monotonic()
        self._evict_expired(now)
        entry = self._store.get((domain, session_id))
        if entry is None:
            return SessionSnapshot(domain=domain, session_id=session_id)
        _, snap = entry
        # Return shallow-copied mutable containers to mirror Redis isolation semantics.
        return SessionSnapshot(
            domain=snap.domain,
            session_id=snap.session_id,
            events=list(snap.events),
            user_vec=snap.user_vec.copy() if snap.user_vec is not None else None,
            trajectory=list(snap.trajectory),
            seen=set(snap.seen),
            bandit=BanditState(
                A_inv=snap.bandit.A_inv.copy(),
                b=snap.bandit.b.copy(),
                n_updates=snap.bandit.n_updates,
            ),
            shown_contexts={k: v.copy() for k, v in snap.shown_contexts.items()},
        )

    async def save(self, snapshot: SessionSnapshot) -> None:
        now = time.monotonic()
        self._evict_expired(now)
        trimmed = SessionSnapshot(
            domain=snapshot.domain,
            session_id=snapshot.session_id,
            events=list(snapshot.events[-MAX_SESSION_HISTORY:]),
            user_vec=snapshot.user_vec.copy() if snapshot.user_vec is not None else None,
            trajectory=list(snapshot.trajectory[-MAX_SESSION_HISTORY:]),
            seen=set(snapshot.seen),
            bandit=BanditState(
                A_inv=snapshot.bandit.A_inv.copy(),
                b=snapshot.bandit.b.copy(),
                n_updates=snapshot.bandit.n_updates,
            ),
            shown_contexts={k: v.copy() for k, v in snapshot.shown_contexts.items()},
        )
        self._store[(snapshot.domain, snapshot.session_id)] = (now + self._ttl, trimmed)

    async def close(self) -> None:
        self._store.clear()


async def create_session_store(
    redis_url: str, ttl_seconds: int = DEFAULT_TTL_SECONDS
) -> BaseSessionStore:
    """Connect to Redis if reachable within 1s, else fall back cleanly to InMemorySessionStore."""
    client = aioredis.from_url(
        redis_url,
        decode_responses=False,
        socket_connect_timeout=1.0,
        socket_timeout=1.0,
    )
    try:
        await client.ping()
        return RedisSessionStore(client=client, ttl_seconds=ttl_seconds)
    except Exception as exc:
        logger.warning("Redis unavailable at %s (%s); using InMemorySessionStore.", redis_url, exc)
        await client.aclose()
        return InMemorySessionStore(ttl_seconds=ttl_seconds)
