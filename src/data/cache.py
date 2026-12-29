"""In-memory TTL cache shared by the market and news clients.

One instance per kind of data per process, shared by every Streamlit session. Entries are kept
after they expire so a client can still serve them as labelled ``fallback`` data through
:meth:`TTLCache.get_stale` when every live source fails.

Each cache also counts what happens to it, for the Admin view's live cache dashboard:
fresh hits, misses (never stored, or expired), stale values served, writes, evictions, per key and
over time, plus how its owning client answered each request (:meth:`TTLCache.record_outcome`). The
counts live in memory and start again when the app restarts. Nothing here is logged.
"""
from __future__ import annotations

import threading
import time
from collections import Counter, OrderedDict, deque
from collections.abc import Callable
from typing import Any

# What a cache counts, in the order the dashboard shows them.
COUNTERS = ("hits", "misses", "expired", "stale_served", "writes", "evictions")
DEFAULT_MAX_EVENTS = 2000


class TTLCache:
    """A thread-safe key/value cache whose entries are fresh for ``ttl_seconds``.

    ``clock`` returns seconds and is injectable for tests; it defaults to ``time.monotonic`` so a
    change to the system clock can't make entries fresh or stale. ``wall_clock`` (epoch seconds)
    only timestamps the event history for charts. Beyond ``max_entries`` the least recently written
    entry is dropped. ``name`` labels the cache on the dashboard.
    """

    def __init__(self, ttl_seconds: float, clock: Callable[[], float] = time.monotonic,
                 max_entries: int = 1024, *, name: str = "cache", max_events: int = DEFAULT_MAX_EVENTS,
                 wall_clock: Callable[[], float] = time.time):
        if ttl_seconds <= 0:
            raise ValueError(f"ttl_seconds must be > 0, got {ttl_seconds!r}")
        if max_entries < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries!r}")
        if max_events < 1:
            raise ValueError(f"max_events must be >= 1, got {max_events!r}")
        self.ttl_seconds = ttl_seconds
        self.name = name
        self._clock = clock
        self._wall_clock = wall_clock
        self._max_entries = max_entries
        self._entries: OrderedDict[str, tuple[float, Any]] = OrderedDict()   # key -> (stored at, value)
        self._lock = threading.Lock()
        self._counts: Counter[str] = Counter()
        self._outcomes: Counter[str] = Counter()
        self._last_outcome: tuple[str, float] | None = None   # (source, epoch seconds), for the Admin view
        self._per_key: OrderedDict[str, Counter[str]] = OrderedDict()   # bounded like the entries
        self._events: deque[tuple[float, str]] = deque(maxlen=max_events)   # (epoch seconds, event)
        self._started = wall_clock()

    # ---- the cache ---------------------------------------------------------------
    def get(self, key: str) -> Any | None:
        """The value if it was stored less than ``ttl_seconds`` ago, else None."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._count("misses", key)
                return None
            if self._clock() - entry[0] >= self.ttl_seconds:
                self._count("expired", key)
                return None
            self._count("hits", key)
            return entry[1]

    def get_stale(self, key: str) -> Any | None:
        """The last value stored for ``key``, however old, or None if there never was one."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            self._count("stale_served", key)
            return entry[1]

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._entries.pop(key, None)
            self._entries[key] = (self._clock(), value)
            self._count("writes", key)
            while len(self._entries) > self._max_entries:
                dropped, _ = self._entries.popitem(last=False)
                self._per_key.pop(dropped, None)
                self._count("evictions")

    def clear(self) -> None:
        """Drop every entry. The counts are kept; :meth:`reset_stats` clears those."""
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    # ---- metrics -----------------------------------------------------------------
    def record_outcome(self, source: str) -> None:
        """Count how the owning client answered one request (``cache``, ``alpha_vantage``, ``sample``…)."""
        with self._lock:
            self._outcomes[source] += 1
            now = self._wall_clock()
            self._last_outcome = (source, now)
            self._events.append((now, f"source:{source}"))

    def reset_stats(self) -> None:
        with self._lock:
            self._counts.clear()
            self._outcomes.clear()
            self._last_outcome = None
            self._per_key.clear()
            self._events.clear()
            self._started = self._wall_clock()

    def stats(self) -> dict[str, Any]:
        """A consistent snapshot of the counts, the entries and the recent events, for the dashboard."""
        with self._lock:
            now = self._clock()
            lookups = self._counts["hits"] + self._counts["misses"] + self._counts["expired"]
            keys = []
            for key in set(self._entries) | set(self._per_key):
                entry = self._entries.get(key)
                age = None if entry is None else now - entry[0]
                keys.append({
                    "key": key,
                    "stored": entry is not None,
                    "age_seconds": age,
                    "fresh": age is not None and age < self.ttl_seconds,
                    "expires_in_seconds": None if age is None else max(0.0, self.ttl_seconds - age),
                    **{c: self._per_key.get(key, Counter())[c] for c in COUNTERS if c != "evictions"},
                })
            keys.sort(key=lambda k: (-(k["hits"] + k["misses"] + k["expired"]), k["key"]))
            return {
                "name": self.name,
                "ttl_seconds": self.ttl_seconds,
                "max_entries": self._max_entries,
                "entries": len(self._entries),
                "fresh_entries": sum(1 for k in keys if k["fresh"]),
                "counts": {c: self._counts[c] for c in COUNTERS},
                "lookups": lookups,
                "hit_rate": (self._counts["hits"] / lookups) if lookups else None,
                "outcomes": dict(self._outcomes),
                "last_outcome": (None if self._last_outcome is None
                                 else {"source": self._last_outcome[0], "at": self._last_outcome[1]}),
                "keys": keys,
                "events": list(self._events),
                "since": self._started,
            }

    def _count(self, counter: str, key: str | None = None) -> None:
        """Called with the lock held."""
        self._counts[counter] += 1
        self._events.append((self._wall_clock(), counter))
        if key is not None:
            per = self._per_key.get(key)
            if per is None:
                per = self._per_key[key] = Counter()
                while len(self._per_key) > self._max_entries * 2:   # keys never stored can't grow it forever
                    self._per_key.popitem(last=False)
            per[counter] += 1


# --------------------------------------------------------------------------- the process's caches

_registry: dict[str, TTLCache] = {}
_registry_lock = threading.Lock()


def register_cache(cache: TTLCache) -> TTLCache:
    """Make ``cache`` visible to the dashboard under its name (a later one with the same name replaces it)."""
    with _registry_lock:
        _registry[cache.name] = cache
    return cache


def registered_caches() -> list[TTLCache]:
    with _registry_lock:
        return list(_registry.values())


def unregister_cache(name: str) -> None:
    with _registry_lock:
        _registry.pop(name, None)
