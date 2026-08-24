"""
cache_manager.py

Simple disk-based JSON cache for analysis results, keyed by an MD5 hash of
the parameters that produced them (hostname, time window, and any extra
params such as anomaly mode). Cache files live under `.cache/` (gitignored)
and expire after a configurable TTL.

Because everything in this project is synthetically generated on demand,
the TTL is intentionally short (default 10 minutes) -- there is no real
infrastructure data here worth caching for long; the cache exists purely
to demonstrate the pattern and to avoid re-calling the AI API on every
Streamlit rerun for the same inputs.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

CACHE_DIR = Path(".cache")
DEFAULT_TTL_SECONDS = 10 * 60  # 10 minutes


def _ensure_cache_dir() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


def make_cache_key(hostname: str, window: str, **params: Any) -> str:
    """Build a deterministic MD5 cache key from hostname + window + params."""
    payload = {"hostname": hostname, "window": window, **params}
    serialized = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.md5(serialized.encode("utf-8")).hexdigest()


def _cache_path(key: str) -> Path:
    return CACHE_DIR / f"{key}.json"


def get(key: str, ttl_seconds: int = DEFAULT_TTL_SECONDS) -> Optional[Dict]:
    """Return the cached value for `key` if present and not expired."""
    path = _cache_path(key)
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            envelope = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None

    stored_at = envelope.get("_cached_at", 0)
    if time.time() - stored_at > ttl_seconds:
        return None
    return envelope.get("data")


def set(key: str, data: Dict) -> None:
    """Store `data` under `key`, stamped with the current time."""
    _ensure_cache_dir()
    envelope = {"_cached_at": time.time(), "data": data}
    path = _cache_path(key)
    tmp_path = path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(envelope, f, default=str)
    os.replace(tmp_path, path)


def clear() -> int:
    """Delete all cached entries. Returns the number of files removed."""
    if not CACHE_DIR.exists():
        return 0
    count = 0
    for path in CACHE_DIR.glob("*.json"):
        try:
            path.unlink()
            count += 1
        except OSError:
            pass
    return count


def cache_size() -> int:
    """Return the number of currently cached entries (expired or not)."""
    if not CACHE_DIR.exists():
        return 0
    return len(list(CACHE_DIR.glob("*.json")))
