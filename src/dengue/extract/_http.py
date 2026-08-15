"""
Tiny caching HTTP layer shared by the three extractors.

Upstream payloads are written to ``data/cache/`` keyed by URL hash, so a second
``make data`` run costs nothing and a flaky federal endpoint does not force you
to restart the whole extraction. The cache is gitignored; deleting it simply
forces a fresh pull.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from dengue.config import CACHE

# Federal endpoints reject the default urllib agent often enough to be worth
# setting explicitly.
USER_AGENT = (
    "dengue-outbreak-predictor/1.0 "
    "(research project; https://github.com/nithya-ganesan273/dengue-outbreak-predictor)"
)

TIMEOUT = 120
RETRIES = 3
BACKOFF = 3.0


def _cache_path(url: str, suffix: str) -> object:
    digest = hashlib.sha256(url.encode()).hexdigest()[:16]
    return CACHE / f"{digest}{suffix}"


def fetch(url: str, *, suffix: str = ".bin", use_cache: bool = True) -> bytes:
    """GET ``url``, returning raw bytes, with on-disk caching and retries."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = _cache_path(url, suffix)
    if use_cache and path.exists() and path.stat().st_size > 0:
        return path.read_bytes()

    last: Exception | None = None
    for attempt in range(1, RETRIES + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                payload = response.read()
            path.write_bytes(payload)
            return payload
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = exc
            if attempt < RETRIES:
                time.sleep(BACKOFF * attempt)
    raise RuntimeError(f"failed to fetch {url} after {RETRIES} attempts: {last}")


def fetch_text(url: str, *, encoding: str = "utf-8", use_cache: bool = True) -> str:
    return fetch(url, suffix=".txt", use_cache=use_cache).decode(encoding, "replace")


def socrata(dataset: str, params: dict[str, Any], *, use_cache: bool = True) -> list[dict]:
    """Query a data.cdc.gov Socrata resource and return the decoded rows."""
    url = f"https://data.cdc.gov/resource/{dataset}.json?" + urllib.parse.urlencode(params)
    return json.loads(fetch(url, suffix=".json", use_cache=use_cache))
