"""Minimal stdlib client for the public Hugging Face datasets-server REST API.

Collection-side helper only. It is never imported by the training pipeline.
"""
from __future__ import annotations
import json, random, threading, time, urllib.error, urllib.parse, urllib.request

BASE = "https://datasets-server.huggingface.co"
UA = {"User-Agent": "budgetmind-sprint4-collector"}


_LOCK = threading.Lock()
_LAST = [0.0]
MIN_GAP = 0.6   # seconds between requests (global) to stay under the public rate limit


def _throttle():
    with _LOCK:
        wait = _LAST[0] + MIN_GAP - time.time()
        if wait > 0:
            time.sleep(wait)
        _LAST[0] = time.time()


def _get(url: str, tries: int = 10) -> dict:
    last = None
    for k in range(tries):
        _throttle()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
            if e.code in (404, 422):
                break
            if e.code == 429:
                ra = e.headers.get("Retry-After")
                time.sleep(float(ra) if ra and ra.isdigit() else 15 + 10 * k)
            else:
                time.sleep(3 + 4 * k)
        except Exception as e:  # network hiccup
            last = str(e)[:80]
            time.sleep(3 + 4 * k)
    raise RuntimeError(f"GET failed {last}: {url[:160]}")


def _q(**kw) -> str:
    return urllib.parse.urlencode({k: v for k, v in kw.items() if v is not None})


def num_rows(ds: str, config: str, split: str) -> int:
    d = _get(f"{BASE}/size?{_q(dataset=ds)}")
    for s in d["size"]["splits"]:
        if s["config"] == config and s["split"] == split:
            return int(s["num_rows"])
    raise KeyError((ds, config, split))


def rows(ds: str, config: str, split: str, offset: int, length: int = 100) -> list[dict]:
    d = _get(f"{BASE}/rows?{_q(dataset=ds, config=config, split=split, offset=offset, length=length)}")
    return [x["row"] for x in d["rows"]]


def search(ds: str, config: str, split: str, query: str, offset: int = 0, length: int = 100):
    d = _get(f"{BASE}/search?{_q(dataset=ds, config=config, split=split, query=query, offset=offset, length=length)}")
    return [x["row"] for x in d["rows"]], int(d.get("num_rows_total", 0))


def where(ds: str, config: str, split: str, clause: str, offset: int = 0, length: int = 100):
    d = _get(f"{BASE}/filter?{_q(dataset=ds, config=config, split=split, where=clause, offset=offset, length=length)}")
    return [x["row"] for x in d["rows"]], int(d.get("num_rows_total", 0))


def sample_blocks(ds: str, config: str, split: str, n_blocks: int, seed: int, length: int = 100) -> list[dict]:
    """Rows from n_blocks random, non-overlapping windows (seeded, reproducible)."""
    n = num_rows(ds, config, split)
    rng = random.Random(seed)
    nb = max(1, n // length)
    starts = sorted(rng.sample(range(nb), min(n_blocks, nb)))
    out: list[dict] = []
    for b in starts:
        out.extend(rows(ds, config, split, b * length, min(length, n - b * length)))
    return out


def paged_search(ds, config, split, query, max_rows=600, page=100):
    out, off, total = [], 0, None
    while True:
        r, total = search(ds, config, split, query, off, page)
        out.extend(r)
        off += page
        if not r or off >= total or len(out) >= max_rows:
            return out[:max_rows], total


def paged_where(ds, config, split, clause, max_rows=600, page=100):
    out, off, total = [], 0, None
    while True:
        r, total = where(ds, config, split, clause, off, page)
        out.extend(r)
        off += page
        if not r or off >= total or len(out) >= max_rows:
            return out[:max_rows], total


def configs(ds: str) -> list[str]:
    d = _get(f"{BASE}/splits?{_q(dataset=ds)}")
    seen = []
    for x in d["splits"]:
        if x["config"] not in seen:
            seen.append(x["config"])
    return seen
