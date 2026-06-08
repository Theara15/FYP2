"""Shared utilities used by every source-specific scraper.

Includes polite-delay helpers, HTTP fetching with a research User-Agent,
content-hash deduplication, text cleaning and JSONL persistence.
"""

import hashlib
import json
import random
import re
import time
from pathlib import Path

import requests

USER_AGENT = "PIU-MIS-FYP-2026-Research/1.0 (academic; contact: <your email>)"


def polite_sleep():
    """3–5 sec randomized delay between requests (Section 2.6 ethics)."""
    time.sleep(random.uniform(3.0, 5.0))


def fetch(url: str, session: requests.Session | None = None, timeout: int = 30) -> str | None:
    s = session or requests.Session()
    s.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "en;q=0.9"})
    try:
        r = s.get(url, timeout=timeout)
        r.raise_for_status()
        return r.text
    except requests.RequestException:
        return None


def content_hash(title: str, body: str) -> str:
    """Dedup hash: normalized title + first 200 chars of body."""
    key = (title.lower().strip() + "|" + body[:200].lower().strip())
    return hashlib.sha256(key.encode()).hexdigest()


def clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def word_count(text: str) -> int:
    return len(text.split())


def save_jsonl(records: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
