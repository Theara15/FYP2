"""Merge per-source JSONL scraper outputs into one deduplicated corpus.

Reads every ``*.jsonl`` file under ``data/raw/`` (skipping the combined
output file itself), drops duplicates by URL and by content hash, enforces
the minimum-word-count floor, and writes the survivors to
``data/raw/combined_corpus.jsonl``. Prints a by-category and by-source
report when finished.
"""

import json
from collections import Counter
from pathlib import Path

from scrapers.utils import content_hash

RAW_DIR = Path("data/raw")
OUT = Path("data/raw/combined_corpus.jsonl")
MIN_WORDS = 100

seen_hashes: set[str] = set()
seen_urls: set[str] = set()
kept, dropped = [], Counter()

for jsonl in RAW_DIR.glob("*.jsonl"):
    if jsonl.name == OUT.name:
        continue
    for line in jsonl.open(encoding="utf-8"):
        r = json.loads(line)
        if r["url"] in seen_urls:
            dropped["duplicate_url"] += 1
            continue
        h = content_hash(r["title"], r["body"])
        if h in seen_hashes:
            dropped["duplicate_content"] += 1
            continue
        if len(r["body"].split()) < MIN_WORDS:
            dropped["too_short"] += 1
            continue
        if not r.get("category"):
            dropped["missing_category"] += 1
            continue
        seen_urls.add(r["url"])
        seen_hashes.add(h)
        kept.append(r)

OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", encoding="utf-8") as f:
    for r in kept:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"Kept: {len(kept)}")
print(f"Dropped: {dict(dropped)}")
by_category = Counter(r["category"] for r in kept)
by_source   = Counter(r["source"] for r in kept)
print("By category:", dict(by_category))
print("By source:",   dict(by_source))
