"""One-off rescrape: re-extract kohsantepheap article bodies in place.

Reads the URL+category pairs from ``data/raw/kohsantepheap.jsonl.bak``
(the snapshot taken immediately before the body-selector fix) and
re-fetches each one through the updated
:class:`KohSantepheapScraper.extract_article` so the saved record
carries the full ``div.content-text`` body instead of the truncated
excerpt the previous selector pulled from ``div.single-post-content``.

Append-only / resumable
-----------------------
Output goes to ``data/raw/kohsantepheap.jsonl``.  On start, any URLs
already present there are skipped, so a multi-hour run that crashes or
is killed mid-way can be resumed simply by re-running this script.

Usage
-----
::

    python -m scripts.rescrape_kohsantepheap

The polite-sleep policy (3–5 s between fetches) is unchanged from the
main scraper, so expect roughly ``len(input) * 4s`` of wall time.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

from scrapers.kohsantepheap_scraper import KohSantepheapScraper
from scrapers.utils import polite_sleep, save_jsonl

INPUT_PATH = Path("data/raw/kohsantepheap.jsonl.bak")
OUTPUT_PATH = Path("data/raw/kohsantepheap.jsonl")


def load_input(path: Path) -> list[tuple[str, str]]:
    """Return [(url, category), ...] preserving original ordering."""
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            url = r.get("url")
            cat = r.get("category")
            if not url or not cat or url in seen:
                continue
            seen.add(url)
            pairs.append((url, cat))
    return pairs


def load_already_saved(path: Path) -> set[str]:
    if not path.exists():
        return set()
    saved: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            url = r.get("url")
            if url:
                saved.add(url)
    return saved


def main() -> int:
    if not INPUT_PATH.exists():
        print(f"input not found: {INPUT_PATH}", flush=True)
        return 2

    pairs = load_input(INPUT_PATH)
    saved = load_already_saved(OUTPUT_PATH)
    todo = [(u, c) for u, c in pairs if u not in saved]

    print(
        f"input={len(pairs)} URLs  already_saved={len(saved)}  "
        f"to_extract={len(todo)}  out={OUTPUT_PATH}",
        flush=True,
    )
    if not todo:
        print("nothing to do", flush=True)
        return 0

    scraper = KohSantepheapScraper()
    started = time.time()
    n_ok = 0
    n_fail = 0

    for i, (url, category) in enumerate(todo, start=1):
        try:
            art = scraper.extract_article(url, category)
        except Exception as e:
            print(f"[{i}/{len(todo)}] EXC {url}: {e}", flush=True)
            n_fail += 1
            polite_sleep()
            continue

        if art is None:
            n_fail += 1
            print(f"[{i}/{len(todo)}] DROP {url}", flush=True)
            polite_sleep()
            continue

        save_jsonl([asdict(art)], OUTPUT_PATH)
        n_ok += 1

        if i % 25 == 0 or i == len(todo):
            elapsed = time.time() - started
            rate = i / elapsed if elapsed > 0 else 0.0
            remaining = (len(todo) - i) / rate if rate > 0 else 0
            print(
                f"[{i}/{len(todo)}] ok={n_ok} fail={n_fail}  "
                f"{rate:.2f} art/s  eta={remaining/60:.1f} min",
                flush=True,
            )

        polite_sleep()

    elapsed = time.time() - started
    print(
        f"done: ok={n_ok} fail={n_fail} in {elapsed:.0f}s "
        f"({elapsed/60:.1f} min) -> {OUTPUT_PATH}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
