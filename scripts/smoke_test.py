"""Smoke-test runner: collect up to ~10 articles per source.

Distributes the 10-article budget across each source's available categories
and writes one JSONL per source under ``data/raw/``. Intended for quick
end-to-end validation of the scraper scaffold, not production harvesting.
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

from scrapers.base_scraper import BaseScraper
from scrapers.cambodianess_scraper import CambodianessScraper
from scrapers.khmertimes_scraper import KhmerTimesScraper
from scrapers.kiripost_scraper import KiripostScraper
from scrapers.phnompenhpost_scraper import PhnomPenhPostScraper
from scrapers.utils import polite_sleep, save_jsonl

ARTICLES_PER_SOURCE = 10
HARVEST_PAGES = 2  # keep tiny for smoke test

SCRAPERS: list[BaseScraper] = [
    KhmerTimesScraper(),        # pure requests (fastest)
    PhnomPenhPostScraper(),     # Selenium harvest + requests extract
    CambodianessScraper(),      # Selenium (Cloudflare)
    KiripostScraper(),          # Selenium (infinite scroll)
]


def budget_per_category(total: int, n_cats: int) -> list[int]:
    """Evenly distribute ``total`` articles across ``n_cats`` categories."""
    base, extra = divmod(total, n_cats)
    return [base + (1 if i < extra else 0) for i in range(n_cats)]


def run_source(scraper: BaseScraper) -> None:
    name = scraper.SOURCE_NAME
    out_path = Path(f"data/raw/{name}_smoke.jsonl")
    if out_path.exists():
        out_path.unlink()

    categories = list(scraper.CATEGORY_URL_MAP.keys())
    per_cat = budget_per_category(ARTICLES_PER_SOURCE, len(categories))
    print(f"\n=== {name} ===  budget: {dict(zip(categories, per_cat))}", flush=True)

    total_saved = 0
    started = time.time()
    for category, want in zip(categories, per_cat):
        if want == 0:
            continue
        print(f"[{name}/{category}] harvesting URLs (max_pages={HARVEST_PAGES})", flush=True)
        try:
            urls = scraper.harvest_urls(category, max_pages=HARVEST_PAGES)
        except Exception as e:
            print(f"[{name}/{category}] harvest FAILED: {e}", flush=True)
            traceback.print_exc()
            continue
        print(f"[{name}/{category}] harvested {len(urls)} URLs", flush=True)
        if not urls:
            continue

        saved_in_cat = 0
        for url in urls:
            if saved_in_cat >= want:
                break
            try:
                art = scraper.extract_article(url, category)
            except Exception as e:
                print(f"[{name}/{category}] extract FAILED for {url}: {e}", flush=True)
                continue
            if art is None:
                print(f"[{name}/{category}] skip (no article): {url}", flush=True)
                polite_sleep()
                continue
            save_jsonl([asdict(art)], out_path)
            saved_in_cat += 1
            total_saved += 1
            print(f"[{name}/{category}] saved {saved_in_cat}/{want}: {art.title[:80]}", flush=True)
            polite_sleep()

    print(f"=== {name} done: {total_saved} articles in {time.time()-started:.0f}s -> {out_path}", flush=True)


def main() -> int:
    wanted = set(sys.argv[1:])  # optional source-name filter: python -m scripts.smoke_test khmertimes
    for s in SCRAPERS:
        if wanted and s.SOURCE_NAME not in wanted:
            continue
        try:
            run_source(s)
        except Exception as e:
            print(f"[{s.SOURCE_NAME}] FATAL: {e}", flush=True)
            traceback.print_exc()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
