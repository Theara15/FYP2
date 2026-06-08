"""Production-scale crawl: collect the per-source article budgets.

Differences from ``scripts/smoke_test.py`` (intentional, for long runs):

1. **Append-only / resumable.**  The output file is *never* deleted.  On
   start, any existing ``data/raw/{source}.jsonl`` is read so we can
   (a) skip URLs that are already saved and (b) subtract already-saved
   articles from the per-category budget.  A multi-day run that crashes
   on hour 12 can be resumed simply by re-running the same command.

2. **Per-source budgets** matching the IMPLEMENTATION_GUIDE expected
   yields (KT 4–6k, PPP 3–5k, Cambodianess 2–3.5k, Kiripost 0.8–1.5k).
   Single global budget of ``smoke_test.py`` is too coarse here.

3. **Larger ``HARVEST_PAGES``** so URL harvesting actually exhausts each
   category index instead of stopping after 2 pages.

4. **Output path is ``data/raw/{source}.jsonl``** (no ``_smoke`` suffix)
   so ``scripts/build_corpus.py`` picks it up automatically.

5. **Per-source CLI filter** is preserved::

       python -m scripts.full_crawl                   # all 4 sources
       python -m scripts.full_crawl khmertimes        # one source
       python -m scripts.full_crawl khmertimes kiripost

   Run sources in parallel terminals (or via nohup) — they hit different
   domains, so they don't share rate limits.
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from scrapers.base_scraper import BaseScraper
from scrapers.cambodianess_scraper import CambodianessScraper
from scrapers.khmertimes_scraper import KhmerTimesScraper
from scrapers.kiripost_scraper import KiripostScraper
from scrapers.kohsantepheap_scraper import KohSantepheapScraper
from scrapers.phnompenhpost_scraper import PhnomPenhPostScraper
from scrapers.utils import polite_sleep, save_jsonl

# Per-source targets aligned with IMPLEMENTATION_GUIDE.md "Expected yield".
# These are total articles per source, distributed evenly across that
# source's CATEGORY_URL_MAP keys.  Edit before kicking off a real run.
#
# NOTE: TARGETS is the *default* per-source total used to compute an even
# split across categories.  For (source, category) pairs where the default
# split is wrong — e.g. a sole-source category that needs more, or a shared
# category that already has lots of coverage from other sources — set an
# explicit value in PER_CATEGORY_OVERRIDE below.
TARGETS: dict[str, int] = {
    "khmertimes":    5000,   # guide: 4,000–6,000
    "phnompenhpost": 4000,   # guide: 3,000–5,000
    "cambodianess":  3000,   # guide: 2,000–3,500
    "kiripost":      1500,   # guide: 800–1,500
    # Khmer-language source added 2026-04-28 to fill the health/technology
    # gap. Default split is 200/cat across 5 cats; per-category overrides
    # bias the budget toward health + technology (the under-represented
    # classes). Stored in Khmer; a separate Phase 2 step translates to
    # English before the corpus is merged with the rest.
    "kohsantepheap": 1000,
}

# (source, category) -> per-category cap that overrides the even split from
# TARGETS.  Used when a category is sole-source (raise the cap so we don't
# self-limit) or when a category is well-covered by other sources (lower the
# cap so we don't over-supply).
#
# Categories not listed here use ``TARGETS[source] / len(CATEGORY_URL_MAP)``
# (with divmod remainder distributed to the first categories).
#
# Rationale per entry:
#   - kiripost/technology   sole source for tech; default 500 capped a known
#                           ~1k+ supply.
#   - kiripost/health       secondary source (KT also covers health); default
#                           500 was undersized given the LOAD MORE fix.
#   - kiripost/economics    was held at 500 to preserve class balance vs KT and
#                           Cambodianess economics. Raised to 1500 to test the
#                           site's actual ceiling — class balance can be
#                           rebalanced downstream via re-weighting/sub-sampling.
#   - cambodianess/environment  sole source for environment; raise cap so the
#                           site's actual ceiling (whatever it is) sets the
#                           limit, not us.
#   - khmertimes/politics   leader for politics. KT serves 30 articles/page so
#                           HARVEST_PAGES=100 means up to ~3000 unique URLs;
#                           cap matches that ceiling so harvest depth (not the
#                           even-split) determines the take.
#   - khmertimes/sports     same situation as politics.
#   - phnompenhpost/*       sitemap (added 2026-04-27) replaces the broken
#                           ?page=N category-index harvest. Confirmed live
#                           supply: 459 politics URLs (/national-politics/),
#                           2862 economics URLs (/business/), 746 sports
#                           URLs (/sport/). Caps set generously above each
#                           number so harvest size, not the budget, is the
#                           limit (some URLs will 404 or be too short to keep).
#   - kohsantepheap/health, /technology  Khmer-language source added 2026-
#                           04-28 to grow the two most under-represented
#                           classes. Caps lifted on 2026-04-28 to take the
#                           full site supply (probed via the AJAX endpoint:
#                           ~2,517 health URLs, ~1,483 technology URLs).
#                           Caps are set generously above each ceiling so
#                           the site supply, not the budget, is the limit.
#                           Tail of the harvest needs HARVEST_PAGES bumped
#                           from 100 -> 130 (see comment below).
#   - kohsantepheap/politics, /economics, /sports  capped low because
#                           those categories are already over-supplied by
#                           KT / PPP / Cambodianess and we don't want to
#                           translate Khmer text we won't end up using.
PER_CATEGORY_OVERRIDE: dict[tuple[str, str], int] = {
    ("kiripost",      "technology"):  2500,
    ("kiripost",      "health"):      1500,
    ("kiripost",      "economics"):   1500,
    ("cambodianess",  "environment"): 2500,
    ("khmertimes",    "politics"):    3000,
    ("khmertimes",    "sports"):      3000,
    ("phnompenhpost", "politics"):     500,
    ("phnompenhpost", "economics"):   3000,
    ("phnompenhpost", "sports"):       800,
    ("kohsantepheap", "health"):      3000,   # site supply ~2,517 — uncapped
    ("kohsantepheap", "technology"):  2000,   # site supply ~1,483 — uncapped
    ("kohsantepheap", "politics"):     200,
    ("kohsantepheap", "economics"):    200,
    ("kohsantepheap", "sports"):       200,
}

# Walk this many index pages per category when harvesting URLs.  Most
# scrapers break out early when a page returns no new cards, so this is
# an upper bound, not a fixed cost. Bumped 50 -> 100 on 2026-04-26 so that
# KhmerTimes politics/sports (which were hitting the 50-page cap with 1500
# URLs harvested) can dig deeper. Bumped 100 -> 130 on 2026-04-28 so that
# kohsantepheap/health (probed at ~2,517 URLs, exhausted at ~115 pages of
# 22 articles each) is fully harvested instead of clipped at ~2,200. Other
# scrapers break out long before this limit, so the increase is
# effectively no-op for them.
HARVEST_PAGES = 130

SCRAPERS: list[BaseScraper] = [
    KhmerTimesScraper(),        # pure requests — fastest, run first
    PhnomPenhPostScraper(),     # requests (Selenium fallback if needed)
    CambodianessScraper(),      # requests (was Selenium under Cloudflare)
    KohSantepheapScraper(),     # requests + AJAX load-more (Khmer-language)
    KiripostScraper(),          # Selenium + infinite scroll — slowest
]


def budget_per_category(total: int, n_cats: int) -> list[int]:
    """Evenly distribute ``total`` articles across ``n_cats`` categories."""
    if n_cats == 0:
        return []
    base, extra = divmod(total, n_cats)
    return [base + (1 if i < extra else 0) for i in range(n_cats)]


def load_existing(out_path: Path) -> tuple[set[str], Counter]:
    """Return (set of URLs already saved, per-category counts) for resume."""
    seen_urls: set[str] = set()
    by_cat: Counter = Counter()
    if not out_path.exists():
        return seen_urls, by_cat
    for line in out_path.open(encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        url = r.get("url")
        cat = r.get("category")
        if url:
            seen_urls.add(url)
        if cat:
            by_cat[cat] += 1
    return seen_urls, by_cat


def run_source(scraper: BaseScraper) -> None:
    name = scraper.SOURCE_NAME
    target = TARGETS.get(name, 0)
    if target <= 0:
        print(f"\n=== {name} ===  (no TARGETS entry; skipping)", flush=True)
        return

    out_path = Path(f"data/raw/{name}.jsonl")
    seen_urls, existing_by_cat = load_existing(out_path)

    categories = list(scraper.CATEGORY_URL_MAP.keys())
    defaults = budget_per_category(target, len(categories))
    # Apply per-(source, category) overrides on top of the even-split default.
    plan: dict[str, int] = {
        cat: PER_CATEGORY_OVERRIDE.get((name, cat), defaults[i])
        for i, cat in enumerate(categories)
    }
    overrides_used = {cat: plan[cat] for cat in categories if (name, cat) in PER_CATEGORY_OVERRIDE}

    print(
        f"\n=== {name} ===  target={target}  plan={plan}  "
        f"overrides={overrides_used}  "
        f"already_saved={dict(existing_by_cat)}  out={out_path}",
        flush=True,
    )

    started = time.time()
    new_total = 0

    for category in categories:
        want = plan[category]
        already = existing_by_cat.get(category, 0)
        remaining = max(0, want - already)
        if remaining == 0:
            print(
                f"[{name}/{category}] already at budget "
                f"({already}/{want}); skipping",
                flush=True,
            )
            continue

        print(
            f"[{name}/{category}] need {remaining} more "
            f"(have {already}/{want}); harvesting up to "
            f"{HARVEST_PAGES} pages",
            flush=True,
        )
        try:
            urls = scraper.harvest_urls(category, max_pages=HARVEST_PAGES)
        except Exception as e:
            print(f"[{name}/{category}] harvest FAILED: {e}", flush=True)
            traceback.print_exc()
            continue
        # Skip URLs already saved on a prior run (resume).
        fresh = [u for u in urls if u not in seen_urls]
        print(
            f"[{name}/{category}] harvested {len(urls)} URLs "
            f"({len(fresh)} new after dedup)",
            flush=True,
        )
        if not fresh:
            continue

        saved_in_cat = 0
        for url in fresh:
            if saved_in_cat >= remaining:
                break
            try:
                art = scraper.extract_article(url, category)
            except Exception as e:
                print(
                    f"[{name}/{category}] extract FAILED for {url}: {e}",
                    flush=True,
                )
                continue
            if art is None:
                # Mark as seen so we don't keep retrying broken URLs.
                seen_urls.add(url)
                polite_sleep()
                continue
            save_jsonl([asdict(art)], out_path)
            seen_urls.add(url)
            saved_in_cat += 1
            new_total += 1
            print(
                f"[{name}/{category}] saved "
                f"{already + saved_in_cat}/{want}: {art.title[:80]}",
                flush=True,
            )
            polite_sleep()

        print(
            f"[{name}/{category}] done: +{saved_in_cat} new "
            f"(total {already + saved_in_cat}/{want})",
            flush=True,
        )

    elapsed = time.time() - started
    print(
        f"=== {name} done: +{new_total} new articles in {elapsed:.0f}s "
        f"({elapsed/60:.1f} min) -> {out_path}",
        flush=True,
    )


def main() -> int:
    wanted = set(sys.argv[1:])
    if wanted:
        unknown = wanted - {s.SOURCE_NAME for s in SCRAPERS}
        if unknown:
            print(f"unknown source(s): {sorted(unknown)}", file=sys.stderr)
            return 2

    for s in SCRAPERS:
        if wanted and s.SOURCE_NAME not in wanted:
            continue
        try:
            run_source(s)
        except KeyboardInterrupt:
            print(f"\n[{s.SOURCE_NAME}] interrupted by user", flush=True)
            return 130
        except Exception as e:
            print(f"[{s.SOURCE_NAME}] FATAL: {e}", flush=True)
            traceback.print_exc()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
