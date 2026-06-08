"""
Koh Santepheap Daily scraper (Khmer-language source).

Inspection date: 2026-04-28
Site:            https://kohsantepheapdaily.com.kh
Platform:        WordPress (custom theme: koh_mobile_twenty_three)
Article URLs:    https://kohsantepheapdaily.com.kh/article/<id>.html
                 — flat numeric id; the category is NOT in the URL, only in
                 the WordPress term taxonomy.
Index pagination:  /category/<slug>/page/N is broken on this theme: the
                   server always returns the same first 9 cards regardless
                   of N. The live site loads more articles via an AJAX call
                   to /wp-admin/admin-ajax.php with the action
                   ``kspg_ajax_category_load_more`` (discovered by reading
                   /wp-content/themes/koh_mobile_twenty_three/js/post_functions.min.js).
                   The endpoint returns a JSON payload
                   ``{all_post, post_items: [<html>...], paged}`` where
                   ``post_items`` is a list of 22 article cards per page.
                   We POST directly to that endpoint to harvest URLs.
Term IDs:        The category-to-term-id map below was extracted from the
                 ``const categories = [..]`` JS block on each
                 /category/<slug>/ landing page. Site categories that are
                 absent from our target taxonomy (life-social, religious,
                 tourism, important-news, ...) are intentionally not mapped.
Title:           <meta property="og:title">
Body:            div.content-text  (inside <section class="main-article-box">)
                 — a sibling of <div.single-post-content>, which only holds
                 the title, hero image, share bar, byline and a truncated
                 excerpt. The earlier version of this scraper read from
                 div.single-post-content and ended up storing the excerpt
                 (the "...truncated…" blurb) instead of the full article.
Date:            <time datetime="..."> (ISO 8601 with offset)
Language:        Khmer (km). Records are stored verbatim in Khmer; a
                 separate post-processing step (Phase 2) is responsible
                 for translation to English. Body length is gated by a
                 Khmer-character count instead of word_count(), because
                 Khmer doesn't use whitespace as a word delimiter.
robots.txt:      Disallows /wp-admin/ but explicitly allows
                 /wp-admin/admin-ajax.php (which is what we hit). All
                 article fetches are on the public site root.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone

import requests
from bs4 import BeautifulSoup

from .base_scraper import Article, BaseScraper
from .utils import USER_AGENT, clean_whitespace, fetch, polite_sleep


class KohSantepheapScraper(BaseScraper):
    SOURCE_NAME = "kohsantepheap"
    BASE_URL = "https://kohsantepheapdaily.com.kh"
    USES_SELENIUM = False
    LANGUAGE = "km"

    # Maps our normalized categories to the site's WordPress term IDs.
    # The AJAX load-more endpoint takes ``terms[]=<id>`` repeated for each
    # term in the category. Slugs are kept in CATEGORY_URL_MAP below for
    # the page-1 (server-rendered) fetch and for verify_site().
    #
    # Environment is intentionally absent: the site has no top-level
    # /category/environment — environment-adjacent stories live under the
    # life-social meta-category, which is too noisy to map cleanly here.
    CATEGORY_TERM_IDS: dict[str, list[int]] = {
        "politics":   [5],
        "economics":  [4, 425],         # site slug: money
        "sports":     [14, 255, 15, 16],
        "health":     [32, 33],
        "technology": [31, 39],
    }

    # Site-specific category landing-page paths. Values are single strings
    # (matching BaseScraper's typing) — used for the page-1 fetch and the
    # verify_site() smoke check. Pagination beyond page 1 goes via AJAX,
    # so these paths are NOT walked with /page/N suffixes.
    #
    # Iteration order matters: full_crawl.run_source walks categories in
    # dict-insertion order, so health and technology come first to fill
    # the under-represented classes before spending time on politics /
    # economics / sports (which are already over-supplied by the four
    # English-language sources).
    CATEGORY_URL_MAP: dict[str, str] = {
        "health":     "/category/health",
        "technology": "/category/technology",
        "politics":   "/category/politic",
        "economics":  "/category/money",
        "sports":     "/category/sport",
    }

    AJAX_URL = "https://kohsantepheapdaily.com.kh/wp-admin/admin-ajax.php"

    # AJAX cap — the endpoint serves 22 URLs/page so 200 pages = ~4400
    # URLs/category, comfortably above any plausible per-category budget.
    MAX_AJAX_PAGES = 200

    # Khmer text doesn't use spaces as word delimiters (whitespace separates
    # phrases or is absent entirely), so the BaseScraper.MIN_WORD_COUNT=100
    # rejects nearly every valid Khmer article. We instead require a minimum
    # number of Khmer Unicode characters in the body.
    #
    # Threshold tuning (2026-04-29):
    #   - 400  rejected ~80% of the corpus on the first run (health saved
    #          405 of 2,429; technology 57 of 1,483).
    #   - 200  rejected fewer but still cut short-form articles.
    #   - 0    keep every article that has a div.content-text body
    #          element. Per user request: article length doesn't matter,
    #          scrape every article. The remaining gates (title meta,
    #          body element present) still drop pages that fail to render
    #          or that 404 / redirect to a non-article template. Re-runs
    #          re-attempt previously rejected URLs because the resume
    #          logic only tracks saved URLs.
    MIN_BODY_KHMER_CHARS = 0

    _ARTICLE_URL_RE = re.compile(
        r"https://kohsantepheapdaily\.com\.kh/article/\d+\.html"
    )

    # Trailing-byline regex used to strip inline editor / source credits
    # that appear as plain text at the very end of an article (i.e. not
    # wrapped in a stylable element like div.reporters, so BS4 can't
    # decompose them). Articles that DO end with the ៕ end-of-section
    # marker have already been truncated above; this pass handles
    # articles that end naturally with ។» / ! / etc. and append a
    # parenthesized credit.
    #
    # ZWSP-tolerance: the site's CMS inserts U+200B between Khmer
    # syllables, so we allow an optional ZWSP between every literal
    # character of each keyword. Patterns are anchored to ``$`` and
    # consume to the end of the string, so no false-positive risk for
    # mid-article occurrences of these words.
    _ZW = "\u200b?"
    _BYLINE_TAIL_RE = re.compile(
        # leading whitespace, optional opening paren
        r"\s*\(?\s*(?:"
        # ដោយៈ        (= "By:" — Khmer colon-suffix form)
        + f"ដ{_ZW}ោ{_ZW}យ{_ZW}ៈ"
        # អត្ថបទ ដោយ ៖   (= "Article by:")
        + f"|អ{_ZW}ត{_ZW}្{_ZW}ថ{_ZW}ប{_ZW}ទ{_ZW}\\s*ដ{_ZW}ោ{_ZW}យ\\s*[\u17d6:]"
        # សរសេរ ដោយ ៖   (= "Written by:")
        + f"|ស{_ZW}រ{_ZW}ស{_ZW}េ{_ZW}រ{_ZW}\\s*ដ{_ZW}ោ{_ZW}យ\\s*[\u17d6:]"
        # កែ សម្រួល ដោយ ៖ (= "Edited by:")
        + f"|ក{_ZW}ែ{_ZW}\\s*ស{_ZW}ម{_ZW}្{_ZW}រ{_ZW}ួ{_ZW}ល{_ZW}\\s*ដ{_ZW}ោ{_ZW}យ\\s*[\u17d6:]"
        # ប្រភព (ពី)? ៖   (= "Source (from):")
        + f"|ប{_ZW}្{_ZW}រ{_ZW}ភ{_ZW}ព{_ZW}\\s*(?:ព{_ZW}ី{_ZW}\\s*)?[\u17d6:]"
        + r")[\s\S]*$",
        re.UNICODE,
    )

    @staticmethod
    def _khmer_char_count(text: str) -> int:
        # Khmer Unicode block: U+1780 .. U+17FF.
        return sum(1 for ch in text if "\u1780" <= ch <= "\u17ff")

    def _ajax_session(self, referer: str) -> requests.Session:
        s = requests.Session()
        s.headers.update({
            "User-Agent": USER_AGENT,
            "Accept-Language": "en;q=0.9, km;q=0.8",
            "X-Requested-With": "XMLHttpRequest",
            "Origin": self.BASE_URL,
            "Referer": referer,
        })
        return s

    def harvest_urls(self, category: str, max_pages: int = 100) -> list[str]:
        term_ids = self.CATEGORY_TERM_IDS.get(category)
        if not term_ids:
            return []

        landing = self.BASE_URL + self.CATEGORY_URL_MAP[category]
        session = self._ajax_session(referer=landing)

        urls: list[str] = []
        seen: set[str] = set()

        # Page 1 is server-rendered on the landing page — pull article
        # cards from there before switching to the AJAX endpoint.
        first_html = fetch(landing, session=session)
        if first_html:
            for u in self._ARTICLE_URL_RE.findall(first_html):
                if u not in seen:
                    seen.add(u)
                    urls.append(u)

        # Pages 2..N via the AJAX load-more endpoint. Bail when the server
        # returns an empty post_items list, when we add no new URLs in a
        # whole page (defensive — shouldn't happen with this endpoint),
        # or when we hit the configured ceiling.
        cap = min(max_pages, self.MAX_AJAX_PAGES)
        for page in range(2, cap + 2):
            payload = [
                ("action", "kspg_ajax_category_load_more"),
                ("paged", str(page)),
                *[("terms[]", str(t)) for t in term_ids],
                ("post-type", "post"),
            ]
            try:
                resp = session.post(self.AJAX_URL, data=payload, timeout=30)
                resp.raise_for_status()
                data = resp.json()
            except (requests.RequestException, ValueError):
                # ValueError covers JSON decode failures (the endpoint
                # occasionally returns 0 / "" on the post-last page).
                break

            items = data.get("post_items") or []
            if not items:
                break

            new_in_page = 0
            for item in items:
                for u in self._ARTICLE_URL_RE.findall(item):
                    if u not in seen:
                        seen.add(u)
                        urls.append(u)
                        new_in_page += 1
            if new_in_page == 0:
                break
            polite_sleep()

        return urls

    def extract_article(self, url: str, category: str) -> Article | None:
        html = fetch(url)
        if not html:
            return None
        soup = BeautifulSoup(html, "lxml")

        title_meta = soup.select_one("meta[property='og:title']")
        title = (
            title_meta["content"].strip()
            if title_meta and title_meta.get("content")
            else None
        )

        body_el = soup.select_one("div.content-text")
        if not (title and body_el):
            return None

        # Strip cruft (scripts, ads, social embeds, share bars,
        # related-posts blocks, breadcrumbs, image figures, author
        # byline blocks) before pulling text. div.content-text is heavy
        # with kohsa-* ad placements, <figure> blocks for inline images,
        # and a trailing "reporters" creator-box that lists the author /
        # editor names with article counts — none of which carry article
        # text we want to keep.
        for bad in (
            "script", "style", "iframe", "noscript", "figure",
            ".fb-share-button", ".fb-like", ".fb-comments",
            ".social-share", ".related-posts", ".post-meta",
            ".author-info", ".tag-list", ".breadcrumb",
            ".advertisement", ".ads-article",
            ".load-more", "#category_load_more_container",
            "[class*='kohsa-']", ".kohsa-entity-placement",
            ".reporters", ".creator-box", ".creator-in-post",
        ):
            for el in body_el.select(bad):
                el.decompose()

        body_text = clean_whitespace(body_el.get_text(" "))

        # Strip any trailing byline that follows the article's final
        # ៕ (U+17D5 KHMER SIGN BARIYOOSAN) end-of-section marker. A
        # small fraction of articles embed an editor credit inline at
        # the very end of the last <p> — e.g.
        # "៕ (កែសម្រួលដោយ ៖ បុប្ផា)" or "៕ ដោយៈ ហេង ចេស្តារ" —
        # which BS4 cannot decompose because it's plain text inside a
        # paragraph, not a styled block like div.reporters. Khmer news
        # articles on this site always end with ៕, so truncating at
        # the last occurrence is safe and idempotent. (Note: ៕ U+17D5
        # is distinct from ។ U+17D4, which is the regular Khmer full
        # stop and appears at the end of every sentence.)
        end_idx = body_text.rfind("\u17d5")
        if end_idx != -1:
            body_text = body_text[: end_idx + 1].rstrip()

        # Second pass: strip trailing byline keywords for articles that
        # do not end with ៕ (~5%). See _BYLINE_TAIL_RE for the patterns.
        body_text = self._BYLINE_TAIL_RE.sub("", body_text).rstrip()

        if self._khmer_char_count(body_text) < self.MIN_BODY_KHMER_CHARS:
            return None

        date = None
        time_el = soup.select_one("time[datetime]")
        if time_el and time_el.get("datetime"):
            date = time_el["datetime"]

        return Article(
            source=self.SOURCE_NAME,
            url=url,
            title=clean_whitespace(title),
            body=body_text,
            category=category,
            date=date,
            scraped_at=datetime.now(timezone.utc).isoformat(),
            language=self.LANGUAGE,
        )

    def verify_site(self) -> bool:
        # Probe the politics landing page — it's server-rendered and
        # always carries article cards if the site is up. We don't
        # exercise the AJAX endpoint here to keep verify_site() cheap.
        html = fetch(self.BASE_URL + self.CATEGORY_URL_MAP["politics"])
        if not html:
            return False
        return self._ARTICLE_URL_RE.search(html) is not None
