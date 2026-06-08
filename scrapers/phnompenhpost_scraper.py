"""
Phnom Penh Post scraper.

Inspection date: 2026-04-25
Platform:        WordPress (custom Bunyad-style theme)
Card:            article                          (index page, ~32/page)
Card link:       h2 a                             (first anchor inside article's h2)
Title:           h1
Body:            div.entry-content
Date:            meta[property='article:published_time']
Pagination:      The /category/<slug>/ index does NOT paginate — server-side
                 ?page=N returns the same HTML (pagination is JS-driven on
                 the live site), so a category-index harvest caps out at
                 ~10–400 URLs depending on category. To get full coverage we
                 instead consume the WordPress sitemap index at /sitemap.xml,
                 which lists every published post (~8.6k URLs across 102
                 post-sitemap{N}.xml shards) and lets us filter by section
                 slug. (Inspection 2026-04-27.)
Base URL:        https://phnompenhpost.com   (www. redirects here)
"""

import re
from datetime import datetime, timezone

from bs4 import BeautifulSoup

from .base_scraper import Article, BaseScraper
from .utils import clean_whitespace, fetch, polite_sleep, word_count


class PhnomPenhPostScraper(BaseScraper):
    SOURCE_NAME = "phnompenhpost"
    BASE_URL = "https://phnompenhpost.com"
    USES_SELENIUM = False

    # Section slugs (from PPP's permalink structure) used to filter sitemap
    # entries down to one of our target categories. Each value is a list so
    # categories spanning multiple URL slugs (e.g. older hyphenated pattern
    # vs. newer slash-separated pattern) can include both. Counts verified
    # in the sitemap on 2026-04-27.
    CATEGORY_URL_MAP: dict[str, list[str]] = {                   # noqa: type override of base str->str
        "politics":  ["/national-politics/"],                    # 262 URLs
        "economics": ["/business/"],                             # 1351 URLs
        "sports":    ["/sport/"],                                # 334 URLs
        # "health" sourced from food-drink lifestyle subsection.
        # Both URL slug patterns coexist on PPP — keep both.
        "health":    ["/lifestyle/food-drink/", "/lifestyle-food-drink/"],  # 3 + 17 URLs
    }

    SITEMAP_INDEX_URL = "https://phnompenhpost.com/sitemap.xml"
    _LOC_RE = re.compile(r"<loc>([^<]+)</loc>")

    ARTICLE_CARD_SELECTOR = "article"
    CARD_LINK_SELECTOR    = "h2 a, a.image-link"
    TITLE_SELECTOR        = "h1"
    BODY_SELECTOR         = "div.entry-content"
    DATE_SELECTOR         = "meta[property='article:published_time']"
    EXCLUDE_IN_BODY       = [
        "div.ad-container", "div.related-articles", "div.social-share",
        "figure figcaption", "script", "style",
        "div.tts-widget", "div.listen-article",   # "Listen to this article" AI voice widget
    ]

    def _fetch_all_sitemap_urls(self) -> list[str]:
        """Fetch every article URL from PPP's sitemap index, cached per
        instance so repeated harvest_urls() calls don't refetch."""
        if hasattr(self, "_sitemap_urls_cache"):
            return self._sitemap_urls_cache
        index_html = fetch(self.SITEMAP_INDEX_URL)
        if not index_html:
            self._sitemap_urls_cache = []
            return self._sitemap_urls_cache
        sub_sitemaps = [
            u for u in self._LOC_RE.findall(index_html)
            if "post-sitemap" in u and u.endswith(".xml")
        ]
        urls: set[str] = set()
        for sm_url in sub_sitemaps:
            sm_html = fetch(sm_url)
            if not sm_html:
                continue
            for u in self._LOC_RE.findall(sm_html):
                if u.startswith(self.BASE_URL):
                    urls.add(u.split("?")[0].split("#")[0])
            polite_sleep()
        self._sitemap_urls_cache = sorted(urls)
        return self._sitemap_urls_cache

    def harvest_urls(self, category: str, max_pages: int = 5) -> list[str]:
        # ``max_pages`` is unused: the sitemap exposes the full URL list in
        # one shot, so there's nothing to paginate over.
        prefixes = self.CATEGORY_URL_MAP.get(category, [])
        if not prefixes:
            return []
        markers = [self.BASE_URL + p for p in prefixes]
        all_urls = self._fetch_all_sitemap_urls()
        return [u for u in all_urls if any(u.startswith(m) for m in markers)]

    def extract_article(self, url: str, category: str) -> Article | None:
        html = fetch(url)
        if not html:
            return None
        soup = BeautifulSoup(html, "lxml")

        title_el = soup.select_one(self.TITLE_SELECTOR)
        body_el  = soup.select_one(self.BODY_SELECTOR)
        if not (title_el and body_el):
            return None

        for bad in self.EXCLUDE_IN_BODY:
            for el in body_el.select(bad):
                el.decompose()

        body_text = clean_whitespace(body_el.get_text(" "))
        if word_count(body_text) < self.MIN_WORD_COUNT:
            return None

        date = None
        date_meta = soup.select_one(self.DATE_SELECTOR)
        if date_meta and date_meta.get("content"):
            date = date_meta["content"]

        return Article(
            source=self.SOURCE_NAME,
            url=url,
            title=clean_whitespace(title_el.get_text()),
            body=body_text,
            category=category,
            date=date,
            scraped_at=datetime.now(timezone.utc).isoformat(),
        )

    def verify_site(self) -> bool:
        html = fetch(self.BASE_URL + self.CATEGORY_URL_MAP["economics"][0])
        if not html:
            return False
        soup = BeautifulSoup(html, "lxml")
        return len(soup.select(self.ARTICLE_CARD_SELECTOR)) > 0
