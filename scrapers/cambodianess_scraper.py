"""
Cambodianess scraper.

Inspection date: 2026-04-25
Cloudflare:      Rocket Loader present but plain ``requests`` returns fully
                 rendered HTML for both index and article pages (~136 KB with
                 all article links visible). Selenium is NOT required. Kept
                 as an option via ``USES_SELENIUM`` if the site re-enables
                 JS challenges later.
Category index:  /<category>   (NOT /category/<category>)
Article URL:     /article/<slug>
Card link:       a[href*='/article/']   (39 links on a fresh /politics page)
Title:           h2#article-title   (with og:title fallback)
Body:            div#article-description
Pagination:      ?page=N accepted — works but each page overlaps heavily;
                 stop when no new URLs appear.
"""

from datetime import datetime, timezone

from bs4 import BeautifulSoup

from .base_scraper import Article, BaseScraper
from .utils import clean_whitespace, fetch, polite_sleep, word_count


class CambodianessScraper(BaseScraper):
    SOURCE_NAME = "cambodianess"
    BASE_URL = "https://cambodianess.com"
    USES_SELENIUM = False
    CATEGORY_URL_MAP = {
        "politics":    "/politics",
        "economics":   "/economics",
        "environment": "/environment",
        # "technology":  "/tech",
        "sports":      "/sports",
        # health / sports sections not available on this site
    }

    CARD_LINK_SELECTOR = "a[href*='/article/']"
    TITLE_SELECTOR     = "h2#article-title"
    TITLE_FALLBACK     = "meta[property='og:title']"
    BODY_SELECTOR      = "div#article-description"
    DATE_SELECTOR      = "meta[property='article:published_time']"
    EXCLUDE_IN_BODY    = [
        "div.related", "div.share-buttons", "aside",
        "figure figcaption", "script", "style",
    ]

    def harvest_urls(self, category: str, max_pages: int = 10) -> list[str]:
        path = self.CATEGORY_URL_MAP[category]
        urls: set[str] = set()
        for page in range(1, max_pages + 1):
            index_url = f"{self.BASE_URL}{path}" if page == 1 else f"{self.BASE_URL}{path}?page={page}"
            html = fetch(index_url)
            if not html:
                break
            soup = BeautifulSoup(html, "lxml")
            before = len(urls)
            for a in soup.select(self.CARD_LINK_SELECTOR):
                href = a.get("href", "")
                if href.startswith("/article/"):
                    href = self.BASE_URL + href
                if href.startswith(self.BASE_URL + "/article/"):
                    urls.add(href.split("?")[0].split("#")[0])
            if len(urls) == before:
                break
            polite_sleep()
        return sorted(urls)

    def extract_article(self, url: str, category: str) -> Article | None:
        html = fetch(url)
        if not html:
            return None
        soup = BeautifulSoup(html, "lxml")

        title_el = soup.select_one(self.TITLE_SELECTOR)
        title = clean_whitespace(title_el.get_text()) if title_el else None
        if not title:
            og = soup.select_one(self.TITLE_FALLBACK)
            title = clean_whitespace(og.get("content", "")) if og else None
        body_el = soup.select_one(self.BODY_SELECTOR)
        if not (title and body_el):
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
            title=title,
            body=body_text,
            category=category,
            date=date,
            scraped_at=datetime.now(timezone.utc).isoformat(),
        )

    def verify_site(self) -> bool:
        html = fetch(self.BASE_URL + self.CATEGORY_URL_MAP["politics"])
        if not html:
            return False
        soup = BeautifulSoup(html, "lxml")
        return len(soup.select(self.CARD_LINK_SELECTOR)) > 0
