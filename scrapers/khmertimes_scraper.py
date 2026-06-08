"""
Khmer Times scraper.

Inspection date: 2026-04-25
Platform:        WordPress (Noozbeat theme)
Card:            article.post                     (index page, 30/page)
Card link:       h2.item-title a                  (title anchor inside card)
Title:           h2.entry-title                   (h1 on the page is the site logo!)
Body:            div.entry-content
Date:            meta[property='article:published_time']
Pagination:      URL-based /category/<name>/page/N/  — no Selenium needed
"""

from datetime import datetime, timezone

from bs4 import BeautifulSoup

from .base_scraper import Article, BaseScraper
from .utils import clean_whitespace, fetch, polite_sleep, word_count


class KhmerTimesScraper(BaseScraper):
    SOURCE_NAME = "khmertimes"
    BASE_URL = "https://www.khmertimeskh.com"
    USES_SELENIUM = False
    CATEGORY_URL_MAP = {
        "politics":    "/category/national/",
        "economics":   "/category/business/",
        "health":      "/category/health/",
        "sports":      "/category/sports/",
    #  "technology":  "/category/tech/",
    #    "environment": "/category/environment/",
    }

    # Selectors verified 2026-04-25 on the live Noozbeat theme
    CARD_SELECTOR      = "article.post"
    CARD_LINK_SELECTOR = "h2.item-title a"
    TITLE_SELECTOR     = "h2.entry-title"
    BODY_SELECTOR      = "div.entry-content"
    DATE_SELECTOR      = "meta[property='article:published_time']"
    EXCLUDE_IN_BODY    = [
        "div.sharedaddy", "div.jp-relatedposts", "div.code-block",
        "div.wp-block-embed", "figure.wp-caption", "script", "style",
        "div.td-post-sharing", "div.td-related-posts",
        "div.rp4wp-related-posts",   # WP "Related Posts for WordPress" plugin block
        "div.entry-navigation",
        "div.telegram-banner", "a[href*='t.me/']",
    ]

    def harvest_urls(self, category: str, max_pages: int = 50) -> list[str]:
        path = self.CATEGORY_URL_MAP[category]
        urls: set[str] = set()
        for page in range(1, max_pages + 1):
            index_url = f"{self.BASE_URL}{path}" if page == 1 else f"{self.BASE_URL}{path}page/{page}/"
            html = fetch(index_url)
            if not html:
                break
            soup = BeautifulSoup(html, "lxml")
            cards = soup.select(self.CARD_SELECTOR)
            if not cards:
                break
            found_on_page = False
            for card in cards:
                a = card.select_one(self.CARD_LINK_SELECTOR)
                if a and a.get("href", "").startswith(self.BASE_URL):
                    urls.add(a["href"].split("?")[0])
                    found_on_page = True
            if not found_on_page:
                break
            polite_sleep()
        return sorted(urls)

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
        date_meta = soup.select_one("meta[property='article:published_time']")
        if date_meta and date_meta.get("content"):
            date = date_meta["content"]
        else:
            date_el = soup.select_one("time.entry-date")
            if date_el:
                date = date_el.get("datetime") or clean_whitespace(date_el.get_text())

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
        html = fetch(self.BASE_URL + self.CATEGORY_URL_MAP["economics"])
        if not html:
            return False
        soup = BeautifulSoup(html, "lxml")
        return len(soup.select(self.CARD_SELECTOR)) > 0
