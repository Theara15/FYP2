"""
Kiripost scraper.

Inspection date: 2026-04-25
Rendering:       Fully JS-rendered (Next.js + Material-UI). Raw HTML is
                 empty of content until the client bundle executes. Selenium
                 is mandatory for both URL harvest and article extraction.
Topic taxonomy:  /topics/<topic>   — limited to Business, Tech, Lifestyle,
                                      Education, Health, Travel, Videos
Article URL:     /stories/<slug>
Card link:       a[href*='/stories/']   (stable)
Title:           meta[property='og:title']   (Material-UI hides a real h1)
Body:            aggregate <p> tags inside <article> <section>. The real
                 article prose is wrapped in a <section>, while the title,
                 byline, "Share To:", timestamps, TTS widget and ads live in
                 sibling <div class="MuiBox-*"> trees. Pivoting on <section>
                 strips all that structurally and is durable across builds.

                 MUI class names are build-time hashed (e.g. mui-1qsxih2) and
                 rotate on every deploy — EXCLUDE_IN_BODY is a best-effort
                 defense that must be re-checked after site updates; the
                 <section> pivot plus _is_junk_paragraph are the primary
                 anchors.
Date:            meta[property='article:published_time']  if present,
                 otherwise <time datetime=...>
Pagination:      Hybrid. The /topics/<slug> pages render a small initial
                 batch (9 cards on minor topics, 57 on flagship topics)
                 and then expose a "LOAD MORE" button per sub-section that
                 must be CLICKED — pure scroll-to-bottom does NOT trigger
                 further loads. Each click adds ~3 cards. The harvest loop
                 therefore (1) scrolls into view to ensure buttons are
                 hydrated, (2) clicks every visible LOAD MORE, (3) repeats
                 until either no buttons remain or the link count stops
                 growing for a few rounds.
"""

import re
import time
from datetime import datetime, timezone

from bs4 import BeautifulSoup
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

from ._driver import make_driver
from .base_scraper import Article, BaseScraper
from .utils import clean_whitespace, word_count


class KiripostScraper(BaseScraper):
    SOURCE_NAME = "kiripost"
    BASE_URL = "https://kiripost.com"
    USES_SELENIUM = True
    CATEGORY_URL_MAP = {
        "economics":  "/topics/business",
        "technology": "/topics/technology",
        "health":     "/topics/health",
    }

    # Additional Kiripost topic pages whose articles are merged into the
    # given category's URL list. Harvested in the same Selenium session
    # right after the primary CATEGORY_URL_MAP entry, then deduped via
    # the shared ``urls`` set. Added 2026-04-27 to broaden technology
    # coverage beyond the single /topics/technology page.
    EXTRA_TOPIC_PATHS: dict[str, list[str]] = {
        "technology": ["/topics/innovations", "/topics/emerging-technologies"],
    }

    CARD_LINK_SELECTOR = "a[href*='/stories/']"
    ARTICLE_ROOT       = "article"
    BODY_SELECTOR      = "section"   # pivot: real prose lives in <article> <section>
    TITLE_META         = "meta[property='og:title']"
    DATE_META          = "meta[property='article:published_time']"
    DATE_FALLBACK      = "time[datetime]"

    # Hashed MUI classes for the Telegram/newsletter blocks. Brittle across
    # deploys — treated as best-effort, not load-bearing.
    EXCLUDE_IN_BODY    = [
        "div.mui-188scnl", "div.mui-1yt20q9", "div.mui-11cds7s",
    ]

    # Durable content-based filter: drop paragraphs that match Kiripost's
    # byline/share/CTA patterns regardless of which class hash they carry.
    _DATE_STAMP_RE   = re.compile(r"^[A-Z][a-z]{2},\s+\d{1,2}\s+[A-Z][a-z]{2}\s+\d{4}\s*-\s*\d{1,2}:\d{2}\s*[AP]M\(GMT")
    _READ_TIME_RE    = re.compile(r"^~\s*\d+\s*min\s*read", re.I)
    _TIMECODE_RE     = re.compile(r"^\d{1,2}:\d{2}\s*/\s*\d{1,2}:\d{2}$")
    _JUNK_PREFIXES   = (
        "share to", "published on", "join kiripost telegram",
        "subscribe to our weekly", "our top stories sent directly",
        "4k+ users joined telegram",
    )

    SCROLL_PAUSE = 2.5
    MAX_SCROLLS = 40
    RENDER_WAIT = 4.0   # extra time for Material-UI to hydrate before reading DOM
    # LOAD MORE click loop tuning. Empirically each click adds ~3 cards on
    # minor topics; a flagship topic with ~5 sub-sections grows ~18 per round.
    # 250 clicks is a safety ceiling — the no-progress check almost always
    # fires first.
    LOAD_MORE_PAUSE      = 2.5
    MAX_LOAD_MORE_CLICKS = 250
    LOAD_MORE_NOPROGRESS_ROUNDS = 3

    def _is_junk_paragraph(self, text: str, title_norm: str) -> bool:
        """Drop Kiripost byline/share/CTA/TTS lines that sneak through the
        structural <section> pivot. Content-based so it survives MUI hash
        rotations on future deploys.
        """
        t = text.strip()
        low = t.lower()
        if low == title_norm:
            return True
        if any(low.startswith(pref) for pref in self._JUNK_PREFIXES):
            return True
        if self._DATE_STAMP_RE.match(t):
            return True
        if self._READ_TIME_RE.match(t):
            return True
        if self._TIMECODE_RE.match(t):
            return True
        return False

    def _scroll_to_bottom(self, driver) -> None:
        """Scroll to bottom a few times so the LOAD MORE buttons are hydrated.

        Kiripost does NOT lazy-load on scroll alone — scrolling is only useful
        to make sure the LOAD MORE buttons enter the layout/rendered tree
        before we try to click them.
        """
        last_height = driver.execute_script("return document.body.scrollHeight")
        for _ in range(self.MAX_SCROLLS):
            driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
            time.sleep(self.SCROLL_PAUSE)
            new_height = driver.execute_script("return document.body.scrollHeight")
            if new_height == last_height:
                break
            last_height = new_height

    def _click_load_more_until_exhausted(self, driver) -> int:
        """Click every visible 'LOAD MORE' button repeatedly until either no
        button remains or the visible story count stops growing for
        ``LOAD_MORE_NOPROGRESS_ROUNDS`` consecutive rounds.

        Returns the total number of clicks performed (for logging).
        """
        clicks = 0
        no_progress = 0
        while clicks < self.MAX_LOAD_MORE_CLICKS and no_progress < self.LOAD_MORE_NOPROGRESS_ROUNDS:
            buttons = driver.execute_script(
                """
                return Array.from(document.querySelectorAll('button')).filter(b => {
                    const t = (b.innerText || '').trim();
                    return t === 'LOAD MORE' && b.offsetParent !== null;
                });
                """
            )
            if not buttons:
                no_progress += 1
                time.sleep(1.0)
                continue
            n_before = driver.execute_script(
                "return document.querySelectorAll(\"a[href*='/stories/']\").length"
            )
            for b in buttons:
                try:
                    driver.execute_script("arguments[0].scrollIntoView({block:'center'});", b)
                    time.sleep(0.2)
                    driver.execute_script("arguments[0].click();", b)
                    clicks += 1
                except Exception:
                    # Stale element / re-render race — next round will retry.
                    pass
            time.sleep(self.LOAD_MORE_PAUSE)
            n_after = driver.execute_script(
                "return document.querySelectorAll(\"a[href*='/stories/']\").length"
            )
            if n_after == n_before:
                no_progress += 1
            else:
                no_progress = 0
        return clicks

    def harvest_urls(self, category: str, max_pages: int = 1) -> list[str]:
        # ``max_pages`` is unused: Kiripost uses click-driven pagination via
        # LOAD MORE buttons, not page numbers. We harvest until exhausted.
        # Walk the primary topic page plus any EXTRA_TOPIC_PATHS for this
        # category in a single Selenium session, deduping URLs across them.
        paths = [self.CATEGORY_URL_MAP[category], *self.EXTRA_TOPIC_PATHS.get(category, [])]
        driver = make_driver()
        urls: set[str] = set()
        try:
            for path in paths:
                try:
                    driver.get(self.BASE_URL + path)
                    WebDriverWait(driver, 25).until(
                        EC.presence_of_element_located((By.CSS_SELECTOR, self.CARD_LINK_SELECTOR))
                    )
                except Exception:
                    # Topic page may 404 or render no story cards — skip and
                    # carry on with the next path; we still have the primary.
                    continue
                self._scroll_to_bottom(driver)
                self._click_load_more_until_exhausted(driver)
                # One last scroll so any newly-loaded cards are present in the DOM.
                self._scroll_to_bottom(driver)
                soup = BeautifulSoup(driver.page_source, "lxml")
                for a in soup.select(self.CARD_LINK_SELECTOR):
                    href = a.get("href", "")
                    if href.startswith("/stories/"):
                        href = self.BASE_URL + href
                    if href.startswith(self.BASE_URL + "/stories/"):
                        urls.add(href.split("?")[0].split("#")[0])
        finally:
            driver.quit()
        return sorted(urls)

    def _extract_with_driver(self, url: str, category: str, driver) -> Article | None:
        try:
            driver.get(url)
            WebDriverWait(driver, 25).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, self.ARTICLE_ROOT))
            )
            time.sleep(self.RENDER_WAIT)
            html = driver.page_source
        except Exception:
            return None

        soup = BeautifulSoup(html, "lxml")
        og = soup.select_one(self.TITLE_META)
        title = clean_whitespace(og.get("content", "")) if og else None
        article_root = soup.select_one(self.ARTICLE_ROOT)
        if not (title and article_root):
            return None

        # Best-effort: strip known junk subtrees (Telegram/newsletter blocks)
        # by their current MUI hashes. These selectors may go stale on the
        # next Kiripost deploy; the downstream <section> pivot and
        # content-based filter are the durable defenses.
        for bad in self.EXCLUDE_IN_BODY:
            for el in article_root.select(bad):
                el.decompose()

        # Pivot on <section>: the real prose lives in <article> <section> <p>
        # while title/byline/share/TTS/ad paragraphs live in sibling
        # <div class="MuiBox-*"> trees. Fall back to all <p> under <article>
        # if no <section> is present (defensive — shouldn't happen today).
        scopes = article_root.select(self.BODY_SELECTOR) or [article_root]
        title_norm = title.lower().strip()
        paragraphs: list[str] = []
        for scope in scopes:
            for p in scope.select("p"):
                txt = clean_whitespace(p.get_text(" "))
                if len(txt.split()) < 5:
                    continue
                if self._is_junk_paragraph(txt, title_norm):
                    continue
                paragraphs.append(txt)
        body_text = " ".join(paragraphs)
        if word_count(body_text) < self.MIN_WORD_COUNT:
            return None

        date = None
        date_meta = soup.select_one(self.DATE_META)
        if date_meta and date_meta.get("content"):
            date = date_meta["content"]
        else:
            t = soup.select_one(self.DATE_FALLBACK)
            if t:
                date = t.get("datetime") or clean_whitespace(t.get_text())

        return Article(
            source=self.SOURCE_NAME,
            url=url,
            title=title,
            body=body_text,
            category=category,
            date=date,
            scraped_at=datetime.now(timezone.utc).isoformat(),
        )

    def extract_article(self, url: str, category: str) -> Article | None:
        driver = make_driver()
        try:
            return self._extract_with_driver(url, category, driver)
        finally:
            driver.quit()

    def verify_site(self) -> bool:
        driver = make_driver()
        try:
            driver.get(self.BASE_URL + self.CATEGORY_URL_MAP["technology"])
            WebDriverWait(driver, 25).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, self.CARD_LINK_SELECTOR))
            )
            return True
        except Exception:
            return False
        finally:
            driver.quit()
