# Implementation Guide: Cambodian English News Classification

**Project:** Comparative Performance of BERT, DistilBERT, RoBERTa, and ELECTRA Transformer Models for Multi-Class Classification of Cambodian English-Language News Articles

**Team:** Sochesda Thoeun · Chanmoniroth Se · Sotheara Em
**Supervisor:** Sidavid Sin
**Institution:** Paragon International University, Cambodia
**Timeline:** March 2026 – June 2026

---

# Table of Contents

1. [Part 1 — Data Collection Guide](#part-1--data-collection-guide)
   - [1.0 Shared infrastructure](#10-shared-infrastructure)
   - [1.1 Site inspection workflow (do this for every source)](#11-site-inspection-workflow-do-this-for-every-source)
   - [1.2 Source A — Phnom Penh Post](#12-source-a--phnom-penh-post)
   - [1.3 Source B — Khmer Times](#13-source-b--khmer-times)
   - [1.4 Source C — Cambodianess](#14-source-c--cambodianess)
   - [1.5 Source D — Kiripost](#15-source-d--kiripost)
   - [1.6 Merging and quality control](#16-merging-and-quality-control)
2. [Part 2 — Model Fine-Tuning and Evaluation Guide](#part-2--model-fine-tuning-and-evaluation-guide)
3. [Part 3 — Dashboard Deployment Guide](#part-3--dashboard-deployment-guide)

---

# Part 1 — Data Collection Guide

## 1.0 Shared infrastructure

Build the shared pieces first. Every source-specific scraper plugs into the same interface so that if any site changes, only that one file needs to be updated.

### Project structure

```
cambodian-news-classifier/
├── scrapers/
│   ├── __init__.py
│   ├── base_scraper.py            # Abstract interface
│   ├── phnompenhpost_scraper.py
│   ├── khmertimes_scraper.py
│   ├── cambodianess_scraper.py
│   ├── kiripost_scraper.py
│   └── utils.py
├── data/
│   ├── raw/
│   ├── cleaned/
│   └── splits/
├── models/
├── app/
└── requirements.txt
```

### Base scraper interface (`scrapers/base_scraper.py`)

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime

@dataclass
class Article:
    source: str
    url: str
    title: str
    body: str
    category: str          # Normalized to one of the 6 target classes
    date: str | None
    scraped_at: str

class BaseScraper(ABC):
    SOURCE_NAME: str = ""
    BASE_URL: str = ""
    CATEGORY_URL_MAP: dict[str, str] = {}      # normalized_category -> site-specific path
    USES_SELENIUM: bool = False
    MIN_WORD_COUNT: int = 100

    @abstractmethod
    def harvest_urls(self, category: str, max_pages: int = 50) -> list[str]:
        """Walk the category index pages and collect article URLs."""
        ...

    @abstractmethod
    def extract_article(self, url: str, category: str) -> Article | None:
        """Fetch a single article page and return a structured Article."""
        ...

    @abstractmethod
    def verify_site(self) -> bool:
        """Pre-flight check: site reachable, robots.txt allows the paths,
        selectors still match at least one sample article."""
        ...
```

### Shared utilities (`scrapers/utils.py`)

```python
import time, random, hashlib, json, re
from pathlib import Path
import requests
from bs4 import BeautifulSoup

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
```

### Dependencies (`requirements.txt` — data collection only)

```
selenium>=4.15
beautifulsoup4>=4.12
webdriver-manager>=4.0
requests>=2.31
lxml>=4.9          # faster BeautifulSoup parser
python-dotenv>=1.0
tqdm>=4.66
```

### Selenium driver helper (used by scrapers that need JS rendering)

```python
# scrapers/_driver.py
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.chrome.service import Service

def make_driver(headless: bool = True):
    opts = Options()
    if headless:
        opts.add_argument("--headless=new")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    opts.add_argument("--window-size=1920,1080")
    opts.add_argument(f"--user-agent={USER_AGENT}")
    service = Service(ChromeDriverManager().install())
    return webdriver.Chrome(service=service, options=opts)
```

### Ethics checklist (complete BEFORE any source-specific scraping run)

1. Fetch `<site>/robots.txt` and document allowed/disallowed paths
2. Send a permission email to the editorial contact and log the response
3. Confirm `User-Agent` identifies the research project
4. Confirm 3–5 sec delay is active in the request path
5. Scrape only public article pages; discard PII encountered incidentally

---

## 1.1 Site inspection workflow (do this for every source)

Before writing or changing any scraper, inspect the actual live page with this recipe. Never trust guessed selectors — the layout will have changed since any tutorial you read.

**Step-by-step inspection:**

1. Open the site's category index page (e.g., `khmertimeskh.com/category/business/`) in Chrome or Firefox.
2. Right-click any article title in the list → **Inspect**. The DevTools Elements panel opens with that element highlighted.
3. Walk up the DOM tree until you find the smallest element that wraps **one entire article card** (title + link + excerpt). Note its tag and class (e.g., `<article class="post-item">`). This is your article-card selector.
4. Inside the card, find the `<a>` tag that contains the article link. Note the selector (e.g., `h3.entry-title a`).
5. Click through to an actual article page.
6. Right-click the first paragraph of article body text → **Inspect**. Walk up the tree until you find the element wrapping **the whole article body** (not just one paragraph). Note that selector (e.g., `div.entry-content`).
7. Inspect the headline, the publication date, and (if available) the section/category breadcrumb. Note each selector.
8. Look for things to explicitly **exclude** from the body: related-article widgets, social share buttons, newsletter signup forms, image captions, author bio blocks, ad containers. Note their selectors so you can strip them.
9. Check `View Page Source` (Ctrl+U) vs. the rendered DOM. If the article body is missing from Page Source but present in DevTools, the site renders content with JavaScript → **Selenium required**.
10. Open the category index and scroll to the bottom. Is there a numbered "Page 2, 3, 4..." link (URL pagination), an infinite scroll, or a "Load more" button? Record which pattern the site uses.

Document each site's selectors in a comment block at the top of its scraper module. When something breaks three months from now, that comment is your reference.

---

## 1.2 Source A — Phnom Penh Post

**Confirmed URL patterns:**
- Category index: `https://www.phnompenhpost.com/category/<name>/` (e.g., `/category/business/`)
- Article page: `https://www.phnompenhpost.com/<section>/<slug>` (example: `/business/angkor-ticket-sales-down-one-third-in-q1-as-conflicts-hit-tourism`, `/national/hunt-continues-for-spoilt-driver-who-killed-six`)
- No numeric ID in article URLs.

**Known gotchas:**
- PPP returns HTTP 403 to generic bots. You must set a proper `User-Agent` and may need Selenium even for article fetches.
- The category index uses JavaScript-based pagination on some sections — Selenium is the safe choice for URL harvesting.
- Article body in the thesis appendix screenshot shows `<div class="article-text">` — confirm this during your inspection pass.

**Category URL mapping (verify during inspection — each path below is the category landing page):**

| Target category | PPP section | Index URL |
|---|---|---|
| politics | National | `/category/national/` |
| economics | Business | `/category/business/` |
| sports | Sport | `/category/sport/` |
| technology | Post Tech / tagged | `/category/tech/` *(verify — may not exist; fall back to tag search)* |
| environment | Environment | `/category/environment/` *(verify)* |
| health | Lifestyle/Health | `/category/lifestyle/` *(filter — health often lives under lifestyle)* |

**Scraper template:**

```python
# scrapers/phnompenhpost_scraper.py
"""
Phnom Penh Post scraper.

Inspection date: <YYYY-MM-DD>
Article body:   div.article-text   (verified on /business/<slug> 2026-04-XX)
Title:          h1.article-title   (VERIFY during inspection)
Date:           p.published-date   (VERIFY)
Pagination:     JS-based on /category/<name>/ — Selenium required for URL harvest
"""
from bs4 import BeautifulSoup
from datetime import datetime, timezone
from .base_scraper import BaseScraper, Article
from .utils import fetch, clean_whitespace, word_count, polite_sleep
from ._driver import make_driver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

class PhnomPenhPostScraper(BaseScraper):
    SOURCE_NAME = "phnompenhpost"
    BASE_URL = "https://www.phnompenhpost.com"
    USES_SELENIUM = True
    CATEGORY_URL_MAP = {
        "politics":    "/category/national/",
        "economics":   "/category/business/",
        "sports":      "/category/sport/",
        # Fill in after inspection pass:
        "health":      "/category/lifestyle/",
        "technology":  "/category/tech/",
        "environment": "/category/environment/",
    }

    # Selectors — confirm during the inspection workflow in §1.1
    ARTICLE_CARD_SELECTOR = "div.views-row"        # each card on the index
    CARD_LINK_SELECTOR    = "h2 a, h3 a"           # article title link inside a card
    TITLE_SELECTOR        = "h1"                    # article page headline
    BODY_SELECTOR         = "div.article-text"     # article body container
    DATE_SELECTOR         = "p.published-date, time"
    EXCLUDE_IN_BODY       = [                       # strip these before extracting text
        "div.ad-container", "div.related-articles",
        "div.social-share", "figure figcaption", "script", "style",
    ]

    def harvest_urls(self, category: str, max_pages: int = 50) -> list[str]:
        path = self.CATEGORY_URL_MAP[category]
        driver = make_driver()
        urls: set[str] = set()
        try:
            for page in range(1, max_pages + 1):
                driver.get(f"{self.BASE_URL}{path}?page={page}")
                WebDriverWait(driver, 15).until(
                    EC.presence_of_element_located((By.CSS_SELECTOR, self.ARTICLE_CARD_SELECTOR))
                )
                cards = driver.find_elements(By.CSS_SELECTOR, self.ARTICLE_CARD_SELECTOR)
                if not cards:
                    break
                for card in cards:
                    try:
                        link = card.find_element(By.CSS_SELECTOR, self.CARD_LINK_SELECTOR)
                        href = link.get_attribute("href")
                        if href and href.startswith(self.BASE_URL):
                            urls.add(href.split("?")[0])
                    except Exception:
                        continue
                polite_sleep()
        finally:
            driver.quit()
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

        # Strip unwanted elements from body
        for bad in self.EXCLUDE_IN_BODY:
            for el in body_el.select(bad):
                el.decompose()

        body_text = clean_whitespace(body_el.get_text(" "))
        if word_count(body_text) < self.MIN_WORD_COUNT:
            return None

        date_el = soup.select_one(self.DATE_SELECTOR)
        date = clean_whitespace(date_el.get_text()) if date_el else None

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
        driver = make_driver()
        try:
            driver.get(self.BASE_URL + self.CATEGORY_URL_MAP["economics"])
            WebDriverWait(driver, 15).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, self.ARTICLE_CARD_SELECTOR))
            )
            return True
        except Exception:
            return False
        finally:
            driver.quit()
```

**Expected yield:** 3,000–5,000 articles. Strongest for Politics and Economics.

---

## 1.3 Source B — Khmer Times

**Confirmed URL patterns:**
- Category index: `https://www.khmertimeskh.com/category/<name>/` with URL-based pagination at `/category/<name>/page/2/`, `/page/3/`, etc.
- Article page: `https://www.khmertimeskh.com/<numeric-id>/<slug>/` — numeric post IDs are a WordPress hallmark (examples: `/501849051/cambodia-vows-better-healthcare-for-mothers-and-children/`, `/501579873/moh-launches-first-national-childrens-environmental-health-report/`).
- The trailing slash matters for some reverse proxies — keep it.

**Known gotchas:**
- WordPress-based. Selectors follow typical WP theme patterns, but **the exact class names depend on the active theme** — you must inspect.
- Numeric-ID-then-slug URLs make deduplication easy (URL normalization is trivial).
- URL pagination means you can often skip Selenium entirely and use plain `requests` + BeautifulSoup, which is faster and more reliable.

**Category URL mapping (all six confirmed to exist):**

| Target category | Khmer Times section | Index URL |
|---|---|---|
| politics | National | `/category/national/` |
| economics | Business | `/category/business/` |
| health | Health | `/category/health/` |
| sports | Sport | `/category/sport/` |
| technology | Tech | `/category/tech/` |
| environment | Environment | `/category/environment/` |

**Scraper template:**

```python
# scrapers/khmertimes_scraper.py
"""
Khmer Times scraper.

Inspection date: <YYYY-MM-DD>
Platform:        WordPress
Article body:    div.entry-content  (typical WP — VERIFY for active theme)
Title:           h1.entry-title     (VERIFY)
Date:            time.entry-date    (VERIFY — may be meta[property='article:published_time'])
Pagination:      URL-based /category/<name>/page/N/  — no Selenium needed
"""
from bs4 import BeautifulSoup
from datetime import datetime, timezone
from .base_scraper import BaseScraper, Article
from .utils import fetch, clean_whitespace, word_count, polite_sleep

class KhmerTimesScraper(BaseScraper):
    SOURCE_NAME = "khmertimes"
    BASE_URL = "https://www.khmertimeskh.com"
    USES_SELENIUM = False
    CATEGORY_URL_MAP = {
        "politics":    "/category/national/",
        "economics":   "/category/business/",
        "health":      "/category/health/",
        "sports":      "/category/sport/",
        "technology":  "/category/tech/",
        "environment": "/category/environment/",
    }

    # Selectors — confirm during inspection
    CARD_SELECTOR     = "article.post, div.td-module-container"   # WP themes vary; try both
    CARD_LINK_SELECTOR = "h3.entry-title a, h3.td-module-title a"
    TITLE_SELECTOR    = "h1.entry-title"
    BODY_SELECTOR     = "div.entry-content, div.td-post-content"
    DATE_SELECTOR     = "time.entry-date, meta[property='article:published_time']"
    EXCLUDE_IN_BODY   = [
        "div.sharedaddy", "div.jp-relatedposts", "div.code-block",
        "div.wp-block-embed", "figure.wp-caption", "script", "style",
        "div.td-post-sharing", "div.td-related-posts",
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
        html = fetch(self.BASE_URL + self.CATEGORY_URL_MAP["business" if "business" in self.CATEGORY_URL_MAP else "economics"])
        if not html:
            return False
        soup = BeautifulSoup(html, "lxml")
        return len(soup.select(self.CARD_SELECTOR)) > 0
```

**Expected yield:** 4,000–6,000 articles. The most reliable and complete source across all six categories. Prioritize this source first.

---

## 1.4 Source C — Cambodianess

**Confirmed URL patterns:**
- Category index: `https://cambodianess.com/<category>` (no `/category/` prefix — e.g., `/politics`, `/opinion`, `/business`)
- Article page: `https://cambodianess.com/article/<slug>` (examples: `/article/can-ai-write-a-book-cambodian-authors-say-something-essential-is-missing`, `/article/cambodia-establishes-meteorology-data-center-as-climate-risks-intensify`)

**Known gotchas:**
- Sits behind **Cloudflare optimization** (Rocket Loader). Plain `requests` sometimes gets JS challenges — Selenium is the safer default here.
- Affiliated with Thmey Thmey Media (Khmer-language parent outlet).
- The canonical politics URL appears to be `/politics` (plural). A `/politic` variant also exists in index listings — pick one after inspection and stick with it.
- May be thin on dedicated Sports or Health sections. Verify during the inspection pass. If a category section doesn't exist, drop that category for this source — don't force-fit.

**Category URL mapping (verify which sections actually exist):**

| Target category | Cambodianess section | Index URL (to verify) |
|---|---|---|
| politics | Politics | `/politics` |
| economics | Business/Economy | `/business` or `/economy` — verify |
| environment | Environment | `/environment` |
| technology | Tech | `/tech` |
| health | — | **may not exist** — drop if missing |
| sports | — | **may not exist** — drop if missing |

**Scraper template:**

```python
# scrapers/cambodianess_scraper.py
"""
Cambodianess scraper.

Inspection date: <YYYY-MM-DD>
Cloudflare:      Yes (Rocket Loader). Use Selenium to be safe.
Category index:  /<category>   (NOT /category/<category>)
Article URL:     /article/<slug>
Article body:    div.article-content  (VERIFY — may also be article.main-content)
Title:           h1                    (VERIFY)
Date:            time[datetime]        (VERIFY)
Pagination:      Inspect during verification — may be JS or /page/N/
"""
from bs4 import BeautifulSoup
from datetime import datetime, timezone
from .base_scraper import BaseScraper, Article
from .utils import clean_whitespace, word_count, polite_sleep
from ._driver import make_driver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

class CambodianessScraper(BaseScraper):
    SOURCE_NAME = "cambodianess"
    BASE_URL = "https://cambodianess.com"
    USES_SELENIUM = True
    CATEGORY_URL_MAP = {
        "politics":    "/politics",
        "economics":   "/business",       # VERIFY vs /economy
        "environment": "/environment",
        "technology":  "/tech",
        # Drop health and sports here if sections don't exist on the site
    }

    # Selectors — confirm during inspection
    CARD_SELECTOR      = "article, div.article-card, div.news-card"
    CARD_LINK_SELECTOR = "a[href*='/article/']"
    TITLE_SELECTOR     = "h1"
    BODY_SELECTOR      = "div.article-content, article.main-content, div.article-body"
    DATE_SELECTOR      = "time, span.published-date"
    EXCLUDE_IN_BODY    = [
        "div.related", "div.share-buttons", "aside",
        "figure figcaption", "script", "style",
    ]

    def _get_html(self, url: str, driver) -> str | None:
        try:
            driver.get(url)
            WebDriverWait(driver, 15).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, "body"))
            )
            return driver.page_source
        except Exception:
            return None

    def harvest_urls(self, category: str, max_pages: int = 30) -> list[str]:
        path = self.CATEGORY_URL_MAP[category]
        driver = make_driver()
        urls: set[str] = set()
        try:
            for page in range(1, max_pages + 1):
                index_url = f"{self.BASE_URL}{path}" if page == 1 else f"{self.BASE_URL}{path}?page={page}"
                html = self._get_html(index_url, driver)
                if not html:
                    break
                soup = BeautifulSoup(html, "lxml")
                links = soup.select(self.CARD_LINK_SELECTOR)
                if not links:
                    break
                prev_count = len(urls)
                for a in links:
                    href = a.get("href", "")
                    if href.startswith("/article/"):
                        href = self.BASE_URL + href
                    if href.startswith(self.BASE_URL + "/article/"):
                        urls.add(href.split("?")[0])
                if len(urls) == prev_count:
                    break
                polite_sleep()
        finally:
            driver.quit()
        return sorted(urls)

    def extract_article(self, url: str, category: str) -> Article | None:
        driver = make_driver()
        try:
            html = self._get_html(url, driver)
        finally:
            driver.quit()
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

        date_el = soup.select_one(self.DATE_SELECTOR)
        date = (date_el.get("datetime") or clean_whitespace(date_el.get_text())) if date_el else None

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
        driver = make_driver()
        try:
            driver.get(self.BASE_URL + self.CATEGORY_URL_MAP["politics"])
            WebDriverWait(driver, 20).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, self.CARD_LINK_SELECTOR))
            )
            return True
        except Exception:
            return False
        finally:
            driver.quit()
```

**Efficiency tip:** calling `make_driver()` once per article is wasteful. In production, refactor `extract_article` to accept a shared driver so you reuse one Chrome instance per category batch.

**Expected yield:** 2,000–3,500 articles across Politics, Economics, Environment, Tech.

---

## 1.5 Source D — Kiripost

**Confirmed URL patterns:**
- Category index: `https://kiripost.com/topics/<topic>` (examples: `/topics/business`, `/topics/technology`, `/topics/health`)
- Article page: `https://kiripost.com/stories/<slug>` (examples: `/stories/calls-for-students-to-master-tech-skills`, `/stories/ai-tech-wood-ai-app-helps-garment-factories-eliminate-deforestation-wwf-hm-cambodia`)

**Known gotchas:**
- **Fully JavaScript-rendered.** The raw HTML of both category and article pages contains only loading skeletons — zero content — until JS runs. Confirmed by direct fetching. **Selenium is mandatory.**
- **Kiripost's topic taxonomy does NOT cover all six target categories.** Available topics: Business, Tech, Lifestyle, Education, Health, Travel, Videos. There is **no Politics, no Sports, no Environment** section. Use Kiripost only for Economics, Technology, and Health. Leave the other categories to Khmer Times / Phnom Penh Post / Cambodianess.
- Appears to use a Ghost CMS or similar headless pattern.

**Category URL mapping (only three usable categories):**

| Target category | Kiripost topic | Index URL |
|---|---|---|
| economics | Business | `/topics/business` |
| technology | Tech | `/topics/technology` |
| health | Health | `/topics/health` |

**Scraper template:**

```python
# scrapers/kiripost_scraper.py
"""
Kiripost scraper.

Inspection date: <YYYY-MM-DD>
Rendering:       Fully JS-rendered — Selenium required even for URL harvesting.
Category index:  /topics/<topic>   — limited to Business, Tech, Lifestyle,
                                      Education, Health, Travel, Videos
Article URL:     /stories/<slug>
Pagination:      Likely infinite-scroll — scroll to bottom repeatedly until
                 no new cards appear.
Article body:    article div.content, div.post-content  (VERIFY)
Title:           h1                                       (VERIFY)
Date:            time[datetime]                           (VERIFY)
"""
import time
from bs4 import BeautifulSoup
from datetime import datetime, timezone
from .base_scraper import BaseScraper, Article
from .utils import clean_whitespace, word_count, polite_sleep
from ._driver import make_driver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

class KiripostScraper(BaseScraper):
    SOURCE_NAME = "kiripost"
    BASE_URL = "https://kiripost.com"
    USES_SELENIUM = True
    CATEGORY_URL_MAP = {
        "economics":  "/topics/business",
        "technology": "/topics/technology",
        "health":     "/topics/health",
        # politics, sports, environment: NOT AVAILABLE on Kiripost
    }

    # Selectors — confirm during inspection
    CARD_LINK_SELECTOR = "a[href*='/stories/']"
    TITLE_SELECTOR     = "h1"
    BODY_SELECTOR      = "article div.content, div.post-content, div.article-body"
    DATE_SELECTOR      = "time[datetime]"
    EXCLUDE_IN_BODY    = [
        "div.related-articles", "div.newsletter-signup",
        "div.share", "figure figcaption", "script", "style",
    ]

    SCROLL_PAUSE = 2.5
    MAX_SCROLLS = 40      # cap to avoid infinite loops

    def _infinite_scroll(self, driver):
        last_height = driver.execute_script("return document.body.scrollHeight")
        for _ in range(self.MAX_SCROLLS):
            driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
            time.sleep(self.SCROLL_PAUSE)
            new_height = driver.execute_script("return document.body.scrollHeight")
            if new_height == last_height:
                break
            last_height = new_height

    def harvest_urls(self, category: str, max_pages: int = 1) -> list[str]:
        # max_pages is unused — Kiripost uses infinite scroll, not pagination
        path = self.CATEGORY_URL_MAP[category]
        driver = make_driver()
        urls: set[str] = set()
        try:
            driver.get(self.BASE_URL + path)
            WebDriverWait(driver, 20).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, self.CARD_LINK_SELECTOR))
            )
            self._infinite_scroll(driver)
            soup = BeautifulSoup(driver.page_source, "lxml")
            for a in soup.select(self.CARD_LINK_SELECTOR):
                href = a.get("href", "")
                if href.startswith("/stories/"):
                    href = self.BASE_URL + href
                if href.startswith(self.BASE_URL + "/stories/"):
                    urls.add(href.split("?")[0])
        finally:
            driver.quit()
        return sorted(urls)

    def extract_article(self, url: str, category: str) -> Article | None:
        driver = make_driver()
        try:
            driver.get(url)
            WebDriverWait(driver, 20).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, self.TITLE_SELECTOR))
            )
            # Wait an extra moment for body content to settle
            time.sleep(1.5)
            html = driver.page_source
        except Exception:
            return None
        finally:
            driver.quit()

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

        date_el = soup.select_one(self.DATE_SELECTOR)
        date = (date_el.get("datetime") or clean_whitespace(date_el.get_text())) if date_el else None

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
```

**Expected yield:** 800–1,500 articles total across Economics + Technology + Health only. Kiripost's role is to **boost the Technology category** (where Khmer Times and PPP are thinner), not to carry the whole dataset.

---

## 1.6 Merging and quality control

After all four scrapers have run, combine their JSONL outputs into a single corpus, then run quality control.

```python
# scripts/build_corpus.py
import json
from pathlib import Path
from collections import Counter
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
            dropped["duplicate_url"] += 1; continue
        h = content_hash(r["title"], r["body"])
        if h in seen_hashes:
            dropped["duplicate_content"] += 1; continue
        if len(r["body"].split()) < MIN_WORDS:
            dropped["too_short"] += 1; continue
        if not r.get("category"):
            dropped["missing_category"] += 1; continue
        seen_urls.add(r["url"]); seen_hashes.add(h)
        kept.append(r)

OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", encoding="utf-8") as f:
    for r in kept:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

# Report
print(f"Kept: {len(kept)}")
print(f"Dropped: {dict(dropped)}")
by_category = Counter(r["category"] for r in kept)
by_source   = Counter(r["source"] for r in kept)
print("By category:", dict(by_category))
print("By source:",   dict(by_source))
```

**Manual spot-check (required before preprocessing):** pick a random 5% of `combined_corpus.jsonl` and open it in a spreadsheet. Verify three things:

1. Category label looks right when you skim the body text
2. Body text is clean prose — no navigation menus, no "Related articles", no embedded tweet junk
3. The title is a real headline, not "Home" or "Latest News"

If any of these fail for a specific source, that source's `EXCLUDE_IN_BODY` list needs more entries. Re-scrape that source after fixing.

**Category floor check:** every category must have at least **2,000 articles** after this step for training to be reliable. If Sports or Health falls short, your options are (in order of preference):

1. Re-scrape Khmer Times with a larger `max_pages` on the weak category
2. Add a fifth source (CamboJA News at `cambojanews.com`) using a new `*_scraper.py` that inherits from `BaseScraper` — no other code changes needed
3. Extend the scraping window by 1–2 weeks
4. Document the shortfall in Chapter 4 and lower the per-category floor to 1,500 with justification

**Execution schedule (matches thesis Gantt):**

| Week | Activity |
|---|---|
| March W3 | Run inspection workflow (§1.1) against all four sites; fill in selectors; send permission emails; check robots.txt |
| March W4 | Implement each scraper; unit-test on 50 URLs per category per source |
| April W1 | Full URL harvesting run across all four sources in parallel processes |
| April W2 | Article extraction run (rate-limited); expect 3–5 days continuous |
| April W3 | Merge, dedup, quality filter, 5% manual inspection, category-floor check |

**Part 1 deliverable:** `data/raw/combined_corpus.jsonl` with 12,000–18,000 labeled articles, plus a per-source yield report and data quality notes.

---

# Part 2 — Model Fine-Tuning and Evaluation Guide

## 2.1 Preprocessing

Apply the three-step pipeline from thesis Section 3.3 to every article in the corpus. Do not apply lemmatization — transformer tokenizers handle morphology.

```python
# preprocessing/clean.py
import re
from nltk.corpus import stopwords

DOMAIN_STOPS = {"cambodia", "cambodian", "said", "told", "according"}
STOPS = set(stopwords.words("english")) | DOMAIN_STOPS

URL_RE   = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"\S+@\S+")
NUM_RE   = re.compile(r"\d+")
HTML_RE  = re.compile(r"<[^>]+>")
SPLIT_RE = re.compile(r"[-/:]")

def preprocess(text: str) -> str:
    t = text.lower()
    t = HTML_RE.sub(" ", t)
    t = URL_RE.sub(" ", t)
    t = EMAIL_RE.sub(" ", t)
    t = NUM_RE.sub(" ", t)
    t = SPLIT_RE.sub(" ", t)
    tokens = [w for w in t.split() if w.isalpha() and w not in STOPS]
    return " ".join(tokens)
```

**Output:** `data/cleaned/corpus_cleaned.jsonl`.

## 2.2 Dataset split and balancing

Stratified 70/15/15 split. **Undersample the training set only** — leave validation and test at their natural distribution so your reported metrics reflect real-world performance.

```python
# preprocessing/split.py
import json, random
from pathlib import Path
from collections import defaultdict
from sklearn.model_selection import train_test_split

random.seed(42)
records = [json.loads(l) for l in Path("data/cleaned/corpus_cleaned.jsonl").open()]
labels = [r["category"] for r in records]

train, rest, y_train, y_rest = train_test_split(
    records, labels, test_size=0.30, stratify=labels, random_state=42)
val, test, _, _ = train_test_split(
    rest, y_rest, test_size=0.50, stratify=y_rest, random_state=42)

# Undersample training set to size of smallest category
by_cat = defaultdict(list)
for r in train: by_cat[r["category"]].append(r)
floor = min(len(v) for v in by_cat.values())
train_balanced = []
for cat, items in by_cat.items():
    random.shuffle(items)
    train_balanced.extend(items[:floor])
random.shuffle(train_balanced)

out = Path("data/splits")
out.mkdir(parents=True, exist_ok=True)
for name, split in [("train", train_balanced), ("val", val), ("test", test)]:
    with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for r in split:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
```

## 2.3 Tokenization

Tokenize once per model, save the tensors, reuse every training run.

```python
from transformers import AutoTokenizer
import torch, json
from pathlib import Path

MODELS = {
    "bert":       "bert-base-uncased",
    "distilbert": "distilbert-base-uncased",
    "roberta":    "roberta-base",
    "electra":    "google/electra-base-discriminator",
}
LABELS = ["politics", "economics", "health", "sports", "technology", "environment"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}

def tokenize_split(model_name: str, hf_name: str, split: str):
    tok = AutoTokenizer.from_pretrained(hf_name)
    data = [json.loads(l) for l in Path(f"data/splits/{split}.jsonl").open()]
    texts  = [r["body"] for r in data]
    labels = [LABEL2ID[r["category"]] for r in data]
    enc = tok(texts, padding="max_length", truncation=True, max_length=512, return_tensors="pt")
    out = Path(f"data/tokenized")
    out.mkdir(parents=True, exist_ok=True)
    torch.save({
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "labels": torch.tensor(labels),
    }, out / f"{model_name}_{split}.pt")

for name, hf in MODELS.items():
    for split in ["train", "val", "test"]:
        tokenize_split(name, hf, split)
```

## 2.4 Model configuration (thesis Table IX)

| Model | Checkpoint | Frozen | Trainable |
|---|---|---|---|
| BERT | `bert-base-uncased` | All encoder | Head only |
| DistilBERT | `distilbert-base-uncased` | Layers 1–4 | Layers 5–6 + head |
| RoBERTa | `roberta-base` | Layers 1–10 | Layers 11–12 + head |
| ELECTRA | `google/electra-base-discriminator` | Layers 1–10 | Layers 11–12 + head |

**Shared classification head** on the `[CLS]` vector:

```
Linear(768→512) → ReLU → Dropout(0.1) → Linear(512→6) → LogSoftmax
```

```python
import torch.nn as nn
from transformers import AutoModel

class TransformerClassifier(nn.Module):
    def __init__(self, hf_name: str, freeze_until: int | None, num_classes: int = 6):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(hf_name)
        # Freeze layers up to freeze_until (None = freeze everything)
        for name, p in self.encoder.named_parameters():
            p.requires_grad = False  # default: freeze all
        if freeze_until is not None:
            # Unfreeze layers with index > freeze_until and the pooler
            for name, p in self.encoder.named_parameters():
                if any(f"layer.{i}." in name for i in range(freeze_until + 1, 100)):
                    p.requires_grad = True
        self.head = nn.Sequential(
            nn.Linear(768, 512), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(512, num_classes), nn.LogSoftmax(dim=-1),
        )

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]   # [CLS] token
        return self.head(cls)
```

Configure `freeze_until` per model: BERT `None` (head only), DistilBERT `3` (train layers 4–5), RoBERTa `9` (train layers 10–11), ELECTRA `9`.

## 2.5 Training loop

Hyperparameters (thesis Table X): AdamW, `lr=1e-5`, train batch 8, eval batch 32, 8 epochs, NLLLoss, dropout 0.1, max length 512.

Save the checkpoint only when validation macro-F1 improves. After all 8 epochs, reload the best checkpoint for test evaluation.

```python
import torch
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import AdamW
from sklearn.metrics import f1_score

def load_split(model_name: str, split: str):
    d = torch.load(f"data/tokenized/{model_name}_{split}.pt")
    return TensorDataset(d["input_ids"], d["attention_mask"], d["labels"])

def train(model_name: str, hf_name: str, freeze_until, epochs: int = 8, device="cuda"):
    model = TransformerClassifier(hf_name, freeze_until).to(device)
    train_dl = DataLoader(load_split(model_name, "train"), batch_size=8,  shuffle=True)
    val_dl   = DataLoader(load_split(model_name, "val"),   batch_size=32, shuffle=False)
    optim = AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    loss_fn = torch.nn.NLLLoss()

    best_f1 = -1.0
    for epoch in range(epochs):
        model.train()
        for ids, mask, y in train_dl:
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            optim.zero_grad()
            logp = model(ids, mask)
            loss_fn(logp, y).backward()
            optim.step()

        # Validation
        model.eval()
        preds, gold = [], []
        with torch.no_grad():
            for ids, mask, y in val_dl:
                logp = model(ids.to(device), mask.to(device))
                preds.extend(logp.argmax(-1).cpu().tolist())
                gold.extend(y.tolist())
        f1 = f1_score(gold, preds, average="macro")
        print(f"[{model_name}] epoch {epoch+1}: val macro-F1 = {f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), f"models/checkpoints/{model_name}_best.pt")
```

## 2.6 Evaluation

Run each best checkpoint once on the held-out test set. Report per-category precision/recall/F1, macro-averaged accuracy/precision/recall/F1, and a 6×6 confusion matrix per model. Save everything as JSON + CSV for Chapter 4.

```python
from sklearn.metrics import classification_report, confusion_matrix
import json

def evaluate(model_name: str, hf_name: str, freeze_until, device="cuda"):
    model = TransformerClassifier(hf_name, freeze_until).to(device)
    model.load_state_dict(torch.load(f"models/checkpoints/{model_name}_best.pt"))
    model.eval()
    dl = DataLoader(load_split(model_name, "test"), batch_size=32, shuffle=False)
    preds, gold = [], []
    with torch.no_grad():
        for ids, mask, y in dl:
            logp = model(ids.to(device), mask.to(device))
            preds.extend(logp.argmax(-1).cpu().tolist())
            gold.extend(y.tolist())
    report = classification_report(gold, preds, target_names=LABELS, digits=4, output_dict=True)
    cm = confusion_matrix(gold, preds).tolist()
    with open(f"models/evaluation/{model_name}_report.json", "w") as f:
        json.dump({"report": report, "confusion_matrix": cm}, f, indent=2)
```

**Part 2 deliverable:** four fine-tuned checkpoints, a comparison table identifying the best model, four confusion matrices, and per-category error analysis — the raw material for Chapter 4.

---

# Part 3 — Dashboard Deployment Guide

## 3.1 Model packaging

Save the best-performing model as a portable artifact under 500 MB so Streamlit Cloud free tier (1 GB RAM) can load it comfortably.

```
models/production/
├── model.pt          # state_dict of the winning model
├── tokenizer/        # HF tokenizer files (saved via tok.save_pretrained(...))
└── config.json       # {"model_name": "...", "hf_checkpoint": "...",
                     #  "freeze_until": 9, "labels": [...], "max_length": 512}
```

## 3.2 Streamlit app structure

```
app/
├── streamlit_app.py         # Entry point, page routing
├── pages/
│   ├── 1_Classifier.py      # Text/PDF input + result panel
│   ├── 2_Session_History.py # Per-session classification log
│   └── 3_About.py
├── inference/
│   ├── preprocessor.py      # EXACT same 3-step pipeline as Part 2.1
│   ├── predictor.py         # Load model once (cached), run inference
│   └── pdf_reader.py        # pdfplumber for PDF text extraction
└── session_store.py         # st.session_state wrapper
```

## 3.3 Inference pipeline (must mirror training exactly)

```
Raw input
  → same 3 preprocessing steps (lowercase → HTML/noise strip → stop words)
  → same tokenizer at max_length=512
  → model forward pass
  → LogSoftmax output → exp() → probabilities over 6 classes
  → display top category + 6-bar confidence chart
```

```python
# app/inference/predictor.py
import json, torch, streamlit as st
from transformers import AutoTokenizer
from app.inference.preprocessor import preprocess
# Import the same TransformerClassifier from Part 2.4 into the app package

@st.cache_resource
def load_model():
    with open("models/production/config.json") as f:
        cfg = json.load(f)
    tok = AutoTokenizer.from_pretrained("models/production/tokenizer")
    model = TransformerClassifier(cfg["hf_checkpoint"], cfg["freeze_until"])
    model.load_state_dict(torch.load("models/production/model.pt", map_location="cpu"))
    model.eval()
    return tok, model, cfg

def classify(text: str):
    tok, model, cfg = load_model()
    clean = preprocess(text)
    enc = tok(clean, padding="max_length", truncation=True,
              max_length=cfg["max_length"], return_tensors="pt")
    with torch.no_grad():
        logp = model(enc["input_ids"], enc["attention_mask"])
    probs = logp.exp().squeeze().tolist()
    return dict(zip(cfg["labels"], probs))
```

**Critical:** the `@st.cache_resource` decorator loads the model once per app startup. Without it, every click reloads 400+ MB of weights and the free tier becomes unusable.

## 3.4 UI pages (matches thesis Figs. 11–13)

**Classifier page**
- Left: tabbed input (Text paste / PDF upload). "Analyze Text" button disabled until input ≥50 words.
- Right: top category + confidence %, six-bar confidence chart, character/word count, Export/Clear buttons.

**Session History page**
- Summary cards: total articles, categories used, average confidence, top category.
- Search bar + category/confidence filters + sort dropdown.
- Article list with inline category badges.
- Export All (CSV) + Clear History buttons.
- Data lives in `st.session_state` only — history resets on browser refresh. Acceptable for a demo app.

**About page**
- Thesis, team, supervisor, GitHub link.
- Model card: which model won, test-set metrics, known limitations (e.g., trained only on four Cambodian English outlets, may underperform on Khmer-language code-switched text).

## 3.5 Streamlit Cloud deployment

1. Push repo to GitHub (public).
2. Streamlit Cloud → New app → connect the repo → set main file to `app/streamlit_app.py`.
3. Free tier provides 1 GB RAM / 1 CPU.
4. First deploy takes ~10 minutes while it installs PyTorch and downloads the tokenizer.

**If the model file is >100 MB** (GitHub's hard limit), host it on Hugging Face Hub or Google Drive and download at app startup:

```python
@st.cache_resource
def ensure_model():
    import urllib.request, os
    path = "models/production/model.pt"
    if not os.path.exists(path):
        os.makedirs("models/production", exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, path)
    return path
```

**Performance target (thesis Table XIII):** under 5 seconds inference latency per article. Benchmark with articles of 100, 500, 1000, and 5000 words on the free tier to confirm. If DistilBERT is the winner, this is comfortable. If BERT/RoBERTa/ELECTRA wins and latency is tight, apply ONNX quantization.

## 3.6 Release checklist

- [ ] Public GitHub repo with README covering setup, usage, model card
- [ ] Streamlit Cloud URL live and accessible without login
- [ ] Supervisor + examiner can access the URL directly
- [ ] Screenshots of all three pages captured for Chapter 6
- [ ] Model file bundled in repo (if <100 MB) or hosted externally with download-on-first-run
- [ ] `.env.example` present; no credentials committed
- [ ] License file added (MIT or equivalent)
- [ ] Chapter 6 deployment section drafted using the screenshots and the live URL

**Part 3 deliverable:** live Streamlit URL + public GitHub repo + Chapter 6 documentation of the deployment process.
