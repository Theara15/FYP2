"""Base scraper interface shared by every source-specific scraper.

Every source implements :class:`BaseScraper` so that swapping or fixing a
source only requires editing one file.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class Article:
    source: str
    url: str
    title: str
    body: str
    category: str          # Normalized to one of the 6 target classes
    date: str | None
    scraped_at: str
    # ISO 639-1 code for the body language. Defaults to "en" so every
    # existing English-language scraper keeps emitting English-tagged
    # records without changes; non-English sources (e.g. the Khmer-
    # language Koh Santepheap scraper) override this when constructing
    # the dataclass.
    language: str = "en"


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
