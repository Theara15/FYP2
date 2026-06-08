"""Scrapers package for the Cambodian English News Classification project.

Each source-specific scraper inherits from :class:`BaseScraper` and implements
``harvest_urls``, ``extract_article`` and ``verify_site``. See Part 1 of the
IMPLEMENTATION_GUIDE.md for details.
"""

from .base_scraper import Article, BaseScraper

__all__ = ["Article", "BaseScraper"]
