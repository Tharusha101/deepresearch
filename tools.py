"""Tools for the research agent: web search and content extraction."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS

logger = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

CACHE_DIR = Path(".cache")
CACHE_TTL = 60 * 60 * 24  # 24 hours

# Domains to skip (low quality / scrape-unfriendly)
BLOCKED_DOMAINS = {
    "reddit.com", "quora.com", "pinterest.com", "facebook.com",
    "twitter.com", "x.com", "instagram.com", "tiktok.com",
    "youtube.com", "linkedin.com", "amazon.com", "ebay.com",
}

# Preferred domains get pulled to the front
PREFERRED_DOMAINS = {
    ".edu", ".gov", ".org",
    "nature.com", "science.org", "ncbi.nlm.nih.gov", "arxiv.org",
    "bbc.com", "reuters.com", "apnews.com", "nytimes.com",
    "theguardian.com", "wired.com", "techcrunch.com", "arstechnica.com",
}


def _cache_path(key: str) -> Path:
    return CACHE_DIR / (hashlib.md5(key.encode()).hexdigest() + ".json")


def _cache_get(key: str) -> str | None:
    path = _cache_path(key)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if time.time() - data["ts"] < CACHE_TTL:
            return data["value"]
    except Exception:
        pass
    return None


def _cache_set(key: str, value: str) -> None:
    CACHE_DIR.mkdir(exist_ok=True)
    _cache_path(key).write_text(
        json.dumps({"ts": time.time(), "value": value}),
        encoding="utf-8",
    )


def _domain_score(url: str) -> int:
    """Higher = better. Used to sort URLs before scraping."""
    url_lower = url.lower()
    if any(bad in url_lower for bad in BLOCKED_DOMAINS):
        return -1
    score = 0
    for pref in PREFERRED_DOMAINS:
        if pref in url_lower:
            score += 1
    return score


class WebSearchTool:
    """Search the web using the ddgs library (DuckDuckGo, bot-resistant)."""

    def search(self, query: str, max_results: int = 5) -> list[dict[str, str]]:
        """Search DuckDuckGo, filter low-quality domains, rank preferred sources."""
        cached = _cache_get(f"search:{query}")
        if cached:
            return json.loads(cached)

        try:
            raw = list(DDGS().text(query, max_results=max_results * 2))
            results = []
            for r in raw:
                url = r.get("href", "")
                score = _domain_score(url)
                if score < 0:
                    continue
                results.append({
                    "title": r.get("title", ""),
                    "url": url,
                    "snippet": r.get("body", ""),
                    "_score": score,
                })

            results.sort(key=lambda r: r["_score"], reverse=True)
            results = results[:max_results]
            for r in results:
                del r["_score"]

            _cache_set(f"search:{query}", json.dumps(results))
            return results

        except Exception as e:
            logger.error(f"Search failed for '{query}': {e}")
            return []


class WebScrapeTool:
    """Extract readable text content from a webpage."""

    def scrape(self, url: str, max_chars: int = 3000) -> str | None:
        """Fetch a URL and extract the main text content."""
        cached = _cache_get(f"scrape:{url}")
        if cached is not None:
            return cached or None

        try:
            resp = requests.get(url, headers=HEADERS, timeout=10)
            resp.raise_for_status()

            soup = BeautifulSoup(resp.text, "html.parser")

            # Remove noise elements
            for tag in soup(["script", "style", "nav", "header", "footer",
                             "aside", "iframe", "form", "button"]):
                tag.decompose()

            # Try to find the main content area
            main = (
                soup.find("article")
                or soup.find("main")
                or soup.find("div", class_=re.compile(r"content|article|post|entry", re.I))
                or soup.find("body")
            )

            if not main:
                return None

            text = main.get_text(separator="\n", strip=True)

            # Clean up excessive whitespace
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            text = "\n".join(lines)

            # Truncate
            if len(text) > max_chars:
                text = text[:max_chars] + "..."

            result = text if len(text) > 50 else None
            _cache_set(f"scrape:{url}", result or "")
            return result

        except Exception as e:
            logger.debug(f"Scrape failed for {url}: {e}")
            return None
