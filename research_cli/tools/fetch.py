"""Fetch and extract main page text.

HTTP downloads run in parallel; trafilatura extraction is serialized
(lxml/trafilatura are not reliably thread-safe → malloc crashes otherwise).
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

import httpx
import trafilatura

from research_cli.tools.search import SearchResult

USER_AGENT = (
    "Mozilla/5.0 (compatible; ResearchCLI/0.1; +https://github.com/local/research-cli)"
)

# Protect trafilatura/lxml — concurrent extract() can free the same pointer twice.
_EXTRACT_LOCK = threading.Lock()


@dataclass(frozen=True)
class FetchedPage:
    title: str
    url: str
    text: str
    citation_id: int


def _extract_text(html: str, *, url: str, max_chars: int) -> str | None:
    with _EXTRACT_LOCK:
        extracted = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=False,
            favor_recall=True,
            url=url,
        )
    if not extracted:
        return None
    text = extracted.strip()
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0] + "…"
    return text or None


def fetch_page(
    url: str,
    *,
    client: httpx.Client | None = None,
    timeout: float = 12.0,
    max_chars: int = 4000,
) -> str | None:
    """Download *url* and extract main text, or None on failure."""
    owns_client = client is None
    client_obj = client
    try:
        if owns_client:
            client_obj = httpx.Client(
                follow_redirects=True,
                timeout=timeout,
                headers={"User-Agent": USER_AGENT},
            )
        assert client_obj is not None
        response = client_obj.get(url)
        response.raise_for_status()
        html = response.text
    except Exception:
        return None
    finally:
        if owns_client and client_obj is not None:
            client_obj.close()

    return _extract_text(html, url=url, max_chars=max_chars)


def _download_html(url: str, *, timeout: float) -> str | None:
    """Network-only fetch (thread-safe)."""
    try:
        with httpx.Client(
            follow_redirects=True,
            timeout=timeout,
            headers={"User-Agent": USER_AGENT},
        ) as client:
            response = client.get(url)
            response.raise_for_status()
            return response.text
    except Exception:
        return None


def fetch_ranked(
    results: list[SearchResult],
    *,
    limit: int = 6,
    max_chars: int = 4000,
    workers: int = 6,
    timeout: float = 12.0,
) -> list[FetchedPage]:
    """Download pages in parallel; extract text under a lock; preserve rank order."""
    candidates = results[: max(limit * 2, limit)]

    html_by_url: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_download_html, hit.url, timeout=timeout): hit
            for hit in candidates
        }
        for fut in as_completed(futures):
            hit = futures[fut]
            html = fut.result()
            if html:
                html_by_url[hit.url] = html

    pages: list[FetchedPage] = []
    for hit in candidates:
        if len(pages) >= limit:
            break
        html = html_by_url.get(hit.url)
        if not html:
            continue
        text = _extract_text(html, url=hit.url, max_chars=max_chars)
        if not text:
            continue
        pages.append(
            FetchedPage(
                title=hit.title,
                url=hit.url,
                text=text,
                citation_id=len(pages) + 1,
            )
        )
    return pages
