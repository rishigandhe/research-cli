"""DuckDuckGo web search with ranking and junk-host filtering."""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlparse

from ddgs import DDGS

_PRIMARY_HOST_HINTS = (
    "wikipedia.org",
    ".gov",
    ".edu",
    "europa.eu",
    "who.int",
    "nih.gov",
    "arxiv.org",
    "huggingface.co",
    "nature.com",
    "science.org",
    "acm.org",
    "ieee.org",
)

_DEMOTE_HOSTS = (
    "pinterest.",
    "quora.",
    "reddit.",
    "tiktok.",
    "facebook.",
    "instagram.",
    "linkedin.com",
    "medium.com",
)

# Hard-filter: download mirrors, app-store spam, low-signal glossary farms.
_JUNK_HOST_PATTERNS = (
    "softmany.",
    "softonic.",
    "filehippo.",
    "cnet.com/download",
    "download.",
    "uptodown.",
    "apkpure.",
    "apps.apple.com",
    "play.google.com",
)

_JUNK_PATH_HINTS = (
    "/download",
    "/downloads/",
    "/soft/",
    "/cheatsheet",
    "/slides/",
    "/pulse/",
)


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str


def web_search(query: str, *, max_results: int = 5) -> list[SearchResult]:
    """Return organic web results for *query*, best-effort."""
    results: list[SearchResult] = []
    try:
        with DDGS() as ddgs:
            raw = list(ddgs.text(query, max_results=max_results))
    except Exception:
        return results

    for item in raw:
        url = (item.get("href") or item.get("link") or "").strip()
        if not url:
            continue
        results.append(
            SearchResult(
                title=(item.get("title") or url).strip(),
                url=url,
                snippet=(item.get("body") or item.get("snippet") or "").strip(),
            )
        )
    return results


def search_many(
    queries: list[str],
    *,
    per_query: int = 5,
) -> list[SearchResult]:
    """Search each query (in parallel) and dedupe by URL (first win by query order)."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    if not queries:
        return []

    by_query: dict[str, list[SearchResult]] = {}
    with ThreadPoolExecutor(max_workers=min(4, len(queries))) as pool:
        futures = {
            pool.submit(web_search, q, max_results=per_query): q for q in queries
        }
        for fut in as_completed(futures):
            q = futures[fut]
            by_query[q] = fut.result()

    seen: set[str] = set()
    merged: list[SearchResult] = []
    for q in queries:
        for hit in by_query.get(q, []):
            key = hit.url.rstrip("/").lower()
            if key in seen:
                continue
            seen.add(key)
            merged.append(hit)
    return merged


def is_junk_url(url: str) -> bool:
    """True for download mirrors and other low-signal pages."""
    lowered = url.lower()
    host = urlparse(url).netloc.lower()
    path = urlparse(url).path.lower()
    if any(p in lowered for p in _JUNK_HOST_PATTERNS):
        return True
    if "/cheatsheet" in path or "/slides/" in path:
        return True
    if "linkedin.com" in host and "/pulse/" in path:
        return True
    if any(p in path for p in _JUNK_PATH_HINTS) and not any(
        h in host for h in ("github.com", "wikipedia.org", "arxiv.org")
    ):
        if "github.com" not in host:
            return True
    return False


def is_junk_title(title: str) -> bool:
    """Drop aggregator titles that glue many dictionary definitions together."""
    low = title.lower()
    if title.count(" - ") >= 3 or title.count(" | ") >= 3:
        return True
    if len(title) > 160 and low.count("what is") >= 2:
        return True
    if "everything you need to know" in low or "cheatsheet" in low:
        return True
    return False


def _host_score(url: str, entity: str) -> int:
    host = urlparse(url).netloc.lower()
    path = urlparse(url).path.lower()
    score = 0
    if any(h in host for h in _PRIMARY_HOST_HINTS):
        score += 5
    if any(h in host for h in ("geeksforgeeks.org", "docs.oracle.com", "cppreference.com")):
        score += 3
    entity_key = entity.lower().replace(" ", "")
    if entity_key and entity_key in host.replace("-", "").replace(".", ""):
        score += 4
    if any(bad in host for bad in _DEMOTE_HOSTS):
        score -= 3
    if "/cheatsheet" in path or "/slides/" in path:
        score -= 6
    return score


_ACRONYM_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "rag": ("retrieval", "augmented", "generation"),
    "llm": ("large", "language", "model"),
    "api": ("application", "programming", "interface"),
}

_ENTITY_ALIASES: dict[str, tuple[str, ...]] = {
    "hash map": ("hash map", "hashmap", "hash table", "hashtable"),
    "hashmap": ("hash map", "hashmap", "hash table", "hashtable"),
    "rate limiter": ("rate limit", "rate limiting", "throttl"),
    "kubernetes": ("kubernetes", "k8s"),
}


def _topic_score(result: SearchResult, entity: str) -> int:
    """Prefer pages that mention the entity or its expanded meaning."""
    blob = f"{result.title} {result.url} {result.snippet}".lower()
    ent = entity.lower()
    score = 0
    if ent and ent in blob:
        score += 3
    for alias in _ENTITY_ALIASES.get(ent, ()):
        if alias in blob:
            score += 5
            break
    expansion = _ACRONYM_EXPANSIONS.get(ent)
    if expansion and all(tok in blob for tok in expansion):
        score += 6
    # Hard demote obvious wrong-sense collisions for short acronyms.
    if ent == "rag":
        if "retrieval" not in blob:
            if any(
                bad in blob
                for bad in (
                    "song",
                    "album",
                    "synonym",
                    "vocabulary.com",
                    "dictionary",
                    "project management",
                    "risk assessment",
                    "rag status",
                    "red amber",
                )
            ):
                score -= 10
        else:
            score += 4
    return score


def rank_and_filter(
    results: list[SearchResult],
    entity: str,
) -> list[SearchResult]:
    """Drop junk URLs/titles, then rank by topic + host quality."""
    cleaned: list[SearchResult] = []
    for r in results:
        if is_junk_url(r.url) or is_junk_title(r.title):
            continue
        cleaned.append(r)
    return sorted(
        cleaned,
        key=lambda r: (
            _topic_score(r, entity),
            _host_score(r.url, entity),
            entity.lower() in r.title.lower() if entity else False,
        ),
        reverse=True,
    )
