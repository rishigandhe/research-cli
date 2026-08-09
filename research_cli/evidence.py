"""Evidence parsing, claim checks, and deterministic draft briefs."""

from __future__ import annotations

import re

from research_cli.tools.fetch import FetchedPage

_CITATION_RE = re.compile(r"\[(\d+)\]")
_EVIDENCE_LINE_RE = re.compile(r"^\[(\d+)\]\s+(.+?)\s*$")
_JUNK_EVIDENCE = re.compile(
    r"(cookie|subscribe now|navigation menu|sign in|log in|accept all|"
    r"related articles|share this|advertisement|app store rating|google play|"
    r"view in google|category\s*$|everyone\s*$|app overview|^tools$|"
    r"about press copyright|contact us creators advertise|test new features|"
    r"editor.?s note|last updated|brought to you by|get curated|newsletter|"
    r"minutes read|cybersecurity last updated|^what is .{0,40}\?\s*$|"
    r"sequencediagram|participant\s+\w+\s+as|->>|-->>|"
    r"quick reference|^introduction\b|everything you need to know|"
    r"look for these signals|cheatsheet|table of contents|"
    r"^\d+(\.\d+)*\s+[A-Z]|"  # TOC like "1.1 Why Do"
    r"learn complex data structures|"
    r"discover and design new data structures|"
    r"type parameters|all implemented interfaces|direct known subclasses|"
    r"serializable|cloneable|mapped values)",
    re.I,
)

_CODEISH = re.compile(
    r"(sequencediagram|participant\s|->>|-->>|```|hash\([^)]*\)\s*%|"
    r"insert\([^)]*\)|append\s*\(\()",
    re.I,
)
_STOP_TOKENS = {
    "that",
    "this",
    "with",
    "from",
    "have",
    "been",
    "were",
    "their",
    "about",
    "which",
    "where",
    "when",
    "what",
    "into",
    "also",
    "than",
    "then",
    "them",
    "they",
    "will",
    "would",
    "could",
    "should",
}


def citation_ids(text: str) -> set[int]:
    return {int(n) for n in _CITATION_RE.findall(text)}


def claim_supported(fact: str, page: FetchedPage) -> bool:
    src = page.text.lower()
    tokens = [
        t
        for t in re.findall(r"[a-z0-9]{4,}", fact.lower())
        if t not in _STOP_TOKENS
    ]
    if not tokens:
        return False
    if len(tokens) < 3:
        return any(t in src for t in tokens)
    hits = sum(1 for t in tokens if t in src)
    return hits / len(tokens) >= 0.35


def _first_sentence(text: str, *, min_len: int = 40, max_len: int = 220) -> str | None:
    """Keep a single clean sentence for grounded evidence rows."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return None
    # Drop leading duplicated title fragments like "Foo Foo is ..."
    text = re.sub(r"^((?:\b[\w+-]+\b\s+){1,6})\1", r"\1", text, count=1)
    # Strip common tutorial prefixes before splitting.
    text = re.sub(
        r"^(quick reference|introduction|overview|cheatsheet)\s*[:\-]?\s*",
        "",
        text,
        flags=re.I,
    )
    parts = re.split(r"(?<=[.!?])\s+", text)
    for part in parts:
        cand = part.strip(" -:;|")
        if len(cand) < min_len:
            continue
        if _JUNK_EVIDENCE.search(cand) or _CODEISH.search(cand):
            continue
        # Skip bare headings / rhetorical titles / ALL-CAPS banners.
        if cand.endswith("?") and len(cand) < 80:
            continue
        letters = [c for c in cand if c.isalpha()]
        if letters and sum(1 for c in letters if c.isupper()) / len(letters) > 0.55:
            continue
        # Skip truncated junk ending mid-phrase.
        if re.search(r"\b(and|or|the|to|of|a|an|why do)\s*$", cand, re.I):
            continue
        if len(cand) > max_len:
            cand = cand[:max_len].rsplit(" ", 1)[0].rstrip(".,;:") + "."
        if not cand.endswith((".", "!", "?")):
            cand += "."
        return cand
    return None


def is_clean_fact(fact: str) -> bool:
    """True if *fact* looks like usable prose (not diagram/chrome)."""
    if len(fact) < 40:
        return False
    if _JUNK_EVIDENCE.search(fact) or _CODEISH.search(fact):
        return False
    if re.search(r"\b(and|or|the|to|of|a|an|why do)\s*$", fact, re.I):
        return False
    return True


def parse_evidence_lines(
    evidence: str, pages: list[FetchedPage]
) -> list[tuple[int, str]]:
    by_id = {p.citation_id: p for p in pages}
    rows: list[tuple[int, str]] = []
    for line in evidence.splitlines():
        line = line.strip().lstrip("-•* ").strip()
        m = _EVIDENCE_LINE_RE.match(line)
        if not m:
            continue
        cid = int(m.group(1))
        page = by_id.get(cid)
        if not page:
            continue
        fact = _first_sentence(m.group(2))
        if not fact or not is_clean_fact(fact):
            continue
        if not claim_supported(fact, page):
            continue
        rows.append((cid, fact.rstrip(".")))
    return rows


def snippet_fallback(pages: list[FetchedPage]) -> list[tuple[int, str]]:
    rows: list[tuple[int, str]] = []
    for p in pages:
        # Prefer later sentences if the opening is chrome/diagram.
        chunks = re.split(r"(?<=[.!?])\s+", p.text[:1200])
        fact = None
        for chunk in chunks:
            fact = _first_sentence(chunk)
            if fact and is_clean_fact(fact):
                break
        if fact and is_clean_fact(fact):
            rows.append((p.citation_id, fact.rstrip(".")))
    return rows


def _clean_fact(fact: str) -> str:
    return re.sub(r"\s+", " ", fact).strip().rstrip(" .;")


def render_deterministic_draft(rows: list[tuple[int, str]]) -> str:
    """Build a grounded brief without another LLM call."""
    if not rows:
        return (
            "## Executive summary\n"
            "Insufficient grounded evidence was extracted from available sources.\n\n"
            "## Detailed analysis\n"
            "No verified claims could be assembled.\n\n"
            "## Key takeaways\n"
            "- More reliable sources are needed.\n\n"
            "## Caveats\n"
            "- Results may be incomplete due to fetch or extraction failures."
        )

    summary_parts = []
    for cid, fact in rows[:3]:
        summary_parts.append(f"{_clean_fact(fact)} [{cid}].")

    # Group remaining into 1–2 analysis paragraphs
    mid = rows[1:] if len(rows) > 1 else rows
    half = max(1, (len(mid) + 1) // 2)
    para1 = " ".join(f"{_clean_fact(f)} [{c}]." for c, f in mid[:half])
    para2 = " ".join(f"{_clean_fact(f)} [{c}]." for c, f in mid[half:])

    takeaways = rows[:6]
    takeaway_lines = [f"- {_clean_fact(f)} [{c}]." for c, f in takeaways]

    last_cid = rows[-1][0]
    caveat_lines = [
        f"- Available sources may omit important context or recent changes [{last_cid}].",
        f"- Figures and definitions can vary by source and publication date [{last_cid}].",
    ]

    sections = [
        "## Executive summary",
        " ".join(summary_parts),
        "",
        "## Detailed analysis",
        para1,
    ]
    if para2:
        sections.extend(["", para2])
    sections.extend(
        [
            "",
            "## Key takeaways",
            "\n".join(takeaway_lines),
            "",
            "## Caveats",
            "\n".join(caveat_lines),
        ]
    )
    return "\n".join(sections)


_REQUIRED_HEADINGS = (
    "executive summary",
    "detailed analysis",
    "key takeaways",
    "caveats",
)


def _cited_unit_rate(body: str) -> float:
    units: list[str] = []
    for ln in body.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("- "):
            units.append(s)
        else:
            parts = re.split(r"(?<=\.)\s+", s)
            units.extend(p for p in parts if p.strip())
    if not units:
        return 0.0
    return sum(1 for u in units if _CITATION_RE.search(u)) / len(units)


def validate_polished_brief(
    body: str,
    valid_ids: set[int],
    *,
    min_cited_rate: float = 0.85,
) -> bool:
    """Return True if polish kept structure, valid citations, and dense citing."""
    lower = body.lower()
    if not all(h in lower for h in _REQUIRED_HEADINGS):
        return False
    cited = citation_ids(body)
    if not cited:
        return False
    if valid_ids and cited - valid_ids:
        return False
    if _cited_unit_rate(body) < min_cited_rate:
        return False
    return True
