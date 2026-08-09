"""Markdown brief helpers."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

from research_cli.tools.fetch import FetchedPage


def slugify(text: str, *, max_len: int = 48) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    if not slug:
        slug = "brief"
    return slug[:max_len].rstrip("-")


def sources_block(pages: list[FetchedPage]) -> str:
    lines = ["## Sources", ""]
    for page in pages:
        lines.append(f"[{page.citation_id}] {page.title} — {page.url}")
    return "\n".join(lines)


def assemble_brief(
    question: str,
    body: str,
    pages: list[FetchedPage],
) -> str:
    """Ensure Sources section exists and prepend metadata header."""
    body = body.strip()
    body = re.sub(
        r"\n##\s*Sources\b.*$",
        "",
        body,
        flags=re.IGNORECASE | re.DOTALL,
    ).rstrip()

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    header = (
        f"# Research brief\n\n"
        f"**Question:** {question}\n\n"
        f"**Generated:** {stamp}\n\n"
        f"---\n\n"
    )
    return f"{header}{body}\n\n{sources_block(pages)}\n"


def write_brief(markdown: str, question: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"{stamp}-{slugify(question)}.md"
    path.write_text(markdown, encoding="utf-8")
    return path
