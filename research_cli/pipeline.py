"""Plan → search → fetch → evidence → draft → synth → save."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from rich.console import Console
from rich.panel import Panel

from research_cli import llm
from research_cli.brief import assemble_brief, write_brief
from research_cli.context import (
    DEPTH_PRESETS,
    Depth,
    Intent,
    ResearchContext,
    Turn,
    brief_summary_from_body,
    build_context,
)
from research_cli.display import depth_label, domain_label, intent_label
from research_cli.evidence import (
    parse_evidence_lines,
    render_deterministic_draft,
    snippet_fallback,
    validate_polished_brief,
)
from research_cli.prompts import (
    build_evidence_prompt,
    build_plan_prompt,
    build_synth_prompt,
)
from research_cli.tools.fetch import FetchedPage, fetch_ranked
from research_cli.tools.search import rank_and_filter, search_many

console = Console()

_BROADENERS = (
    "alternative",
    "alternatives",
    " vs ",
    "versus",
    "best ",
    "competitor",
    "competitors",
    "similar to",
)


@dataclass
class ResearchResult:
    path: Path
    question: str
    entity: str
    intent: str
    body: str
    summary: str
    source_hosts: list[str]
    turn: Turn


# Common technical acronyms — expand in queries to avoid dictionary/song collisions.
_ACRONYM_EXPANSIONS: dict[str, str] = {
    "rag": "retrieval augmented generation",
    "llm": "large language model",
    "llms": "large language models",
    "api": "application programming interface",
    "nlp": "natural language processing",
    "ml": "machine learning",
    "ai": "artificial intelligence",
    "gpt": "generative pretrained transformer",
    "rlhf": "reinforcement learning from human feedback",
}

# Extra search phrases for entities that have common alternate names.
_ENTITY_QUERY_ALIASES: dict[str, tuple[str, ...]] = {
    "hash map": ("hash table", "hashmap"),
    "hashmap": ("hash table", "hash map"),
    "rate limiter": ("rate limiting",),
}

# Wrong-sense tokens to drop for known acronyms (AI/tech reading).
_ACRONYM_NEGATIVES: dict[str, tuple[str, ...]] = {
    "rag": (
        "project management",
        "risk assessment",
        "rag chart",
        "rag status",
        "agile",
        "red amber green",
        "red/amber/green",
    ),
}


def _flatten_query_items(data: list) -> list[str]:
    """Flatten nested JSON arrays the model sometimes returns."""
    out: list[str] = []
    for item in data:
        if isinstance(item, list):
            out.extend(_flatten_query_items(item))
        elif isinstance(item, dict):
            q = item.get("query") or item.get("q") or item.get("text")
            if q:
                out.append(str(q).strip())
        else:
            s = str(item).strip().strip(",").strip()
            if not s:
                continue
            # Models often emit a stringified JSON array as one element.
            if s[0] in "[{":
                try:
                    nested = json.loads(s.rstrip(","))
                except json.JSONDecodeError:
                    # Try wrapping / fixing trailing commas
                    try:
                        nested = json.loads(s.rstrip(",").replace("'", '"'))
                    except json.JSONDecodeError:
                        nested = None
                if isinstance(nested, list):
                    out.extend(_flatten_query_items(nested))
                    continue
                if isinstance(nested, dict):
                    out.extend(_flatten_query_items([nested]))
                    continue
            # Pull quoted segments out of half-parsed junk.
            quoted = re.findall(r'"([^"\n]{3,80})"|\'([^\'\n]{3,80})\'', s)
            if quoted and ("[" in s or "]" in s):
                for a, b in quoted:
                    cand = (a or b).strip()
                    if cand and cand not in {"query", "slots", "q", "text"}:
                        out.append(cand)
                continue
            out.append(s)
    return out


def _parse_queries(raw: str, fallback: str) -> list[str]:
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()
    try:
        data = json.loads(text)
        if isinstance(data, list):
            queries = _flatten_query_items(data)
            if queries:
                return queries[:4]
        if isinstance(data, dict):
            queries = _flatten_query_items([data])
            if queries:
                return queries[:4]
    except json.JSONDecodeError:
        pass
    # Last resort: collect quoted strings that look like queries.
    quoted = re.findall(r'"([^"\n]{3,80})"', text)
    if len(quoted) >= 2:
        skip = {"query", "slots", "q", "text", "overview", "how it works"}
        cleaned = [q for q in quoted if q.lower() not in skip]
        if cleaned:
            return cleaned[:4]
    lines = [ln.strip("-• \t") for ln in text.splitlines() if ln.strip()]
    return ([ln for ln in lines if ln][:4]) or [fallback]


def enforce_entity_queries(
    queries: list[str],
    entity: str,
    question: str,
    *,
    max_queries: int = 4,
) -> list[str]:
    allow_compare = any(
        tok in question.lower()
        for tok in ("alternative", "vs", "versus", "compare", "competitor", "best")
    )
    expansion = _ACRONYM_EXPANSIONS.get(entity.lower())
    negatives = _ACRONYM_NEGATIVES.get(entity.lower(), ())
    aliases = _ENTITY_QUERY_ALIASES.get(entity.lower(), ())
    cleaned: list[str] = []
    for q in queries:
        ql = f" {q.lower()} "
        if not allow_compare and any(b in ql for b in _BROADENERS):
            continue
        if any(neg in q.lower() for neg in negatives):
            continue
        if entity.lower() not in q.lower() and not any(a in q.lower() for a in aliases):
            q = f"{entity} {q}"
        if expansion and expansion not in q.lower() and len(entity) <= 4:
            q = f"{q} {expansion}"
        cleaned.append(q)
    # Ensure at least one alias query for entities with alternate names.
    for alias in aliases[:1]:
        cleaned.append(f"{alias} definition")
        cleaned.append(f"{alias} when to use")
    if not cleaned:
        if expansion:
            cleaned = [
                f"{entity} {expansion}",
                f"{entity} {expansion} how it works",
                f"{entity} {expansion} when to use",
                f"{entity} {expansion} limitations",
            ]
        else:
            cleaned = [
                f"{entity} overview",
                f"{entity} how it works",
                f"{entity} history",
                f"{entity} limitations criticism",
            ]
    seen: set[str] = set()
    out: list[str] = []
    for q in cleaned:
        key = q.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(q)
    return out[:max_queries]


def heuristic_queries(ctx: ResearchContext, *, max_queries: int) -> list[str]:
    """Fast query plan without an LLM call — good enough for simple questions."""
    entity = ctx.entity
    expansion = _ACRONYM_EXPANSIONS.get(entity.lower())
    aliases = _ENTITY_QUERY_ALIASES.get(entity.lower(), ())
    qlow = ctx.question.lower()

    # Priority-ordered; truncated to max_queries after enforce.
    base: list[str] = []
    if expansion:
        base.append(f"{entity} {expansion}")
    base.append(f"what is {entity}")
    if "when" in qlow or "use" in qlow:
        base.append(f"{entity} when to use")
    if ctx.intent == Intent.HOW:
        base.append(f"{entity} how it works")
    else:
        base.append(f"{entity} overview")
    base.append(f"{entity} how it works")
    for alias in aliases[:1]:
        base.append(f"{alias} definition")
    return enforce_entity_queries(base, entity, ctx.question, max_queries=max_queries)


def _should_skip_llm_plan(ctx: ResearchContext) -> bool:
    """Skip planning LLM for simple what-is / how questions at fast/normal depth."""
    if ctx.history:
        return False
    if ctx.depth == "deep":
        return False
    return ctx.intent in {Intent.WHAT_IS, Intent.HOW, Intent.GENERAL}


def plan_queries(ctx: ResearchContext, *, max_queries: int) -> list[str]:
    if _should_skip_llm_plan(ctx):
        return heuristic_queries(ctx, max_queries=max_queries)

    raw = llm.chat(
        [
            {"role": "system", "content": build_plan_prompt(ctx)},
            {
                "role": "user",
                "content": (
                    f"User question:\n{ctx.question}\n\n"
                    f"Primary entity hint: {ctx.entity}\n\n"
                    "Return the JSON array of search queries now."
                ),
            },
        ],
        temperature=0.1,
        max_tokens=256,
    )
    return enforce_entity_queries(
        _parse_queries(raw, ctx.question),
        ctx.entity,
        ctx.question,
        max_queries=max_queries,
    )


def _sources_for_prompt(pages: list[FetchedPage], *, max_chars: int = 1600) -> str:
    """Trim page text so evidence LLM calls stay fast on local models."""
    blocks: list[str] = []
    for p in pages:
        text = p.text
        if len(text) > max_chars:
            text = text[:max_chars].rsplit(" ", 1)[0] + "…"
        blocks.append(
            f"### Source [{p.citation_id}]\nTitle: {p.title}\nURL: {p.url}\n\n{text}\n"
        )
    return "\n".join(blocks)


def extract_evidence_rows(
    ctx: ResearchContext, pages: list[FetchedPage]
) -> list[tuple[int, str]]:
    ctx.valid_citation_ids = [p.citation_id for p in pages]
    id_list = ", ".join(str(i) for i in ctx.valid_citation_ids)

    # Fast path: skip evidence LLM, use cleaned snippets (still claim-filtered).
    if ctx.depth == "fast":
        rows = snippet_fallback(pages)
        return rows[:8] if rows else []

    messages: list[dict[str, str]] = [
        {"role": "system", "content": build_evidence_prompt(ctx)},
        {
            "role": "user",
            "content": (
                f"User question:\n{ctx.question}\n\n"
                f"Valid source ids: {id_list}\n\n"
                f"Sources:\n{_sources_for_prompt(pages)}\n\n"
                "Write the evidence lines now."
            ),
        },
    ]
    rows: list[tuple[int, str]] = []
    attempts = 1 if ctx.depth == "normal" else 2
    for _ in range(attempts):
        raw = llm.chat(messages, temperature=0.1, max_tokens=768)
        rows = parse_evidence_lines(raw, pages)
        if len(rows) >= 4:
            return rows[:10]
        messages.extend(
            [
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": (
                        f"Need 6-10 verified `[n] fact` lines using ids {id_list}. "
                        f"Only {len(rows)} valid grounded lines. Try again."
                    ),
                },
            ]
        )
    return rows[:10] if rows else snippet_fallback(pages)


def polish_brief(ctx: ResearchContext, draft: str) -> str:
    valid = set(ctx.valid_citation_ids)
    id_list = ", ".join(str(i) for i in sorted(valid)) if valid else ""
    body = llm.chat(
        [
            {"role": "system", "content": build_synth_prompt(ctx)},
            {
                "role": "user",
                "content": (
                    f"User question:\n{ctx.question}\n\n"
                    f"Valid citation ids: {id_list}\n\n"
                    f"Draft brief to rewrite into a detailed summary:\n{draft}\n\n"
                    "Rewrite the finished brief now."
                ),
            },
        ],
        temperature=0.2,
        max_tokens=1400 if ctx.depth != "deep" else 2048,
    )
    body = re.sub(
        r"\n##\s*Sources\b.*$",
        "",
        body.strip(),
        flags=re.I | re.S,
    ).rstrip()
    if validate_polished_brief(body, valid):
        return body
    return draft


def synthesize(ctx: ResearchContext, pages: list[FetchedPage]) -> str:
    rows = extract_evidence_rows(ctx, pages)
    if not rows:
        raise RuntimeError("No evidence could be extracted from fetched pages.")
    draft = render_deterministic_draft(rows)
    # Fast depth: skip polish LLM — draft is already cited.
    if ctx.depth == "fast":
        return draft
    return polish_brief(ctx, draft)


def run_research(
    question: str,
    *,
    max_sources: int | None = None,
    out_dir: Path | str = "briefs",
    history: list[Turn] | None = None,
    depth: Depth = "normal",
) -> ResearchResult:
    question = question.strip()
    if not question:
        raise ValueError("question must not be empty")

    presets = DEPTH_PRESETS[depth]
    source_limit = max_sources if max_sources is not None else presets["sources"]
    max_chars = presets["chars"]
    max_queries = presets["queries"]

    ctx = build_context(question, history=history, depth=depth)
    out_path = Path(out_dir)

    console.print()
    console.print(f"[bold]Question[/bold]  {question}")
    console.print(
        f"[dim]Expert[/dim]    {domain_label(ctx.domain)}\n"
        f"[dim]Focus[/dim]     {intent_label(ctx.intent)} · "
        f"topic [cyan]{ctx.entity}[/cyan] · {depth_label(ctx.depth)}"
    )
    console.print()

    with console.status("[bold]1/4 Planning searches…"):
        queries = plan_queries(ctx, max_queries=max_queries)
    console.print(
        Panel(
            "\n".join(f"• {q}" for q in queries),
            title="1/4  Search plan",
            border_style="blue",
        )
    )

    with console.status("[bold]2/4 Searching the web…"):
        hits = rank_and_filter(search_many(queries, per_query=5), ctx.entity)
    console.print(f"[dim]2/4[/dim] Found [cyan]{len(hits)}[/cyan] unique pages")

    with console.status(f"[bold]3/4 Reading up to {source_limit} sources…"):
        pages = fetch_ranked(hits, limit=source_limit, max_chars=max_chars)
    console.print(f"[dim]3/4[/dim] Read [cyan]{len(pages)}[/cyan] sources")
    if not pages:
        raise RuntimeError(
            "Couldn’t fetch any pages. Check your network and try again."
        )

    ctx.source_hosts = [urlparse(p.url).netloc for p in pages]
    ctx.valid_citation_ids = [p.citation_id for p in pages]

    with console.status("[bold]4/4 Writing cited brief…"):
        body = synthesize(ctx, pages)

    markdown = assemble_brief(question, body, pages)
    path = write_brief(markdown, question, out_path)
    summary = brief_summary_from_body(body)
    turn = Turn(
        question=question,
        entity=ctx.entity,
        intent=ctx.intent,
        domain=ctx.domain,
        summary=summary,
        source_hosts=ctx.source_hosts,
    )
    console.print()
    console.print(
        Panel(
            markdown,
            title="Your brief",
            subtitle=str(path),
            border_style="green",
        )
    )
    console.print(f"[bold green]Saved[/bold green] {path.resolve()}")
    return ResearchResult(
        path=path,
        question=question,
        entity=ctx.entity,
        intent=ctx.intent.value,
        body=body,
        summary=summary,
        source_hosts=ctx.source_hosts,
        turn=turn,
    )
