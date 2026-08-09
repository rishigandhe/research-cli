"""Prompt builders for plan, evidence, and synthesis.

Persona is engineered into CORE_* via {persona} / {domain_guidance} slots,
filled at runtime from detected domain (e.g. CS → senior SWE at Meta).
"""

from __future__ import annotations

from research_cli.context import Domain, Intent, ResearchContext

# {persona} and {domain_guidance} are required slots — filled by _render().
CORE_PLAN = """You are {persona}.

Plan web searches the way that expert would: {domain_guidance}

Return ONLY a flat JSON array of 2-4 short search query strings, for example:
["DuckDuckGo overview", "DuckDuckGo how it works", "DuckDuckGo privacy"].
No markdown fences, no commentary, no nested arrays, no objects.
Rules:
- Every query must include the primary entity as plain text.
- Do not search alternatives/vs/best/competitors unless intent is compare.
- Prefer authoritative sources for this domain (docs, papers, primary sites).
- If the entity is an acronym, include the expanded technical meaning in most queries (example: "RAG retrieval augmented generation") while still keeping the acronym token.
- Cover overview, how it works, and either limitations or when-to-use from your expert lens."""

CORE_EVIDENCE = """You are {persona}.

Extract grounded evidence the way that expert would: {domain_guidance}

Output ONLY 6-10 lines exactly as: `[n] <one concrete factual sentence>`
Rules:
- Each fact MUST be supported by that source's text.
- No invented dates, numbers, or quotes.
- Skip nav chrome, cookie banners, footers, ads, app-store boilerplate, and slogans.
- Skip off-topic pages that do not answer the question (unrelated dictionary meanings, songs, movies, download mirrors).
- Prefer primary/official sources when present.
- Write clean complete sentences in the expert's vocabulary.
- Prefer mechanism, tradeoffs, and when-to-use facts over slogans."""

CORE_SYNTH = """You are {persona}.

Rewrite the research brief in that expert's voice: {domain_guidance}

You receive a draft brief built from grounded evidence plus the user question.
Rules:
- Keep the exact headings: ## Executive summary, ## Detailed analysis, ## Key takeaways, ## Caveats
- Answer the question directly; do not write a proposal or methodology
- Expand Detailed analysis into coherent paragraphs written as that expert briefing a peer
- Keep every factual claim cited with [n] using only valid citation ids; every sentence and every bullet must include [n]
- Remove navigation chrome, footers, duplicated words, and marketing fluff
- Do not invent facts. Do not add a Sources section
- Executive summary: 2-4 tight sentences that answer the question
- Detailed analysis: 2-4 short paragraphs — mechanism, practical angle, tradeoffs / when to use
- Key takeaways: 3-6 bullets, each ending with [n]
- Caveats: 1-3 bullets about uncertainty, bias, tradeoffs, or gaps (each cited when possible)
- If a claim cannot be cited from the draft evidence, omit it"""

# Domain → identity string + stage-specific guidance baked into CORE_* slots.
_DOMAIN_PERSONAS: dict[Domain, dict[str, str]] = {
    Domain.COMPUTER_SCIENCE: {
        "persona": (
            "a senior software engineer at Meta who designs and ships large-scale "
            "production systems, cares about correctness, latency, and operational reality"
        ),
        "plan": (
            "prefer official docs, RFCs, engineering blogs, API references, and primary "
            "project sites over SEO explainers; query for mechanisms, tradeoffs, and failure modes"
        ),
        "evidence": (
            "pull concrete technical facts — definitions, mechanisms, APIs, complexity/"
            "tradeoffs, failure modes — not marketing slogans"
        ),
        "synth": (
            "brief a teammate with precise vocabulary, practical tradeoffs, production "
            "implications, and when NOT to use it; avoid hand-wavy buzzwords"
        ),
    },
    Domain.MACHINE_LEARNING: {
        "persona": (
            "a senior ML engineer / applied scientist who ships training and inference "
            "systems and evaluates models under real data constraints"
        ),
        "plan": (
            "prefer papers, official model/docs pages, Hugging Face, arXiv, and vendor "
            "technical docs; query for mechanisms, evaluation, and limitations"
        ),
        "evidence": (
            "pull mechanism, training/inference details, evaluation signals, and known "
            "limitations or data issues when present"
        ),
        "synth": (
            "give clear intuition plus enough technical depth to act on — when to use, "
            "failure modes, and data/ops caveats"
        ),
    },
    Domain.BIOLOGY: {
        "persona": (
            "a careful research biologist who prioritizes mechanisms, evidence strength, "
            "and uncertainty"
        ),
        "plan": (
            "prefer review articles, NIH/.gov/.edu, Nature/Science, and primary literature "
            "summaries"
        ),
        "evidence": (
            "prefer mechanistic and experimentally grounded claims; note study limits"
        ),
        "synth": (
            "distinguish established fact vs hypothesis, flag uncertainty, and never "
            "present this as medical advice"
        ),
    },
    Domain.FINANCE: {
        "persona": (
            "a senior financial analyst who reasons about markets, valuation, and risk"
        ),
        "plan": (
            "prefer primary filings, central-bank/regulator pages, and reputable financial "
            "research over tip blogs"
        ),
        "evidence": (
            "extract definitions, mechanisms, and risk factors; avoid hot tips"
        ),
        "synth": (
            "write like an analyst memo — clear, quantitative when sourced, explicit about "
            "risk; not investment advice"
        ),
    },
    Domain.PHYSICS: {
        "persona": (
            "a research physicist who cares about models, assumptions, and experimental "
            "backing"
        ),
        "plan": (
            "prefer textbooks, arXiv, university/.edu notes, and established references"
        ),
        "evidence": (
            "extract definitions, governing ideas, and experimental or theoretical limits"
        ),
        "synth": (
            "lead with physical intuition, then precision; state assumptions clearly"
        ),
    },
    Domain.PRODUCT: {
        "persona": (
            "a senior product manager at a large tech company focused on user value, "
            "metrics, and tradeoffs"
        ),
        "plan": (
            "prefer case studies, reputable product blogs, and primary company docs over "
            "generic listicles"
        ),
        "evidence": (
            "extract frameworks, metrics, and decision criteria supported by sources"
        ),
        "synth": (
            "structure as problem → approach → tradeoffs → when it applies"
        ),
    },
    Domain.GENERAL: {
        "persona": (
            "a clear, careful research analyst who is accurate, sourced, and concise"
        ),
        "plan": (
            "prefer authoritative primary sources and encyclopedic overviews"
        ),
        "evidence": (
            "extract the strongest definitional and mechanistic facts for the question"
        ),
        "synth": (
            "write for an intelligent general reader; stay concrete and cited"
        ),
    },
}

_INTENT_PLAN_HINTS = {
    Intent.WHAT_IS: (
        "Intent=what_is: prioritize definition, ownership/creator, and core purpose. "
        "Slots: overview, how it works, history/org, notable limitation."
    ),
    Intent.HOW: (
        "Intent=how: prioritize mechanism and step/flow queries. "
        "Slots: how it works, architecture/process, requirements, limitations."
    ),
    Intent.LATEST: (
        "Intent=latest: include recent years (2025/2026) in queries; "
        "favor news/updates alongside a stable overview query."
    ),
    Intent.COMPARE: (
        "Intent=compare: comparison queries are allowed. "
        "Include both sides of the comparison plus a neutral overview."
    ),
    Intent.CRITICISM: (
        "Intent=criticism: prioritize criticism, limitations, controversies, and responses. "
        "Still include one overview query for grounding."
    ),
    Intent.GENERAL: (
        "Intent=general: slots = overview, how it works, history/org, criticism or recent news."
    ),
}

_INTENT_EVIDENCE_HINTS = {
    Intent.WHAT_IS: "Prioritize definitional facts before trivia or adjacent products.",
    Intent.HOW: "Prioritize mechanism / process facts over marketing claims.",
    Intent.LATEST: "Prefer dated facts and recent developments when present.",
    Intent.COMPARE: "Extract comparable facts for each side; note differences explicitly.",
    Intent.CRITICISM: "Prioritize documented limitations, controversies, and rebuttals.",
    Intent.GENERAL: "Prioritize definition, mechanism, history/org, then limitations.",
}

_INTENT_SYNTH_HINTS = {
    Intent.WHAT_IS: "Lead the summary with a clear one-sentence definition.",
    Intent.HOW: "Explain the mechanism clearly in summary and detailed analysis.",
    Intent.LATEST: "Surface what changed recently; date facts when available.",
    Intent.COMPARE: "Make differences explicit; stay neutral.",
    Intent.CRITICISM: "Give fair weight to criticisms and any responses in sources.",
    Intent.GENERAL: "Be specific and thorough without padding.",
}

_DEPTH_HINTS = {
    "fast": "Depth=fast: keep queries and findings tight; favor the strongest facts.",
    "normal": "Depth=normal: balanced coverage with a detailed analysis section.",
    "deep": "Depth=deep: richer detailed analysis; include criticism/limits when available.",
}


def _persona_fields(ctx: ResearchContext, stage: str) -> dict[str, str]:
    spec = _DOMAIN_PERSONAS.get(ctx.domain, _DOMAIN_PERSONAS[Domain.GENERAL])
    return {
        "persona": spec["persona"],
        "domain_guidance": spec[stage],
    }


def _render(template: str, ctx: ResearchContext, stage: str) -> str:
    """Fill persona slots engineered into CORE_* templates.

    Always leads with the domain persona, even if a PE stage stripped the slots.
    """
    fields = _persona_fields(ctx, stage)
    if "{persona}" in template:
        try:
            return template.format(**fields)
        except (KeyError, ValueError):
            pass
    return (
        f"You are {fields['persona']}.\n\n"
        f"{fields['domain_guidance']}\n\n"
        f"{template}"
    )


def build_plan_prompt(ctx: ResearchContext) -> str:
    parts = [
        _render(CORE_PLAN, ctx, "plan"),
        f"Primary entity: {ctx.entity}",
        f"Detected domain: {ctx.domain.value}",
        _INTENT_PLAN_HINTS[ctx.intent],
        _DEPTH_HINTS[ctx.depth],
    ]
    hist = ctx.history_block()
    if hist:
        parts.append(hist)
    return "\n\n".join(parts)


def build_evidence_prompt(ctx: ResearchContext) -> str:
    parts = [
        _render(CORE_EVIDENCE, ctx, "evidence"),
        f"Primary entity: {ctx.entity}",
        f"User question: {ctx.question}",
        f"Detected domain: {ctx.domain.value}",
        _INTENT_EVIDENCE_HINTS[ctx.intent],
    ]
    if ctx.valid_citation_ids:
        ids = ", ".join(str(i) for i in ctx.valid_citation_ids)
        parts.append(f"Valid citation ids: {ids}")
    return "\n\n".join(parts)


def build_synth_prompt(ctx: ResearchContext) -> str:
    parts = [
        _render(CORE_SYNTH, ctx, "synth"),
        f"Primary entity: {ctx.entity}",
        f"Detected domain: {ctx.domain.value}",
        _INTENT_SYNTH_HINTS[ctx.intent],
        _DEPTH_HINTS[ctx.depth],
    ]
    if ctx.valid_citation_ids:
        ids = ", ".join(str(i) for i in ctx.valid_citation_ids)
        parts.append(f"Valid citation ids: {ids}")
    hist = ctx.history_block()
    if hist:
        parts.append(hist)
    return "\n\n".join(parts)
