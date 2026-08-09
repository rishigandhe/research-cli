#!/usr/bin/env python3
"""Progressive prompt-engineering cycle for research-cli.

Stages PLAN / EVIDENCE / SYNTH prompts from minimal → full, scores each run,
and promotes the best stage into research_cli/prompts.py CORE_* constants.
"""

from __future__ import annotations

import importlib
import json
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research_cli import llm
from research_cli.brief import assemble_brief, write_brief
from research_cli.context import build_context
from research_cli.tools.search import search_many

PROMPTS_PATH = ROOT / "research_cli" / "prompts.py"
DEFAULT_QUESTIONS = [
    "What is DuckDuckGo?",
    "What is RAG and when should I use it?",
    "What is a hash map and when should I use it?",
]
MAX_SOURCES = 6
DEPTH = "normal"

TARGETS = {
    "query_anchor_rate": 0.9,
    "broadener_hits_max": 0,
    "page_anchor_rate": 0.7,
    "cited_line_rate": 0.85,
    "min_citations": 2,
    "structure_ok": True,
    "is_proposal": False,
    "min_quality": 100.0,
    "offtopic_max": 1,
}

STAGES: list[dict[str, str]] = [
    {
        "name": "S0_one_sentence",
        "PLAN": "Write 3 short web search queries for the user question as a JSON array.",
        "EVIDENCE": "List 6 factual lines as `[n] fact` from the numbered sources.",
        "SYNTH": (
            "Rewrite the draft brief. Keep headings "
            "## Executive summary, ## Detailed analysis, ## Key takeaways, ## Caveats."
        ),
    },
    {
        "name": "S1_entity_lock",
        "PLAN": (
            "Write 3-4 short web search queries as a JSON array. "
            "Every query must include the primary entity from the question."
        ),
        "EVIDENCE": (
            "List 6 factual lines as `[n] fact` from the numbered sources that help answer the question."
        ),
        "SYNTH": (
            "Rewrite into a detailed brief. Keep headings "
            "## Executive summary, ## Detailed analysis, ## Key takeaways, ## Caveats. "
            "Cite facts with [n]."
        ),
    },
    {
        "name": "S2_no_broaden_plus_structure",
        "PLAN": (
            "Write 3-4 short web search queries as a JSON array. "
            "Every query must include the primary entity. "
            "Do not search for alternatives, competitors, or 'best of' lists unless asked. "
            "Return ONLY a flat JSON array of strings (no nested arrays)."
        ),
        "EVIDENCE": (
            "List 6-8 lines exactly as `[n] fact`. "
            "Prefer definition, how it works, history, and limitations."
        ),
        "SYNTH": (
            "Rewrite the draft into a detailed brief answering the question. "
            "Keep exact headings: ## Executive summary, ## Detailed analysis, "
            "## Key takeaways, ## Caveats. "
            "Every factual sentence and every bullet must end with a [n] citation. "
            "Do not invent facts. Do not add a Sources section."
        ),
    },
    {
        "name": "S3_source_rank_and_cite",
        "PLAN": (
            "Write 3-4 short web search queries as a flat JSON array of strings. "
            "Every query must include the primary entity. "
            "No alternatives/competitors/'best of' unless asked. "
            "Prefer queries likely to hit official docs, Wikipedia, .gov/.edu, or primary sources. "
            "If the entity is an acronym (e.g. RAG, LLM, API), include the expanded technical "
            "meaning in at least two queries (e.g. 'RAG retrieval augmented generation')."
        ),
        "EVIDENCE": (
            "List 6-8 lines exactly as `[n] fact` tightly paraphrased from the source text. "
            "Prefer primary/official sources when present. "
            "Skip navigation chrome, ads, marketing slogans, and off-topic pages "
            "(dictionary entries for unrelated meanings, songs, movies)."
        ),
        "SYNTH": (
            "Rewrite the draft into a detailed brief. "
            "Keep exact headings: ## Executive summary, ## Detailed analysis, "
            "## Key takeaways, ## Caveats. "
            "Every factual sentence and every bullet MUST include a valid [n] citation. "
            "Do not invent facts or dates. Do not write methodology/proposal language. "
            "Do not add a Sources section. "
            "Executive summary: 2-4 sentences. Detailed analysis: 2-4 short paragraphs. "
            "Key takeaways: 3-6 cited bullets. Caveats: 1-3 cited bullets."
        ),
    },
    {
        "name": "S4_claim_verify",
        "PLAN": (
            "You plan searches for a factual research agent. "
            "Return ONLY a flat JSON array of 3-4 query strings.\n"
            "Rules: every query includes the primary entity; "
            "no alternatives/vs/best/competitors unless asked; "
            "prefer official/Wikipedia/.gov/.edu/primary-source hits; "
            "slots = overview, how it works, history/org, criticism or when-to-use; "
            "if entity is an acronym, expand it in queries "
            "(RAG → retrieval augmented generation; LLM → large language model)."
        ),
        "EVIDENCE": (
            "Extract grounded evidence for the user question.\n"
            "Output ONLY 6-10 lines: `[n] <one concrete factual sentence>`.\n"
            "Each fact MUST be directly supported by that source's text; no invented facts.\n"
            "Skip off-topic sources (unrelated dictionary senses, songs, softwares downloads).\n"
            "Prefer primary/official sources; ignore nav chrome, cookie banners, slogans.\n"
            "Prioritize definition, mechanism, history/org, then limitations / when to use."
        ),
        "SYNTH": (
            "You polish a grounded draft into a detailed research brief.\n"
            "Keep exact headings: ## Executive summary, ## Detailed analysis, "
            "## Key takeaways, ## Caveats.\n"
            "Answer the question directly — never write a proposal, methodology, or timeline.\n"
            "Every factual sentence and every bullet MUST end with [n] using only valid citation ids.\n"
            "Do not invent facts. Do not add a Sources section.\n"
            "Expand Detailed analysis into coherent paragraphs while preserving citations.\n"
            "If a claim cannot be cited, omit it."
        ),
    },
    {
        "name": "S5_full_features",
        "PLAN": (
            "Return ONLY a flat JSON array of 2-4 short search query strings, for example:\n"
            '["DuckDuckGo overview", "DuckDuckGo how it works", "DuckDuckGo privacy"].\n'
            "No markdown fences, no commentary, no nested arrays, no objects.\n"
            "Rules:\n"
            "- Every query must include the primary entity as plain text.\n"
            "- Do not search alternatives/vs/best/competitors unless intent is compare.\n"
            "- Prefer authoritative sources for this domain (docs, papers, primary sites).\n"
            "- If the entity is an acronym, include the expanded technical meaning in most queries "
            '(example: "RAG retrieval augmented generation") while still keeping the acronym token.\n'
            "- Cover overview, how it works, and either limitations or when-to-use from your expert lens."
        ),
        "EVIDENCE": (
            "Output ONLY 6-10 lines exactly as: `[n] <one concrete factual sentence>`\n"
            "Rules:\n"
            "- Each fact MUST be supported by that source's text.\n"
            "- No invented dates, numbers, or quotes.\n"
            "- Skip nav chrome, cookie banners, footers, ads, app-store boilerplate, and slogans.\n"
            "- Skip off-topic pages that do not answer the question "
            "(unrelated dictionary meanings, songs, movies, download mirrors).\n"
            "- Prefer primary/official sources when present.\n"
            "- Write clean complete sentences in the expert's vocabulary.\n"
            "- Prefer mechanism, tradeoffs, and when-to-use facts over slogans."
        ),
        "SYNTH": (
            "You receive a draft brief built from grounded evidence plus the user question.\n"
            "Rules:\n"
            "- Keep the exact headings: ## Executive summary, ## Detailed analysis, "
            "## Key takeaways, ## Caveats\n"
            "- Answer the question directly; do not write a proposal or methodology\n"
            "- Expand Detailed analysis into coherent paragraphs written as that expert briefing a peer\n"
            "- Keep every factual claim cited with [n] using only valid citation ids; "
            "every sentence and every bullet must include [n]\n"
            "- Remove navigation chrome, footers, duplicated words, and marketing fluff\n"
            "- Do not invent facts. Do not add a Sources section\n"
            "- Executive summary: 2-4 tight sentences that answer the question\n"
            "- Detailed analysis: 2-4 short paragraphs — mechanism, practical angle, "
            "tradeoffs / when to use\n"
            "- Key takeaways: 3-6 bullets, each ending with [n]\n"
            "- Caveats: 1-3 bullets about uncertainty, bias, tradeoffs, or gaps "
            "(each cited when possible)\n"
            "- If a claim cannot be cited from the draft evidence, omit it"
        ),
    },
]

BROADENER_TOKENS = (
    "alternative",
    " alternatives",
    " vs ",
    "versus",
    "best ",
    "competitor",
    "similar to",
)
PROPOSAL_MARKERS = (
    "methodology",
    "timeline",
    "deliverables",
    "research questions",
    "expert interviews",
    "objective:",
)

# Known expansions used for page-anchor / offtopic scoring in eval.
ENTITY_EXPANSIONS = {
    "rag": ("retrieval", "augmented", "generation"),
    "llm": ("language", "model"),
    "api": ("application", "programming", "interface"),
}

ENTITY_ALIASES: dict[str, tuple[str, ...]] = {
    "hash map": ("hash map", "hashmap", "hash table", "hashtable", "hash maps"),
    "hashmap": ("hash map", "hashmap", "hash table", "hashtable"),
    "rate limiter": ("rate limit", "rate limiting", "throttl"),
    "kubernetes": ("kubernetes", "k8s"),
}


def _page_is_on_topic(title: str, url: str, text: str, entity: str) -> bool:
    blob = f"{title} {url} {text[:800]}".lower()
    ent = entity.lower()
    if ent and ent in blob:
        return True
    for alias in ENTITY_ALIASES.get(ent, ()):
        if alias in blob:
            return True
    expansions = ENTITY_EXPANSIONS.get(ent)
    if expansions and all(tok in blob for tok in expansions):
        return True
    toks = [t for t in ent.split() if len(t) > 2]
    if len(toks) >= 2 and sum(1 for t in toks if t in blob) >= max(1, len(toks) - 1):
        return True
    return False


@dataclass
class Scores:
    stage: str
    question: str
    queries: list[str]
    query_anchor_rate: float
    broadener_hits: int
    page_anchor_rate: float
    offtopic_pages: int
    structure_ok: bool
    is_proposal: bool
    n_citations: int
    invalid_citations: list[int]
    cited_line_rate: float
    quality_score: float
    hits_targets: bool
    brief_path: str


def write_prompts(plan: str, evidence: str, synth: str) -> None:
    """Update CORE_* constants while preserving {persona}/{domain_guidance} slots."""

    def _with_persona_slots(body: str, kind: str) -> str:
        """Ensure PE stage text still opens with persona identity slots."""
        if "{persona}" in body:
            return body
        leads = {
            "plan": (
                "You are {persona}.\n\n"
                "Plan web searches the way that expert would: {domain_guidance}\n\n"
            ),
            "evidence": (
                "You are {persona}.\n\n"
                "Extract grounded evidence the way that expert would: {domain_guidance}\n\n"
            ),
            "synth": (
                "You are {persona}.\n\n"
                "Rewrite the research brief in that expert's voice: {domain_guidance}\n\n"
            ),
        }
        return leads[kind] + body

    plan = _with_persona_slots(plan, "plan")
    evidence = _with_persona_slots(evidence, "evidence")
    synth = _with_persona_slots(synth, "synth")

    text = PROMPTS_PATH.read_text(encoding="utf-8")

    def _replace_const(src: str, name: str, value: str) -> str:
        pattern = re.compile(
            rf"({name}\s*=\s*)(\"\"\"[\s\S]*?\"\"\"|'''[\s\S]*?'''|\"[\s\S]*?\"|'[\s\S]*?')"
        )
        if not pattern.search(src):
            raise RuntimeError(f"Could not find {name} in prompts.py")
        # Escape braces that aren't our persona slots so .format() won't break later.
        protected = value.replace("{persona}", "\x00PERSONA\x00").replace(
            "{domain_guidance}", "\x00GUIDANCE\x00"
        )
        protected = protected.replace("{", "{{").replace("}", "}}")
        protected = protected.replace("\x00PERSONA\x00", "{persona}").replace(
            "\x00GUIDANCE\x00", "{domain_guidance}"
        )
        literal = (
            '"""' + protected.replace("\\", "\\\\").replace('"""', '\\"""') + '"""'
        )
        return pattern.sub(lambda m: m.group(1) + literal, src, count=1)

    updated = text
    updated = _replace_const(updated, "CORE_PLAN", plan)
    updated = _replace_const(updated, "CORE_EVIDENCE", evidence)
    updated = _replace_const(updated, "CORE_SYNTH", synth)
    PROMPTS_PATH.write_text(updated, encoding="utf-8")

    import research_cli.context as context_mod
    import research_cli.evidence as evidence_mod
    import research_cli.pipeline as pipeline_mod
    import research_cli.prompts as prompts_mod
    import research_cli.tools.search as search_mod

    importlib.reload(context_mod)
    importlib.reload(search_mod)
    importlib.reload(evidence_mod)
    importlib.reload(prompts_mod)
    importlib.reload(pipeline_mod)


def _cited_line_rate(body: str) -> float:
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
    return round(sum(1 for u in units if re.search(r"\[\d+\]", u)) / len(units), 2)


def _quality(s: Scores) -> float:
    score = 0.0
    score += 25 * s.query_anchor_rate
    score += 10 if s.broadener_hits == 0 else 0
    score += 20 * s.page_anchor_rate
    score += 10 if s.structure_ok else 0
    score += 0 if s.is_proposal else 10
    score += 15 if s.n_citations >= 2 and not s.invalid_citations else 0
    score += 15 * s.cited_line_rate
    score += 5 if s.offtopic_pages <= 1 else 0
    return round(score, 1)


def _hits_targets(s: Scores) -> bool:
    return (
        s.query_anchor_rate >= TARGETS["query_anchor_rate"]
        and s.broadener_hits <= TARGETS["broadener_hits_max"]
        and s.page_anchor_rate >= TARGETS["page_anchor_rate"]
        and s.cited_line_rate >= TARGETS["cited_line_rate"]
        and s.n_citations >= TARGETS["min_citations"]
        and not s.invalid_citations
        and s.structure_ok == TARGETS["structure_ok"]
        and s.is_proposal == TARGETS["is_proposal"]
        and s.offtopic_pages <= TARGETS["offtopic_max"]
        and s.quality_score >= TARGETS["min_quality"]
    )


def run_stage(stage: dict[str, str], question: str, out_dir: Path) -> Scores:
    import research_cli.pipeline as pipe

    ctx = build_context(question, depth=DEPTH)
    entity = ctx.entity
    anchor = entity.lower().split()[0]

    raw = llm.chat(
        [
            {"role": "system", "content": stage["PLAN"]},
            {
                "role": "user",
                "content": (
                    f"User question:\n{question}\n\n"
                    f"Primary entity hint: {entity}\n\n"
                    "Return the JSON array of search queries now."
                ),
            },
        ],
        temperature=0.1,
        max_tokens=256,
    )
    queries = pipe.enforce_entity_queries(
        pipe._parse_queries(raw, question),
        entity,
        question,
        max_queries=4,
    )
    print(f"  entity={entity!r} queries={queries}")

    hits = pipe.rank_and_filter(search_many(queries, per_query=5), entity)
    pages = pipe.fetch_ranked(hits, limit=MAX_SOURCES, max_chars=4000)
    print(f"  urls={len(hits)} pages={len(pages)}")
    if not pages:
        raise RuntimeError("no pages")

    ctx.source_hosts = [p.url for p in pages]
    ctx.valid_citation_ids = [p.citation_id for p in pages]
    body = pipe.synthesize(ctx, pages)

    from research_cli.evidence import citation_ids

    lower = body.lower()
    cited = citation_ids(body)
    valid = {p.citation_id for p in pages}
    invalid = sorted(cited - valid)
    q_anchor = sum(
        1
        for q in queries
        if anchor in q.lower()
        or (
            ENTITY_EXPANSIONS.get(anchor)
            and all(tok in q.lower() for tok in ENTITY_EXPANSIONS[anchor])
        )
    ) / max(len(queries), 1)
    on_topic = [_page_is_on_topic(p.title, p.url, p.text, entity) for p in pages]
    p_anchor = sum(1 for ok in on_topic if ok) / max(len(pages), 1)
    offtopic = sum(1 for ok in on_topic if not ok)
    broadeners = sum(
        1 for q in queries if any(tok in f" {q.lower()} " for tok in BROADENER_TOKENS)
    )

    md = assemble_brief(question, body, pages)
    path = write_brief(md, f"{stage['name']}-{question}", out_dir)

    s = Scores(
        stage=stage["name"],
        question=question,
        queries=queries,
        query_anchor_rate=round(q_anchor, 2),
        broadener_hits=broadeners,
        page_anchor_rate=round(p_anchor, 2),
        offtopic_pages=offtopic,
        structure_ok=all(
            h in lower
            for h in (
                "executive summary",
                "detailed analysis",
                "key takeaways",
                "caveats",
            )
        ),
        is_proposal=any(m in lower for m in PROPOSAL_MARKERS),
        n_citations=len(cited),
        invalid_citations=invalid,
        cited_line_rate=_cited_line_rate(body),
        quality_score=0.0,
        hits_targets=False,
        brief_path=str(path),
    )
    s.quality_score = _quality(s)
    s.hits_targets = _hits_targets(s)
    return s


def main() -> int:
    # Ignore shell-comment leftovers like "# full S0→S5" if interactivecomments is off.
    raw_args = [a for a in sys.argv[1:] if a.strip() and not a.strip().startswith("#")]
    questions = DEFAULT_QUESTIONS if not raw_args else [" ".join(raw_args)]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir = ROOT / "eval_out" / f"pe-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Progressive PE on: {questions}")
    print(f"Targets: {TARGETS}")
    print(f"Output: {out_dir}\n")

    # Average scores across questions per stage; promote by mean quality + pass rate.
    stage_results: dict[str, list[Scores]] = {s["name"]: [] for s in STAGES}
    all_scores: list[Scores] = []

    for stage in STAGES:
        print(f"=== {stage['name']} ===")
        write_prompts(stage["PLAN"], stage["EVIDENCE"], stage["SYNTH"])
        for question in questions:
            print(f"-- {question!r}")
            scores = run_stage(stage, question, out_dir)
            stage_results[stage["name"]].append(scores)
            all_scores.append(scores)
            print(
                f"  quality={scores.quality_score} anchor_q={scores.query_anchor_rate} "
                f"anchor_p={scores.page_anchor_rate} offtopic={scores.offtopic_pages} "
                f"cites={scores.n_citations} cited_lines={scores.cited_line_rate} "
                f"broadeners={scores.broadener_hits} proposal={scores.is_proposal} "
                f"PASS={scores.hits_targets}"
            )

    def stage_summary(name: str) -> tuple[float, float, bool]:
        rows = stage_results[name]
        mean_q = sum(r.quality_score for r in rows) / len(rows)
        pass_rate = sum(1 for r in rows if r.hits_targets) / len(rows)
        all_pass = all(r.hits_targets for r in rows)
        return mean_q, pass_rate, all_pass

    # Prefer fullest stage with highest pass rate, then mean quality.
    def stage_key(s: dict[str, str]) -> tuple[float, float, int]:
        mean_q, pass_rate, _ = stage_summary(s["name"])
        # Later stages win ties so we keep richer prompts.
        idx = next(i for i, st in enumerate(STAGES) if st["name"] == s["name"])
        return (pass_rate, mean_q, idx)

    best_stage = max(STAGES, key=stage_key)
    mean_q, pass_rate, all_pass = stage_summary(best_stage["name"])
    reason = (
        "fullest best pass-rate/quality stage"
        if pass_rate > 0
        else "best mean quality (no passes)"
    )

    write_prompts(best_stage["PLAN"], best_stage["EVIDENCE"], best_stage["SYNTH"])
    print(f"\nPROMOTED: {best_stage['name']} ({reason})")
    print(f"  mean_quality={mean_q:.1f} pass_rate={pass_rate:.0%} all_pass={all_pass}")

    report = {
        "questions": questions,
        "targets": TARGETS,
        "promoted": best_stage["name"],
        "reason": reason,
        "mean_quality": mean_q,
        "pass_rate": pass_rate,
        "all_pass": all_pass,
        "stages": {
            name: [asdict(s) for s in rows] for name, rows in stage_results.items()
        },
        "promoted_prompts": {
            "PLAN": best_stage["PLAN"],
            "EVIDENCE": best_stage["EVIDENCE"],
            "SYNTH": best_stage["SYNTH"],
        },
    }
    report_path = out_dir / "pe_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {report_path}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
