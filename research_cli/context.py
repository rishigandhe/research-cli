"""Session/research context: entity, intent, domain, depth."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal


class Intent(str, Enum):
    WHAT_IS = "what_is"
    HOW = "how"
    LATEST = "latest"
    COMPARE = "compare"
    CRITICISM = "criticism"
    GENERAL = "general"


class Domain(str, Enum):
    COMPUTER_SCIENCE = "computer_science"
    MACHINE_LEARNING = "machine_learning"
    BIOLOGY = "biology"
    FINANCE = "finance"
    PHYSICS = "physics"
    PRODUCT = "product"
    GENERAL = "general"


Depth = Literal["fast", "normal", "deep"]


DEPTH_PRESETS: dict[Depth, dict[str, int]] = {
    "fast": {"queries": 3, "sources": 3, "chars": 2000},
    "normal": {"queries": 4, "sources": 6, "chars": 4000},
    "deep": {"queries": 4, "sources": 8, "chars": 6000},
}


@dataclass
class Turn:
    question: str
    entity: str
    intent: Intent
    domain: Domain
    summary: str
    source_hosts: list[str] = field(default_factory=list)


@dataclass
class ResearchContext:
    question: str
    entity: str
    intent: Intent
    domain: Domain = Domain.GENERAL
    depth: Depth = "normal"
    history: list[Turn] = field(default_factory=list)
    source_hosts: list[str] = field(default_factory=list)
    valid_citation_ids: list[int] = field(default_factory=list)

    def history_block(self, *, limit: int = 3) -> str:
        if not self.history:
            return ""
        lines: list[str] = ["Prior conversation (most recent last):"]
        for turn in self.history[-limit:]:
            lines.append(f"- Q: {turn.question}")
            lines.append(
                f"  Entity: {turn.entity} | Intent: {turn.intent.value} | "
                f"Domain: {turn.domain.value}"
            )
            lines.append(f"  Briefed: {turn.summary}")
        lines.append(
            "Use this context for follow-ups: avoid repeating the same angles; "
            "fill gaps or go deeper on what the user asks now."
        )
        return "\n".join(lines)


_STOP_ENTITY = {"What", "Why", "How", "When", "Where", "Who", "Which", "Is", "Are", "The"}

_FILLERS = {
    "what",
    "whats",
    "what's",
    "who",
    "whom",
    "which",
    "where",
    "when",
    "why",
    "how",
    "is",
    "are",
    "was",
    "were",
    "the",
    "a",
    "an",
    "of",
    "for",
    "to",
    "in",
    "on",
    "and",
    "or",
    "do",
    "does",
    "did",
    "can",
    "could",
    "should",
    "would",
    "about",
    "tell",
    "me",
    "my",
    "your",
    "please",
    "explain",
    "use",
    "using",
    "used",
    "it",
    "its",
    "i",
    "we",
    "you",
    "they",
    "them",
    "their",
    "this",
    "that",
    "with",
    "from",
    "into",
    "vs",
    "versus",
    "between",
    "than",
    "then",
    "also",
    "just",
    "need",
    "want",
    "get",
    "make",
    "know",
}

_DOMAIN_KEYWORDS: list[tuple[Domain, tuple[str, ...]]] = [
    (
        Domain.MACHINE_LEARNING,
        (
            "machine learning",
            "deep learning",
            "neural net",
            "llm",
            "large language",
            "transformer",
            "rag",
            "retrieval augmented",
            "embedding",
            "gradient",
            "backprop",
            "fine-tun",
            "finetun",
            "diffusion",
            "reinforcement learning",
            "computer vision",
            "nlp",
            "gpt",
            "bert",
            "pytorch",
            "tensorflow",
            "hugging face",
            "huggingface",
            "inference",
            "tokenization",
        ),
    ),
    (
        Domain.COMPUTER_SCIENCE,
        (
            "software",
            "programming",
            "computer science",
            "algorithm",
            "data structure",
            "api",
            "backend",
            "frontend",
            "fullstack",
            "full-stack",
            "microservice",
            "kubernetes",
            "docker",
            "distributed system",
            "database",
            "sql",
            "postgres",
            "redis",
            "compiler",
            "operating system",
            "concurrency",
            "multithreading",
            "typescript",
            "javascript",
            "python",
            "golang",
            "rust",
            "java ",
            "c++",
            "devops",
            "ci/cd",
            "git ",
            "github",
            "latency",
            "throughput",
            "scalability",
            "cache",
            "load balanc",
            "rpc",
            "graphql",
            "rest api",
            "oauth",
            "encryption",
            "cybersecurity",
            "debugging",
            "refactor",
            "code review",
            "system design",
            "leetcode",
            "binary tree",
            "hash map",
            "hashmap",
            "big o",
            "complexity",
            "rate limit",
            "rate limiter",
            "load balancer",
            "message queue",
            "event driven",
            "idempoten",
        ),
    ),
    (
        Domain.BIOLOGY,
        (
            "biology",
            "genome",
            "gene ",
            "dna",
            "rna",
            "protein",
            "cell ",
            "crispr",
            "enzyme",
            "metabolism",
            "neuroscience",
            "immun",
            "clinical",
            "medical",
            "pharma",
            "cancer",
            "virus",
            "bacteria",
        ),
    ),
    (
        Domain.FINANCE,
        (
            "finance",
            "invest",
            "stock",
            "equity",
            "bond",
            "valuation",
            "portfolio",
            "hedge fund",
            "interest rate",
            "inflation",
            "macroeconomic",
            "venture capital",
            "private equity",
            "ipo",
            "earnings",
            "balance sheet",
            "cash flow",
        ),
    ),
    (
        Domain.PHYSICS,
        (
            "physics",
            "quantum",
            "relativity",
            "thermodynamic",
            "particle",
            "electromagnet",
            "optics",
            "condensed matter",
            "astrophysics",
            "cosmology",
        ),
    ),
    (
        Domain.PRODUCT,
        (
            "product manager",
            "product management",
            "roadmap",
            "user research",
            "go-to-market",
            "gtm",
            "north star metric",
            "okrs",
            "feature priorit",
            "a/b test",
            "ab test",
        ),
    ),
]

_ENTITY_DOMAINS: dict[str, Domain] = {
    "rag": Domain.MACHINE_LEARNING,
    "llm": Domain.MACHINE_LEARNING,
    "gpt": Domain.MACHINE_LEARNING,
    "bert": Domain.MACHINE_LEARNING,
    "api": Domain.COMPUTER_SCIENCE,
    "kubernetes": Domain.COMPUTER_SCIENCE,
    "k8s": Domain.COMPUTER_SCIENCE,
    "docker": Domain.COMPUTER_SCIENCE,
    "postgres": Domain.COMPUTER_SCIENCE,
    "redis": Domain.COMPUTER_SCIENCE,
}


def primary_entity(question: str) -> str:
    matches = re.findall(
        r"\b([A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)*)\b",
        question,
    )
    matches = [m for m in matches if m.split()[0] not in _STOP_ENTITY]
    if matches:
        return max(matches, key=len)

    # Prefer the noun phrase after "what is / what's / what are".
    m = re.search(
        r"(?i)\b(?:what(?:'s|s)?|who(?:'s)?)\s+(?:is|are|was|were)\s+(?:an?\s+)?(.+?)(?:\s+\band\b|\s+\bwhen\b|\s+\bvs\b|\?|$)",
        question,
    )
    if m:
        phrase = m.group(1).strip(" ?.,;:")
        tokens = [
            t
            for t in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9+.#_-]*", phrase)
            if t.lower() not in _FILLERS
        ]
        if tokens:
            return " ".join(tokens[:4])

    tokens = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9+.#_-]*", question)
    content = [t for t in tokens if t.lower() not in _FILLERS]
    if not content:
        return question.strip()[:48] or "topic"
    return " ".join(content[:4])


def detect_intent(question: str) -> Intent:
    q = question.lower().strip()
    if any(tok in q for tok in (" vs ", "versus", "compare", "alternative", "difference between")):
        return Intent.COMPARE
    if any(tok in q for tok in ("critic", "limit", "problem", "drawback", "controversy", "risk")):
        return Intent.CRITICISM
    if any(tok in q for tok in ("latest", "recent", "news", "2024", "2025", "2026", "update")):
        return Intent.LATEST
    if q.startswith("how ") or " how " in f" {q} " or "how does" in q or "how do" in q:
        return Intent.HOW
    if (
        q.startswith("what is")
        or q.startswith("what's")
        or q.startswith("what are")
        or q.startswith("who is")
        or q.startswith("who are")
    ):
        return Intent.WHAT_IS
    return Intent.GENERAL


def detect_domain(question: str, entity: str | None = None) -> Domain:
    """Pick an expert domain from question keywords and known entities."""
    q = question.lower()
    ent = (entity or primary_entity(question)).lower()
    if ent in _ENTITY_DOMAINS:
        return _ENTITY_DOMAINS[ent]
    for domain, keywords in _DOMAIN_KEYWORDS:
        if any(kw in q or kw in ent for kw in keywords):
            return domain
    return Domain.GENERAL


def build_context(
    question: str,
    *,
    history: list[Turn] | None = None,
    depth: Depth = "normal",
) -> ResearchContext:
    entity = primary_entity(question)
    return ResearchContext(
        question=question.strip(),
        entity=entity,
        intent=detect_intent(question),
        domain=detect_domain(question, entity),
        depth=depth,
        history=list(history or []),
    )


def brief_summary_from_body(body: str, *, max_len: int = 220) -> str:
    """First non-heading paragraph, truncated for session memory."""
    lines = []
    for ln in body.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        lines.append(s)
        if len(" ".join(lines)) >= max_len:
            break
    text = " ".join(lines)
    if len(text) > max_len:
        text = text[:max_len].rsplit(" ", 1)[0] + "…"
    return text or "(no summary)"
