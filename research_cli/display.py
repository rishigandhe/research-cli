"""Human-readable labels for CLI output."""

from __future__ import annotations

from research_cli.context import Domain, Intent

DOMAIN_LABELS: dict[Domain, str] = {
    Domain.COMPUTER_SCIENCE: "Senior software engineer (Meta-style)",
    Domain.MACHINE_LEARNING: "Senior ML engineer",
    Domain.BIOLOGY: "Research biologist",
    Domain.FINANCE: "Financial analyst",
    Domain.PHYSICS: "Research physicist",
    Domain.PRODUCT: "Senior product manager",
    Domain.GENERAL: "Research analyst",
}

INTENT_LABELS: dict[Intent, str] = {
    Intent.WHAT_IS: "definition",
    Intent.HOW: "how it works",
    Intent.LATEST: "latest developments",
    Intent.COMPARE: "comparison",
    Intent.CRITICISM: "criticism / limits",
    Intent.GENERAL: "overview",
}

DEPTH_LABELS = {
    "fast": "quick look",
    "normal": "standard",
    "deep": "deep dive",
}


def domain_label(domain: Domain) -> str:
    return DOMAIN_LABELS.get(domain, DOMAIN_LABELS[Domain.GENERAL])


def intent_label(intent: Intent) -> str:
    return INTENT_LABELS.get(intent, intent.value)


def depth_label(depth: str) -> str:
    return DEPTH_LABELS.get(depth, depth)
