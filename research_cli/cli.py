"""Typer CLI — ask a question, get a cited research brief."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

from research_cli.context import Depth, Turn
from research_cli.display import depth_label, domain_label, intent_label
from research_cli.pipeline import ResearchResult, run_research

console = Console(stderr=True)

app = typer.Typer(
    add_completion=False,
    invoke_without_command=True,
    no_args_is_help=False,
    help="Ask a question → web research → detailed cited brief.",
    epilog=(
        "Examples:\n"
        '  research-cli "What is RAG and when should I use it?"\n'
        "  research-cli what is kubernetes --depth deep\n"
        "  research-cli                  # interactive chat\n"
    ),
)

_VALUE_FLAGS = {"--max-sources", "--out-dir", "--depth"}


def _normalize_argv(argv: list[str]) -> list[str]:
    """Pull bare question words into one argument so flags still parse."""
    options: list[str] = []
    words: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--":
            words.extend(argv[i + 1 :])
            break
        if tok in _VALUE_FLAGS:
            options.append(tok)
            if i + 1 < len(argv):
                options.append(argv[i + 1])
                i += 2
                continue
            i += 1
            continue
        if tok.startswith("--") and "=" in tok:
            options.append(tok)
            i += 1
            continue
        if tok in {"--interactive", "-i", "--help", "-h"}:
            options.append(tok)
            i += 1
            continue
        if tok.startswith("-"):
            options.append(tok)
            i += 1
            continue
        # Ignore accidental shell-comment tokens.
        if tok.startswith("#"):
            i += 1
            continue
        words.append(tok)
        i += 1
    if words:
        options.append(" ".join(words))
    return options


def _run(
    question: str,
    max_sources: int | None,
    out_dir: Path,
    *,
    history: list[Turn] | None = None,
    depth: Depth = "normal",
) -> ResearchResult | None:
    try:
        return run_research(
            question,
            max_sources=max_sources,
            out_dir=out_dir,
            history=history,
            depth=depth,
        )
    except Exception as exc:
        console.print(f"[bold red]Something went wrong:[/bold red] {exc}")
        return None


def _print_welcome(depth: Depth) -> None:
    console.print(
        Panel(
            "[bold]Research CLI[/bold]\n\n"
            "Ask anything. I’ll search the web, read sources, and write a "
            "[bold]cited brief[/bold] — using an expert lens that matches the topic "
            "(e.g. CS → senior SWE, ML → ML engineer).\n\n"
            f"Depth: [cyan]{depth_label(depth)}[/cyan]  ·  "
            "Commands: [cyan]help[/cyan]  [cyan]history[/cyan]  "
            "[cyan]clear[/cyan]  [cyan]exit[/cyan]",
            border_style="cyan",
            title="ready",
        )
    )


def _print_help() -> None:
    console.print(
        "[bold]How to use[/bold]\n"
        "  • Type a normal question and press Enter\n"
        "  • Follow-ups remember this session’s earlier briefs\n\n"
        "[bold]Commands[/bold]\n"
        "  [cyan]help[/cyan]      Show this help\n"
        "  [cyan]history[/cyan]   List briefs from this session\n"
        "  [cyan]clear[/cyan]     Forget session memory\n"
        "  [cyan]exit[/cyan]      Leave\n\n"
        "[bold]Tips[/bold]\n"
        '  • Be specific: “What is RAG and when should I use it?”\n'
        '  • More depth: research-cli "…" --depth deep'
    )


def _interactive(
    max_sources: int | None,
    out_dir: Path,
    depth: Depth,
) -> None:
    history: list[Turn] = []
    _print_welcome(depth)
    while True:
        try:
            question = Prompt.ask("\n[bold cyan]Ask[/bold cyan]")
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye.[/dim]")
            break
        q = question.strip()
        if not q:
            continue
        low = q.lower()
        if low in {"exit", "quit", "q"}:
            console.print("[dim]Goodbye.[/dim]")
            break
        if low in {"help", "?"}:
            console.print()
            _print_help()
            continue
        if low == "clear":
            history.clear()
            console.print("[dim]Cleared session memory.[/dim]")
            continue
        if low == "history":
            if not history:
                console.print("[dim]No briefs yet this session.[/dim]")
            else:
                console.print("[bold]This session[/bold]")
                for i, turn in enumerate(history, 1):
                    console.print(
                        f"  [cyan]{i}.[/cyan] {turn.question}\n"
                        f"     [dim]{domain_label(turn.domain)} · "
                        f"{intent_label(turn.intent)} · {turn.entity}[/dim]"
                    )
            continue

        result = _run(
            q,
            max_sources,
            out_dir,
            history=history,
            depth=depth,
        )
        if result:
            history.append(result.turn)
            if len(history) > 8:
                history = history[-8:]


@app.callback()
def main(
    question: Optional[str] = typer.Argument(
        None,
        help='Your research question, e.g. "What is Kubernetes?"',
    ),
    interactive: bool = typer.Option(
        False,
        "--interactive",
        "-i",
        help="Open the interactive ask loop.",
    ),
    depth: str = typer.Option(
        "normal",
        "--depth",
        help="How thorough: fast (quick) | normal | deep (more sources).",
    ),
    max_sources: Optional[int] = typer.Option(
        None,
        "--max-sources",
        help="Cap how many web pages to read (optional).",
    ),
    out_dir: Path = typer.Option(
        Path("briefs"),
        "--out-dir",
        help="Folder for saved markdown briefs.",
    ),
) -> None:
    depth_norm = depth.lower().strip()
    if depth_norm not in {"fast", "normal", "deep"}:
        console.print(
            "[bold red]Unknown depth.[/bold red] Use [cyan]fast[/cyan], "
            "[cyan]normal[/cyan], or [cyan]deep[/cyan]."
        )
        raise typer.Exit(code=1)
    depth_typed: Depth = depth_norm  # type: ignore[assignment]

    if interactive or not question:
        _interactive(max_sources, out_dir, depth_typed)
        return

    result = _run(question, max_sources, out_dir, depth=depth_typed)
    if result is None:
        raise typer.Exit(code=1)


def run() -> None:
    sys.argv = [sys.argv[0], *_normalize_argv(sys.argv[1:])]
    app()


if __name__ == "__main__":
    run()
