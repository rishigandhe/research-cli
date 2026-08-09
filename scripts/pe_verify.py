#!/usr/bin/env python3
"""Score the currently installed prompts on a small question set."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.pe_cycle import (  # noqa: E402
    DEFAULT_QUESTIONS,
    STAGES,
    run_stage,
    write_prompts,
)

QUESTIONS = DEFAULT_QUESTIONS


def main() -> int:
    # Ensure S5 (fullest) prompts are installed for verification.
    s5 = next(s for s in STAGES if s["name"] == "S5_full_features")
    write_prompts(s5["PLAN"], s5["EVIDENCE"], s5["SYNTH"])

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir = ROOT / "eval_out" / f"pe-verify-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    print(f"Verify S5 prompts → {out_dir}\n")
    for q in QUESTIONS:
        print(f"-- {q!r}")
        scores = run_stage(s5, q, out_dir)
        results.append(scores)
        print(
            f"  quality={scores.quality_score} anchor_q={scores.query_anchor_rate} "
            f"anchor_p={scores.page_anchor_rate} offtopic={scores.offtopic_pages} "
            f"cites={scores.n_citations} cited_lines={scores.cited_line_rate} "
            f"PASS={scores.hits_targets}"
        )
        print(f"  queries={scores.queries}")

    report = {
        "promoted": "S5_full_features",
        "results": [s.__dict__ for s in results],
        "pass_rate": sum(1 for s in results if s.hits_targets) / len(results),
        "mean_quality": sum(s.quality_score for s in results) / len(results),
    }
    path = out_dir / "verify_report.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")
    print(
        f"mean_quality={report['mean_quality']:.1f} "
        f"pass_rate={report['pass_rate']:.0%}"
    )
    return 0 if all(s.hits_targets for s in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
