#!/usr/bin/env python3
"""Paper-ready side-by-side summary of all solving sources across ARC-1 eval and ARC-2 eval.

Reads the saved `source_answers*.json` files (without running any search or model)
and prints Markdown tables for:
- Per-source coverage, right @1, precision, and unique solves (tasks solved by no other source)
- Pairwise overlap between sources
- Ensemble cascade & agree scores across rule-length thresholds

    python scripts/benchmark_summary.py
    python scripts/benchmark_summary.py --out data/experiments/benchmark_summary.md
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Dict, List, Set

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from data.datasets.splits import load_split  # noqa: E402
from orchestration import source_selection as sel  # noqa: E402
from scripts.source_answers import per_task  # noqa: E402


def summarise_split(dataset: str, split: str, answers_path: Path) -> str:
    answers = json.loads(answers_path.read_text())
    _, raw_solutions = load_split(split, dataset)
    solutions = {t: np.asarray(s[0]) for t, s in raw_solutions.items()}
    tasks = per_task(answers)
    n_total = len(solutions)

    solved_by: Dict[str, Set[str]] = {}
    answered_by: Dict[str, Set[str]] = {}
    for source in sel.ORDER:
        ans_map = answers.get(source, {})
        answered_by[source] = set(ans_map)
        solved_by[source] = {
            t for t in ans_map
            if t in tasks and source in tasks[t] and sel.same(np.asarray(tasks[t][source][0]), solutions[t])
        }

    union_solved = set().union(*solved_by.values()) if solved_by else set()
    lines: List[str] = [
        f"## {dataset} {split} (N = {n_total})",
        "",
        "| Source | Answered | Right @1 | Precision | Unique @1 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for source in sel.ORDER:
        n_ans = len(answered_by[source])
        n_ok = len(solved_by[source])
        others = set().union(*(solved_by[s] for s in sel.ORDER if s != source))
        n_uniq = len(solved_by[source] - others)
        prec = f"{100.0 * n_ok / n_ans:.1f}%" if n_ans else "—"
        lines.append(f"| `{source}` | {n_ans} | **{n_ok}** | {prec} | {n_uniq} |")
    lines.append(f"| **Oracle union** | {len(tasks)} | **{len(union_solved)}** | "
                 f"{100.0 * len(union_solved) / max(len(tasks), 1):.1f}% | — |")

    overlaps = [
        f"`{a}` ∩ `{b}` = {len(solved_by[a] & solved_by[b])}"
        for a, b in itertools.combinations(sel.ORDER, 2)
        if solved_by[a] & solved_by[b]
    ]
    if overlaps:
        lines += ["", "**Pairwise overlaps (right @1):** " + ", ".join(overlaps)]

    lines += [
        "",
        "| Rule cost cap | Strategy | Right @1 | Right @2 | Answered | Breakdown (`[right, answered]`) |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for limit in (2, 3, 4, 5, float("inf")):
        cap = "∞" if limit == float("inf") else f"≤ {limit}"
        p2 = sel.score_pass2(tasks, solutions, limit)["right"]
        for strat in ("cascade", "agree"):
            res = sel.score(tasks, solutions, strat, limit)
            breakdown = ", ".join(f"`{k}`: {v[0]}/{v[1]}" for k, v in res["by_source"].items())
            p2_col = f"**{p2}**" if strat == "agree" else "—"
            lines.append(f"| {cap} | `{strat}` | **{res['right']}** | {p2_col} | {res['answered']} | {breakdown} |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arc1", type=Path, default=REPO_ROOT / "data/experiments/source_answers_eval.json")
    parser.add_argument("--arc2", type=Path, default=REPO_ROOT / "data/experiments/source_answers_arc2_eval.json")
    parser.add_argument("--out", type=Path, default=None, help="optional path to write the Markdown report")
    args = parser.parse_args()

    sections: List[str] = ["# Multi-Source ARC Evaluation Summary", ""]
    if args.arc1.exists():
        sections.append(summarise_split("ARC", "evaluation", args.arc1))
    if args.arc2.exists():
        sections.append(summarise_split("ARC2", "evaluation", args.arc2))
    report = "\n\n".join(sections) + "\n"
    print(report)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
