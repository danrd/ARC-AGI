#!/usr/bin/env python3
"""Generation component ablation & parameter-scaling benchmark for verified code synthesis.

Answers two concrete frugality questions on a fixed 40-task ARC-1 evaluation panel
(the 24-task `controlled_llm_panel.json` + 16 deterministic additional eval tasks):

1. **Generation ablation (`--mode ablation`)**: on `google/gemma-4-31b-it` (`fp8`,
   `reasoning=False`, `max_calls=2`), compares:
   - `full_prose`: baseline `code_controlled` (`max_tokens=1100`, 2-line rule + code + invariants + helpers)
   - `lean_code_only`: code-only (NO prose, NO comments/docstrings, `max_tokens=500`) + invariants + helpers
   - `lean_no_helpers`: lean code-only WITHOUT `background`/`pieces_of` helpers (`np` only)
   - `lean_no_invariants`: lean code-only WITHOUT `symbolic.invariants` contract
   - `lean_with_perception`: lean code-only WITH `format_object_perception`

2. **Weight-scaling curve (`--mode scaling`)**: runs the chosen frugal protocol across
   dense & MoE models from 4B to 31B (`gemma-3-4b`, `gemma-3-12b`, `gemma-4-26b-a4b`,
   `qwen3-14b`, `qwen3-30b-a3b`, `gemma-3-27b`, `gemma-4-31b`), reporting strict `@1`
   verified accuracy at BOTH `1-call` and `2-call` budgets alongside exact token counts.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from data.datasets.splits import load_split  # noqa: E402
from orchestration.controlled_llm import (  # noqa: E402
    _CODE_HELPERS_SPEC,
    _render_examples,
    build_code_induce_prompt,
    build_code_revise_prompt,
    execute_transform_code,
    extract_python_code,
    format_grid_compact,
    format_invariants_contract,
    format_object_perception,
)
from scripts.controlled_llm_eval import grade_grid, make_openai_ask_fn  # noqa: E402
from symbolic.invariants import STRONG, check, learn  # noqa: E402

PANEL_24 = REPO_ROOT / "data/experiments/controlled_llm_panel.json"

ABLATION_VARIANTS: Tuple[str, ...] = (
    "full_prose",
    "lean_code_only",
    "lean_no_helpers",
    "lean_no_invariants",
    "lean_with_perception",
)

SCALING_MODELS: Tuple[Tuple[str, str, Optional[List[str]]], ...] = (
    ("google/gemma-3-4b-it", "4B dense (4B act)", None),
    ("google/gemma-3-12b-it", "12B dense (12B act)", None),
    ("google/gemma-4-26b-a4b-it", "26B MoE (4B act)", None),
    ("qwen/qwen3-14b", "14B dense (14B act)", None),
    ("qwen/qwen3-30b-a3b-instruct-2507", "30B MoE (3B act)", None),
    ("google/gemma-3-27b-it", "27B dense (27B act)", None),
    ("google/gemma-4-31b-it", "31B dense (31B act)", ["fp8"]),
)


def build_panel_40() -> List[str]:
    """Deterministic 40-task ARC-1 evaluation panel (24 curated + 16 additional)."""
    challenges, _ = load_split("evaluation", "ARC")
    raw = json.loads(PANEL_24.read_text(encoding="utf-8"))
    ids = [t for t in raw if t in challenges]
    seen = set(ids)
    for tid in challenges:
        if tid not in seen:
            ids.append(tid)
            seen.add(tid)
        if len(ids) >= 40:
            break
    return ids


def _build_variant_induce_prompt(
    variant: str,
    pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    test_input: np.ndarray,
    contract: str,
    perception_note: Optional[str],
) -> str:
    if variant == "full_prose":
        return build_code_induce_prompt(pairs, test_input, contract)

    facts_block = "" if variant == "lean_no_invariants" else f"\n\nVerified facts:\n{contract}"
    perc_block = (
        f"\n\nCore Knowledge object perception:\n{perception_note}"
        if (variant == "lean_with_perception" and perception_note)
        else ""
    )
    helpers_block = (
        "Pre-imported: `np` (numpy), `Counter`, `defaultdict`, `deque`, `math`, `itertools`."
        if variant == "lean_no_helpers"
        else _CODE_HELPERS_SPEC
    )
    return (
        "Write a concise, general Python function `def transform(grid: np.ndarray) -> np.ndarray:` "
        "solving this ARC puzzle for all training examples and the test input. "
        "Do NOT hardcode coordinates or example-specific outputs."
        f"{facts_block}{perc_block}\n\n{helpers_block}\n\n"
        f"{_render_examples(pairs, with_col_ruler=False, include_sparse_diffs=False)}\n\n"
        f"Test Input:\n{format_grid_compact(test_input)}\n\n"
        "Output ONLY a single ```python``` block with `def transform(grid):`. "
        "NO prose outside the code block, NO docstrings, NO comments."
    )


def _build_variant_revise_prompt(
    variant: str,
    pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    test_input: np.ndarray,
    contract: str,
    prev_code: str,
    feedback: str,
) -> str:
    if variant == "full_prose":
        return build_code_revise_prompt(pairs, test_input, contract, prev_code, feedback)
    facts_block = "" if variant == "lean_no_invariants" else f"\n\nVerified facts:\n{contract}"
    return (
        "Previous `transform(grid)` failed training verification.\n\n"
        f"Previous code:\n```python\n{prev_code[:1800]}\n```\n\n"
        f"Exact errors:\n{feedback[:900]}{facts_block}\n\n"
        f"{_render_examples(pairs, with_col_ruler=False, include_sparse_diffs=False)}\n\n"
        f"Test Input:\n{format_grid_compact(test_input)}\n\n"
        "Output ONLY the fixed ```python``` block with `def transform(grid):`. "
        "NO prose, NO docstrings, NO comments."
    )


def run_one(
    task_id: str,
    pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    test_in: np.ndarray,
    target: np.ndarray,
    *,
    model: str,
    variant: str,
    ask_fn,
    max_calls: int = 2,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    inv = learn(pairs)
    contract = format_invariants_contract(pairs, test_in, invariants=inv)
    perc = format_object_perception(pairs, test_in) if variant == "lean_with_perception" else None
    max_tokens = 1100 if variant == "full_prose" else 500

    best_grid: Optional[np.ndarray] = None
    best_score = (-1, -1, -1.0)
    last_code = ""
    last_fb = ""
    trace: List[Dict[str, Any]] = []
    tot_p_chars = 0
    tot_r_chars = 0
    err_msg: Optional[str] = None
    ver_call: Optional[int] = None

    for attempt in range(max_calls):
        if attempt == 0:
            prompt = _build_variant_induce_prompt(variant, pairs, test_in, contract, perc)
        else:
            prompt = _build_variant_revise_prompt(variant, pairs, test_in, contract, last_code, last_fb)
        c0 = time.perf_counter()
        try:
            reply = ask_fn(prompt, max_tokens) or ""
        except Exception as exc:  # noqa: BLE001
            err_msg = f"{type(exc).__name__}: {exc}"[:300]
            break
        dt = time.perf_counter() - c0
        tot_p_chars += len(prompt)
        tot_r_chars += len(reply)
        code = extract_python_code(reply)
        if not code:
            last_code = ""
            last_fb = "No ```python``` block defining `def transform(grid):` found."
            trace.append({
                "attempt": attempt + 1, "p_chars": len(prompt), "r_chars": len(reply),
                "sec": round(dt, 2), "ok": False, "exact": False, "inv_ok": False, "acc": 0.0,
            })
            continue
        ex = execute_transform_code(code, pairs, test_in, timeout_s=2.5)
        last_code = code
        last_fb = ex.feedback
        inv_ok = False
        if ex.test_grid is not None:
            viols = check(inv, test_in, ex.test_grid)
            inv_ok = not any(v.severity == STRONG for v in viols)
            if not inv_ok:
                last_fb += "\nInvariant warnings: " + "; ".join(v.message for v in viols)
        trace.append({
            "attempt": attempt + 1, "p_chars": len(prompt), "r_chars": len(reply),
            "sec": round(dt, 2), "ok": ex.ok, "exact": ex.all_exact, "inv_ok": inv_ok,
            "acc": round(ex.mean_acc, 4),
        })
        if ex.ok and ex.test_grid is not None:
            sc = (int(ex.all_exact), int(inv_ok), ex.mean_acc)
            if best_grid is None or sc > best_score:
                best_grid = ex.test_grid
                best_score = sc
        if ex.all_exact and inv_ok:
            ver_call = attempt + 1
            break

    grades = grade_grid(best_grid, target)
    return {
        "task": task_id,
        "model": model,
        "variant": variant,
        **grades,
        "train_check_passed": ver_call is not None,
        "verified_at_call": ver_call,
        "calls": len(trace),
        "prompt_chars": tot_p_chars,
        "reply_chars": tot_r_chars,
        "seconds": round(time.perf_counter() - t0, 2),
        "error": err_msg,
        "trace": trace,
    }


def summarise(rows: Sequence[Dict[str, Any]], group_key: str) -> str:
    by_g: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_g[r[group_key]].append(r)
    lines = [
        f"| {group_key} | N | 1-call Ver @1 | 2-call Ver @1 | All-Parsed @1 | Mean Acc | Avg Calls | ~In Tok/task | ~Out Tok/task | Avg Sec |",
        "| --- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for g, items in by_g.items():
        n = len(items)
        v1_pass = [r for r in items if r.get("verified_at_call") == 1]
        v1_ok = sum(bool(r["solved"]) for r in v1_pass)
        v2_pass = [r for r in items if r.get("train_check_passed")]
        v2_ok = sum(bool(r["solved"]) for r in v2_pass)
        solved = sum(bool(r["solved"]) for r in items)
        acc = 100.0 * sum(float(r.get("cells_right", 0.0)) for r in items) / max(n, 1)
        calls = sum(int(r.get("calls", 0)) for r in items) / max(n, 1)
        in_tok = sum(int(r.get("prompt_chars", 0)) for r in items) / max(n, 1) / 3.0
        out_tok = sum(int(r.get("reply_chars", 0)) for r in items) / max(n, 1) / 3.5
        sec = sum(float(r.get("seconds", 0.0)) for r in items) / max(n, 1)
        c1 = f"**{v1_ok}/{len(v1_pass)}**" if v1_pass else "0/0"
        c2 = f"**{v2_ok}/{len(v2_pass)}**" if v2_pass else "0/0"
        lines.append(
            f"| `{g}` | {n} | {c1} | {c2} | {solved} | {acc:.1f}% | {calls:.2f} | {in_tok:.0f} | {out_tok:.0f} | {sec:.1f} |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("ablation", "scaling"), required=True)
    parser.add_argument("--variant", default="lean_code_only", choices=ABLATION_VARIANTS,
                        help="prompt variant used in --mode scaling")
    parser.add_argument("--models", nargs="*", default=None,
                        help="optional override list of OpenRouter model IDs for --mode scaling")
    parser.add_argument("--max-calls", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", required=True)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()

    out_path = Path(args.out)
    if args.report:
        rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        print(summarise(rows, "variant" if args.mode == "ablation" else "model"))
        return 0

    api_key = os.environ["OPENROUTER_API_KEY"]
    challenges, solutions = load_split("evaluation", "ARC")
    task_ids = build_panel_40()
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["task"], r["model"], r["variant"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_lock = threading.Lock()

    if args.mode == "ablation":
        jobs = [
            (tid, "google/gemma-4-31b-it", var, ["fp8"])
            for var in ABLATION_VARIANTS
            for tid in task_ids
            if (tid, "google/gemma-4-31b-it", var) not in done
        ]
    else:
        selected = (
            [(m, m, ["fp8"] if m == "google/gemma-4-31b-it" else None) for m in args.models]
            if args.models
            else list(SCALING_MODELS)
        )
        jobs = [
            (tid, model, args.variant, quants)
            for model, _, quants in selected
            for tid in task_ids
            if (tid, model, args.variant) not in done
        ]

    ask_cache: Dict[str, Any] = {}
    for _, model, _, quants in jobs:
        if model not in ask_cache:
            ask_cache[model] = make_openai_ask_fn(
                "https://openrouter.ai/api/v1", model, api_key, quantizations=quants,
            )

    def _run(job):
        tid, model, var, _ = job
        ch = challenges[tid]
        pairs = [(np.asarray(p["input"], dtype=int), np.asarray(p["output"], dtype=int)) for p in ch["train"]]
        te = np.asarray(ch["test"][0]["input"], dtype=int)
        tgt = np.asarray(solutions[tid][0], dtype=int)
        row = run_one(tid, pairs, te, tgt, model=model, variant=var, ask_fn=ask_cache[model], max_calls=args.max_calls)
        with write_lock:
            with out_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(
                f"{tid} [{model.split('/')[-1]}|{var}]: solved={row['solved']} ver={row['verified_at_call']} "
                f"calls={row['calls']} out_tok~{row['reply_chars']//3.5:.0f} {row['seconds']}s",
                flush=True,
            )
        return row

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run, j) for j in jobs]
        for fut in as_completed(futs):
            fut.result()

    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    print("\n" + summarise(rows, "variant" if args.mode == "ablation" else "model"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
