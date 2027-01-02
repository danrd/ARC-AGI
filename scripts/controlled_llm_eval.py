#!/usr/bin/env python3
"""Kaggle-ready A/B benchmark runner for the controlled non-reasoning LLM protocol.

Runs one or more arms of `orchestration.controlled_llm` (`baseline_1pass`,
`induce_apply`, `controlled_full`, `residual_controlled`) against a single
loaded model (`SubsymbolicModule` / `llama.cpp` server on Kaggle GPU, or any
OpenAI-compatible endpoint) with `thinking=False` and `temperature=0`, writing
one JSONL line per `(task, arm)` with full resume support.

    # On Kaggle GPU (Gemma 4 31B Q4, thinking OFF):
    python scripts/controlled_llm_eval.py \
        --model unsloth/gemma-4-31B-it-GGUF:gemma-4-31B-it-Q4_K_S.gguf \
        --tokenizer google/gemma-4-31B-it \
        --tasks-file data/experiments/controlled_llm_panel.json \
        --arms baseline_1pass induce_apply controlled_full residual_controlled \
        --hours 6 --out controlled_ab.jsonl

    # Summarise an existing run without loading a model:
    python scripts/controlled_llm_eval.py --out controlled_ab.jsonl --report
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from data.datasets.splits import DATASETS, load_split  # noqa: E402
from orchestration.controlled_llm import (  # noqa: E402
    ARMS,
    AskFn,
    ControlledConfig,
    ResidualPrefix,
    extract_residual_prefix,
    make_runner_ask_fn,
    run_controlled_protocol,
)
from orchestration.llm_only import llm_only_params  # noqa: E402
from orchestration.run import read_lines  # noqa: E402

DEFAULT_PRIOR = REPO_ROOT / "data/experiments/program_prior.pt"


def load_task_list(
    dataset: str,
    split: str,
    tasks_file: Optional[str],
    limit: Optional[int],
    shard: int,
    shards: int,
) -> Tuple[List[str], Dict[str, str]]:
    """Resolve ordered task IDs and metadata tags for a shard."""
    challenges, _ = load_split(split, dataset)
    if tasks_file is not None:
        raw = json.loads(Path(tasks_file).read_text())
        if isinstance(raw, dict):
            ids = [t for t in raw if t in challenges]
            tags = {t: str(raw[t]) for t in ids}
        else:
            ids = [t for t in raw if t in challenges]
            tags = {t: "panel" for t in ids}
    else:
        ids = list(challenges)
        tags = {t: "all" for t in ids}
    if limit is not None:
        ids = ids[:limit]
    ids = ids[shard::shards]
    return ids, tags


def done_pairs(paths: Iterable[str]) -> set:
    """Set of `(task_id, arm)` already recorded in JSONL output/skip files."""
    done = set()
    for path in paths:
        if not Path(path).exists():
            continue
        for row in read_lines(path):
            if "task" in row and "arm" in row and "solved" in row:
                done.add((row["task"], row["arm"]))
    return done


def verified_tasks(paths: Iterable[str]) -> set:
    """Set of `task_id` that already passed deterministic train-check in JSONL files."""
    passed = set()
    for path in paths:
        if not Path(path).exists():
            continue
        for row in read_lines(path):
            if "task" in row and row.get("train_check_passed"):
                passed.add(row["task"])
    return passed


def grade_grid(grid: Optional[np.ndarray], target: np.ndarray) -> Dict[str, Any]:
    """Exact grid grading matching `orchestration.llm_only.grade`."""
    if grid is None:
        return {"parsed": False, "shape_ok": False, "solved": False, "cells_right": 0.0}
    arr = np.asarray(grid, dtype=int)
    tgt = np.asarray(target, dtype=int)
    same = arr.shape == tgt.shape
    return {
        "parsed": True,
        "shape_ok": bool(same),
        "solved": bool(same and np.array_equal(arr, tgt)),
        "cells_right": round(float((arr == tgt).mean()), 4) if same else 0.0,
    }


def build_residual_fn(
    prior_path: Optional[Path],
    rl_seconds: float,
    seed: int = 0,
    zero_shot_prior: bool = False,
) -> Callable:
    """Lazy RL prefix finder for `residual_controlled`."""
    state: Dict[str, Any] = {"loaded": False, "net": None}
    lock = threading.Lock()

    def find_residual(pairs, test_input) -> Optional[ResidualPrefix]:
        from rl.shape_programs import search_shape_program

        if zero_shot_prior:
            from rl.zero_shot_prior import task_diff_prior

            prior_fn = task_diff_prior
        else:
            with lock:
                if not state["loaded"]:
                    state["loaded"] = True
                    if prior_path is not None and prior_path.exists():
                        import torch

                        from rl.program_policy import load_prior

                        torch.set_num_threads(1)
                        state["net"] = load_prior(prior_path)
            net = state["net"]
            prior_fn = None if net is None else (lambda e, p: net.predict(e, p, temperature=1.2, floor=0.05))
        sf = search_shape_program(
            pairs, test_inputs=[test_input], seconds=rl_seconds, max_steps=2,
            search_kind="best_first", rng=np.random.default_rng(seed), prior_fn=prior_fn,
        )
        return extract_residual_prefix(pairs, test_input, sf, min_closeness=0.65, max_steps=2)

    return find_residual


def make_openai_ask_fn(
    base_url: str,
    model: str,
    api_key: str,
    timeout: float = 180.0,
    tries: int = 3,
    provider: Optional[str] = None,
    quantizations: Optional[Sequence[str]] = None,
) -> AskFn:
    """OpenAI-compatible `ask_fn` for OpenRouter / vLLM / Ollama (with `reasoning` disabled)."""
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)

    def ask(prompt: str, max_tokens: int) -> str:
        extra: Dict[str, Any] = {}
        if "openrouter.ai" in base_url:
            extra["reasoning"] = {"enabled": False}
            prov: Dict[str, Any] = {}
            if provider:
                prov["order"] = [p.strip() for p in provider.split(",") if p.strip()]
            if quantizations:
                prov["quantizations"] = list(quantizations)
                prov.setdefault("sort", "price")
            if prov:
                extra["provider"] = prov
        last_exc: Optional[Exception] = None
        for attempt in range(tries):
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=max_tokens,
                    extra_body=extra or None,
                )
                return resp.choices[0].message.content or ""
            except Exception as exc:  # noqa: BLE001 - retry transient 429/5xx network hiccups
                last_exc = exc
                if attempt + 1 < tries:
                    time.sleep(2.0 * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    return ask


def evaluate_arms(
    dataset: str,
    split: str,
    task_ids: Sequence[str],
    tags: Dict[str, str],
    arms: Sequence[str],
    ask_fn: AskFn,
    out_path: str,
    *,
    hours: Optional[float] = None,
    skip: Sequence[str] = (),
    use_patch: bool = True,
    residual_fn: Optional[Callable] = None,
    cascade: bool = False,
    code_max_revisions: int = 2,
    workers: int = 1,
    clock=time.time,
) -> List[Dict[str, Any]]:
    """Run every `(task_id, arm)` not yet present in `out_path` or `skip`."""
    challenges, solutions = load_split(split, dataset)
    all_existing = [out_path, *skip]
    finished = done_pairs(all_existing)
    already_verified = verified_tasks(all_existing) if cascade else set()
    started = clock()
    records: List[Dict[str, Any]] = []
    residual_cache: Dict[str, Optional[ResidualPrefix]] = {}
    write_lock = threading.Lock()
    res_lock = threading.Lock()

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    def _run_task(task_id: str) -> List[Dict[str, Any]]:
        if hours is not None and clock() - started > hours * 3600:
            return []
        ch = challenges[task_id]
        sol = np.asarray(solutions[task_id][0], dtype=int)
        pairs = [(np.asarray(p["input"], dtype=int), np.asarray(p["output"], dtype=int)) for p in ch["train"]]
        test_in = np.asarray(ch["test"][0]["input"], dtype=int)
        local_rows: List[Dict[str, Any]] = []
        task_verified = task_id in already_verified

        for arm in arms:
            if (task_id, arm) in finished:
                continue
            if cascade and task_verified:
                break
            if hours is not None and clock() - started > hours * 3600:
                break
            residual = None
            if arm in ("residual_controlled", "residual_code", "perception_code", "contrastive_code", "ir_bidirectional") and residual_fn is not None:
                with res_lock:
                    has_it = task_id in residual_cache
                if not has_it:
                    found_res = residual_fn(pairs, test_in)
                    with res_lock:
                        residual_cache[task_id] = found_res
                with res_lock:
                    residual = residual_cache[task_id]
                if cascade and arm in ("residual_controlled", "residual_code") and residual is None:
                    continue
            cfg = ControlledConfig(arm=arm, use_patch=use_patch, code_max_revisions=code_max_revisions)
            try:
                res = run_controlled_protocol(pairs, test_in, ask_fn=ask_fn, config=cfg, residual=residual)
                grades = grade_grid(res.grid, sol)
                err_msg = None
            except Exception as exc:  # noqa: BLE001 - keep batch running if one task exceeds context
                from orchestration.controlled_llm import ControlledResult

                res = ControlledResult(arm=arm)
                grades = {"parsed": False, "shape_ok": False, "solved": False, "cells_right": 0.0}
                err_msg = f"{type(exc).__name__}: {exc}"[:400]
            if res.train_check_passed:
                task_verified = True
            row = {
                "dataset": dataset,
                "split": split,
                "task": task_id,
                "tag": tags.get(task_id, ""),
                "arm": arm,
                **grades,
                "error": err_msg,
                "train_check_passed": res.train_check_passed,
                "train_check_accuracy": res.train_check_accuracy,
                "invariants_ok": res.invariants_ok,
                "invariants_notes": res.invariants_notes,
                "used_residual": res.used_residual,
                "residual_desc": res.residual_desc,
                "used_patch_format": res.used_patch_format,
                "parse_mode": res.parse_mode,
                "calls": res.calls,
                "prompt_chars": res.total_prompt_chars,
                "reply_chars": res.total_reply_chars,
                "seconds": res.seconds,
                "hypothesis": res.hypothesis[:4000],
                "revised_hypothesis": (res.revised_hypothesis or "")[:4000],
                "pred": res.grid.tolist() if res.grid is not None else None,
                "trace": [dataclasses.asdict(step) for step in res.trace],
            }
            local_rows.append(row)
            with write_lock:
                with open(out_path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(
                    f"{task_id} [{arm}]: solved={row['solved']} parsed={row['parsed']} "
                    f"train_ok={row['train_check_passed']} inv_ok={row['invariants_ok']} "
                    f"patch={row['used_patch_format']} res={row['used_residual']} "
                    f"calls={row['calls']} {row['seconds']}s",
                    flush=True,
                )
        return local_rows

    if workers <= 1:
        for tid in task_ids:
            records.extend(_run_task(tid))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_task, tid) for tid in task_ids]
            for fut in as_completed(futs):
                records.extend(fut.result())
    return records


def summarise_report(rows: Sequence[Dict[str, Any]]) -> str:
    """Format a compact Markdown table comparing every arm + train-check calibration."""
    by_arm: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if "arm" in row and "solved" in row:
            by_arm[row["arm"]].append(row)
    if not by_arm:
        return "No records found."

    ordered_arms = [a for a in ARMS if a in by_arm] + [a for a in sorted(by_arm) if a not in ARMS]
    lines = [
        "| Arm | N | Solved | Parsed | Shape OK | Inv OK | Mean Acc | Train-Check Calibration (solved/passed) | Avg Calls | Avg Sec |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for arm in ordered_arms:
        items = by_arm[arm]
        n = len(items)
        solved = sum(bool(r["solved"]) for r in items)
        parsed = sum(bool(r["parsed"]) for r in items)
        shape_ok = sum(bool(r["shape_ok"]) for r in items)
        inv_ok = sum(bool(r.get("invariants_ok")) for r in items)
        mean_acc = sum(float(r.get("cells_right", 0.0)) for r in items) / max(n, 1)
        avg_calls = sum(int(r.get("calls", 1)) for r in items) / max(n, 1)
        avg_sec = sum(float(r.get("seconds", 0.0)) for r in items) / max(n, 1)
        tc_passed = [r for r in items if r.get("train_check_passed")]
        tc_right = sum(bool(r["solved"]) for r in tc_passed)
        cal = f"{tc_right}/{len(tc_passed)} ({100 * tc_right / len(tc_passed):.0f}%)" if tc_passed else "—"
        lines.append(
            f"| `{arm}` | {n} | **{solved}** | {parsed} | {shape_ok} | {inv_ok} | "
            f"{mean_acc * 100:.1f}% | {cal} | {avg_calls:.2f} | {avg_sec:.1f} |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="GGUF repository and file (`REPO:FILE`) or OpenAI model name")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--base-url", default=None, help="optional OpenAI-compatible URL (e.g. OpenRouter/vLLM/Ollama)")
    parser.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--provider", default=None, help="optional comma-separated OpenRouter provider order")
    parser.add_argument("--quantizations", nargs="*", default=None,
                        help="optional OpenRouter quantization filter (e.g. fp8 bf16)")
    parser.add_argument("--dataset", choices=tuple(DATASETS), default="ARC")
    parser.add_argument("--split", choices=["training", "evaluation"], default="evaluation")
    parser.add_argument("--tasks-file", default=None, help="JSON list or {task_id: tag} map")
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    parser.add_argument("--max-revisions", type=int, default=2,
                        help="max deterministic code revision calls (1 => max 2 total calls, 2 => max 3)")
    parser.add_argument("--cascade", action="store_true",
                        help="stop later arms once an earlier arm passes train_check, and skip residual arms when no RL prefix is found")
    parser.add_argument("--no-patch", action="store_true", help="disable sparse PATCH output format")
    parser.add_argument("--rl-seconds", type=float, default=4.0, help="CPU seconds for residual RL prefix search")
    parser.add_argument("--prior", type=Path, default=DEFAULT_PRIOR)
    parser.add_argument("--zero-shot-prior", action="store_true",
                        help="use zero-training task_diff_prior for residual RL prefix search")
    parser.add_argument("--workers", type=int, default=1, help="concurrent task threads (for hosted APIs)")
    parser.add_argument("--context", type=int, default=8192, help="local llama.cpp context window")
    parser.add_argument("--prompt-lookup", type=int, default=None, help="optional speculative prompt-lookup tokens")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--hours", type=float, default=None)
    parser.add_argument("--skip", nargs="*", default=[])
    parser.add_argument("--out", required=True)
    parser.add_argument("--report", action="store_true", help="print summary table from --out and exit")
    args = parser.parse_args()

    if args.report:
        rows = read_lines(args.out) if Path(args.out).exists() else []
        print(summarise_report(rows))
        return 0

    if not args.model:
        parser.error("--model is required unless --report is passed")

    task_ids, tags = load_task_list(args.dataset, args.split, args.tasks_file, args.limit, args.shard, args.shards)
    residual_fn = (build_residual_fn(args.prior, args.rl_seconds, zero_shot_prior=args.zero_shot_prior)
                   if any(a in ("residual_controlled", "residual_code", "perception_code", "contrastive_code", "ir_bidirectional") for a in args.arms) else None)

    module = None
    if args.base_url:
        api_key = os.environ.get(args.api_key_env, "not-needed")
        ask_fn = make_openai_ask_fn(
            args.base_url, args.model, api_key,
            provider=args.provider, quantizations=args.quantizations,
        )
    else:
        from orchestration.configs import ExperimentConfig
        from subsymbolic.prompt_builder import ApproxTokenizer
        from subsymbolic.subsymbolic_module import SubsymbolicModule

        params = llm_only_params(
            args.model, args.tokenizer, max_tokens=1200, thinking=False,
            context=args.context, aids=False, prompt_lookup=args.prompt_lookup,
        )
        params["llm"] = {**params["llm"], "max_context": args.context}
        params["prompt"] = {**params["prompt"], "token_limit": max(args.context - 1200, 2000)}
        config = ExperimentConfig.from_dict(params)
        module = SubsymbolicModule(config, ApproxTokenizer())
        ask_fn = make_runner_ask_fn(module.runner)

    try:
        evaluate_arms(
            args.dataset, args.split, task_ids, tags, args.arms, ask_fn, args.out,
            hours=args.hours, skip=args.skip, use_patch=not args.no_patch,
            residual_fn=residual_fn, cascade=args.cascade,
            code_max_revisions=args.max_revisions, workers=args.workers,
        )
    finally:
        if module is not None:
            module.close()

    rows = read_lines(args.out) if Path(args.out).exists() else []
    print("\n" + summarise_report(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
