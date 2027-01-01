#!/usr/bin/env python3
"""Online / curriculum gradient-free MacroBank evaluation (zero dataset leakage).

Measures whether accumulating verified, human-readable compositions in
`symbolic.macro_bank.MacroBank` during an online task stream improves accuracy,
solution speed, or cross-benchmark transfer without any gradient training:

1. `cold`: every task solved independently (`bank=None`).
2. `online` (over randomized task orderings `seeds`): starts from an empty
   `MacroBank()`, promotes verified `is_general_program` solutions via
   `promote_shape_solution(bank, sf)` after each task, and passes the growing
   bank to subsequent tasks.
3. Optional `transfer`: evaluates a populated `MacroBank` from another split
   (e.g. ARC-1 -> ARC-2) against `cold` with zero gradient updates.

    python scripts/macro_bank_eval.py --dataset ARC --limit 120 --seeds 0 1 2 \
        --seconds 3.0 --out data/experiments/runs/macro_bank_online.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from data.datasets.splits import DATASETS, load_split  # noqa: E402
from rl.program_search import is_general_program  # noqa: E402
from rl.shape_programs import promote_shape_solution, search_shape_program, shape_answers  # noqa: E402
from rl.zero_shot_prior import task_diff_prior  # noqa: E402
from symbolic.macro_bank import MacroBank  # noqa: E402


def _solve_one(
    tid: str,
    ch: dict,
    sol_list: Sequence,
    seconds: float,
    max_steps: int,
    search_kind: str,
    seed: int,
    bank: Optional[MacroBank],
) -> Tuple[Dict[str, Any], Any]:
    pairs = [(np.asarray(p["input"]), np.asarray(p["output"])) for p in ch["train"]]
    test_ins = [np.asarray(t["input"]) for t in ch["test"]]
    truths = [np.asarray(s) for s in sol_list]

    prior_fn = lambda e, p: task_diff_prior(e, p, bank=bank)  # noqa: E731
    sf = search_shape_program(
        pairs, test_inputs=test_ins, seconds=seconds, max_steps=max_steps,
        search_kind=search_kind, rng=np.random.default_rng(seed),
        prior_fn=prior_fn, bank=bank,
    )
    general_ok = False
    ok1 = False
    if sf.solved:
        general_ok = True
        if sf.env is not None and sf.found is not None and sf.found.path:
            general_ok, _ = is_general_program(
                sf.env, sf.found.path, transform=sf.transform, post_transform=sf.post_transform,
            )
        guesses = shape_answers(sf, test_ins[0])
        if guesses and guesses[0].shape == truths[0].shape and np.array_equal(guesses[0], truths[0]):
            ok1 = True

    rec = {
        "task": tid,
        "solved": bool(sf.solved),
        "general_ok": bool(general_ok),
        "ok1": bool(ok1),
        "closeness": round(float(sf.closeness), 4),
        "steps": int(sf.steps),
        "seconds": round(float(sf.seconds), 3),
        "transform": sf.transform,
        "n_actions": len(sf.found.program) if sf.found is not None else 0,
    }
    return rec, sf


def _cold_worker(args):
    tid, ch, sol, seconds, max_steps, search_kind, seed, bank_dict = args
    bank = MacroBank.from_dict(bank_dict) if bank_dict is not None else None
    rec, _ = _solve_one(tid, ch, sol, seconds, max_steps, search_kind, seed, bank)
    return rec


def _online_stream_worker(args):
    order, chals, sols, seconds, max_steps, search_kind, order_seed = args
    bank = MacroBank()
    recs: List[Dict[str, Any]] = []
    promoted_events: List[Dict[str, Any]] = []
    for pos, tid in enumerate(order):
        rec, sf = _solve_one(tid, chals[tid], sols[tid], seconds, max_steps, search_kind, 0, bank)
        promoted = promote_shape_solution(bank, sf)
        rec["order_pos"] = pos
        rec["promoted"] = bool(promoted)
        rec["bank_grid_macros"] = len(bank.grid_macros)
        rec["bank_program_macros"] = len(bank.program_macros)
        recs.append(rec)
        if promoted:
            promoted_events.append({
                "pos": pos, "task": tid, "transform": sf.transform,
                "n_actions": rec["n_actions"], "ok1": rec["ok1"],
            })
    return {
        "order_seed": order_seed,
        "records": recs,
        "promoted_events": promoted_events,
        "final_bank": bank.to_dict(),
    }


def _summarize_records(recs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    gen = [r for r in recs if r["general_ok"]]
    ok = [r for r in gen if r["ok1"]]
    return {
        "n": len(recs),
        "solved": sum(r["solved"] for r in recs),
        "general_ok": len(gen),
        "ok1": len(ok),
        "precision": round(len(ok) / max(len(gen), 1), 4),
        "mean_close": round(float(np.mean([r["closeness"] for r in recs])), 4) if recs else 0.0,
        "total_cpu_s": round(float(sum(r["seconds"] for r in recs)), 2),
        "median_solved_s": round(float(np.median([r["seconds"] for r in ok])), 3) if ok else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="ARC", choices=tuple(DATASETS))
    parser.add_argument("--split", default="evaluation", choices=("training", "evaluation"))
    parser.add_argument("--limit", type=int, default=120, help="Number of tasks in the online panel (0 = all)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="Random task ordering seeds")
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--search", default="two_phase", choices=("two_phase", "best_first", "beam"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--transfer-dataset", default=None, choices=tuple(DATASETS),
                        help="Optional second dataset to measure zero-gradient MacroBank transfer")
    parser.add_argument("--out", default=str(REPO_ROOT / "data/experiments/runs/macro_bank_online.json"))
    args = parser.parse_args()

    chals, sols = load_split(args.split, args.dataset)
    all_ids = sorted(chals)
    if args.limit and args.limit < len(all_ids):
        panel_rng = np.random.default_rng(42)
        panel = sorted(panel_rng.choice(all_ids, size=args.limit, replace=False).tolist())
    else:
        panel = all_ids
    sub_chals = {t: chals[t] for t in panel}
    sub_sols = {t: sols[t] for t in panel}

    t0 = time.time()
    print(f"MacroBank online eval: {args.dataset}/{args.split} N={len(panel)} seeds={args.seeds} "
          f"budget={args.seconds}s search={args.search}", flush=True)

    # 1. Cold baseline (parallel across tasks)
    cold_work = [(t, sub_chals[t], sub_sols[t], args.seconds, args.max_steps, args.search, 0, None) for t in panel]
    cold_recs: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(args.workers) as pool:
        for fut in as_completed([pool.submit(_cold_worker, item) for item in cold_work]):
            cold_recs.append(fut.result())
    cold_recs.sort(key=lambda r: r["task"])
    cold_by = {r["task"]: r for r in cold_recs}
    cold_summary = _summarize_records(cold_recs)
    print(f"  [cold]   {cold_summary} ({time.time() - t0:.1f}s)", flush=True)

    # 2. Online streams (parallel across ordering seeds)
    stream_jobs = []
    for s in args.seeds:
        order = list(panel)
        np.random.default_rng(s).shuffle(order)
        stream_jobs.append((order, sub_chals, sub_sols, args.seconds, args.max_steps, args.search, s))

    streams: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(min(args.workers, len(stream_jobs))) as pool:
        for fut in as_completed([pool.submit(_online_stream_worker, job) for job in stream_jobs]):
            streams.append(fut.result())
    streams.sort(key=lambda x: x["order_seed"])

    online_summaries = []
    for st in streams:
        recs = st["records"]
        summ = _summarize_records(recs)
        both = [r for r in recs if r["ok1"] and cold_by[r["task"]]["ok1"]]
        speed_ratios = [
            cold_by[r["task"]]["seconds"] / max(r["seconds"], 1e-3)
            for r in both if cold_by[r["task"]]["seconds"] >= 0.05
        ]
        gained = [r["task"] for r in recs if r["ok1"] and not cold_by[r["task"]]["ok1"]]
        lost = [r["task"] for r in recs if not r["ok1"] and cold_by[r["task"]]["ok1"]]
        summ["order_seed"] = st["order_seed"]
        summ["gained"] = gained
        summ["lost"] = lost
        summ["grid_macros"] = len(st["final_bank"]["grid_macros"])
        summ["program_macros"] = len(st["final_bank"]["program_macros"])
        summ["median_speedup_solved"] = round(float(np.median(speed_ratios)), 3) if speed_ratios else 1.0
        online_summaries.append(summ)
        print(f"  [online seed={st['order_seed']}] ok1={summ['ok1']}/{summ['general_ok']} "
              f"mean_close={summ['mean_close']} cpu={summ['total_cpu_s']}s "
              f"macros=({summ['grid_macros']}g,{summ['program_macros']}p) "
              f"gained={gained} lost={lost} speedup={summ['median_speedup_solved']}x", flush=True)

    # 3. Optional zero-gradient cross-dataset transfer (e.g. ARC-1 MacroBank -> ARC-2)
    transfer_report = None
    if args.transfer_dataset:
        # Merge verified macros from seed 0 bank
        bank_dict = streams[0]["final_bank"]
        t_chals, t_sols = load_split(args.split, args.transfer_dataset)
        t_ids = sorted(t_chals)
        t_cold_work = [(t, t_chals[t], t_sols[t], args.seconds, args.max_steps, args.search, 0, None) for t in t_ids]
        t_warm_work = [(t, t_chals[t], t_sols[t], args.seconds, args.max_steps, args.search, 0, bank_dict) for t in t_ids]
        with ProcessPoolExecutor(args.workers) as pool:
            t_cold = sorted([f.result() for f in as_completed([pool.submit(_cold_worker, i) for i in t_cold_work])],
                            key=lambda r: r["task"])
            t_warm = sorted([f.result() for f in as_completed([pool.submit(_cold_worker, i) for i in t_warm_work])],
                            key=lambda r: r["task"])
        transfer_report = {
            "target_dataset": args.transfer_dataset,
            "cold": _summarize_records(t_cold),
            "with_bank": _summarize_records(t_warm),
            "mean_close_delta": round(
                _summarize_records(t_warm)["mean_close"] - _summarize_records(t_cold)["mean_close"], 4
            ),
        }
        print(f"  [transfer -> {args.transfer_dataset}] cold={transfer_report['cold']} | "
              f"warm={transfer_report['with_bank']} | delta={transfer_report['mean_close_delta']:+.4f}", flush=True)

    payload = {
        "dataset": args.dataset,
        "split": args.split,
        "panel_size": len(panel),
        "seconds": args.seconds,
        "search": args.search,
        "cold_summary": cold_summary,
        "online_summaries": online_summaries,
        "transfer": transfer_report,
        "sample_bank": streams[0]["final_bank"] if streams else {},
        "wall_seconds": round(time.time() - t0, 1),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
