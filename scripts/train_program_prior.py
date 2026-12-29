#!/usr/bin/env python3
"""Expert-iteration RL loop over ProgramEnv: harvest MCTS trajectories on real
ARC-1 training tasks (no synthetic data), train `ProgramPriorNet`, and evaluate
guided MCTS on held-out evaluation splits.

    python scripts/train_program_prior.py --rounds 2 --steps 1500 --workers 8 \
        --out data/experiments/program_prior.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from data.datasets.splits import load_split  # noqa: E402
from rl.program_env import ProgramEnv  # noqa: E402
from rl.program_policy import (  # noqa: E402
    MAX_SPATIAL_PAIRS,
    SPATIAL_CHANNELS,
    SPATIAL_SIZE,
    STATE_DIM,
    action_targets,
    load_prior,
    position_colour_roles,
    position_features,
    position_spatial,
    save_prior,
    train_prior,
)
from rl.program_search import answers, beam_search, mcts_search, progressive_beam_search, two_phase_search  # noqa: E402
from rl.shape_programs import reachable_shape_candidates, search_shape_program, shape_answers  # noqa: E402

_WORKER_PRIOR = None


def _init_worker(prior_path: Optional[str]):
    global _WORKER_PRIOR
    torch.set_num_threads(1)
    _WORKER_PRIOR = load_prior(Path(prior_path)) if prior_path else None


def same_shape_tasks(split: str, dataset: str = "ARC"):
    chals, sols = load_split(split, dataset)
    return [
        (tid, chals[tid], sols[tid])
        for tid in chals
        if all(np.shape(p["input"]) == np.shape(p["output"]) for p in chals[tid]["train"])
        and all(np.shape(t["input"]) == np.shape(s) for t, s in zip(chals[tid]["test"], sols[tid]))
    ]


def all_split_tasks(split: str, dataset: str = "ARC"):
    chals, sols = load_split(split, dataset)
    return [(tid, chals[tid], sols[tid]) for tid in chals]


def _task_signature(challenge) -> tuple:
    return tuple(
        (np.asarray(p["input"]).shape, np.asarray(p["input"]).tobytes(),
         np.asarray(p["output"]).shape, np.asarray(p["output"]).tobytes())
        for p in challenge["train"]
    )


def clean_arc2_training_tasks():
    """ARC-2 training tasks strictly disjoint from ARC-1 training, ARC-1 evaluation,
    and ARC-2 evaluation (checked by both task ID and exact training-pair grid hashes)."""
    a1_tr, _ = load_split("training", "ARC")
    a1_ev, _ = load_split("evaluation", "ARC")
    a2_tr, a2_sol = load_split("training", "ARC2")
    a2_ev, _ = load_split("evaluation", "ARC2")
    excluded_ids = set(a1_tr) | set(a1_ev) | set(a2_ev)
    excluded_sigs = {_task_signature(c) for c in (*a1_tr.values(), *a1_ev.values(), *a2_ev.values())}
    return [
        (tid, a2_tr[tid], a2_sol[tid])
        for tid in a2_tr
        if tid not in excluded_ids and _task_signature(a2_tr[tid]) not in excluded_sigs
    ]


def _run_search(search_kind, env, steps, seconds, rng, prior_fn, value_weight, puct_c, on_step=None):
    if search_kind == "beam":
        return beam_search(env, steps=steps, seconds=seconds, rng=rng, prior_fn=prior_fn, on_step=on_step)
    if search_kind == "progressive":
        return progressive_beam_search(
            env, steps=steps, seconds=seconds, rng=rng, prior_fn=prior_fn,
            value_weight=value_weight, on_step=on_step,
        )
    if search_kind == "two_phase":
        return two_phase_search(
            env, steps=steps, seconds=seconds, rng=rng, prior_fn=prior_fn,
            value_weight=value_weight, on_step=on_step,
        )
    return mcts_search(
        env, steps=steps, seconds=seconds, rng=rng,
        prior_fn=prior_fn, value_weight=value_weight, puct_c=puct_c, on_step=on_step,
    )


def _harvest_one(args):
    (tid, ch, sol_list, search_kind, steps, seconds, seed, puct_c, value_weight,
     temperature, floor, env_opts, use_spatial) = args
    raw_pairs = [(np.asarray(p["input"]), np.asarray(p["output"])) for p in ch["train"]]
    raw_tests = [np.asarray(t["input"]) for t in ch["test"]]
    truths = [np.asarray(s) for s in sol_list]

    if all(i.shape == o.shape for i, o in raw_pairs):
        pairs, test_ins = raw_pairs, raw_tests
    else:
        cands = reachable_shape_candidates(raw_pairs, raw_tests)
        # Skip unreachable or 0-step exact shape matches (no ProgramEnv steps to harvest).
        if not cands or cands[0].initial_match >= 1.0 - 1e-12:
            empty_x = np.zeros((0, STATE_DIM), dtype=np.float32)
            empty_y = np.zeros((0, 7), dtype=np.int64)
            empty_w = np.zeros((0,), dtype=np.float32)
            empty_s = np.zeros((0, MAX_SPATIAL_PAIRS, SPATIAL_CHANNELS, SPATIAL_SIZE, SPATIAL_SIZE), dtype=np.uint8)
            return {
                "task": tid, "train_solved": bool(cands and cands[0].initial_match >= 1.0 - 1e-12),
                "test_ok1": bool(cands and cands[0].initial_match >= 1.0 - 1e-12
                                 and all(np.array_equal(g, tr) for g, tr in zip(cands[0].test_inputs, truths))),
                "test_ok2": bool(cands and cands[0].initial_match >= 1.0 - 1e-12
                                 and all(np.array_equal(g, tr) for g, tr in zip(cands[0].test_inputs, truths))),
                "closeness": 1.0 if (cands and cands[0].initial_match >= 1.0 - 1e-12) else 0.0,
                "steps": 0, "program": [cands[0].name] if cands else [],
                "xs": empty_x, "ys": empty_y, "ws": empty_w, "vs": empty_w,
                "ss": empty_s if use_spatial else None,
            }
        pairs, test_ins = cands[0].pairs, cands[0].test_inputs

    env = ProgramEnv(pairs, test_inputs=test_ins, **env_opts)

    prior_fn = (None if _WORKER_PRIOR is None
                else (lambda e, p: _WORKER_PRIOR.predict(e, p, temperature=temperature, floor=floor)))

    gains: List[tuple] = []

    def on_step(pos, action, before, after):
        if after is not None and after > before + 0.02:
            gains.append((after - before, pos, action, after))

    found = _run_search(
        search_kind, env, steps, seconds, np.random.default_rng(seed),
        prior_fn, value_weight, puct_c, on_step=on_step,
    )

    xs, ys, ws, vs, ss = [], [], [], [], []
    # 1. Exact winning trajectory (high weight, value = 1.0)
    if found.solved:
        for pos, act in found.path:
            feat = position_features(env, pos)
            sp = position_spatial(env, pos) if use_spatial else None
            roles, _ = position_colour_roles(env, pos)
            xs.append(feat)
            ys.append(action_targets(act, roles))
            ws.append(5.0)
            vs.append(1.0)
            if use_spatial:
                ss.append(sp)
            # Also learn from up to 3 synonym wordings (teaches general selectors)
            syns = [a for a in env.synonyms(pos, act) if a != act][:3]
            for syn in syns:
                xs.append(feat)
                ys.append(action_targets(syn, roles))
                ws.append(1.0)
                vs.append(1.0)
                if use_spatial:
                    ss.append(sp)

    # 2. Top-25 positive-gain transitions across the search tree
    gains.sort(key=lambda item: -item[0])
    seen_acts = set()
    kept = 0
    for gain, pos, act, after in gains:
        key = (act.name, act.level, act.first, act.second)
        if key in seen_acts:
            continue
        seen_acts.add(key)
        roles, _ = position_colour_roles(env, pos)
        xs.append(position_features(env, pos))
        ys.append(action_targets(act, roles))
        ws.append(min(float(gain) * 4.0, 2.0))
        vs.append(float(np.clip(max(found.closeness, after), 0.0, 1.0)))
        if use_spatial:
            ss.append(position_spatial(env, pos))
        kept += 1
        if kept >= 25:
            break

    # 3. Root value calibration sample (no policy label)
    xs.append(position_features(env, env.start()))
    ys.append((-1, -1, -1, -1, -1, -1, -1))
    ws.append(0.0)
    vs.append(float(np.clip(found.closeness, 0.0, 1.0)))
    if use_spatial:
        ss.append(position_spatial(env, env.start()))

    ok1 = ok2 = False
    if found.solved:
        ok1_all, ok2_all = [], []
        for tin, tr in zip(test_ins, truths):
            ans = answers(env, found.path, tin)
            ok1_all.append(bool(ans and ans[0].shape == tr.shape and np.array_equal(ans[0], tr)))
            ok2_all.append(any(g.shape == tr.shape and np.array_equal(g, tr) for g in ans[:2]))
        ok1, ok2 = all(ok1_all), all(ok2_all)

    return {
        "task": tid,
        "train_solved": found.solved,
        "test_ok1": ok1,
        "test_ok2": ok2,
        "closeness": round(found.closeness, 4),
        "steps": found.steps,
        "program": [list(a) for a in found.program],
        "xs": np.asarray(xs, dtype=np.float32),
        "ys": np.asarray(ys, dtype=np.int64),
        "ws": np.asarray(ws, dtype=np.float32),
        "vs": np.asarray(vs, dtype=np.float32),
        "ss": np.asarray(ss, dtype=np.uint8) if use_spatial else None,
    }


def _eval_one(args):
    ds, tid, ch, sol_list, search_kind, steps, seconds, seed, puct_c, value_weight, temperature, floor, env_opts = args
    pairs = [(p["input"], p["output"]) for p in ch["train"]]
    test_ins = [np.asarray(t["input"]) for t in ch["test"]]
    truths = [np.asarray(s) for s in sol_list]
    t0 = time.time()
    prior_fn = (None if _WORKER_PRIOR is None
                else (lambda e, p: _WORKER_PRIOR.predict(e, p, temperature=temperature, floor=floor)))
    if all(np.shape(i) == np.shape(o) for i, o in pairs) and search_kind == "mcts":
        env = ProgramEnv(pairs, test_inputs=test_ins, **env_opts)
        found = _run_search(
            search_kind, env, steps, seconds, np.random.default_rng(seed),
            prior_fn, value_weight, puct_c,
        )
        rec = {
            "dataset": ds, "task": tid,
            "train_solved": found.solved, "closeness": round(found.closeness, 4),
            "steps": found.steps, "seconds": round(time.time() - t0, 2),
            "program": [list(a) for a in found.program],
            "test_ok1": False, "test_ok2": False, "n_answers": 0,
        }
        if found.solved:
            ok1_all, ok2_all, n_ans = [], [], []
            for tin, tr in zip(test_ins, truths):
                ans = answers(env, found.path, tin)
                n_ans.append(len(ans))
                ok1_all.append(bool(ans and ans[0].shape == tr.shape and np.array_equal(ans[0], tr)))
                ok2_all.append(any(g.shape == tr.shape and np.array_equal(g, tr) for g in ans[:2]))
            rec["test_ok1"] = all(ok1_all)
            rec["test_ok2"] = all(ok2_all)
            rec["n_answers"] = n_ans[0] if n_ans else 0
        return rec

    res = search_shape_program(
        pairs, test_inputs=test_ins, seconds=seconds or 4.0,
        search_kind="progressive" if search_kind == "progressive" else "beam",
        rng=np.random.default_rng(seed), prior_fn=prior_fn, **env_opts,
    )
    rec = {
        "dataset": ds, "task": tid,
        "train_solved": res.solved, "closeness": round(res.closeness, 4),
        "steps": res.steps, "seconds": round(time.time() - t0, 2),
        "transform": res.transform, "program": res.program,
        "test_ok1": False, "test_ok2": False, "n_answers": 0,
    }
    if res.solved:
        ok1_all, ok2_all, n_ans = [], [], []
        for tin, tr in zip(test_ins, truths):
            ans = shape_answers(res, tin)
            n_ans.append(len(ans))
            ok1_all.append(bool(ans and ans[0].shape == tr.shape and np.array_equal(ans[0], tr)))
            ok2_all.append(any(g.shape == tr.shape and np.array_equal(g, tr) for g in ans[:2]))
        rec["test_ok1"] = all(ok1_all)
        rec["test_ok2"] = all(ok2_all)
        rec["n_answers"] = n_ans[0] if n_ans else 0
    return rec


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rounds", type=int, default=2, help="Expert-iteration rounds on ARC training")
    parser.add_argument("--search", choices=("beam", "progressive", "two_phase", "mcts"), default="beam",
                        help="Search algorithm used for harvesting and evaluation")
    parser.add_argument("--steps", type=int, default=None, help="Step budget per task (optional when --seconds is set)")
    parser.add_argument("--seconds", type=float, default=None, help="Optional CPU seconds budget per task")
    parser.add_argument("--max-steps", type=int, default=4, help="Maximum program length")
    parser.add_argument("--no-regions", action="store_true", help="Disable background region filling")
    parser.add_argument("--no-copies", action="store_true", help="Disable object copying steps")
    parser.add_argument("--no-reuse", action="store_true", help="Disable transform memoization")
    parser.add_argument("--workers", type=int, default=max(1, min(os.cpu_count() or 4, 8)))
    parser.add_argument("--puct-c", type=float, default=0.8)
    parser.add_argument("--value-weight", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=1.2)
    parser.add_argument("--floor", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--include-diff-shape", action="store_true",
                        help="include shape-changing tasks via rl.shape_programs pre-transforms")
    parser.add_argument("--include-arc2-train", action="store_true",
                        help="add ARC-2 training tasks strictly disjoint from ARC-1 train/eval and ARC-2 eval")
    parser.add_argument("--spatial", action="store_true",
                        help="enable 2D-CNN spatial encoder over structural diff maps")
    parser.add_argument("--out", default=str(REPO_ROOT / "data" / "experiments" / "program_prior.pt"))
    parser.add_argument("--eval-only", action="store_true", help="skip training and evaluate --out on eval splits")
    parser.add_argument("--eval-out", default=None, help="Optional JSON path for ARC-1 & ARC-2 evaluation records")
    args = parser.parse_args()
    if args.steps is None and args.seconds is None:
        args.steps = 1500

    env_opts = {
        "max_steps": args.max_steps,
        "regions": not args.no_regions,
        "copies": not args.no_copies,
        "reuse": not args.no_reuse,
    }
    out_path = Path(args.out)
    prior_path: Optional[str] = str(out_path) if args.eval_only else None

    if not args.eval_only:
        train_tasks = all_split_tasks("training", "ARC") if args.include_diff_shape else same_shape_tasks("training", "ARC")
        if args.include_arc2_train:
            extra = clean_arc2_training_tasks()
            if not args.include_diff_shape:
                extra = [
                    item for item in extra
                    if all(np.shape(p["input"]) == np.shape(p["output"]) for p in item[1]["train"])
                ]
            train_tasks = train_tasks + extra
        print(f"Training tasks: {len(train_tasks)} (diff_shape={args.include_diff_shape}, "
              f"arc2_train={args.include_arc2_train}, spatial={args.spatial}) | "
              f"search={args.search} | workers={args.workers} | steps={args.steps} | seconds={args.seconds} | opts={env_opts}", flush=True)

        # Fixed 85/15 task-level split inside training for early stopping
        val_tasks = set(tid for i, (tid, _, _) in enumerate(train_tasks) if i % 7 == 0)

        all_xs, all_ys, all_ws, all_vs, all_ss, all_val = [], [], [], [], [], []
        history = []

        for r in range(args.rounds):
            t0 = time.time()
            work = [(tid, ch, sol, args.search, args.steps, args.seconds, r, args.puct_c, args.value_weight,
                     args.temperature, args.floor, env_opts, args.spatial)
                    for tid, ch, sol in train_tasks]
            tr_solved = ok1 = ok2 = 0
            closes = []
            with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(prior_path,)) as pool:
                futs = [pool.submit(_harvest_one, item) for item in work]
                for i, fut in enumerate(as_completed(futs), 1):
                    res = fut.result()
                    tr_solved += res["train_solved"]
                    ok1 += res["test_ok1"]
                    ok2 += res["test_ok2"]
                    closes.append(res["closeness"])
                    all_xs.append(res["xs"])
                    all_ys.append(res["ys"])
                    all_ws.append(res["ws"])
                    all_vs.append(res["vs"])
                    if args.spatial:
                        all_ss.append(res["ss"])
                    is_val = res["task"] in val_tasks
                    all_val.append(np.full(len(res["xs"]), is_val, dtype=bool))
                    if i % 80 == 0 or i == len(work):
                        print(f"  [round {r}] {i}/{len(work)} ({time.time()-t0:.1f}s) "
                              f"train_solved={tr_solved} @1={ok1} @2={ok2} mean_close={np.mean(closes):.3f}", flush=True)

            x = np.concatenate(all_xs)
            y = np.concatenate(all_ys)
            w = np.concatenate(all_ws)
            v = np.concatenate(all_vs)
            s = np.concatenate(all_ss) if args.spatial else None
            vmask = np.concatenate(all_val)
            net, metrics = train_prior(x, y, w, v, spatial=s, val_mask=vmask, epochs=args.epochs, seed=r)
            info = {
                "round": r, "samples": int(len(x)), "train_solved": tr_solved,
                "test_ok1": ok1, "test_ok2": ok2, "mean_close": round(float(np.mean(closes)), 4),
                "metrics": metrics, "seconds": round(time.time() - t0, 1),
            }
            history.append(info)
            save_prior(net, out_path, metadata={"history": history})
            prior_path = str(out_path)
            print(f"=== Round {r} done: samples={len(x)}, train_solved={tr_solved} (@1={ok1}, @2={ok2}), "
                  f"mean_close={np.mean(closes):.3f}, net={metrics} ===", flush=True)

    if args.eval_out:
        print("\n=== Evaluating trained ProgramPriorNet on held-out ARC-1 & ARC-2 evaluation ===", flush=True)
        eval_work = []
        for ds in ("ARC", "ARC2"):
            eval_list = all_split_tasks("evaluation", ds) if args.include_diff_shape else same_shape_tasks("evaluation", ds)
            for tid, ch, sol in eval_list:
                eval_work.append((ds, tid, ch, sol, args.search, args.steps, args.seconds, 0, args.puct_c,
                                  args.value_weight, args.temperature, args.floor, env_opts))
        t_ev = time.time()
        eval_records = []
        with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(prior_path,)) as pool:
            futs = [pool.submit(_eval_one, item) for item in eval_work]
            for i, fut in enumerate(as_completed(futs), 1):
                eval_records.append(fut.result())
                if i % 50 == 0 or i == len(eval_work):
                    print(f"  [eval] {i}/{len(eval_work)} ({time.time()-t_ev:.1f}s)", flush=True)
        Path(args.eval_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.eval_out).write_text(json.dumps(eval_records, indent=1), encoding="utf-8")
        for ds in ("ARC", "ARC2"):
            sub = [r for r in eval_records if r["dataset"] == ds]
            tr = sum(r["train_solved"] for r in sub)
            o1 = sum(r["test_ok1"] for r in sub)
            o2 = sum(r["test_ok2"] for r in sub)
            mc = np.mean([r["closeness"] for r in sub])
            print(f"  {ds:4s} eval (N={len(sub)}): train_solved={tr}, @1={o1}, @2={o2}, mean_close={mc:.3f}", flush=True)


if __name__ == "__main__":
    main()
