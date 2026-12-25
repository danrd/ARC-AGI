#!/usr/bin/env python3
"""How many ARC tasks the shortest cell rule solves (symbolic.rule_search), with ARC's two attempts per test.

Every task whose outputs keep their inputs' shape is searched, on the training pairs alone; a task counts as solved
when each of its test inputs gets its output right in one of two attempts. The report keeps the rule found for each
task, so a solved task can be read and a wrong one seen for what it fitted.

    python scripts/rule_probe.py                         # training and evaluation, every same-shape task
    python scripts/rule_probe.py --split training --tasks 3eda0437 a699fb00
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from data.datasets.splits import DATASETS, load_split  # noqa: E402 - after the path is set
from symbolic import rule_search  # noqa: E402 - after the path is set

DATA = REPO_ROOT / "data" / "datasets" / "ARC"
_DEFAULT_DATA = DATA


def same_shape(challenge, solutions):
    return (all(np.shape(p["input"]) == np.shape(p["output"]) for p in challenge["train"])
            and all(np.shape(t["input"]) == np.shape(s) for t, s in zip(challenge["test"], solutions)))


def probe(task, challenge, solutions, feature_sets, strategy="shortest", threshold_cost=None, relational=False,
          wide=None, keep=None):
    """One task's record: the rule, and for each test input whether the first or the second attempt is right.
    `strategy` is how the two attempts are chosen among the rules that fit (rule_search.attempts), `threshold_cost`
    what a threshold costs over an equality in a rule's length."""
    started = time.time()
    if threshold_cost is not None:
        rule_search.THRESHOLD_COST = threshold_cost
    rule_search.RELATIONAL = relational
    if wide is not None:                                  # the width of the search: terms, supersets, rules kept
        rule_search.WIDE, rule_search.SUPERSET_CAP = wide, wide * 3 // 10
    if keep is not None:
        rule_search.KEEP = keep
    record = {"task": task, "rule": None, "feature_set": None, "first": [], "second": []}
    for feature_set in feature_sets:
        rules = rule_search.search(challenge["train"], feature_set)
        if rules:
            record.update(rule=rules[0].describe(), feature_set=feature_set, cost=rules[0].cost, rules=len(rules))
            for test, solution in zip(challenge["test"], solutions):
                guesses = rule_search.attempts(rules, test["input"], strategy=strategy, train=challenge["train"],
                                               feature_set=feature_set)
                right = [bool(np.array_equal(g, np.asarray(solution))) for g in guesses]
                record["first"].append(bool(right[:1] and right[0]))
                record["second"].append(any(right))
            break
    record["seconds"] = round(time.time() - started, 1)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="ARC", choices=tuple(DATASETS))
    parser.add_argument("--split", nargs="*", default=["training", "evaluation"])
    parser.add_argument("--tasks", nargs="*")
    parser.add_argument("--sets", nargs="*", default=["core", "rich"])
    parser.add_argument("--strategy", default="shortest", choices=rule_search.STRATEGIES,
                        help="how the two attempts are chosen among the rules that fit")
    parser.add_argument("--threshold-cost", type=float, help="what a threshold costs over an equality (default 1.25)")
    parser.add_argument("--relational", action="store_true",
                        help="also conditions that compare two colour features (colour == mirror_both)")
    parser.add_argument("--wide", type=int, help="terms the formulas are built from (default 400; supersets 30%% of it)")
    parser.add_argument("--keep", type=int, help="rules kept at each stage (default 12)")
    parser.add_argument("--shard", type=int, default=0, help="this shard of --shards: every shards-th task")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=300.0, help="seconds a task may take before it counts as unsolved")
    parser.add_argument("--out", default=str(REPO_ROOT / "data" / "experiments" / "rule_probe.json"))
    args = parser.parse_args()
    report = {"dataset": args.dataset, "sets": args.sets, "strategy": args.strategy, "threshold_cost": args.threshold_cost,
              "relational": args.relational, "wide": args.wide, "keep": args.keep,
              "shard": [args.shard, args.shards], "splits": {}}
    for split in args.split:
        if args.dataset == "ARC" and DATA != _DEFAULT_DATA:
            challenges = json.loads((DATA / f"{split}_challenges.json").read_text())
            solutions = json.loads((DATA / f"{split}_solutions.json").read_text())
        else:
            challenges, solutions = load_split(split, args.dataset)
        tasks = [t for t in (args.tasks or challenges) if t in challenges and same_shape(challenges[t], solutions[t])]
        tasks = tasks[args.shard::args.shards]
        records = []
        with ProcessPoolExecutor(args.workers) as pool:
            futures = {t: pool.submit(probe, t, challenges[t], solutions[t], args.sets, args.strategy,
                                                  args.threshold_cost, args.relational, args.wide, args.keep) for t in tasks}
            for task, future in futures.items():
                try:
                    records.append(future.result(timeout=args.timeout))
                except FutureTimeout:
                    records.append({"task": task, "rule": None, "first": [], "second": [], "timed_out": True})
        solved = [r["task"] for r in records if r["second"] and all(r["second"])]
        first = [r["task"] for r in records if r["first"] and all(r["first"])]
        fitted = [r["task"] for r in records if r["rule"]]
        report["splits"][split] = {"tasks": len(challenges), "same_shape": len(tasks), "rule_found": len(fitted),
                                   "solved_first": len(first), "solved_two": len(solved), "solved": solved,
                                   "records": records}
        print(f"{split}: {len(challenges)} tasks, {len(tasks)} same shape, a rule for {len(fitted)}, "
              f"solved {len(first)} at the first attempt and {len(solved)} in two", flush=True)
    Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
