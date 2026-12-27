#!/usr/bin/env python3
"""Is it time or vocabulary that the program search runs out of?

rl/program_search.py:beam_search closes few tasks it was not first tried on. Two reasons would look the same from
there: the program can be said and the search did not get to it, or it cannot be said in the actions ProgramEnv has.
This gives the same tasks a short and a long CPU budget. If the long one closes clearly more, time was short. If it
hardly does, more time of this kind does not help - which points at the vocabulary and does not prove it: a beam
keeps the closest positions and can throw away the way to the answer however long it runs.

Protocol, fixed before the run:

- Tasks: data/experiments/program_search_40.txt, drawn with random.Random(5) from the ARC-1 training tasks whose
  grids keep their shape, hold at most 200 cells and are not among the 31 the vocabulary was first checked on.
  Every one of them is run, whatever came out of it before.
- Search: beam_search as it stands (width 12, programs of up to 4 steps, no memory), one seed.
- The search sees the training pairs and the test inputs, whose colours a step may repaint. The test answers are read
  in `held_out`, once the search is over, and only for a task whose training pairs it closed.
- CPU seconds of the process that searches; one process a run. The planned total has to fit --max-cpu-minutes.

Result, seed 0, 27.5 CPU minutes (data/experiments/runs/program_search_budget.jsonl): nine times the time closed
nothing more.

                                       5 s      45 s
    training pairs closed             1 of 40   1 of 40
    test right after that             1         1
    error left, mean / median         0.601 / 0.615   0.463 / 0.449
    tasks with some pair closed       10        16
    steps, mean                       20398     109068

The error did fall, on 30 tasks and by more than 0.1 on 18, but as programs grew longer (four steps on 14 tasks against
2) without coming to close the pairs. On 13 tasks the beam went through all four levels and had nothing left to try;
on 18 it was still at its second. So time alone is not what is missing at this scale, and the vocabulary is the likelier
lack. It is not shown that these tasks cannot be said: the beam keeps 12 positions a level, judged by closeness alone.

Each run is a line of the output, written as it ends; a rerun does what is missing.

    python scripts/program_search_budget.py --out runs.jsonl
    python scripts/program_search_budget.py --out runs.jsonl --report
"""
import argparse
import contextlib
import io
import json
import multiprocessing
import sys
import time
import zlib
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from rl import program_search  # noqa: E402 - after the path is set
from rl.program_env import ProgramEnv  # noqa: E402

DATA = REPO_ROOT / "data" / "datasets" / "ARC"
TASKS = REPO_ROOT / "data" / "experiments" / "program_search_40.txt"
MAX_STEPS = 4


class Watched(program_search._Search):
    """The search's own bookkeeping, and a log of when it got where. It
    changes nothing the search decides."""

    def __init__(self, *args):
        super().__init__(*args)
        self.entered = {}
        self.improved = []
        Watched.last = self

    def try_step(self, path, position, action):
        self.entered.setdefault(len(path) + 1, (round(self.found.seconds, 3), self.found.steps))
        before = self.found.closeness
        after = super().try_step(path, position, action)
        if self.found.closeness > before:
            self.improved.append((round(self.found.seconds, 3), self.found.steps, len(self.found.path),
                                  round(self.found.closeness, 4)))
        return after


def searched(pairs, test_inputs, seconds, rng, steps=None, **options):
    """One search on the training pairs, and what is worth knowing of it. `options` are ProgramEnv's."""
    env = ProgramEnv(pairs, test_inputs, max_steps=MAX_STEPS, **options)
    plain, program_search._Search = program_search._Search, Watched
    try:
        found = program_search.beam_search(env, steps, rng=rng, seconds=seconds)
    finally:
        program_search._Search = plain
    log = Watched.last
    position = env.apply(*found.path[-1]) if found.path else env.start()
    closeness = env.closeness(position)
    return env, found, {
        "closed": found.solved,
        "error": round(1 - found.closeness, 4),
        "pairs": len(pairs),
        "pairs_closed": sum(value == 1 for value in closeness),
        "wrong_cells": int(sum((scene.grid != target).sum() for scene, target in zip(position, env.targets))),
        "length": len(found.path),
        "program": [list(action) for action in found.program],
        "steps": found.steps,
        "seconds": round(found.seconds, 3),
        # Level of the beam -> (seconds, steps) when its first step was tried.
        "entered": {str(level): when for level, when in log.entered.items()},
        "improved": log.improved,
    }


def held_out(env, found, tests):
    """Whether the first answer is right on every test grid. None if the
    training pairs were not closed: there is no program to ask."""
    if not found.solved:
        return None
    return all(bool(given) and np.array_equal(given[0], answer)
               for given, answer in ((program_search.answers(env, found.path, inp), answer) for inp, answer in tests))


def run(job):
    task, seconds, seed = job
    began = time.process_time()
    challenge = json.loads((DATA / "training_challenges.json").read_text())[task]
    inputs = [np.array(test["input"]) for test in challenge["test"]]
    rng = np.random.default_rng([seed, zlib.crc32(task.encode())])
    with contextlib.redirect_stdout(io.StringIO()):
        env, found, record = searched([(p["input"], p["output"]) for p in challenge["train"]], inputs, seconds, rng)
        answers = json.loads((DATA / "training_solutions.json").read_text())[task]
        record["held_out"] = held_out(env, found, list(zip(inputs, answers)))
    return {"task": task, "budget": seconds, "seed": seed, **record,
            "cpu": round(time.process_time() - began, 2)}


def report(records):
    for budget in sorted({r["budget"] for r in records}):
        runs = [r for r in records if r["budget"] == budget]
        closed = [r for r in runs if r["closed"]]
        errors = [r["error"] for r in runs]
        print(f"{budget:g} s: {len(runs)} tasks, training pairs closed {len(closed)} ({len(closed) / len(runs):.1%}), "
              f"test right {sum(r['held_out'] for r in closed)}; error mean {np.mean(errors):.3f} "
              f"median {np.median(errors):.3f}; some pair closed {sum(r['pairs_closed'] > 0 for r in runs)}; "
              f"steps mean {np.mean([r['steps'] for r in runs]):.0f}")
        print("   length of the best program", {n: sum(r["length"] == n for r in runs) for n in range(MAX_STEPS + 1)},
              " deepest level tried", {n: sum(len(r["entered"]) == n for r in runs) for n in range(1, MAX_STEPS + 1)},
              " nothing left to try", sum(not r["closed"] and r["seconds"] < budget for r in runs))
    budgets = sorted({r["budget"] for r in records})
    if len(budgets) > 1:
        by = {(r["task"], r["budget"]): r for r in records}
        both = [(by[t, budgets[0]], by[t, budgets[-1]]) for t in sorted({r["task"] for r in records})
                if (t, budgets[0]) in by and (t, budgets[-1]) in by]
        gains = [short["error"] - long["error"] for short, long in both]
        print(f"{len(both)} tasks at both: error fell on {sum(g > 1e-9 for g in gains)}, "
              f"by more than 0.1 on {sum(g > 0.1 for g in gains)}, rose on {sum(g < -1e-9 for g in gains)}; "
              f"mean fall {np.mean(gains):.3f}")
        print("newly closed", [long["task"] for short, long in both if long["closed"] and not short["closed"]])
    print(f"CPU used {sum(r['cpu'] for r in records) / 60:.1f} min")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, default=TASKS)
    parser.add_argument("--seconds", type=float, nargs="+", default=[5, 45])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max-cpu-minutes", type=float, default=35)
    parser.add_argument("--report", action="store_true", help="only sum up what is in --out")
    args = parser.parse_args()

    records = [json.loads(line) for line in args.out.read_text().splitlines()] if args.out.exists() else []
    if not args.report:
        tasks = args.tasks.read_text().split()
        done = {(r["task"], r["budget"], r["seed"]) for r in records}
        planned = len(tasks) * sum(args.seconds) / 60
        if planned > args.max_cpu_minutes:
            parser.error(f"{planned:.1f} CPU minutes planned, {args.max_cpu_minutes:g} allowed")
        # Every task at the short budget before any at the long one.
        jobs = [job for seconds in sorted(args.seconds) for task in tasks
                if (job := (task, seconds, args.seed)) not in done]
        with multiprocessing.Pool(args.workers, maxtasksperchild=1) as pool, args.out.open("a") as out:
            for record in pool.imap(run, jobs, chunksize=1):
                records.append(record)
                out.write(json.dumps(record) + "\n")
                out.flush()
    report(records)


if __name__ == "__main__":
    main()
