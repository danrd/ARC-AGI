#!/usr/bin/env python3
"""What `reuse` is worth to the program search, at equal CPU time.

Three of four first steps of the beam lead nowhere new, and most of its time went on the same transform of the same
objects worked out again for other words and other colours. ProgramEnv(reuse=True) does each once a grid. It changes
no step, no order and no grid, so the search with it is the search without it carried further.

Protocol, fixed before the run:

- Lists of tasks whose training grids keep their shape. `fresh`: 36 of the ARC-1 evaluation tasks of at most 200
  cells, drawn with random.Random(6) from those program_search_new_30.txt left, not looked at - the only list to
  judge by. `diag40` and `first31`, as in program_vocabulary_check.py, are diagnosis: `reuse` was profiled on them.
- beam_search as it stands (width 12, programs of up to 4 steps), the vocabulary as it was (no regions, no copies),
  5 CPU seconds a task, seed 0, "plain" against "reuse" and nothing else.
- First: tasks with every training pair closed, gained and lost. Then: the test right after that, read once the search
  is over; the error left; steps in the same time; when the first step had been tried in every wording; memory.
- Checked on every task: up to where the shorter of the two runs stopped, both improved at the same steps by the same
  amount. A difference is a bug and not a result.
- 15 CPU minutes for everything; the lists go in the order above, a task's two runs side by side.

Result, seed 0, all 214 runs, 13.6 CPU minutes (data/experiments/runs/program_reuse_check.jsonl): twice the steps in
the same time, the same way on every task, and no fresh task gained by it.

                                fresh (36)       diag40 (40)      first31 (31)
                              plain   reuse    plain   reuse    plain   reuse
    training pairs closed        2       2        1       1       27      28
    test right after that        2       2        1       1       27      28
    error left, mean           0.585   0.541    0.597   0.547    0.065   0.027
    error fell / rose on          13 / 0           16 / 0            2 / 0
    first level done on         13      15       27      34       10      11
    steps in the full time      x2.09            x2.06            x1.52
    MB, median (most)         35 (64) 62 (176) 38 (74) 65 (192)  12 (86) 14 (164)

(Steps: a median over the tasks where both ran the full time, from x1.06 to x5.40.) The one gained, 68b16354, is a
single step the plain search had not come to in 5 seconds. A lower error is what more steps of the same search have to
give and says little: nine times the time lowered it as well and closed nothing (program_search_budget.py). On 20 of
the 36 fresh tasks 5 seconds still end with the task open and the first level not done (22 without `reuse`).

Looked at and left out, on diag40: skipping the steps that lead nowhere new before their grids are made could save at
most x1.09 once `reuse` is on, and making the list of steps lazily under 1% of the time it takes to try them.

    python scripts/program_reuse_check.py --out runs.jsonl
    python scripts/program_reuse_check.py --out runs.jsonl --report
"""
import sys
from pathlib import Path

try:
    import resource
except ImportError:
    resource = None

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import program_vocabulary_check as check  # noqa: E402 - after the path is set

LISTS = {"fresh": ("program_search_fresh_36.txt", "evaluation"),
         "diag40": ("program_search_40.txt", "training"),
         "first31": ("program_search_31.txt", "training")}
ARMS = {"plain": {}, "reuse": {"reuse": True}}


def _peak() -> float:
    return 0.0 if resource is None else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def run(job):
    group, task, arm, seed = job
    before = _peak()
    _, record = check.run_task(LISTS[group][1], task, seed, ARMS[arm])
    return {"list": group, "task": task, "arm": arm, "seed": seed, **record, "mb": round(_peak() - before)}


def same_way(one, other) -> bool:
    """Whether two runs are one search stopped at two places."""
    steps = min(one["steps"], other["steps"])
    ways = [[(at, length, value) for _, at, length, value in r["improved"] if at <= steps] for r in (one, other)]
    return ways[0] == ways[1]


def report(records):
    by = {(r["list"], r["task"], r["arm"]): r for r in records}
    for group in LISTS:
        tasks = sorted({t for g, t, _ in by if g == group and all((g, t, arm) in by for arm in ARMS)})
        if not tasks:
            continue
        pairs = [(by[group, t, "plain"], by[group, t, "reuse"]) for t in tasks]
        print(f"\n{group}: {len(tasks)} tasks run both ways; not the same way: "
              f"{[plain['task'] for plain, reuse in pairs if not same_way(plain, reuse)]}")
        for runs in zip(*pairs):
            closed = [r for r in runs if r["closed"]]
            errors = [r["error"] for r in runs]
            whole = [r["entered"]["2"][0] for r in runs if "2" in r["entered"]]
            print(f"  {runs[0]['arm']:5} closed {len(closed)}, test right {sum(r['held_out'] for r in closed)}; "
                  f"error mean {np.mean(errors):.3f} median {np.median(errors):.3f}; "
                  f"some pair closed {sum(r['pairs_closed'] > 0 for r in runs)}; steps median "
                  f"{np.median([r['steps'] for r in runs]):.0f}; first level done on {len(whole)}; nothing left to try "
                  f"{sum(not r['closed'] and r['seconds'] < check.SECONDS for r in runs)}; "
                  f"MB median {np.median([r['mb'] for r in runs]):.0f} most {max(r['mb'] for r in runs)}")
        for title, ours, theirs in (("gained", 1, 0), ("lost", 0, 1)):
            print(f"  {title}:", [(pair[ours]["task"], pair[ours]["held_out"], pair[ours]["program"])
                                  for pair in pairs if pair[ours]["closed"] and not pair[theirs]["closed"]])
        falls = [plain["error"] - reuse["error"] for plain, reuse in pairs]
        print(f"  error fell on {sum(f > 1e-9 for f in falls)}, rose on {sum(f < -1e-9 for f in falls)}, "
              f"mean fall {np.mean(falls):.3f}")
        out_of_time = [reuse["steps"] / plain["steps"] for plain, reuse in pairs
                       if min(plain["seconds"], reuse["seconds"]) >= check.SECONDS]
        first = [plain["entered"]["2"][0] / reuse["entered"]["2"][0] for plain, reuse in pairs
                 if "2" in plain["entered"] and "2" in reuse["entered"]]
        ended = [plain["seconds"] / reuse["seconds"] for plain, reuse in pairs if plain["closed"] and reuse["closed"]]
        for title, ratios in (("steps in the full time", out_of_time), ("speed of the first level", first),
                              ("speed to closing", ended)):
            if ratios:
                print(f"  {title}: x{np.median(ratios):.2f} median, x{min(ratios):.2f} to x{max(ratios):.2f}, "
                      f"on {len(ratios)}")
    print(f"\n{len(records)} runs, CPU used {sum(r['cpu'] for r in records) / 60:.1f} min")


if __name__ == "__main__":
    check.main(run, report, LISTS, ARMS, __doc__)
