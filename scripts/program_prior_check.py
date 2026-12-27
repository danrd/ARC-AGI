#!/usr/bin/env python3
"""What a learned prior is worth to the beam, at equal CPU time.

ProgramPriorNet was trained for the tree search and brings it level with the beam in a ninth of the steps. The beam
spends most of its time on first steps in a random order, and on many tasks the time ends before they do. Here the
prior only decides that order: beam_search(prior_fn=...) has the same steps, drawn as the prior weighs them.

Protocol, fixed before the run:

- `last`: 48 of the ARC-1 evaluation tasks whose training grids keep their shape and have at most 200 cells, drawn
  with random.Random(7) from the 53 that program_search_new_30.txt and program_search_fresh_36.txt left. The prior was
  trained on ARC-1 training tasks only. Its authors did score three versions of it, and the words it knows, on the
  whole evaluation split, so the list is new to the beam's order and not to the project.
- Three searches, 5 CPU seconds a task, seed 0, programs of up to 4 steps, regions, copies and reuse on in all:
  "beam" as it stands, "beam_prior", and "tree_prior" (mcts_search with puct_c 0.8). The prior at temperature 1.2 and
  floor 0.05, as it was trained with. Nothing is tuned here.
- First: tasks with every training pair closed, gained and lost. Then: the test right after that; the error left; the
  steps and seconds to the end.
- 15 CPU minutes for everything, a task's runs side by side.

Result, seed 0, all 144 runs, 11.6 CPU minutes (data/experiments/runs/program_prior_check.jsonl): one task more than
the beam alone, which is no proof of anything, and the tree still behind it.

                              beam   beam_prior   tree_prior
    training pairs closed        3            4            2
    test right after that        3            4            2
    error left, mean         0.532        0.519        0.554
    error lower / higher               9 / 8      13 / 21
    steps, median            14444        12168         2852

The one gained, 45737921, both searches with the prior close. The beam stays the search to use and the order an option.
Other work ran on the machine during the check; the budgets are CPU seconds, which that touches less than the clock.

    python scripts/program_prior_check.py --out runs.jsonl
    python scripts/program_prior_check.py --out runs.jsonl --report
"""
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from data.datasets.splits import load_split  # noqa: E402 - after the path is set
from rl.program_env import ProgramEnv  # noqa: E402 - after the path is set
from rl.program_search import answers, beam_search, mcts_search  # noqa: E402 - after the path is set
from scripts import program_vocabulary_check as check  # noqa: E402 - after the path is set

LISTS = {"last": ("program_search_last_48.txt", "evaluation")}
ARMS = {"beam": {}, "beam_prior": {}, "tree_prior": {}}
OPTIONS = {"regions": True, "copies": True, "reuse": True}
PRIOR = ROOT / "data" / "experiments" / "program_prior.pt"


def search_of(arm, seconds, rng):
    """env -> Found."""
    if arm == "beam":
        return lambda env: beam_search(env, seconds=seconds, rng=rng)
    import torch

    from rl.program_policy import load_prior
    torch.set_num_threads(1)
    net = load_prior(PRIOR)

    def prior_fn(env, position):
        return net.predict(env, position, temperature=1.2, floor=0.05)

    if arm == "beam_prior":
        return lambda env: beam_search(env, seconds=seconds, rng=rng, prior_fn=prior_fn)
    return lambda env: mcts_search(env, seconds=seconds, rng=rng, prior_fn=prior_fn, puct_c=0.8)


def run(job):
    group, task, arm, seed = job
    challenges, solutions = load_split(LISTS[group][1])
    tests = [np.asarray(pair["input"]) for pair in challenges[task]["test"]]
    search = search_of(arm, check.SECONDS, np.random.default_rng([seed, zlib.crc32(task.encode())]))
    began = time.process_time()
    env = ProgramEnv([(p["input"], p["output"]) for p in challenges[task]["train"]], tests, max_steps=4, **OPTIONS)
    found = search(env)
    # The answers are looked at only here, once the search is over.
    right = found.solved and all(
        bool(given := answers(env, found.path, grid)) and np.array_equal(given[0], solution)
        for grid, solution in zip(tests, solutions[task]))
    return {"list": group, "task": task, "arm": arm, "seed": seed, "closed": found.solved, "held_out": bool(right),
            "error": round(1 - found.closeness, 4), "steps": found.steps, "seconds": round(found.seconds, 3),
            "program": [list(action) for action in found.program], "cpu": round(time.process_time() - began, 2)}


def report(records):
    by = {(r["task"], r["arm"]): r for r in records}
    tasks = sorted({t for t, _ in by if all((t, arm) in by for arm in ARMS)})
    print(f"{len(tasks)} tasks run every way, {sum(r['cpu'] for r in records) / 60:.1f} CPU minutes")
    for arm in ARMS:
        runs = [by[t, arm] for t in tasks]
        closed = [r for r in runs if r["closed"]]
        print(f"  {arm:10} closed {len(closed)}, test right {sum(r['held_out'] for r in closed)}; error mean "
              f"{np.mean([r['error'] for r in runs]):.3f} median {np.median([r['error'] for r in runs]):.3f}; steps "
              f"median {np.median([r['steps'] for r in runs]):.0f}; closed: "
              f"{[(r['task'], r['seconds'], r['held_out']) for r in closed]}")
    for arm in list(ARMS)[1:]:
        less = [by[t, "beam"]["error"] - by[t, arm]["error"] for t in tasks]
        print(f"  {arm} against beam: gained {[t for t in tasks if by[t, arm]['closed'] > by[t, 'beam']['closed']]}, "
              f"lost {[t for t in tasks if by[t, arm]['closed'] < by[t, 'beam']['closed']]}; error lower on "
              f"{sum(x > 1e-9 for x in less)}, higher on {sum(x < -1e-9 for x in less)}")


if __name__ == "__main__":
    check.main(run, report, LISTS, ARMS, __doc__)
