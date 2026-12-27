#!/usr/bin/env python3
"""What filling regions and copying objects add to the program search, at equal CPU time.

The beam search with ProgramEnv as it was ("before") against the same with `regions` and `copies` on ("after").

Protocol, fixed before the run together with what the new steps are and mean (rl/copies.py, REGION_LEVELS in
symbolic/selectors.py), which is not changed after it:

- Three lists of tasks, all of whose training grids keep their shape. `new`: 30 of the ARC-1 evaluation tasks of at
  most 200 cells, drawn with random.Random(5) and not looked at before the run - the only list that says anything of
  tasks nobody has seen. `diag40`: the 40 of program_search_budget.py; that search closed 1 of them is why these steps
  were added, though they were chosen from what the vocabulary lacks and not from the tasks. `first31`: the 31 a
  search like this one was already known to close, so there it can hardly gain and can lose.
- beam_search as it stands (width 12, programs of up to 4 steps), 5 CPU seconds a task, one seed, the same for both.
- First: tasks with every training pair closed, and which were gained and lost. Then: whether the first answer is
  right on the test, read once the search is over; the error left; steps a second; how many of the first steps are new.
- 15 CPU minutes for everything, counted as the runs end; no run is started that could go past it. The lists go in the
  order above and a task's two runs together, so what is cut short is the end of `first31`.

One seed and lists this size show a large effect or none: a task or two either way is what another seed gives.

Result, seed 0, all 202 runs, 13.1 CPU minutes (data/experiments/runs/program_vocabulary_check.jsonl): no task gained
and none lost.

                                 new (30)         diag40 (40)      first31 (31)
                              before   after     before   after    before   after
    training pairs closed        0       0          1       1        27      27
    test right after that        0       0          1       1        27      27
    error left, mean           0.537   0.527      0.597   0.585     0.065   0.079
    error fell / rose on           5 / 6              5 / 2             0 / 2
    steps/s, median             2314    2522       3687    3589      4503    4312

The new steps are 2-3% of the first ones and cost no speed that shows: on the 27 tasks both closed, the time to close is
1.04 of what it was (a median). They are in the best program of 9 tasks of 101 and closed one of those, which the old
steps closed as well. Where the error fell far it was a copy over a marker: 0.86 to 0.14 on 2c737e39 (`new`), 0.96 to
0.68 on 3e980e27, neither closed. So these two are not what the search was lacking to close tasks, at 5 seconds; that
they let programs be said that could not be before is shown only on the made-up tasks of the tests. In half of `new` the
5 seconds ended before the first step had been tried in every wording (a median of 13 thousand of them), so for that
list time is short too. `new` has been looked at now, and is no longer unseen for whatever is chosen next.

    python scripts/program_vocabulary_check.py --out runs.jsonl
    python scripts/program_vocabulary_check.py --out runs.jsonl --report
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
from rl.copies import COPY_NAMES  # noqa: E402 - after the path is set
from scripts.program_search_budget import held_out, searched  # noqa: E402
from symbolic.selectors import REGION_LEVELS  # noqa: E402

DATA = REPO_ROOT / "data" / "datasets" / "ARC"
LISTS = {"new": ("program_search_new_30.txt", "evaluation"),
         "diag40": ("program_search_40.txt", "training"),
         "first31": ("program_search_31.txt", "training")}
ARMS = {"before": {}, "after": {"regions": True, "copies": True}}
SECONDS = 5
#: CPU seconds a run may take beyond its search: reading the task, asking the program for its answers.
MARGIN = 3


def kind(action) -> str:
    """"region", "copy" or "old"."""
    name, level = action[0], action[1]
    return "region" if level in REGION_LEVELS else "copy" if name in COPY_NAMES else "old"


def run_task(split, task, seed, options):
    """One search of SECONDS on a task of this split: the env and the record, graded on the test."""
    began = time.process_time()
    challenge = json.loads((DATA / f"{split}_challenges.json").read_text())[task]
    inputs = [np.array(test["input"]) for test in challenge["test"]]
    rng = np.random.default_rng([seed, zlib.crc32(task.encode())])
    with contextlib.redirect_stdout(io.StringIO()):
        env, found, record = searched([(p["input"], p["output"]) for p in challenge["train"]], inputs, SECONDS, rng,
                                      **options)
        answers = json.loads((DATA / f"{split}_solutions.json").read_text())[task]
        record["held_out"] = held_out(env, found, list(zip(inputs, answers)))
    return env, {**record, "cpu": round(time.process_time() - began, 2)}


def run(job):
    group, task, arm, seed = job
    env, record = run_task(LISTS[group][1], task, seed, ARMS[arm])
    first = [kind(action) for action in env.choices(env.start())]
    return {"list": group, "task": task, "arm": arm, "seed": seed, **record,
            "first_steps": {k: first.count(k) for k in ("old", "region", "copy")}}


def jobs_of(lists, arms, seed):
    """(list, task, arm, seed) for every run, a task's runs side by side."""
    return [(group, task, arm, seed) for group, (name, _) in lists.items()
            for task in (REPO_ROOT / "data" / "experiments" / name).read_text().split() for arm in arms]


def _init_data(data_dir: Path):
    global DATA
    DATA = data_dir


def spend(run, jobs, path, workers, minutes):
    """The records in `path` and those of the jobs it lacks, each written as it ends. No run is started that could
    take the CPU time of them all past `minutes`."""
    records = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    done = {(r["list"], r["task"], r["arm"], r["seed"]) for r in records}
    jobs = [job for job in jobs if job not in done]
    allowed = minutes * 60 - sum(r["cpu"] for r in records)
    running = []
    with multiprocessing.Pool(workers, maxtasksperchild=1, initializer=_init_data, initargs=(DATA,)) as pool, \
            path.open("a") as out:
        while jobs or running:
            while jobs and len(running) < workers and allowed >= (len(running) + 1) * (SECONDS + MARGIN):
                running.append(pool.apply_async(run, (jobs.pop(0),)))
            if not running:
                print(f"stopped at the CPU limit with {len(jobs)} runs to go")
                break
            for result in [r for r in running if r.ready()]:
                running.remove(result)
                record = result.get()
                allowed -= record["cpu"]
                records.append(record)
                out.write(json.dumps(record) + "\n")
                out.flush()
            time.sleep(0.05)
    return records


def report(records):
    by = {(r["list"], r["task"], r["arm"]): r for r in records}
    for group in LISTS:
        tasks = sorted({t for g, t, _ in by if g == group and all((g, t, arm) in by for arm in ARMS)})
        if not tasks:
            continue
        print(f"\n{group}: {len(tasks)} tasks run both ways")
        pairs = [(by[group, t, "before"], by[group, t, "after"]) for t in tasks]
        for runs in zip(*pairs):
            closed = [r for r in runs if r["closed"]]
            errors = [r["error"] for r in runs]
            speed = [r["steps"] / r["seconds"] for r in runs if r["seconds"] > 0]
            kinds = [{kind(step) for step in r["program"]} for r in runs]
            print(f"  {runs[0]['arm']:6} closed {len(closed)}, test right {sum(r['held_out'] for r in closed)}; "
                  f"error mean {np.mean(errors):.3f} median {np.median(errors):.3f}; "
                  f"some pair closed {sum(r['pairs_closed'] > 0 for r in runs)}; steps/s median {np.median(speed):.0f}; "
                  f"nothing left to try {sum(not r['closed'] and r['seconds'] < SECONDS for r in runs)}; "
                  f"best program has a region {sum('region' in k for k in kinds)}, a copy {sum('copy' in k for k in kinds)}")
        for title, ours, theirs in (("gained", 1, 0), ("lost", 0, 1)):
            print(f"  {title}:", [(pair[ours]["task"], pair[ours]["held_out"], pair[ours]["program"])
                                  for pair in pairs if pair[ours]["closed"] and not pair[theirs]["closed"]])
        falls = [before["error"] - after["error"] for before, after in pairs]
        print(f"  error fell on {sum(f > 1e-9 for f in falls)}, rose on {sum(f < -1e-9 for f in falls)}, "
              f"mean fall {np.mean(falls):.3f}")
        first = [after["first_steps"] for _, after in pairs]
        print("  first steps that are new, median share",
              {k: round(float(np.median([f[k] / sum(f.values()) for f in first])), 3) for k in ("region", "copy")},
              "tasks with any", {k: sum(f[k] > 0 for f in first) for k in ("region", "copy")})
    print(f"\n{len(records)} runs, CPU used {sum(r['cpu'] for r in records) / 60:.1f} min")


def main(run=run, report=report, lists=LISTS, arms=ARMS, description=__doc__):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max-cpu-minutes", type=float, default=15)
    parser.add_argument("--report", action="store_true", help="only sum up what is in --out")
    args = parser.parse_args()
    report(spend(run, [] if args.report else jobs_of(lists, arms, args.seed), args.out, args.workers,
                 args.max_cpu_minutes))


if __name__ == "__main__":
    main()
