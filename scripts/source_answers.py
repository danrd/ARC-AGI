#!/usr/bin/env python3
"""The grid each source gives for each evaluation task, and what choosing among them gives (orchestration.source_selection).

The sources' saved runs hold only whether an answer was right, so the answers are made again: the symbolic modules that
were kept by scripts/symbolic_coverage.py (checked_solve), the cell rules behind a transformation where
scripts/transform_probe.py found one, and the language model's saved replies. They are written to a file once, then
the strategies are scored on it.

    python scripts/source_answers.py --workers 4                       # make the answers, score the strategies
    python scripts/source_answers.py --answers data/experiments/source_answers_eval.json --score-only
"""
import argparse
import glob
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from data.datasets.splits import DATASETS, load_split  # noqa: E402 - after the path is set
from orchestration import source_selection as sel  # noqa: E402 - after the path is set

RUNS = REPO_ROOT / "data/experiments/runs/kaggle"
DATA = REPO_ROOT / "data/datasets/ARC"
MODULES = ("mixer", "upscale_or_covering", "color_restore")
SPLIT = "evaluation"


def module_answer(task_id, instance_of, split=SPLIT, dataset="ARC"):
    """The grid of the first symbolic module kept for the task, made again."""
    from scripts.symbolic_coverage import load_task, solvers_for
    from symbolic.symbolic_module import checked_solve

    task = load_task(split, task_id, dataset)
    solvers = solvers_for(task)
    for name in MODULES:
        if name in instance_of:
            result = checked_solve(solvers[name][instance_of[name]], task)
            if result.success:
                return task_id, np.asarray(result.grid).tolist()
    return task_id, None


#: Memory a rule search may take before it is given up as a MemoryError, not left to the kernel to kill (a worker that
#: is killed takes the whole pool with it; one task whose search is too big for this machine has no answer here).
MEMORY_LIMIT = 4 * 2 ** 30


def rule_answer(task_id, split=SPLIT, dataset="ARC"):
    """The first answer and the length of the cheapest rule behind a transformation (as scripts/transform_probe.py);
    None for a task whose search did not fit in memory."""
    try:
        import resource
    except ImportError:
        resource = None
    if resource is not None:
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT, MEMORY_LIMIT))
    try:
        return _rule_answer(task_id, split, dataset)
    except MemoryError:
        return task_id, None


def _rule_answer(task_id, split=SPLIT, dataset="ARC"):
    from symbolic import rule_search, transformed_rules

    rule_search.RELATIONAL = True
    challenges, _ = load_split(split, dataset)
    challenge = challenges[task_id]
    found = transformed_rules.checked_candidates(
        challenge["train"], np.asarray(challenge["test"][0]["input"]),
        ("core", "rich", "rich_ext"), seconds=15.0, extended=True, compose_d4=True,
    )
    guesses = transformed_rules.attempts(found) if found else []
    return task_id, (guesses[0].tolist(), found[0].cost) if guesses else None


def controlled_llm_answers(paths, verified_only: bool = True, dataset: str = "ARC", split: str = SPLIT):
    """Load test predictions from `controlled_llm_eval.py` JSONL logs (`pred` field).

    Prefers `train_check_passed` rows (in arm order); for legacy verified code rows
    written before `pred` was logged, deterministically replays the saved `transform`
    function on train+test. When `verified_only=False`, falls back to the highest-accuracy
    parsed grid (`invariants_ok` tie-break).
    """
    by_task = {}
    legacy_ch = None
    for path in paths:
        if not Path(path).exists():
            continue
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "task" not in row:
                continue
            if row.get("pred") is None and row.get("train_check_passed"):
                from orchestration.controlled_llm import execute_transform_code, extract_python_code

                if legacy_ch is None:
                    legacy_ch, _ = load_split(split, dataset)
                tid = row["task"]
                if tid in legacy_ch:
                    pairs = [(np.asarray(p["input"], int), np.asarray(p["output"], int)) for p in legacy_ch[tid]["train"]]
                    tin = np.asarray(legacy_ch[tid]["test"][0]["input"], int)
                    for hyp in (row.get("revised_hypothesis"), row.get("hypothesis")):
                        code = extract_python_code(hyp or "")
                        if code:
                            ex = execute_transform_code(code, pairs, tin)
                            if ex.ok and ex.all_exact and ex.test_grid is not None:
                                row["pred"] = ex.test_grid.tolist()
                                break
            if row.get("pred") is not None:
                by_task.setdefault(row["task"], []).append(row)
    out = {}
    for task_id, rows in by_task.items():
        verified = [r for r in rows if r.get("train_check_passed")]
        if verified:
            out[task_id] = verified[0]["pred"]
        elif not verified_only:
            ranked = sorted(
                rows,
                key=lambda r: (
                    bool(r.get("invariants_ok")),
                    float(r.get("train_check_accuracy") or 0.0),
                    r.get("arm") == "residual_code",
                ),
                reverse=True,
            )
            out[task_id] = ranked[0]["pred"]
    return out


def llm_answers():
    from orchestration.llm_only import read_grid
    from orchestration.rule_report import LLM_RUN

    out = {}
    for line in Path(LLM_RUN).read_text().splitlines():
        row = json.loads(line) if line.strip() else None
        if row and row["split"] == SPLIT:
            grid = read_grid(row.get("reply") or "")
            if grid is not None:
                out[row["task"]] = np.asarray(grid).tolist()
    return out


DEFAULT_PRIOR = REPO_ROOT / "data/experiments/program_prior.pt"
_PROGRAM_PRIOR = None


def _init_program_worker(prior_path):
    global _PROGRAM_PRIOR
    import torch

    from rl.program_policy import load_prior

    torch.set_num_threads(1)
    _PROGRAM_PRIOR = load_prior(Path(prior_path)) if prior_path and Path(prior_path).exists() else None


def _program_one(args):
    task_id, challenge, seconds, seed, search_kind = args
    from rl.program_search import is_general_program
    from rl.shape_programs import search_shape_program, shape_answers

    pairs = [(p["input"], p["output"]) for p in challenge["train"]]
    test_ins = [np.asarray(t["input"]) for t in challenge["test"]]
    if _PROGRAM_PRIOR is None:
        from rl.zero_shot_prior import task_diff_prior

        prior_fn = task_diff_prior
    else:
        prior_fn = lambda e, p: _PROGRAM_PRIOR.predict(e, p, temperature=1.2, floor=0.05)  # noqa: E731
    found = search_shape_program(
        pairs, test_inputs=test_ins, seconds=seconds, max_steps=4, search_kind=search_kind,
        rng=np.random.default_rng(seed), prior_fn=prior_fn, regions=True, copies=True, reuse=True,
    )
    if not found.solved:
        return task_id, None
    if found.env is not None and found.found is not None and found.found.path:
        general_ok, _ = is_general_program(
            found.env, found.found.path,
            transform=found.transform, post_transform=found.post_transform,
        )
        if not general_ok:
            return task_id, None
    guesses = shape_answers(found, test_ins[0])
    return task_id, guesses[0].tolist() if guesses else None


def program_answers(workers, split=SPLIT, dataset="ARC", seconds=15.0, prior_path=DEFAULT_PRIOR, search_kind="beam"):
    """First-choice test grid from ProgramEnv + shape pre-transforms + ProgramPriorNet."""
    challenges, _ = load_split(split, dataset)
    work = [(tid, ch, seconds, 0, search_kind) for tid, ch in challenges.items()]
    out = {}
    with ProcessPoolExecutor(workers, initializer=_init_program_worker, initargs=(str(prior_path),)) as pool:
        for task_id, grid in pool.map(_program_one, work):
            if grid is not None:
                out[task_id] = grid
    return out


TRANSFORM_RUNS = "transform_b_transform_b_*.json"


def make_answers(workers, transform_glob=TRANSFORM_RUNS, split=SPLIT, dataset="ARC", symcov_glob="symcov_a_*.jsonl",
                 program_seconds=15.0, program_search="beam", llm_jsonl=None):
    from functools import partial

    from orchestration.llm_only import read_grid
    from scripts.rl_compare import read_lines

    kept, found = {}, []
    for path in glob.glob(str(RUNS / symcov_glob)):
        for record in read_lines(path):
            if record["split"] == split and record.get("dataset", "ARC") == dataset:
                kept[record["task"]] = {n: f["instance"] for n, f in record["solvers"].items()
                                        if n in MODULES and f["kept"]}
    for path in glob.glob(str(RUNS / transform_glob)):
        blob = json.loads(Path(path).read_text())
        if blob.get("dataset", "ARC") == dataset and split in blob.get("splits", {}):
            found += [r["task"] for r in blob["splits"][split]["records"] if r["rule"]]
    llm = {}
    if llm_jsonl and Path(llm_jsonl).exists():
        for line in Path(llm_jsonl).read_text().splitlines():
            row = json.loads(line) if line.strip() else None
            if row:
                grid = read_grid(row.get("reply") or "")
                if grid is not None:
                    llm[row["task"]] = np.asarray(grid).tolist()
    elif dataset == "ARC":
        llm = llm_answers()
    answers = {
        "modules": {},
        "program": program_answers(workers, split=split, dataset=dataset, seconds=program_seconds,
                                   search_kind=program_search),
        "rules": {},
        "llm": llm,
    }
    with ProcessPoolExecutor(workers) as pool:
        for task, grid in pool.map(partial(module_answer, split=split, dataset=dataset),
                                   [t for t, k in kept.items() if k], [k for k in kept.values() if k]):
            if grid is not None:
                answers["modules"][task] = grid
        for task, got in pool.map(partial(rule_answer, split=split, dataset=dataset), found):
            if got is not None:
                answers["rules"][task] = got
    return answers


def per_task(answers):
    out = {}
    for source in sel.ORDER:
        for task, value in answers.get(source, {}).items():
            grid, cost = (value if source == "rules" else (value, None))
            out.setdefault(task, {})[source] = (np.asarray(grid), cost)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="ARC", choices=tuple(DATASETS))
    parser.add_argument("--split", default=SPLIT, choices=("training", "evaluation"))
    parser.add_argument("--answers", default=str(REPO_ROOT / "data/experiments/source_answers_eval.json"))
    parser.add_argument("--transform-glob", default=TRANSFORM_RUNS)
    parser.add_argument("--symcov-glob", default="symcov_a_*.jsonl")
    parser.add_argument("--add-program", action="store_true",
                        help="recompute only the RL `program` source and merge into --answers")
    parser.add_argument("--program-seconds", type=float, default=15.0)
    parser.add_argument("--program-search", choices=("beam", "progressive", "two_phase"), default="two_phase")
    parser.add_argument("--llm-jsonl", default=None, help="optional llm_hosted/llm_only JSONL for the `llm` source")
    parser.add_argument("--add-controlled-llm", nargs="+", default=None,
                        help="replace only the `llm` source in --answers from controlled_llm_eval JSONL file(s)")
    parser.add_argument("--include-unverified", action="store_true",
                        help="with --add-controlled-llm, include parsed grids that did not pass train_check")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.add_program:
        answers = json.loads(Path(args.answers).read_text()) if Path(args.answers).exists() else {}
        answers["program"] = program_answers(args.workers, split=args.split, dataset=args.dataset,
                                             seconds=args.program_seconds, search_kind=args.program_search)
        Path(args.answers).write_text(json.dumps(answers) + "\n")
    elif args.add_controlled_llm:
        answers = json.loads(Path(args.answers).read_text()) if Path(args.answers).exists() else {}
        answers["llm"] = controlled_llm_answers(
            args.add_controlled_llm, verified_only=not args.include_unverified,
            dataset=args.dataset, split=args.split,
        )
        Path(args.answers).write_text(json.dumps(answers) + "\n")
    elif not args.score_only:
        Path(args.answers).write_text(json.dumps(make_answers(args.workers, args.transform_glob, args.split,
                                                              args.dataset, args.symcov_glob, args.program_seconds,
                                                              args.program_search, args.llm_jsonl)) + "\n")
    answers = json.loads(Path(args.answers).read_text())
    _, raw_solutions = load_split(args.split, args.dataset)
    solutions = {t: np.asarray(s[0]) for t, s in raw_solutions.items()}
    tasks = per_task(answers)
    print({k: len(v) for k, v in answers.items()}, "tasks with any answer:", len(tasks), "of", len(solutions))
    for source in sel.ORDER:
        if source not in answers:
            continue
        ok = sum(sel.same(np.asarray(v[source][0]), solutions[t]) for t, v in tasks.items() if source in v)
        print(f"  {source}: {ok} right of {len(answers[source])} answered")
    for limit in (2, 3, 4, 5, float("inf")):
        for name in sel.STRATEGIES:
            r = sel.score(tasks, solutions, name, limit)
            print(f"rule length <= {limit}: {name:8} right {r['right']:3} of {r['answered']:3} answered  {r['by_source']}")


if __name__ == "__main__":
    main()
