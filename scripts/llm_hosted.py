#!/usr/bin/env python3
"""orchestration.llm_only through OpenRouter: the same prompt, tasks and grading, with room to reason and many tasks at
a time, under a spending limit that cannot be passed.

On Kaggle's cards Gemma 4 31B writes about 8 tokens a second, so its runs with reasoning had 6,000-12,000 tokens a
reply, and 130 of the 248 replies ended before a readable grid; 108 of the 118 that held one were right. This asks what
the model solves when the limit is out of the way.

Pilot, fixed before the run: the first 40 tasks of the order llm_only shuffles (seed 0), whose answers without
reasoning are in runs/kaggle/llm_only_gemma31b_0.jsonl; one greedy reply of at most 32,000 tokens; at most $1. Read
first: solved, against the same tasks without reasoning. Then: replies cut off, tokens and dollars a task. ARC-AGI-1
is public and the model may have seen it, so this compares settings and is not a score.

Result (data/experiments/runs/llm_hosted_gemma31b_pilot.jsonl): 17 of 40 solved against 7 without reasoning, 12 gained
and 2 lost. The 12 are solved by no answer in source_answers_eval.json. No reply was cut off; the longest took 25,383
tokens, the median 10,554, and 5 of the 17 would have fit in 6,000, 15 in 12,000. $0.17 for the 40. So the limit did
cost answers, and with it gone the model is wrong more often than cut: 19 grids are wrong, 11 of them in at most a
tenth of their cells, and 4 replies have rows of uneven length. A first run was broken off after 17 records and its
unwritten replies were asked for again, which cost about $0.11 more. The weights differ from Kaggle's Q4 file and came
from six providers.

    python scripts/llm_hosted.py --limit 40 --max-usd 1 --out runs.jsonl
    python scripts/llm_hosted.py --limit 40 --out runs.jsonl --report

Before a request starts, the most it can cost is set aside; none starts that could take the sum past --max-usd. What
the runs already in --out cost counts, and one whose cost never came back counts at its most. The key is
OPENROUTER_API_KEY; behind a proxy that adds it, any value.
"""
import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from data.datasets.splits import DATASETS, load_split  # noqa: E402
from orchestration.llm_only import grade, llm_only_params, shuffled_tasks, task_difficulties  # noqa: E402
from orchestration.run import load_task  # noqa: E402

URL = "https://openrouter.ai/api/v1/chat/completions"
#: Dollars per million tokens no provider may charge more than. OpenRouter holds to it: it sends the request to none.
MOST_IN, MOST_OUT = 0.15, 0.40
#: Beyond this a prompt of an ARC task is an error and not a prompt.
LONGEST_PROMPT = 30000
BASE = ROOT / "data" / "experiments" / "runs" / "kaggle" / "llm_only_gemma31b_0.jsonl"


class Budget:
    def __init__(self, limit: float, spent: float = 0.0):
        self.limit, self.spent, self.held = limit, spent, 0.0
        self._lock = threading.Lock()

    def hold(self, most: float) -> bool:
        with self._lock:
            if self.spent + self.held + most > self.limit:
                return False
            self.held += most
            return True

    def settle(self, most: float, cost: float):
        with self._lock:
            self.held -= most
            self.spent += cost


def prompts(tasks, max_tokens):
    """{task: prompt}, built as llm_only builds it."""
    from subsymbolic.prompt_builder import ApproxTokenizer, PromptBuilder, PromptingConfig
    from subsymbolic.registry import FILTER_REGISTRY, RESOLVER_REGISTRY
    params = llm_only_params("a:b", max_tokens=max_tokens)
    config = PromptingConfig(**{**params["prompt"], "token_limit": LONGEST_PROMPT})
    builder = PromptBuilder(config, ApproxTokenizer(), resolver_registry=RESOLVER_REGISTRY,
                            filter_registry=FILTER_REGISTRY)
    return {name: builder.build(task, context={"grid_repr_type": "concise",
                                               "test_input_grid": task.test_subtask.train_inp})
            for name, task in tasks.items()}


def ask(prompt, model, max_tokens, post=requests.post):
    """The reply, streamed so that a long one keeps its connection: its text, reasoning, usage and how it ended."""
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "reasoning": {"enabled": True}, "stream": True, "usage": {"include": True},
            "provider": {"max_price": {"prompt": MOST_IN, "completion": MOST_OUT}, "require_parameters": True}}
    text, reasoning, end = [], [], {"finish": None, "provider": None, "usage": None, "error": None}
    try:
        with post(URL, json=body, stream=True, timeout=(30, 300),
                  headers={"Authorization": f"Bearer {os.environ.get('OPENROUTER_API_KEY', 'proxy')}"}) as reply:
            if reply.status_code != 200:
                # Refused before anything was written, so nothing was charged.
                return "", "", {**end, "error": f"HTTP {reply.status_code}: {reply.text[:300]}", "refused": True}
            for line in reply.iter_lines():
                if not line.startswith(b"data: ") or line == b"data: [DONE]":
                    continue
                chunk = json.loads(line[6:])
                end["provider"] = chunk.get("provider") or end["provider"]
                end["usage"] = chunk.get("usage") or end["usage"]
                if chunk.get("error"):
                    end["error"] = str(chunk["error"])[:300]
                for choice in chunk.get("choices") or []:
                    text.append(choice["delta"].get("content") or "")
                    reasoning.append(choice["delta"].get("reasoning") or "")
                    end["finish"] = choice.get("finish_reason") or end["finish"]
    except (requests.RequestException, ValueError) as error:
        end["error"] = f"{type(error).__name__}: {error}"[:300]
    return "".join(text), "".join(reasoning), end


def solve(name, task, prompt, model, max_tokens, budget, difficulty=None, post=requests.post, tries=3):
    """The record of one task, None if the money left does not cover it."""
    most = (len(prompt) * MOST_IN + max_tokens * MOST_OUT) / 1e6  # a token is at least one character
    began, paid = time.time(), 0.0
    for attempt in range(tries):
        if not budget.hold(most):
            return None
        text, reasoning, end = ask(prompt, model, max_tokens, post)
        usage = end["usage"] or {}
        cost = 0.0 if end.get("refused") else usage.get("cost", most)
        budget.settle(most, cost)
        paid += cost
        if not end.get("refused"):
            break
        time.sleep(5 * (attempt + 1))
    return {"task": name, "difficulty": difficulty, **grade(task, text), "seconds": round(time.time() - began, 1),
            "finish": end["finish"], "error": end["error"], "provider": end["provider"], "model": model,
            "max_tokens": max_tokens, "prompt_tokens": usage.get("prompt_tokens"),
            "reply_tokens": usage.get("completion_tokens"), "usd": round(paid, 6), "reply": text, "reasoning": reasoning}


def report(records, tasks, dataset="ARC"):
    base = ({r["task"]: r for r in map(json.loads, BASE.read_text().splitlines())}
            if dataset == "ARC" and BASE.exists() else {})
    runs = [r for r in records if r["task"] in tasks]
    if not runs:
        return print("no runs")
    both = [r for r in runs if r["task"] in base]
    tokens = sorted(r["reply_tokens"] or 0 for r in runs)
    print(f"{len(runs)} of {len(tasks)} tasks: solved {sum(r['solved'] for r in runs)}, holds a grid "
          f"{sum(r['parsed'] for r in runs)}, cut at the limit {sum(r['finish'] == 'length' for r in runs)}, "
          f"errors {sum(bool(r['error']) for r in runs)}")
    if both:
        print(f"the same {len(both)} tasks without reasoning: solved {sum(base[r['task']]['solved'] for r in both)}; gained "
              f"{[r['task'] for r in both if r['solved'] and not base[r['task']]['solved']]}, lost "
              f"{[r['task'] for r in both if base[r['task']]['solved'] and not r['solved']]}")
    print(f"tokens a reply: median {tokens[len(tokens) // 2]}, most {tokens[-1]}; ${sum(r['usd'] for r in runs):.3f}; "
          f"providers {sorted({str(r['provider']) for r in runs})}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="ARC", choices=tuple(DATASETS))
    parser.add_argument("--split", default="evaluation", choices=("training", "evaluation"))
    parser.add_argument("--model", default="google/gemma-4-31b-it")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--max-tokens", type=int, default=32000)
    parser.add_argument("--max-usd", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skip-answers", type=Path, default=None,
                        help="optional source_answers JSON: skip tasks already answered by modules/program/rules")
    parser.add_argument("--merge-into", type=Path, default=None,
                        help="optional source_answers JSON: merge parsed LLM grids into its 'llm' dict after run")
    parser.add_argument("--report", action="store_true", help="only sum up what is in --out")
    args = parser.parse_args()
    if args.dataset == "ARC" and args.split == "evaluation":
        difficulties = task_difficulties()
        names = shuffled_tasks(difficulties)[:args.limit or None]
    else:
        challenges, _ = load_split(args.split, args.dataset)
        difficulties = {name: None for name in challenges}
        names = list(challenges)[:args.limit or None]
    if args.skip_answers and args.skip_answers.exists():
        existing = json.loads(args.skip_answers.read_text())
        covered = set(existing.get("modules", {})) | set(existing.get("program", {})) | set(existing.get("rules", {}))
        names = [name for name in names if name not in covered]
    records = [json.loads(line) for line in args.out.read_text().splitlines()] if args.out.exists() else []
    if not args.report:
        done = {r["task"] for r in records}
        tasks = {name: load_task(args.split, name, args.dataset) for name in names if name not in done}
        texts = prompts(tasks, args.max_tokens)
        budget = Budget(args.max_usd, sum(r["usd"] for r in records))
        with ThreadPoolExecutor(args.workers) as pool, args.out.open("a") as out:
            jobs = [pool.submit(solve, name, task, texts[name], args.model, args.max_tokens, budget, difficulties[name])
                    for name, task in tasks.items()]
            for job in as_completed(jobs):
                record = job.result()
                if record is None:
                    continue
                records.append(record)
                out.write(json.dumps(record) + "\n")
                out.flush()
                print(f"{record['task']}: solved={record['solved']} {record['finish']} {record['reply_tokens']} tokens "
                      f"${record['usd']} {record['error'] or ''}", flush=True)
    if args.merge_into:
        from orchestration.llm_only import read_grid

        sa = json.loads(args.merge_into.read_text()) if args.merge_into.exists() else {}
        llm_dict = dict(sa.get("llm", {}))
        for r in records:
            grid = read_grid(r.get("reply") or "")
            if grid is not None:
                llm_dict[r["task"]] = grid.tolist()
        sa["llm"] = llm_dict
        args.merge_into.write_text(json.dumps(sa) + "\n")
    report(records, names, dataset=args.dataset)


if __name__ == "__main__":
    main()
