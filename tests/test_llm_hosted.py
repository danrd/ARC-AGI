"""scripts/llm_hosted.py without the network: the spending limit holds and a reply is graded as llm_only grades it."""
import json

import numpy as np

from orchestration.run import load_task
from scripts.llm_hosted import MOST_IN, MOST_OUT, Budget, prompts, solve

TASK = "66e6c45b"


class Reply:
    def __init__(self, chunks, status=200):
        self.chunks, self.status_code, self.text = chunks, status, "refused"

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def iter_lines(self):
        return [b"data: " + json.dumps(chunk).encode() for chunk in self.chunks] + [b"data: [DONE]"]


def grid_text(grid):
    grid = np.asarray(grid)
    rows = "\n".join(f"{i + 1} {' '.join(map(str, row))}" for i, row in enumerate(grid.tolist()))
    return f"{grid.shape[0]},{grid.shape[1]}:\n{rows}"


def poster(text, cost, seen, status=200):
    def post(url, **request):
        seen.append(request["json"])
        chunk = {"provider": "p", "choices": [{"delta": {"content": text, "reasoning": "r"}, "finish_reason": "stop"}]}
        usage = {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 2, "cost": cost}}
        return Reply([chunk, usage] if cost is not None else [chunk], status)
    return post


def test_a_right_grid_is_solved_and_its_cost_is_counted():
    task, seen, budget = load_task("evaluation", TASK), [], Budget(1.0)
    record = solve(TASK, task, "prompt", "m", 1000, budget, post=poster(grid_text(task.test_out), 0.01, seen))
    assert record["solved"] and record["usd"] == 0.01 and record["reasoning"] == "r"
    assert abs(budget.spent - 0.01) < 1e-12 and abs(budget.held) < 1e-12
    assert seen[0]["provider"]["max_price"] == {"prompt": MOST_IN, "completion": MOST_OUT}


def test_no_request_starts_that_could_pass_the_limit():
    task, seen = load_task("evaluation", TASK), []
    assert solve(TASK, task, "prompt", "m", 1000, Budget(1.0, spent=0.9999), post=poster("", 0.01, seen)) is None
    assert not seen


def test_a_reply_without_its_cost_counts_at_its_most_and_a_refusal_at_nothing(monkeypatch):
    monkeypatch.setattr("scripts.llm_hosted.time.sleep", lambda _: None)
    task, budget = load_task("evaluation", TASK), Budget(1.0)
    solve(TASK, task, "", "m", 1000, budget, post=poster("", None, []))
    assert abs(budget.spent - 1000 * MOST_OUT / 1e6) < 1e-12
    seen, budget = [], Budget(1.0)
    record = solve(TASK, task, "", "m", 1000, budget, post=poster("", 0.5, seen, status=429))
    assert len(seen) == 3 and budget.spent == 0 and "429" in record["error"]


def test_the_prompt_holds_every_example():
    task = load_task("evaluation", TASK)
    text = prompts({TASK: task}, 1000)[TASK]
    assert text.count("Example") >= len(task.subtasks) or text.lower().count("example") >= len(task.subtasks)
