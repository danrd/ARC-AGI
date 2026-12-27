"""The budget diagnosis of the program search (scripts/program_search_budget.py)."""
from __future__ import annotations

import numpy as np

from rl.program_env import ProgramEnv
from rl.program_search import beam_search
from scripts.program_search_budget import MAX_STEPS, held_out, searched

INPUT = np.array([[0, 0, 0, 0], [0, 1, 1, 0], [0, 0, 0, 3]])
RED = np.where(INPUT == 1, 2, INPUT)


def test_watching_changes_nothing_the_search_does():
    unreachable = [(INPUT, (INPUT + 5) % 10)]
    _, found, record = searched(unreachable, [], None, np.random.default_rng(4), steps=300)
    plain = beam_search(ProgramEnv(unreachable, max_steps=MAX_STEPS), 300, rng=np.random.default_rng(4))
    assert (found.program, found.closeness, found.steps) == (plain.program, plain.closeness, plain.steps)
    assert record["steps"] == 300 and not record["closed"]


def test_a_closed_task_is_graded_on_the_test_and_an_open_one_is_not():
    env, found, record = searched([(INPUT, RED)], [INPUT], None, np.random.default_rng(0), steps=5000)
    assert record["closed"] and record["error"] == record["wrong_cells"] == 0
    assert record["pairs_closed"] == record["pairs"] == 1
    assert record["improved"][-1][3] == 1.0 and record["entered"]["1"][1] == 0
    assert held_out(env, found, [(INPUT, RED)]) is True
    assert held_out(env, found, [(INPUT, INPUT)]) is False
    env, found, _ = searched([(INPUT, RED)], [INPUT], None, np.random.default_rng(0), steps=1)
    assert found.solved or held_out(env, found, [(INPUT, RED)]) is None
