"""The comparison of the program search with and without the newer steps
(scripts/program_vocabulary_check.py)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from scripts import program_vocabulary_check as check

INPUT = [[0, 0, 0, 0, 0], [0, 1, 1, 1, 0], [0, 1, 0, 1, 0], [0, 1, 1, 1, 0], [0, 0, 0, 0, 0]]
FILLED = np.array(INPUT)
FILLED[2, 2] = 3


@pytest.fixture
def made_up(tmp_path, monkeypatch):
    pair = {"input": INPUT, "output": FILLED.tolist()}
    (tmp_path / "evaluation_challenges.json").write_text(json.dumps({"t": {"train": [pair], "test": [{"input": INPUT}]}}))
    (tmp_path / "evaluation_solutions.json").write_text(json.dumps({"t": [FILLED.tolist()]}))
    monkeypatch.setattr(check, "DATA", tmp_path)


def test_both_arms_run_and_are_told_apart(made_up, capsys):
    records = [check.run(("new", "t", arm, 0)) for arm in check.ARMS]
    before, after = records
    assert before["first_steps"]["region"] == before["first_steps"]["copy"] == 0 < after["first_steps"]["region"]
    assert before["first_steps"]["old"] == after["first_steps"]["old"]
    assert all(r["closed"] and r["held_out"] for r in records)
    check.report([json.loads(json.dumps(r)) for r in records])
    assert "1 tasks run both ways" in capsys.readouterr().out


def test_the_lists_are_apart_and_whole():
    names = {group: (check.REPO_ROOT / "data" / "experiments" / file).read_text().split()
             for group, (file, _) in check.LISTS.items()}
    assert {group: len(set(tasks)) for group, tasks in names.items()} == {"new": 30, "diag40": 40, "first31": 31}
    assert len(set().union(*names.values())) == 101
    for group, tasks in names.items():
        challenges = json.loads((check.DATA / f"{check.LISTS[group][1]}_challenges.json").read_text())
        assert all(np.shape(p["input"]) == np.shape(p["output"]) for t in tasks for p in challenges[t]["train"])
