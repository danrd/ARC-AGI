"""ProgramEnv(reuse=True) remembers what a transform did to a grid
(rl/program_env.py). It may cost less and may change nothing else, so every
test here holds it to the env without it."""
from __future__ import annotations

import json

import numpy as np
import pytest

from rl.action_structure import parse_name
from rl.program_env import PAINTERS, Action, ProgramEnv, pattern_of, position_key
from rl.program_search import answers, beam_search, mcts_search
from scripts import program_reuse_check, program_vocabulary_check


def made_up(seed, shape=(6, 7), colours=(0, 0, 0, 0, 1, 2), outputs=(0, 1, 3)):
    rng = np.random.default_rng(seed)
    return [(rng.choice(colours, size=shape), rng.choice(outputs, size=shape)) for _ in range(2)]


def same(one, other):
    return (one is None) == (other is None) and (one is None or position_key(one) == position_key(other))


def both(pairs, **options):
    return ProgramEnv(pairs, **options), ProgramEnv(pairs, reuse=True, **options)


@pytest.mark.parametrize("pairs, options", [
    (made_up(0), {}),
    (made_up(1), {"regions": True, "copies": True}),
    # Black is painted with and is not the background, red is and is.
    (made_up(2, colours=(2, 2, 2, 2, 1, 0), outputs=(0, 2, 5)), {}),
    # Too few colours left to tell two paints from the grid.
    ([(np.arange(9).repeat(4).reshape(6, 6), np.arange(36).reshape(6, 6) % 3)], {})],
    ids=["black", "new steps", "red", "nine colours"])
def test_every_first_step_leads_where_it_did(pairs, options):
    plain, reuse = both(pairs, **options)
    start, again = plain.start(), reuse.start()
    steps = list(plain.choices(start))
    assert steps == list(reuse.choices(again))
    order = np.random.default_rng(0).permutation(len(steps))[:6000]
    assert not [steps[i] for i in order if not same(plain.apply(start, steps[i]), reuse.apply(again, steps[i]))]
    assert position_key(again) == position_key(start)


def test_every_pattern_was_among_them():
    names = ProgramEnv(made_up(0)).names
    assert {parse_name(name)[0] for name in names if pattern_of(name)} == PAINTERS


def test_a_pattern_is_the_name_without_its_paint():
    pattern = pattern_of("red_emission_with_blue_recolor_collision_NW")
    assert pattern.paints == (2, 1)
    assert pattern.named((3, 4)) == "green_emission_with_yellow_recolor_collision_NW"
    assert pattern_of("blue_part_recolor_red").named((3,)) == "green_part_recolor_red"
    assert pattern_of("swap") is None and pattern_of("red_stroke_box") is None


def test_a_transform_runs_once_for_all_its_colours(monkeypatch):
    env = ProgramEnv(made_up(0), names=["red_recolor", "blue_recolor", "green_recolor"], reuse=True)
    ran = []
    transformed = env._transformed
    monkeypatch.setattr(env, "_transformed", lambda *args: ran.append(args[1]) or transformed(*args))
    start = env.start()
    for name in env.names:
        env.apply(start, Action(name, 1, "all"))
    assert len(ran) == len(start)
    env.forget(start)
    env.apply(start, Action("red_recolor", 1, "all"))
    assert len(ran) == 2 * len(start)


@pytest.mark.parametrize("search", [beam_search, mcts_search])
def test_a_search_goes_the_same_way(search):
    ways = []
    for env in both(made_up(3), max_steps=3):
        tried = []
        apply = env.apply
        env.apply = lambda position, action, apply=apply, tried=tried: tried.append(action) or apply(position, action)
        found = search(env, 2500, rng=np.random.default_rng(5))
        unseen = made_up(9)[0][0]
        ways.append((tried, found.program, found.closeness, found.steps,
                     [answer.tolist() for answer in answers(env, found.path, unseen)]))
    assert ways[0] == ways[1]


def test_the_comparison_runs_both_ways_and_tells_a_different_way(tmp_path, monkeypatch, capsys):
    grid = [[0, 0, 0, 0], [0, 1, 1, 0], [0, 0, 0, 3]]
    red = np.where(np.array(grid) == 1, 2, grid).tolist()
    task = {"train": [{"input": grid, "output": red}], "test": [{"input": grid}]}
    (tmp_path / "evaluation_challenges.json").write_text(json.dumps({"t": task}))
    (tmp_path / "evaluation_solutions.json").write_text(json.dumps({"t": [red]}))
    monkeypatch.setattr(program_vocabulary_check, "DATA", tmp_path)
    jobs = [("fresh", "t", arm, 0) for arm in program_reuse_check.ARMS]
    records = program_vocabulary_check.spend(program_reuse_check.run, jobs, tmp_path / "out.jsonl", 2, 1)
    assert len(records) == 2 and all(r["closed"] and r["held_out"] for r in records)
    assert program_vocabulary_check.spend(program_reuse_check.run, jobs, tmp_path / "out.jsonl", 1, 0) \
        == json.loads(json.dumps(records))
    assert program_reuse_check.same_way(*records)
    program_reuse_check.report(records)
    assert "not the same way: []" in capsys.readouterr().out
    other = {**records[0], "improved": [[0, 1, 1, 0.5]]}
    assert not program_reuse_check.same_way(records[1], other)


def test_the_fresh_tasks_are_in_no_other_list():
    folder = program_vocabulary_check.REPO_ROOT / "data" / "experiments"
    fresh, *others = [(folder / f"program_search_{name}.txt").read_text().split()
                      for name in ("fresh_36", "new_30", "40", "31")]
    assert len(set(fresh)) == 36 and not set(fresh) & set().union(*others)
