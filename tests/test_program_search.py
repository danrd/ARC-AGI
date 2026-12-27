"""The searches for one program over all pairs (rl/program_search.py), on
tasks made up for the tests."""
from __future__ import annotations

import math

import numpy as np
import pytest

from rl.mcts import SearchPolicy
from rl.program_env import Action, ProgramEnv, position_key
from rl.program_search import NameRecord, ProgramNode, answers, beam_search, family_of, mcts_search


def grid(*rows):
    return np.array([[int(cell) for cell in row] for row in rows])


INPUTS = [grid("0000000", "0110000", "0110030", "0000000"), grid("40000", "00000", "00555")]
NAMES = ["red_recolor", "green_recolor", "blue_stroke_ring_behind", "own_stroke_up", "own_stroke_box",
         "flipud", "shift_object_N", "swap"]


def task(*program, names=NAMES, max_steps=3):
    """An env whose answers are what this program makes of the inputs."""
    writer = ProgramEnv([(inp, inp) for inp in INPUTS], names=names)
    return ProgramEnv([(inp, writer.run(program, inp)) for inp in INPUTS], names=names, max_steps=max_steps)


RECOLOR = Action("red_recolor", 1, "largest")
TWO_STEPS = (RECOLOR, Action("blue_stroke_ring_behind", 1, "smallest"))

SEARCHES = pytest.mark.parametrize("search", [beam_search, mcts_search])


@SEARCHES
class TestBoth:
    @pytest.mark.parametrize("program", [(RECOLOR,), TWO_STEPS])
    def test_find_a_program_that_closes_every_pair(self, search, program):
        env = task(*program)
        found = search(env, 3000, rng=np.random.default_rng(0))
        assert found.solved and found.closeness == 1.0
        position = env.start()
        for before, action in found.path:
            assert position_key(before) == position_key(position)
            position = env.apply(position, action)
        assert env.solved(position)

    def test_stop_at_the_budget(self, search):
        env = task(*TWO_STEPS)
        applied = []
        apply = env.apply
        env.apply = lambda *step: applied.append(step) or apply(*step)
        found = search(env, 5, rng=np.random.default_rng(0))
        assert found.steps == len(applied) == 5

    def test_stop_at_the_seconds(self, search, monkeypatch):
        env = task(*TWO_STEPS)
        env.targets = [np.full_like(target, 9) for target in env.targets]
        clock = iter(np.arange(0, 1000, 0.5))
        monkeypatch.setattr("rl.program_search.time.process_time", lambda: float(next(clock)))
        found = search(env, seconds=10, rng=np.random.default_rng(0))
        assert 10 <= found.seconds <= 11 and 0 < found.steps <= 20

    def test_no_budget_is_an_error(self, search):
        with pytest.raises(ValueError):
            search(task(RECOLOR))

    def test_one_seed_is_one_search(self, search):
        env = task(*TWO_STEPS)
        first, second = (search(env, 300, rng=np.random.default_rng(3)) for _ in range(2))
        assert first.program == second.program and first.steps == second.steps

    def test_stop_when_nothing_is_left_to_try(self, search):
        env = task(RECOLOR, names=["red_recolor", "green_recolor"], max_steps=1)
        env.targets = [np.full_like(target, 9) for target in env.targets]
        found = search(env, 10_000, rng=np.random.default_rng(0))
        assert not found.solved and found.steps < 100

    def test_no_program_is_longer_than_the_env_allows(self, search):
        env = task(*TWO_STEPS, max_steps=1)
        found = search(env, 10_000, rng=np.random.default_rng(0))
        assert not found.solved and len(found.path) <= 1

    def test_pairs_closed_already_need_no_steps(self, search):
        found = search(task(), 10)
        assert found.solved and found.program == [] and found.steps == 0


class TestTheBeamsMemory:
    def recorded(self, env, steps, **options):
        """The steps a beam tries, in order."""
        tried, apply = [], env.apply
        env.apply = lambda position, action: tried.append((position_key(position), action)) or apply(position, action)
        found = beam_search(env, steps, rng=np.random.default_rng(1), **options)
        env.apply = apply
        return tried, found

    def test_without_it_the_order_is_the_plain_shuffle(self):
        env = task(*TWO_STEPS)
        env.targets = [np.full_like(target, 9) for target in env.targets]
        choices = list(env.choices(env.start()))
        order = np.random.default_rng(1).permutation(len(choices))
        tried, _ = self.recorded(env, len(choices))
        assert [action for _, action in tried] == [choices[i] for i in order]

    def test_with_it_a_position_still_has_every_step_tried_once(self):
        env = task(*TWO_STEPS)
        env.targets = [np.full_like(target, 9) for target in env.targets]
        choices = list(env.choices(env.start()))
        tried, _ = self.recorded(env, len(choices), names=NameRecord(env.names))
        assert sorted(tried, key=str) == sorted(((position_key(env.start()), action) for action in choices), key=str)

    def test_it_finds_programs_and_counts_what_it_tried(self):
        env = task(*TWO_STEPS)
        names = NameRecord(env.names)
        tried, found = self.recorded(env, 3000, names=names)
        assert found.solved
        assert names.total == names.tried.sum() == found.steps == len(tried)

    def test_a_name_that_helps_is_tried_ahead_of_one_that_harms(self):
        env = task(RECOLOR, names=["red_recolor", "green_stroke_row"], max_steps=1)
        names = NameRecord(env.names, c=0.0)
        names.record("red_recolor", 0.5)
        names.record("green_stroke_row", 0.0)
        tried, found = self.recorded(env, 100, names=names)
        assert found.solved and {action.name for _, action in tried} == {"red_recolor"}


class TestTheTree:
    def test_a_branch_is_worth_its_best_line(self):
        root = ProgramNode((), 0.0)
        child = ProgramNode((), 0.2, parent=root)
        root.children.append(child)
        child.update()
        ProgramNode((), 0.9, parent=child).update()
        ProgramNode((), -1.0, parent=child).update()
        assert (child.best, child.visits, root.visits) == (0.9, 3, 3)

    def test_it_goes_down_before_the_root_is_used_up(self):
        env = task(*TWO_STEPS)
        depths = set()
        apply = env.apply
        start = position_key(env.start())
        env.apply = lambda position, action: depths.add(position_key(position) == start) or apply(position, action)
        wide = len(list(env.choices(env.start())))
        mcts_search(env, wide, SearchPolicy(widening=(2.0, 0.5)), rng=np.random.default_rng(0))
        assert depths == {True, False}

    def test_without_widening_the_root_comes_first(self):
        env = task(*TWO_STEPS)
        env.targets = [np.full_like(target, 9) for target in env.targets]
        start = position_key(env.start())
        apply = env.apply
        env.apply = lambda position, action: (position_key(position) == start or pytest.fail("went down")) \
            and apply(position, action)
        wide = len(list(env.choices(env.start())))
        mcts_search(env, wide, SearchPolicy(widening=None), rng=np.random.default_rng(0))

    def test_every_step_of_a_node_is_taken_once(self):
        env = task(*TWO_STEPS)
        node, rng, taken = ProgramNode(env.start(), 0.0), np.random.default_rng(0), []
        while node.names_left(env).any():
            taken.append(node.take(env, int(np.flatnonzero(node.names_left(env))[0]), rng))
        assert sorted(taken, key=str) == sorted(env.choices(env.start()), key=str)


class TestNameRecord:
    def test_a_name_never_tried_comes_first(self):
        names = NameRecord(["good", "new"])
        names.record("good", 0.9)
        assert names.scores()[1] == math.inf > names.scores()[0]

    def test_a_name_that_helped_beats_one_that_did_not(self):
        names = NameRecord(["good", "bad"])
        for _ in range(5):
            names.record("good", 0.3)
            names.record("bad", -0.8)
        good, bad = names.scores()
        assert good > bad >= 0

    def test_the_best_is_chosen_among_those_still_open(self):
        names = NameRecord(["good", "bad"])
        names.record("good", 0.3)
        names.record("bad", 0.0)
        rng = np.random.default_rng(0)
        assert names.best(np.array([True, True]), rng) == 0
        assert names.best(np.array([False, True]), rng) == 1

    def test_family_of_groups_colours_and_directions_but_separates_stroke_shapes(self):
        assert family_of("red_recolor") == family_of("blue_recolor") == "recolor"
        assert family_of("directed_gravity_N") == family_of("directed_gravity_SE") == "directed_gravity"
        assert family_of("red_stroke_box_behind") == family_of("own_stroke_box") == "stroke_box"
        assert family_of("red_stroke_box") != family_of("red_stroke_ring")

    def test_an_untried_small_family_beats_untried_names_in_a_large_tried_family(self):
        names = NameRecord()
        rng = np.random.default_rng(0)
        names.record("red_emission_with_blue_object_recolor_N", 0.0)
        by_family = {
            "emission_with_object_recolor": [
                "red_emission_with_blue_object_recolor_S",
                "green_emission_with_blue_object_recolor_E",
            ],
            "directed_gravity": ["directed_gravity_N"],
        }
        assert names.pick(by_family, rng) == "directed_gravity_N"

    def test_a_helpful_family_is_exploited_over_a_huge_unhelpful_one(self):
        names = NameRecord()
        rng = np.random.default_rng(0)
        for _ in range(3):
            names.record("red_recolor", 0.5)
            names.record("red_emission_with_blue_object_recolor_N", 0.0)
        by_family = {
            "recolor": ["blue_recolor", "red_recolor"],
            "emission_with_object_recolor": [f"red_emission_with_blue_object_recolor_{d}" for d in ("S", "E", "W")],
        }
        assert names.pick(by_family, rng) == "blue_recolor"


class TestAnswers:
    def test_wordings_that_part_give_an_answer_each(self):
        env = task(RECOLOR)
        path = [(env.start(), RECOLOR)]
        # The largest object is also the lowest or the widest of the training
        # grids' words; here they are three different objects.
        given = answers(env, path, grid("0000400", "1100000", "1100000", "0000000", "0000030"))
        assert any(np.array_equal(answer, grid("0000400", "2200000", "2200000", "0000000", "0000030"))
                   for answer in given)
        assert len({answer.tobytes() for answer in given}) == len(given)

    def test_nothing_to_say_is_no_answer(self):
        env = task(RECOLOR)
        assert answers(env, [(env.start(), RECOLOR)], np.zeros((3, 3), dtype=int)) == []
