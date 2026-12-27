"""The two kinds of step ProgramEnv can be given besides its own: filling
patches of background (symbolic/selectors.py) and copying an object to
another (rl/copies.py). The tasks are made up for the tests."""
from __future__ import annotations

import hashlib

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from scipy import ndimage

from rl.copies import COPY_NAMES, copied, shift_to
from rl.program_env import Action, ProgramEnv, position_key
from rl.program_search import answers, beam_search, mcts_search
from symbolic.selectors import LEVELS, REGION_LEVELS, SELECTORS, pieces_of


def grid(*rows):
    return np.array([[int(cell) for cell in row] for row in rows])


def noise(rng, shape=(7, 8)):
    return rng.choice([0, 0, 0, 1, 2], size=shape)


#: A room of four cells and one of a single cell, neither at the edge.
ROOMS = grid("00000000",
             "01111000",
             "01001111",
             "01001010",
             "01111110",
             "00000000")


class TestRegions:
    def test_enclosed_and_open_part_all_of_the_background(self):
        rng = np.random.default_rng(0)
        for _ in range(30):
            a_grid = noise(rng)
            cells = {level: [piece.coords for piece in pieces_of(a_grid, 0, level)] for level in REGION_LEVELS}
            assert sorted(cells["enclosed"] + cells["open"]) == sorted(cells["regions"])
            assert {cell for patch in cells["regions"] for cell in patch} == set(zip(*np.nonzero(a_grid == 0)))
            for level in ("enclosed", "open"):
                at_edge = [any(i in (0, 6) or j in (0, 7) for i, j in patch) for patch in cells[level]]
                assert all(at_edge) if level == "open" else not any(at_edge)

    def test_patches_are_joined_by_side_and_a_diagonal_wall_holds(self):
        a_grid = grid("00100", "01010", "00100")
        assert [piece.coords for piece in pieces_of(a_grid, 0, "enclosed")] == [((1, 2),)]

    def test_the_background_need_not_be_black(self):
        a_grid = grid("3333", "3003", "3033", "3333")
        assert [piece.size for piece in pieces_of(a_grid, 3, "regions")] == [13]
        assert pieces_of(a_grid, 3, "enclosed") == []

    @pytest.mark.parametrize("word, size", [("largest", 4), ("smallest", 1), ("left", 4), ("single_cell", 1)])
    def test_the_words_for_objects_name_them(self, word, size):
        rooms = pieces_of(ROOMS, 0, "enclosed")
        assert [rooms[i].size for i in SELECTORS[word](rooms)] == [size]

    def test_holes_are_what_stands_inside(self):
        outside, = pieces_of(grid("0000000", "0110010", "0010000", "0000000"), 0, "open")
        assert outside.holes == 2
        assert [room.holes for room in pieces_of(ROOMS, 0, "enclosed")] == [0, 0]

    def test_a_fill_paints_the_region_and_nothing_else(self):
        rng = np.random.default_rng(1)
        env = ProgramEnv([(ROOMS, np.full_like(ROOMS, 2))], names=["red_recolor"], regions=True)
        for a_grid in [ROOMS, *(noise(rng) for _ in range(20))]:
            background = np.bincount(a_grid.ravel()).argmax()
            for level in REGION_LEVELS:
                for word, pick in SELECTORS.items():
                    pieces = pieces_of(a_grid, background, level)
                    after = env.run([Action("red_recolor", level, word)], a_grid)
                    if not pick(pieces):
                        assert after is None
                        continue
                    expected = a_grid.copy()
                    for i in pick(pieces):
                        for cell in pieces[i].coords:
                            assert a_grid[cell] == background
                            expected[cell] = 2
                    assert np.array_equal(after, expected)

    def test_only_recolouring_applies_to_them(self):
        env = ProgramEnv([(ROOMS, ROOMS + 1)], regions=True, copies=True)
        applied = {name for name in env.names
                   if env.apply(env.start(), Action(name, "enclosed", "largest", "smallest")) is not None}
        assert applied == {name for name in env.names if name.endswith("_recolor") and name.count("_") == 1}

    @pytest.mark.parametrize("search", [beam_search, mcts_search])
    def test_a_search_finds_the_largest_room_and_it_carries_over(self, search):
        def solution(a_grid):
            rooms = pieces_of(a_grid, 0, "enclosed")
            after = a_grid.copy()
            after[tuple(zip(*max(rooms, key=lambda room: room.size).coords))] = 4
            return after
        other = np.fliplr(ROOMS)
        names = ["yellow_recolor", "yellow_color_inner_holes", "yellow_stroke_box_behind", "flipud"]
        env = ProgramEnv([(ROOMS, solution(ROOMS)), (other, solution(other))], names=names, regions=True, max_steps=1)
        found = search(env, 3000, rng=np.random.default_rng(0))
        assert found.solved and found.program[0].level in REGION_LEVELS
        unseen = np.flipud(ROOMS)
        assert np.array_equal(answers(env, found.path, unseen)[0], solution(unseen))
        without = ProgramEnv(list(zip(env.inputs, env.targets)), names=names, max_steps=1)
        assert not search(without, 3000, rng=np.random.default_rng(0)).solved


#: An L of two colours, and a single cell to copy it to.
FIGURE = grid("0000000",
              "0120000",
              "0100000",
              "0000030",
              "0000000",
              "0000000")


class TestCopies:
    @pytest.mark.parametrize("name, corner", [
        ("copy_beside_N", None), ("copy_beside_E", None),  # two wide against one: no middle in common
        ("copy_beside_NW", (1, 3)), ("copy_beside_SW", (4, 3)), ("copy_beside_SE", None),  # over the edge
        ("copy_beside_NE", None), ("copy_to_centre", None), ("copy_over", None)])
    def test_an_even_object_to_a_single_cell(self, name, corner):
        figure, cell = pieces_of(FIGURE, 0, 1)
        after = copied(FIGURE, name, [(cell, figure)])
        if corner is None:
            assert after is None
            return
        expected = FIGURE.copy()
        for i, j in figure.coords:
            expected[corner[0] + i - 1, corner[1] + j - 1] = FIGURE[i, j]
        assert np.array_equal(after, expected)

    @pytest.mark.parametrize("name, where", [
        ("copy_beside_N", (1, 2)), ("copy_beside_S", (3, 2)), ("copy_beside_W", (2, 1)), ("copy_beside_E", (2, 3)),
        ("copy_beside_NW", (1, 1)), ("copy_beside_NE", (1, 3)), ("copy_beside_SW", (3, 1)),
        ("copy_beside_SE", (3, 3)), ("copy_to_centre", (2, 2))])
    def test_where_each_puts_a_single_cell(self, name, where):
        a_grid = grid("00000", "00000", "00100", "00000", "20000")
        target, source = pieces_of(a_grid, 0, 1)
        expected = a_grid.copy()
        expected[where] = 2
        assert np.array_equal(copied(a_grid, name, [(target, source)]), expected)

    def test_over_lays_the_figure_on_its_marker(self):
        a_grid = grid("0100000", "1210000", "0100000", "0000020", "0000000")
        figure, marker = pieces_of(a_grid, 0, 1)
        assert np.array_equal(copied(a_grid, "copy_over", [(marker, figure)]),
                              grid("0100000", "1210000", "0100010", "0000121", "0000010"))

    def test_over_two_ways_to_lie_is_none(self):
        a_grid = grid("2120000", "0000020")
        figure, marker = pieces_of(a_grid, 0, 1)
        assert shift_to("copy_over", a_grid, marker, figure) is None
        assert shift_to("copy_over", a_grid, figure, marker) is None  # the smaller covers nothing

    @pytest.mark.parametrize("seed", range(4))
    def test_what_holds_for_every_copy(self, seed):
        """Whole or none, both objects as they were unless a copy lies on
        them, and nothing outside the copies touched."""
        a_grid = noise(np.random.default_rng(seed), (8, 9))
        for level in LEVELS:
            pieces = pieces_of(a_grid, 0, level)
            for name in COPY_NAMES:
                for target in pieces:
                    for source in pieces:
                        if source is target:
                            continue
                        after = copied(a_grid, name, [(target, source)])
                        if after is None:
                            continue
                        down, across = shift_to(name, a_grid, target, source)
                        cells = [(i + down, j + across) for i, j in source.coords]
                        assert min(min(cell) for cell in cells) >= 0
                        assert [after[cell] for cell in cells] == [a_grid[cell] for cell in source.coords]
                        untouched = np.ones(a_grid.shape, dtype=bool)
                        untouched[tuple(zip(*cells))] = False
                        assert np.array_equal(after[untouched], a_grid[untouched])

    def test_a_grid_objects_and_a_piece_are_copied_alike(self):
        pieces = pieces_of(FIGURE, 0, 1)
        whole = [piece.measured("complex_0", FIGURE, 0) for piece in pieces]
        for name in COPY_NAMES:
            ours, theirs = (copied(FIGURE, name, [(pair[1], pair[0])]) for pair in (pieces, whole))
            assert (ours is None) == (theirs is None) and np.array_equal(ours, theirs)

    def test_one_copy_does_not_change_the_next(self):
        """The first copy lands on the source; the second is of the source
        as it was."""
        a_grid = grid("3300000", "0000000", "0000400")
        figure, cell = pieces_of(a_grid, 0, 1)
        a, b = (cell, figure), (figure, cell)
        both = copied(a_grid, "copy_beside_SE", [b, a])
        assert both is not None and both[1, 2] == 4
        assert np.array_equal(both[2], a_grid[2])

    @pytest.mark.parametrize("search", [beam_search, mcts_search])
    def test_a_search_finds_it_and_it_carries_over(self, search):
        inputs = [grid("0100000", "1210000", "0100000", "0000020", "0000000"),
                  grid("0000040", "0300434", "0000040", "0000000")]
        writer = ProgramEnv([(inputs[0],) * 2], names=list(COPY_NAMES))
        rule = [Action("copy_over", 1, "smallest", "largest")]
        pairs = [(inp, writer.run(rule, inp)) for inp in inputs]
        assert all((inp != out).any() for inp, out in pairs)
        names = ["swap", "center_merge", "shape_copy", *COPY_NAMES]
        found = search(env := ProgramEnv(pairs, names=names, max_steps=1), 4000, rng=np.random.default_rng(0))
        assert found.solved
        unseen = grid("00000000", "00000000", "00000060", "00000656", "05000060", "00000000")
        assert np.array_equal(answers(env, found.path, unseen)[0], writer.run(rule, unseen))
        assert not search(ProgramEnv(pairs, names=names[:3], max_steps=1), 4000, rng=np.random.default_rng(0)).solved


class TestSwitchedOff:
    PAIRS = [(ROOMS, np.where(ndimage.binary_fill_holes(ROOMS) & (ROOMS == 0), 2, ROOMS)), (FIGURE, FIGURE * 2)]

    def test_the_vocabulary_and_the_steps_are_what_they_were(self):
        """The digest guards the default switched-off env (`regions=False`,
        `copies=False`): the steps the beam and the tree try, in order, and
        the grids they lead to."""
        digest = hashlib.sha256()
        for search in (beam_search, mcts_search):
            env = ProgramEnv(self.PAIRS, max_steps=3)
            digest.update(repr(env.names).encode())
            apply = env.apply

            def watched(position, action, apply=apply):
                after = apply(position, action)
                digest.update(repr(tuple(action)).encode())
                for scene in after or ():
                    digest.update(scene.grid.astype(np.int64).tobytes())
                return after
            env.apply = watched
            search(env, 400, rng=np.random.default_rng(3))
        assert digest.hexdigest()[:16] == "323b3e5c7147894c"

    def test_ground_cannot_be_named_and_there_are_no_copies(self):
        env = ProgramEnv(self.PAIRS)
        assert env.levels == LEVELS and not set(env.names) & set(COPY_NAMES)
        assert env.apply(env.start(), Action("red_recolor", "regions", "all")) is None

    def test_switched_on_the_old_steps_are_all_there_in_the_same_order(self):
        plain, more = ProgramEnv(self.PAIRS), ProgramEnv(self.PAIRS, regions=True, copies=True)
        old = list(plain.choices(plain.start()))
        new = list(more.choices(more.start()))
        added = [step for step in new if step.level in REGION_LEVELS or step.name in COPY_NAMES]
        assert [step for step in new if step not in set(added)] == old
        assert added


class TestSwitchedOn:
    PAIRS = TestSwitchedOff.PAIRS

    def test_gymnasium_accepts_it_and_actions_go_there_and_back(self):
        env = ProgramEnv(self.PAIRS, regions=True, copies=True)
        check_env(env, skip_render_check=True)
        for action in (Action("red_recolor", "enclosed", "largest"), Action("copy_over", 1, "smallest", "largest")):
            assert env.decode(env.encode(action)) == action

    def test_synonyms_of_a_new_step_mean_the_same(self):
        env = ProgramEnv(self.PAIRS, names=["red_recolor", "copy_beside_NW"], regions=True)
        start = env.start()
        choices = list(env.choices(start))
        assert len(set(choices)) == len(choices)
        for choice in choices:
            same = env.synonyms(start, choice)
            after = [env.apply(start, action) for action in same]
            assert choice in same
            assert len({None if position is None else position_key(position) for position in after}) == 1
