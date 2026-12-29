"""One program over all of a task's pairs: the words for objects
(symbolic/selectors.py), the strokes said relative to them (rl/strokes.py)
and the environment that applies both to every pair (rl/program_env.py).

The tasks here are made up for the tests.
"""
from __future__ import annotations

import random
from copy import deepcopy

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from rl.arc_world import World
from rl.program_env import MAX_APPLICATIONS, PAD, SHIFT_CLIP_NAMES, TURNS, Action, ProgramEnv, Scene, position_key
from rl.strokes import SHAPES, area, parse_stroke, stroke_names
from symbolic.selectors import LEVELS, MAX_OBJECTS, SELECTOR_NAMES, SELECTORS, pieces_of
from symbolic.summaries import Cell2Obj, GridSummary


def grid(*rows):
    return np.array([[int(cell) for cell in row] for row in rows])


BIG_AND_SMALL = grid("0000000",
                     "0110000",
                     "0110030",
                     "0000000")

#: The larger object turns red - the second in one pair, the first in the
#: other, and in a different place on the test grid.
PAIRS = [(BIG_AND_SMALL, np.where(BIG_AND_SMALL == 1, 2, BIG_AND_SMALL)),
         (grid("40000", "00000", "00555"), grid("40000", "00000", "00222"))]


def picked(name, a_grid, level=2, background=0):
    return SELECTORS[name](pieces_of(a_grid, background, level))


class TestObjects:
    @pytest.mark.parametrize("level", [1, 2])
    def test_are_those_of_grid_summary(self, level):
        rng = np.random.default_rng(level)
        for _ in range(20):
            a_grid = rng.choice([0, 0, 0, 1, 2], size=(6, 7))
            theirs = GridSummary(grid=a_grid, shape=a_grid.shape, levels=[level]).repr_levels[level].objects
            ours = pieces_of(a_grid, 0, level)
            assert {obj.coords for obj in ours} == {obj.coords for obj in theirs}

    @pytest.mark.parametrize("background", [0, 1])
    @pytest.mark.parametrize("level", LEVELS)
    def test_a_piece_says_what_the_measured_object_does(self, level, background):
        rng = np.random.default_rng(level)
        for _ in range(30):
            a_grid = rng.choice([0, 0, 1, 1, 1, 2], size=tuple(rng.integers(1, 9, size=2)))
            for piece in pieces_of(a_grid, background, level):
                whole = piece.measured("complex_0", a_grid, background)
                assert piece.coords == whole.coords
                assert piece.size == whole.size
                assert piece.holes == len(whole.inner_holes)
                assert piece.colours == tuple(sorted(whole.color_numbers))
                assert (piece.min_i, piece.max_i, piece.min_j, piece.max_j) \
                    == (whole.min_i, whole.max_i, whole.min_j, whole.max_j)
                assert (piece.height, piece.width) == (whole.hor_size, whole.vert_size)
                assert piece.main_colour == np.bincount([a_grid[cell] for cell in piece.coords]).argmax()

    def test_the_uncut_grid_is_one_object_background_and_all(self):
        whole, = pieces_of(BIG_AND_SMALL, 0, 0)
        assert whole.size == BIG_AND_SMALL.size

    def test_cuts_that_agree_list_the_objects_alike(self):
        a_grid = grid("20001", "00000", "10002")
        assert [o.coords for o in pieces_of(a_grid, 0, 1)] == [o.coords for o in pieces_of(a_grid, 0, 2)]

    def test_texture_is_no_objects(self):
        dots = np.zeros((20, 20), dtype=int)
        dots[::2, ::2] = 1
        assert dots.sum() > MAX_OBJECTS
        assert pieces_of(dots, 0, 1) == []

    def test_an_unknown_level_is_an_error(self):
        with pytest.raises(ValueError):
            pieces_of(BIG_AND_SMALL, 0, 99)


class TestSelectors:
    @pytest.mark.parametrize("name, expected", [
        ("all", (0, 1)), ("largest", (0,)), ("smallest", (1,)), ("left", (0,)), ("right", (1,)),
        ("top", (0,)), ("single_cell", (1,)), ("many_cells", (0,)), ("colour_3", (1,)),
        ("size_4", (0,)), ("colour_7", ()), ("fills_its_box", (0, 1)), ("not_its_box", ()),
        ("bottom", ())])  # both end on the same row, so neither is the bottom one
    def test_on_a_big_and_a_small_object(self, name, expected):
        assert picked(name, BIG_AND_SMALL) == expected

    def test_the_odd_one_out(self):
        a_grid = grid("10102", "00000", "10100")
        assert picked("odd_colour", a_grid) == (2,)
        assert len(picked("usual_colour", a_grid)) == 4

    def test_nothing_is_odd_when_two_are_alone(self):
        assert picked("odd_colour", grid("10203")) == ()

    def test_holes(self):
        a_grid = grid("1110000", "1010100", "1110000")
        assert picked("with_hole", a_grid) == picked("most_holes", a_grid) == (0,)
        assert picked("without_hole", a_grid) == (1,)

    @pytest.mark.parametrize("name", SELECTOR_NAMES)
    def test_every_one_answers_for_no_objects_and_for_one(self, name):
        assert SELECTORS[name]([]) == ()
        assert set(picked(name, grid("000", "010", "000"))) <= {0}


class TestStrokes:
    def test_names_read_back(self):
        names = stroke_names(["blue", "red"])
        assert len(set(names)) == len(names) == len(SHAPES) * 3 * 2
        stroke = parse_stroke("red_stroke_up_left_behind")
        assert (stroke.shape, stroke.colour, stroke.behind) == ("up_left", 2, True)
        assert parse_stroke("own_stroke_box").colour is None
        assert parse_stroke("red_recolor") is None
        with pytest.raises(ValueError):
            parse_stroke("red_stroke_spiral")

    @pytest.mark.parametrize("shape, expected", [
        ("box", ["00000", "01100", "01100", "00000"]),
        ("ring", ["11110", "10010", "10010", "11110"]),
        ("row", ["00000", "11111", "11111", "00000"]),
        ("column", ["01100", "01100", "01100", "01100"]),
        ("up", ["01100", "00000", "00000", "00000"]),
        ("down", ["00000", "00000", "00000", "01100"]),
        ("left", ["00000", "10000", "10000", "00000"]),
        ("right", ["00000", "00011", "00011", "00000"]),
        ("up_left", ["10000", "00000", "00000", "00000"]),
        ("up_right", ["00010", "00000", "00000", "00000"]),
        ("down_left", ["00000", "00000", "00000", "10000"]),
        ("down_right", ["00000", "00000", "00000", "00010"]),
        ("inside", ["00000", "00000", "00000", "00000"])])
    def test_the_cells_of_each(self, shape, expected):
        a_grid = grid("00000", "01100", "01100", "00000")
        obj, = pieces_of(a_grid, 0, 1)
        assert np.array_equal(area(shape, obj, [obj], a_grid.shape), grid(*expected).astype(bool))

    def test_inside_is_the_box_without_its_edge(self):
        a_grid = grid("1111", "1001", "1111")
        obj, = pieces_of(a_grid, 0, 1)
        assert np.array_equal(area("inside", obj, [obj], a_grid.shape), grid("0000", "0110", "0000").astype(bool))

    def test_a_gap_is_what_lies_between(self):
        env = ProgramEnv([(grid("10001", "00000", "10000"), grid("12221", "00000", "10000"))])
        across = env.apply(env.start(), Action("red_stroke_gap_across", 1, "all"))
        assert env.solved(across)
        down = env.apply(env.start(), Action("red_stroke_gap_down", 1, "all"))
        assert np.array_equal(down[0].grid, grid("10001", "20000", "10000"))

    def test_behind_leaves_what_is_there(self):
        a_grid = grid("01020")
        env = ProgramEnv([(a_grid, a_grid)], names=["own_stroke_row", "own_stroke_row_behind"])
        over = env.apply(env.start(), Action("own_stroke_row", 1, "left"))
        behind = env.apply(env.start(), Action("own_stroke_row_behind", 1, "left"))
        assert np.array_equal(over[0].grid, grid("11111"))
        assert np.array_equal(behind[0].grid, grid("11121"))


class TestAProgram:
    def test_one_step_closes_every_pair_and_carries_to_a_new_grid(self):
        env = ProgramEnv(PAIRS)
        step = Action("red_recolor", 1, "largest")
        assert env.solved(env.apply(env.start(), step))
        unseen = grid("0000", "8000", "0077")
        assert np.array_equal(env.run([step], unseen), grid("0000", "8000", "0022"))

    def test_a_step_that_names_nothing_in_one_pair_is_no_step(self):
        env = ProgramEnv(PAIRS)
        assert env.apply(env.start(), Action("red_recolor", 1, "colour_1")) is None
        assert env.run([Action("red_recolor", 1, "colour_1")], PAIRS[1][0]) is None

    def test_strokes_and_transforms_make_one_program(self):
        a_grid = grid("00000", "00100", "00000")
        env = ProgramEnv([(a_grid, grid("00000", "33233", "00000"))])
        program = [Action("green_stroke_row_behind", 1, "all"), Action("red_recolor", 2, "colour_1")]
        assert np.array_equal(env.run(program, a_grid), env.targets[0])

    def test_the_whole_grid_can_be_turned_when_nothing_is_background(self):
        a_grid = grid("123", "456")
        env = ProgramEnv([(a_grid, np.flipud(a_grid))])
        assert env.solved(env.apply(env.start(), Action("flipud", 0, "all")))

    @pytest.mark.parametrize("name, expected", [
        ("flipud", ["0000", "0110", "0120", "0000"]),
        ("fliplr", ["0000", "0210", "0110", "0000"]),
        ("rotate90", ["0000", "0110", "0120", "0000"])])
    def test_an_object_of_even_size_turns_where_it_stands(self, name, expected):
        a_grid = grid("0000", "0120", "0110", "0000")
        env = ProgramEnv([(a_grid, a_grid)])
        assert np.array_equal(env.run([Action(name, 1, "all")], a_grid), grid(*expected))

    def test_a_long_object_still_makes_its_quarter_turn(self):
        a_grid = grid("00000", "00000", "01110", "00000", "00000")
        env = ProgramEnv([(a_grid, a_grid)])
        assert np.array_equal(env.run([Action("rotate90", 1, "all")], a_grid), a_grid.T)

    def test_the_background_stays_the_inputs(self):
        """After a stroke covers most of the grid, the paint is an object."""
        env = ProgramEnv([(grid("00000", "00100", "00000"),) * 2], names=["own_stroke_up", "blue_stroke_box"])
        scene = env.apply(env.start(), Action("blue_stroke_box", 0, "all"))[0]
        assert scene.background == 0
        assert len(scene.pieces(1)) == 1

    def test_applying_changes_nothing_it_was_given(self):
        env = ProgramEnv(PAIRS, max_steps=3)
        start = env.start()
        rng = random.Random(0)
        coords = [[obj.coords for obj in scene.pieces(1)] for scene in start]
        for name in env.names:
            env.apply(start, Action(name, 1, rng.choice(["all", "largest"]), "smallest"))
        assert position_key(start) == position_key(env.start())
        assert [[obj.coords for obj in scene.pieces(1)] for scene in start] == coords

    def test_the_whole_vocabulary_runs_on_any_grid(self):
        rng = np.random.default_rng(0)
        for shape in [(1, 1), (1, 6), (5, 4), (7, 7)]:
            pairs = [(rng.choice([0, 0, 0, 1, 2], size=shape), rng.choice([0, 1, 2], size=shape)) for _ in range(2)]
            env = ProgramEnv(pairs)
            for name in env.names:
                for level in LEVELS:
                    after = env.apply(env.start(), Action(name, level, "all", "all"))
                    if after is not None:
                        assert all(scene.grid.shape == shape for scene in after)
                        assert all(0 <= scene.grid.min() and scene.grid.max() <= 9 for scene in after)

    @pytest.mark.parametrize("seed", range(3))
    def test_every_transform_paints_what_it_does_on_objects_measured_in_full(self, seed):
        """ProgramEnv hands a transform as little as it reads and skips the
        measuring at its end. Against World with every object a GridObject,
        copied afresh and measured after each turn, the grids have to agree."""
        rng = np.random.default_rng(seed)
        a_grid = rng.choice([0, 0, 0, 0, 1, 2], size=(7, 8))
        env = ProgramEnv([(a_grid, rng.choice([0, 1, 2], size=a_grid.shape))])
        names = [name for name in env.names
                 if "_stroke_" not in name and name not in TURNS and name != "erase" and name not in SHIFT_CLIP_NAMES]
        world = World(objects=[], actions_dict=dict(enumerate(names)))
        for level in LEVELS:
            measured = GridSummary(grid=a_grid, shape=a_grid.shape, levels=[level]).repr_levels[level].objects \
                if level in (1, 2) else [piece.measured(f"complex_{i}", a_grid, 0)
                                         for i, piece in enumerate(pieces_of(a_grid, 0, level))]
            measured = sorted(measured, key=lambda obj: min(obj.coords))
            cells = Cell2Obj({cell: i for i, obj in enumerate(measured) for cell in obj.coords})
            scene = Scene(a_grid, 0)
            for index, name in enumerate(names):
                for second in ("largest", "all") if env.takes_two(name) else (None,):
                    action = Action(name, level, "all", second)
                    given = env.run([action], a_grid)
                    first = SELECTORS["all"](pieces_of(a_grid, 0, level))
                    slots = env._slots(scene, action, first) if first else None
                    if given is None:
                        assert not slots or len(slots) > MAX_APPLICATIONS
                        continue
                    expected, objects = a_grid, [deepcopy(obj) for obj in measured]
                    for i, j in slots:
                        expected = world.step(*world.parse_action([index]), objects[i], objects[j],
                                              expected, objects, cells)
                    assert np.array_equal(given, expected), (name, level, second)

    def test_too_many_pairs_of_objects_are_refused_rather_than_cut_short(self):
        dots = np.zeros((9, 9), dtype=int)
        dots[::2, ::2] = 1
        env = ProgramEnv([(dots, dots)], names=["swap", "recolor"])
        assert env.apply(env.start(), Action("swap", 1, "all", "all")) is None

    def test_a_task_that_changes_shape_is_refused(self):
        with pytest.raises(ValueError):
            ProgramEnv([(np.zeros((2, 2), int), np.zeros((3, 3), int))])
        with pytest.raises(ValueError):
            ProgramEnv([])


class TestChoices:
    NAMES = ["red_recolor", "blue_stroke_ring", "swap"]

    def test_each_means_something_different(self):
        env = ProgramEnv(PAIRS, names=self.NAMES)
        start = env.start()
        choices = list(env.choices(start))
        assert len(set(choices)) == len(choices)
        meant = [(c.name, *(tuple(scene.pieces(c.level)[i].coords for i in scene.pick(c.level, word))
                            for scene in start for word in (c.first, c.second) if word)) for c in choices]
        assert len(set(meant)) == len(meant)

    def test_every_step_that_applies_is_among_them_or_their_synonyms(self):
        env = ProgramEnv(PAIRS, names=self.NAMES)
        start = env.start()
        said = {same for choice in env.choices(start) for same in env.synonyms(start, choice)}
        for name in self.NAMES:
            for level in LEVELS:
                for first in SELECTOR_NAMES:
                    for second in SELECTOR_NAMES if env.takes_two(name) else (None,):
                        action = Action(name, level, first, second)
                        if env.apply(start, action) is not None:
                            assert action in said

    def test_synonyms_lead_to_the_same_position(self):
        env = ProgramEnv(PAIRS, names=self.NAMES)
        start = env.start()
        for choice in env.choices(start):
            same = env.synonyms(start, choice)
            assert choice in same
            assert len({position_key(env.apply(start, action)) for action in same
                        if env.apply(start, action) is not None}) <= 1


class TestTheEnvironment:
    def test_gymnasium_accepts_it(self):
        check_env(ProgramEnv(PAIRS), skip_render_check=True)

    def test_actions_go_there_and_back(self):
        env = ProgramEnv(PAIRS)
        for action in (Action("red_recolor", 1, "largest"), Action("swap", 2, "left", "right"),
                       Action("own_stroke_ring_behind", 0, "all")):
            assert env.decode(env.encode(action)) == action
            assert env.action_space.contains(env.encode(action))

    def test_the_solving_step_ends_it_and_pays(self):
        env = ProgramEnv(PAIRS)
        env.reset()
        _, reward, terminated, truncated, info = env.step(env.encode(Action("red_recolor", 1, "largest")))
        assert terminated and not truncated
        assert reward == pytest.approx(1 - env.step_cost + env.solve_reward)
        assert info["program"] == [Action("red_recolor", 1, "largest")]

    def test_a_step_that_names_nothing_costs_a_turn_and_is_not_in_the_program(self):
        env = ProgramEnv(PAIRS, max_steps=2)
        env.reset()
        nothing = env.encode(Action("red_recolor", 1, "colour_9"))
        observation, reward, terminated, truncated, info = env.step(nothing)
        assert (reward, terminated, truncated) == (pytest.approx(-env.step_cost), False, False)
        assert info == {"program": [], "applied": False}
        assert env.step(nothing)[3]
        env.reset()
        assert not env.step(nothing)[3]

    def test_the_observation_shows_every_pair_padded(self):
        env = ProgramEnv(PAIRS)
        observation, _ = env.reset()
        assert observation["grid"].shape == (2, 4, 7)
        assert np.array_equal(observation["target"][1][:3, :5], PAIRS[1][1])
        assert (observation["grid"][1][3:] == PAD).all()

    def test_the_test_grid_lends_its_colours_only(self):
        """A colour only the test input has can be repainted, not painted with."""
        names = ProgramEnv(PAIRS, test_inputs=[grid("0080")]).names
        assert "red_part_recolor_sky" in names
        assert "sky_recolor" not in names and "sky_stroke_box" not in names

    def test_a_scene_cuts_its_grid_once(self):
        scene = Scene(BIG_AND_SMALL, 0)
        assert scene.pieces(1) is scene.pieces(1)


class TestNewPrimitives:
    def test_new_selectors_distinguish_edge_colour_orientation_and_complement(self):
        a_grid = grid(
            "11000",
            "00000",
            "02300",
            "00004",
        )
        # level 1: 0=(0,0)-(0,1) horizontal touching edge single_colour;
        #          1=(2,1)-(2,2) multi_colour not_touching_edge horizontal;
        #          2=(3,4) single_cell touching edge single_colour
        assert picked("touching_edge", a_grid, level=1) == (0, 2)
        assert picked("not_touching_edge", a_grid, level=1) == (1,)
        assert picked("multi_colour", a_grid, level=1) == (1,)
        assert picked("single_colour", a_grid, level=1) == (0, 2)
        assert picked("horizontal", a_grid, level=1) == (0, 1)
        assert picked("not_smallest", a_grid, level=1) == (0, 1)

    def test_ray_stops_at_first_obstacle(self):
        a_grid = grid(
            "100200",
            "000000",
        )
        env = ProgramEnv([(a_grid, a_grid)], names=["own_stroke_ray_right"])
        out = env.run([Action("own_stroke_ray_right", 2, "left")], a_grid)
        assert np.array_equal(out, grid("111200", "000000"))

    def test_same_gap_bridges_matching_colours_only(self):
        a_grid = grid(
            "10010",
            "20030",
        )
        env = ProgramEnv([(a_grid, a_grid)], names=["own_stroke_same_gap_across"])
        out = env.run([Action("own_stroke_same_gap_across", 2, "all")], a_grid)
        assert np.array_equal(out, grid("11110", "20030"))

    def test_erase_removes_selected_object_with_non_zero_background(self):
        a_grid = grid("5555", "5225", "5555")
        env = ProgramEnv([(a_grid, a_grid)], names=["erase"])
        out = env.run([Action("erase", 1, "all")], a_grid)
        assert np.array_equal(out, grid("5555", "5555", "5555"))

    def test_multi_object_directed_gravity_moves_front_to_back_without_jamming(self):
        a_grid = grid("102000")
        env = ProgramEnv([(a_grid, a_grid)], names=["directed_gravity_E"])
        out = env.run([Action("directed_gravity_E", 2, "all")], a_grid)
        assert np.array_equal(out, grid("000012"))

    def test_level_3_groups_disconnected_cells_by_colour(self):
        # Level 2 splits the isolated 5 inside the top gap into a second component; level 3 keeps one piece.
        g = grid(
            "0505050",
            "0500050",
            "0555550",
        )
        assert len(pieces_of(g, 0, 2)) == 2
        by_col = pieces_of(g, 0, 3)
        assert len(by_col) == 1 and by_col[0].colours == (5,)
        env = ProgramEnv([(g, g)], names=["flipud"])
        assert np.array_equal(env.run([Action("flipud", 3, "all")], g), g[::-1])

    def test_halo4_and_halo8_follow_actual_object_cells(self):
        # L-shaped object where bbox ring differs from true cell halo.
        g = grid(
            "00000",
            "01000",
            "01100",
            "00000",
        )
        env = ProgramEnv([(g, g)], names=["red_stroke_halo4_behind", "red_stroke_halo8_behind"])
        h4 = env.run([Action("red_stroke_halo4_behind", 1, "all")], g)
        h8 = env.run([Action("red_stroke_halo8_behind", 1, "all")], g)
        assert np.array_equal(h4, grid("02000", "21200", "21120", "02200"))
        assert np.array_equal(h8, grid("22200", "21220", "21120", "22220"))

    def test_shift_clip_moves_edge_touching_object_with_clipping(self):
        g = grid("444", "000", "000")
        env = ProgramEnv([(g, g)], names=["shift_clip_W"])
        out = env.run([Action("shift_clip_W", 1, "all")], g)
        assert np.array_equal(out, grid("440", "000", "000"))

    def test_relational_recolor_by_nearest_and_by_shape_match(self):
        # Two 1-cell grey (5) markers near a red (2) and a blue (1) object.
        g = grid(
            "2205000",
            "0000011",
            "0000005",
        )
        env = ProgramEnv([(g, g)], names=["recolor_by_nearest", "recolor_by_shape_match"])
        out = env.run([Action("recolor_by_nearest", 2, "colour_5", "many_cells")], g)
        assert np.array_equal(out, grid("2202000", "0000011", "0000001"))

        # Shape match: a 2x1 grey bar matches the 2x1 green bar, while a 1x2 grey bar matches the 1x2 red bar.
        g2 = grid(
            "300050",
            "300050",
            "000000",
            "220550",
        )
        out2 = env.run([Action("recolor_by_shape_match", 2, "colour_5", "all")], g2)
        assert np.array_equal(out2, grid("300030", "300030", "000000", "220220"))
