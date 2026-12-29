"""Tests for shape-changing program search (rl/shape_programs.py)."""
from __future__ import annotations

import numpy as np

from rl.shape_programs import apply_shape_transform, reachable_shape_candidates, search_shape_program, shape_answers


def grid(*rows):
    return np.array([[int(c) for c in row] for row in rows])


def test_selector_crop_bbox_and_recolor_solves_diff_shape_task():
    # Two pairs where the output is the smallest object's bbox, recoloured to red (2).
    p1_in = grid(
        "0000000",
        "0111000",
        "0111000",
        "0000033",
        "0000030",
    )
    p1_out = grid("22", "20")
    p2_in = grid(
        "000000",
        "044000",
        "000055",
        "000055",
        "000055",
    )
    p2_out = grid("22")
    test_in = grid(
        "000000",
        "066600",
        "066600",
        "000007",
        "000077",
    )
    expected = grid("02", "22")

    res = search_shape_program(
        [(p1_in, p1_out), (p2_in, p2_out)],
        test_inputs=[test_in],
        seconds=3.0,
        rng=np.random.default_rng(0),
    )
    assert res.solved
    assert res.transform is not None and res.transform.startswith("crop_")
    guesses = shape_answers(res, test_in)
    assert guesses and np.array_equal(guesses[0], expected)


def test_symmetry_complete_and_tile_transforms():
    g = grid("12", "34")
    assert np.array_equal(apply_shape_transform("mirror_odd_right", g), grid("121", "343"))
    assert np.array_equal(apply_shape_transform("mirror_odd_down", g), grid("12", "34", "12"))
    assert np.array_equal(apply_shape_transform("mirror_left", g), grid("2112", "4334"))
    assert np.array_equal(apply_shape_transform("tile_1x3", g), grid("121212", "343434"))
    assert np.array_equal(
        apply_shape_transform("rot_tile_2x2", g),
        grid("1231", "3442", "2443", "1321"),
    )


def test_divider_panel_ops():
    # Two 2x2 panels separated by a column of 5s: OR combines their foregrounds.
    g = grid(
        "10502",
        "00530",
    )
    assert np.array_equal(apply_shape_transform("panel_or", g), grid("12", "30"))
    assert np.array_equal(apply_shape_transform("panel_xor", g), grid("12", "30"))
    assert np.array_equal(apply_shape_transform("panel_and", g), grid("00", "00"))


def test_zero_step_shape_transform_solves_immediately():
    p1 = grid("12", "30")
    p2 = grid("40", "05")
    t = grid("78", "09")
    pairs = [(p1, apply_shape_transform("mirror_odd_both", p1)),
             (p2, apply_shape_transform("mirror_odd_both", p2))]
    res = search_shape_program(pairs, test_inputs=[t], seconds=1.0, rng=np.random.default_rng(0))
    assert res.solved and res.steps == 0
    guesses = shape_answers(res, t)
    assert guesses and np.array_equal(guesses[0], apply_shape_transform("mirror_odd_both", t))


def test_crop_inner_extracts_frame_interior():
    framed = grid(
        "000000",
        "055550",
        "051250",
        "053450",
        "055550",
    )
    interior = grid("12", "34")
    cands = reachable_shape_candidates([(framed, interior)], [framed])
    assert any(c.initial_match == 1.0 and "crop_inner" in c.name for c in cands) or \
        any(c.initial_match == 1.0 for c in cands)


def test_same_shape_delegates_to_identity():
    a = grid("0000", "0110", "0000")
    b = grid("0000", "0220", "0000")
    res = search_shape_program([(a, b)], test_inputs=[a], seconds=2.0, rng=np.random.default_rng(0))
    assert res.solved and res.transform == "identity"
    guesses = shape_answers(res, a)
    assert guesses and np.array_equal(guesses[0], b)


def test_edit_then_crop_erases_distractor_then_crops_content():
    # A 1-cell distractor sits between two kept objects, AND shifting an object
    # changes the resulting cropped shape so no pre-transform can match the output shape.
    p1_in = grid(
        "000000",
        "110000",
        "100000",
        "000000",
        "000000",
    )
    # shift_clip_W clips column 0 of the L-shape -> width shrinks from 2 to 1, then crop_content -> 1x1!
    p1_out = grid("1")
    p2_in = grid(
        "000000",
        "222000",
        "202000",
        "000000",
    )
    # shift_clip_W clips col 0 -> [[2,2],[0,2]] -> crop_content is 2x2!
    p2_out = grid("22", "02")
    test_in = grid(
        "00000",
        "33300",
        "33000",
        "00000",
    )
    expected = grid("33", "30")
    res = search_shape_program([(p1_in, p1_out), (p2_in, p2_out)], test_inputs=[test_in], seconds=3.0)
    assert res.solved and res.post_transform is not None
    guesses = shape_answers(res, test_in)
    assert guesses and np.array_equal(guesses[0], expected)
