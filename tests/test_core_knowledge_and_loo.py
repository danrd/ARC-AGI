"""Tests for shared Core Knowledge transforms, src-over-abs rule prior, LOO rules,
MacroBank experience evolution, and zero-training task_diff_prior."""
from __future__ import annotations

import numpy as np

from rl.program_env import ProgramEnv
from rl.program_search import best_first_search
from rl.shape_programs import EXTRA_SHAPE_TRANSFORMS, WHOLE_GRID_NAMES, apply_shape_transform
from rl.zero_shot_prior import task_diff_prior
from symbolic import rule_search as rs
from symbolic import transformed_rules as tr
from symbolic.grid_transforms import ALL_TRANSFORMS, EXTENDED_TRANSFORMS, TRANSFORMS, transformed
from symbolic.macro_bank import MacroBank


def test_shared_core_knowledge_transforms_and_composition():
    # rl/shape_programs and symbolic/grid_transforms share the exact same transform registry.
    assert EXTRA_SHAPE_TRANSFORMS is EXTENDED_TRANSFORMS
    assert set(WHOLE_GRID_NAMES) == set(ALL_TRANSFORMS) - {"identity"}
    assert set(TRANSFORMS) < set(ALL_TRANSFORMS)

    # 2-step "a->b" composition works identically through both entry points.
    grid = np.array([
        [0, 0, 0, 0],
        [0, 1, 2, 0],
        [0, 3, 4, 0],
        [0, 0, 0, 0],
    ])
    expected = np.rot90(np.array([[1, 2], [3, 4]]), 1)
    assert np.array_equal(transformed("crop_content->rot90", grid), expected)
    assert np.array_equal(apply_shape_transform("crop_content->rot90", grid), expected)


def test_src_role_preferred_over_abs_literal_and_compose_d4_with_loo():
    # 1. Relational role `src:` beats literal `abs:` when both match every training pair.
    assert rs.label_cost("src:nearest_left") < rs.label_cost("abs:2")

    def recolour_from_left(col):
        g = np.zeros((3, 4), dtype=int)
        g[1, 0] = col
        out = g.copy()
        out[1, 1] = col
        return {"input": g, "output": out}

    # Even when all training pairs share the same colour 3, `src:*` strictly beats `abs:3`!
    train_same_col = [recolour_from_left(3), recolour_from_left(3)]
    rules_same = rs.search(train_same_col, "core")
    assert rules_same and "src:" in rules_same[0].describe() and "abs:" not in rules_same[0].describe()

    # With two distinct colours on train, both the condition and `src:` role transfer to unseen colour 7!
    train_two_col = [recolour_from_left(3), recolour_from_left(5)]
    rules = rs.search(train_two_col, "core")
    assert rules and "src:" in rules[0].describe()
    test_new_col = recolour_from_left(7)
    assert np.array_equal(rules[0].apply(test_new_col["input"]), test_new_col["output"])

    # 2. 2-step `crop_content->rot90` solved and verified with LOO == 1.0!
    def cropped_rot(seed):
        rng = np.random.default_rng(seed)
        patch = rng.integers(1, 5, (2, 3))
        g = np.zeros((5, 6), dtype=int)
        g[1:3, 2:5] = patch
        return {"input": g, "output": np.rot90(patch, 1)}

    train_rot = [cropped_rot(1), cropped_rot(2), cropped_rot(3)]
    test_rot = cropped_rot(9)
    verified = tr.checked_candidates(
        train_rot, test_rot["input"], ("core",), extended=True, compose_d4=True,
    )
    assert verified and verified[0].transform == "crop_content->rot90" and verified[0].loo_rate == 1.0
    guesses = tr.attempts(verified, tries=1)
    assert guesses and np.array_equal(guesses[0], test_rot["output"])


def test_macro_bank_promotion_and_roundtrip(tmp_path):
    bank = MacroBank()
    assert bank.top_grid_macros() == [] and bank.family_boosts() == {}

    # Single-step transform or failed LOO is NOT promoted.
    assert not bank.record_grid_macro("rot90", cost=1.0, loo_rate=1.0)
    assert not bank.record_grid_macro("crop_content->rot90", cost=2.0, loo_rate=0.5)
    assert bank.record_grid_macro("crop_content->rot90", cost=2.0, loo_rate=1.0)
    assert bank.record_grid_macro("crop_content->rot90", cost=2.0, loo_rate=1.0)
    assert bank.top_grid_macros() == ["crop_content->rot90"]

    # Non-general or 1-step RL program is NOT promoted.
    assert not bank.record_program_macro([("recolor", 1, "all", None)], mdl=1.15, general_ok=True)
    assert not bank.record_program_macro(
        [("recolor", 1, "left", None), ("erase", 1, "right", None)], mdl=3.5, general_ok=False,
    )
    assert bank.record_program_macro(
        [("recolor", 1, "with_hole", None), ("stroke_halo8", 3, "all", None)], mdl=2.5, general_ok=True,
    )
    boosts = bank.family_boosts()
    assert boosts["recolor"] > 1.0 and boosts["stroke_halo8"] > 1.0

    # Round-trip JSON persistence.
    p = tmp_path / "bank.json"
    bank.save(p)
    reloaded = MacroBank.load(p)
    assert reloaded.top_grid_macros() == ["crop_content->rot90"]
    assert reloaded.family_boosts() == boosts


def test_zero_shot_task_diff_prior_guides_search_without_training():
    # Pure deletion task boosts 'erase' over 'recolor'.
    inp = np.array([[0, 1, 0, 2, 0], [0, 1, 0, 0, 0]])
    tgt = np.array([[0, 0, 0, 2, 0], [0, 0, 0, 0, 0]])
    env_del = ProgramEnv([(inp, tgt)], names=["erase", "red_recolor", "green_stroke_halo4"], max_steps=2)
    prior_del = task_diff_prior(env_del, env_del.start())
    assert prior_del.family["erase"] > prior_del.family["recolor"]
    assert prior_del.wording_score((1, "all")) > prior_del.wording_score((1, "bottom"))

    # Pure recolouring task boosts 'recolor' and solves cleanly via best_first_search with zero training.
    inp2 = np.array([[0, 1, 0, 1, 0]])
    tgt2 = np.array([[0, 3, 0, 3, 0]])
    env_rec = ProgramEnv([(inp2, tgt2)], names=["erase", "green_recolor", "red_recolor"], max_steps=2)
    prior_rec = task_diff_prior(env_rec, env_rec.start())
    assert prior_rec.family["recolor"] > prior_rec.family["erase"]
    assert prior_rec.name_prior("green_recolor") > prior_rec.name_prior("red_recolor")

    found = best_first_search(env_rec, steps=50, prior_fn=task_diff_prior, rng=np.random.default_rng(0))
    assert found.solved and len(found.program) == 1 and found.program[0].name == "green_recolor"


def test_object_transitions_detect_shift_copy_turn_and_contextual_recolor():
    from rl.shape_programs import promote_shape_solution, search_shape_program
    from symbolic.object_transitions import analyze_object_transitions

    # 1. Translated object moving East -> moved_frac == 1.0 and direction_weights['E'] > direction_weights['W'].
    inp_s = np.zeros((5, 7), dtype=int)
    inp_s[1:3, 1:3] = 2
    out_s = np.zeros((5, 7), dtype=int)
    out_s[1:3, 4:6] = 2
    tr_s = analyze_object_transitions([(inp_s, out_s)], backgrounds=[0])
    assert tr_s.moved_frac == 1.0 and tr_s.direction_weights["E"] > tr_s.direction_weights["W"]
    env_s = ProgramEnv([(inp_s, out_s)], names=["shift_object_E", "shift_object_W", "erase"], max_steps=2)
    prior_s = task_diff_prior(env_s, env_s.start())
    assert prior_s.family["shift_object"] > prior_s.family["erase"]
    assert prior_s.name_prior("shift_object_E") > prior_s.name_prior("shift_object_W")

    # 2. Copied object (original stays + duplicate appears elsewhere) -> copied_frac > 0 boosts copy_over.
    inp_c = np.zeros((6, 8), dtype=int)
    inp_c[1:3, 1:3] = 3
    out_c = inp_c.copy()
    out_c[3:5, 5:7] = 3
    tr_c = analyze_object_transitions([(inp_c, out_c)], backgrounds=[0])
    assert tr_c.copied_frac > 0.0
    env_c = ProgramEnv([(inp_c, out_c)], names=["copy_over", "erase", "red_recolor"], max_steps=2)
    prior_c = task_diff_prior(env_c, env_c.start())
    assert prior_c.family["copy_over"] > prior_c.family["erase"]

    # 3. Contextual recolour (same input colour 1 -> both 2 and 3 in place) -> contextual_recolor == 1.0.
    inp_r = np.zeros((5, 7), dtype=int)
    inp_r[1, 1:3] = 1
    inp_r[3, 4:6] = 1
    out_r = np.zeros((5, 7), dtype=int)
    out_r[1, 1:3] = 2
    out_r[3, 4:6] = 3
    tr_r = analyze_object_transitions([(inp_r, out_r)], backgrounds=[0])
    assert tr_r.recolored_frac == 1.0 and tr_r.contextual_recolor == 1.0
    env_r = ProgramEnv([(inp_r, out_r)], names=["recolor_by_nearest", "red_recolor", "erase"], max_steps=2, copies=True)
    prior_r = task_diff_prior(env_r, env_r.start())
    assert prior_r.family["recolor_by_nearest"] > prior_r.family["recolor"]

    # 4. MacroBank integrates seamlessly with search_shape_program + promote_shape_solution.
    bank = MacroBank()
    bank.record_grid_macro("crop_content->rot90", cost=2.0, loo_rate=1.0)
    p_in = np.zeros((5, 6), dtype=int)
    p_in[1:3, 2:5] = np.array([[1, 2, 3], [4, 5, 6]])
    p_out = np.rot90(np.array([[1, 2, 3], [4, 5, 6]]), 1)
    res = search_shape_program([(p_in, p_out)], test_inputs=[p_in], seconds=1.0, bank=bank)
    assert res.solved and res.transform == "crop_content->rot90"
    assert promote_shape_solution(bank, res) and bank.grid_macros["crop_content->rot90"].hits == 2

    # 5. Executable program macro chunk solves a colour-shifted 2-step task directly in <= 12 steps.
    m_in = np.array([[0, 0, 0, 0, 0], [0, 1, 1, 1, 0], [0, 1, 0, 1, 0], [0, 1, 1, 1, 0], [0, 0, 0, 0, 0]])
    m_out = np.array([[0, 0, 0, 0, 0], [0, 3, 3, 3, 0], [0, 3, 4, 3, 0], [0, 3, 3, 3, 0], [0, 0, 0, 0, 0]])
    bank2 = MacroBank()
    bank2.record_program_macro(
        [("recolor", 2, "all", None), ("recolor", "enclosed", "all", None)],
        mdl=2.2, general_ok=True,
    )
    sf = search_shape_program([(m_in, m_out)], test_inputs=[m_in], seconds=1.0, max_steps=2, bank=bank2)
    assert sf.solved and sf.steps <= 12

    # 6. Stage-2 reactive MacroBank promotion, colour-abstraction, and serialization round-trip.
    bank3 = MacroBank()
    assert bank3.record_reactive_macro(
        ["recolor_8", "contour_2", "fillholes_6"], ["has_hole", "col==2"], mdl=3.5, loo_rate=1.0,
    )
    assert bank3.reactive_action_boosts()["recolor"] > 1.0
    assert "has_hole" in bank3.reactive_predicate_discounts()
    assert "col==" not in bank3.reactive_predicate_discounts()
    restored = MacroBank.from_dict(bank3.to_dict())
    assert len(restored.reactive_macros) == 1

