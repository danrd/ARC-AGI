"""Tests for zero-training iterative reactive object policies and residual rules."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from rl.program_env import Action
from rl.reactive_policy import solve_reactive_policy, solve_residual_rules
from rl.rl_module import ProgramRLModule


def _hollow_box(r0: int, c0: int, size: int = 3, color: int = 1, h: int = 11, w: int = 11):
    g = np.zeros((h, w), dtype=int)
    g[r0:r0 + size, c0:c0 + size] = color
    g[r0 + 1:r0 + size - 1, c0 + 1:c0 + size - 1] = 0
    return g


def _solid_box(r0: int, c0: int, size: int = 2, color: int = 1, h: int = 11, w: int = 11):
    g = np.zeros((h, w), dtype=int)
    g[r0:r0 + size, c0:c0 + size] = color
    return g


def test_reactive_policy_variable_length_closed_loop():
    """Variable numbers of hollow boxes across pairs -> closed-loop while policy."""
    def make_pair(hollow_pos, solid_pos):
        inp = np.zeros((11, 11), dtype=int)
        out = np.zeros((11, 11), dtype=int)
        for r, c in hollow_pos:
            b = _hollow_box(r, c, 3, color=1)
            inp[b > 0] = 1
            out[b > 0] = 2
            out[r + 1, c + 1] = 3
        for r, c in solid_pos:
            b = _solid_box(r, c, 2, color=1)
            inp[b > 0] = 1
            out[b > 0] = 1
        return inp, out

    p0 = make_pair([(1, 1)], [(7, 7)])                          # 2 steps
    p1 = make_pair([(0, 0), (5, 5)], [(0, 8)])                  # 4 steps
    p2 = make_pair([(1, 1), (1, 6), (6, 2)], [(8, 8)])          # 6 steps
    te_in, te_out = make_pair([(0, 0), (0, 5), (5, 0), (5, 5)], [(9, 9)])  # 8 steps!

    res = solve_reactive_policy([p0, p1, p2], te_in, seconds=4.0, min_loo_rate=1.0)
    assert res.solved and res.verified
    assert res.loo_rate == 1.0
    assert res.pair_lengths == [2, 4, 6]
    assert res.test_steps == 8
    assert res.test_grid is not None and np.array_equal(res.test_grid, te_out)


def test_reactive_policy_pair_specific_branching_gravity():
    """Different train pairs contain different colours moving in different directions
    (impossible for fixed-sequence ProgramEnv, natural for reactive if/elif)."""
    def pair_gravity(color: int, start_r: int, start_c: int, end_r: int, end_c: int):
        inp = np.zeros((6, 6), dtype=int)
        out = np.zeros((6, 6), dtype=int)
        inp[start_r:start_r + 2, start_c:start_c + 2] = color
        out[end_r:end_r + 2, end_c:end_c + 2] = color
        return inp, out

    # Colour 6 -> gravity_N, Colour 4 -> gravity_S (2 examples of each -> LOO=1.0!)
    pairs = [
        pair_gravity(6, 3, 1, 0, 1),
        pair_gravity(6, 4, 3, 0, 3),
        pair_gravity(4, 1, 2, 4, 2),
        pair_gravity(4, 0, 4, 4, 4),
    ]
    te_in, te_out = pair_gravity(6, 2, 2, 0, 2)

    res = solve_reactive_policy(pairs, te_in, seconds=4.0, min_loo_rate=1.0)
    assert res.solved and res.verified
    assert res.loo_rate == 1.0
    assert res.test_grid is not None and np.array_equal(res.test_grid, te_out)


def test_reactive_policy_legend_key_context():
    """Key object's shape symmetry determines target recolouring of the main object."""
    def make_key_pair(is_sym_ud: bool, shift_c: int):
        inp = np.zeros((8, 8), dtype=int)
        out = np.zeros((8, 8), dtype=int)
        # Main large 3x3 blue block
        inp[1:4, shift_c:shift_c + 3] = 1
        target_col = 2 if is_sym_ud else 3
        out[1:4, shift_c:shift_c + 3] = target_col
        # Small 3-cell key object in bottom row (symmetric vs top-heavy L)
        if is_sym_ud:
            inp[6, 1:4] = 5  # horizontal 1x3 line -> sym_ud=True
        else:
            inp[5, 1:3] = 5  # 2 cells on top, 1 on bottom -> sym_ud=False
            inp[6, 1] = 5
        return inp, out

    pairs = [
        make_key_pair(True, 1),
        make_key_pair(True, 4),
        make_key_pair(True, 2),
        make_key_pair(False, 2),
        make_key_pair(False, 4),
        make_key_pair(False, 1),
    ]
    te_in, te_out = make_key_pair(False, 3)

    res = solve_reactive_policy(pairs, te_in, seconds=4.0, min_loo_rate=1.0)
    assert res.solved and res.verified
    assert res.loo_rate == 1.0
    assert res.test_grid is not None and np.array_equal(res.test_grid, te_out)


def test_residual_rules_after_rl_prefix():
    """1-step RL prefix (`erase` smallest) + residual `rule_search` recolouring."""
    def make_pair(n_big_row: int):
        inp = np.zeros((5, 5), dtype=int)
        out = np.zeros((5, 5), dtype=int)
        # Small noise dot at (4, 4) -> erased by RL prefix
        inp[4, 4] = 1
        # Big 2x2 block of colour 2 -> stays 2 except right-edge cells turn 3
        inp[n_big_row:n_big_row + 2, 1:3] = 2
        out[n_big_row:n_big_row + 2, 1] = 2
        out[n_big_row:n_big_row + 2, 2] = 3
        return inp, out

    pairs = [make_pair(0), make_pair(1), make_pair(2)]
    te_in, te_out = make_pair(0)
    prefix = [Action(name="erase", level=1, first="smallest", second=None)]

    res = solve_residual_rules(pairs, te_in, transform="identity", actions=prefix, seconds=3.0, min_loo_rate=1.0)
    assert res.solved and res.verified
    assert res.loo_rate == 1.0
    assert res.test_grid is not None and np.array_equal(res.test_grid, te_out)


def test_program_rl_module_falls_back_to_reactive_policy():
    """ProgramRLModule seamlessly falls back to Stage 2 reactive policy on branching tasks."""
    def pair_gravity(color: int, start_r: int, start_c: int, end_r: int, end_c: int):
        inp = np.zeros((5, 5), dtype=int)
        out = np.zeros((5, 5), dtype=int)
        inp[start_r:start_r + 2, start_c:start_c + 2] = color
        out[end_r:end_r + 2, end_c:end_c + 2] = color
        return inp, out

    subtasks = [
        SimpleNamespace(train_inp=i, train_out=o)
        for i, o in [
            pair_gravity(6, 2, 0, 0, 0),
            pair_gravity(6, 3, 2, 0, 2),
            pair_gravity(4, 0, 1, 3, 1),
            pair_gravity(4, 1, 3, 3, 3),
        ]
    ]
    te_in, te_out = pair_gravity(4, 0, 0, 3, 0)
    task = SimpleNamespace(subtasks=subtasks, test_subtask=SimpleNamespace(train_inp=te_in))

    out = ProgramRLModule(seconds=1.0, max_steps=2, prior_path=None).solve(task)
    assert out["rl_verified"] is True
    assert out["module_results"]["stage"] == "reactive_policy"
    assert out["solution"] is not None and np.array_equal(out["solution"], te_out)


def test_reactive_policy_relational_holes_legend_and_cascade_erase():
    """Variable-colour hole-count legend separated by a full-span divider:
    grey objects match legend colours by hole count, unmatched grey objects erase."""
    def make_pair(col_h0: int, col_h1: int, include_h0_legend: bool = True):
        inp = np.zeros((11, 12), dtype=int)
        # Full-span divider bar of colour 1 at row 4
        inp[4, :] = 1
        # Legend above divider (rows 0..3): 0-hole solid 2x2 and 1-hole 3x3 ring
        if include_h0_legend:
            inp[1:3, 1:3] = col_h0
        inp[0:3, 5:8] = col_h1
        inp[1, 6] = 0
        # Target grey (5) objects below divider: 0-hole, 1-hole, and 2-hole (unmatched -> erased)
        inp[6:8, 1:3] = 5
        inp[6:9, 4:7] = 5
        inp[7, 5] = 0
        inp[6:11, 8:11] = 5
        inp[7, 9] = 0
        inp[9, 9] = 0
        out = inp.copy()
        out[6:8, 1:3] = col_h0 if include_h0_legend else 0
        out[6:9, 4:7] = np.where(inp[6:9, 4:7] == 5, col_h1, 0)
        out[6:11, 8:11] = 0
        return inp, out

    pairs = [make_pair(2, 3, True), make_pair(4, 6, True)]
    te_in, te_out = make_pair(7, 8, False)

    res = solve_reactive_policy(pairs, te_in, seconds=4.0, min_loo_rate=1.0)
    assert res.solved and res.verified and res.loo_rate == 1.0
    assert res.test_grid is not None and np.array_equal(res.test_grid, te_out)


def test_reactive_policy_spatial_dock_extend_and_hollow():
    """Verify general spatial Core Knowledge primitives: `dock_aligned_diff`, `connect_same_col`,
    `extend_E`, `fill_bbox`, and `hollow_interior`."""
    from rl.reactive_policy import apply_obj_action
    from symbolic.selectors import pieces_of

    # 1. dock_aligned_diff slides a small block until touching an aligned different-colour wall
    g = np.zeros((5, 7), dtype=int)
    g[2, 1] = 2
    g[1:4, 5] = 4
    pcs = pieces_of(g, 0, 2)
    p2_idx = next(i for i, p in enumerate(pcs) if g[p.coords[0]] == 2)
    docked = apply_obj_action(g, pcs[p2_idx], "dock_aligned_diff", 0, pieces=pcs, piece_idx=p2_idx)
    assert docked is not None and docked[2, 4] == 2 and docked[2, 1] == 0

    # 2. connect_same_col bridges two aligned same-colour markers with clear bg gap
    g2 = np.zeros((5, 6), dtype=int)
    g2[2, 1] = 3
    g2[2, 4] = 3
    pcs2 = pieces_of(g2, 0, 2)
    bridged = apply_obj_action(g2, pcs2[0], "connect_same_col", 0, pieces=pcs2, piece_idx=0)
    assert bridged is not None and np.all(bridged[2, 1:5] == 3)

    # 3. fill_bbox -> hollow_interior round-trip on an L-shape / solid 3x3 block
    g3 = np.zeros((5, 5), dtype=int)
    g3[1:4, 1:4] = 6
    pcs3 = pieces_of(g3, 0, 2)
    hollowed = apply_obj_action(g3, pcs3[0], "hollow_interior", 0, pieces=pcs3, piece_idx=0)
    assert hollowed is not None and hollowed[2, 2] == 0 and hollowed[1, 1] == 6
    pcs_h = pieces_of(hollowed, 0, 2)
    refilled = apply_obj_action(hollowed, pcs_h[0], "fill_bbox", 0, pieces=pcs_h, piece_idx=0)
    assert refilled is not None and np.array_equal(refilled, g3)


def test_reactive_policy_input_aware_restore_orig():
    """Input-aware `solve_reactive_policy` selectively restores over-modified objects by size."""
    def make_case(orig_col: int, bad_col: int):
        orig = np.zeros((7, 7), dtype=int)
        orig[1:3, 1:3] = orig_col  # 2x2 block: should stay recoloured
        orig[5, 5] = orig_col      # 1x1 dot: LLM wrongly recoloured -> restore_orig!
        mid = np.where(orig == orig_col, bad_col, orig)
        tgt = mid.copy()
        tgt[5, 5] = orig_col
        return orig, mid, tgt

    cases = [make_case(3, 8), make_case(4, 8), make_case(5, 8)]
    te_orig, te_mid, te_tgt = make_case(6, 8)
    res = solve_reactive_policy(
        [(m, y) for _, m, y in cases],
        te_mid,
        seconds=1.5,
        min_loo_rate=1.0,
        orig_inputs=[x for x, _, _ in cases],
        orig_test=te_orig,
    )
    assert res.solved and res.verified and res.loo_rate == 1.0
    assert any("restore_orig" in step for step in res.program)
    assert res.test_grid is not None and np.array_equal(res.test_grid, te_tgt)


def test_reactive_policy_legend_fillholes_by_kv_arc2_dbff022c():
    """General D4-equivariant `fillholes_by_kv` solves ARC-2 `dbff022c` purely on CPU (3/3 LOO)."""
    from data.datasets.splits import load_split

    ch2, sol2 = load_split("evaluation", "ARC2")
    pairs = [(np.asarray(p["input"], int), np.asarray(p["output"], int)) for p in ch2["dbff022c"]["train"]]
    tin = np.asarray(ch2["dbff022c"]["test"][0]["input"], int)
    tgt = np.asarray(sol2["dbff022c"][0], int)
    res = solve_reactive_policy(pairs, tin, seconds=2.5, min_loo_rate=0.75)
    assert res.solved and res.verified and res.loo_rate == 1.0
    assert res.test_grid is not None and np.array_equal(res.test_grid, tgt)
