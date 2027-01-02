"""Tests for zero-training iterative coordinate / cellular RL (`rl.cellular_rl`)."""
from types import SimpleNamespace

import numpy as np

from rl.cellular_rl import solve_cellular_policy
from rl.rl_module import ProgramRLModule


def test_cellular_rl_colour_free_room_flood_fill_generalizes_to_unseen_colour():
    """Enclosed room seeded with an unseen ink colour floods cleanly via `adopt_4nb_nonwall`."""
    def make_room(seed_col: int):
        inp = np.zeros((7, 7), dtype=int)
        inp[1:6, 1:6] = 5  # wall frame
        inp[2:5, 2:5] = 0  # interior room
        inp[2, 2] = seed_col
        out = inp.copy()
        out[2:5, 2:5] = seed_col
        return inp, out

    pairs = [make_room(2), make_room(3), make_room(4)]
    te_in, te_out = make_room(8)  # unseen colour on test!
    res = solve_cellular_policy(pairs, te_in, seconds=1.5, min_loo_rate=1.0)
    assert res.solved and res.verified and res.loo_rate == 1.0
    assert res.test_grid is not None and np.array_equal(res.test_grid, te_out)
    assert res.test_steps >= 2


def test_cellular_rl_collinear_ray_bridge_and_program_rl_integration():
    """Verify `adopt_between_ray` directly and `ProgramRLModule` Stage-2b fallback on an enclosed flood-fill."""
    def make_bridge(c1: int, c2: int):
        inp = np.zeros((6, 6), dtype=int)
        inp[1, 1] = inp[1, 4] = c1
        inp[4, 2] = inp[4, 5] = c2
        out = inp.copy()
        out[1, 1:5] = c1
        out[4, 2:6] = c2
        return inp, out

    br_pairs = [make_bridge(2, 3), make_bridge(4, 6)]
    br_in, br_out = make_bridge(7, 8)
    br_res = solve_cellular_policy(br_pairs, br_in, seconds=1.5, min_loo_rate=1.0)
    assert br_res.solved and br_res.verified and br_res.test_grid is not None
    assert np.array_equal(br_res.test_grid, br_out)

    # Multi-step room flood-fill cannot be closed in 1 step by ProgramEnv -> falls through to cellular_policy
    def make_room(seed_col: int):
        inp = np.zeros((7, 7), dtype=int)
        inp[1:6, 1:6] = 5
        inp[2:5, 2:5] = 0
        inp[2, 2] = seed_col
        out = inp.copy()
        out[2:5, 2:5] = seed_col
        return inp, out

    pairs = [make_room(2), make_room(3), make_room(4)]
    te_in, te_out = make_room(8)
    subtasks = [SimpleNamespace(train_inp=i, train_out=o) for i, o in pairs]
    task = SimpleNamespace(subtasks=subtasks, test_subtask=SimpleNamespace(train_inp=te_in))

    out = ProgramRLModule(seconds=0.3, max_steps=1, prior_path=None, enable_reactive=False).solve(task)
    assert out["rl_verified"] is True
    assert out["module_results"]["stage"] == "cellular_policy"
    assert out["solution"] is not None and np.array_equal(out["solution"], te_out)


def test_cellular_rl_input_aware_restore_orig_guard():
    """Input-aware residual completion restores protected original dots overwritten by an LLM draft."""
    def make_case(fill_col: int):
        orig = np.zeros((7, 7), dtype=int)
        orig[1:6, 1:6] = 2
        orig[2:5, 2:5] = 0
        orig[3, 3] = 2  # protected centre dot!
        # Upstream LLM filled entire interior, accidentally overwriting centre dot `2`
        mid = orig.copy()
        mid[2:5, 2:5] = fill_col
        tgt = mid.copy()
        tgt[3, 3] = 2
        return orig, mid, tgt

    cases = [make_case(8), make_case(4), make_case(3)]
    te_orig, te_mid, te_tgt = make_case(6)
    res = solve_cellular_policy(
        [(m, y) for _, m, y in cases],
        te_mid,
        seconds=1.0,
        min_loo_rate=1.0,
        orig_inputs=[x for x, _, _ in cases],
        orig_test=te_orig,
    )
    assert res.solved and res.verified and res.loo_rate == 1.0
    assert any("restore_orig" in step for step in res.program)
    assert res.test_grid is not None and np.array_equal(res.test_grid, te_tgt)
