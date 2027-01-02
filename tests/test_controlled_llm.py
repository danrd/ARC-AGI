"""Unit tests for the controlled, non-reasoning multi-step LLM protocol."""
from __future__ import annotations

import numpy as np
import pytest

from orchestration.controlled_llm import (
    ControlledConfig,
    ResidualPrefix,
    apply_patch,
    extract_residual_prefix,
    format_grid_compact,
    format_grid_diff,
    format_invariants_contract,
    is_sparse_patch_eligible,
    make_runner_ask_fn,
    parse_patch,
    parse_reply,
    run_controlled_protocol,
)
from rl.program_env import Action, ProgramEnv
from rl.program_search import Found
from rl.shape_programs import ShapeFound


def _sparse_task():
    """8x8 same-shape task where only 2 cells change per pair (eligible for PATCH)."""
    pairs = []
    for r in (1, 3, 5):
        inp = np.zeros((8, 8), dtype=int)
        inp[r, 1] = 2
        out = inp.copy()
        out[r, 2] = 3
        out[r, 3] = 3
        pairs.append((inp, out))
    test_in = np.zeros((8, 8), dtype=int)
    test_in[6, 1] = 2
    test_out = test_in.copy()
    test_out[6, 2] = 3
    test_out[6, 3] = 3
    return pairs, test_in, test_out


def test_invariants_contract_is_compact_and_accurate():
    pairs, test_in, _ = _sparse_task()
    contract = format_invariants_contract(pairs, test_in)
    lines = [line for line in contract.splitlines() if line.strip()]
    assert 2 <= len(lines) <= 5
    assert "8x8" in contract
    assert "{3}" in contract


def test_sparse_patch_eligibility_and_parsing():
    pairs, test_in, test_out = _sparse_task()
    assert is_sparse_patch_eligible(pairs)
    # Small 3x3 grid is NOT sparse-patch eligible.
    small = [(np.zeros((3, 3), dtype=int), np.ones((3, 3), dtype=int))]
    assert not is_sparse_patch_eligible(small)

    # Parse single cells, single-row ranges, and full rectangles, ignoring prose before PATCH:
    edits_cell = parse_patch("PATCH:\n(7, 3) = 3\n(7, 4) -> 3\n", (8, 8))
    assert edits_cell == [(6, 6, 2, 2, 3), (6, 6, 3, 3, 3)]
    assert np.array_equal(apply_patch(test_in, edits_cell), test_out)

    edits_line = parse_patch("Let's apply.\nPATCH:\n(7, 3..4) = 3\n", (8, 8))
    assert edits_line == [(6, 6, 2, 3, 3)]
    assert np.array_equal(apply_patch(test_in, edits_line), test_out)

    edits_rect = parse_patch("Intro\nPATCH:\n(7..7, 3..4) = 3\n(99, 99) = 5\n", (8, 8))
    assert edits_rect == [(6, 6, 2, 3, 3)]
    assert np.array_equal(apply_patch(test_in, edits_rect), test_out)

    # parse_reply falls back cleanly to full grid if no PATCH block is present.
    full_reply = f"Done:\n{format_grid_compact(test_out)}"
    grid, mode = parse_reply(full_reply, base_grid=test_in, allow_patch=True)
    assert mode == "grid" and grid is not None and np.array_equal(grid, test_out)


def test_format_grid_diff():
    exp = np.array([[0, 1], [2, 3]])
    ok, acc, msg = format_grid_diff(exp.copy(), exp)
    assert ok and acc == 1.0 and "Exact match" in msg

    ok2, acc2, msg2 = format_grid_diff(np.array([[0, 1], [2, 9]]), exp)
    assert not ok2 and acc2 == 0.75 and "(2,2): got 9, expected 3" in msg2

    ok3, acc3, msg3 = format_grid_diff(np.zeros((3, 3), dtype=int), exp)
    assert not ok3 and acc3 == 0.0 and "Shape mismatch" in msg3

    ok4, acc4, msg4 = format_grid_diff(None, exp)
    assert not ok4 and acc4 == 0.0 and "could not be parsed" in msg4


def test_extract_residual_prefix_safety_gates():
    # Clean 1-step monotone prefix closing 75% of cells on every pair -> accepted.
    inp1 = np.array([[0, 1, 0, 2, 0]])
    tgt1 = np.array([[0, 3, 0, 4, 0]])
    inp2 = np.array([[0, 1, 1, 0, 2]])
    tgt2 = np.array([[0, 3, 3, 0, 4]])
    # Wait: make 1-step green_part_recolor_blue fix 2/3 or 3/4 cells cleanly without breaking any cell.
    inp1 = np.array([[0, 1, 1, 1, 0, 2, 0]])
    tgt1 = np.array([[0, 3, 3, 3, 0, 4, 0]])
    inp2 = np.array([[0, 2, 0, 1, 1, 1, 0]])
    tgt2 = np.array([[0, 4, 0, 3, 3, 3, 0]])
    test_in = np.array([[0, 1, 1, 0, 2, 0, 0]])
    env = ProgramEnv([(inp1, tgt1), (inp2, tgt2)], names=["green_part_recolor_blue"], max_steps=2)
    p0 = env.start()
    act = Action("green_part_recolor_blue", 1, "all")
    p1 = env.apply(p0, act)
    assert p1 is not None
    sf = ShapeFound(
        solved=False, transform="identity", synonyms=["identity"],
        found=Found(solved=False, path=[(p0, act)], closeness=0.75, steps=10, seconds=0.1),
        env=env, closeness=0.75, steps=10, seconds=0.1,
    )
    prefix = extract_residual_prefix([(inp1, tgt1), (inp2, tgt2)], test_in, sf, min_closeness=0.65)
    assert prefix is not None
    assert prefix.closeness == 0.75
    assert np.array_equal(prefix.train_pairs[0][0], np.array([[0, 3, 3, 3, 0, 2, 0]]))
    assert np.array_equal(prefix.test_input, np.array([[0, 3, 3, 0, 2, 0, 0]]))

    # Lossy crop_* transform must be rejected.
    sf_crop = ShapeFound(solved=False, transform="crop_bbox:1:largest", closeness=0.90)
    assert extract_residual_prefix([(inp1, tgt1), (inp2, tgt2)], test_in, sf_crop) is None

    # Brittle selector must be rejected even if closeness >= 0.65.
    act_brittle = Action("green_part_recolor_blue", 1, "largest")
    sf_brittle = ShapeFound(
        solved=False, transform="identity",
        found=Found(solved=False, path=[(p0, act_brittle)], closeness=0.75),
        env=env, closeness=0.75,
    )
    assert extract_residual_prefix([(inp1, tgt1), (inp2, tgt2)], test_in, sf_brittle) is None


def test_controlled_protocol_arms_and_revision_repair_flows():
    pairs, test_in, test_out = _sparse_task()

    # 1. baseline_1pass
    res_base = run_controlled_protocol(
        pairs, test_in,
        ask_fn=lambda p, mt: format_grid_compact(test_out),
        config=ControlledConfig(arm="baseline_1pass"),
    )
    assert res_base.calls == 1 and res_base.invariants_ok
    assert res_base.grid is not None and np.array_equal(res_base.grid, test_out)

    # 2. induce_apply with strong invariant violation -> triggers targeted repair
    bad_shape = "3,3:\n1 000\n2 000\n3 000\n"
    replies_b = iter(["1. Keep 2.\n2. Paint 3 twice to the right.\n3. Row 7 cols 2-3.", bad_shape, format_grid_compact(test_out)])
    res_b = run_controlled_protocol(
        pairs, test_in,
        ask_fn=lambda p, mt: next(replies_b),
        config=ControlledConfig(arm="induce_apply"),
    )
    assert res_b.calls == 3
    assert [s.stage for s in res_b.trace] == ["induce", "apply_test", "repair_test"]
    assert res_b.invariants_ok and res_b.grid is not None and np.array_equal(res_b.grid, test_out)

    # 3. controlled_full: train check FAILS -> triggers REVISE with exact diff -> APPLY_TEST succeeds via PATCH
    wrong_train_patch = "PATCH:\n(6, 3) = 3\n"  # misses (6, 4) = 3 on train[-1] (r=5 -> 1-indexed row 6, cols 3-4)
    seen_prompts = []

    def fake_ask_c(prompt: str, max_tokens: int) -> str:
        seen_prompts.append((prompt, max_tokens))
        idx = len(seen_prompts)
        if idx == 1:
            return "1. Keep 2.\n2. Paint 1 cell right of 2 with 3.\n3. Apply to test."
        if idx == 2:
            return wrong_train_patch
        if idx == 3:
            assert "(6,4): got 0, expected 3" in prompt
            return "1. Keep 2.\n2. Paint 2 cells right of 2 with 3.\n3. Apply to test."
        return "PATCH:\n(7, 3) = 3\n(7, 4) = 3\n"

    res_c = run_controlled_protocol(
        pairs, test_in, ask_fn=fake_ask_c, config=ControlledConfig(arm="controlled_full"),
    )
    assert res_c.used_patch_format and res_c.parse_mode == "patch"
    assert not res_c.train_check_passed and res_c.train_check_accuracy == pytest.approx(63 / 64, abs=1e-3)
    assert res_c.revised_hypothesis is not None
    assert [s.stage for s in res_c.trace] == ["induce", "verify_train", "revise", "apply_test"]
    assert res_c.grid is not None and np.array_equal(res_c.grid, test_out)

    # 4. controlled_full: train check PASSES -> skips REVISE (only 3 calls total)
    replies_pass = iter([
        "1. Keep 2.\n2. Paint 2 cells right of 2 with 3.\n3. Row 7 cols 3-4.",
        "PATCH:\n(6, 3) = 3\n(6, 4) = 3\n",
        "PATCH:\n(7, 3..4) = 3\n",
    ])
    res_pass = run_controlled_protocol(
        pairs, test_in, ask_fn=lambda p, mt: next(replies_pass),
        config=ControlledConfig(arm="controlled_full"),
    )
    assert res_pass.train_check_passed and res_pass.calls == 3 and res_pass.revised_hypothesis is None
    assert res_pass.grid is not None and np.array_equal(res_pass.grid, test_out)

    # 5. residual_controlled uses the supplied ResidualPrefix grids
    mid_pairs = [(out.copy(), out.copy()) for _, out in pairs]
    # Change 1 cell on mid_pairs so sparse_patch still applies
    for i, (m, _) in enumerate(mid_pairs):
        m[0, 0] = 9
    mid_test = test_out.copy()
    mid_test[0, 0] = 9
    prefix = ResidualPrefix(
        transform="identity", program=["step1"], closeness=0.85,
        train_pairs=mid_pairs, test_input=mid_test, description="Already closed 85%.",
    )
    replies_d = iter(["Rule: change (1,1) to 0.", "PATCH:\n(1, 1) = 0\n", "PATCH:\n(1, 1) = 0\n"])
    res_d = run_controlled_protocol(
        pairs, test_in, ask_fn=lambda p, mt: next(replies_d),
        config=ControlledConfig(arm="residual_controlled"), residual=prefix,
    )
    assert res_d.used_residual and res_d.train_check_passed
    assert res_d.grid is not None and np.array_equal(res_d.grid, test_out)


def test_make_runner_ask_fn_restores_max_tokens_on_error():
    class FakeRunner:
        def __init__(self):
            self.generation_kwargs = {"max_tokens": 1200, "temperature": 0.0}
            self.seen = []

        def generate(self, prompt: str) -> str:
            self.seen.append(self.generation_kwargs["max_tokens"])
            if prompt == "boom":
                raise RuntimeError("fail")
            return "ok"

    runner = FakeRunner()
    ask = make_runner_ask_fn(runner)
    assert ask("hi", 300) == "ok"
    assert runner.generation_kwargs["max_tokens"] == 1200
    with pytest.raises(RuntimeError):
        ask("boom", 450)
    assert runner.generation_kwargs["max_tokens"] == 1200
    assert runner.seen == [300, 450]


def test_controlled_llm_eval_script_resume_and_kaggle_jobs(tmp_path):
    from scripts import controlled_llm_eval as ev
    from scripts import kaggle_worker as kw

    # 1. Both Kaggle job configs load cleanly and expand placeholders without errors.
    for job_name in ("controlled_llm_arc1", "controlled_llm_arc2"):
        steps = kw.load_job(job_name)
        assert len(steps) == 1
        cmd = kw.train_command(job_name, steps[0], shard=0, shards=2)
        assert "scripts/controlled_llm_eval.py" in cmd
        assert any(part.endswith(f"{job_name}_ab_0.jsonl") for part in cmd)

    # 2. evaluate_arms writes JSONL, resumes cleanly without duplicating (task, arm), and summarises.
    out = tmp_path / "ab.jsonl"
    ids, tags = ev.load_task_list("ARC", "evaluation", "data/experiments/controlled_llm_panel.json",
                                  limit=1, shard=0, shards=1)
    assert len(ids) == 1
    calls = []

    def stub_ask(prompt: str, max_tokens: int) -> str:
        calls.append(max_tokens)
        return "1,1:\n1 0\n"

    rows1 = ev.evaluate_arms(
        "ARC", "evaluation", ids, tags, ["baseline_1pass", "induce_apply"], stub_ask, str(out),
    )
    assert len(rows1) == 2
    n_calls_first = len(calls)
    # Second run skips already-completed (task, arm) pairs completely.
    rows2 = ev.evaluate_arms(
        "ARC", "evaluation", ids, tags, ["baseline_1pass", "induce_apply"], stub_ask, str(out),
    )
    assert rows2 == [] and len(calls) == n_calls_first
    report = ev.summarise_report(rows1)
    assert "`baseline_1pass`" in report and "`induce_apply`" in report


def test_code_controlled_sandbox_safety_and_revision_loop():
    from orchestration.controlled_llm import execute_transform_code

    p1 = (np.array([[0, 1], [0, 0]]), np.array([[0, 2], [0, 0]]))
    p2 = (np.array([[1, 0], [1, 0]]), np.array([[2, 0], [2, 0]]))
    te_in = np.array([[0, 1], [1, 0]])
    te_out = np.array([[0, 2], [2, 0]])

    # 1. Disallowed import rejected by AST check
    bad = execute_transform_code("import os\ndef transform(g): return g", [p1, p2], te_in)
    assert not bad.ok and "Disallowed import" in (bad.error or "")

    # 2. Infinite loop stopped cleanly by subprocess timeout
    hung = execute_transform_code("def transform(g):\n while True: pass", [p1], te_in, timeout_s=0.4)
    assert not hung.ok and hung.error == "TimeoutExpired"

    # 3. code_controlled revises buggy attempt 0 using deterministic diff and passes on attempt 1
    replies = iter([
        "```python\ndef transform(grid):\n    return np.where(grid == 1, 3, grid)\n```",
        "```python\ndef transform(grid):\n    return np.where(grid == 1, 2, grid)\n```",
    ])
    res = run_controlled_protocol(
        [p1, p2], te_in, ask_fn=lambda p, mt: next(replies),
        config=ControlledConfig(arm="code_controlled", code_max_revisions=2),
    )
    assert res.train_check_passed and res.invariants_ok and res.calls == 2
    assert res.grid is not None and np.array_equal(res.grid, te_out)


def test_controlled_llm_eval_cascade_skips_when_no_residual(tmp_path):
    from scripts import controlled_llm_eval as ev

    out = tmp_path / "cascade.jsonl"
    ids, tags = ev.load_task_list("ARC", "evaluation", "data/experiments/controlled_llm_panel.json",
                                  limit=1, shard=0, shards=1)

    def stub_ask(prompt: str, max_tokens: int) -> str:
        return "```python\ndef transform(grid):\n    return grid.copy()\n```"

    rows = ev.evaluate_arms(
        "ARC", "evaluation", ids, tags, ["code_controlled", "residual_code"],
        stub_ask, str(out), residual_fn=lambda p, t: None, cascade=True,
    )
    assert len(rows) == 1 and rows[0]["arm"] == "code_controlled"
    assert rows[0]["pred"] is not None


def test_perception_code_injects_object_transitions():
    from orchestration.controlled_llm import format_object_perception

    inp = np.zeros((6, 6), dtype=int)
    inp[1:3, 1:3] = 2
    out = np.zeros((6, 6), dtype=int)
    out[1:3, 1:3] = 5
    perc = format_object_perception([(inp, out)], inp)
    assert "recolored" in perc and "c=2" in perc and "-> c=5" in perc

    seen_prompts = []

    def stub_ask(prompt: str, max_tokens: int) -> str:
        seen_prompts.append(prompt)
        return "```python\ndef transform(grid):\n    return np.where(grid == 2, 5, grid)\n```"

    res = run_controlled_protocol(
        [(inp, out)], inp, ask_fn=stub_ask,
        config=ControlledConfig(arm="perception_code"),
    )
    assert res.train_check_passed and res.grid is not None and np.array_equal(res.grid, out)
    assert "Core Knowledge object perception:" in seen_prompts[0]

    # contrastive_code switches to contrastive perception prompt when attempt 0 scores < 85%
    c_prompts = []
    c_replies = iter([
        "```python\ndef transform(grid):\n    return np.full_like(grid, 9)\n```",  # low acc (<85%)
        "```python\ndef transform(grid):\n    return np.where(grid == 2, 5, grid)\n```",
    ])

    def stub_contrastive(prompt: str, max_tokens: int) -> str:
        c_prompts.append(prompt)
        return next(c_replies)

    cres = run_controlled_protocol(
        [(inp, out)], inp, ask_fn=stub_contrastive,
        config=ControlledConfig(arm="contrastive_code"),
    )
    assert cres.train_check_passed and cres.calls == 2
    assert cres.trace[1].stage == "code_contrastive_1"
    assert "FUNDAMENTALLY DIFFERENT" in c_prompts[1] and "Core Knowledge object perception:" in c_prompts[1]


def test_ir_bidirectional_both_directions():
    # Direction 1: RL exports clean Shared-IR starter (`tile(out, 2, 2)`) on ORIGINAL grids
    p1 = (np.array([[1, 2], [3, 4]]), np.tile(np.array([[1, 2], [3, 4]]), (2, 2)))
    te_in = np.array([[5, 6], [7, 8]])
    te_out = np.tile(te_in, (2, 2))
    prefix = ResidualPrefix(
        transform="tile_2x2", program=["tile_2x2"], closeness=0.8,
        train_pairs=[(p1[1], p1[1])], test_input=te_out, description="tiled",
    )
    prompts_1 = []

    def ask_dir1(prompt: str, max_tokens: int) -> str:
        prompts_1.append(prompt)
        return "```python\ndef transform(grid):\n    return tile(grid, 2, 2)\n```"

    r1 = run_controlled_protocol(
        [p1], te_in, ask_fn=ask_dir1,
        config=ControlledConfig(arm="ir_bidirectional", code_max_revisions=0), residual=prefix,
    )
    assert r1.train_check_passed and r1.parse_mode == "core_ir"
    assert "tile(out, 2, 2)" in prompts_1[0]
    assert r1.grid is not None and np.array_equal(r1.grid, te_out)

    # Direction 2: LLM writes partial IR (crops room, leaves interior unfilled -> acc >= 0.65),
    # CPU cellular RL closes the room flood-fill with strict LOO!
    def make_pair(seed_col: int):
        raw = np.zeros((9, 9), dtype=int)
        raw[1:8, 1:8] = 0
        raw[2:7, 2:7] = 5
        raw[3:6, 3:6] = 0
        raw[3, 3] = seed_col
        tgt = raw[2:7, 2:7].copy()
        tgt[1:4, 1:4] = seed_col
        return raw, tgt

    pairs2 = [make_pair(2), make_pair(3), make_pair(4)]
    te2_in, te2_out = make_pair(8)

    def ask_dir2(prompt: str, max_tokens: int) -> str:
        # LLM only does the crop_content step (~68% acc, leaves flood-fill unfinished)
        return "```python\ndef transform(grid):\n    return crop_content(grid)\n```"

    r2 = run_controlled_protocol(
        pairs2, te2_in, ask_fn=ask_dir2,
        config=ControlledConfig(arm="ir_bidirectional", code_max_revisions=0),
    )
    assert r2.train_check_passed and r2.calls == 1
    assert any(step.stage == "rl_complete_cellular" for step in r2.trace)
    assert r2.grid is not None and np.array_equal(r2.grid, te2_out)


def test_code_rl_complete_restores_overwritten_input_marker():
    """`code_rl_complete` runs standard NumPy prompt + input-aware CPU-RL finisher (0 extra LLM calls)."""
    def make_case(border_col: int):
        orig = np.zeros((7, 7), dtype=int)
        orig[1:6, 1:6] = border_col
        orig[2:5, 2:5] = 0
        orig[3, 3] = 2  # protected seed marker
        tgt = orig.copy()
        tgt[2:5, 2:5] = 8
        tgt[3, 3] = 2
        return orig, tgt

    pairs = [make_case(1), make_case(3), make_case(4)]
    te_in, te_out = make_case(5)

    def ask_overpaint(prompt: str, max_tokens: int) -> str:
        return (
            "```python\n"
            "def transform(grid):\n"
            "    out = grid.copy()\n"
            "    out[2:5, 2:5] = 8\n"
            "    return out\n"
            "```"
        )

    res = run_controlled_protocol(
        pairs, te_in, ask_fn=ask_overpaint,
        config=ControlledConfig(arm="code_rl_complete", code_max_revisions=0),
    )
    assert res.train_check_passed and res.calls == 1 and res.parse_mode == "python"
    assert any(step.stage == "rl_complete_cellular" for step in res.trace)
    assert res.grid is not None and np.array_equal(res.grid, te_out)

