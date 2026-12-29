"""The order a prior gives a beam, and opening positions at less cost: neither changes which steps there are."""
import numpy as np
import pytest

from rl.program_env import ProgramEnv
from rl.program_policy import FAMILIES, NodePrior
from rl.program_search import (
    NameRecord,
    _by_prior,
    beam_search,
    best_first_search,
    family_of,
    mcts_search,
    progressive_beam_search,
    simplify_program,
    two_phase_search,
)
from symbolic.selectors import LEVELS, SELECTOR_NAMES

A = np.array([[0, 0, 0, 0, 0], [0, 2, 2, 0, 0], [0, 0, 0, 0, 3], [0, 0, 0, 0, 3], [0, 4, 0, 0, 0]])
B = np.array([[5, 0, 0, 0], [0, 0, 6, 6], [0, 0, 6, 0], [0, 0, 0, 0]])


def env_of(**options):
    return ProgramEnv([(A, A[::-1]), (B, B[::-1])], **options)


def prior_for(family, sure=0.99):
    rest = (1 - sure) / (len(FAMILIES) - 1)
    return NodePrior(family={f: sure if f == family else rest for f in FAMILIES}, direction={},
                     behind=(1 / 3,) * 3, level={lv: 1 / 3 for lv in LEVELS},
                     first={s: 1 / len(SELECTOR_NAMES) for s in SELECTOR_NAMES},
                     second={s: 1 / len(SELECTOR_NAMES) for s in SELECTOR_NAMES}, value=0.5)


@pytest.mark.parametrize("options", [{}, {"regions": True, "copies": True, "reuse": True}])
def test_a_prior_orders_the_same_steps_and_leaves_none_out(options):
    env = env_of(**options)
    ordered = list(_by_prior(env, env.start(), prior_for("recolor"), np.random.default_rng(0)))
    assert len(ordered) == len(set(ordered))
    assert set(ordered) == set(env.choices(env.start()))


def test_the_family_the_prior_favours_comes_first_however_few_its_steps():
    env = env_of()
    steps = _by_prior(env, env.start(), prior_for("flipud"), np.random.default_rng(0))
    assert family_of(next(steps).name) == "flipud"


def test_by_prior_groups_colours_of_same_pattern_best_paint_first():
    from rl.program_env import pattern_of
    from rl.program_policy import N_PAINT_ROLES
    env = env_of(names=["red_recolor", "blue_recolor", "green_recolor", "flipud"], reuse=True)
    # Give colour 3 (green) role 2 (top1_added), colour 1 (blue) role 3, colour 2 (red) role 6.
    roles = [6] * 10
    roles[3], roles[1], roles[2] = 2, 3, 6
    paint_role = tuple(0.7 if i == 2 else (0.2 if i == 3 else 0.1 / (N_PAINT_ROLES - 2)) for i in range(N_PAINT_ROLES))
    base = prior_for("recolor", sure=0.9)
    prior = NodePrior(
        family=base.family, direction=base.direction, behind=base.behind,
        level=base.level, first=base.first, second=base.second, value=base.value,
        paint_role=paint_role, colour_to_role=tuple(roles),
    )
    ordered = list(_by_prior(env, env.start(), prior, np.random.default_rng(0)))
    # Whenever a recolor wording appears, all 3 colours must follow contiguously in green -> blue -> red order.
    i = 0
    while i < len(ordered):
        if pattern_of(ordered[i].name) is not None:
            chunk = ordered[i:i + 3]
            assert [(a.level, a.first, a.second) for a in chunk] == [(chunk[0].level, chunk[0].first, chunk[0].second)] * 3
            assert [a.name for a in chunk] == ["green_recolor", "blue_recolor", "red_recolor"]
            i += 3
        else:
            i += 1


def test_a_beam_takes_a_prior_or_a_record_but_not_both():
    env = env_of()
    with pytest.raises(ValueError, match="not by both"):
        beam_search(env, 5, names=NameRecord(env.names), prior_fn=lambda e, p: prior_for("flipud"))


def test_a_beam_asks_the_prior_once_for_each_position_it_opens():
    env, asked = env_of(max_steps=2), []

    def prior_fn(_, position):
        asked.append(position)
        return prior_for("flipud")

    beam_search(env, 50, prior_fn=prior_fn, rng=np.random.default_rng(0))
    assert len(asked) == 1


def test_wordings_name_every_pair_of_meanings_once_and_no_object_with_itself():
    env = env_of()
    start = env.start()
    ones, twos, _ = env.wordings(start)
    meant = set()
    for level in LEVELS:
        meanings = env.meanings(start, level)
        meant |= {(a, b) for a in meanings for b in meanings
                  if not any(len(x) == 1 and x == y for x, y in zip(a, b))}

    def cells(level, word):
        return tuple(tuple(scene.pieces(level)[i].coords for i in scene.pick(level, word)) for scene in start)

    said = [(cells(level, one), cells(level, two)) for level, one, two in twos]
    assert len(said) == len(set(said)) and set(said) == meant
    assert len({cells(*one) for one in ones}) == len(ones)


def test_equal_grids_of_kept_positions_are_one_scene_only_with_reuse():
    env = env_of(reuse=True)
    first, again = env.shared(env.start()), env.shared(env.start())
    assert all(a is b for a, b in zip(first, again))
    plain = env_of()
    start = plain.start()
    assert plain.shared(start) is start


def test_the_tree_takes_the_same_steps_with_shared_scenes_and_without():
    def trace(reuse):
        env, taken = env_of(reuse=reuse), []
        mcts_search(env, 300, rng=np.random.default_rng(0),
                    on_step=lambda position, action, before, after: taken.append((action, before, after)))
        return taken

    assert trace(True) == trace(False)


def test_the_comparison_lists_are_apart_and_every_search_runs(monkeypatch):
    from data.datasets.splits import load_split
    from scripts import program_prior_check as prior_check
    from scripts import program_vocabulary_check as check
    folder = prior_check.ROOT / "data" / "experiments"
    last, new, fresh = (set((folder / f"program_search_{name}.txt").read_text().split())
                        for name in ("last_48", "new_30", "fresh_36"))
    assert len(last) == 48 and not last & (new | fresh) and last <= set(load_split("evaluation")[0])
    monkeypatch.setattr(check, "SECONDS", 0.2)
    # A task of an earlier list: the ones to be judged by are not for tests.
    records = [prior_check.run(("last", "fc754716", arm, 0)) for arm in prior_check.ARMS]
    assert [r["arm"] for r in records] == list(prior_check.ARMS) and all(r["steps"] > 0 for r in records)


def test_progressive_beam_reaches_depth_before_exhausting_root():
    env = env_of(max_steps=3, reuse=True)
    root_total = len(list(env.choices(env.start())))
    seen_steps = []
    found = progressive_beam_search(
        env, steps=min(root_total - 1, 250), widths=(1, 3, 2), schedule=(40, 120),
        prior_fn=lambda e, p: prior_for("recolor"),
        rng=np.random.default_rng(0),
        on_step=lambda pos, act, b, a: seen_steps.append((pos, act)),
    )
    assert found.steps == len(seen_steps) == min(root_total - 1, 250)
    # Must visit positions beyond the root well before root_total steps.
    root_key = tuple(s.grid.tobytes() for s in env.start())
    depths = {tuple(s.grid.tobytes() for s in pos) == root_key for pos, _ in seen_steps}
    assert depths == {True, False}


def test_progressive_beam_solves_and_is_deterministic():
    env = env_of(max_steps=2, reuse=True)
    first = progressive_beam_search(
        env, steps=500, prior_fn=lambda e, p: prior_for("flipud"), rng=np.random.default_rng(2),
    )
    second = progressive_beam_search(
        env, steps=500, prior_fn=lambda e, p: prior_for("flipud"), rng=np.random.default_rng(2),
    )
    assert first.solved and first.program == second.program and first.steps == second.steps


def test_two_phase_search_solves_short_and_falls_back_to_progressive():
    env = env_of(max_steps=3, reuse=True)
    found = two_phase_search(
        env, steps=400, prior_fn=lambda e, p: prior_for("flipud"), rng=np.random.default_rng(0),
    )
    assert found.solved and len(found.program) == 1
    # Unsolvable target forces Phase 1 -> Phase 2 transition within step budget.
    hard = env_of(max_steps=4, reuse=True)
    hard.targets = [np.full_like(t, 9) for t in hard.targets]
    seen_depths = set()
    root_key = tuple(s.grid.tobytes() for s in hard.start())
    res = two_phase_search(
        hard, steps=300, beam_fraction=0.3, prog_max_depth=3, prog_schedule=(40, 120),
        phase2="progressive",
        prior_fn=lambda e, p: prior_for("recolor"), rng=np.random.default_rng(0),
        on_step=lambda pos, act, b, a: seen_depths.add(tuple(s.grid.tobytes() for s in pos) == root_key),
    )
    assert res.steps == 300 and seen_depths == {True, False}


def test_best_first_search_and_simplify_program():
    from rl.program_env import Action
    env = env_of(max_steps=3, reuse=True)
    found = best_first_search(
        env, steps=400, prior_fn=lambda e, p: prior_for("flipud"), rng=np.random.default_rng(0),
    )
    assert found.solved and len(found.program) == 1
    # Verify simplify_program merges two split steps into a single 'all' step.
    a = np.array([[0, 1, 0, 2, 0]])
    b = np.array([[0, 3, 0, 3, 0]])
    s_env = ProgramEnv([(a, b)], names=["green_recolor"], max_steps=3)
    p0 = s_env.start()
    act1 = Action("green_recolor", 2, "left")
    p1 = s_env.apply(p0, act1)
    act2 = Action("green_recolor", 2, "right")
    p2 = s_env.apply(p1, act2)
    assert s_env.solved(p2)
    simplified = simplify_program(s_env, [(p0, act1), (p1, act2)])
    assert len(simplified) == 1 and simplified[0][1] == Action("green_recolor", 2, "all")
