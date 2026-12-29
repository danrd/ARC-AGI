"""Lightweight policy/value prior for ProgramEnv MCTS (rl/program_policy.py)."""
from __future__ import annotations

import numpy as np

from rl.program_env import Action, ProgramEnv
from rl.program_policy import (
    ALL_LEVELS,
    DIRECTIONS,
    FAMILIES,
    PAINT_ROLES,
    STATE_DIM,
    NodePrior,
    action_targets,
    load_prior,
    position_colour_roles,
    position_features,
    position_spatial,
    save_prior,
    train_prior,
)
from rl.program_search import mcts_search
from symbolic.selectors import SELECTOR_NAMES


def grid(*rows):
    return np.array([[int(c) for c in row] for row in rows])


INPUTS = [grid("0000000", "0110000", "0110030", "0000000"), grid("40000", "00000", "00555")]
NAMES = ["red_recolor", "green_recolor", "blue_stroke_ring_behind", "own_stroke_up", "flipud", "swap"]


def make_env(*program):
    writer = ProgramEnv([(inp, inp) for inp in INPUTS], names=NAMES)
    return ProgramEnv([(inp, writer.run(program, inp)) for inp in INPUTS], names=NAMES, max_steps=3)


def test_position_features_shape_and_finiteness():
    env = make_env(Action("red_recolor", 1, "largest"))
    feats = position_features(env, env.start())
    assert feats.shape == (STATE_DIM,) and feats.dtype == np.float32
    assert np.isfinite(feats).all()


def test_action_targets_covers_object_and_stroke_actions():
    env = make_env(Action("red_recolor", 1, "largest"))
    roles, removed = position_colour_roles(env, env.start())
    assert PAINT_ROLES[roles[2]] == "top1_added" and removed[1]

    f, d, b, lv, fst, snd, pr = action_targets(Action("red_recolor", 1, "largest"), roles)
    assert FAMILIES[f] == "recolor" and DIRECTIONS[d] == "none" and b == 0
    assert ALL_LEVELS[lv] == 1 and SELECTOR_NAMES[fst] == "largest" and snd == -1
    assert PAINT_ROLES[pr] == "top1_added"

    f2, d2, b2, lv2, fst2, snd2, pr2 = action_targets(Action("blue_stroke_ring_behind", 2, "smallest"), roles)
    assert FAMILIES[f2] == "stroke_ring" and d2 == 0 and b2 == 2 and snd2 == -1
    assert PAINT_ROLES[pr2] == "not_added"

    f3, d3, b3, _, _, snd3, pr3 = action_targets(Action("swap", 1, "left", "right"), roles)
    assert FAMILIES[f3] == "swap" and b3 == 0 and SELECTOR_NAMES[snd3] == "right" and PAINT_ROLES[pr3] == "none"

    f4, d4, b4, lv4, fst4, snd4, pr4 = action_targets(Action("red_recolor", "enclosed", "largest"), roles)
    assert FAMILIES[f4] == "recolor" and ALL_LEVELS[lv4] == "enclosed" and snd4 == -1 and PAINT_ROLES[pr4] == "top1_added"

    f5, d5, b5, lv5, fst5, snd5, pr5 = action_targets(Action("copy_beside_N", 1, "largest", "smallest"), roles)
    assert FAMILIES[f5] == "copy_beside" and DIRECTIONS[d5] == "N" and SELECTOR_NAMES[snd5] == "smallest"
    assert PAINT_ROLES[pr5] == "none"


def test_prior_net_trains_saves_loads_and_guides_mcts(tmp_path):
    env = make_env(Action("red_recolor", 1, "largest"))
    feats = position_features(env, env.start())
    roles, _ = position_colour_roles(env, env.start())
    target = action_targets(Action("red_recolor", 1, "largest"), roles)
    x = np.repeat(feats[None, :], 32, axis=0)
    y = np.repeat(np.array(target, dtype=np.int64)[None, :], 32, axis=0)
    w = np.ones(32, dtype=np.float32)
    v = np.ones(32, dtype=np.float32)

    net, metrics = train_prior(x, y, w, v, epochs=20, batch_size=16, lr=5e-3, seed=0)
    assert metrics["val_family_acc"] == 1.0

    ckpt = tmp_path / "prior.pt"
    save_prior(net, ckpt, metadata={"test": True})
    loaded = load_prior(ckpt)
    prior = loaded.predict(env, env.start(), floor=0.01)
    assert isinstance(prior, NodePrior)
    assert max(prior.family, key=prior.family.get) == "recolor"
    assert max(prior.first, key=prior.first.get) == "largest"
    assert prior.value > 0.7

    steps_seen = []
    found = mcts_search(
        env, 50, rng=np.random.default_rng(0),
        prior_fn=lambda e, p: loaded.predict(e, p, floor=0.01),
        value_weight=0.1,
        on_step=lambda pos, act, b, a: steps_seen.append((act, b, a)),
    )
    assert found.solved and found.steps <= 5 and len(steps_seen) == found.steps


def test_spatial_cnn_prior_trains_saves_loads_and_predicts(tmp_path):
    env = make_env(Action("red_recolor", 1, "largest"))
    feats = position_features(env, env.start())
    sp = position_spatial(env, env.start())
    assert sp.dtype == np.uint8 and sp.ndim == 4
    roles, _ = position_colour_roles(env, env.start())
    target = action_targets(Action("red_recolor", 1, "largest"), roles)
    x = np.repeat(feats[None, :], 24, axis=0)
    s = np.repeat(sp[None, ...], 24, axis=0)
    y = np.repeat(np.array(target, dtype=np.int64)[None, :], 24, axis=0)
    w = np.ones(24, dtype=np.float32)
    v = np.ones(24, dtype=np.float32)

    net, metrics = train_prior(x, y, w, v, spatial=s, epochs=15, batch_size=12, lr=5e-3, seed=0, device="cpu")
    assert net.use_spatial and metrics["val_family_acc"] == 1.0
    ckpt = tmp_path / "spatial_prior.pt"
    save_prior(net, ckpt)
    loaded = load_prior(ckpt)
    assert loaded.use_spatial
    prior = loaded.predict(env, env.start(), floor=0.01)
    assert max(prior.family, key=prior.family.get) == "recolor"
