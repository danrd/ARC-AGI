"""Lightweight cross-task policy and value prior for ProgramEnv MCTS.

Trained purely on real ARC training trajectories harvested from MCTS (no
synthetic data): given a ProgramEnv position (the current grids, inputs and
targets across all training pairs), predicts factored priors over the action
family, direction, stroke layering (`behind`), object cut level and selectors,
plus a scalar value estimate.

Used by `rl.program_search.mcts_search(..., prior_fn=...)` to replace uniform
exploration over ~1,000-3,000 action names and thousands of wordings with
PUCT-guided search.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.configs.env_configs import ALL_DIRECTIONS, COLORS_MAPPING
from rl.action_structure import parse_name
from rl.copies import COPY_NAMES
from rl.program_env import SHIFT_CLIP_NAMES, Action, Level, Position, ProgramEnv
from rl.program_search import family_of
from rl.search_hints import build_vocabulary
from rl.strokes import parse_stroke, stroke_names
from symbolic.selectors import LEVELS, REGION_LEVELS, SELECTOR_NAMES


def _all_families() -> Tuple[str, ...]:
    all_colours = [COLORS_MAPPING[i] for i in range(10)]
    vocab = [n for n in build_vocabulary(all_colours, ALL_DIRECTIONS, sources=all_colours).values() if n != "submit"]
    vocab += ["erase", *SHIFT_CLIP_NAMES, *COPY_NAMES] + stroke_names(all_colours)
    return tuple(sorted({family_of(n) for n in vocab}))


FAMILIES: Tuple[str, ...] = _all_families()
FAMILY_INDEX: Dict[str, int] = {name: i for i, name in enumerate(FAMILIES)}

DIRECTIONS: Tuple[str, ...] = ("none", *ALL_DIRECTIONS)
DIRECTION_INDEX: Dict[str, int] = {d: i for i, d in enumerate(DIRECTIONS)}

#: 0 = not a stroke, 1 = stroke in front (behind=False), 2 = stroke behind (behind=True)
N_BEHIND = 3

#: Colour-invariant paint roles derived from `target - grid` diffs:
#: 0=none, 1=own (stroke), 2=top1_added, 3=top2_added, 4=other_added, 5=background, 6=not_added
PAINT_ROLES: Tuple[str, ...] = (
    "none", "own", "top1_added", "top2_added", "other_added", "background", "not_added",
)
N_PAINT_ROLES = len(PAINT_ROLES)

ALL_LEVELS: Tuple[Level, ...] = (*LEVELS, *REGION_LEVELS)
LEVEL_INDEX: Dict[Level, int] = {lv: i for i, lv in enumerate(ALL_LEVELS)}
SELECTOR_INDEX: Dict[str, int] = {name: i for i, name in enumerate(SELECTOR_NAMES)}

PAIR_FEATURE_DIM = 37
STATE_DIM = PAIR_FEATURE_DIM * 3

#: Compact 2D spatial diff encoding for `ProgramPriorNet(use_spatial=True)`.
SPATIAL_CHANNELS = 9
SPATIAL_SIZE = 30
MAX_SPATIAL_PAIRS = 3


def position_colour_roles(env: ProgramEnv, position: Position) -> Tuple[Tuple[int, ...], Tuple[bool, ...]]:
    """Map each colour 0..9 to its invariant paint role (2..6) and whether it
    currently sits on any wrong cell (`removed_colours`), aggregated across all pairs."""
    added = np.zeros(10, dtype=np.int64)
    removed = np.zeros(10, dtype=np.int64)
    bgs = set()
    for scene, target in zip(position, env.targets):
        bgs.add(scene.background)
        wrong = scene.grid != target
        if wrong.any():
            added += np.bincount(target[wrong], minlength=10)
            removed += np.bincount(scene.grid[wrong], minlength=10)
    added_order = sorted((c for c in range(10) if added[c] > 0), key=lambda c: (-int(added[c]), c))
    top1 = added_order[0] if added_order else -1
    top2 = added_order[1] if len(added_order) > 1 else -1
    roles = []
    for c in range(10):
        if added[c] > 0:
            roles.append(2 if c == top1 else (3 if c == top2 else 4))
        elif c in bgs:
            roles.append(5)
        else:
            roles.append(6)
    return tuple(roles), tuple(bool(removed[c] > 0) for c in range(10))


def action_paint_role(name: str, colour_to_role: Optional[Tuple[int, ...]] = None) -> int:
    """Paint role index (0..6) for a vocabulary name, or -1 if roles are unknown."""
    stroke = parse_stroke(name)
    if stroke is not None:
        if stroke.colour is None:
            return 1
        return -1 if colour_to_role is None else colour_to_role[stroke.colour]
    _, colours, _ = parse_name(name)
    if not colours:
        return 0
    return -1 if colour_to_role is None else colour_to_role[colours[0]]


@dataclass(frozen=True)
class NodePrior:
    """Factored probability priors and value estimate at one ProgramEnv position."""
    family: Dict[str, float]
    direction: Dict[str, float]
    behind: Tuple[float, float, float]
    level: Dict[Level, float]
    first: Dict[str, float]
    second: Dict[str, float]
    value: float
    paint_role: Tuple[float, ...] = (1.0 / N_PAINT_ROLES,) * N_PAINT_ROLES
    colour_to_role: Tuple[int, ...] = (2,) * 10
    removed_colours: Tuple[bool, ...] = (True,) * 10

    def name_prior(self, name: str) -> float:
        """Within-family weight for a concrete action name (direction / behind / colour role)."""
        stroke = parse_stroke(name)
        if stroke is not None:
            role = 1 if stroke.colour is None else self.colour_to_role[stroke.colour]
            return self.behind[2 if stroke.behind else 1] * self.paint_role[role]
        base, colours, direction = parse_name(name)
        weight = self.direction.get(direction or "none", 1.0 / len(DIRECTIONS))
        if colours:
            weight *= self.paint_role[self.colour_to_role[colours[0]]]
            if base == "part_recolor" and len(colours) > 1 and not self.removed_colours[colours[1]]:
                weight *= 0.05
        else:
            weight *= self.paint_role[0]
        return weight

    def wording_score(self, wording: tuple) -> float:
        """Log-prior score for a `(level, first[, second])` tuple."""
        level, first = wording[0], wording[1]
        score = float(np.log(max(self.level.get(level, 1e-6), 1e-6)))
        score += float(np.log(max(self.first.get(first, 1e-6), 1e-6)))
        if len(wording) > 2 and wording[2] is not None:
            score += float(np.log(max(self.second.get(wording[2], 1e-6), 1e-6)))
        return score


def action_targets(
    action: Action,
    colour_to_role: Optional[Tuple[int, ...]] = None,
) -> Tuple[int, int, int, int, int, int, int]:
    """(family, direction, behind, level, first, second, paint_role) indices for training;
    `-1` means ignore for that head."""
    fam = FAMILY_INDEX.get(family_of(action.name), -1)
    stroke = parse_stroke(action.name)
    if stroke is not None:
        dir_idx = 0
        behind_idx = 2 if stroke.behind else 1
    else:
        _, _, direction = parse_name(action.name)
        dir_idx = DIRECTION_INDEX.get(direction or "none", 0)
        behind_idx = 0
    level_idx = LEVEL_INDEX[action.level]
    first_idx = SELECTOR_INDEX[action.first]
    second_idx = SELECTOR_INDEX[action.second] if action.second is not None else -1
    paint_idx = action_paint_role(action.name, colour_to_role)
    return fam, dir_idx, behind_idx, level_idx, first_idx, second_idx, paint_idx


def _pair_features(scene, inp: np.ndarray, target: np.ndarray, init_dist: int) -> np.ndarray:
    """35 size- and colour-invariant structural/diff features for one pair."""
    grid = scene.grid
    bg = scene.background
    h, w = grid.shape
    size = float(h * w)

    wrong = grid != target
    n_wrong = int(wrong.sum())
    wrong_denom = float(max(n_wrong, 1))
    closeness = float(np.clip(1.0 - n_wrong / max(init_dist, 1), -1.0, 1.0))

    fg_g = grid != bg
    fg_t = target != bg
    n_fg_g = int(fg_g.sum())
    n_fg_t = int(fg_t.sum())

    add_mask = wrong & (~fg_g) & fg_t
    del_mask = wrong & fg_g & (~fg_t)
    rec_mask = wrong & fg_g & fg_t
    add_frac = float(add_mask.sum()) / wrong_denom
    del_frac = float(del_mask.sum()) / wrong_denom
    rec_frac = float(rec_mask.sum()) / wrong_denom

    fg_count_same = float(n_fg_g == n_fg_t)
    fg_count_delta = float(n_fg_t - n_fg_g) / float(max(n_fg_g + n_fg_t, 1))

    hist_g = np.bincount(grid.ravel(), minlength=10).astype(np.float32) / size
    hist_t = np.bincount(target.ravel(), minlength=10).astype(np.float32) / size
    hist_l1 = float(np.abs(hist_g - hist_t).sum()) * 0.5

    cols_g = set(np.unique(grid[fg_g]).tolist()) if n_fg_g else set()
    cols_t = set(np.unique(target[fg_t]).tolist()) if n_fg_t else set()
    new_cols = len(cols_t - cols_g) / 10.0
    lost_cols = len(cols_g - cols_t) / 10.0

    # Foreground centroid shift (target - grid)
    if n_fg_g and n_fg_t:
        rg, cg = np.nonzero(fg_g)
        rt, ct = np.nonzero(fg_t)
        d_row = float(rt.mean() - rg.mean()) / max(h, 1)
        d_col = float(ct.mean() - cg.mean()) / max(w, 1)
    else:
        d_row = d_col = 0.0

    # Add vs del error centroid shift (strong directional cue for gravity/shift)
    n_add, n_del = int(add_mask.sum()), int(del_mask.sum())
    if n_add and n_del:
        ra, ca = np.nonzero(add_mask)
        rd, cd = np.nonzero(del_mask)
        w_dr = float(ra.mean() - rd.mean()) / max(h, 1)
        w_dc = float(ca.mean() - cd.mean()) / max(w, 1)
    else:
        w_dr = w_dc = 0.0

    # Whole-grid symmetry alignment gains
    cur_match = float((grid == target).mean())
    flipud_gain = float((grid[::-1] == target).mean()) - cur_match
    fliplr_gain = float((grid[:, ::-1] == target).mean()) - cur_match
    rot90_gain = (float((np.rot90(grid, -1) == target).mean()) - cur_match) if h == w else 0.0

    # Spatial geometry of errors relative to foreground
    if n_fg_g and n_wrong:
        rg, cg = np.nonzero(fg_g)
        r0, r1, c0, c1 = int(rg.min()), int(rg.max()), int(cg.min()), int(cg.max())
        in_bbox = float(wrong[r0:r1 + 1, c0:c1 + 1].sum()) / wrong_denom
        row_has = fg_g.any(axis=1)
        col_has = fg_g.any(axis=0)
        same_row = float((wrong & row_has[:, None]).sum()) / wrong_denom
        same_col = float((wrong & col_has[None, :]).sum()) / wrong_denom
        padded = np.pad(fg_g, 1, constant_values=False)
        adj = (padded[:-2, :-2] | padded[:-2, 1:-1] | padded[:-2, 2:]
               | padded[1:-1, :-2] | padded[1:-1, 2:]
               | padded[2:, :-2] | padded[2:, 1:-1] | padded[2:, 2:])
        adj_fg = float((wrong & adj).sum()) / wrong_denom
        left_fg = np.maximum.accumulate(fg_g, axis=1)
        right_fg = np.maximum.accumulate(fg_g[:, ::-1], axis=1)[:, ::-1]
        up_fg = np.maximum.accumulate(fg_g, axis=0)
        down_fg = np.maximum.accumulate(fg_g[::-1, :], axis=0)[::-1]
        enc_lr = float((wrong & left_fg & right_fg).sum()) / wrong_denom
        enc_ud = float((wrong & up_fg & down_fg).sum()) / wrong_denom
    else:
        in_bbox = same_row = same_col = adj_fg = enc_lr = enc_ud = 0.0

    # Object- and region-level summary (cached inside Scene)
    objs1 = scene.pieces(1)
    objs2 = scene.pieces(2)
    n_o1 = min(len(objs1), 40) / 20.0
    n_o2 = min(len(objs2), 40) / 20.0
    multi_o1 = float(len(objs1) > 1)
    multi_o2 = float(len(objs2) > 1)
    has_holes = float(any(o.holes > 0 for o in objs1))
    has_single = float(any(o.size == 1 for o in objs1))
    has_odd_col = float(bool(scene.pick(2, "odd_colour")))
    enc = scene.pieces("enclosed")
    n_enc = min(len(enc), 20) / 10.0
    if enc and n_wrong:
        enc_mask = np.zeros((h, w), dtype=bool)
        for region in enc:
            enc_mask[tuple(zip(*region.coords))] = True
        wrong_in_enc = float((wrong & enc_mask).sum()) / wrong_denom
    else:
        wrong_in_enc = 0.0

    changed_so_far = float((grid != inp).mean())
    return np.array([
        closeness,
        n_wrong / size,
        add_frac,
        del_frac,
        rec_frac,
        n_fg_g / size,
        n_fg_t / size,
        fg_count_same,
        fg_count_delta,
        hist_l1,
        new_cols,
        lost_cols,
        d_row,
        d_col,
        abs(d_row),
        abs(d_col),
        w_dr,
        w_dc,
        flipud_gain,
        fliplr_gain,
        rot90_gain,
        in_bbox,
        same_row,
        same_col,
        adj_fg,
        enc_lr,
        enc_ud,
        n_o1,
        n_o2,
        multi_o1,
        multi_o2,
        has_holes,
        has_single,
        has_odd_col,
        n_enc,
        wrong_in_enc,
        changed_so_far,
    ], dtype=np.float32)


def position_features(env: ProgramEnv, position: Position) -> np.ndarray:
    """`STATE_DIM` float32 vector aggregating per-pair features as (mean, min, max)."""
    rows = np.stack([
        _pair_features(scene, inp, target, dist)
        for scene, inp, target, dist in zip(position, env.inputs, env.targets, env._distance)
    ], axis=0)
    return np.concatenate([rows.mean(axis=0), rows.min(axis=0), rows.max(axis=0)]).astype(np.float32)


def position_spatial(env: ProgramEnv, position: Position) -> np.ndarray:
    """`(MAX_SPATIAL_PAIRS, SPATIAL_CHANNELS, SPATIAL_SIZE, SPATIAL_SIZE)` uint8 binary tensor.

    Channels are 100% colour-invariant: valid mask, fg_grid, fg_target, wrong,
    add_mask, del_mask, rec_mask, changed_so_far, and top1_added_target.
    """
    out = np.zeros((MAX_SPATIAL_PAIRS, SPATIAL_CHANNELS, SPATIAL_SIZE, SPATIAL_SIZE), dtype=np.uint8)
    roles, _ = position_colour_roles(env, position)
    top1_col = next((c for c, r in enumerate(roles) if r == 2), -1)
    for idx, (scene, inp, target) in enumerate(zip(position, env.inputs, env.targets)):
        if idx >= MAX_SPATIAL_PAIRS:
            break
        grid = scene.grid
        bg = scene.background
        h = min(grid.shape[0], SPATIAL_SIZE)
        w = min(grid.shape[1], SPATIAL_SIZE)
        g = grid[:h, :w]
        i0 = inp[:h, :w]
        t = target[:h, :w]
        fg_g = g != bg
        fg_t = t != bg
        wrong = g != t
        out[idx, 0, :h, :w] = 1
        out[idx, 1, :h, :w] = fg_g
        out[idx, 2, :h, :w] = fg_t
        out[idx, 3, :h, :w] = wrong
        out[idx, 4, :h, :w] = wrong & (~fg_g) & fg_t
        out[idx, 5, :h, :w] = wrong & fg_g & (~fg_t)
        out[idx, 6, :h, :w] = wrong & fg_g & fg_t
        out[idx, 7, :h, :w] = g != i0
        if top1_col >= 0:
            out[idx, 8, :h, :w] = wrong & (t == top1_col)
    return out


class _SpatialEncoder(nn.Module):
    """Lightweight 2-layer 2D CNN over `(B, P, 9, H, W)` structural diff maps."""

    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.conv1 = nn.Conv2d(SPATIAL_CHANNELS, 24, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(24, 32, kernel_size=3, padding=1)
        self.proj = nn.Linear(32 * 4, out_dim)

    def forward(self, spatial: torch.Tensor) -> torch.Tensor:
        # spatial: (B, P, C, H, W)
        b, p, c, h, w = spatial.shape
        x = spatial.reshape(b * p, c, h, w)
        valid = x[:, 0:1]  # (B*P, 1, H, W)
        pair_has = (valid.sum(dim=(1, 2, 3)) > 0).view(b, p, 1).float()
        z = F.silu(self.conv1(x)) * valid
        z = F.silu(self.conv2(z)) * valid
        denom = valid.sum(dim=(2, 3)).clamp_min(1.0)
        avg_pool = z.sum(dim=(2, 3)) / denom
        max_pool = (z + (1.0 - valid) * (-1e4)).amax(dim=(2, 3))
        max_pool = torch.where(valid.sum(dim=(2, 3)) > 0, max_pool, torch.zeros_like(max_pool))
        per_pair = torch.cat([avg_pool, max_pool], dim=-1).view(b, p, 64)
        p_denom = pair_has.sum(dim=1).clamp_min(1.0)
        mean_p = (per_pair * pair_has).sum(dim=1) / p_denom
        max_p = (per_pair + (1.0 - pair_has) * (-1e4)).amax(dim=1)
        max_p = torch.where(pair_has.sum(dim=1) > 0, max_p, torch.zeros_like(max_p))
        return F.silu(self.proj(torch.cat([mean_p, max_p], dim=-1)))


class ProgramPriorNet(nn.Module):
    """Compact MLP (+ optional 2D CNN spatial encoder) predicting factored action
    priors and value from `position_features` (and `position_spatial`)."""

    def __init__(self, state_dim: int = STATE_DIM, hidden: int = 128, dropout: float = 0.15,
                 use_spatial: bool = False, families: Tuple[str, ...] = FAMILIES,
                 levels: Tuple[Level, ...] = ALL_LEVELS, selectors: Tuple[str, ...] = SELECTOR_NAMES):
        super().__init__()
        self.state_dim = state_dim
        self.hidden = hidden
        self.use_spatial = use_spatial
        self.families = tuple(families)
        self.levels = tuple(levels)
        self.selectors = tuple(selectors)
        self.norm = nn.LayerNorm(state_dim)
        self.fc1 = nn.Linear(state_dim, hidden)
        self.spatial_enc = _SpatialEncoder(hidden) if use_spatial else None
        self.fc2 = nn.Linear(hidden, hidden)
        self.drop = nn.Dropout(dropout)
        self.family_head = nn.Linear(hidden, len(self.families))
        self.direction_head = nn.Linear(hidden, len(DIRECTIONS))
        self.behind_head = nn.Linear(hidden, N_BEHIND)
        self.level_head = nn.Linear(hidden, len(self.levels))
        self.first_head = nn.Linear(hidden, len(self.selectors))
        self.second_head = nn.Linear(hidden, len(self.selectors))
        self.paint_role_head = nn.Linear(hidden, N_PAINT_ROLES)
        self.value_head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, spatial: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        h = F.silu(self.fc1(self.norm(x)))
        if self.spatial_enc is not None and spatial is not None:
            h = h + self.spatial_enc(spatial)
        h = h + self.drop(F.silu(self.fc2(h)))
        return {
            "family": self.family_head(h),
            "direction": self.direction_head(h),
            "behind": self.behind_head(h),
            "level": self.level_head(h),
            "first": self.first_head(h),
            "second": self.second_head(h),
            "paint_role": self.paint_role_head(h),
            "value": torch.sigmoid(self.value_head(h)).squeeze(-1),
        }

    @torch.no_grad()
    def predict(self, env: ProgramEnv, position: Position, temperature: float = 1.0,
                floor: float = 0.05) -> NodePrior:
        """Evaluate one position into a `NodePrior` with uniform smoothing `floor`."""
        was_training = self.training
        self.eval()
        feats = torch.from_numpy(position_features(env, position)).unsqueeze(0)
        sp = torch.from_numpy(position_spatial(env, position)).unsqueeze(0).float() if self.use_spatial else None
        out = self.forward(feats, sp)
        if was_training:
            self.train()

        def probs(logits: torch.Tensor) -> np.ndarray:
            p = F.softmax(logits.squeeze(0) / max(temperature, 1e-3), dim=-1).cpu().numpy()
            if floor > 0.0:
                p = (1.0 - floor) * p + floor / len(p)
            return p

        p_fam = probs(out["family"])
        p_dir = probs(out["direction"])
        p_beh = probs(out["behind"])
        p_lvl = probs(out["level"])
        p_fst = probs(out["first"])
        p_snd = probs(out["second"])
        p_pnt = probs(out["paint_role"])
        val = float(out["value"].item())
        colour_to_role, removed_colours = position_colour_roles(env, position)
        return NodePrior(
            family={name: float(p_fam[i]) for i, name in enumerate(self.families)},
            direction={d: float(p_dir[i]) for i, d in enumerate(DIRECTIONS)},
            behind=(float(p_beh[0]), float(p_beh[1]), float(p_beh[2])),
            level={lv: float(p_lvl[i]) for i, lv in enumerate(self.levels)},
            first={name: float(p_fst[i]) for i, name in enumerate(self.selectors)},
            second={name: float(p_snd[i]) for i, name in enumerate(self.selectors)},
            value=val,
            paint_role=tuple(float(x) for x in p_pnt),
            colour_to_role=colour_to_role,
            removed_colours=removed_colours,
        )


def train_prior(
    features: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    values: np.ndarray,
    *,
    spatial: Optional[np.ndarray] = None,
    val_mask: Optional[np.ndarray] = None,
    epochs: int = 35,
    batch_size: int = 256,
    lr: float = 2e-3,
    weight_decay: float = 1e-3,
    hidden: int = 128,
    seed: int = 0,
    device: Optional[str] = None,
) -> Tuple[ProgramPriorNet, Dict[str, float]]:
    """Train `ProgramPriorNet` on harvested `(state_features, action_targets, weight, value)` samples.

    `targets` has shape `(N, 7)`: `(family, direction, behind, level, first, second, paint_role)` with `-1`
    meaning ignore for that head. When `spatial` `(N, P, C, H, W)` is passed, enables the 2D CNN encoder
    and uses CUDA automatically if available. Returns `(best_net_on_cpu, metrics)`.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(features)
    if val_mask is None:
        perm = rng.permutation(n)
        cut = max(1, int(0.85 * n))
        train_idx, val_idx = perm[:cut], perm[cut:]
    else:
        val_mask = np.asarray(val_mask, dtype=bool)
        train_idx = np.flatnonzero(~val_mask)
        val_idx = np.flatnonzero(val_mask)

    use_spatial = spatial is not None
    dev = torch.device(device if device is not None else ("cuda" if use_spatial and torch.cuda.is_available() else "cpu"))

    x_t = torch.from_numpy(np.asarray(features, dtype=np.float32))
    y_t = torch.from_numpy(np.asarray(targets, dtype=np.int64))
    w_t = torch.from_numpy(np.asarray(weights, dtype=np.float32))
    v_t = torch.from_numpy(np.asarray(values, dtype=np.float32))
    sp_t = torch.from_numpy(np.asarray(spatial, dtype=np.uint8)) if use_spatial else None

    net = ProgramPriorNet(state_dim=x_t.shape[1], hidden=hidden, use_spatial=use_spatial).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)

    def batch_loss(idx: np.ndarray) -> Tuple[torch.Tensor, float]:
        xb = x_t[idx].to(dev)
        yb = y_t[idx].to(dev)
        wb = w_t[idx].to(dev)
        vb = v_t[idx].to(dev)
        sb = sp_t[idx].to(dev, dtype=torch.float32) if sp_t is not None else None
        out = net(xb, sb)
        heads = ("family", "direction", "behind", "level", "first", "second", "paint_role")
        head_weights = (2.0, 0.7, 0.5, 0.8, 1.0, 0.8, 1.2)
        policy_loss = xb.new_tensor(0.0)
        for col, (name, hw) in enumerate(zip(heads, head_weights)):
            if col >= yb.shape[1]:
                break
            valid = yb[:, col] >= 0
            if valid.any():
                ce = F.cross_entropy(out[name][valid], yb[valid, col], reduction="none", label_smoothing=0.05)
                wv = wb[valid]
                policy_loss = policy_loss + hw * (ce * wv).sum() / wv.sum().clamp_min(1e-6)
        v_loss = F.mse_loss(out["value"], vb)
        loss = policy_loss + 1.0 * v_loss
        fam_valid = yb[:, 0] >= 0
        fam_acc = float((out["family"][fam_valid].argmax(-1) == yb[fam_valid, 0]).float().mean().item()) \
            if fam_valid.any() else 0.0
        return loss, fam_acc

    def eval_split(idx: np.ndarray) -> Tuple[float, float]:
        if len(idx) == 0:
            return 0.0, 0.0
        losses, accs, counts = [], [], []
        for start in range(0, len(idx), batch_size):
            sub = idx[start:start + batch_size]
            lo, ac = batch_loss(sub)
            losses.append(float(lo.item()) * len(sub))
            accs.append(ac * len(sub))
            counts.append(len(sub))
        tot = max(sum(counts), 1)
        return sum(losses) / tot, sum(accs) / tot

    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    best_val = float("inf")
    best_metrics = {"train_loss": 0.0, "val_loss": 0.0, "val_family_acc": 0.0}

    for _ in range(epochs):
        net.train()
        order = rng.permutation(train_idx)
        tr_losses = []
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            opt.zero_grad()
            loss, _ = batch_loss(batch)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            tr_losses.append(float(loss.item()))
        net.eval()
        with torch.no_grad():
            v_scalar, vacc = eval_split(val_idx if len(val_idx) else train_idx)
        if v_scalar < best_val:
            best_val = v_scalar
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            best_metrics = {
                "train_loss": round(float(np.mean(tr_losses)), 4),
                "val_loss": round(v_scalar, 4),
                "val_family_acc": round(vacc, 4),
            }

    net.cpu()
    net.load_state_dict(best_state)
    net.eval()
    return net, best_metrics


def save_prior(net: ProgramPriorNet, path: Path, metadata: Optional[dict] = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": net.state_dict(),
        "state_dim": net.state_dim,
        "hidden": net.hidden,
        "use_spatial": net.use_spatial,
        "families": net.families,
        "levels": net.levels,
        "selectors": net.selectors,
        "paint_roles": PAINT_ROLES,
        "metadata": metadata or {},
    }, path)


def load_prior(path: Path) -> ProgramPriorNet:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    net = ProgramPriorNet(
        state_dim=payload["state_dim"],
        hidden=payload["hidden"],
        use_spatial=payload.get("use_spatial", False),
        families=payload.get("families", FAMILIES),
        levels=payload.get("levels", ALL_LEVELS),
        selectors=payload.get("selectors", SELECTOR_NAMES),
    )
    net.load_state_dict(payload["state_dict"])
    net.eval()
    return net
