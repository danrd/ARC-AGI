"""Zero-training, task-independent search prior for `ProgramEnv` (no neural weights, no torch).

Combines two complementary, strictly task-local views:
1. **Pixel-diff geometry** (`(scene.grid, target)`): additions in enclosed holes,
   border/halo additions, ray/line additions, pure deletions, in-place recolours.
2. **Symbolic object-transition matching** (`symbolic.object_transitions`, distilled
   from `symbolic/analyzer.py`'s `ObjectChange` model onto `Piece`): detects
   translated objects (+ exact compass direction!), turned/flipped objects,
   duplicated/copied objects, contextual vs uniform recolouring, whole-object
   deletions, and which segmentation level (`1` vs `2`) best explains the task.

Selectors are ordered strictly by MDL (`selector_mdl`: `'all'` > intrinsic >
positional/rank/literal). Optionally accepts a gradient-free
`symbolic.macro_bank.MacroBank` to boost families seen in verified compositions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple
from weakref import WeakKeyDictionary

import numpy as np
from scipy import ndimage

from rl.action_structure import parse_name
from rl.program_env import Position, ProgramEnv
from rl.program_search import family_of, selector_mdl
from rl.strokes import parse_stroke
from symbolic.macro_bank import MacroBank
from symbolic.object_transitions import analyze_object_transitions
from symbolic.selectors import REGION_LEVELS, pieces_of

_STRUCTURE_8 = np.ones((3, 3), dtype=bool)
_TARGET_PIECES_CACHE: "WeakKeyDictionary[ProgramEnv, Dict[int, list]]" = WeakKeyDictionary()

_SHIFT_FAMILIES = frozenset({"shift_object", "shift_clip", "directed_gravity"})
_TURN_FAMILIES = frozenset({
    "rotate90", "rotate180", "rotate270", "fliplr", "flipud",
    "transpose", "anti_transpose", "symmetry_reflection",
})
_COPY_FAMILIES = frozenset({
    "copy_over", "copy_to_centre",
    "copy_beside_N", "copy_beside_S", "copy_beside_E", "copy_beside_W",
})
_MOVE_FAMILIES = _SHIFT_FAMILIES | _TURN_FAMILIES | _COPY_FAMILIES | frozenset({"swap"})
_RELATIONAL_RECOLOR = frozenset({"recolor_by_nearest", "recolor_by_shape_match"})
_RECOLOR_FAMILIES = frozenset({
    "recolor", "part_recolor", "color_inner_part", "stroke_border", "stroke_inside",
}) | _RELATIONAL_RECOLOR
_HOLE_FAMILIES = frozenset({
    "color_inner_holes", "color_outer_holes", "recolor", "stroke_inside", "stroke_box",
})
_HALO_FAMILIES = frozenset({
    "outer_contour", "dense_outer_contour", "contour_connection",
    "stroke_halo4", "stroke_halo8", "stroke_ring", "stroke_border", "stroke_box",
})
_RAY_FAMILIES = frozenset({
    "emission", "emission_with_collision_stop", "emission_with_turn_left_collision",
    "emission_with_turn_right_collision", "emission_with_recolor_collision",
    "emission_with_contour_collision", "emission_with_object_recolor",
    "shortest_path", "background_shortest_path_left", "background_shortest_path_right",
    "stroke_ray_up", "stroke_ray_down", "stroke_ray_left", "stroke_ray_right",
    "stroke_row", "stroke_column", "stroke_cross", "stroke_gap_across", "stroke_gap_down",
    "stroke_same_gap_across", "stroke_same_gap_down",
})


@dataclass
class ZeroShotPrior:
    """Drop-in `NodePrior`-compatible prior computed purely from the current task."""
    family: Dict[str, float]
    colour_weights: Tuple[float, ...]
    removed_colours: Tuple[bool, ...]
    prefer_behind: float
    prefer_regions: float
    value: float
    direction_weights: Dict[str, float] = field(default_factory=dict)
    level_weights: Dict[int, float] = field(default_factory=lambda: {0: 0.25, 1: 0.50, 2: 0.35, 3: 0.25})
    mdl_beta: float = 1.4

    def name_prior(self, name: str) -> float:
        stroke = parse_stroke(name)
        if stroke is not None:
            w = self.prefer_behind if stroke.behind else (1.0 - self.prefer_behind)
            cw = 0.85 if stroke.colour is None else self.colour_weights[stroke.colour]
            return max(w * cw, 1e-4)
        base, colours, direction = parse_name(name)
        dir_w = self.direction_weights.get(direction, 1.0) if direction else 1.0
        if not colours:
            return max(0.65 * dir_w, 1e-4)
        w = self.colour_weights[colours[0]] * dir_w
        if base == "part_recolor" and len(colours) > 1 and not self.removed_colours[colours[1]]:
            w *= 0.05
        return max(w, 1e-4)

    def wording_score(self, wording: tuple) -> float:
        level, first = wording[0], wording[1]
        lvl_w = self.prefer_regions if level in REGION_LEVELS else self.level_weights.get(level, 0.25)
        score = math.log(max(lvl_w, 1e-4)) - self.mdl_beta * selector_mdl(first)
        if len(wording) > 2 and wording[2] is not None:
            score -= self.mdl_beta * selector_mdl(wording[2])
        return score


def _cached_target_pieces(env: ProgramEnv, backgrounds: Tuple[int, ...]) -> Dict[int, list]:
    cached = _TARGET_PIECES_CACHE.get(env)
    if cached is None:
        cached = {
            lv: [pieces_of(tgt, bg, lv) for tgt, bg in zip(env.targets, backgrounds)]
            for lv in (1, 2)
        }
        _TARGET_PIECES_CACHE[env] = cached
    return cached


def task_diff_prior(
    env: ProgramEnv,
    position: Position,
    bank: Optional[MacroBank] = None,
    mdl_beta: float = 1.4,
    use_object_transitions: bool = True,
) -> ZeroShotPrior:
    """Compute a zero-training, task-independent `ZeroShotPrior` for `position`."""
    added_hist = np.zeros(10, dtype=np.int64)
    removed_hist = np.zeros(10, dtype=np.int64)
    tot_wrong = 0
    tot_add = 0
    tot_del = 0
    tot_rec = 0
    tot_hole_add = 0
    tot_adj_add = 0
    fg_conserved = 0
    n_pairs = max(len(position), 1)
    closes = []
    backgrounds = tuple(sc.background for sc in position)

    for scene, target, init_d in zip(position, env.targets, env._distance):
        grid = scene.grid
        bg = scene.background
        wrong = grid != target
        nw = int(wrong.sum())
        closes.append(1.0 - nw / max(init_d, 1))
        if nw == 0:
            continue
        tot_wrong += nw
        added_hist += np.bincount(target[wrong], minlength=10)
        removed_hist += np.bincount(grid[wrong], minlength=10)

        fg_g = grid != bg
        fg_t = target != bg
        if int(fg_g.sum()) == int(fg_t.sum()):
            fg_conserved += 1
        add_m = wrong & (~fg_g) & fg_t
        del_m = wrong & fg_g & (~fg_t)
        rec_m = wrong & fg_g & fg_t
        n_add = int(add_m.sum())
        tot_add += n_add
        tot_del += int(del_m.sum())
        tot_rec += int(rec_m.sum())
        if n_add > 0:
            holes = ndimage.binary_fill_holes(fg_g) & (~fg_g)
            tot_hole_add += int((add_m & holes).sum())
            adj = ndimage.binary_dilation(fg_g, structure=_STRUCTURE_8) & (~fg_g)
            tot_adj_add += int((add_m & adj).sum())

    # Symbolic object-level transition matching (reusing cached Scene.pieces + cached target pieces).
    obj_tr = None
    if use_object_transitions:
        in_pcs = {lv: [sc.pieces(lv) for sc in position] for lv in (1, 2)}
        out_pcs = _cached_target_pieces(env, backgrounds)
        obj_tr = analyze_object_transitions(
            [(sc.grid, tgt) for sc, tgt in zip(position, env.targets)],
            backgrounds=backgrounds,
            levels=(1, 2),
            in_pieces_by_level=in_pcs,
            out_pieces_by_level=out_pcs,
        )

    denom = float(max(tot_wrong, 1))
    add_frac = tot_add / denom
    del_frac = tot_del / denom
    rec_frac = tot_rec / denom
    hole_frac = tot_hole_add / float(max(tot_add, 1))
    adj_frac = tot_adj_add / float(max(tot_add, 1))
    conserved_rate = fg_conserved / n_pairs
    move_signal = min(add_frac, del_frac) * 2.0 + 0.35 * conserved_rate * float(add_frac > 0.1 and del_frac > 0.1)

    # Colour weights purely from this task's remaining target diff:
    added_order = sorted((c for c in range(10) if added_hist[c] > 0), key=lambda c: (-int(added_hist[c]), c))
    col_w = [0.06] * 10
    for rank, col in enumerate(added_order):
        col_w[col] = 1.0 if rank == 0 else (0.72 if rank == 1 else 0.45)
    removed_flags = tuple(bool(removed_hist[c] > 0) for c in range(10))

    # Family scores combining pixel-diff geometry + symbolic object transitions:
    fams = {family_of(n) for n in env.names}
    boosts = bank.family_boosts() if bank is not None else {}
    fam_weights: Dict[str, float] = {}
    for fam in fams:
        w = 0.20
        if fam == "erase":
            w += 2.2 * del_frac * max(0.2, 1.0 - add_frac)
            if obj_tr is not None:
                w += 1.2 * obj_tr.deleted_frac * max(0.2, 1.0 - obj_tr.added_frac)
        if fam in _RECOLOR_FAMILIES:
            w += 2.0 * rec_frac
            if fam in ("recolor", "part_recolor") or fam in _RELATIONAL_RECOLOR:
                w += 0.35 * rec_frac
            if obj_tr is not None:
                w += 1.2 * obj_tr.recolored_frac
                if fam in _RELATIONAL_RECOLOR and obj_tr.contextual_recolor > 0.0:
                    w += 1.1 * obj_tr.recolored_frac
        if fam in _MOVE_FAMILIES:
            w += 1.4 * move_signal
            if obj_tr is not None:
                if fam in _SHIFT_FAMILIES:
                    w += 2.0 * obj_tr.moved_frac
                elif fam in _TURN_FAMILIES:
                    w += 2.0 * obj_tr.turned_frac
                elif fam in _COPY_FAMILIES:
                    w += 2.2 * obj_tr.copied_frac
        if fam in _HOLE_FAMILIES:
            w += 1.9 * add_frac * hole_frac
        if fam in _HALO_FAMILIES:
            w += 1.6 * add_frac * adj_frac
        if fam in _RAY_FAMILIES:
            w += 1.3 * add_frac * max(0.25, 1.0 - hole_frac)
        if fam.startswith("stroke_") and fam not in _HALO_FAMILIES and fam not in _RAY_FAMILIES:
            w += 0.9 * (add_frac + 0.5 * rec_frac)
        w *= boosts.get(fam, 1.0)
        fam_weights[fam] = max(w, 1e-4)

    total_w = sum(fam_weights.values()) or 1.0
    fam_probs = {k: v / total_w for k, v in fam_weights.items()}

    # Adaptive level weights from object-transition match cleanliness:
    level_weights: Dict[int, float] = {0: 0.22, 1: 0.48, 2: 0.38, 3: 0.26}
    dir_weights: Dict[str, float] = {}
    if obj_tr is not None:
        s1 = obj_tr.level_scores.get(1, 0.0)
        s2 = obj_tr.level_scores.get(2, 0.0)
        if s2 > s1 + 0.05:
            level_weights[2], level_weights[1] = 0.52, 0.36
        elif s1 > s2 + 0.05:
            level_weights[1], level_weights[2] = 0.52, 0.36
        dir_weights = obj_tr.direction_weights

    prefer_behind = 0.72 if (add_frac > 0.25 and rec_frac < 0.25) else 0.45
    prefer_regions = 0.55 if (add_frac > 0.20 and hole_frac > 0.25) else 0.20
    mean_close = float(np.mean(closes)) if closes else 0.0

    return ZeroShotPrior(
        family=fam_probs,
        colour_weights=tuple(col_w),
        removed_colours=removed_flags,
        prefer_behind=prefer_behind,
        prefer_regions=prefer_regions,
        value=max(0.0, min(1.0, mean_close)),
        direction_weights=dir_weights,
        level_weights=level_weights,
        mdl_beta=mdl_beta,
    )
