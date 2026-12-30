"""Zero-training, task-independent search prior for `ProgramEnv` (no neural weights, no torch).

Computes a `NodePrior`-compatible ordering over action families, colours, and
selectors strictly from the current task's `(position, env.targets)` diff:
- Pure additions in background holes -> `color_inner_holes`, region `recolor`, `stroke_inside`
- Additions adjacent to existing objects -> `outer_contour`, `dense_outer_contour`, `stroke_halo*`, `stroke_ring`
- Line/ray additions -> `stroke_ray_*`, `stroke_row/col/cross/gap*`, `emission*`
- Pure deletions -> `erase`
- Balanced deletion + addition (conserved foreground) -> `shift*`, `directed_gravity`, `rotate*`, `flip*`, `copy_*`
- Foreground recolouring in place -> `recolor`, `part_recolor`, `recolor_by_*`, `color_inner_part`, `stroke_border`
- Selectors ordered strictly by MDL (`selector_mdl`: `'all'` > intrinsic > positional/rank/literal)

Optionally accepts a gradient-free `symbolic.macro_bank.MacroBank` to mildly
boost families seen in verified cross-task compositions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import ndimage

from rl.action_structure import parse_name
from rl.program_env import Position, ProgramEnv
from rl.program_search import family_of, selector_mdl
from rl.strokes import parse_stroke
from symbolic.macro_bank import MacroBank
from symbolic.selectors import REGION_LEVELS

_STRUCTURE_8 = np.ones((3, 3), dtype=bool)
_STRUCTURE_4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)

_MOVE_FAMILIES = frozenset({
    "shift_object", "shift_clip", "directed_gravity",
    "rotate90", "rotate180", "rotate270", "fliplr", "flipud", "transpose", "anti_transpose",
    "swap", "copy_over", "copy_to_centre", "copy_beside_N", "copy_beside_S", "copy_beside_E", "copy_beside_W",
    "symmetry_reflection",
})
_RECOLOR_FAMILIES = frozenset({
    "recolor", "part_recolor", "recolor_by_nearest", "recolor_by_shape_match",
    "color_inner_part", "stroke_border", "stroke_inside",
})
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
    """Drop-in `NodePrior`-compatible prior computed purely from the current task's diffs."""
    family: Dict[str, float]
    colour_weights: Tuple[float, ...]
    removed_colours: Tuple[bool, ...]
    prefer_behind: float
    prefer_regions: float
    value: float
    mdl_beta: float = 1.4

    def name_prior(self, name: str) -> float:
        stroke = parse_stroke(name)
        if stroke is not None:
            w = self.prefer_behind if stroke.behind else (1.0 - self.prefer_behind)
            cw = 0.85 if stroke.colour is None else self.colour_weights[stroke.colour]
            return max(w * cw, 1e-4)
        base, colours, _ = parse_name(name)
        if not colours:
            return 0.65
        w = self.colour_weights[colours[0]]
        if base == "part_recolor" and len(colours) > 1 and not self.removed_colours[colours[1]]:
            w *= 0.05
        return max(w, 1e-4)

    def wording_score(self, wording: tuple) -> float:
        level, first = wording[0], wording[1]
        lvl_w = self.prefer_regions if level in REGION_LEVELS else (0.50 if level == 1 else 0.35 if level == 2 else 0.25)
        score = math.log(max(lvl_w, 1e-4)) - self.mdl_beta * selector_mdl(first)
        if len(wording) > 2 and wording[2] is not None:
            score -= self.mdl_beta * selector_mdl(wording[2])
        return score


def task_diff_prior(
    env: ProgramEnv,
    position: Position,
    bank: Optional[MacroBank] = None,
    mdl_beta: float = 1.4,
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

    # Family scores from the physical diff geometry:
    fams = {family_of(n) for n in env.names}
    boosts = bank.family_boosts() if bank is not None else {}
    fam_weights: Dict[str, float] = {}
    for fam in fams:
        w = 0.20
        if fam == "erase":
            w += 2.2 * del_frac * max(0.2, 1.0 - add_frac)
        if fam in _RECOLOR_FAMILIES:
            w += 2.0 * rec_frac
            if fam in ("recolor", "part_recolor", "recolor_by_nearest", "recolor_by_shape_match"):
                w += 0.35 * rec_frac
        if fam in _MOVE_FAMILIES:
            w += 1.8 * move_signal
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

    # Prefer `behind=True` strokes when foreground cells stay mostly intact (`rec_frac` low).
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
        mdl_beta=mdl_beta,
    )
