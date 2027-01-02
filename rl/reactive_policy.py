"""Zero-training iterative reactive object policies and residual rule search.

Extends fixed-length `ProgramEnv` synthesis in two complementary directions without
expanding the base Core Knowledge primitive vocabulary or adding dataset training:

1. **Narrowed Per-Pair Search -> MDL Reactive Object Policy (`solve_reactive_policy`)**:
   - Stage 1 (`narrow_reactive_primitives`): uses `symbolic.object_transitions` and
     changed output colours to narrow the base single-object Core Knowledge kernel
     to a handful of task-relevant primitives.
   - Stage 2 (`search_pair_trajectory`): runs fast per-pair A* over individual
     `Piece` objects, allowing **variable trajectory lengths** and **pair-specific
     branching** across training pairs (e.g. 7, 6, 5 steps on train -> 8 on test).
   - Stage 3 (`induce_reactive_program`): induces a minimal-MDL, 100% slot-invariant
     (permutation-equivariant) ordered decision list over explicit object and
     relational predicates, executed in a closed `while` loop until no rule fires
     (`STOP`). Verified by strict Leave-One-Out (`verify_reactive_loo`) on train.

2. **Iterative Residual Rule Search (`solve_residual_rules`)**:
   - When fixed-length `ProgramEnv` search does not close a task but reaches a
     promising partial prefix, tests clean shortest prefixes `k = 1..len(actions)`
     and runs `symbolic.rule_search` on the residual `(prefix(inp_i), out_i)` pairs,
     gated by strict Leave-One-Out verification on train.
"""
from __future__ import annotations

import heapq
import itertools
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from rl.program_env import Action, ProgramEnv
from symbolic import rule_search
from symbolic.cell_features import background as background_of
from symbolic.core_ir import extract_kv
from symbolic.grid_transforms import transformed
from symbolic.macro_bank import MacroBank, abstract_reactive_action
from symbolic.object_transitions import analyze_object_transitions
from symbolic.selectors import Piece, pieces_of

#: Cardinal 1-cell shift deltas shared by shift and gravity primitives.
SHIFT_DIRS: Dict[str, Tuple[int, int]] = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}


# ---------------------------------------------------------------------------
# Fast single-object Core Knowledge primitives (aligned with ProgramEnv)
# ---------------------------------------------------------------------------

def _dominant_colour(grid: np.ndarray, coords: Sequence[Tuple[int, int]]) -> int:
    arr = np.asarray(coords, dtype=np.intp)
    vals = grid[arr[:, 0], arr[:, 1]]
    uniq, cnts = np.unique(vals, return_counts=True)
    return int(uniq[int(np.argmax(cnts))])


def _norm_mask(piece: Piece) -> bytes:
    arr = np.asarray(piece.coords, dtype=np.intp)
    r0, c0 = int(arr[:, 0].min()), int(arr[:, 1].min())
    r1, c1 = int(arr[:, 0].max()) + 1, int(arr[:, 1].max()) + 1
    m = np.zeros((r1 - r0, c1 - c0), dtype=np.uint8)
    m[arr[:, 0] - r0, arr[:, 1] - c0] = 1
    return (r1 - r0).to_bytes(2, "little") + (c1 - c0).to_bytes(2, "little") + m.tobytes()


def _is_divider(piece: Piece, shape: Tuple[int, int]) -> bool:
    """True for grid-spanning divider bars or corner frames (touching >= 2 grid edges
    and thin/hollow), which separate panels rather than serving as legend samples."""
    h, w = shape
    edges = int(piece.min_i == 0) + int(piece.max_i == h - 1) + int(piece.min_j == 0) + int(piece.max_j == w - 1)
    if edges < 2:
        return False
    bh = piece.max_i - piece.min_i + 1
    bw = piece.max_j - piece.min_j + 1
    return bh == 1 or bw == 1 or len(piece.coords) * 2 < bh * bw


def _unique_partner_colour(
    candidates: Sequence[Tuple[int, bool]],
) -> Optional[int]:
    """Given `(colour, is_divider)` pairs for matching reference objects,
    ignore grid-spanning dividers and return the target colour iff unique."""
    non_div = {c for c, div in candidates if not div}
    if len(non_div) == 1:
        return next(iter(non_div))
    return None


def _enclosed_colour_map(grid: np.ndarray, pieces: Sequence[Piece]) -> Dict[int, int]:
    """Map `encloser_colour -> unique_enclosed_colour` across container objects
    that strictly surround another object of a different colour."""
    by_outer: Dict[int, set] = {}
    for j, outer in enumerate(pieces):
        if not outer.coords:
            continue
        ocol = _dominant_colour(grid, outer.coords)
        o_area = len(outer.coords)
        inner_cols = set()
        for k, inner in enumerate(pieces):
            if k == j or not inner.coords or len(inner.coords) >= o_area:
                continue
            if (outer.min_i <= inner.min_i and inner.max_i <= outer.max_i
                    and outer.min_j <= inner.min_j and inner.max_j <= outer.max_j):
                icol = _dominant_colour(grid, inner.coords)
                if icol != ocol:
                    inner_cols.add(icol)
        if len(inner_cols) == 1:
            by_outer.setdefault(ocol, set()).add(next(iter(inner_cols)))
    return {ocol: next(iter(icols)) for ocol, icols in by_outer.items() if len(icols) == 1}


def apply_obj_action(
    grid: np.ndarray,
    piece: Piece,
    action_name: str,
    bg: int,
    pieces: Optional[Sequence[Piece]] = None,
    piece_idx: int = -1,
    orig: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Apply one single-object Core Knowledge primitive to `piece` on `grid`.
    Returns `None` if the action is invalid or a no-op."""
    h, w = grid.shape
    coords = piece.coords
    if not coords:
        return None
    arr = np.asarray(coords, dtype=np.intp)
    rs, cs = arr[:, 0], arr[:, 1]

    if action_name == "restore_orig":
        if orig is None or orig.shape != grid.shape:
            return None
        if np.array_equal(grid[rs, cs], orig[rs, cs]):
            return None
        out = grid.copy()
        out[rs, cs] = orig[rs, cs]
        return out

    if action_name == "erase":
        if np.all(grid[rs, cs] == bg):
            return None
        out = grid.copy()
        out[rs, cs] = bg
        return out

    if action_name.startswith("recolor_"):
        if action_name == "recolor_by_nearest":
            if not pieces or len(pieces) < 2:
                return None
            ci_r, ci_c = float(rs.mean()), float(cs.mean())
            best_d = 1e9
            best_col = None
            for j, other in enumerate(pieces):
                if j == piece_idx or not other.coords:
                    continue
                oarr = np.asarray(other.coords, dtype=np.intp)
                d = float(np.hypot(ci_r - float(oarr[:, 0].mean()), ci_c - float(oarr[:, 1].mean())))
                if d < best_d:
                    best_d = d
                    best_col = _dominant_colour(grid, other.coords)
            if best_col is None or np.all(grid[rs, cs] == best_col):
                return None
            out = grid.copy()
            out[rs, cs] = best_col
            return out

        if action_name == "recolor_by_shape_match":
            if not pieces or len(pieces) < 2:
                return None
            my_mask = _norm_mask(piece)
            my_col = _dominant_colour(grid, coords)
            cands = []
            for j, other in enumerate(pieces):
                if j == piece_idx or not other.coords:
                    continue
                if _norm_mask(other) == my_mask:
                    oc = _dominant_colour(grid, other.coords)
                    if oc != my_col:
                        cands.append((oc, _is_divider(other, grid.shape)))
            partner_col = _unique_partner_colour(cands)
            if partner_col is None or np.all(grid[rs, cs] == partner_col):
                return None
            out = grid.copy()
            out[rs, cs] = partner_col
            return out

        if action_name == "recolor_by_holes_match":
            if not pieces or len(pieces) < 2:
                return None
            my_holes = _exact_hole_count(piece)
            my_col = _dominant_colour(grid, coords)
            cands = []
            for j, other in enumerate(pieces):
                if j == piece_idx or not other.coords:
                    continue
                oc = _dominant_colour(grid, other.coords)
                if oc != my_col and _exact_hole_count(other) == my_holes:
                    cands.append((oc, _is_divider(other, grid.shape)))
            partner_col = _unique_partner_colour(cands)
            if partner_col is None or np.all(grid[rs, cs] == partner_col):
                return None
            out = grid.copy()
            out[rs, cs] = partner_col
            return out

        if action_name == "recolor_by_area_match":
            if not pieces or len(pieces) < 2:
                return None
            my_area = len(coords)
            my_col = _dominant_colour(grid, coords)
            cands = []
            for j, other in enumerate(pieces):
                if j == piece_idx or not other.coords:
                    continue
                if len(other.coords) == my_area:
                    oc = _dominant_colour(grid, other.coords)
                    if oc != my_col:
                        cands.append((oc, _is_divider(other, grid.shape)))
            partner_col = _unique_partner_colour(cands)
            if partner_col is None or np.all(grid[rs, cs] == partner_col):
                return None
            out = grid.copy()
            out[rs, cs] = partner_col
            return out

        if action_name == "recolor_by_kv":
            kv = extract_kv(grid, bg_col=bg)
            my_col = _dominant_colour(grid, coords)
            partner_col = kv.get(my_col)
            if partner_col is None or np.all(grid[rs, cs] == partner_col):
                return None
            out = grid.copy()
            out[rs, cs] = partner_col
            return out

        if action_name == "recolor_by_enclosed_match":
            if not pieces or len(pieces) < 2:
                return None
            my_col = _dominant_colour(grid, coords)
            lookup = _enclosed_colour_map(grid, pieces)
            partner_col = lookup.get(my_col)
            if partner_col is None or np.all(grid[rs, cs] == partner_col):
                return None
            out = grid.copy()
            out[rs, cs] = partner_col
            return out

        if action_name == "recolor_by_touching":
            my_col = _dominant_colour(grid, coords)
            own = np.zeros((h, w), dtype=bool)
            own[rs, cs] = True
            nb_cols = set()
            for r, c in coords:
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < h and 0 <= nc < w and not own[nr, nc]:
                            v = int(grid[nr, nc])
                            if v != bg and v != my_col:
                                nb_cols.add(v)
            if len(nb_cols) != 1:
                return None
            partner_col = next(iter(nb_cols))
            if np.all(grid[rs, cs] == partner_col):
                return None
            out = grid.copy()
            out[rs, cs] = partner_col
            return out

        if action_name == "recolor_by_aligned":
            if not pieces or len(pieces) < 2:
                return None
            my_col = _dominant_colour(grid, coords)
            r0, r1, c0, c1 = piece.min_i, piece.max_i, piece.min_j, piece.max_j
            cands = []
            for j, other in enumerate(pieces):
                if j == piece_idx or not other.coords:
                    continue
                if not (r1 < other.min_i or other.max_i < r0) or not (c1 < other.min_j or other.max_j < c0):
                    oc = _dominant_colour(grid, other.coords)
                    if oc != my_col:
                        cands.append((oc, _is_divider(other, grid.shape)))
            partner_col = _unique_partner_colour(cands)
            if partner_col is None or np.all(grid[rs, cs] == partner_col):
                return None
            out = grid.copy()
            out[rs, cs] = partner_col
            return out

        col = int(action_name.split("_")[1])
        if np.all(grid[rs, cs] == col):
            return None
        out = grid.copy()
        out[rs, cs] = col
        return out

    if action_name in ("dock_aligned_diff", "dock_aligned_same"):
        want_same = (action_name == "dock_aligned_same")
        my_col = _dominant_colour(grid, coords)
        base = grid.copy()
        base[rs, cs] = bg
        best_move = None
        for dr, dc in SHIFT_DIRS.values():
            cur_r, cur_c = rs, cs
            steps = 0
            hit_target = False
            while True:
                nr, nc = cur_r + dr, cur_c + dc
                if np.any(nr < 0) or np.any(nr >= h) or np.any(nc < 0) or np.any(nc >= w):
                    break
                occ = base[nr, nc]
                non_bg = occ[occ != bg]
                if non_bg.size > 0:
                    hit_target = bool(np.any(non_bg == my_col)) if want_same else bool(np.any(non_bg != my_col))
                    break
                cur_r, cur_c = nr, nc
                steps += 1
            if hit_target and steps > 0:
                if best_move is None or steps < best_move[0]:
                    best_move = (steps, cur_r, cur_c)
        if best_move is None:
            return None
        _, tr, tc = best_move
        base[tr, tc] = grid[rs, cs]
        return None if np.array_equal(base, grid) else base

    if action_name == "connect_same_col":
        if not pieces or len(pieces) < 2:
            return None
        my_col = _dominant_colour(grid, coords)
        out = grid.copy()
        changed = False
        for j, other in enumerate(pieces):
            if j == piece_idx or not other.coords:
                continue
            if _dominant_colour(grid, other.coords) != my_col:
                continue
            oarr = np.asarray(other.coords, dtype=np.intp)
            shared_r = set(rs.tolist()) & set(oarr[:, 0].tolist())
            for r in shared_r:
                c_a = cs[rs == r]
                c_b = oarr[oarr[:, 0] == r, 1]
                lo, hi = (int(c_a.max()) + 1, int(c_b.min())) if c_a.max() < c_b.min() else (int(c_b.max()) + 1, int(c_a.min()))
                if lo < hi and np.all(grid[r, lo:hi] == bg):
                    out[r, lo:hi] = my_col
                    changed = True
            shared_c = set(cs.tolist()) & set(oarr[:, 1].tolist())
            for c in shared_c:
                r_a = rs[cs == c]
                r_b = oarr[oarr[:, 1] == c, 0]
                lo, hi = (int(r_a.max()) + 1, int(r_b.min())) if r_a.max() < r_b.min() else (int(r_b.max()) + 1, int(r_a.min()))
                if lo < hi and np.all(grid[lo:hi, c] == bg):
                    out[lo:hi, c] = my_col
                    changed = True
        return out if (changed and not np.array_equal(out, grid)) else None

    if action_name.startswith("extend_"):
        d = action_name.split("_")[1]
        dr, dc = SHIFT_DIRS[d]
        my_col = _dominant_colour(grid, coords)
        out = grid.copy()
        changed = False
        for r, c in coords:
            nr, nc = r + dr, c + dc
            while 0 <= nr < h and 0 <= nc < w and grid[nr, nc] == bg:
                out[nr, nc] = my_col
                changed = True
                nr += dr
                nc += dc
        return out if (changed and not np.array_equal(out, grid)) else None

    if action_name == "fill_bbox":
        r0, r1, c0, c1 = piece.min_i, piece.max_i, piece.min_j, piece.max_j
        sub = grid[r0:r1 + 1, c0:c1 + 1]
        mask = (sub == bg)
        if not mask.any():
            return None
        out = grid.copy()
        out[r0:r1 + 1, c0:c1 + 1][mask] = _dominant_colour(grid, coords)
        return None if np.array_equal(out, grid) else out

    if action_name == "hollow_interior":
        r0, r1, c0, c1 = piece.min_i, piece.max_i, piece.min_j, piece.max_j
        if (r1 - r0 + 1) < 3 or (c1 - c0 + 1) < 3:
            return None
        own = np.zeros((h, w), dtype=bool)
        own[rs, cs] = True
        inner = [
            (r, c) for r, c in coords
            if 0 < r < h - 1 and 0 < c < w - 1
            and own[r - 1, c] and own[r + 1, c] and own[r, c - 1] and own[r, c + 1]
        ]
        if not inner:
            return None
        out = grid.copy()
        ia = np.asarray(inner, dtype=np.intp)
        out[ia[:, 0], ia[:, 1]] = bg
        return None if np.array_equal(out, grid) else out

    if action_name.startswith("shift_"):
        d = action_name.split("_")[1]
        dr, dc = SHIFT_DIRS[d]
        nr, nc = rs + dr, cs + dc
        valid = (nr >= 0) & (nr < h) & (nc >= 0) & (nc < w)
        if not valid.any():
            return None
        out = grid.copy()
        out[rs, cs] = bg
        out[nr[valid], nc[valid]] = grid[rs[valid], cs[valid]]
        return None if np.array_equal(out, grid) else out

    if action_name.startswith("gravity_"):
        d = action_name.split("_")[1]
        dr, dc = SHIFT_DIRS[d]
        base = grid.copy()
        base[rs, cs] = bg
        cur_r, cur_c = rs, cs
        moved = False
        while True:
            nr, nc = cur_r + dr, cur_c + dc
            if np.any(nr < 0) or np.any(nr >= h) or np.any(nc < 0) or np.any(nc >= w):
                break
            if np.any(base[nr, nc] != bg):
                break
            cur_r, cur_c = nr, nc
            moved = True
        if not moved:
            return None
        base[cur_r, cur_c] = grid[rs, cs]
        return None if np.array_equal(base, grid) else base

    if action_name in ("flipud", "fliplr", "rotate90"):
        r0, r1 = int(rs.min()), int(rs.max()) + 1
        c0, c1 = int(cs.min()), int(cs.max()) + 1
        own = np.zeros((h, w), dtype=bool)
        own[rs, cs] = True
        sub_mask = own[r0:r1, c0:c1]
        sub_vals = grid[r0:r1, c0:c1]
        if action_name == "flipud":
            m2, v2 = np.flipud(sub_mask), np.flipud(sub_vals)
        elif action_name == "fliplr":
            m2, v2 = np.fliplr(sub_mask), np.fliplr(sub_vals)
        else:
            if (r1 - r0) != (c1 - c0):
                return None
            m2, v2 = np.rot90(sub_mask, k=-1), np.rot90(sub_vals, k=-1)
        out = grid.copy()
        out[own] = bg
        patch = out[r0:r1, c0:c1]
        patch[m2] = v2[m2]
        return None if np.array_equal(out, grid) else out

    if action_name.startswith("contour_"):
        col = int(action_name.split("_")[1])
        own = np.zeros((h, w), dtype=bool)
        own[rs, cs] = True
        out = grid.copy()
        changed = False
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = rs + dr, cs + dc
                ok = (nr >= 0) & (nr < h) & (nc >= 0) & (nc < w)
                nr, nc = nr[ok], nc[ok]
                mask = (~own[nr, nc]) & (grid[nr, nc] == bg)
                if mask.any():
                    out[nr[mask], nc[mask]] = col
                    changed = True
        return out if (changed and not np.array_equal(out, grid)) else None

    if action_name == "fillholes_by_kv" or action_name.startswith("fillholes_"):
        if action_name == "fillholes_by_kv":
            kv = extract_kv(grid, bg_col=bg)
            my_col = _dominant_colour(grid, coords)
            col_opt = kv.get(my_col)
            if col_opt is None:
                return None
            col = int(col_opt)
        else:
            col = int(action_name.split("_")[1])
        r0, r1 = int(rs.min()), int(rs.max()) + 1
        c0, c1 = int(cs.min()), int(cs.max()) + 1
        bh, bw = r1 - r0, c1 - c0
        if bh < 3 or bw < 3:
            return None
        own = np.zeros((bh, bw), dtype=bool)
        own[rs - r0, cs - c0] = True
        ext = np.zeros((bh, bw), dtype=bool)
        stack = []
        for rr in range(bh):
            for cc in (0, bw - 1):
                if not own[rr, cc] and not ext[rr, cc]:
                    ext[rr, cc] = True
                    stack.append((rr, cc))
        for cc in range(bw):
            for rr in (0, bh - 1):
                if not own[rr, cc] and not ext[rr, cc]:
                    ext[rr, cc] = True
                    stack.append((rr, cc))
        while stack:
            cr, cc = stack.pop()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < bh and 0 <= nc < bw and not own[nr, nc] and not ext[nr, nc]:
                    ext[nr, nc] = True
                    stack.append((nr, nc))
        holes = (~own) & (~ext)
        if not holes.any():
            return None
        out = grid.copy()
        hr, hc = np.nonzero(holes)
        out[hr + r0, hc + c0] = col
        return None if np.array_equal(out, grid) else out

    return None


# ---------------------------------------------------------------------------
# Stage 1: Zero-training narrowing via symbolic.object_transitions
# ---------------------------------------------------------------------------

def narrow_reactive_primitives(
    train_pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[Tuple[int, ...], List[str]]:
    """Return `(ordered_levels, narrowed_action_names)` from pure task analysis."""
    bgs = [background_of(inp) for inp, _ in train_pairs]
    trans = analyze_object_transitions(train_pairs, bgs)
    if trans.level_scores.get(1, 0.0) >= trans.level_scores.get(2, 0.0):
        levels = (1, 2)
    else:
        levels = (2, 1)

    added_cols = set()
    removed_any = False
    added_any = False
    recolored_any = False
    for (inp, out), bg in zip(train_pairs, bgs):
        diff = inp != out
        if not diff.any():
            continue
        out_diff = out[diff]
        inp_diff = inp[diff]
        for c in np.unique(out_diff):
            if int(c) != bg:
                added_cols.add(int(c))
        if np.any((inp_diff != bg) & (out_diff == bg)):
            removed_any = True
        if np.any((inp_diff == bg) & (out_diff != bg)):
            added_any = True
        if np.any((inp_diff != bg) & (out_diff != bg)):
            recolored_any = True

    actions: List[str] = []

    has_kv = all(bool(extract_kv(inp, bg_col=bg)) for (inp, _), bg in zip(train_pairs, bgs))
    if has_kv:
        if added_any:
            actions.append("fillholes_by_kv")
        if recolored_any or added_cols:
            actions.append("recolor_by_kv")

    # Non-destructive transforms BEFORE `erase` so marker/legend objects remain
    # observable while other objects react to them (and direct `recolor_<c>`
    # before relational `recolor_by_*` so A* doesn't pick brittle ping-pong moves).
    if recolored_any or trans.recolored_frac > 0.02 or trans.contextual_recolor > 0.02 or (added_cols and not added_any):
        for c in sorted(added_cols):
            actions.append(f"recolor_{c}")
        if trans.contextual_recolor > 0.02 or len(added_cols) >= 2:
            actions.extend([
                "recolor_by_shape_match",
                "recolor_by_holes_match",
                "recolor_by_area_match",
                "recolor_by_enclosed_match",
                "recolor_by_nearest",
            ])
    elif added_cols and len(added_cols) <= 4:
        for c in sorted(added_cols):
            actions.append(f"recolor_{c}")

    if trans.moved_frac > 0.02 or (removed_any and added_any):
        dir_w = trans.direction_weights
        cardinal = [d for d in ("N", "S", "E", "W") if dir_w.get(d, 0.0) > 0.05]
        if not cardinal:
            cardinal = ["N", "S", "E", "W"]
        actions.extend(["dock_aligned_diff", "dock_aligned_same"])
        for d in cardinal:
            actions.append(f"gravity_{d}")
        for d in cardinal:
            actions.append(f"shift_{d}")

    if trans.turned_frac > 0.02:
        actions.extend(["flipud", "fliplr", "rotate90"])

    if added_any:
        actions.extend(["connect_same_col", "fill_bbox"])
        dir_w = trans.direction_weights
        ext_dirs = [d for d in ("N", "S", "E", "W") if dir_w.get(d, 0.0) > 0.05] or ["N", "S", "E", "W"]
        for d in ext_dirs:
            actions.append(f"extend_{d}")
        if len(added_cols) <= 3:
            for c in sorted(added_cols):
                actions.append(f"fillholes_{c}")
                actions.append(f"contour_{c}")

    if removed_any or trans.deleted_frac > 0.02:
        actions.extend(["hollow_interior", "erase"])

    return levels, list(dict.fromkeys(actions))


# ---------------------------------------------------------------------------
# Stage 2: Fast per-pair variable-length A* over narrowed primitives
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StepRecord:
    grid: np.ndarray
    piece_idx: int
    action_idx: int


def _centroid_tiebreak(cur: np.ndarray, target: np.ndarray, bg: int) -> float:
    """Fast normalized L1 displacement between foreground mass centers of `cur` and `target`.
    Breaks zero-gradient Hamming plateaus during multi-step object `shift_*` trajectories."""
    cr, cc = np.nonzero(cur != bg)
    tr, tc = np.nonzero(target != bg)
    if cr.size == 0 or tr.size == 0:
        return 0.0
    h, w = cur.shape
    return (abs(float(cr.mean()) - float(tr.mean())) + abs(float(cc.mean()) - float(tc.mean()))) / float(h + w)


def search_pair_trajectory(
    inp: np.ndarray,
    target: np.ndarray,
    level: int,
    actions: Sequence[str],
    max_steps: int = 16,
    max_expansions: int = 600,
    timeout_s: float = 0.45,
    orig: Optional[np.ndarray] = None,
) -> Optional[List[StepRecord]]:
    """Find a variable-length single-object trajectory from `inp` to `target`."""
    if np.array_equal(inp, target):
        return []
    bg = background_of(inp)
    init_diff = max(int((inp != target).sum()), 1)
    has_shift = any(a.startswith("shift_") for a in actions)
    deadline = time.time() + timeout_s

    counter = 0
    best_depth = {inp.tobytes(): 0}
    heap = [(1.0, counter, 0, inp, ())]
    expansions = 0

    while heap and expansions < max_expansions and time.time() < deadline:
        _, _, depth, cur, traj = heapq.heappop(heap)
        if depth >= max_steps:
            continue
        expansions += 1
        pieces = pieces_of(cur, bg, level)
        if not pieces or len(pieces) > 40:
            continue

        cur_diff = int((cur != target).sum())
        for p_idx, piece in enumerate(pieces):
            for a_idx, a_name in enumerate(actions):
                nxt = apply_obj_action(cur, piece, a_name, bg, pieces=pieces, piece_idx=p_idx, orig=orig)
                if nxt is None:
                    continue
                if np.array_equal(nxt, target):
                    return [*traj, StepRecord(cur, p_idx, a_idx)]
                key = nxt.tobytes()
                nd = depth + 1
                if best_depth.get(key, 999) <= nd:
                    continue
                nxt_diff = int((nxt != target).sum())
                if nd >= 3 and nxt_diff > cur_diff + max(4, init_diff // 4):
                    continue
                best_depth[key] = nd
                centroid_pen = 0.15 * _centroid_tiebreak(nxt, target, bg) if has_shift else 0.0
                f_val = (nxt_diff / init_diff) + centroid_pen + 0.03 * nd
                counter += 1
                heapq.heappush(heap, (f_val, counter, nd, nxt, (*traj, StepRecord(cur, p_idx, a_idx))))
    return None


# ---------------------------------------------------------------------------
# Stage 3: Slot-invariant object + relational predicates & MDL rule induction
# ---------------------------------------------------------------------------

def _exact_hole_count(piece: Piece) -> int:
    arr = np.asarray(piece.coords, dtype=np.intp)
    r0, r1 = int(arr[:, 0].min()), int(arr[:, 0].max()) + 1
    c0, c1 = int(arr[:, 1].min()), int(arr[:, 1].max()) + 1
    bh, bw = r1 - r0, c1 - c0
    if bh < 3 or bw < 3:
        return 0
    own = np.zeros((bh, bw), dtype=bool)
    own[arr[:, 0] - r0, arr[:, 1] - c0] = True
    ext = np.zeros((bh, bw), dtype=bool)
    stack = []
    for rr in range(bh):
        for cc in (0, bw - 1):
            if not own[rr, cc] and not ext[rr, cc]:
                ext[rr, cc] = True
                stack.append((rr, cc))
    for cc in range(bw):
        for rr in (0, bh - 1):
            if not own[rr, cc] and not ext[rr, cc]:
                ext[rr, cc] = True
                stack.append((rr, cc))
    while stack:
        cr, cc = stack.pop()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < bh and 0 <= nc < bw and not own[nr, nc] and not ext[nr, nc]:
                ext[nr, nc] = True
                stack.append((nr, nc))
    holes = (~own) & (~ext)
    if not holes.any():
        return 0
    seen = np.zeros_like(holes)
    cnt = 0
    for rr in range(bh):
        for cc in range(bw):
            if holes[rr, cc] and not seen[rr, cc]:
                cnt += 1
                st = [(rr, cc)]
                seen[rr, cc] = True
                while st:
                    cr, cc2 = st.pop()
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc2 + dc
                        if 0 <= nr < bh and 0 <= nc < bw and holes[nr, nc] and not seen[nr, nc]:
                            seen[nr, nc] = True
                            st.append((nr, nc))
    return cnt


def object_predicates(
    grid: np.ndarray,
    pieces: Sequence[Piece],
    bg: int,
    orig: Optional[np.ndarray] = None,
) -> List[Dict[str, bool]]:
    """Compute human-readable boolean Core Knowledge predicates per `Piece`.
    100% permutation-equivariant (no slot indices, no raw grid coordinates)."""
    n = len(pieces)
    if n == 0:
        return []
    h, w = grid.shape
    areas = [len(p.coords) for p in pieces]
    max_area, min_area = max(areas), min(areas)
    med_area = float(np.median(areas))

    bboxes = []
    centers = []
    dom_cols = []
    all_cols_per = []
    masks = []
    holes = []
    sub_masks = []
    sym_uds = []
    sym_lrs = []
    fills_boxes = []
    top_heavys = []

    for p in pieces:
        arr = np.asarray(p.coords, dtype=np.intp)
        r0, r1 = int(arr[:, 0].min()), int(arr[:, 0].max())
        c0, c1 = int(arr[:, 1].min()), int(arr[:, 1].max())
        bh, bw = r1 - r0 + 1, c1 - c0 + 1
        bboxes.append((r0, r1, c0, c1))
        centers.append((float(arr[:, 0].mean()), float(arr[:, 1].mean())))
        vals = grid[arr[:, 0], arr[:, 1]]
        uniq, cnts = np.unique(vals, return_counts=True)
        dom_cols.append(int(uniq[int(np.argmax(cnts))]))
        all_cols_per.append(frozenset(int(c) for c in uniq))
        masks.append(_norm_mask(p))
        holes.append(_exact_hole_count(p))
        sm = np.zeros((bh, bw), dtype=bool)
        sm[arr[:, 0] - r0, arr[:, 1] - c0] = True
        sub_masks.append(sm)
        sym_uds.append(bool(np.array_equal(sm, np.flipud(sm))))
        sym_lrs.append(bool(np.array_equal(sm, np.fliplr(sm))))
        fills_boxes.append(len(p.coords) == bh * bw)
        top_heavys.append(bool(int(sm[0, :].sum()) > int(sm[-1, :].sum())))

    col_counts: Dict[int, int] = {}
    for c in dom_cols:
        col_counts[c] = col_counts.get(c, 0) + 1
    max_cc = max(col_counts.values())
    min_cc = min(col_counts.values())

    shape_counts: Dict[bytes, int] = {}
    for m in masks:
        shape_counts[m] = shape_counts.get(m, 0) + 1

    area_counts: Dict[int, int] = {}
    for a in areas:
        area_counts[a] = area_counts.get(a, 0) + 1

    min_r0 = min(b[0] for b in bboxes)
    max_r1 = max(b[1] for b in bboxes)
    min_c0 = min(b[2] for b in bboxes)
    max_c1 = max(b[3] for b in bboxes)

    owner = np.full((h, w), -1, dtype=np.int32)
    for idx, p in enumerate(pieces):
        arr = np.asarray(p.coords, dtype=np.intp)
        owner[arr[:, 0], arr[:, 1]] = idx

    # Precompute relational colour-lookup context across all pieces
    edge_flags = [_is_divider(p, (h, w)) for p in pieces]
    enclosed_lookup = _enclosed_colour_map(grid, pieces)
    kv_lookup = extract_kv(grid, bg_col=bg)
    inside_cols = set()
    for i_idx in range(n):
        ir0, ir1, ic0, ic1 = bboxes[i_idx]
        for j_idx in range(n):
            if j_idx == i_idx or areas[j_idx] <= areas[i_idx]:
                continue
            jr0, jr1, jc0, jc1 = bboxes[j_idx]
            if jr0 <= ir0 and ir1 <= jr1 and jc0 <= ic0 and ic1 <= jc1:
                inside_cols.add(dom_cols[i_idx])
                break

    # Identify unique smallest object (general legend/key context when n >= 2)
    smallest_idxs = [idx for idx, a in enumerate(areas) if a == min_area]
    key_idx = smallest_idxs[0] if (n >= 2 and len(smallest_idxs) == 1) else -1

    out: List[Dict[str, bool]] = []
    for i, p in enumerate(pieces):
        r0, r1, c0, c1 = bboxes[i]
        bh, bw = r1 - r0 + 1, c1 - c0 + 1
        area = areas[i]
        col = dom_cols[i]
        ci_r, ci_c = centers[i]
        hc = holes[i]
        sym_ud = sym_uds[i]
        sym_lr = sym_lrs[i]

        adj_4 = set()
        adj_8 = set()
        for r, c in p.coords:
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w:
                        oid = int(owner[nr, nc])
                        if oid != -1 and oid != i:
                            adj_8.add(oid)
                            if dr == 0 or dc == 0:
                                adj_4.add(oid)

        has_N = has_S = has_E = has_W = False
        aligned_same = aligned_diff = False
        inside_other = encloses_other = False
        enclosed_cnt = 0
        shape_cands: List[Tuple[int, bool]] = []
        holes_cands: List[Tuple[int, bool]] = []
        area_cands: List[Tuple[int, bool]] = []
        nearest_col = -1
        d_near = 1e9
        for j in range(n):
            if j == i:
                continue
            jr0, jr1, jc0, jc1 = bboxes[j]
            jc_r, jc_c = centers[j]
            d = float(np.hypot(ci_r - jc_r, ci_c - jc_c))
            if d < d_near:
                d_near = d
                nearest_col = dom_cols[j]
            row_ov = not (r1 < jr0 or jr1 < r0)
            col_ov = not (c1 < jc0 or jc1 < c0)
            if col_ov:
                if jr1 < r0:
                    has_N = True
                if jr0 > r1:
                    has_S = True
            if row_ov:
                if jc1 < c0:
                    has_W = True
                if jc0 > c1:
                    has_E = True
            if row_ov or col_ov:
                if dom_cols[j] == col:
                    aligned_same = True
                else:
                    aligned_diff = True
            if jr0 <= r0 and r1 <= jr1 and jc0 <= c0 and c1 <= jc1 and areas[j] >= area:
                inside_other = True
            if r0 <= jr0 and jr1 <= r1 and c0 <= jc0 and jc1 <= c1 and area >= areas[j]:
                encloses_other = True
                if area > areas[j]:
                    enclosed_cnt += 1
            if dom_cols[j] != col:
                if masks[j] == masks[i]:
                    shape_cands.append((dom_cols[j], edge_flags[j]))
                if holes[j] == hc:
                    holes_cands.append((dom_cols[j], edge_flags[j]))
                if areas[j] == area:
                    area_cands.append((dom_cols[j], edge_flags[j]))

        touch_diff_cols = {dom_cols[j] for j in adj_8 if dom_cols[j] != col}

        preds: Dict[str, bool] = {
            # Colour relativity
            "is_commonest_col": col_counts[col] == max_cc,
            "is_rarest_col": col_counts[col] == min_cc,
            "is_unique_col": col_counts[col] == 1,
            "is_multicolor": len(all_cols_per[i]) > 1,
            # Size & geometry
            "is_largest": area == max_area,
            "is_smallest": area == min_area,
            "area_gt_med": area > med_area,
            "area_le_1": area <= 1,
            "area_le_2": area <= 2,
            "area_le_3": area <= 3,
            "area_le_4": area <= 4,
            "area_ge_5": area >= 5,
            "area_ge_9": area >= 9,
            "is_unique_area": area_counts[area] == 1,
            "fills_box": fills_boxes[i],
            "is_square": bh == bw,
            "is_horiz": bh == 1 and bw > 1,
            "is_vert": bw == 1 and bh > 1,
            "is_line": (bh == 1 or bw == 1) and area > 1,
            "has_hole": hc >= 1,
            "holes_eq_1": hc == 1,
            "holes_ge_2": hc >= 2,
            "sym_ud": sym_ud,
            "sym_lr": sym_lr,
            "sym_both": sym_ud and sym_lr,
            # Boundary & relative extrema
            "touch_N": r0 == 0,
            "touch_S": r1 == h - 1,
            "touch_E": c1 == w - 1,
            "touch_W": c0 == 0,
            "touch_edge": (r0 == 0 or r1 == h - 1 or c0 == 0 or c1 == w - 1),
            "is_topmost": r0 == min_r0,
            "is_bottommost": r1 == max_r1,
            "is_leftmost": c0 == min_c0,
            "is_rightmost": c1 == max_c1,
            # Relational
            "touches_any": bool(adj_8),
            "touches_4": bool(adj_4),
            "touches_diff_col": any(dom_cols[j] != col for j in adj_8),
            "touches_same_col": any(dom_cols[j] == col for j in adj_8),
            "touches_larger": any(areas[j] > area for j in adj_8),
            "touches_smaller": any(areas[j] < area for j in adj_8),
            "has_other_N": has_N,
            "has_other_S": has_S,
            "has_other_E": has_E,
            "has_other_W": has_W,
            "aligned_same": aligned_same,
            "aligned_diff": aligned_diff,
            "has_shape_twin": shape_counts[masks[i]] > 1,
            "has_shape_twin_diff_col": _unique_partner_colour(shape_cands) is not None,
            "has_holes_twin_diff_col": _unique_partner_colour(holes_cands) is not None,
            "has_area_twin_diff_col": _unique_partner_colour(area_cands) is not None,
            "has_enclosed_match": col in enclosed_lookup,
            "has_kv_match": col in kv_lookup,
            "has_unique_touch_col": len(touch_diff_cols) == 1,
            "is_col_inside_other": col in inside_cols,
            "inside_other": inside_other,
            "encloses_other": encloses_other,
            "enclosed_cnt_eq_1": enclosed_cnt == 1,
            "enclosed_cnt_ge_2": enclosed_cnt >= 2,
        }

        # General legend/key object context (unique smallest other object on grid)
        if key_idx != -1 and key_idx != i:
            kr0, kr1, kc0, kc1 = bboxes[key_idx]
            kbh, kbw = kr1 - kr0 + 1, kc1 - kc0 + 1
            preds["key_sym_ud"] = sym_uds[key_idx]
            preds["key_sym_lr"] = sym_lrs[key_idx]
            preds["key_fills_box"] = fills_boxes[key_idx]
            preds["key_is_square"] = (kbh == kbw)
            preds["key_has_hole"] = (holes[key_idx] >= 1)
            preds["key_top_heavy"] = top_heavys[key_idx]
            preds["key_area_le_4"] = (areas[key_idx] <= 4)
        else:
            preds["key_sym_ud"] = False
            preds["key_sym_lr"] = False
            preds["key_fills_box"] = False
            preds["key_is_square"] = False
            preds["key_has_hole"] = False
            preds["key_top_heavy"] = False
            preds["key_area_le_4"] = False

        touch_cols = {dom_cols[j] for j in adj_8}
        for c in range(10):
            if c == bg:
                continue
            preds[f"col=={c}"] = (col == c)
            preds[f"touch_col=={c}"] = (c in touch_cols)
            preds[f"near_col=={c}"] = (nearest_col == c)

        if orig is not None and orig.shape == grid.shape:
            obg = background_of(orig)
            arr_p = np.asarray(p.coords, dtype=np.intp)
            ovals = orig[arr_p[:, 0], arr_p[:, 1]]
            gvals = grid[arr_p[:, 0], arr_p[:, 1]]
            preds["changed_from_orig"] = bool(np.any(gvals != ovals))
            preds["orig_all_bg"] = bool(np.all(ovals == obg))
            preds["orig_has_fg"] = bool(np.any(ovals != obg))
            odom = _dominant_colour(orig, p.coords)
            for c in range(10):
                if c != obg:
                    preds[f"orig_col=={c}"] = (odom == c)
        out.append(preds)
    return out


_POSITIONAL_EXTREMA = frozenset({
    "is_topmost", "is_bottommost", "is_leftmost", "is_rightmost",
    "touch_N", "touch_S", "touch_E", "touch_W",
})
_RELATIONAL_MATCH_PREDS = frozenset({
    "has_shape_twin_diff_col", "has_holes_twin_diff_col",
    "has_area_twin_diff_col", "has_enclosed_match",
    "has_kv_match", "has_unique_touch_col", "is_col_inside_other",
})


def _lit_cost(lit: Tuple[str, bool]) -> float:
    name, val = lit
    base = 1.0 if val else 1.05
    if name in _RELATIONAL_MATCH_PREDS:
        base -= 0.15
    elif name in _POSITIONAL_EXTREMA:
        base += 0.25
    elif name.startswith(("col==", "touch_col==", "near_col==")):
        base += 0.15
    return base


@dataclass(frozen=True)
class ReactiveRule:
    """One production rule in a closed-loop reactive object policy."""
    action: str
    clauses: Tuple[Tuple[Tuple[str, bool], ...], ...]  # DNF: OR of AND-clauses

    @property
    def cost(self) -> float:
        return sum(_lit_cost(lit) for cl in self.clauses for lit in cl) + 0.5 * max(len(self.clauses) - 1, 0)

    def matches(self, preds: Dict[str, bool]) -> bool:
        if not self.clauses or self.clauses == ((),):
            return True
        for clause in self.clauses:
            if all(preds.get(name, False) == val for name, val in clause):
                return True
        return False

    def describe(self) -> str:
        if not self.clauses or self.clauses == ((),):
            return f"ALL -> {self.action}"
        parts = []
        for cl in self.clauses:
            lits = [name if val else f"not {name}" for name, val in cl]
            parts.append("(" + " and ".join(lits) + ")")
        return f"({' or '.join(parts)}) -> {self.action}"


def induce_predicate_for_action(
    pos_feats: Sequence[Dict[str, bool]],
    neg_feats: Sequence[Dict[str, bool]],
    max_clauses: int = 2,
    pred_discounts: Optional[Dict[str, float]] = None,
) -> List[Tuple[Tuple[Tuple[str, bool], ...], ...]]:
    """Find minimal-MDL predicates matching ALL `pos_feats` and ZERO `neg_feats`."""
    n_pos = len(pos_feats)
    n_neg = len(neg_feats)
    if n_pos == 0:
        return []
    full_pos = (1 << n_pos) - 1
    if n_neg == 0:
        return [((),)]

    all_keys = sorted(set().union(*(d.keys() for d in pos_feats)))
    lits: List[Tuple[Tuple[str, bool], int, int, float]] = []
    seen_masks = set()
    full_neg = (1 << n_neg) - 1
    for name in all_keys:
        disc = pred_discounts.get(name, 0.0) if pred_discounts else 0.0
        for val in (True, False):
            pm = 0
            for i, d in enumerate(pos_feats):
                if d.get(name, False) == val:
                    pm |= (1 << i)
            if pm == 0:
                continue
            nm = 0
            for i, d in enumerate(neg_feats):
                if d.get(name, False) == val:
                    nm |= (1 << i)
            if pm == full_pos and nm == full_neg:
                continue
            key = (pm, nm)
            if key in seen_masks:
                continue
            seen_masks.add(key)
            lits.append(((name, val), pm, nm, _lit_cost((name, val)) - disc))

    lits.sort(key=lambda x: x[3])
    found: List[Tuple[float, Tuple[Tuple[Tuple[str, bool], ...], ...]]] = []

    # 1. Single-literal rules
    for lit, pm, nm, c in lits:
        if pm == full_pos and nm == 0:
            found.append((c, ((lit,),)))
            if len(found) >= 3:
                break
    if found:
        return [cl for _, cl in sorted(found, key=lambda x: x[0])[:3]]

    # 2. 2-literal conjunctions
    pos_all = [x for x in lits if x[1] == full_pos]
    for i in range(len(pos_all)):
        l1, _, nm1, c1 = pos_all[i]
        for j in range(i + 1, len(pos_all)):
            l2, _, nm2, c2 = pos_all[j]
            if (nm1 & nm2) == 0:
                found.append((c1 + c2, ((l1, l2),)))
                if len(found) >= 24:
                    break
        if len(found) >= 24:
            break
    if found:
        return [cl for _, cl in sorted(found, key=lambda x: x[0])[:4]]

    # 3. 3-literal conjunctions
    for i in range(min(len(pos_all), 35)):
        l1, _, nm1, c1 = pos_all[i]
        for j in range(i + 1, min(len(pos_all), 35)):
            l2, _, nm2, c2 = pos_all[j]
            nm12 = nm1 & nm2
            if nm12 == nm1 or nm12 == nm2:
                continue
            for k in range(j + 1, min(len(pos_all), 35)):
                l3, _, nm3, c3 = pos_all[k]
                if (nm12 & nm3) == 0:
                    found.append((c1 + c2 + c3, ((l1, l2, l3),)))
                    break
            if len(found) >= 4:
                break
        if len(found) >= 4:
            break
    if found:
        return [cl for _, cl in sorted(found, key=lambda x: x[0])[:3]]

    # 4. 2-clause DNF of pure 1- or 2-literal clauses
    if max_clauses >= 2:
        pure_clauses: List[Tuple[float, int, Tuple[Tuple[str, bool], ...]]] = []
        seen_pm = set()
        for lit, pm, nm, c in lits:
            if nm == 0 and pm not in seen_pm:
                seen_pm.add(pm)
                pure_clauses.append((c, pm, (lit,)))
        top_lits = lits[:45]
        for i in range(len(top_lits)):
            l1, pm1, nm1, c1 = top_lits[i]
            if nm1 == 0:
                continue
            for j in range(i + 1, len(top_lits)):
                l2, pm2, nm2, c2 = top_lits[j]
                if (nm1 & nm2) == 0:
                    pm12 = pm1 & pm2
                    if pm12 != 0 and pm12 not in seen_pm:
                        seen_pm.add(pm12)
                        pure_clauses.append((c1 + c2, pm12, (l1, l2)))
        pure_clauses.sort(key=lambda x: (x[0], -bin(x[1]).count("1")))
        for i in range(min(len(pure_clauses), 60)):
            c1, pm1, cl1 = pure_clauses[i]
            for j in range(i + 1, min(len(pure_clauses), 60)):
                c2, pm2, cl2 = pure_clauses[j]
                if (pm1 | pm2) == full_pos:
                    found.append((c1 + c2 + 0.5, (cl1, cl2)))
                    if len(found) >= 4:
                        break
            if len(found) >= 4:
                break

    return [cl for _, cl in sorted(found, key=lambda x: x[0])[:3]]


def run_reactive_rules(
    rules: Sequence[ReactiveRule],
    inp: np.ndarray,
    level: int,
    max_steps: int = 24,
    orig: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, int]:
    """Execute reactive object rules in a closed loop until no valid rule fires (STOP)."""
    bg = background_of(inp)
    cur = np.asarray(inp).copy()
    visited = {cur.tobytes()}
    for step in range(max_steps):
        pieces = pieces_of(cur, bg, level)
        if not pieces:
            return cur, step
        preds_list = object_predicates(cur, pieces, bg, orig=orig)
        fired = False
        for rule in rules:
            for p_idx, (piece, preds) in enumerate(zip(pieces, preds_list)):
                if not rule.matches(preds):
                    continue
                nxt = apply_obj_action(cur, piece, rule.action, bg, pieces=pieces, piece_idx=p_idx, orig=orig)
                if nxt is None:
                    continue
                key = nxt.tobytes()
                if key in visited:
                    continue
                visited.add(key)
                cur = nxt
                fired = True
                break
            if fired:
                break
        if not fired:
            return cur, step
    return cur, max_steps


def induce_reactive_program(
    trajs: Sequence[Tuple[np.ndarray, np.ndarray, List[StepRecord]]],
    level: int,
    actions: Sequence[str],
    max_steps: int = 24,
    pred_discounts: Optional[Dict[str, float]] = None,
    orig_inputs: Optional[Sequence[Optional[np.ndarray]]] = None,
) -> Optional[List[ReactiveRule]]:
    """Induce a minimal-MDL closed-loop ReactiveRule list from per-pair trajectories
    and verify 100% closed-loop reproduction on all `trajs`."""
    used_action_idxs = sorted({rec.action_idx for _, _, tr in trajs for rec in tr})
    if not used_action_idxs or len(used_action_idxs) > 5:
        return None

    pos_by_a: Dict[int, List[Dict[str, bool]]] = {a: [] for a in used_action_idxs}
    neg_by_a: Dict[int, List[Dict[str, bool]]] = {a: [] for a in used_action_idxs}
    # For fallback/destructive `erase`, also track negatives strictly outside objects
    # handled by higher-priority non-destructive actions (decision-list cascade).
    cascade_neg_erase: List[Dict[str, bool]] = []
    erase_idx = next((a for a in used_action_idxs if actions[a] == "erase"), None)
    non_erase_idxs = [a for a in used_action_idxs if a != erase_idx]

    for t_idx, (inp, target, tr) in enumerate(trajs):
        orig = orig_inputs[t_idx] if (orig_inputs is not None and t_idx < len(orig_inputs)) else None
        bg = background_of(inp)
        for rec in tr:
            pieces = pieces_of(rec.grid, bg, level)
            if not pieces or rec.piece_idx >= len(pieces):
                continue
            preds_list = object_predicates(rec.grid, pieces, bg, orig=orig)
            pos_by_a[rec.action_idx].append(preds_list[rec.piece_idx])

            cur_diff = int((rec.grid != target).sum())
            handled_by_other = set()
            if erase_idx is not None and non_erase_idxs:
                for j, piece in enumerate(pieces):
                    for oa in non_erase_idxs:
                        nxt_o = apply_obj_action(rec.grid, piece, actions[oa], bg, pieces=pieces, piece_idx=j, orig=orig)
                        if nxt_o is not None and int((nxt_o != target).sum()) < cur_diff:
                            handled_by_other.add(j)
                            break
            for a_idx in used_action_idxs:
                a_name = actions[a_idx]
                for j, piece in enumerate(pieces):
                    if j == rec.piece_idx and a_idx == rec.action_idx:
                        continue
                    nxt = apply_obj_action(rec.grid, piece, a_name, bg, pieces=pieces, piece_idx=j, orig=orig)
                    if nxt is None:
                        continue
                    nxt_diff = int((nxt != target).sum())
                    # On the acted-on object itself, any competing action that fails to
                    # strictly reduce diff (e.g. painting the wrong target colour, where
                    # nxt_diff == cur_diff) is a sound negative example.
                    if nxt_diff > cur_diff or (j == rec.piece_idx and nxt_diff >= cur_diff):
                        neg_by_a[a_idx].append(preds_list[j])
                        if a_idx == erase_idx and j not in handled_by_other:
                            cascade_neg_erase.append(preds_list[j])

        # Terminal STOP negatives: at `target`, no rule may validly fire
        t_pieces = pieces_of(target, bg, level)
        if t_pieces:
            t_preds = object_predicates(target, t_pieces, bg, orig=orig)
            for a_idx in used_action_idxs:
                a_name = actions[a_idx]
                for j, piece in enumerate(t_pieces):
                    if apply_obj_action(target, piece, a_name, bg, pieces=t_pieces, piece_idx=j, orig=orig) is not None:
                        neg_by_a[a_idx].append(t_preds[j])
                        if a_idx == erase_idx:
                            cascade_neg_erase.append(t_preds[j])

    cands_per_a: List[List[ReactiveRule]] = []
    for a_idx in used_action_idxs:
        a_name = actions[a_idx]
        clauses_list = list(induce_predicate_for_action(
            pos_by_a[a_idx], neg_by_a[a_idx], pred_discounts=pred_discounts,
        ))
        if a_idx == erase_idx and non_erase_idxs:
            for cl in induce_predicate_for_action(
                pos_by_a[a_idx], cascade_neg_erase, pred_discounts=pred_discounts,
            ):
                if cl not in clauses_list:
                    clauses_list.append(cl)
        if not clauses_list:
            return None
        rules_for_a = sorted([ReactiveRule(a_name, cl) for cl in clauses_list], key=lambda r: r.cost)[:3]
        cands_per_a.append(rules_for_a)

    def _joint_cost(rs: Sequence[ReactiveRule]) -> float:
        # Joint MDL: penalise introducing extra distinct predicate symbols across rules
        # (reusing an already-active predicate like `col==5` is simpler than inventing a new one).
        distinct_preds = {name for r in rs for cl in r.clauses for name, _ in cl}
        return sum(r.cost for r in rs) + 0.35 * len(distinct_preds)

    combos = sorted(itertools.product(*cands_per_a), key=_joint_cost)[:64]
    best_prog: Optional[List[ReactiveRule]] = None
    best_cost = 1e9

    for combo in combos:
        cost = _joint_cost(combo)
        if cost >= best_cost:
            continue
        perms = list(itertools.permutations(combo)) if len(combo) <= 3 else [combo, tuple(reversed(combo))]
        for perm in perms:
            if all(
                np.array_equal(
                    run_reactive_rules(
                        perm, inp, level, max_steps=max_steps,
                        orig=(orig_inputs[idx] if (orig_inputs is not None and idx < len(orig_inputs)) else None),
                    )[0],
                    target,
                )
                for idx, (inp, target, _) in enumerate(trajs)
            ):
                best_prog = list(perm)
                best_cost = cost
                break
        if best_prog is not None:
            break
    return best_prog


@dataclass
class ReactiveFound:
    solved: bool
    verified: bool
    level: int = 1
    rules: List[ReactiveRule] = field(default_factory=list)
    test_grid: Optional[np.ndarray] = None
    test_steps: int = 0
    mdl: float = 0.0
    loo_hits: int = 0
    loo_total: int = 0
    loo_rate: float = 0.0
    pair_lengths: List[int] = field(default_factory=list)
    narrowed_actions: List[str] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def program(self) -> List[str]:
        return [r.describe() for r in self.rules]


def solve_reactive_policy(
    pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    test_input: np.ndarray,
    seconds: float = 2.5,
    max_pair_steps: int = 16,
    min_loo_rate: float = 0.75,
    bank: Optional[MacroBank] = None,
    orig_inputs: Optional[Sequence[np.ndarray]] = None,
    orig_test: Optional[np.ndarray] = None,
) -> ReactiveFound:
    """Full Stage 1 -> 2 -> 3 zero-training reactive object policy solver.

    Requires `pairs` to be shape-preserving (`inp.shape == out.shape`).
    `min_loo_rate=0.75` requires 100% LOO on 2-pair and 3-pair tasks (`2/2`, `3/3`),
    and at most 1 held-out fold miss on 4+ pair tasks (`>= 3/4`, `>= 5/6`).
    Optional `orig_inputs` / `orig_test` enable input-aware residual completion
    (`restore_orig` + `changed_from_orig` / `orig_col==c` predicates).
    """
    t0 = time.time()
    train_pairs = [(np.asarray(i), np.asarray(o)) for i, o in pairs]
    if not train_pairs or any(i.shape != o.shape for i, o in train_pairs):
        return ReactiveFound(solved=False, verified=False, seconds=time.time() - t0)

    test_arr = np.asarray(test_input)
    use_orig = (
        orig_inputs is not None
        and orig_test is not None
        and len(orig_inputs) == len(train_pairs)
        and all(np.asarray(oi).shape == m.shape for oi, (m, _) in zip(orig_inputs, train_pairs))
        and np.asarray(orig_test).shape == test_arr.shape
    )
    orig_train: Optional[List[np.ndarray]] = (
        [np.asarray(oi, dtype=int) for oi in orig_inputs] if (use_orig and orig_inputs is not None) else None
    )
    orig_te: Optional[np.ndarray] = np.asarray(orig_test, dtype=int) if (use_orig and orig_test is not None) else None

    levels, actions = narrow_reactive_primitives(train_pairs)
    if orig_train is not None and any(
        np.any((m != y) & (oi == y)) for (m, y), oi in zip(train_pairs, orig_train)
    ):
        actions = ["restore_orig", *[a for a in actions if a != "restore_orig"]]
    if not actions:
        return ReactiveFound(solved=False, verified=False, seconds=time.time() - t0)

    deadline = t0 + seconds
    best_unverified: Optional[ReactiveFound] = None

    # Build 3 lean action passes (preserving speed & precision on earlier passes):
    # - Pass 0 (direct): fast base actions (recolor_<c>, gravity/shift, flip/rot,
    #   fillholes/contour, erase, shape-match/nearest) — no spatial/heavy-rel bloat.
    # - Pass 1 (relational): replace direct `recolor_<c>` with colour-free relational
    #   lookups (`shape`/`holes`/`area`/`enclosed`/`touching`/`aligned`) for legend tasks.
    # - Pass 2 (spatial): add morphological & ray/docking primitives (`extend_*`,
    #   `connect_same_col`, `fill_bbox`, `hollow_interior`, `dock_aligned_*`) only if
    #   Passes 0–1 did not already yield a verified policy.
    spatial_set = {
        "dock_aligned_diff", "dock_aligned_same",
        "connect_same_col", "fill_bbox", "hollow_interior",
        "extend_N", "extend_S", "extend_E", "extend_W",
    }
    rel_matches = [a for a in actions if a in (
        "recolor_by_shape_match", "recolor_by_holes_match",
        "recolor_by_area_match", "recolor_by_enclosed_match",
    )]
    heavy_rel = {
        "recolor_by_holes_match", "recolor_by_area_match", "recolor_by_enclosed_match",
    }
    direct_pass = [a for a in actions if a not in heavy_rel and a not in spatial_set]
    action_passes: List[List[str]] = [direct_pass or list(actions)]
    if rel_matches:
        non_direct = [
            a for a in actions
            if not (a.startswith("recolor_") and a[8:].isdigit()) and a not in spatial_set
        ]
        rel_first = list(dict.fromkeys([*rel_matches, *non_direct]))
        if rel_first not in action_passes:
            action_passes.append(rel_first)
    has_spatial = any(a in spatial_set for a in actions)
    if has_spatial:
        spatial_pass = [a for a in actions if a not in heavy_rel]
        if spatial_pass not in action_passes:
            action_passes.append(spatial_pass)

    # Online Stage-2 MacroBank guidance: prioritize previously verified action families
    # and apply gentle MDL discount to verified structural predicates.
    act_boosts = bank.reactive_action_boosts() if (bank is not None and bank.reactive_macros) else {}
    pred_discounts = bank.reactive_predicate_discounts() if (bank is not None and bank.reactive_macros) else None
    if act_boosts:
        action_passes = [
            [a for _, a in sorted(
                enumerate(pa),
                key=lambda item: (-act_boosts.get(abstract_reactive_action(item[1]), 1.0), item[0]),
            )]
            for pa in action_passes
        ]

    for pass_actions in action_passes:
        for level in levels:
            if time.time() >= deadline:
                break
            per_pair_budget = min(0.65, max(0.08, (deadline - time.time()) / max(len(train_pairs) + 1, 2)))
            trajs: List[Tuple[np.ndarray, np.ndarray, List[StepRecord]]] = []
            for p_idx, (inp, out) in enumerate(train_pairs):
                if time.time() >= deadline:
                    break
                tr = search_pair_trajectory(
                    inp, out, level, pass_actions,
                    max_steps=max_pair_steps, max_expansions=600, timeout_s=per_pair_budget,
                    orig=(orig_train[p_idx] if orig_train is not None else None),
                )
                if tr is None:
                    break
                trajs.append((inp, out, tr))
            if len(trajs) != len(train_pairs):
                continue

            lengths = [len(t[2]) for t in trajs]
            max_roll = max(max(lengths) + 6, 16)
            prog = induce_reactive_program(
                trajs, level, pass_actions, max_steps=max_roll,
                pred_discounts=pred_discounts, orig_inputs=orig_train,
            )
            if prog is None:
                continue

            # Strict Leave-One-Out verification on train pairs (never touches test output)
            loo_hits = 0
            n = len(trajs)
            if n >= 2:
                for k in range(n):
                    if time.time() >= deadline + 0.5:
                        break
                    sub_trajs = trajs[:k] + trajs[k + 1:]
                    sub_orig = (orig_train[:k] + orig_train[k + 1:]) if orig_train is not None else None
                    sub_prog = induce_reactive_program(
                        sub_trajs, level, pass_actions, max_steps=max_roll,
                        pred_discounts=pred_discounts, orig_inputs=sub_orig,
                    )
                    if sub_prog is None:
                        continue
                    held_inp, held_out, _ = trajs[k]
                    pred_h, _ = run_reactive_rules(
                        sub_prog, held_inp, level, max_steps=max_roll,
                        orig=(orig_train[k] if orig_train is not None else None),
                    )
                    if pred_h.shape == held_out.shape and np.array_equal(pred_h, held_out):
                        loo_hits += 1
            loo_rate = (loo_hits / n) if n >= 2 else 0.0
            verified = (n >= 2) and (loo_rate >= min_loo_rate - 1e-9)

            test_grid, test_steps = run_reactive_rules(prog, test_arr, level, max_steps=max_roll, orig=orig_te)
            res = ReactiveFound(
                solved=True,
                verified=verified,
                level=level,
                rules=prog,
                test_grid=test_grid,
                test_steps=test_steps,
                mdl=round(sum(r.cost for r in prog), 3),
                loo_hits=loo_hits,
                loo_total=n,
                loo_rate=round(loo_rate, 4),
                pair_lengths=lengths,
                narrowed_actions=list(pass_actions),
                seconds=time.time() - t0,
            )
            if verified:
                if bank is not None:
                    used_acts = [r.action for r in prog]
                    used_preds = [name for r in prog for cl in r.clauses for name, _ in cl]
                    bank.record_reactive_macro(used_acts, used_preds, mdl=res.mdl, loo_rate=loo_rate)
                return res
            if best_unverified is None or res.loo_rate > best_unverified.loo_rate:
                best_unverified = res

    if best_unverified is not None:
        best_unverified.seconds = time.time() - t0
        return best_unverified
    return ReactiveFound(solved=False, verified=False, narrowed_actions=list(actions), seconds=time.time() - t0)


# ---------------------------------------------------------------------------
# Iterative Residual Rule Search (ProgramEnv prefix -> strict-LOO rule_search)
# ---------------------------------------------------------------------------

@dataclass
class ResidualFound:
    solved: bool
    verified: bool
    transform: str = "identity"
    prefix: List[str] = field(default_factory=list)
    feature_set: str = "core"
    rule_desc: str = ""
    cost: float = 0.0
    loo_rate: float = 0.0
    test_grid: Optional[np.ndarray] = None
    test_grid_2: Optional[np.ndarray] = None
    seconds: float = 0.0


def solve_residual_rules(
    pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    test_input: np.ndarray,
    transform: str,
    actions: Sequence[Action],
    seconds: float = 2.5,
    min_loo_rate: float = 0.75,
    feature_sets: Sequence[str] = ("core", "rich"),
) -> ResidualFound:
    """Given an unsolved `ProgramEnv` prefix `(transform, actions)`, test clean shortest
    prefixes `k = 1..len(actions)` and try to close the residual with `rule_search`
    gated by strict Leave-One-Out verification on train pairs."""
    t0 = time.time()
    if not actions:
        return ResidualFound(solved=False, verified=False, seconds=time.time() - t0)

    train_pairs = [(np.asarray(i), np.asarray(o)) for i, o in pairs]
    test_arr = np.asarray(test_input)
    t_name = transform or "identity"

    tr_in = []
    for inp, out in train_pairs:
        g = inp if t_name == "identity" else transformed(t_name, inp)
        if g is None or g.shape != out.shape:
            return ResidualFound(solved=False, verified=False, seconds=time.time() - t0)
        tr_in.append(np.asarray(g))
    te = test_arr if t_name == "identity" else transformed(t_name, test_arr)
    if te is None:
        return ResidualFound(solved=False, verified=False, seconds=time.time() - t0)
    te = np.asarray(te)

    env = ProgramEnv(
        [(g, out) for g, (_, out) in zip(tr_in, train_pairs)],
        test_inputs=[te], max_steps=len(actions), regions=True, copies=True,
    )
    deadline = t0 + seconds
    seen_keys = set()
    best_verified: Optional[ResidualFound] = None

    for k in range(1, len(actions) + 1):
        if time.time() >= deadline:
            break
        prefix = list(actions[:k])
        res_train = []
        valid = True
        for g, (_, out) in zip(tr_in, train_pairs):
            after = env.run(prefix, g)
            if after is None or after.shape != out.shape:
                valid = False
                break
            res_train.append({"input": after, "output": out})
        if not valid:
            continue
        res_test = env.run(prefix, te)
        if res_test is None:
            continue
        key = tuple((p["input"].shape, p["input"].tobytes()) for p in res_train)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        # Skip if prefix changed nothing on identity transform (already handled by transformed_rules)
        if t_name == "identity" and all(np.array_equal(p["input"], inp) for p, (inp, _) in zip(res_train, train_pairs)):
            continue

        for fset in feature_sets:
            if time.time() >= deadline:
                break
            rules = rule_search.search(res_train, fset, deadline=deadline)
            # Never bypass Stage 1's generalization gate with a 0-change empty rule:
            if not rules or rules[0].change == ():
                continue

            n = len(res_train)
            hits = 0
            if n >= 2:
                for fold in range(n):
                    if time.time() >= deadline:
                        break
                    sub = res_train[:fold] + res_train[fold + 1:]
                    sub_rules = rule_search.search(sub, fset, deadline=deadline)
                    if not sub_rules:
                        continue
                    pred_h = sub_rules[0].apply(res_train[fold]["input"])
                    if pred_h.shape == res_train[fold]["output"].shape and np.array_equal(pred_h, res_train[fold]["output"]):
                        hits += 1
            loo_rate = (hits / n) if n >= 2 else 0.0
            if n >= 2 and loo_rate >= min_loo_rate - 1e-9:
                pred1 = rules[0].apply(res_test)
                pred2 = rules[1].apply(res_test) if len(rules) > 1 else None
                cand = ResidualFound(
                    solved=True,
                    verified=True,
                    transform=t_name,
                    prefix=[f"{a.name}({a.level},{a.first},{a.second})" for a in prefix],
                    feature_set=fset,
                    rule_desc=rules[0].describe() if hasattr(rules[0], "describe") else str(rules[0]),
                    cost=round(float(rules[0].cost) + k, 3),
                    loo_rate=round(loo_rate, 4),
                    test_grid=pred1,
                    test_grid_2=pred2,
                    seconds=time.time() - t0,
                )
                if best_verified is None or (cand.loo_rate, -cand.cost) > (best_verified.loo_rate, -best_verified.cost):
                    best_verified = cand
                if cand.loo_rate >= 1.0 - 1e-9:
                    return cand

    if best_verified is not None:
        best_verified.seconds = time.time() - t0
        return best_verified
    return ResidualFound(solved=False, verified=False, seconds=time.time() - t0)
