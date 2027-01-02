"""Zero-training iterative coordinate / cellular RL (`solve_cellular_policy`).

Complements 1-step `symbolic.rule_search` and whole-object `rl.reactive_policy`
with **closed-loop fixed-point local cellular policies** (`while changed`, up to
32 synchronous passes), verified by strict Leave-One-Out (`LOO`) on training
pairs without any gradient training or synthetic data.

Why iterative cellular policies?
- 1-step cell rules (`inp -> out`) cannot propagate signals across corridors,
  mazes, enclosed rooms, or rays — causing `rules` to drop to `0/120` on ARC-2.
- Closed-loop local policies support BOTH constant painting (`paint_<c>`) and
  **colour-free relational propagation** (`adopt_4nb`, `adopt_4nb_excl_maxfg`,
  `adopt_8nb`, `adopt_dir_<d>`) that generalize to unseen test colours.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from symbolic.cell_features import background as background_of

#: 8-way compass offsets for directional cellular propagation.
DIRS_8: Dict[str, Tuple[int, int]] = {
    "N": (-1, 0),
    "S": (1, 0),
    "E": (0, 1),
    "W": (0, -1),
    "NE": (-1, 1),
    "NW": (-1, -1),
    "SE": (1, 1),
    "SW": (1, -1),
}
DIRS_4: Tuple[str, ...] = ("N", "S", "E", "W")
OUTSIDE = -1


def _dominant_fg_colour(grid: np.ndarray, bg: int) -> int:
    """Most frequent non-background colour on `grid` (often the static wall/frame), or -1."""
    fg = grid[grid != bg]
    if fg.size == 0:
        return -1
    vals, cnts = np.unique(fg, return_counts=True)
    return int(vals[int(np.argmax(cnts))])


def _shift_grid(grid: np.ndarray, dr: int, dc: int, fill: int = OUTSIDE) -> np.ndarray:
    """Return grid shifted so `out[r, c] = grid[r + dr, c + dc]` (or `fill` out of bounds)."""
    h, w = grid.shape
    out = np.full((h, w), fill, dtype=grid.dtype)
    r_src = slice(max(0, dr), min(h, h + dr))
    c_src = slice(max(0, dc), min(w, w + dc))
    r_dst = slice(max(0, -dr), min(h, h - dr))
    c_dst = slice(max(0, -dc), min(w, w - dc))
    out[r_dst, c_dst] = grid[r_src, c_src]
    return out


def _unique_nb_colour(
    nbs: Sequence[np.ndarray],
    bg: int,
    exclude_col: int = -1,
) -> np.ndarray:
    """Per-cell unique foreground neighbour colour (excluding `bg` and `exclude_col`), or -1."""
    h, w = nbs[0].shape
    first = np.full((h, w), -1, dtype=np.int16)
    conflict = np.zeros((h, w), dtype=bool)
    for nb in nbs:
        valid = (nb >= 0) & (nb != bg) & (nb != exclude_col)
        seen_diff = valid & (first >= 0) & (nb != first)
        conflict |= seen_diff
        take = valid & (first < 0)
        first[take] = nb[take]
    first[conflict] = -1
    return first


def _enclosed_bg_mask(grid: np.ndarray, bg: int) -> np.ndarray:
    """Boolean mask of 4-connected `bg` cells that do NOT reach the grid border."""
    is_bg = (grid == bg)
    if not is_bg.any():
        return np.zeros_like(is_bg)
    labels, n = ndimage.label(is_bg)
    if n == 0:
        return np.zeros_like(is_bg)
    border = set(np.unique(np.concatenate([
        labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1],
    ])).tolist())
    border.discard(0)
    mask = is_bg.copy()
    for b_lbl in border:
        mask &= (labels != b_lbl)
    return mask


def _ray_nearest(grid: np.ndarray, bg: int, dr: int, dc: int) -> np.ndarray:
    """Nearest non-bg colour looking in direction `(dr, dc)` from each cell, or OUTSIDE."""
    h, w = grid.shape
    out = np.full((h, w), OUTSIDE, dtype=np.int16)
    if dr == 0 and dc == -1:  # look West (scan left->right)
        cur = np.full(h, OUTSIDE, dtype=np.int16)
        for c in range(w):
            out[:, c] = cur
            fg = grid[:, c] != bg
            cur[fg] = grid[fg, c]
    elif dr == 0 and dc == 1:  # look East (scan right->left)
        cur = np.full(h, OUTSIDE, dtype=np.int16)
        for c in range(w - 1, -1, -1):
            out[:, c] = cur
            fg = grid[:, c] != bg
            cur[fg] = grid[fg, c]
    elif dr == -1 and dc == 0:  # look North (scan top->bottom)
        cur = np.full(w, OUTSIDE, dtype=np.int16)
        for r in range(h):
            out[r, :] = cur
            fg = grid[r, :] != bg
            cur[fg] = grid[r, fg]
    elif dr == 1 and dc == 0:  # look South (scan bottom->top)
        cur = np.full(w, OUTSIDE, dtype=np.int16)
        for r in range(h - 1, -1, -1):
            out[r, :] = cur
            fg = grid[r, :] != bg
            cur[fg] = grid[r, fg]
    return out


def compute_cell_action_values(
    grid: np.ndarray,
    bg: int,
    action: str,
    orig: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return `(H, W)` int array of proposed target colour per cell (or `-1` if invalid/no-op)."""
    h, w = grid.shape
    if action == "restore_orig":
        if orig is None or orig.shape != grid.shape:
            return np.full((h, w), -1, dtype=np.int16)
        out = orig.astype(np.int16, copy=True)
        out[grid == orig] = -1
        return out

    if action.startswith("paint_"):
        col = int(action.split("_")[1])
        out = np.full((h, w), col, dtype=np.int16)
        out[grid == col] = -1
        return out

    if action == "adopt_4nb":
        nbs = [_shift_grid(grid, dr, dc) for dr, dc in (DIRS_8[d] for d in DIRS_4)]
        val = _unique_nb_colour(nbs, bg)
        val[val == grid] = -1
        return val

    if action == "adopt_4nb_nonwall":
        wall = _dominant_fg_colour(grid, bg)
        nbs = [_shift_grid(grid, dr, dc) for dr, dc in (DIRS_8[d] for d in DIRS_4)]
        val = _unique_nb_colour(nbs, bg, exclude_col=wall)
        val[val == grid] = -1
        return val

    if action.startswith("adopt_4nb_excl_"):
        wall = int(action.split("_")[-1])
        nbs = [_shift_grid(grid, dr, dc) for dr, dc in (DIRS_8[d] for d in DIRS_4)]
        val = _unique_nb_colour(nbs, bg, exclude_col=wall)
        val[val == grid] = -1
        return val

    if action == "adopt_8nb":
        nbs = [_shift_grid(grid, dr, dc) for dr, dc in DIRS_8.values()]
        val = _unique_nb_colour(nbs, bg)
        val[val == grid] = -1
        return val

    if action == "adopt_8nb_nonwall":
        wall = _dominant_fg_colour(grid, bg)
        nbs = [_shift_grid(grid, dr, dc) for dr, dc in DIRS_8.values()]
        val = _unique_nb_colour(nbs, bg, exclude_col=wall)
        val[val == grid] = -1
        return val

    if action.startswith("adopt_dir_"):
        d = action.split("_")[-1]
        dr, dc = DIRS_8[d]
        nb = _shift_grid(grid, dr, dc).astype(np.int16)
        nb[(nb < 0) | (nb == bg) | (nb == grid)] = -1
        return nb

    if action.startswith("adopt_8nb_excl_"):
        wall = int(action.split("_")[-1])
        nbs = [_shift_grid(grid, dr, dc) for dr, dc in DIRS_8.values()]
        val = _unique_nb_colour(nbs, bg, exclude_col=wall)
        val[val == grid] = -1
        return val

    if action == "adopt_between_ray":
        r_n = _ray_nearest(grid, bg, -1, 0)
        r_s = _ray_nearest(grid, bg, 1, 0)
        r_e = _ray_nearest(grid, bg, 0, 1)
        r_w = _ray_nearest(grid, bg, 0, -1)
        out = np.full((h, w), -1, dtype=np.int16)
        m_ns = (r_n >= 0) & (r_n == r_s)
        m_ew = (r_e >= 0) & (r_e == r_w)
        out[m_ns] = r_n[m_ns]
        out[m_ew & (~m_ns)] = r_e[m_ew & (~m_ns)]
        out[out == grid] = -1
        return out

    if action == "adopt_between_4":
        n_g = _shift_grid(grid, -1, 0)
        s_g = _shift_grid(grid, 1, 0)
        e_g = _shift_grid(grid, 0, 1)
        w_g = _shift_grid(grid, 0, -1)
        out = np.full((h, w), -1, dtype=np.int16)
        m_ns = (n_g == s_g) & (n_g >= 0) & (n_g != bg)
        m_ew = (e_g == w_g) & (e_g >= 0) & (e_g != bg)
        out[m_ns] = n_g[m_ns]
        out[m_ew & (~m_ns)] = e_g[m_ew & (~m_ns)]
        out[out == grid] = -1
        return out

    return np.full((h, w), -1, dtype=np.int16)


def cell_predicates(
    grid: np.ndarray,
    bg: int,
    active_cols: Sequence[int],
    orig: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Compute vectorized `(H, W)` boolean Core Knowledge cell predicates."""
    h, w = grid.shape
    is_bg = (grid == bg)
    wall = _dominant_fg_colour(grid, bg)
    nbs = {d: _shift_grid(grid, dr, dc) for d, (dr, dc) in DIRS_8.items()}
    fg4 = sum((nbs[d] >= 0) & (nbs[d] != bg) for d in DIRS_4)
    fg8 = sum((nbs[d] >= 0) & (nbs[d] != bg) for d in DIRS_8)
    fg_diag = fg8 - fg4

    r_n = _ray_nearest(grid, bg, -1, 0)
    r_s = _ray_nearest(grid, bg, 1, 0)
    r_e = _ray_nearest(grid, bg, 0, 1)
    r_w = _ray_nearest(grid, bg, 0, -1)

    enclosed = _enclosed_bg_mask(grid, bg)
    u4 = _unique_nb_colour([nbs[d] for d in DIRS_4], bg)
    u4_nw = _unique_nb_colour([nbs[d] for d in DIRS_4], bg, exclude_col=wall)
    u8 = _unique_nb_colour([nbs[d] for d in DIRS_8], bg)

    edge = np.zeros((h, w), dtype=bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True

    preds: Dict[str, np.ndarray] = {
        "is_bg": is_bg,
        "is_wall": (grid == wall) if wall >= 0 else np.zeros((h, w), dtype=bool),
        "is_edge": edge,
        "in_enclosed_bg": enclosed,
        "n4_fg_eq_0": fg4 == 0,
        "n4_fg_eq_1": fg4 == 1,
        "n4_fg_ge_1": fg4 >= 1,
        "n4_fg_ge_2": fg4 >= 2,
        "n4_fg_ge_3": fg4 >= 3,
        "n4_fg_eq_4": fg4 == 4,
        "n8_fg_ge_1": fg8 >= 1,
        "n8_fg_ge_2": fg8 >= 2,
        "n8_fg_ge_3": fg8 >= 3,
        "n_diag_fg_ge_1": fg_diag >= 1,
        "has_unique_4nb": u4 >= 0,
        "has_unique_4nb_nonwall": u4_nw >= 0,
        "has_unique_8nb": u8 >= 0,
        "between_NS_ray": (r_n >= 0) & (r_s >= 0),
        "between_EW_ray": (r_e >= 0) & (r_w >= 0),
        "between_both_ray": (r_n >= 0) & (r_s >= 0) & (r_e >= 0) & (r_w >= 0),
        "between_NS_same_ray": (r_n >= 0) & (r_n == r_s),
        "between_EW_same_ray": (r_e >= 0) & (r_e == r_w),
        "between_any_same_ray": ((r_n >= 0) & (r_n == r_s)) | ((r_e >= 0) & (r_e == r_w)),
        "between_NS_nb_same": (nbs["N"] >= 0) & (nbs["N"] != bg) & (nbs["N"] == nbs["S"]),
        "between_EW_nb_same": (nbs["E"] >= 0) & (nbs["E"] != bg) & (nbs["E"] == nbs["W"]),
        "ray_any_NS": (r_n >= 0) | (r_s >= 0),
        "ray_any_EW": (r_e >= 0) | (r_w >= 0),
    }

    for d in DIRS_4:
        preds[f"nb_{d}_fg"] = (nbs[d] >= 0) & (nbs[d] != bg)
        preds[f"nb_{d}_nonwall"] = (nbs[d] >= 0) & (nbs[d] != bg) & (nbs[d] != wall)
    for d in ("NE", "NW", "SE", "SW"):
        preds[f"nb_{d}_fg"] = (nbs[d] >= 0) & (nbs[d] != bg)

    for c in active_cols:
        preds[f"col=={c}"] = (grid == c)
        c4 = sum(nbs[d] == c for d in DIRS_4)
        c8 = sum(nbs[d] == c for d in DIRS_8)
        preds[f"n4_c{c}_ge_1"] = c4 >= 1
        preds[f"n4_c{c}_ge_2"] = c4 >= 2
        preds[f"n8_c{c}_ge_1"] = c8 >= 1
        preds[f"ray_NS_c{c}"] = (r_n == c) & (r_s == c)
        preds[f"ray_EW_c{c}"] = (r_e == c) & (r_w == c)
        preds[f"ray_any_c{c}"] = (r_n == c) | (r_s == c) | (r_e == c) | (r_w == c)
        for d in DIRS_4:
            preds[f"nb_{d}_c{c}"] = (nbs[d] == c)

    if orig is not None and orig.shape == grid.shape:
        obg = background_of(orig)
        onbs4 = [_shift_grid(orig, dr, dc) for dr, dc in (DIRS_8[d] for d in DIRS_4)]
        ofg4 = sum((nb >= 0) & (nb != obg) for nb in onbs4)
        preds["changed_from_orig"] = (grid != orig)
        preds["orig_is_bg"] = (orig == obg)
        preds["orig_is_fg"] = (orig != obg)
        preds["orig_n4_fg_eq_0"] = (ofg4 == 0)
        preds["orig_n4_fg_ge_1"] = (ofg4 >= 1)
        for c in active_cols:
            preds[f"orig_col=={c}"] = (orig == c)

    return preds


def _lit_cost(lit: Tuple[str, bool]) -> float:
    name, val = lit
    base = 1.0 if val else 1.08
    if name in ("is_bg", "in_enclosed_bg", "has_unique_4nb", "has_unique_4nb_nonwall"):
        base -= 0.1
    elif "_c" in name or name.startswith("col=="):
        base += 0.15
    return base


@dataclass(frozen=True)
class CellularRule:
    """One synchronous local production rule in a closed-loop cellular policy."""
    action: str
    clauses: Tuple[Tuple[Tuple[str, bool], ...], ...]  # DNF

    @property
    def cost(self) -> float:
        return sum(_lit_cost(lit) for cl in self.clauses for lit in cl) + 0.5 * max(len(self.clauses) - 1, 0)

    def match_mask(self, preds: Dict[str, np.ndarray], shape: Tuple[int, int]) -> np.ndarray:
        if not self.clauses or self.clauses == ((),):
            return np.ones(shape, dtype=bool)
        out = np.zeros(shape, dtype=bool)
        for cl in self.clauses:
            m = np.ones(shape, dtype=bool)
            for name, val in cl:
                arr = preds.get(name)
                if arr is None:
                    m &= (not val)
                else:
                    m &= arr if val else (~arr)
            out |= m
        return out

    def describe(self) -> str:
        if not self.clauses or self.clauses == ((),):
            return f"ALL -> {self.action}"
        parts = []
        for cl in self.clauses:
            parts.append("(" + " and ".join(n if v else f"not {n}" for n, v in cl) + ")")
        return f"({' or '.join(parts)}) -> {self.action}"


def run_cellular_rules(
    rules: Sequence[CellularRule],
    inp: np.ndarray,
    active_cols: Sequence[int],
    max_steps: int = 32,
    orig: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, int]:
    """Run synchronous local cellular rules until fixed point (or `max_steps`)."""
    bg = background_of(inp)
    cur = np.asarray(inp, dtype=int).copy()
    visited = {cur.tobytes()}
    for step in range(max_steps):
        preds = cell_predicates(cur, bg, active_cols, orig=orig)
        nxt = cur.copy()
        written = np.zeros(cur.shape, dtype=bool)
        for rule in rules:
            mask = rule.match_mask(preds, cur.shape) & (~written)
            if not mask.any():
                continue
            vals = compute_cell_action_values(cur, bg, rule.action, orig=orig)
            fire = mask & (vals >= 0)
            if fire.any():
                nxt[fire] = vals[fire]
                written |= fire
        if np.array_equal(nxt, cur):
            return cur, step
        key = nxt.tobytes()
        if key in visited:
            return cur, step + 1
        visited.add(key)
        cur = nxt
    return cur, max_steps


def _induce_cell_clauses(
    pos_cols: Dict[str, np.ndarray],
    neg_cols: Dict[str, np.ndarray],
    n_pos: int,
    n_neg: int,
    max_lits: int = 2,
) -> List[Tuple[Tuple[Tuple[str, bool], ...], ...]]:
    """Fast numpy minimal-MDL conjunction finder over cell feature vectors."""
    if n_pos == 0:
        return []
    if n_neg == 0:
        return [((),)]

    # Deduplicate bit-identical literals via compact byte signatures
    all_lits: List[Tuple[Tuple[str, bool], np.ndarray, np.ndarray, float]] = []
    pos_all_lits: List[Tuple[Tuple[str, bool], np.ndarray, float]] = []
    seen = set()
    for name in sorted(pos_cols):
        p_arr = pos_cols[name]
        n_arr = neg_cols[name]
        for val in (True, False):
            pm = p_arr if val else (~p_arr)
            if not pm.any():
                continue
            nm = n_arr if val else (~n_arr)
            p_all = bool(pm.all())
            if p_all and bool(nm.all()):
                continue
            sig = (np.packbits(pm).tobytes(), np.packbits(nm).tobytes())
            if sig in seen:
                continue
            seen.add(sig)
            c = _lit_cost((name, val))
            if p_all:
                pos_all_lits.append(((name, val), nm, c))
            all_lits.append(((name, val), pm, nm, c))

    pos_all_lits.sort(key=lambda x: x[2])
    found: List[Tuple[float, Tuple[Tuple[Tuple[str, bool], ...], ...]]] = []

    # 1. Single-literal rules
    for lit, nm, c in pos_all_lits:
        if not nm.any():
            found.append((c, ((lit,),)))
            if len(found) >= 3:
                break
    if found:
        return [cl for _, cl in sorted(found, key=lambda x: x[0])[:3]]

    # 2. 2-literal conjunctions
    top = pos_all_lits[:48]
    for i in range(len(top)):
        l1, nm1, c1 = top[i]
        for j in range(i + 1, len(top)):
            l2, nm2, c2 = top[j]
            if not (nm1 & nm2).any():
                found.append((c1 + c2, ((l1, l2),)))
                if len(found) >= 12:
                    break
        if len(found) >= 12:
            break
    if found:
        return [cl for _, cl in sorted(found, key=lambda x: x[0])[:4]]

    # 3. 3-literal conjunctions (tight cap for speed)
    if max_lits >= 3:
        top3 = pos_all_lits[:28]
        for i in range(len(top3)):
            l1, nm1, c1 = top3[i]
            for j in range(i + 1, len(top3)):
                l2, nm2, c2 = top3[j]
                nm12 = nm1 & nm2
                if int(nm12.sum()) >= min(int(nm1.sum()), int(nm2.sum())):
                    continue
                for k in range(j + 1, len(top3)):
                    l3, nm3, c3 = top3[k]
                    if not (nm12 & nm3).any():
                        found.append((c1 + c2 + c3, ((l1, l2, l3),)))
                        break
                if len(found) >= 4:
                    break
            if len(found) >= 4:
                break
    if found:
        return [cl for _, cl in sorted(found, key=lambda x: x[0])[:3]]

    # 4. 2-clause DNF of pure 1- or 2-literal clauses covering all positives
    pure: List[Tuple[float, np.ndarray, Tuple[Tuple[str, bool], ...]]] = []
    seen_pm = set()
    for lit, pm, nm, c in sorted(all_lits, key=lambda x: x[3]):
        if not nm.any():
            psig = np.packbits(pm).tobytes()
            if psig not in seen_pm:
                seen_pm.add(psig)
                pure.append((c, pm, (lit,)))
    top_all = sorted(all_lits, key=lambda x: x[3])[:32]
    for i in range(len(top_all)):
        l1, pm1, nm1, c1 = top_all[i]
        if not nm1.any():
            continue
        for j in range(i + 1, len(top_all)):
            l2, pm2, nm2, c2 = top_all[j]
            if not (nm1 & nm2).any():
                pm12 = pm1 & pm2
                if pm12.any():
                    psig = np.packbits(pm12).tobytes()
                    if psig not in seen_pm:
                        seen_pm.add(psig)
                        pure.append((c1 + c2, pm12, (l1, l2)))
    pure.sort(key=lambda x: (x[0], -int(x[1].sum())))
    for i in range(min(len(pure), 40)):
        c1, pm1, cl1 = pure[i]
        for j in range(i + 1, min(len(pure), 40)):
            c2, pm2, cl2 = pure[j]
            if (pm1 | pm2).all():
                found.append((c1 + c2 + 0.5, (cl1, cl2)))
                if len(found) >= 3:
                    break
        if len(found) >= 3:
            break
    return [cl for _, cl in sorted(found, key=lambda x: x[0])[:3]]


def _candidate_actions(
    pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    orig_inputs: Optional[Sequence[Optional[np.ndarray]]] = None,
) -> Tuple[List[int], List[str]]:
    """Derive active colours and narrowed cellular actions from `(inp, out)` diffs."""
    active_cols = set()
    painted_cols = set()
    erased_any = False
    static_cols = None
    can_restore = False
    for idx, (inp, out) in enumerate(pairs):
        bg = background_of(inp)
        diff = inp != out
        orig = orig_inputs[idx] if (orig_inputs is not None and idx < len(orig_inputs)) else None
        if orig is not None and orig.shape == inp.shape:
            obg = background_of(orig)
            for c in np.unique(orig):
                if int(c) != obg:
                    active_cols.add(int(c))
            if np.any(diff & (orig == out)):
                can_restore = True
        for c in np.unique(inp):
            if int(c) != bg:
                active_cols.add(int(c))
        for c in np.unique(out[diff]):
            if int(c) == bg:
                erased_any = True
            else:
                painted_cols.add(int(c))
                active_cols.add(int(c))
        # Colours present in inp whose cells NEVER change
        unch = {int(c) for c in np.unique(inp) if int(c) != bg and not np.any(diff & (inp == c))}
        static_cols = unch if static_cols is None else (static_cols & unch)

    actions: List[str] = []
    if can_restore:
        actions.append("restore_orig")
    actions.extend([
        "adopt_4nb_nonwall",
        "adopt_4nb",
        "adopt_8nb_nonwall",
        "adopt_8nb",
        "adopt_between_ray",
        "adopt_between_4",
    ])
    for c in sorted(static_cols or ()):
        actions.append(f"adopt_4nb_excl_{c}")
        actions.append(f"adopt_8nb_excl_{c}")
    for d in DIRS_8:
        actions.append(f"adopt_dir_{d}")
    for c in sorted(painted_cols):
        actions.append(f"paint_{c}")
    if erased_any:
        bgs = {background_of(inp) for inp, _ in pairs}
        if len(bgs) == 1:
            actions.append(f"paint_{next(iter(bgs))}")
    return sorted(active_cols), list(dict.fromkeys(actions))


def _induce_for_subset(
    pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    active_cols: Sequence[int],
    actions: Sequence[str],
    deadline: float,
    max_steps: int = 32,
    orig_inputs: Optional[Sequence[Optional[np.ndarray]]] = None,
) -> Optional[List[CellularRule]]:
    """Induce a 1- or 2-rule closed-loop cellular policy matching ALL `pairs`."""
    # Precompute predicates & action values on `inp` and `out` for every pair
    cache = []
    for idx, (inp, out) in enumerate(pairs):
        orig = orig_inputs[idx] if (orig_inputs is not None and idx < len(orig_inputs)) else None
        bg = background_of(inp)
        p_in = cell_predicates(inp, bg, active_cols, orig=orig)
        p_out = cell_predicates(out, bg, active_cols, orig=orig)
        diff = inp != out
        cache.append((inp, out, bg, p_in, p_out, diff, orig))

    # 1. Single-rule policies (colour-free propagation first, then constant paint)
    for action in actions:
        if time.time() >= deadline:
            return None
        pos_vecs: Dict[str, List[np.ndarray]] = {}
        neg_vecs: Dict[str, List[np.ndarray]] = {}
        viable = True
        for inp, out, bg, p_in, p_out, diff, orig in cache:
            v_in = compute_cell_action_values(inp, bg, action, orig=orig)
            v_out = compute_cell_action_values(out, bg, action, orig=orig)
            # Frontier positives: changed cells already explainable at `inp`, OR
            # if none (pure multi-wave), cells explainable in `out` minus self.
            front = diff & (v_in == out)
            if diff.any() and not front.any():
                viable = False
                break
            # Strict negatives: unchanged cells where `action` would corrupt `inp` or `out`
            neg_in = (~diff) & (v_in >= 0) & (v_in != inp)
            neg_out = (v_out >= 0) & (v_out != out)
            # Also changed cells where `action` proposes the WRONG colour on `inp`
            wrong_in = diff & (v_in >= 0) & (v_in != out)
            neg_in_all = neg_in | wrong_in
            for k, arr in p_in.items():
                pos_vecs.setdefault(k, []).append(arr[front])
                neg_vecs.setdefault(k, []).append(np.concatenate([arr[neg_in_all], p_out[k][neg_out]]))
        if not viable:
            continue
        pos_cat = {k: np.concatenate(vs) for k, vs in pos_vecs.items()}
        neg_cat = {k: np.concatenate(vs) for k, vs in neg_vecs.items()}
        n_pos = len(next(iter(pos_cat.values()))) if pos_cat else 0
        n_neg = len(next(iter(neg_cat.values()))) if neg_cat else 0
        if n_pos == 0:
            continue
        clauses_list = _induce_cell_clauses(pos_cat, neg_cat, n_pos, n_neg, max_lits=3)
        for cl in clauses_list:
            rule = CellularRule(action, cl)
            if all(
                np.array_equal(run_cellular_rules([rule], inp, active_cols, max_steps=max_steps, orig=orig)[0], out)
                for inp, out, _, _, _, _, orig in cache
            ):
                return [rule]

    # 2. Two-rule policies (e.g. directional pair `adopt_dir_N` + `adopt_dir_S`, or 2 paint colours)
    # Keep candidate list lean (actions that actually explain >=1 frontier cell on every pair)
    explaining = []
    for action in actions:
        if time.time() >= deadline:
            return None
        ok_all = True
        for inp, out, bg, _, _, diff, orig in cache:
            v_in = compute_cell_action_values(inp, bg, action, orig=orig)
            if diff.any() and not np.any(diff & (v_in == out)):
                ok_all = False
                break
        if ok_all:
            explaining.append(action)

    if len(explaining) >= 2:
        rule_pool: Dict[str, List[CellularRule]] = {}
        for action in explaining[:8]:
            if time.time() >= deadline:
                return None
            pos_vecs = {}
            neg_vecs = {}
            for inp, out, bg, p_in, p_out, diff, orig in cache:
                v_in = compute_cell_action_values(inp, bg, action, orig=orig)
                v_out = compute_cell_action_values(out, bg, action, orig=orig)
                front = diff & (v_in == out)
                neg_in = ((~diff) & (v_in >= 0) & (v_in != inp)) | (diff & (v_in >= 0) & (v_in != out))
                neg_out = (v_out >= 0) & (v_out != out)
                for k, arr in p_in.items():
                    pos_vecs.setdefault(k, []).append(arr[front])
                    neg_vecs.setdefault(k, []).append(np.concatenate([arr[neg_in], p_out[k][neg_out]]))
            pos_cat = {k: np.concatenate(vs) for k, vs in pos_vecs.items()}
            neg_cat = {k: np.concatenate(vs) for k, vs in neg_vecs.items()}
            n_pos = len(next(iter(pos_cat.values()))) if pos_cat else 0
            n_neg = len(next(iter(neg_cat.values()))) if neg_cat else 0
            if n_pos > 0:
                cls = _induce_cell_clauses(pos_cat, neg_cat, n_pos, n_neg, max_lits=2)
                if cls:
                    rule_pool[action] = [CellularRule(action, cl) for cl in cls[:2]]

        for a1, a2 in itertools.combinations(list(rule_pool), 2):
            if time.time() >= deadline:
                return None
            for r1 in rule_pool[a1]:
                for r2 in rule_pool[a2]:
                    for pair_rules in ([r1, r2], [r2, r1]):
                        if all(
                            np.array_equal(
                                run_cellular_rules(pair_rules, inp, active_cols, max_steps=max_steps, orig=orig)[0],
                                out,
                            )
                            for inp, out, _, _, _, _, orig in cache
                        ):
                            return pair_rules
    return None


@dataclass
class CellularFound:
    solved: bool
    verified: bool
    rules: List[CellularRule] = field(default_factory=list)
    test_grid: Optional[np.ndarray] = None
    test_steps: int = 0
    mdl: float = 0.0
    loo_hits: int = 0
    loo_total: int = 0
    loo_rate: float = 0.0
    seconds: float = 0.0

    @property
    def program(self) -> List[str]:
        return [r.describe() for r in self.rules]


def solve_cellular_policy(
    pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    test_input: np.ndarray,
    seconds: float = 1.5,
    max_steps: int = 32,
    min_loo_rate: float = 0.75,
    orig_inputs: Optional[Sequence[np.ndarray]] = None,
    orig_test: Optional[np.ndarray] = None,
) -> CellularFound:
    """Zero-training closed-loop cellular RL solver with strict LOO verification.

    When invoked as an `LLM -> CPU-RL` residual finisher (`pairs = [(mid_i, out_i)]`),
    optional `orig_inputs` / `orig_test` expose the original unmutated grids so the
    cellular policy can induce general input-preservation guards (`restore_orig`).
    """
    t0 = time.time()
    train_pairs = [(np.asarray(i, dtype=int), np.asarray(o, dtype=int)) for i, o in pairs]
    if not train_pairs or any(i.shape != o.shape for i, o in train_pairs):
        return CellularFound(solved=False, verified=False, seconds=time.time() - t0)
    if all(np.array_equal(i, o) for i, o in train_pairs):
        return CellularFound(solved=False, verified=False, seconds=time.time() - t0)

    test_arr = np.asarray(test_input, dtype=int)
    use_orig = (
        orig_inputs is not None
        and orig_test is not None
        and len(orig_inputs) == len(train_pairs)
        and all(np.asarray(oi).shape == m.shape for oi, (m, _) in zip(orig_inputs, train_pairs))
        and np.asarray(orig_test).shape == test_arr.shape
    )
    orig_train: Optional[List[np.ndarray]] = (
        [np.asarray(oi, dtype=int) for oi in orig_inputs] if use_orig and orig_inputs is not None else None
    )
    orig_te: Optional[np.ndarray] = np.asarray(orig_test, dtype=int) if (use_orig and orig_test is not None) else None

    deadline = t0 + seconds
    active_cols, actions = _candidate_actions(train_pairs, orig_inputs=orig_train)
    prog = _induce_for_subset(train_pairs, active_cols, actions, deadline, max_steps=max_steps, orig_inputs=orig_train)
    if prog is None:
        return CellularFound(solved=False, verified=False, seconds=time.time() - t0)

    # Strict Leave-One-Out verification on training pairs (never sees test output)
    n = len(train_pairs)
    loo_hits = 0
    if n >= 2:
        for k in range(n):
            if time.time() >= deadline:
                break
            sub = [p for idx, p in enumerate(train_pairs) if idx != k]
            sub_orig = [orig_train[idx] for idx in range(n) if idx != k] if orig_train is not None else None
            sub_cols, sub_acts = _candidate_actions(sub, orig_inputs=sub_orig)
            sub_prog = _induce_for_subset(sub, sub_cols, sub_acts, deadline, max_steps=max_steps, orig_inputs=sub_orig)
            if sub_prog is None:
                continue
            pred_k, _ = run_cellular_rules(
                sub_prog,
                train_pairs[k][0],
                sub_cols,
                max_steps=max_steps,
                orig=orig_train[k] if orig_train is not None else None,
            )
            if np.array_equal(pred_k, train_pairs[k][1]):
                loo_hits += 1
        loo_rate = loo_hits / n
    else:
        loo_rate = 0.0

    te_grid, te_steps = run_cellular_rules(prog, test_arr, active_cols, max_steps=max_steps, orig=orig_te)
    verified = (n >= 2 and loo_rate >= min_loo_rate)
    return CellularFound(
        solved=True,
        verified=verified,
        rules=prog,
        test_grid=te_grid,
        test_steps=te_steps,
        mdl=round(sum(r.cost for r in prog), 3),
        loo_hits=loo_hits,
        loo_total=n,
        loo_rate=round(loo_rate, 3),
        seconds=round(time.time() - t0, 3),
    )
