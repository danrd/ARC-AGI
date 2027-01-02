"""Shared Core-Knowledge IR / DSL spoken by Symbolic, RL, and LLM modules.

Bridges the language gap between RL (`Action` / `ReactiveRule` / `CellularRule`)
and LLM (raw `numpy` loops) with a compact, Python-native set of high-level
Core Knowledge grid/object operators (~16 functions):

- **Perception:** `bg`, `objects`, `dividers`, `split_panels`, `join_panels`, `extract_kv`
- **Object & Relational:** `paint`, `erase`, `fill_holes`, `contour`,
  `recolor_by_match`, `slide`, `stamp`
- **Cellular & Global:** `flood_fill`, `connect_aligned`, `crop_content`, `tile`, `rescale`
- **RL -> IR export:** `reactive_rules_to_ir`, `rl_prefix_to_ir` so RL hands LLM
  an editable program in the exact same language rather than an opaque mutated grid.

Every operator is pure numpy/scipy (no side effects on input grids), 100% general
Core Knowledge, and zero task-specific hardcoding.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import ndimage

from symbolic.cell_features import background as _background

_STRUCT_8 = np.ones((3, 3), dtype=int)
_STRUCT_4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int)
_DIRS: Dict[str, Tuple[int, int]] = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}


def bg(grid: np.ndarray) -> int:
    """Background colour of `grid` (most frequent colour, 0 on tie)."""
    return _background(np.asarray(grid, dtype=int))


@dataclass(frozen=True, eq=False)
class Obj:
    """Rich Core Knowledge connected-component object on a grid."""
    mask: np.ndarray          # (H, W) bool mask of object cells
    color: int                # dominant colour
    colors: Tuple[int, ...]   # sorted unique colours inside object
    size: int                 # number of cells
    r0: int                   # inclusive min row
    r1: int                   # inclusive max row
    c0: int                   # inclusive min col
    c1: int                   # inclusive max col
    holes: int                # exact number of 4-connected interior holes
    hole_mask: np.ndarray     # (H, W) bool mask of interior hole cells
    contour_mask: np.ndarray  # (H, W) bool mask of 8-adj exterior bg cells
    is_divider: bool          # grid-spanning thin/hollow bar touching >= 2 edges
    touches_edge: bool        # touches any grid border
    subgrid: np.ndarray       # cropped bounding box grid

    def _identity_key(self) -> Tuple[int, int, int, int, int, bytes]:
        return (self.r0, self.r1, self.c0, self.c1, self.color, self.mask.tobytes())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Obj):
            return NotImplemented
        return self._identity_key() == other._identity_key()

    def __hash__(self) -> int:
        return hash(self._identity_key())

    @property
    def h(self) -> int:
        return self.r1 - self.r0 + 1

    @property
    def w(self) -> int:
        return self.c1 - self.c0 + 1

    @property
    def box(self) -> Tuple[int, int, int, int]:
        return (self.r0, self.r1, self.c0, self.c1)

    @property
    def coords(self) -> List[Tuple[int, int]]:
        rs, cs = np.nonzero(self.mask)
        return list(zip(rs.tolist(), cs.tolist()))

    @property
    def shape_key(self) -> bytes:
        sub = self.mask[self.r0:self.r1 + 1, self.c0:self.c1 + 1].astype(np.uint8)
        return self.h.to_bytes(2, "little") + self.w.to_bytes(2, "little") + sub.tobytes()


def _build_obj(grid: np.ndarray, mask: np.ndarray, bg_col: int) -> Obj:
    h, w = grid.shape
    rs, cs = np.nonzero(mask)
    r0, r1 = int(rs.min()), int(rs.max())
    c0, c1 = int(cs.min()), int(cs.max())
    bh, bw = r1 - r0 + 1, c1 - c0 + 1
    vals = grid[rs, cs]
    uniq, cnts = np.unique(vals, return_counts=True)
    dom = int(uniq[int(np.argmax(cnts))])
    filled = ndimage.binary_fill_holes(mask)
    hole_mask = filled & (~mask)
    _, n_holes = ndimage.label(hole_mask) if hole_mask.any() else (None, 0)
    dil = ndimage.binary_dilation(mask, structure=_STRUCT_8)
    contour_mask = dil & (~filled) & (grid == bg_col)
    edges = int(r0 == 0) + int(r1 == h - 1) + int(c0 == 0) + int(c1 == w - 1)
    is_div = edges >= 2 and (bh == 1 or bw == 1 or int(rs.size) * 2 < bh * bw)
    return Obj(
        mask=mask,
        color=dom,
        colors=tuple(int(c) for c in uniq),
        size=int(rs.size),
        r0=r0, r1=r1, c0=c0, c1=c1,
        holes=int(n_holes),
        hole_mask=hole_mask,
        contour_mask=contour_mask,
        is_divider=bool(is_div),
        touches_edge=edges > 0,
        subgrid=grid[r0:r1 + 1, c0:c1 + 1].copy(),
    )


def objects(
    grid: np.ndarray,
    bg_col: Optional[int] = None,
    conn: int = 8,
    same_color: bool = True,
    ignore_dividers: bool = False,
) -> List[Obj]:
    """Segment foreground objects sorted top-left to bottom-right.

    - `same_color=True`: connected components per colour.
    - `same_color=False`: connected components across all non-bg cells.
    - `ignore_dividers=True`: exclude full-span divider bars/frames.
    """
    arr = np.asarray(grid, dtype=int)
    b = bg(arr) if bg_col is None else int(bg_col)
    struct = _STRUCT_8 if conn == 8 else _STRUCT_4
    out: List[Obj] = []
    if same_color:
        for c in np.unique(arr):
            if int(c) == b:
                continue
            lbl, n = ndimage.label(arr == c, structure=struct)
            for k in range(1, n + 1):
                obj = _build_obj(arr, lbl == k, b)
                if not (ignore_dividers and obj.is_divider):
                    out.append(obj)
    else:
        lbl, n = ndimage.label(arr != b, structure=struct)
        for k in range(1, n + 1):
            obj = _build_obj(arr, lbl == k, b)
            if not (ignore_dividers and obj.is_divider):
                out.append(obj)
    out.sort(key=lambda o: (o.r0, o.c0, -o.size))
    return out


def dividers(grid: np.ndarray, bg_col: Optional[int] = None) -> Tuple[Optional[int], List[int], List[int]]:
    """Find grid-spanning constant interior divider lines: `(divider_color, row_idxs, col_idxs)`."""
    arr = np.asarray(grid, dtype=int)
    h, w = arr.shape
    b = bg(arr) if bg_col is None else int(bg_col)
    for col in np.unique(arr):
        c = int(col)
        if c == b:
            continue
        r_div = [r for r in range(1, h - 1) if np.all(arr[r, :] == c)]
        c_div = [k for k in range(1, w - 1) if np.all(arr[:, k] == c)]
        if r_div or c_div:
            return c, r_div, c_div
    return None, [], []


def split_panels(
    grid: np.ndarray,
    bg_col: Optional[int] = None,
    keep_2d: bool = False,
) -> Union[List[np.ndarray], List[List[np.ndarray]]]:
    """Split `grid` along interior divider lines into sub-panel grids.

    Returns a flat 1D `list[np.ndarray]` when split along a single axis (e.g.
    `left, right = split_panels(grid)` or `top, bottom = split_panels(grid)`),
    and a 2D `list[list[np.ndarray]]` when split along both axes (or `keep_2d=True`).
    """
    arr = np.asarray(grid, dtype=int)
    h, w = arr.shape
    _, r_div, c_div = dividers(arr, bg_col=bg_col)
    r_bounds = [-1, *r_div, h]
    c_bounds = [-1, *c_div, w]
    rs = [(r_bounds[i] + 1, r_bounds[i + 1]) for i in range(len(r_bounds) - 1) if r_bounds[i + 1] > r_bounds[i] + 1]
    cs = [(c_bounds[i] + 1, c_bounds[i + 1]) for i in range(len(c_bounds) - 1) if c_bounds[i + 1] > c_bounds[i] + 1]
    grid_2d = [[arr[r0:r1, c0:c1].copy() for c0, c1 in cs] for r0, r1 in rs]
    if keep_2d:
        return grid_2d
    if len(rs) == 1:
        return grid_2d[0]
    if len(cs) == 1:
        return [row[0] for row in grid_2d]
    return grid_2d


def join_panels(
    panels: Sequence[Any],
    divider_color: Optional[int] = None,
    axis: Optional[int] = None,
) -> np.ndarray:
    """Reassemble either a 1D `list[grid]` or 2D `list[list[grid]]` of sub-panels,
    optionally separated by 1-cell divider lines."""
    if not panels:
        return np.zeros((0, 0), dtype=int)
    first = panels[0]
    is_1d = isinstance(first, np.ndarray) and first.ndim == 2
    if not is_1d and not isinstance(first, (list, tuple)):
        is_1d = np.asarray(first).ndim == 2
    elif not is_1d and isinstance(first, (list, tuple)) and first:
        # Handle list-of-lists-of-ints (a single 2D grid inside a 1D list of grids)
        inner = first[0]
        if isinstance(inner, (list, tuple)) and inner and isinstance(inner[0], (int, np.integer)):
            is_1d = True

    if is_1d:
        arrs = [np.asarray(p, dtype=int) for p in panels]
        if axis == 0 or (axis is None and len({a.shape[0] for a in arrs}) > 1 and len({a.shape[1] for a in arrs}) == 1):
            grid_2d: List[List[np.ndarray]] = [[a] for a in arrs]
        else:
            grid_2d = [arrs]
    else:
        grid_2d = [[np.asarray(p, dtype=int) for p in row] for row in panels]

    rows_out = []
    for r_idx, row in enumerate(grid_2d):
        row_blocks = []
        for c_idx, p in enumerate(row):
            if c_idx > 0 and divider_color is not None:
                row_blocks.append(np.full((p.shape[0], 1), int(divider_color), dtype=int))
            row_blocks.append(p)
        row_arr = np.concatenate(row_blocks, axis=1)
        if r_idx > 0 and divider_color is not None:
            rows_out.append(np.full((1, row_arr.shape[1]), int(divider_color), dtype=int))
        rows_out.append(row_arr)
    return np.concatenate(rows_out, axis=0)


def extract_kv(grid: np.ndarray, bg_col: Optional[int] = None) -> Dict[int, int]:
    """Detect a solid 2-row or 2-col colour-pair legend block and return `{key_col: val_col}`.

    D4-equivariant for edge-mounted legends: the border-facing row/column holds keys
    and the interior-facing row/column holds values (falling back to non-legend colour
    overlap when floating in the interior).
    """
    arr = np.asarray(grid, dtype=int)
    h, w = arr.shape
    b = bg(arr) if bg_col is None else int(bg_col)
    objs = objects(arr, bg_col=b, conn=8, same_color=False)
    key_obj: Optional[Obj] = None
    other_cols = set()
    for o in objs:
        if np.all(o.subgrid != b) and (o.h == 2 or o.w == 2) and len(o.colors) > 2:
            if key_obj is None:
                key_obj = o
                continue
        other_cols.update(o.colors)
    if key_obj is None:
        return {}
    sub = key_obj.subgrid
    top_edge = key_obj.r0 == 0 and key_obj.r1 < h - 1
    bot_edge = key_obj.r1 == h - 1 and key_obj.r0 > 0
    left_edge = key_obj.c0 == 0 and key_obj.c1 < w - 1
    right_edge = key_obj.c1 == w - 1 and key_obj.c0 > 0

    def _row_map(flip: bool) -> Dict[int, int]:
        kr, vr = (1, 0) if flip else (0, 1)
        return {int(sub[kr, j]): int(sub[vr, j]) for j in range(sub.shape[1])}

    def _col_map(flip: bool) -> Dict[int, int]:
        kc, vc = (1, 0) if flip else (0, 1)
        return {int(sub[i, kc]): int(sub[i, vc]) for i in range(sub.shape[0])}

    # Edge-mounted orientation (invariant to mid-rollout painting!)
    if key_obj.h == 2 and (key_obj.w > 2 or ((top_edge or bot_edge) and not (left_edge or right_edge))):
        if bot_edge:
            return _row_map(flip=True)
        if top_edge:
            return _row_map(flip=False)
    if key_obj.w == 2 and (key_obj.h > 2 or ((left_edge or right_edge) and not (top_edge or bot_edge))):
        if right_edge:
            return _col_map(flip=True)
        if left_edge:
            return _col_map(flip=False)

    candidates: List[Dict[int, int]] = []
    if key_obj.h == 2:
        candidates.extend([_row_map(False), _row_map(True)])
    if key_obj.w == 2:
        candidates.extend([_col_map(False), _col_map(True)])
    return max(candidates, key=lambda m: len(set(m) & other_cols)) if candidates else {}


def _mask_of(target: Union[Obj, np.ndarray]) -> np.ndarray:
    return target.mask if isinstance(target, Obj) else np.asarray(target, dtype=bool)


def paint(grid: np.ndarray, target: Union[Obj, np.ndarray], color: int) -> np.ndarray:
    """Return copy of `grid` with `target` (`Obj` or bool mask) painted `color`."""
    out = np.asarray(grid, dtype=int).copy()
    out[_mask_of(target)] = int(color)
    return out


def erase(grid: np.ndarray, target: Union[Obj, np.ndarray], bg_col: Optional[int] = None) -> np.ndarray:
    """Return copy of `grid` with `target` (`Obj` or bool mask) erased to background."""
    arr = np.asarray(grid, dtype=int)
    return paint(arr, target, bg(arr) if bg_col is None else int(bg_col))


def fill_holes(grid: np.ndarray, obj: Obj, color: int) -> np.ndarray:
    """Return copy of `grid` with interior holes of `obj` painted `color`."""
    out = np.asarray(grid, dtype=int).copy()
    out[obj.hole_mask] = int(color)
    return out


def contour(grid: np.ndarray, obj: Obj, color: int, conn: int = 8) -> np.ndarray:
    """Return copy of `grid` with exterior background border of `obj` painted `color`."""
    out = np.asarray(grid, dtype=int).copy()
    if conn == 8:
        out[obj.contour_mask] = int(color)
    else:
        b = bg(out)
        filled = ndimage.binary_fill_holes(obj.mask)
        dil = ndimage.binary_dilation(obj.mask, structure=_STRUCT_4)
        out[dil & (~filled) & (out == b)] = int(color)
    return out


def recolor_by_match(
    grid: np.ndarray,
    targets: Sequence[Obj],
    refs: Sequence[Obj],
    key: Union[str, Callable[[Obj], Any]] = "holes",
    erase_unmatched: bool = False,
    bg_col: Optional[int] = None,
) -> np.ndarray:
    """Recolor each `Obj` in `targets` by matching `key` (`'holes'`, `'shape'`, `'area'`, or fn)
    against `refs` (requiring a unique colour per key value)."""
    arr = np.asarray(grid, dtype=int)
    b = bg(arr) if bg_col is None else int(bg_col)
    if callable(key):
        key_fn = key
    elif key == "holes":
        key_fn = lambda o: o.holes  # noqa: E731
    elif key == "shape":
        key_fn = lambda o: o.shape_key  # noqa: E731
    elif key == "area":
        key_fn = lambda o: o.size  # noqa: E731
    else:
        raise ValueError(f"Unknown match key {key!r}")

    by_k: Dict[Any, set] = {}
    for r in refs:
        if not r.is_divider:
            by_k.setdefault(key_fn(r), set()).add(r.color)
    lookup = {k: next(iter(cols)) for k, cols in by_k.items() if len(cols) == 1}

    out = arr.copy()
    for t in targets:
        k = key_fn(t)
        if k in lookup:
            out[t.mask] = lookup[k]
        elif erase_unmatched:
            out[t.mask] = b
    return out


def slide(grid: np.ndarray, obj: Obj, direction: str, bg_col: Optional[int] = None) -> np.ndarray:
    """Slide `obj` in `'N'/'S'/'E'/'W'` (or `'dock'` along shortest clear cardinal path to an obstacle)."""
    arr = np.asarray(grid, dtype=int)
    h, w = arr.shape
    b = bg(arr) if bg_col is None else int(bg_col)
    rs, cs = np.nonzero(obj.mask)
    vals = arr[rs, cs]
    base = arr.copy()
    base[rs, cs] = b

    if direction == "dock":
        best = None
        for dr, dc in _DIRS.values():
            cr, cc, steps, hit = rs, cs, 0, False
            while True:
                nr, nc = cr + dr, cc + dc
                if np.any(nr < 0) or np.any(nr >= h) or np.any(nc < 0) or np.any(nc >= w):
                    break
                if np.any(base[nr, nc] != b):
                    hit = True
                    break
                cr, cc, steps = nr, nc, steps + 1
            if hit and steps > 0 and (best is None or steps < best[0]):
                best = (steps, cr, cc)
        if best is None:
            return arr.copy()
        base[best[1], best[2]] = vals
        return base

    dr, dc = _DIRS[direction]
    cr, cc = rs, cs
    while True:
        nr, nc = cr + dr, cc + dc
        if np.any(nr < 0) or np.any(nr >= h) or np.any(nc < 0) or np.any(nc >= w):
            break
        if np.any(base[nr, nc] != b):
            break
        cr, cc = nr, nc
    base[cr, cc] = vals
    return base


def stamp(
    grid: np.ndarray,
    patch: np.ndarray,
    top: int,
    left: int,
    transparent: Optional[int] = None,
) -> np.ndarray:
    """Paste `patch` onto a copy of `grid` at `(top, left)` with bounds clipping."""
    out = np.asarray(grid, dtype=int).copy()
    p = np.asarray(patch, dtype=int)
    h, w = out.shape
    ph, pw = p.shape
    for r in range(ph):
        rr = top + r
        if 0 <= rr < h:
            for c in range(pw):
                cc = left + c
                if 0 <= cc < w and (transparent is None or int(p[r, c]) != transparent):
                    out[rr, cc] = int(p[r, c])
    return out


def flood_fill(
    grid: np.ndarray,
    wall: Optional[int] = None,
    conn: int = 4,
    bg_col: Optional[int] = None,
    max_steps: int = 32,
) -> np.ndarray:
    """Synchronous cellular propagation: background cells adopt their unique non-wall neighbour colour."""
    arr = np.asarray(grid, dtype=int).copy()
    if bg_col is None:
        b = bg(arr)
        if wall is not None and b == wall:
            # If the wall itself is the most frequent colour, pick the next most frequent (or 0)
            vals, cnts = np.unique(arr[arr != wall], return_counts=True)
            b = 0 if (vals.size == 0 or (0 in vals and cnts[vals == 0][0] == cnts.max())) else int(vals[int(np.argmax(cnts))])
    else:
        b = int(bg_col)
    if wall is None:
        fg = arr[arr != b]
        if fg.size:
            vals, cnts = np.unique(fg, return_counts=True)
            wall = int(vals[int(np.argmax(cnts))])
        else:
            wall = -1
    offsets = ((-1, 0), (1, 0), (0, -1), (0, 1)) if conn == 4 else (
        (-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1),
    )
    h, w = arr.shape
    for _ in range(max_steps):
        first = np.full((h, w), -1, dtype=np.int16)
        conflict = np.zeros((h, w), dtype=bool)
        for dr, dc in offsets:
            nb = np.full((h, w), -1, dtype=np.int16)
            r_src = slice(max(0, dr), min(h, h + dr))
            c_src = slice(max(0, dc), min(w, w + dc))
            r_dst = slice(max(0, -dr), min(h, h - dr))
            c_dst = slice(max(0, -dc), min(w, w - dc))
            nb[r_dst, c_dst] = arr[r_src, c_src]
            valid = (nb >= 0) & (nb != b) & (nb != wall)
            conflict |= valid & (first >= 0) & (nb != first)
            take = valid & (first < 0)
            first[take] = nb[take]
        first[conflict] = -1
        fire = (arr == b) & (first >= 0)
        if not fire.any():
            break
        arr[fire] = first[fire]
    return arr


def connect_aligned(grid: np.ndarray, bg_col: Optional[int] = None) -> np.ndarray:
    """Paint clear background gaps between horizontally or vertically aligned same-colour cells."""
    arr = np.asarray(grid, dtype=int)
    b = bg(arr) if bg_col is None else int(bg_col)
    h, w = arr.shape
    out = arr.copy()
    for r in range(h):
        cols = np.where(arr[r] != b)[0]
        for a, c in zip(cols[:-1], cols[1:]):
            if arr[r, a] == arr[r, c] and c - a > 1:
                out[r, a + 1:c] = arr[r, a]
    for c in range(w):
        rows = np.where(arr[:, c] != b)[0]
        for a, r in zip(rows[:-1], rows[1:]):
            if arr[a, c] == arr[r, c] and r - a > 1 and np.all(out[a + 1:r, c] == b):
                out[a + 1:r, c] = arr[a, c]
    return out


def crop_content(grid: np.ndarray, bg_col: Optional[int] = None) -> np.ndarray:
    """Crop `grid` tightly to the bounding box of all non-background cells."""
    arr = np.asarray(grid, dtype=int)
    if arr.ndim != 2 or arr.size == 0:
        return arr.copy()
    b = bg(arr) if bg_col is None else int(bg_col)
    rs, cs = np.nonzero(arr != b)
    if rs.size == 0:
        return arr.copy()
    return arr[int(rs.min()):int(rs.max()) + 1, int(cs.min()):int(cs.max()) + 1].copy()


def tile(grid: np.ndarray, ry: int, rx: int) -> np.ndarray:
    """Tile `grid` `ry` times vertically and `rx` times horizontally."""
    return np.tile(np.asarray(grid, dtype=int), (int(ry), int(rx)))


def rescale(grid: np.ndarray, sy: int, sx: int) -> np.ndarray:
    """Nearest-neighbour upscale `grid` by integer factors `(sy, sx)`."""
    return np.repeat(np.repeat(np.asarray(grid, dtype=int), int(sy), axis=0), int(sx), axis=1)


# ---------------------------------------------------------------------------
# RL -> Shared IR code export (so RL hands LLM an editable program, not a grid!)
# ---------------------------------------------------------------------------

def rl_prefix_to_ir(transform_name: Optional[str], rl_steps: Sequence[str]) -> Optional[str]:
    """Export clean RL shape transforms (`tile_3x3`, `crop_content`, `rot90`, `flip_*`,
    `scale_*`) into editable Shared IR Python code for LLM continuation."""
    if not transform_name or transform_name == "identity":
        return None
    expr_lines: List[str] = ["def transform(grid):", "    out = grid.copy()"]
    parts = [p.strip() for p in transform_name.split("->") if p.strip()]
    for part in parts:
        if part == "crop_content":
            expr_lines.append("    out = crop_content(out)")
        elif part.startswith("tile_") and "x" in part[5:]:
            ry, rx = part[5:].split("x", 1)
            if ry.isdigit() and rx.isdigit():
                expr_lines.append(f"    out = tile(out, {ry}, {rx})")
            else:
                return None
        elif part.startswith("scale_") and "x" in part[6:]:
            sy, sx = part[6:].split("x", 1)
            if sy.isdigit() and sx.isdigit():
                expr_lines.append(f"    out = rescale(out, {sy}, {sx})")
            else:
                return None
        elif part == "rot90":
            expr_lines.append("    out = np.rot90(out, -1)")
        elif part == "rot180":
            expr_lines.append("    out = np.rot90(out, 2)")
        elif part == "rot270":
            expr_lines.append("    out = np.rot90(out, 1)")
        elif part == "flip_rows":
            expr_lines.append("    out = np.flipud(out)")
        elif part == "flip_columns":
            expr_lines.append("    out = np.fliplr(out)")
        elif part == "transpose":
            expr_lines.append("    out = out.T.copy()")
        else:
            return None
    if rl_steps:
        expr_lines.append(f"    # RL also tried: {' -> '.join(rl_steps)} (edit or replace below)")
    expr_lines.append("    return out")
    return "\n".join(expr_lines)


def detect_structural_ir_starter(
    pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    test_input: np.ndarray,
) -> Optional[Tuple[str, str]]:
    """Detect a verified Core-Knowledge structural decomposition across ALL train pairs
    and `test_input`, returning `(tag, editable_ir_starter_code)` without mutating grids.

    Covers four 100% general Core-Knowledge structures:
    1. Consistent `extract_kv` 2-row/2-col colour-pair legend across all inputs.
    2. Consistent interior `dividers` + `split_panels` across all inputs.
    3. Exact `crop_content(inp).shape == out.shape` across all training pairs.
    4. Same-shape tasks where objects with interior holes (`o.holes > 0`) have
       changed hole cells (`inp -> out`) across every training pair.
    """
    if not pairs:
        return None
    norm_pairs = [(np.asarray(i, dtype=int), np.asarray(o, dtype=int)) for i, o in pairs]
    te = np.asarray(test_input, dtype=int)
    all_in = [i for i, _ in norm_pairs] + [te]

    # 1. Verified colour-pair legend (`extract_kv`)
    kvs = [extract_kv(g) for g in all_in]
    if all(bool(k) for k in kvs):
        sample_kv = dict(list(kvs[0].items())[:4])
        code = (
            "def transform(grid):\n"
            "    out = grid.copy()\n"
            f"    kv = extract_kv(grid)  # verified legend on all inputs (e.g. Ex1: {sample_kv})\n"
            "    for o in objects(grid, ignore_dividers=True):\n"
            "        # complete using kv, o.color, o.holes, fill_holes/paint/erase (pure: out = ...)\n"
            "        pass\n"
            "    return out"
        )
        return "structural_kv", code

    # 2. Verified divider / panel split (`dividers` + `split_panels`)
    divs = [dividers(g) for g in all_in]
    if all(d[0] is not None for d in divs):
        p0 = split_panels(norm_pairs[0][0])
        is_2d = bool(p0) and isinstance(p0[0], list)
        shape_hint = (
            f"2D list[{len(p0)}x{len(p0[0])}]" if is_2d else f"flat 1D list of {len(p0)} panels"
        )
        same_sh = all(i.shape == o.shape for i, o in norm_pairs)
        if same_sh:
            tail = "    return join_panels(panels, dcol)  # or modify out in-place"
        else:
            tail = "    # output is a single/combined panel (check shape contract above)\n    return panels[0][0] if isinstance(panels[0], list) else panels[0]"
        code = (
            "def transform(grid):\n"
            "    dcol, r_div, c_div = dividers(grid)\n"
            f"    panels = split_panels(grid)  # verified {shape_hint}\n"
            f"{tail}"
        )
        return "structural_panels", code

    # 3. Exact tight bounding-box crop (`crop_content`)
    if all(i.shape != o.shape and crop_content(i).shape == o.shape for i, o in norm_pairs):
        code = (
            "def transform(grid):\n"
            "    out = crop_content(grid)  # matches exact output shape on all train pairs\n"
            "    return out"
        )
        return "structural_crop", code

    # 4. Same-shape tasks whose object holes actually change in every training pair
    if all(i.shape == o.shape for i, o in norm_pairs):
        hole_changed_all = True
        for i, o in norm_pairs:
            h_objs = [obj for obj in objects(i, ignore_dividers=True) if obj.holes > 0]
            if not h_objs or not any(np.any(o[obj.hole_mask] != i[obj.hole_mask]) for obj in h_objs):
                hole_changed_all = False
                break
        if hole_changed_all and any(obj.holes > 0 for obj in objects(te, ignore_dividers=True)):
            code = (
                "def transform(grid):\n"
                "    out = grid.copy()\n"
                "    for o in objects(grid, ignore_dividers=True):\n"
                "        if o.holes > 0:\n"
                "            # interior hole cells change on every example; assign out = fill_holes(out, o, ...)\n"
                "            pass\n"
                "    return out"
            )
            return "structural_holes", code

    return None


#: Concise Shared Core-Knowledge IR specification for LLM prompts (~175 tokens).
CORE_IR_SPEC: str = (
    "Pre-imported Shared Core-Knowledge IR (`np`, `ndimage`, `Counter`, `defaultdict`, `deque` also available):\n"
    "- `bg(grid) -> int`, `objects(grid, bg_col=None, conn=8, same_color=True, ignore_dividers=False) -> list[Obj]`\n"
    "  `Obj` attrs: `.mask` (2D bool), `.color` (int), `.colors` (tuple[int]), `.size` (int), `.r0/.r1/.c0/.c1`, `.h`, `.w`, `.box`, "
    "`.holes` (int count, NOT a list!), `.hole_mask` (2D bool), `.contour_mask` (2D bool), `.is_divider`, `.touches_edge`, `.subgrid`\n"
    "- `dividers(grid) -> (col, rows, cols)`, `split_panels(grid) -> list[grid]` (1D if split on 1 axis, 2D `list[list[grid]]` if both), "
    "`join_panels(panels, divider_color=None, axis=None)`, `extract_kv(grid) -> dict[int,int]`\n"
    "- `paint(grid, obj_or_mask, col)`, `erase(grid, obj_or_mask)`, `fill_holes(grid, obj, col)`, `contour(grid, obj, col)` (pure: assign `out = paint(out, ...)`!)\n"
    "- `recolor_by_match(grid, targets, refs, key='holes'|'shape'|'area', erase_unmatched=False)`\n"
    "- `slide(grid, obj, 'N'|'S'|'E'|'W'|'dock')`, `stamp(grid, patch, top, left, transparent=None)`\n"
    "- `flood_fill(grid, wall=None, conn=4)`, `connect_aligned(grid)`, `crop_content(grid)`, `tile(grid, ry, rx)`, `rescale(grid, sy, sx)`"
)

#: Namespace dictionary exposed directly to sandboxed Shared IR execution.
CORE_IR_NAMESPACE: Dict[str, Any] = {
    "bg": bg,
    "Obj": Obj,
    "objects": objects,
    "dividers": dividers,
    "split_panels": split_panels,
    "join_panels": join_panels,
    "extract_kv": extract_kv,
    "paint": paint,
    "erase": erase,
    "fill_holes": fill_holes,
    "contour": contour,
    "recolor_by_match": recolor_by_match,
    "slide": slide,
    "stamp": stamp,
    "flood_fill": flood_fill,
    "connect_aligned": connect_aligned,
    "crop_content": crop_content,
    "tile": tile,
    "rescale": rescale,
}
