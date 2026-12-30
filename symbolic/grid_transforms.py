"""A small library of whole-grid transformations, each taking a grid to another grid (or to None when it does not apply).

The cell rules of symbolic.rule_search change cells in place, so they only reach tasks whose output has the input's
shape. Many of the rest are a rearrangement - the grid turned, mirrored, cut to what it holds, repeated or shrunk -
followed by a recolouring that a cell rule can say. `TRANSFORMS` is that first step; symbolic.transformed_rules puts
the rule search after it.
"""
from collections import Counter
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage

from symbolic.cell_features import background

#: Maximum grid side produced by any expanding whole-grid transform (ARC grids <= 30x30).
MAX_SIDE = 30


def _bounded(out: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if out is None or out.size == 0 or out.shape[0] > MAX_SIDE or out.shape[1] > MAX_SIDE:
        return None
    return np.ascontiguousarray(out)


def box(mask: np.ndarray) -> Optional[tuple]:
    """(row start, row stop, column start, column stop) of the cells in `mask`, or None when there are none."""
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return None
    return rows.min(), rows.max() + 1, cols.min(), cols.max() + 1


def crop_to_content(grid):
    found = box(grid != background(grid))
    return None if found is None else grid[found[0]:found[1], found[2]:found[3]]


def crop_to_piece(grid, largest: bool):
    """The bounding box of the largest (or smallest) piece of non-background cells, touching at corners too."""
    labelled, count = ndimage.label(grid != background(grid), structure=np.ones((3, 3)))
    if not count:
        return None
    sizes = np.bincount(labelled.ravel())[1:]
    pick = int(sizes.argmax() if largest else sizes.argmin()) + 1
    found = box(labelled == pick)
    return grid[found[0]:found[1], found[2]:found[3]]


def downscale(grid, k: int):
    """Every k-th cell, when the grid is made of k x k blocks of one colour."""
    height, width = grid.shape
    if height % k or width % k or min(height, width) < k * 2:
        return None
    small = grid[::k, ::k]
    return small if np.array_equal(np.kron(small, np.ones((k, k), dtype=grid.dtype)), grid) else None


def trim(grid):
    return grid[1:-1, 1:-1] if min(grid.shape) > 2 else None


def pad(grid):
    return np.pad(grid, 1, constant_values=background(grid))


def half(grid, side: str):
    height, width = grid.shape
    if side in ("left", "right") and width < 2 or side in ("top", "bottom") and height < 2:
        return None
    return {"left": grid[:, :width // 2], "right": grid[:, width - width // 2:],
            "top": grid[:height // 2], "bottom": grid[height - height // 2:]}[side]


def mirrored(grid, horizontal: bool, vertical: bool):
    out = grid
    if horizontal:
        out = np.hstack([out, out[:, ::-1]])
    if vertical:
        out = np.vstack([out, out[::-1]])
    return out


def dedup(grid, axis: int):
    """The grid with consecutive equal rows (axis 0) or columns (axis 1) merged into one: the grid a stretched one was
    made from. None when nothing merges."""
    moved = grid if axis == 0 else grid.T
    keep = [0] + [i for i in range(1, len(moved)) if not np.array_equal(moved[i], moved[i - 1])]
    out = moved[keep]
    if len(keep) == len(moved):
        return None
    return out if axis == 0 else out.T


def dedup_both(grid):
    rows = dedup(grid, 0)
    rows = grid if rows is None else rows
    both = dedup(rows, 1)
    both = rows if both is None else both
    return None if both.shape == grid.shape else both


def crop_to_colour(grid, rarest: bool):
    """The bounding box of all cells of the rarest (or commonest) colour that is not the background."""
    background_colour = background(grid)
    colours, counts = np.unique(grid[grid != background_colour], return_counts=True)
    if not len(colours):
        return None
    colour = colours[counts.argmin() if rarest else counts.argmax()]
    found = box(grid == colour)
    return grid[found[0]:found[1], found[2]:found[3]]


def parts(grid, vertical: bool):
    """The two halves of the grid side by side (or one above the other) with a divider line of one colour between them
    left out, or None when the grid cannot be cut in two equal parts."""
    moved = grid.T if vertical else grid
    width = moved.shape[1]
    if width < 2:
        return None
    half_width = width // 2
    if width % 2 == 1 and len(np.unique(moved[:, half_width])) > 1:
        return None                                      # an odd grid is cut at a line of one colour, or not at all
    first, second = moved[:, :half_width], moved[:, width - half_width:]
    return (first.T, second.T) if vertical else (first, second)


def combined(grid, vertical: bool, how: str):
    """The two parts of the grid laid over each other cell by cell: `or_first`/`or_second` keep the cell of the named
    part that is not background (the first part's wins in `or_first`), `and` the first part's cell where both have one,
    `xor` the cell of the one part that has one, `nor` a mark where neither does."""
    cut = parts(grid, vertical)
    if cut is None:
        return None
    first, second = cut
    bg = background(grid)
    a, b = first != bg, second != bg
    if how == "or_first":
        return np.where(a, first, second)
    if how == "or_second":
        return np.where(b, second, first)
    if how == "and":
        return np.where(a & b, first, bg)
    if how == "xor":
        return np.where(a & ~b, first, np.where(b & ~a, second, bg))
    return np.where(~a & ~b, (bg + 1) % 10, bg)


def mirror_odd(grid: np.ndarray, horizontal: bool, vertical: bool, flip_first: bool = False) -> Optional[np.ndarray]:
    """Mirror a grid sharing its border row/column (produces 2w-1 or 2h-1)."""
    out = grid
    if horizontal:
        if out.shape[1] < 2:
            return None
        out = np.hstack([out[:, :0:-1], out]) if flip_first else np.hstack([out, out[:, -2::-1]])
    if vertical:
        if out.shape[0] < 2:
            return None
        out = np.vstack([out[:0:-1, :], out]) if flip_first else np.vstack([out, out[-2::-1, :]])
    return _bounded(out)


def rot_tile_2x2(grid: np.ndarray, ccw: bool = False) -> Optional[np.ndarray]:
    if grid.shape[0] != grid.shape[1] or grid.shape[0] * 2 > MAX_SIDE:
        return None
    k1, k3 = (1, 3) if ccw else (3, 1)
    top = np.hstack([grid, np.rot90(grid, k1)])
    bot = np.hstack([np.rot90(grid, k3), np.rot90(grid, 2)])
    return _bounded(np.vstack([top, bot]))


def fractal_tile(grid: np.ndarray, invert: bool = False) -> Optional[np.ndarray]:
    """Replace every foreground (or background, if `invert`) cell with a copy of `grid`."""
    h, w = grid.shape
    if h * h > MAX_SIDE or w * w > MAX_SIDE or min(h, w) < 2:
        return None
    bg = background(grid)
    mask = (grid == bg) if invert else (grid != bg)
    out = np.full((h * h, w * w), bg, dtype=grid.dtype)
    for r, c in zip(*np.nonzero(mask)):
        out[r * h:(r + 1) * h, c * w:(c + 1) * w] = grid
    return _bounded(out)


def divider_panels(grid: np.ndarray) -> Optional[List[np.ndarray]]:
    """Split `grid` into equal-sized panels separated by uniform full-row/col divider lines."""
    h, w = grid.shape
    if max(h, w) < 3:
        return None
    bg = background(grid)
    row_unif = [int(grid[r, 0]) for r in range(h) if np.all(grid[r] == grid[r, 0])]
    col_unif = [int(grid[0, c]) for c in range(w) if np.all(grid[:, c] == grid[0, c])]
    candidates = [c for c in dict.fromkeys(row_unif + col_unif) if c != bg] or list(dict.fromkeys(row_unif + col_unif))
    for sep in candidates:
        row_seps = [r for r in range(h) if np.all(grid[r] == sep)]
        col_seps = [c for c in range(w) if np.all(grid[:, c] == sep)]

        def spans(length: int, cuts: List[int]) -> List[Tuple[int, int]]:
            out, prev = [], 0
            for cut in cuts:
                if cut > prev:
                    out.append((prev, cut))
                prev = cut + 1
            if prev < length:
                out.append((prev, length))
            return out

        r_spans = spans(h, row_seps)
        c_spans = spans(w, col_seps)
        if len(r_spans) * len(c_spans) < 2:
            continue
        r_lens = {b - a for a, b in r_spans}
        c_lens = {b - a for a, b in c_spans}
        if len(r_lens) != 1 or len(c_lens) != 1:
            continue
        if next(iter(r_lens)) == h and next(iter(c_lens)) == w:
            continue
        return [grid[r0:r1, c0:c1] for r0, r1 in r_spans for c0, c1 in c_spans]
    return None


def panel_op(grid: np.ndarray, how: str) -> Optional[np.ndarray]:
    panels = divider_panels(grid)
    if not panels:
        return None
    bg = background(grid)
    if how == "or":
        out = np.full_like(panels[0], bg)
        for p in panels:
            mask = (out == bg) & (p != bg)
            out[mask] = p[mask]
        return _bounded(out)
    if how == "and":
        fg_all = np.ones(panels[0].shape, dtype=bool)
        for p in panels:
            fg_all &= (p != bg)
        return _bounded(np.where(fg_all, panels[0], bg))
    if how == "xor":
        counts = sum((p != bg).astype(int) for p in panels)
        out = np.full_like(panels[0], bg)
        for p in panels:
            mask = (counts == 1) & (p != bg)
            out[mask] = p[mask]
        return _bounded(out)
    if how == "odd":
        keys = [p.tobytes() for p in panels]
        freq = Counter(keys)
        alone = [p for p, k in zip(panels, keys) if freq[k] == 1]
        return _bounded(alone[0]) if len(alone) == 1 else None
    if how == "most_fg":
        scores = [int((p != bg).sum()) for p in panels]
        best = max(scores)
        return _bounded(panels[scores.index(best)]) if scores.count(best) == 1 else None
    if how == "least_fg":
        scores = [int((p != bg).sum()) for p in panels]
        best = min(scores)
        return _bounded(panels[scores.index(best)]) if scores.count(best) == 1 else None
    return None


#: Non-identity dihedral D4 symmetry transforms (used for 2-step `base->D4` composition).
D4_NAMES: Tuple[str, ...] = (
    "rot90", "rot180", "rot270", "flip_rows", "flip_columns", "transpose", "anti_transpose",
)

#: name -> function of a grid (the 46 base Core Knowledge transforms). Applying one never changes its argument.
TRANSFORMS: Dict[str, Callable[[np.ndarray], Optional[np.ndarray]]] = {
    "identity": lambda g: g,
    "rot90": lambda g: np.rot90(g, 1),
    "rot180": lambda g: np.rot90(g, 2),
    "rot270": lambda g: np.rot90(g, 3),
    "flip_rows": lambda g: g[::-1],
    "flip_columns": lambda g: g[:, ::-1],
    "transpose": lambda g: g.T,
    "anti_transpose": lambda g: np.rot90(g, 2).T,
    "up2": lambda g: np.kron(g, np.ones((2, 2), dtype=g.dtype)),
    "up3": lambda g: np.kron(g, np.ones((3, 3), dtype=g.dtype)),
    "up4": lambda g: np.kron(g, np.ones((4, 4), dtype=g.dtype)),
    "down2": lambda g: downscale(g, 2),
    "down3": lambda g: downscale(g, 3),
    "tile_2x1": lambda g: np.tile(g, (2, 1)),
    "tile_1x2": lambda g: np.tile(g, (1, 2)),
    "tile_2x2": lambda g: np.tile(g, (2, 2)),
    "tile_3x3": lambda g: np.tile(g, (3, 3)),
    "mirror_right": lambda g: mirrored(g, True, False),
    "mirror_down": lambda g: mirrored(g, False, True),
    "mirror_both": lambda g: mirrored(g, True, True),
    "crop_content": crop_to_content,
    "crop_largest": lambda g: crop_to_piece(g, True),
    "crop_smallest": lambda g: crop_to_piece(g, False),
    "left_half": lambda g: half(g, "left"),
    "right_half": lambda g: half(g, "right"),
    "top_half": lambda g: half(g, "top"),
    "bottom_half": lambda g: half(g, "bottom"),
    "trim": trim,
    "pad": pad,
    "down4": lambda g: downscale(g, 4),
    "down5": lambda g: downscale(g, 5),
    "dedup_rows": lambda g: dedup(g, 0),
    "dedup_columns": lambda g: dedup(g, 1),
    "dedup_both": dedup_both,
    "crop_rarest_colour": lambda g: crop_to_colour(g, True),
    "crop_commonest_colour": lambda g: crop_to_colour(g, False),
}
for _axis, _vertical in (("side", False), ("stack", True)):
    for _how in ("or_first", "or_second", "and", "xor", "nor"):
        TRANSFORMS[f"{_axis}_{_how}"] = (lambda g, v=_vertical, h=_how: combined(g, v, h))

#: Extended Core Knowledge whole-grid transforms shared identically by `symbolic` and `rl`.
EXTENDED_TRANSFORMS: Dict[str, Callable[[np.ndarray], Optional[np.ndarray]]] = {
    "tile_1x3": lambda g: _bounded(np.tile(g, (1, 3))),
    "tile_3x1": lambda g: _bounded(np.tile(g, (3, 1))),
    "tile_2x3": lambda g: _bounded(np.tile(g, (2, 3))),
    "tile_3x2": lambda g: _bounded(np.tile(g, (3, 2))),
    "mirror_left": lambda g: _bounded(np.hstack([g[:, ::-1], g])),
    "mirror_up": lambda g: _bounded(np.vstack([g[::-1], g])),
    "mirror_left_up": lambda g: _bounded(np.vstack([np.hstack([g[::-1, ::-1], g[::-1]]), np.hstack([g[:, ::-1], g])])),
    "mirror_odd_right": lambda g: mirror_odd(g, True, False, False),
    "mirror_odd_left": lambda g: mirror_odd(g, True, False, True),
    "mirror_odd_down": lambda g: mirror_odd(g, False, True, False),
    "mirror_odd_up": lambda g: mirror_odd(g, False, True, True),
    "mirror_odd_both": lambda g: mirror_odd(g, True, True, False),
    "rot_tile_2x2": lambda g: rot_tile_2x2(g, ccw=False),
    "rot_tile_2x2_ccw": lambda g: rot_tile_2x2(g, ccw=True),
    "fractal_tile": lambda g: fractal_tile(g, invert=False),
    "fractal_tile_inv": lambda g: fractal_tile(g, invert=True),
    "trim_2": lambda g: _bounded(g[2:-2, 2:-2]) if min(g.shape) > 4 else None,
    "panel_or": lambda g: panel_op(g, "or"),
    "panel_and": lambda g: panel_op(g, "and"),
    "panel_xor": lambda g: panel_op(g, "xor"),
    "panel_odd": lambda g: panel_op(g, "odd"),
    "panel_most_fg": lambda g: panel_op(g, "most_fg"),
    "panel_least_fg": lambda g: panel_op(g, "least_fg"),
}

#: Single-source-of-truth whole-grid transform registry shared by `symbolic` and `rl`.
ALL_TRANSFORMS: Dict[str, Callable[[np.ndarray], Optional[np.ndarray]]] = {
    **TRANSFORMS,
    **EXTENDED_TRANSFORMS,
}


def transformed(name: str, grid) -> Optional[np.ndarray]:
    """`grid` after the named transformation (or `"a->b"` composition), or None when it does not apply
    or produces an empty / oversized grid."""
    cur: Optional[np.ndarray] = np.asarray(grid)
    for part in name.split("->"):
        fn = ALL_TRANSFORMS.get(part)
        if fn is None or cur is None:
            return None
        cur = fn(cur)
        if cur is None or cur.size == 0 or cur.shape[0] > MAX_SIDE or cur.shape[1] > MAX_SIDE:
            return None
    return np.ascontiguousarray(cur)
