"""Cells named by an object rather than by their row and column.

A stroke paints an area whose corners come from a selected object: its box,
the inside of the box, the ring around it, from it to the edge, from it to
the next selected object. It is the coordinate vocabulary (fill, line -
rl/arc_transformators.py) with the coordinates said relatively. An absolute
pair of cells found on one example names nothing in particular on the next;
"from the object to the edge" does.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from data.configs.env_configs import COLORS_MAPPING
from symbolic.selectors import Piece

SHAPES = ("box", "inside", "ring", "border", "halo4", "halo8", "row", "column", "cross",
          "up", "down", "left", "right",
          "ray_up", "ray_down", "ray_left", "ray_right",
          "up_left", "up_right", "down_left", "down_right",
          "gap_across", "gap_down", "same_gap_across", "same_gap_down")

#: In place of a colour word: the colour of the object the stroke starts at.
OWN = "own"

_MARK = "_stroke_"
_BEHIND = "_behind"
_DIGIT = {name: digit for digit, name in COLORS_MAPPING.items() if digit < 10}


@dataclass(frozen=True)
class Stroke:
    """What to paint. `colour` None is the object's own; `behind` leaves
    every cell that is not background as it was."""
    shape: str
    colour: Optional[int]
    behind: bool


def stroke_names(colours: Sequence[str]) -> List[str]:
    """Every stroke in these colour words, named as the env's transforms are:
    the colour first - "blue_stroke_ring", "own_stroke_up_behind"."""
    return [f"{colour}{_MARK}{shape}{behind}"
            for shape in SHAPES for colour in (OWN, *colours) for behind in (_BEHIND, "")]


def parse_stroke(name: str) -> Optional[Stroke]:
    """The stroke this name says, None for a name of anything else."""
    colour, mark, shape = name.partition(_MARK)
    if not mark:
        return None
    behind = shape.endswith(_BEHIND)
    shape = shape.removesuffix(_BEHIND)
    if shape not in SHAPES:
        raise ValueError(f"no stroke is shaped {shape!r}")
    return Stroke(shape, None if colour == OWN else _DIGIT[colour], behind)


def _diagonal(mask, row, column, down, right):
    rows, columns = mask.shape
    while 0 <= row < rows and 0 <= column < columns:
        mask[row, column] = True
        row, column = row + down, column + right


def _ray(mask: np.ndarray, obj: Piece, dr: int, dc: int, grid: Optional[np.ndarray], background: int):
    """Project from the leading edge of `obj` along `(dr, dc)` until hitting a non-background cell or grid edge."""
    rows, cols = mask.shape
    edge: Dict[int, int] = {}
    if dr != 0:
        for r, c in obj.coords:
            if c not in edge or (r > edge[c] if dr > 0 else r < edge[c]):
                edge[c] = r
        for c, r0 in edge.items():
            r = r0 + dr
            while 0 <= r < rows and (grid is None or grid[r, c] == background):
                mask[r, c] = True
                r += dr
    else:
        for r, c in obj.coords:
            if r not in edge or (c > edge[r] if dc > 0 else c < edge[r]):
                edge[r] = c
        for r, c0 in edge.items():
            c = c0 + dc
            while 0 <= c < cols and (grid is None or grid[r, c] == background):
                mask[r, c] = True
                c += dc


def area(shape: str, obj: Piece, others: Sequence[Piece], grid_shape,
         grid: Optional[np.ndarray] = None, background: int = 0) -> np.ndarray:
    """The cells of one stroke, as a mask. `others` are the objects selected
    along with `obj`, which the gap strokes look at; `grid` and `background`
    are used by obstacle-stopping rays and same-colour gaps."""
    mask = np.zeros(grid_shape, dtype=bool)
    top, bottom, left, right = obj.min_i, obj.max_i, obj.min_j, obj.max_j
    rows, columns = slice(top, bottom + 1), slice(left, right + 1)
    if shape == "box":
        mask[rows, columns] = True
    elif shape == "inside":
        mask[top + 1:bottom, left + 1:right] = True
    elif shape == "ring":
        mask[max(top - 1, 0):bottom + 2, max(left - 1, 0):right + 2] = True
        mask[rows, columns] = False
    elif shape == "border":
        own = set(obj.coords)
        for r, c in own:
            if any((r + dr, c + dc) not in own for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))):
                mask[r, c] = True
    elif shape in ("halo4", "halo8"):
        own = set(obj.coords)
        rows_n, cols_n = grid_shape
        nbrs = ((-1, 0), (1, 0), (0, -1), (0, 1)) if shape == "halo4" else (
            (-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)
        )
        for r, c in own:
            for dr, dc in nbrs:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows_n and 0 <= nc < cols_n and (nr, nc) not in own:
                    mask[nr, nc] = True
    elif shape == "row":
        mask[rows] = True
    elif shape == "column":
        mask[:, columns] = True
    elif shape == "cross":
        mask[rows] = True
        mask[:, columns] = True
    elif shape == "up":
        mask[:top, columns] = True
    elif shape == "down":
        mask[bottom + 1:, columns] = True
    elif shape == "left":
        mask[rows, :left] = True
    elif shape == "right":
        mask[rows, right + 1:] = True
    elif shape == "ray_up":
        _ray(mask, obj, -1, 0, grid, background)
    elif shape == "ray_down":
        _ray(mask, obj, 1, 0, grid, background)
    elif shape == "ray_left":
        _ray(mask, obj, 0, -1, grid, background)
    elif shape == "ray_right":
        _ray(mask, obj, 0, 1, grid, background)
    elif shape in ("up_left", "up_right", "down_left", "down_right"):
        down = 1 if shape.startswith("down") else -1
        across = 1 if shape.endswith("right") else -1
        _diagonal(mask, (bottom if down > 0 else top) + down,
                  (right if across > 0 else left) + across, down, across)
    elif shape in ("gap_across", "same_gap_across"):
        same_only = shape == "same_gap_across"
        my_col = obj.main_colour if same_only else None
        for other in others:
            if other.min_j > right and other.min_i <= bottom and other.max_i >= top:
                if same_only and other.main_colour != my_col:
                    continue
                mask[max(top, other.min_i):min(bottom, other.max_i) + 1, right + 1:other.min_j] = True
    elif shape in ("gap_down", "same_gap_down"):
        same_only = shape == "same_gap_down"
        my_col = obj.main_colour if same_only else None
        for other in others:
            if other.min_i > bottom and other.min_j <= right and other.max_j >= left:
                if same_only and other.main_colour != my_col:
                    continue
                mask[bottom + 1:other.min_i, max(left, other.min_j):min(right, other.max_j) + 1] = True
    else:
        raise ValueError(f"no stroke is shaped {shape!r}")
    return mask


class Areas:
    """`area` over one grid, each mask made once: strokes that differ only in
    colour paint the same cells."""

    def __init__(self, grid_shape, grid: Optional[np.ndarray] = None, background: int = 0):
        self.grid_shape = grid_shape
        self.grid = grid
        self.background = background
        self._masks: Dict[tuple, list] = {}

    def of(self, shape: str, level: int, picked: tuple, objects: Sequence[Piece]) -> list:
        key = (shape, level, picked)
        if key not in self._masks:
            chosen = [objects[i] for i in picked]
            self._masks[key] = [area(shape, obj, chosen, self.grid_shape, self.grid, self.background)
                                for obj in chosen]
        return self._masks[key]


def paint(grid, stroke: Stroke, objects: Sequence[Piece], masks, background: int) -> np.ndarray:
    """A copy of `grid` with the stroke drawn from each object in turn.

    `behind` is read off the grid as it was before the step, so the order of
    the objects decides only what two strokes over the same cell leave.
    """
    painted = grid.copy()
    free = grid == background
    for obj, mask in zip(objects, masks):
        colour = obj.main_colour if stroke.colour is None else stroke.colour
        painted[mask & free if stroke.behind else mask] = colour
    return painted
