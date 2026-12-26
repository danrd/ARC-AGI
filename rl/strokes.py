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
from symbolic.objects_analysis import GridObject
from symbolic.selectors import main_colour

SHAPES = ("box", "inside", "ring", "row", "column",
          "up", "down", "left", "right",
          "up_left", "up_right", "down_left", "down_right",
          "gap_across", "gap_down")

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


def area(shape: str, obj: GridObject, others: Sequence[GridObject], grid_shape) -> np.ndarray:
    """The cells of one stroke, as a mask. `others` are the objects selected
    along with `obj`, which only the two gap strokes look at."""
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
    elif shape == "row":
        mask[rows] = True
    elif shape == "column":
        mask[:, columns] = True
    elif shape == "up":
        mask[:top, columns] = True
    elif shape == "down":
        mask[bottom + 1:, columns] = True
    elif shape == "left":
        mask[rows, :left] = True
    elif shape == "right":
        mask[rows, right + 1:] = True
    elif shape in ("up_left", "up_right", "down_left", "down_right"):
        down = 1 if shape.startswith("down") else -1
        across = 1 if shape.endswith("right") else -1
        _diagonal(mask, (bottom if down > 0 else top) + down,
                  (right if across > 0 else left) + across, down, across)
    elif shape == "gap_across":
        for other in others:
            if other.min_j > right and other.min_i <= bottom and other.max_i >= top:
                mask[max(top, other.min_i):min(bottom, other.max_i) + 1, right + 1:other.min_j] = True
    elif shape == "gap_down":
        for other in others:
            if other.min_i > bottom and other.min_j <= right and other.max_j >= left:
                mask[bottom + 1:other.min_i, max(left, other.min_j):min(right, other.max_j) + 1] = True
    else:
        raise ValueError(f"no stroke is shaped {shape!r}")
    return mask


class Areas:
    """`area` over one grid, each mask made once: strokes that differ only in
    colour paint the same cells."""

    def __init__(self, grid_shape):
        self.grid_shape = grid_shape
        self._masks: Dict[tuple, list] = {}

    def of(self, shape: str, level: int, picked: tuple, objects: Sequence[GridObject]) -> list:
        key = (shape, level, picked)
        if key not in self._masks:
            chosen = [objects[i] for i in picked]
            self._masks[key] = [area(shape, obj, chosen, self.grid_shape) for obj in chosen]
        return self._masks[key]


def paint(grid, stroke: Stroke, objects: Sequence[GridObject], masks, background: int) -> np.ndarray:
    """A copy of `grid` with the stroke drawn from each object in turn.

    `behind` is read off the grid as it was before the step, so the order of
    the objects decides only what two strokes over the same cell leave.
    """
    painted = grid.copy()
    free = grid == background
    for obj, mask in zip(objects, masks):
        colour = main_colour(obj, grid) if stroke.colour is None else stroke.colour
        painted[mask & free if stroke.behind else mask] = colour
    return painted
