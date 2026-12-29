"""Objects named by what they are rather than by their number.

`objects[2]` is the third component a scan happened to meet; in the next
example of the same task the third component is something else, so a
sequence of actions written in slot numbers says nothing about any grid but
the one it was found on. "The largest object" or "every object holding red"
can be asked of every example and of the test grid, which is what lets one
program be written for all of them (rl/program_env.py).

The names are general - extremes of size and position, being the odd one
out, colour, size, having a hole - and none was written for a particular
task.
"""
from __future__ import annotations

from collections import Counter
from functools import cached_property
from typing import Callable, Dict, List, Sequence, Tuple, Union

import numpy as np
from scipy import ndimage

from symbolic.objects_analysis import GridObject

#: How a grid is cut into objects: 0 does not cut it, the grid is one object;
#: 1 joins touching cells of any colour, 2 only cells of one colour, 3 groups
#: all cells of each non-background colour into one object (even disconnected).
#: Levels 1 and 2 are what summaries.GridSummary finds under the same numbers.
#: 0 is there for the grids with no background to stand out from; 3 is there
#: for disconnected same-colour patterns (dashed frames, constellations).
LEVELS = (0, 1, 2, 3)

#: The cuts that find ground instead of objects: the patches of background
#: joined by side. By side, because objects are joined by corner as well: a
#: diagonal wall then holds on both counts, and no patch leaks through one.
#: "enclosed" are the patches that touch no edge of the grid, "open" those
#: that do, "regions" all of them. Being enclosed is a cut and not a word
#: like the others, so that it goes together with every one of them: "the
#: largest enclosed patch", "the enclosed patches of one cell". A cut of its
#: own beside LEVELS: what can be done to ground is not what can be done to
#: an object (rl/program_env.py).
REGION_LEVELS = ("regions", "enclosed", "open")

#: A grid cut into more pieces than this is texture rather than objects, and
#: naming one of them takes longer than it is worth.
MAX_OBJECTS = 40

_EVERY_WAY = np.ones((3, 3), dtype=int)


class Piece:
    """One object as far as a selector or a stroke asks about it: its cells,
    its box, its colours and whether it has holes.

    A GridObject works out some thirty things when it is made, and a search
    that opens a position has every object of every grid made to read these
    few. `measured` makes the GridObject, for a transform to work on.
    """

    def __init__(self, rows, columns, grid, background: int):
        """`rows` and `columns` of its cells, column by column - the order a
        GridObject keeps them in."""
        self.coords = tuple(zip(rows.tolist(), columns.tolist()))
        self.size = len(self.coords)
        self.min_i, self.max_i = int(rows.min()), int(rows.max())
        self.min_j, self.max_j = int(columns[0]), int(columns[-1])
        self.height = self.max_i - self.min_i + 1
        self.width = self.max_j - self.min_j + 1
        colours = np.bincount(grid[rows, columns])
        self.colours = tuple(np.flatnonzero(colours).tolist())
        #: The colour most of its cells have, the lowest on a tie.
        self.main_colour = int(colours.argmax())
        self._box = grid[self.min_i:self.max_i + 1, self.min_j:self.max_j + 1]
        self._background = background
        self.grid_shape = grid.shape

    @cached_property
    def shape(self) -> tuple:
        return tuple((i - self.min_i, j - self.min_j) for i, j in self.coords)

    @cached_property
    def holes(self) -> int:
        """How many patches of background inside the box do not touch its
        edge, joined by side only - GridObject's inner_holes."""
        empty = self._box == self._background
        if not empty[1:-1, 1:-1].any():
            return 0
        patches, count = ndimage.label(empty)
        return count - len(set(_edge(patches).tolist()) - {0})

    def measured(self, label: str, grid, background: int) -> GridObject:
        return GridObject("complex", self.coords, self.colours, label, grid.shape, background, grid)


class Region(Piece):
    """A patch of background. Its holes are what stands inside it: groups of
    other cells, joined by corner too, that do not reach the edge of its
    box."""

    @cached_property
    def holes(self) -> int:
        other = np.ones(self._box.shape, dtype=int)
        other[tuple(zip(*self.shape))] = 0
        patches, count = ndimage.label(other, structure=_EVERY_WAY)
        return count - len(set(_edge(patches).tolist()) - {0})


def _edge(cells) -> np.ndarray:
    return np.concatenate([cells[0], cells[-1], cells[:, 0], cells[:, -1]])


Picker = Callable[[Sequence[Piece]], Tuple[int, ...]]


def pieces_of(grid, background: int, level: Union[int, str]) -> List[Piece]:
    """The objects of `grid`, ordered by first cell so that two cuts that
    agree list the same objects alike. The cells are those GridSummary finds
    at the same level; at one of REGION_LEVELS they are Regions. Empty when
    there are more than MAX_OBJECTS.
    """
    grid = np.asarray(grid)
    if level == 0:
        labels, count = np.ones(grid.shape, dtype=int), 1
    elif level == 1:
        labels, count = ndimage.label(grid != background, structure=_EVERY_WAY)
    elif level == 2:
        labels, count = np.zeros(grid.shape, dtype=int), 0
        for colour in np.unique(grid).tolist():
            if colour != background:
                own, more = ndimage.label(grid == colour, structure=_EVERY_WAY)
                labels[own > 0] = own[own > 0] + count
                count += more
    elif level == 3:
        labels, count = np.zeros(grid.shape, dtype=int), 0
        for colour in np.unique(grid).tolist():
            if colour != background:
                count += 1
                labels[grid == colour] = count
    elif level in REGION_LEVELS:
        labels, count = ndimage.label(grid == background)
        if level != "regions":
            at_edge = np.zeros(count + 1, dtype=bool)
            at_edge[_edge(labels)] = True
            kept = at_edge if level == "open" else ~at_edge
            kept[0] = False
            count = int(kept.sum())
            labels = np.where(kept, np.cumsum(kept), 0)[labels]
    else:
        raise ValueError(f"objects are cut at levels {LEVELS} and ground at {REGION_LEVELS}, not {level}")
    if not 0 < count <= MAX_OBJECTS:
        return []
    columns, rows = np.nonzero(labels.T)
    owners = labels[rows, columns]
    order = np.argsort(owners, kind="stable")
    ends = np.cumsum(np.bincount(owners, minlength=count + 1)[1:])[:-1]
    kind = Region if level in REGION_LEVELS else Piece
    pieces = [kind(own_rows, own_columns, grid, background)
              for own_rows, own_columns in zip(np.split(rows[order], ends), np.split(columns[order], ends))]
    return sorted(pieces, key=lambda piece: min(piece.coords))


def _where(holds) -> Picker:
    return lambda objects: tuple(i for i, obj in enumerate(objects) if holds(obj))


def _extreme(key, best) -> Picker:
    """Those with the best value - none when every object has the same one,
    since then the word tells nothing apart."""
    def pick(objects):
        values = [key(obj) for obj in objects]
        if len(set(values)) < 2:
            return ()
        chosen = best(values)
        return tuple(i for i, value in enumerate(values) if value == chosen)
    return pick


def _odd(key) -> Picker:
    """The one object whose value nobody shares, when there is exactly one."""
    def pick(objects):
        values = [key(obj) for obj in objects]
        counts = Counter(values)
        alone = [i for i, value in enumerate(values) if counts[value] == 1]
        return tuple(alone) if len(alone) == 1 and len(counts) > 1 else ()
    return pick


def _usual(key) -> Picker:
    """Those with the most common value, when one value is."""
    def pick(objects):
        values = [key(obj) for obj in objects]
        ranked = Counter(values).most_common(2)
        if len(ranked) < 2 or ranked[0][1] == ranked[1][1]:
            return ()
        return tuple(i for i, value in enumerate(values) if value == ranked[0][0])
    return pick


def _not_extreme(key, best) -> Picker:
    """Every object except those with the extreme value, when the values differ."""
    extreme = _extreme(key, best)

    def pick(objects):
        skip = set(extreme(objects))
        if not skip:
            return ()
        return tuple(i for i in range(len(objects)) if i not in skip)
    return pick


def _rarest(key) -> Picker:
    """Objects sharing the least common value, when counts differ."""
    def pick(objects):
        values = [key(obj) for obj in objects]
        counts = Counter(values)
        if len(counts) < 2:
            return ()
        least = min(counts.values())
        if least == max(counts.values()):
            return ()
        return tuple(i for i, value in enumerate(values) if counts[value] == least)
    return pick


def _touches_edge(obj: Piece) -> bool:
    rows, cols = obj.grid_shape
    return obj.min_i == 0 or obj.min_j == 0 or obj.max_i == rows - 1 or obj.max_j == cols - 1


#: name -> which of a grid's objects it means, as positions in the list. An
#: empty answer is an answer: the word does not apply to this grid.
SELECTORS: Dict[str, Picker] = {
    "all": lambda objects: tuple(range(len(objects))),
    "largest": _extreme(lambda obj: obj.size, max),
    "smallest": _extreme(lambda obj: obj.size, min),
    "not_largest": _not_extreme(lambda obj: obj.size, max),
    "not_smallest": _not_extreme(lambda obj: obj.size, min),
    "top": _extreme(lambda obj: obj.min_i, min),
    "bottom": _extreme(lambda obj: obj.max_i, max),
    "left": _extreme(lambda obj: obj.min_j, min),
    "right": _extreme(lambda obj: obj.max_j, max),
    "widest": _extreme(lambda obj: obj.width, max),
    "tallest": _extreme(lambda obj: obj.height, max),
    "odd_colour": _odd(lambda obj: obj.colours),
    "usual_colour": _usual(lambda obj: obj.colours),
    "rarest_colour": _rarest(lambda obj: obj.colours),
    "odd_shape": _odd(lambda obj: obj.shape),
    "usual_shape": _usual(lambda obj: obj.shape),
    "with_hole": _where(lambda obj: obj.holes > 0),
    "without_hole": _where(lambda obj: obj.holes == 0),
    "most_holes": _extreme(lambda obj: obj.holes, max),
    "fills_its_box": _where(lambda obj: obj.size == obj.height * obj.width),
    "not_its_box": _where(lambda obj: obj.size < obj.height * obj.width),
    "touching_edge": _where(_touches_edge),
    "not_touching_edge": _where(lambda obj: not _touches_edge(obj)),
    "single_colour": _where(lambda obj: len(obj.colours) == 1),
    "multi_colour": _where(lambda obj: len(obj.colours) > 1),
    "horizontal": _where(lambda obj: obj.height == 1 and obj.width > 1),
    "vertical": _where(lambda obj: obj.width == 1 and obj.height > 1),
    "single_cell": _where(lambda obj: obj.size == 1),
    "many_cells": _where(lambda obj: obj.size > 1),
    **{f"colour_{c}": _where(lambda obj, c=c: c in obj.colours) for c in range(10)},
    **{f"size_{n}": _where(lambda obj, n=n: obj.size == n) for n in range(2, 9)},
}

SELECTOR_NAMES = tuple(SELECTORS)
