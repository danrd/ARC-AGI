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
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from symbolic.objects_analysis import GridObject
from symbolic.patterns import find_connected_components_excluding_colors, find_connected_components_with_color

#: How a grid is cut into objects: 0 does not cut it, the grid is one object;
#: 1 joins touching cells of any colour, 2 only cells of one colour. The last
#: two are what summaries.GridSummary finds under the same numbers. 0 is
#: there for the grids with no background to stand out from - a step that
#: turns the whole grid over or swaps two of its colours has no other object
#: to name.
LEVELS = (0, 1, 2)

#: A grid cut into more pieces than this is texture rather than objects, and
#: naming one of them takes longer than it is worth.
MAX_OBJECTS = 40

Picker = Callable[[Sequence[GridObject]], Tuple[int, ...]]


def objects_of(grid, background: int, level: int) -> List[GridObject]:
    """The objects of `grid`, without the relations between them.

    What GridSummary finds at the same level, ordered by first cell so that
    two cuts that agree list the same objects alike. GridSummary also
    relates every pair, which no selector asks about and which costs far
    more than the cutting - too much for a search that cuts a grid at every
    position it opens. Empty when there are more than MAX_OBJECTS.
    """
    grid = np.asarray(grid)
    if level == 0:
        parts = [list(np.ndindex(grid.shape))]
    elif level == 1:
        parts = find_connected_components_excluding_colors(grid, font_color=background)
    elif level == 2:
        parts = [part for colour in np.unique(grid) if colour != background
                 for part in find_connected_components_with_color(grid, target_color=colour)]
    else:
        raise ValueError(f"objects are cut at levels {LEVELS}, not {level}")
    if len(parts) > MAX_OBJECTS:
        return []
    parts = sorted(parts, key=min)
    return [GridObject("complex", cells, sorted({int(grid[cell]) for cell in cells}),
                       f"complex_{i}", grid.shape, background, grid)
            for i, cells in enumerate(parts)]


def main_colour(obj: GridObject, grid) -> int:
    """The colour most of the object's cells have, the lowest on a tie."""
    return int(np.bincount([int(grid[cell]) for cell in obj.coords]).argmax())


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


def _height(obj):
    return obj.max_i - obj.min_i + 1


def _width(obj):
    return obj.max_j - obj.min_j + 1


def _shape(obj):
    return tuple(sorted((i - obj.min_i, j - obj.min_j) for i, j in obj.coords))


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


def _touches_edge(obj: GridObject) -> bool:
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
    "widest": _extreme(_width, max),
    "tallest": _extreme(_height, max),
    "odd_colour": _odd(lambda obj: obj.color_numbers),
    "usual_colour": _usual(lambda obj: obj.color_numbers),
    "rarest_colour": _rarest(lambda obj: obj.color_numbers),
    "odd_shape": _odd(_shape),
    "usual_shape": _usual(_shape),
    "with_hole": _where(lambda obj: len(obj.inner_holes) > 0),
    "without_hole": _where(lambda obj: len(obj.inner_holes) == 0),
    "most_holes": _extreme(lambda obj: len(obj.inner_holes), max),
    "fills_its_box": _where(lambda obj: obj.size == _height(obj) * _width(obj)),
    "not_its_box": _where(lambda obj: obj.size < _height(obj) * _width(obj)),
    "touching_edge": _where(_touches_edge),
    "not_touching_edge": _where(lambda obj: not _touches_edge(obj)),
    "single_colour": _where(lambda obj: len(obj.color_numbers) == 1),
    "multi_colour": _where(lambda obj: len(obj.color_numbers) > 1),
    "horizontal": _where(lambda obj: _height(obj) == 1 and _width(obj) > 1),
    "vertical": _where(lambda obj: _width(obj) == 1 and _height(obj) > 1),
    "single_cell": _where(lambda obj: obj.size == 1),
    "many_cells": _where(lambda obj: obj.size > 1),
    **{f"colour_{c}": _where(lambda obj, c=c: c in obj.color_numbers) for c in range(10)},
    **{f"size_{n}": _where(lambda obj, n=n: obj.size == n) for n in range(2, 9)},
}

SELECTOR_NAMES = tuple(SELECTORS)
