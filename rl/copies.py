"""A copy of one object put where another one says.

`copy` and `paste` are declared among the transforms (data/configs/env_configs.py) and do nothing: a clipboard
carried from step to step would have to be part of a position, and of what tells two positions apart. Here the two
are one step on a pair of objects. The second object is copied, the first says where the copy goes, and both stay
where they are - every other transform of a pair moves, erases or repaints one of them.

The ways of saying where, all between the boxes of the two except the last:

    copy_to_centre      the middles of both boxes fall together
    copy_beside_N ...   the copy's box touches the other's on that side, in line with its middle; for NW, NE, SW
                        and SE it touches the corner
    copy_over           the copy lies over the other object with every cell of it under a cell of the same colour -
                        a figure put onto its marker

Fixed for all of them:

- A copy is whole or not at all: one that would cross the edge of the grid is not made.
- Nothing is rounded. Middles half a cell apart do not fall together, and copy_over needs exactly one way to lie:
  otherwise the place is not said, and there is no copy.
- A copy paints its own cells, over whatever is there, and none of the rest of its box.
- Where to and which cells are both read off the grid as it was before the step, so one copy does not change the
  next. Only where two copies overlap does the later one show.
"""
from __future__ import annotations

from typing import Iterable, Optional, Tuple

from rl.action_structure import DIRECTION_STEPS
from rl.arc_transformators import all_on_grid

_BESIDE = "copy_beside_"

COPY_NAMES = ("copy_to_centre", *(_BESIDE + side for side in DIRECTION_STEPS), "copy_over")


def _along(first: Tuple[int, int], second: Tuple[int, int], step: int) -> Optional[int]:
    """How far to move the span `second` along one axis: next to `first` on the side of `step`, or onto its middle
    if that is 0. None if the middles are half a cell apart."""
    if step < 0:
        return first[0] - 1 - second[1]
    if step > 0:
        return first[1] + 1 - second[0]
    twice = sum(first) - sum(second)
    return None if twice % 2 else twice // 2


def _over(grid, target, source) -> Optional[Tuple[int, int]]:
    if source.size < target.size:
        return None
    colours = {cell: grid[cell] for cell in source.coords}
    (row, column), found = target.coords[0], None
    for (i, j), colour in colours.items():
        if colour != grid[row, column]:
            continue
        down, across = row - i, column - j
        if all(colours.get((x - down, y - across)) == grid[x, y] for x, y in target.coords):
            if found is not None:
                return None
            found = down, across
    return found


def shift_to(name: str, grid, target, source) -> Optional[Tuple[int, int]]:
    """How far down and across the copy of `source` lies from it, None if `name` does not say."""
    if name == "copy_over":
        return _over(grid, target, source)
    down, across = DIRECTION_STEPS[name.removeprefix(_BESIDE)] if name.startswith(_BESIDE) else (0, 0)
    shift = (_along((target.min_i, target.max_i), (source.min_i, source.max_i), down),
             _along((target.min_j, target.max_j), (source.min_j, source.max_j), across))
    return None if None in shift else shift


def copied(grid, name: str, pairs: Iterable[tuple]):
    """`grid` with a copy made for each (target, source), None if there is no place for any. The objects need only
    what a Piece and a GridObject both have: cells and a box."""
    after = None
    for target, source in pairs:
        shift = shift_to(name, grid, target, source)
        if shift is None:
            continue
        cells = [(i + shift[0], j + shift[1]) for i, j in source.coords]
        if not all_on_grid(cells, grid.shape):
            continue
        after = grid.copy() if after is None else after
        after[tuple(zip(*cells))] = grid[tuple(zip(*source.coords))]
    return after
