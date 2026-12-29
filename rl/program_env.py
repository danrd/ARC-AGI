"""One program over all of a task's training pairs at once.

ARCGridWorld (rl/arc_env.py) holds one pair, and an action names an object
by its slot or a cell by its row and column. An agent there can close every
pair with a different sequence for each and have found no rule, so there is
nothing to carry to the test grid: over the recorded runs, closing all of a
task's training pairs left the test solved for under half of the tasks.

Here a position is every training grid together, and one action is applied
to all of them. Its arguments are words (symbolic/selectors.py), looked up
in each grid afresh, so a sequence that closes the pairs is a program and
`run` applies it to a grid nobody has seen. Object transforms and strokes
(rl/strokes.py - coordinates said relative to an object) are one vocabulary,
where ARCGridWorld makes a task choose one of the two.

What carries to the test is the program, not the policy that found it. So a
policy may look at the training answers while it looks for one, and the
observation shows them.

Two more kinds of step are there to be switched on, and without them the
env is what it was: `regions` lets the patches of background be named like
objects and filled (symbolic/selectors.py), `copies` puts a copy of one
object where another one says (rl/copies.py).

Only tasks whose grids keep their shape: no action here changes it.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple, Union
from weakref import WeakValueDictionary

import gymnasium
import numpy as np

from data.configs.env_configs import ALL_DIRECTIONS, COLORS_MAPPING, TWO_OBJECTS_ACTION_TYPES
from rl.action_structure import DIRECTION_STEPS, parse_name
from rl.arc_world import World
from rl.copies import COPY_NAMES, copied
from rl.search_hints import build_vocabulary, output_colours
from rl.strokes import Areas, paint, parse_stroke, stroke_names
from symbolic.cell_features import background as background_of
from symbolic.objects_analysis import GridObject
from symbolic.selectors import LEVELS, REGION_LEVELS, SELECTOR_NAMES, SELECTORS, Piece, pieces_of

#: A cell past the edge of a grid smaller than the largest, in an observation.
PAD = 10

#: A step on pairs of objects that would run its transform more often than
#: this in one grid names nothing. Refused rather than cut short: which
#: pairs came first would otherwise decide what the step does.
MAX_APPLICATIONS = 64


#: The transforms that turn an object over or round, as numpy does it.
TURNS = {"flipud": np.flipud, "fliplr": np.fliplr, "rotate90": lambda box: np.rot90(box, k=-1)}

#: One-cell object shift that clips cells crossing the grid edge (unlike shift_object_*, which refuses).
SHIFT_CLIP_STEPS = {"shift_clip_N": (-1, 0), "shift_clip_S": (1, 0), "shift_clip_E": (0, 1), "shift_clip_W": (0, -1)}
SHIFT_CLIP_NAMES = tuple(SHIFT_CLIP_STEPS)

#: Relational marker-transfer transforms (enabled alongside `copies=True`):
#: recolour each object in `first` to the main colour of its nearest or
#: shape-matching partner in `second`.
RELATIONAL_NAMES = ("recolor_by_nearest", "recolor_by_shape_match")


def turned(grid, obj, turn, background: int) -> Optional[np.ndarray]:
    """`grid` with the object turned inside its own box, None if it would
    not fit there (a quarter turn of a box that is not square).

    rl.arc_transformators.symmetry_transformation turns about the object's
    centre cell, and a side of even length has none: an object two cells
    high moves up a row when it is turned over, and at the top of the grid
    is not turned at all. That is what ARCGridWorld does and what its runs
    were recorded with, so it is left alone there.
    """
    rows, columns = slice(obj.min_i, obj.max_i + 1), slice(obj.min_j, obj.max_j + 1)
    own = np.zeros(grid.shape, dtype=bool)
    own[tuple(zip(*obj.coords))] = True
    mask, colours = turn(own[rows, columns]), turn(grid[rows, columns])
    if mask.shape != own[rows, columns].shape:
        return None
    after = grid.copy()
    after[own] = background
    after[rows, columns][mask] = colours[mask]
    return after


def _not_measured(*_):
    """In place of GridObject.reinit_obj, see ProgramEnv._transformed."""


class _Handed:
    """A scene's objects as one step may see them: a copy of each, measured
    when a transform takes it by number. A merge goes over all of them to
    keep clear of the rest, reading only their cells, and gets the pieces
    for those it has not taken."""

    def __init__(self, scene: "Scene", level: int):
        self.pieces = scene.pieces(level)
        self._scene, self._level = scene, level
        self.taken: Dict[int, GridObject] = {}

    def __getitem__(self, index: int) -> GridObject:
        if index not in self.taken:
            self.taken[index] = deepcopy(self._scene.object(self._level, index))
        return self.taken[index]

    def cells(self) -> Dict[Tuple[int, int], int]:
        return {cell: i for i, piece in enumerate(self.pieces) for cell in piece.coords}

    def __iter__(self):
        return (self.taken.get(i, piece) for i, piece in enumerate(self.pieces))


class _Cells:
    """cell -> the number of the object holding it, for a ray that asks what
    it met. The first object as they are now: one that has had its turn
    holds the cells of its ray too. (Handed a Cell2Obj, which cannot be
    indexed, the transform goes over every object at every cell instead,
    and comes to the same.)"""

    def __init__(self, objects: _Handed):
        self._objects = objects
        self._was = objects.cells()

    def __getitem__(self, cell) -> int:
        taken = self._objects.taken
        holders = [i for i, obj in taken.items() if cell in obj.coords]
        if self._was.get(cell, -1) not in (-1, *taken):
            holders.append(self._was[cell])
        if not holders:
            raise KeyError(cell)
        return min(holders)


#: How a grid is cut: a number of LEVELS or a word of REGION_LEVELS.
Level = Union[int, str]


#: The transforms that paint with the colours in their name and do nothing
#: else with them: what they paint, and where, turns only on which cells are
#: background. All but part_recolor paint with every colour named; its second
#: one says which cells to repaint.
PAINTERS = frozenset({
    "recolor", "part_recolor", "outer_contour", "dense_outer_contour",
    "color_inner_part", "color_inner_holes", "color_outer_holes",
    "emission", "emission_with_turn_left_collision", "emission_with_turn_right_collision",
    "emission_with_collision_stop", "emission_with_recolor_collision",
    "emission_with_contour_collision", "emission_with_object_recolor",
    "shortest_path", "background_shortest_path_left", "background_shortest_path_right",
    "contour_connection"})


class Pattern(NamedTuple):
    """A name of `PAINTERS` with its colours taken out: "red_recolor" and
    "blue_recolor" are one pattern with different paints."""
    parts: Tuple[str, ...]
    paints: Tuple[int, ...]

    def named(self, paints: Sequence[int]) -> str:
        words = [COLORS_MAPPING[paint] for paint in paints]
        return "".join(part + word for part, word in zip(self.parts, (*words, "")))


def pattern_of(name: str) -> Optional[Pattern]:
    """None for a name whose colours are not just paint, or that has none."""
    base, colours, _ = parse_name(name)
    if base not in PAINTERS or not colours:
        return None
    if base == "part_recolor":
        colours = colours[:1]
    parts, rest = [], name
    for colour in colours:
        before, _, rest = rest.partition(COLORS_MAPPING[colour])
        parts.append(before)
    return Pattern((*parts, rest), tuple(colours))


class Change(NamedTuple):
    """What a transform did to a grid, to be done again in other colours:
    cells by their place in the flat grid. `painted` holds the cells of each
    paint, None for a paint that ended up nowhere."""
    cells: np.ndarray
    values: np.ndarray
    painted: Tuple[Optional[np.ndarray], ...]

    def on(self, grid, paints: Sequence[int]) -> np.ndarray:
        after = grid.copy()
        flat = after.reshape(-1)
        flat[self.cells] = self.values
        for cells, colour in zip(self.painted, paints):
            if cells is not None:
                flat[cells] = colour
        return after


class Action(NamedTuple):
    """One step of a program. `second` matters only to a transform of two
    objects, and is None otherwise."""
    name: str
    level: Level
    first: str
    second: Optional[str] = None


class Scene:
    """One grid and what has been worked out about it, each thing once and
    only when asked for: most positions a search reaches are never opened."""

    def __init__(self, grid, background: int):
        self.grid = np.asarray(grid)
        self.background = background
        self._areas: Optional[Areas] = None
        self._pieces: Dict[Level, list] = {}
        self._objects: Dict[Tuple[int, int], GridObject] = {}
        self._picked: Dict[Tuple[Level, str], Tuple[int, ...]] = {}
        #: What transforms have done to this grid, see ProgramEnv._reused.
        self.changes: Dict[tuple, Optional[Change]] = {}
        self._absent: Optional[List[int]] = None
        self._bytes: Optional[bytes] = None
        self._coords_idx: Dict[Tuple[Level, int], Tuple[np.ndarray, np.ndarray]] = {}

    @property
    def grid_bytes(self) -> bytes:
        if self._bytes is None:
            self._bytes = self.grid.tobytes()
        return self._bytes

    def piece_idx(self, level: Level, index: int) -> Tuple[np.ndarray, np.ndarray]:
        """Cached `(rows, cols)` numpy index arrays for `pieces(level)[index].coords`."""
        key = (level, index)
        idx = self._coords_idx.get(key)
        if idx is None:
            arr = np.asarray(self.pieces(level)[index].coords, dtype=np.intp)
            idx = (arr[:, 0], arr[:, 1])
            self._coords_idx[key] = idx
        return idx

    @property
    def areas(self) -> Areas:
        if self._areas is None:
            self._areas = Areas(self.grid.shape, self.grid, self.background)
        return self._areas

    def pieces(self, level: Level) -> List[Piece]:
        if level not in self._pieces:
            self._pieces[level] = pieces_of(self.grid, self.background, level)
        return self._pieces[level]

    def object(self, level: int, index: int) -> GridObject:
        """The same object measured in full, for a transform."""
        key = (level, index)
        if key not in self._objects:
            self._objects[key] = self.pieces(level)[index].measured(
                f"complex_{index}", self.grid, self.background)
        return self._objects[key]

    def pick(self, level: Level, selector: str) -> Tuple[int, ...]:
        key = (level, selector)
        if key not in self._picked:
            self._picked[key] = SELECTORS[selector](self.pieces(level))
        return self._picked[key]


    @property
    def absent(self) -> List[int]:
        """The colours this grid has nowhere, the background aside."""
        if self._absent is None:
            here = {self.background, *np.unique(self.grid).tolist()}
            self._absent = [colour for colour in range(10) if colour not in here]
        return self._absent


#: Every training grid as it stands, in the task's order.
Position = Tuple[Scene, ...]


def position_key(position: Position):
    """What makes two positions the same: the grids. Objects are cut from
    the grid again at every step, so nothing else is carried along."""
    return tuple(scene.grid_bytes for scene in position)


class ProgramEnv(gymnasium.Env):
    """A task's training pairs as one environment.

    pairs: (input, output) of every training pair.
    test_inputs: the test grids, for the colours a step may repaint. Never
        their answers.
    names: the transforms and strokes to choose from; the whole vocabulary
        in the colours of the training outputs if not given.
    max_steps: the longest program.
    regions: patches of background can be named, at REGION_LEVELS, and
        recoloured. That and nothing else: they are ground, with nothing in
        them to move or to draw a stroke from, and recolouring keeps to
        their cells and so to what bounds them.
    copies: COPY_NAMES are part of the vocabulary. With `names` given it is
        `names` that decides.
    reuse: remember what a transform did to a grid. The same transform of the
        same objects is then not run again, whatever words chose them and
        whatever colours it paints with. The steps there are, their order and
        the grids they lead to are the same with it and without; it only
        costs less, and takes memory for each position until `forget`.

    The action is MultiDiscrete - (name, level, first selector, second
    selector) - so a policy can choose the parts from separate heads.
    `encode` and `decode` go between that and an Action.

    There is no submit: whether the program is done is a question about the
    training pairs, and those are in hand.

    The functional half (`start`, `apply`, `closeness`, `choices`, `run`)
    touches no state of the env and is what a search uses; `reset` and
    `step` are gymnasium's, over the same functions.
    """

    metadata = {"render_modes": []}

    #: What a step costs, so that of two programs the shorter is better.
    step_cost = 0.01
    #: Paid once, when every pair is closed.
    solve_reward = 1.0

    def __init__(self, pairs, test_inputs: Sequence = (), names: Optional[Sequence[str]] = None,
                 max_steps: int = 6, regions: bool = False, copies: bool = False,
                 reuse: bool = False):
        self.inputs = [np.asarray(inp) for inp, _ in pairs]
        self.targets = [np.asarray(out) for _, out in pairs]
        if not self.inputs:
            raise ValueError("a program is looked for over training pairs, and there are none")
        for inp, out in zip(self.inputs, self.targets):
            if inp.shape != out.shape:
                raise ValueError(f"no action changes a grid's shape, and a pair goes from {inp.shape} to {out.shape}")
        self.names = list(names) if names is not None else \
            self.vocabulary(test_inputs) + (list(COPY_NAMES) + list(RELATIONAL_NAMES) if copies else [])
        self._index = {name: i for i, name in enumerate(self.names)}
        self.max_steps = max_steps
        self._strokes = {name: parse_stroke(name) for name in self.names}
        self._copies = set(COPY_NAMES).intersection(self.names)
        self._relational = set(RELATIONAL_NAMES).intersection(self.names)
        self._two = {name: name in self._copies or name in self._relational or self._strokes[name] is None
                     and parse_name(name)[0] in TWO_OBJECTS_ACTION_TYPES for name in self.names}
        self.levels: Tuple[Level, ...] = LEVELS + REGION_LEVELS if regions else LEVELS
        #: The names that work on a patch of background, and what they paint.
        self._fills = {name: colours[0] for name in self.names if regions
                       for base, colours, _ in [parse_name(name)] if base == "recolor" and colours}
        #: Which of the three lists of `wordings` can follow each name.
        self.follows = np.array([1 if self._two[name] else 2 if name in self._fills else 0
                                 for name in self.names], dtype=int)
        self.reuse = reuse
        self._scenes: "WeakValueDictionary[tuple, Scene]" = WeakValueDictionary()
        self._patterns = {name: pattern_of(name) for name in self.names} if reuse else {}
        self._worlds: Dict[int, World] = {}
        self._distance = [max(int((i != o).sum()), 1) for i, o in zip(self.inputs, self.targets)]

        self.action_space = gymnasium.spaces.MultiDiscrete(
            [len(self.names), len(self.levels), len(SELECTOR_NAMES), len(SELECTOR_NAMES)])
        rows = max(grid.shape[0] for grid in self.inputs)
        columns = max(grid.shape[1] for grid in self.inputs)
        stack = gymnasium.spaces.Box(0, PAD, (len(self.inputs), rows, columns), np.uint8)
        self.observation_space = gymnasium.spaces.Dict(
            {"grid": stack, "input": stack, "target": stack})
        self.position = self.start()
        self.program: List[Action] = []
        self.turns = 0

    def vocabulary(self, test_inputs=()) -> List[str]:
        """Every transform and stroke, painting in the colours the training
        outputs hold and repainting those any input does."""
        colours = output_colours(*self.targets)
        sources = output_colours(*self.inputs, *test_inputs)
        transforms = build_vocabulary(colours, ALL_DIRECTIONS, sources=sources)
        return ([name for name in transforms.values() if name != "submit"]
                + ["erase", *SHIFT_CLIP_NAMES] + stroke_names(colours))

    def takes_two(self, name: str) -> bool:
        return self._two[name]

    # -- what a search uses

    def start(self) -> Position:
        return tuple(Scene(grid, background_of(grid)) for grid in self.inputs)

    def forget(self, position: Position):
        """Drops what `reuse` remembers of a position no step will be taken
        from again. It would be worked out anew if one were."""
        for scene in position:
            scene.changes.clear()

    def closeness(self, position: Position) -> List[float]:
        """Per pair, the share of the way from the input to the output: 1
        when equal, 0 at the input, below 0 further away than it."""
        return [1.0 - int((scene.grid != target).sum()) / distance
                for scene, target, distance in zip(position, self.targets, self._distance)]

    def solved(self, position: Position) -> bool:
        return all(np.array_equal(scene.grid, target)
                   for scene, target in zip(position, self.targets))

    def apply(self, position: Position, action: Action) -> Optional[Position]:
        """The position after this step, None if its words mean nothing in
        some grid. A step has to say something about every example: one that
        applies to two of three is not the rule of the task."""
        after = []
        for scene in position:
            grid = self.apply_to(scene, action)
            if grid is None:
                return None
            # The background is the input's throughout: painting most of a
            # grid does not make the paint its background.
            after.append(Scene(grid, scene.background))
        return tuple(after)

    def shared(self, position: Position) -> Position:
        """The same position; with `reuse`, made of the scenes of positions
        passed here before and still kept, where the grids are equal. Their
        objects are then cut and their selectors read once. For a search that
        keeps its positions: looking costs more than it saves for one that
        drops most of them unopened."""
        if not self.reuse:
            return position
        return tuple(self._scenes.setdefault((scene.background, scene.grid.shape, scene.grid.dtype.char,
                                              scene.grid_bytes), scene) for scene in position)

    def apply_to(self, scene: Scene, action: Action) -> Optional[np.ndarray]:
        """One step on one grid, None if the action names nothing there."""
        if action.level in REGION_LEVELS:
            return self._filled(scene, action)
        first = scene.pick(action.level, action.first)
        if not first:
            return None
        stroke = self._strokes[action.name]
        if stroke is not None:
            pieces = scene.pieces(action.level)
            masks = scene.areas.of(stroke.shape, action.level, first, pieces)
            return paint(scene.grid, stroke, [pieces[i] for i in first], masks, scene.background)
        if action.name == "erase":
            after = scene.grid.copy()
            for i in first:
                after[scene.piece_idx(action.level, i)] = scene.background
            return after
        if action.name in SHIFT_CLIP_STEPS:
            dr, dc = SHIFT_CLIP_STEPS[action.name]
            h, w = scene.grid.shape
            after = scene.grid.copy()
            idxs = [scene.piece_idx(action.level, i) for i in first]
            for rows, cols in idxs:
                after[rows, cols] = scene.background
            for rows, cols in idxs:
                nr, nc = rows + dr, cols + dc
                valid = (nr >= 0) & (nr < h) & (nc >= 0) & (nc < w)
                if valid.any():
                    after[nr[valid], nc[valid]] = scene.grid[rows[valid], cols[valid]]
            return after
        if action.name in self._relational:
            return self._apply_relational(scene, action, first)
        if self.reuse and action.name not in self._copies:
            return self._reused(scene, action, first)
        slots = self._slots(scene, action, first)
        if slots is None:
            return None
        if action.name in self._copies:
            pieces = scene.pieces(action.level)
            return copied(scene.grid, action.name, [(pieces[i], pieces[j]) for i, j in slots])
        return self._transformed(scene, action.name, action.level, slots)

    def _apply_relational(self, scene: Scene, action: Action, first: Tuple[int, ...]) -> Optional[np.ndarray]:
        """Recolour each object in `first` using the colour of a related partner in `second`."""
        second = scene.pick(action.level, action.second)
        if not second:
            return None
        pieces = scene.pieces(action.level)
        after = scene.grid.copy()
        changed = False
        if action.name == "recolor_by_nearest":
            for i in first:
                src = pieces[i]
                si = 0.5 * (src.min_i + src.max_i)
                sj = 0.5 * (src.min_j + src.max_j)
                best_d, best_col, tied = float("inf"), None, False
                for j in second:
                    if j == i:
                        continue
                    dst = pieces[j]
                    di = 0.5 * (dst.min_i + dst.max_i) - si
                    dj = 0.5 * (dst.min_j + dst.max_j) - sj
                    d = di * di + dj * dj
                    if d < best_d - 1e-9:
                        best_d, best_col, tied = d, dst.main_colour, False
                    elif abs(d - best_d) <= 1e-9 and dst.main_colour != best_col:
                        tied = True
                if best_col is not None and not tied:
                    after[scene.piece_idx(action.level, i)] = best_col
                    changed = True
        elif action.name == "recolor_by_shape_match":
            by_shape: Dict[tuple, set] = {}
            for j in second:
                by_shape.setdefault(pieces[j].shape, set()).add((j, pieces[j].main_colour))
            for i in first:
                src = pieces[i]
                partners = {col for j, col in by_shape.get(src.shape, ()) if j != i}
                if len(partners) == 1:
                    after[scene.piece_idx(action.level, i)] = next(iter(partners))
                    changed = True
        return after if changed else None

    def _slots(self, scene, action, first) -> Optional[List[Tuple[int, int]]]:
        """The objects of each run of a transform, by number; None if there
        is nothing to run it on or too much."""
        if self._two[action.name]:
            slots = [(i, j) for i in first for j in scene.pick(action.level, action.second) if i != j]
            if not slots or len(slots) > MAX_APPLICATIONS:
                return None
            return slots
        slots = [(i, i) for i in first]
        if len(slots) > 1:
            action_type, _, direction = parse_name(action.name)
            if action_type in ("directed_gravity", "shift_object") and direction in DIRECTION_STEPS:
                # Front-most object moves first along `(dx, dy)` so objects moving together do not jam
                # behind each other's pre-move positions.
                pieces = scene.pieces(action.level)
                dx, dy = DIRECTION_STEPS[direction]
                slots.sort(key=lambda pair: -(
                    dx * (pieces[pair[0]].max_i if dx > 0 else pieces[pair[0]].min_i)
                    + dy * (pieces[pair[0]].max_j if dy > 0 else pieces[pair[0]].min_j)
                ))
        return slots

    def _reused(self, scene, action, first) -> Optional[np.ndarray]:
        """`_transformed`, run only for what this grid has not seen done.

        A pattern is run once, in colours the grid does not have, so that
        what it painted can be told from the rest and painted over in any
        others. Background is a colour apart: a second object may read what
        the first one painted, and asks of a cell only whether it is
        background. So that paint is left as it is, and a pattern painting
        with it is another pattern.
        """
        pattern = self._patterns[action.name]
        chosen = first, scene.pick(action.level, action.second) if self._two[action.name] else None
        if pattern is None:
            what, paints = action.name, ()
        else:
            paints = pattern.paints
            what = pattern.parts, tuple(paint == scene.background for paint in paints)
            if len(scene.absent) < len(paints):
                what, paints = action.name, ()
        key = (what, action.level, *chosen)
        if key not in scene.changes:
            slots = self._slots(scene, action, first)
            marks = [paint if paint == scene.background else mark for paint, mark in zip(paints, scene.absent)]
            after = None if slots is None else self._transformed(
                scene, pattern.named(marks) if paints else action.name, action.level, slots)
            scene.changes[key] = None if after is None else self._change(scene, after, marks)
        change = scene.changes[key]
        return None if change is None else change.on(scene.grid, paints)

    @staticmethod
    def _change(scene, after, marks) -> Change:
        flat = after.reshape(-1)
        rest = flat != scene.grid.reshape(-1)
        painted = []
        for mark in marks:
            cells = np.flatnonzero(flat == mark) if mark != scene.background else ()
            painted.append(cells if len(cells) else None)
            if len(cells):
                rest[cells] = False
        cells = np.flatnonzero(rest)
        return Change(cells, flat[cells], tuple(painted))

    def _filled(self, scene, action) -> Optional[np.ndarray]:
        picked = scene.pick(action.level, action.first) if action.name in self._fills else ()
        if not picked:
            return None
        grid = scene.grid.copy()
        colour = self._fills[action.name]
        for i in picked:
            grid[scene.piece_idx(action.level, i)] = colour
        return grid

    def _transformed(self, scene, name: str, level: int, slots) -> np.ndarray:
        """The transform run over the objects one after another, each run on
        the grid the last one left. World changes the objects it is handed,
        so it is handed copies (_Handed)."""
        world = self._worlds.get(scene.background)
        if world is None:
            world = self._worlds[scene.background] = World(
                objects=[], actions_dict=dict(enumerate(self.names)), font_color=scene.background)
        add, transform = world.parse_action([self._index[name]]) if name in self._index else world.parse_name(name)
        # A transform ends by measuring its object anew, for an env that
        # goes on with that object. Here the grid is cut again after the
        # step, so nothing reads it when the object has had its only turn.
        only_turn = len(slots) == 1 or all(i == j for i, j in slots)
        objects = _Handed(scene, level)
        cells = None
        if "object_recolor" in name:
            # The ray recolours what it meets, which may be next in line.
            only_turn = len(slots) == 1
            cells = _Cells(objects)
        for i in {i for pair in slots for i in pair}:
            if only_turn:
                objects[i].reinit_obj = _not_measured
        grid = scene.grid
        for i, j in slots:
            in_place = turned(grid, objects[i], TURNS[transform], scene.background) if transform in TURNS else None
            grid = world.step(add, transform, objects[i], objects[j], grid, objects, cells) \
                if in_place is None else in_place
        return grid

    def meanings(self, position: Position, level: Level) -> Dict[tuple, List[str]]:
        """The different things a selector can mean here - the cells of the
        objects it picks, in every grid - each with every word for it."""
        # Grouped by the objects' places first: within one cut those stand for
        # the cells, and cost far less to compare.
        by_place: Dict[tuple, List[str]] = {}
        for selector in SELECTOR_NAMES:
            picked = []
            for scene in position:
                chosen = scene.pick(level, selector)
                if not chosen:
                    break
                picked.append(chosen)
            else:
                by_place.setdefault(tuple(picked), []).append(selector)
        return {tuple(tuple(scene.pieces(level)[i].coords for i in chosen)
                      for scene, chosen in zip(position, picked)): words
                for picked, words in by_place.items()}

    def wordings(self, position: Position) -> Tuple[List[tuple], List[tuple], List[tuple]]:
        """What can follow a name here: (level, selector) for a step on one
        object at a time, (level, selector, selector) for one on two, and
        for one that fills regions those of the first list with the regions
        after them. `follows` says which list is a name's. Each
        meaning once - in most grids many words name the same objects, and
        trying every word would be the same step over again. `synonyms`
        gives the words that were left out."""
        # Cells are long tuples, hashed from the start every time they are
        # looked up. Here each different one is looked up once and is a number
        # from then on.
        numbers: Dict[tuple, int] = {}
        ones: Dict[int, Tuple[int, str]] = {}
        twos: Dict[Tuple[int, int], Tuple[int, str, str]] = {}
        for level in LEVELS:
            named = []
            for cells, words in self.meanings(position, level).items():
                number = numbers.setdefault(cells, len(numbers))
                ones.setdefault(number, (level, words[0]))
                # Per grid, the cells of the object if it is a single one.
                alone = [numbers.setdefault(objects, len(numbers)) if len(objects) == 1 else None
                         for objects in cells]
                named.append((number, words[0], alone))
            for number, word, alone in named:
                for other, more, others in named:
                    # One object against itself is no pair, in any grid.
                    if any(a is not None and a == b for a, b in zip(alone, others)):
                        continue
                    twos.setdefault((number, other), (level, word, more))
        fills = dict(ones)
        for level in self.levels[len(LEVELS):]:
            for cells, words in self.meanings(position, level).items():
                fills.setdefault(numbers.setdefault(cells, len(numbers)), (level, words[0]))
        return list(ones.values()), list(twos.values()), list(fills.values())

    def choices(self, position: Position) -> Iterator[Action]:
        """Every different step that means something in all the grids."""
        wordings = self.wordings(position)
        for name, kind in zip(self.names, self.follows):
            for words in wordings[kind]:
                yield Action(name, *words)

    def synonyms(self, position: Position, action: Action) -> List[Action]:
        """Every way of saying this step that means the same here, the
        action itself among them. They part ways on the test grid, so a
        program found is as many answers as its words leave open."""
        same = []
        wanted = self.meanings(position, action.level)
        first = next(cells for cells, words in wanted.items() if action.first in words)
        second = next((cells for cells, words in wanted.items() if action.second in words), None)
        for level in self.levels if action.name in self._fills else LEVELS:
            meanings = self.meanings(position, level)
            for word in meanings.get(first, ()):
                same += [Action(action.name, level, word, other)
                         for other in ((None,) if action.second is None else meanings.get(second, ()))]
        return same

    def run(self, program: Sequence[Action], grid) -> Optional[np.ndarray]:
        """What the program makes of any grid, None if one of its steps
        means nothing there."""
        scene = Scene(grid, background_of(np.asarray(grid)))
        for action in program:
            after = self.apply_to(scene, action)
            if after is None:
                return None
            scene = Scene(after, scene.background)
        return scene.grid

    # -- gymnasium

    def encode(self, action: Action) -> np.ndarray:
        second = action.second if action.second is not None else SELECTOR_NAMES[0]
        return np.array([self._index[action.name], self.levels.index(action.level),
                         SELECTOR_NAMES.index(action.first), SELECTOR_NAMES.index(second)])

    def decode(self, action) -> Action:
        name, level, first, second = (int(part) for part in action)
        name = self.names[name]
        return Action(name, self.levels[level], SELECTOR_NAMES[first],
                      SELECTOR_NAMES[second] if self._two[name] else None)

    def _stack(self, grids) -> np.ndarray:
        stack = np.full(self.observation_space["grid"].shape, PAD, dtype=np.uint8)
        for row, grid in zip(stack, grids):
            row[:grid.shape[0], :grid.shape[1]] = grid
        return stack

    def observation(self, position: Position) -> Dict[str, np.ndarray]:
        return {"grid": self._stack([scene.grid for scene in position]),
                "input": self._stack(self.inputs), "target": self._stack(self.targets)}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.position = self.start()
        self.program = []
        self.turns = 0
        return self.observation(self.position), {}

    def step(self, action):
        """The reward is the change in mean closeness, less step_cost, plus
        solve_reward at the end. An action that names nothing leaves the
        grids alone and stays out of `program`, but takes its turn."""
        action = self.decode(action)
        before = float(np.mean(self.closeness(self.position)))
        after = self.apply(self.position, action)
        if after is not None:
            self.position = after
            self.program.append(action)
        self.turns += 1
        solved = self.solved(self.position)
        reward = float(np.mean(self.closeness(self.position))) - before - self.step_cost
        if solved:
            reward += self.solve_reward
        return (self.observation(self.position), reward, solved, self.turns >= self.max_steps,
                {"program": list(self.program), "applied": after is not None})
