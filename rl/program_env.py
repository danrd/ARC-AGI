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

Only tasks whose grids keep their shape: no action here changes it.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple

import gymnasium
import numpy as np

from data.configs.env_configs import ALL_DIRECTIONS, TWO_OBJECTS_ACTION_TYPES
from rl.action_structure import parse_name
from rl.arc_world import World
from rl.search_hints import build_vocabulary, output_colours
from rl.strokes import Areas, paint, parse_stroke, stroke_names
from symbolic.cell_features import background as background_of
from symbolic.objects_analysis import GridObject
from symbolic.selectors import LEVELS, SELECTOR_NAMES, SELECTORS, Piece, pieces_of

#: A cell past the edge of a grid smaller than the largest, in an observation.
PAD = 10

#: A step on pairs of objects that would run its transform more often than
#: this in one grid names nothing. Refused rather than cut short: which
#: pairs came first would otherwise decide what the step does.
MAX_APPLICATIONS = 64


#: The transforms that turn an object over or round, as numpy does it.
TURNS = {"flipud": np.flipud, "fliplr": np.fliplr, "rotate90": lambda box: np.rot90(box, k=-1)}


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


class Action(NamedTuple):
    """One step of a program. `second` matters only to a transform of two
    objects, and is None otherwise."""
    name: str
    level: int
    first: str
    second: Optional[str] = None


class Scene:
    """One grid and what has been worked out about it, each thing once and
    only when asked for: most positions a search reaches are never opened."""

    def __init__(self, grid, background: int):
        self.grid = np.asarray(grid)
        self.background = background
        self.areas = Areas(self.grid.shape)
        self._pieces: Dict[int, list] = {}
        self._objects: Dict[Tuple[int, int], GridObject] = {}
        self._picked: Dict[Tuple[int, str], Tuple[int, ...]] = {}

    def pieces(self, level: int) -> List[Piece]:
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

    def pick(self, level: int, selector: str) -> Tuple[int, ...]:
        key = (level, selector)
        if key not in self._picked:
            self._picked[key] = SELECTORS[selector](self.pieces(level))
        return self._picked[key]


#: Every training grid as it stands, in the task's order.
Position = Tuple[Scene, ...]


def position_key(position: Position):
    """What makes two positions the same: the grids. Objects are cut from
    the grid again at every step, so nothing else is carried along."""
    return tuple(scene.grid.tobytes() for scene in position)


class ProgramEnv(gymnasium.Env):
    """A task's training pairs as one environment.

    pairs: (input, output) of every training pair.
    test_inputs: the test grids, for the colours a step may repaint. Never
        their answers.
    names: the transforms and strokes to choose from; the whole vocabulary
        in the colours of the training outputs if not given.
    max_steps: the longest program.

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
                 max_steps: int = 6):
        self.inputs = [np.asarray(inp) for inp, _ in pairs]
        self.targets = [np.asarray(out) for _, out in pairs]
        if not self.inputs:
            raise ValueError("a program is looked for over training pairs, and there are none")
        for inp, out in zip(self.inputs, self.targets):
            if inp.shape != out.shape:
                raise ValueError(f"no action changes a grid's shape, and a pair goes from {inp.shape} to {out.shape}")
        self.names = list(names) if names is not None else self.vocabulary(test_inputs)
        self._index = {name: i for i, name in enumerate(self.names)}
        self.max_steps = max_steps
        self._strokes = {name: parse_stroke(name) for name in self.names}
        self._two = {name: self._strokes[name] is None
                     and parse_name(name)[0] in TWO_OBJECTS_ACTION_TYPES for name in self.names}
        #: takes_two for every name at once, in the order of `names`.
        self.two_mask = np.array([self._two[name] for name in self.names], dtype=bool)
        self._worlds: Dict[int, World] = {}
        self._distance = [max(int((i != o).sum()), 1) for i, o in zip(self.inputs, self.targets)]

        self.action_space = gymnasium.spaces.MultiDiscrete(
            [len(self.names), len(LEVELS), len(SELECTOR_NAMES), len(SELECTOR_NAMES)])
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
        return [name for name in transforms.values() if name != "submit"] + stroke_names(colours)

    def takes_two(self, name: str) -> bool:
        return self._two[name]

    # -- what a search uses

    def start(self) -> Position:
        return tuple(Scene(grid, background_of(grid)) for grid in self.inputs)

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

    def apply_to(self, scene: Scene, action: Action) -> Optional[np.ndarray]:
        """One step on one grid, None if the action names nothing there."""
        first = scene.pick(action.level, action.first)
        if not first:
            return None
        stroke = self._strokes[action.name]
        if stroke is not None:
            pieces = scene.pieces(action.level)
            masks = scene.areas.of(stroke.shape, action.level, first, pieces)
            return paint(scene.grid, stroke, [pieces[i] for i in first], masks, scene.background)
        if self._two[action.name]:
            slots = [(i, j) for i in first for j in scene.pick(action.level, action.second) if i != j]
            if not slots or len(slots) > MAX_APPLICATIONS:
                return None
        else:
            slots = [(i, i) for i in first]
        return self._transformed(scene, action, slots)

    def _transformed(self, scene, action, slots):
        """The transform run over the objects one after another, each run on
        the grid the last one left. World changes the objects it is handed,
        so it is handed copies (_Handed)."""
        world = self._worlds.get(scene.background)
        if world is None:
            world = self._worlds[scene.background] = World(
                objects=[], actions_dict=dict(enumerate(self.names)), font_color=scene.background)
        add, transform = world.parse_action([self._index[action.name]])
        # A transform ends by measuring its object anew, for an env that
        # goes on with that object. Here the grid is cut again after the
        # step, so nothing reads it when the object has had its only turn.
        only_turn = len(slots) == 1 or not self._two[action.name]
        objects = _Handed(scene, action.level)
        cells = None
        if "object_recolor" in action.name:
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

    def meanings(self, position: Position, level: int) -> Dict[tuple, List[str]]:
        """The different things a selector can mean here - the cells of the
        objects it picks, in every grid - each with every word for it."""
        found: Dict[tuple, List[str]] = {}
        for selector in SELECTOR_NAMES:
            picked = [scene.pick(level, selector) for scene in position]
            if all(picked):
                cells = tuple(tuple(scene.pieces(level)[i].coords for i in chosen)
                              for scene, chosen in zip(position, picked))
                found.setdefault(cells, []).append(selector)
        return found

    def wordings(self, position: Position) -> Tuple[List[tuple], List[tuple]]:
        """What can follow a name here: (level, selector) for a step on one
        object at a time, (level, selector, selector) for one on two. Each
        meaning once - in most grids many words name the same objects, and
        trying every word would be the same step over again. `synonyms`
        gives the words that were left out."""
        ones: Dict[tuple, Tuple[int, str]] = {}
        twos: Dict[tuple, Tuple[int, str, str]] = {}
        for level in LEVELS:
            meanings = self.meanings(position, level)
            for cells, words in meanings.items():
                ones.setdefault(cells, (level, words[0]))
                for others, more in meanings.items():
                    # One object against itself is no pair, in any grid.
                    if any(len(a) == 1 and a == b for a, b in zip(cells, others)):
                        continue
                    twos.setdefault((cells, others), (level, words[0], more[0]))
        return list(ones.values()), list(twos.values())

    def choices(self, position: Position) -> Iterator[Action]:
        """Every different step that means something in all the grids."""
        ones, twos = self.wordings(position)
        for name in self.names:
            for words in twos if self._two[name] else ones:
                yield Action(name, *words)

    def synonyms(self, position: Position, action: Action) -> List[Action]:
        """Every way of saying this step that means the same here, the
        action itself among them. They part ways on the test grid, so a
        program found is as many answers as its words leave open."""
        same = []
        wanted = self.meanings(position, action.level)
        first = next(cells for cells, words in wanted.items() if action.first in words)
        second = next((cells for cells, words in wanted.items() if action.second in words), None)
        for level in LEVELS:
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
        return np.array([self._index[action.name], LEVELS.index(action.level),
                         SELECTOR_NAMES.index(action.first), SELECTOR_NAMES.index(second)])

    def decode(self, action) -> Action:
        name, level, first, second = (int(part) for part in action)
        name = self.names[name]
        return Action(name, LEVELS[level], SELECTOR_NAMES[first],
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
