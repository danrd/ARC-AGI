"""Looking for one program over a task's training pairs: MCTS over
ProgramEnv, and the plain beam search it has to beat.

rl.mcts searches ARCGridWorld, and does not carry over as it is. Its pool
of actions is the same at every node, where here each position has its own
(ProgramEnv.choices), thousands wide; and it values a position by playing
on at random, which from a pool like that is nearly always a step away from
the answer. So a position is worth how close it is, and the tree takes from
rl.mcts what is about spending iterations: SearchPolicy and its widening.

Both searches stop at a number of steps applied to the env or a number of
CPU seconds, whichever comes first. Steps compare how well each is spent and
do not depend on the machine; seconds are what a user waits for, and a step
of the tree costs more, since it opens a new position every few steps.

At equal CPU time the beam is the better of the two so far. With 5 seconds a
task on ARC-1 training tasks: on the 31 the relational vocabulary was first
checked on (picked by a beam-like search, which favours the beam) it closed
27, 27 and 28 over three seeds against 25, 24 and 24, in a third of the
time; on 40 others, 1 and 1 over two seeds against 2 and 1, and it came
closer on 25 of them and less close on 8. Step for step the tree is level or
slightly ahead (52 of 93 runs closed within 2000 steps against 46), and it
takes about three times as long over a step.
"""
from __future__ import annotations

import itertools
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from rl.mcts import SearchPolicy, widening_limit
from rl.program_env import Action, Position, ProgramEnv, position_key


@dataclass
class Found:
    """What a search came to. `path` is the program it closed every pair
    with - or the one that got closest - each step with the position it was
    taken from, which `answers` needs for the step's other wordings."""
    solved: bool = False
    path: List[Tuple[Position, Action]] = field(default_factory=list)
    closeness: float = 0.0
    steps: int = 0
    #: CPU seconds of this process, from the start of the search.
    seconds: float = 0.0

    @property
    def program(self) -> List[Action]:
        return [action for _, action in self.path]


class _Search:
    """What the two have in common: the budget, the positions seen, the best
    path so far."""

    def __init__(self, env: ProgramEnv, steps: Optional[int], seconds: Optional[float]):
        if steps is None and seconds is None:
            raise ValueError("a search needs a budget, in steps or in seconds")
        self.env = env
        self.budget = math.inf if steps is None else steps
        self.limit = math.inf if seconds is None else seconds
        self._began = time.process_time()
        self.start = env.start()
        self.seen = {position_key(self.start)}
        self.found = Found(solved=env.solved(self.start))

    @property
    def over(self) -> bool:
        self.found.seconds = time.process_time() - self._began
        return self.found.solved or self.found.steps >= self.budget or self.found.seconds >= self.limit

    def try_step(self, path, position, action) -> Optional[Tuple[Position, float]]:
        """The position this step leads to and how close it is, None if it
        leads nowhere new. Counted either way."""
        self.found.steps += 1
        after = self.env.apply(position, action)
        if after is None:
            return None
        key = position_key(after)
        if key in self.seen:
            return None
        self.seen.add(key)
        value = float(np.mean(self.env.closeness(after)))
        if value > self.found.closeness:
            self.found.closeness = value
            self.found.path = [*path, (position, action)]
            self.found.solved = self.env.solved(after)
        return after, value


def beam_search(env: ProgramEnv, steps: Optional[int] = None, width: int = 12, rng=None,
                seconds: Optional[float] = None, names: Optional["NameRecord"] = None) -> Found:
    """Every step from each of the `width` closest positions, then again
    from the closest of what they led to.

    names: the memory mcts_search keeps, to order the steps of a position by
        what their names have gained so far. Without it the order is random
        and nothing learned from one step decides which is tried next. The
        steps of a position are the same either way, all of them; only
        their order differs. Off because it has hardly paid: at 5 CPU
        seconds on the 31 tasks above it closed 28, 29 and 28 against 27, 27
        and 28 over three seeds, in 0.96 of the time (a median, over the
        runs both closed; 0.79 of the steps), and on the 40 others 1 and 1
        against 1 and 1.
    """
    rng = np.random.default_rng() if rng is None else rng
    search = _Search(env, steps, seconds)
    beam = [([], search.start, 0.0)]
    for _ in range(env.max_steps):
        reached = []
        for path, position, value in beam:
            for action in _in_order(env, position, names, rng):
                if search.over:
                    return search.found
                after = search.try_step(path, position, action)
                if names is not None:
                    names.record(action.name, 0.0 if after is None else after[1] - value)
                if after is not None:
                    reached.append(([*path, (position, action)], *after))
            env.forget(position)
        beam = sorted(reached, key=lambda entry: -entry[2])[:width]
    return search.found


def _in_order(env: ProgramEnv, position: Position, names: Optional["NameRecord"], rng) -> Iterator[Action]:
    """Every step from a position, at random or by the names' record as it
    stands when each is asked for."""
    if names is None:
        choices = list(env.choices(position))
        for i in rng.permutation(len(choices)):
            yield choices[i]
        return
    node = ProgramNode(position, 0.0)
    while (left := node.names_left(env)).any():
        yield node.take(env, names.best(left, rng), rng)


class NameRecord:
    """Which transforms and strokes have been bringing the grids closer, over
    the whole search.

    The words after the name - which objects - are far more numerous and
    mean something else in every position, so a step tried once says little
    about its own future and something about its name's. Chosen by UCB1, so
    every name has its turn before any has a second.
    """

    def __init__(self, names: Sequence[str], c: float = 0.1):
        self.c = c
        self.index = {name: i for i, name in enumerate(names)}
        self.tried = np.zeros(len(names))
        self.gain = np.zeros(len(names))
        self.total = 0
        self._scores: Optional[np.ndarray] = None

    def record(self, name: str, gain: float):
        i = self.index[name]
        self.tried[i] += 1
        self.gain[i] += max(gain, 0.0)
        self.total += 1
        self._scores = None

    def scores(self) -> np.ndarray:
        """One number per name, infinite for a name never tried."""
        if self._scores is None:
            tried = np.maximum(self.tried, 1)
            self._scores = np.where(
                self.tried == 0, np.inf,
                self.gain / tried + self.c * np.sqrt(math.log(max(self.total, 1)) / tried))
        return self._scores

    def best(self, open_names: np.ndarray, rng) -> int:
        """The index of the best name among those marked, any one of them
        on a tie."""
        scores = np.where(open_names, self.scores(), -np.inf)
        return int(rng.choice(np.flatnonzero(scores == scores.max())))


class ProgramNode:
    """A position in the tree. `best` is the closest anything below it has
    come: nothing here is left to chance or to an opponent, so a branch is
    worth its best line rather than the average of them."""

    def __init__(self, position: Position, value: float, parent=None, action: Optional[Action] = None):
        self.position = position
        self.value = self.best = value
        self.parent = parent
        self.action = action
        self.depth = 0 if parent is None else parent.depth + 1
        self.children: List[ProgramNode] = []
        self.visits = 0
        #: Nothing below here is left to try. Without this the search can sit
        #: on a branch for good: the closest position at the longest program
        #: outscores the rest, and visiting it costs no step.
        self.spent = False
        #: Which names have something left to try from here, by their place
        #: in env.names; None until the node is opened.
        self._open: Optional[np.ndarray] = None
        #: Name -> its wordings not tried yet, in random order. Made when
        #: the name is first taken: there are hundreds of names, and most
        #: nodes are visited a few times.
        self._left: Dict[int, List[tuple]] = {}
        self._wordings: Tuple[List[tuple], ...] = ()

    def names_left(self, env: ProgramEnv) -> np.ndarray:
        """Marks the names with something left to try from here."""
        if self._open is None:
            self._wordings = env.wordings(self.position)
            self._open = np.array([len(words) > 0 for words in self._wordings])[env.follows]
        return self._open

    def take(self, env: ProgramEnv, index: int, rng) -> Action:
        """A step under this name that was not taken before."""
        left = self._left.get(index)
        name = env.names[index]
        if left is None:
            words = self._wordings[env.follows[index]]
            left = self._left[index] = [words[i] for i in rng.permutation(len(words))]
        words = left.pop()
        if not left:
            self._open[index] = False
        return Action(name, *words)

    def path(self) -> List[Tuple[Position, Action]]:
        steps, node = [], self
        while node.parent is not None:
            steps.append((node.parent.position, node.action))
            node = node.parent
        return steps[::-1]

    def next_child(self, c: float) -> "ProgramNode":
        log_visits = math.log(max(self.visits, 1))
        open_children = [child for child in self.children if not child.spent]
        return max(open_children, key=lambda child: child.best + c * math.sqrt(log_visits / child.visits))

    def update(self):
        """This node's visit, counted all the way up."""
        node, value = self, self.value
        while node is not None:
            node.visits += 1
            node.best = max(node.best, value)
            node = node.parent


#: Widening is on, unlike in rl.mcts: with thousands of steps at a node, a
#: tree that has to try them all before it goes down is a beam search.
PROGRAM_POLICY = {"c": 1.4, "widening": (4.0, 0.6), "tries": 10}


def mcts_search(env: ProgramEnv, steps: Optional[int] = None, policy: Optional[SearchPolicy] = None,
                names: Optional[NameRecord] = None, rng=None, seconds: Optional[float] = None) -> Found:
    """MCTS for a program: from the root down through the children worth
    most, one new position a time.

    Of `policy` it reads c, widening, tries and, if `rng` is not given, rng.
    """
    policy = policy if policy is not None else SearchPolicy(**PROGRAM_POLICY)
    rng = policy.rng if rng is None else rng
    names = names if names is not None else NameRecord(env.names)
    search = _Search(env, steps, seconds)
    root = ProgramNode(search.start, 0.0)
    while not search.over and not root.spent:
        node = root
        while True:
            below = [child for child in node.children if not child.spent]
            untried = node.depth < env.max_steps and bool(node.names_left(env).any())
            if not untried and not below:
                node.spent = True
                break
            wide = policy.widening is None or len(node.children) < widening_limit(node.visits, policy.widening)
            if untried and (wide or not below):
                node = _expand(search, node, names, policy.tries, rng) or node
                break
            node = node.next_child(policy.c)
        node.update()
    return search.found


def _expand(search: _Search, node: ProgramNode, names: NameRecord, tries: int, rng) -> Optional[ProgramNode]:
    for _ in range(tries):
        open_names = node.names_left(search.env)
        if not open_names.any() or search.over:
            return None
        action = node.take(search.env, names.best(open_names, rng), rng)
        after = search.try_step(node.path(), node.position, action)
        names.record(action.name, 0.0 if after is None else after[1] - node.value)
        if after is not None:
            child = ProgramNode(*after, parent=node, action=action)
            node.children.append(child)
            return child
    return None


def answers(env: ProgramEnv, path, grid, limit: int = 200) -> List[np.ndarray]:
    """What a found program makes of a new grid, the likeliest first.

    A step was tried in one wording and others meant the same on the
    training grids; where they part on this one there is more than one
    answer, ordered by how many wordings give it.
    """
    said = Counter()
    grids = {}
    for program in itertools.islice(itertools.product(*[env.synonyms(*step) for step in path]), limit):
        after = env.run(program, grid)
        if after is not None:
            said[after.tobytes()] += 1
            grids[after.tobytes()] = after
    return [grids[key] for key, _ in said.most_common()]
