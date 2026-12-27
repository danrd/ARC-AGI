"""Looking for one program over a task's training pairs: MCTS over
ProgramEnv, and the plain beam search it has to beat.

rl.mcts searches ARCGridWorld, and does not carry over as it is. Its pool
of actions is the same at every node, where here each position has its own
(ProgramEnv.choices), thousands wide; and it values a position by playing
on at random, which from a pool like that is nearly always a step away from
the answer. So a position is worth how close it is, and the tree takes from
rl.mcts what is about spending iterations: SearchPolicy and its widening.

Both searches count one thing, the steps applied to the env, so they can be
compared at the same budget whatever the machine.
"""
from __future__ import annotations

import itertools
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from rl.action_structure import parse_name
from rl.mcts import SearchPolicy, widening_limit
from rl.program_env import Action, Position, ProgramEnv, position_key
from rl.strokes import parse_stroke


def family_of(name: str) -> str:
    """The action family of a vocabulary name: `stroke_<shape>` for strokes,
    or the colour/direction-free transform type (`parse_name`) for object
    transforms. Keeps large combinatorial families (colour x colour x direction)
    from starving small ones in UCB1 exploration."""
    stroke = parse_stroke(name)
    if stroke is not None:
        return f"stroke_{stroke.shape}"
    return parse_name(name)[0]


@dataclass
class Found:
    """What a search came to. `path` is the program it closed every pair
    with - or the one that got closest - each step with the position it was
    taken from, which `answers` needs for the step's other wordings."""
    solved: bool = False
    path: List[Tuple[Position, Action]] = field(default_factory=list)
    closeness: float = 0.0
    steps: int = 0

    @property
    def program(self) -> List[Action]:
        return [action for _, action in self.path]


class _Search:
    """What the two have in common: the budget, the positions seen, the best
    path so far."""

    def __init__(self, env: ProgramEnv, steps: int):
        self.env = env
        self.budget = steps
        self.start = env.start()
        self.seen = {position_key(self.start)}
        self.found = Found(solved=env.solved(self.start))

    @property
    def over(self) -> bool:
        return self.found.solved or self.found.steps >= self.budget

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


def beam_search(env: ProgramEnv, steps: int, width: int = 12, rng=None) -> Found:
    """Every step from each of the `width` closest positions, then again
    from the closest of what they led to. Blind: nothing learned from one
    step decides which is tried next."""
    rng = np.random.default_rng() if rng is None else rng
    search = _Search(env, steps)
    beam = [([], search.start, 0.0)]
    for _ in range(env.max_steps):
        reached = []
        for path, position, _ in beam:
            choices = list(env.choices(position))
            for i in rng.permutation(len(choices)):
                if search.over:
                    return search.found
                after = search.try_step(path, position, choices[i])
                if after is not None:
                    reached.append(([*path, (position, choices[i])], *after))
        beam = sorted(reached, key=lambda entry: -entry[2])[:width]
    return search.found


class NameRecord:
    """Which transform/stroke families and names have been bringing the grids
    closer, over the whole search.

    The words after the name - which objects - are far more numerous and
    mean something else in every position, so a step tried once says little
    about its own future and something about its family and name's. Chosen
    hierarchically by UCB1 (`family -> name`), so every action family has its
    turn before combinatorial families (colour x colour x direction, hundreds
    of names each) take the whole budget.
    """

    def __init__(self, c: float = 0.1):
        self.c = c
        self.tried: Counter = Counter()
        self.gain: Counter = Counter()
        self.family_tried: Counter = Counter()
        self.family_gain: Counter = Counter()
        self.total = 0

    def record(self, name: str, gain: float):
        positive = max(gain, 0.0)
        family = family_of(name)
        self.tried[name] += 1
        self.gain[name] += positive
        self.family_tried[family] += 1
        self.family_gain[family] += positive
        self.total += 1

    def score(self, name: str) -> float:
        tried = self.tried[name]
        if not tried:
            return math.inf
        return self.gain[name] / tried + self.c * math.sqrt(math.log(self.total) / tried)

    def family_score(self, family: str) -> float:
        tried = self.family_tried[family]
        if not tried:
            return math.inf
        return self.family_gain[family] / tried + self.c * math.sqrt(math.log(self.total) / tried)

    def pick(self, by_family: Dict[str, List[str]], rng, prior=None, puct_c: float = 0.5) -> str:
        """Pick a family, then an open name inside it.

        Without `prior`: hierarchical UCB1 (`family_score` -> `score`).
        With `prior` (a `NodePrior`): PUCT guided by `prior.family` and
        `prior.name_prior(name)`, so high-prior families and directions are
        tried first instead of waiting for every family to be tried once.
        """
        families = list(by_family)
        if prior is None:
            f_scores = np.array([self.family_score(f) for f in families])
            family = families[int(rng.choice(np.flatnonzero(f_scores == f_scores.max())))]
            candidates = by_family[family]
            n_scores = np.array([self.score(n) for n in candidates])
            return candidates[int(rng.choice(np.flatnonzero(n_scores == n_scores.max())))]
        scale = math.sqrt(1.0 + self.total)
        default_p = 1.0 / max(len(families), 1)
        f_scores = np.array([
            (self.family_gain[f] / self.family_tried[f] if self.family_tried[f] else 0.0)
            + puct_c * prior.family.get(f, default_p) * scale / (1.0 + self.family_tried[f])
            for f in families
        ])
        family = families[int(rng.choice(np.flatnonzero(f_scores == f_scores.max())))]
        candidates = by_family[family]
        f_scale = math.sqrt(1.0 + self.family_tried[family])
        n_scores = np.array([
            (self.gain[n] / self.tried[n] if self.tried[n] else 0.0)
            + puct_c * prior.name_prior(n) * f_scale / (1.0 + self.tried[n])
            for n in candidates
        ])
        return candidates[int(rng.choice(np.flatnonzero(n_scores == n_scores.max())))]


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
        #: Name -> the wordings not tried from here yet, in random order.
        #: A name's list is made when the name is first taken: there are
        #: hundreds of names, and most nodes are visited a few times.
        self._left: Optional[Dict[str, Optional[List[tuple]]]] = None
        self._by_family: Dict[str, List[str]] = {}
        self._wordings: Tuple[List[tuple], List[tuple]] = ([], [])
        self.prior = None

    def _init_left(self, env: ProgramEnv):
        if self._left is None:
            self._wordings = env.wordings(self.position)
            self._left = {name: None for name in env.names if self._wordings[env.takes_two(name)]}
            self._by_family = {}
            for name in self._left:
                self._by_family.setdefault(family_of(name), []).append(name)

    def names_left(self, env: ProgramEnv) -> List[str]:
        """The names with something left to try from here."""
        self._init_left(env)
        return list(self._left)

    def families_left(self, env: ProgramEnv) -> Dict[str, List[str]]:
        """Open names grouped by `family_of(name)`."""
        self._init_left(env)
        return self._by_family

    def take(self, env: ProgramEnv, name: str, rng, prior=None) -> Action:
        """A step under this name that was not taken before. With `prior`,
        wordings are ordered highest prior first (with small tie-break noise)."""
        left = self._left[name]
        if left is None:
            words = self._wordings[env.takes_two(name)]
            if prior is None:
                left = self._left[name] = [words[i] for i in rng.permutation(len(words))]
            else:
                scored = [(prior.wording_score(w) + float(rng.normal(0.0, 0.05)), w) for w in words]
                scored.sort(key=lambda item: item[0])
                left = self._left[name] = [w for _, w in scored]
        words = left.pop()
        if not left:
            del self._left[name]
            fam = family_of(name)
            group = self._by_family[fam]
            group.remove(name)
            if not group:
                del self._by_family[fam]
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


def mcts_search(env: ProgramEnv, steps: int, policy: Optional[SearchPolicy] = None,
                names: Optional[NameRecord] = None, rng=None, prior_fn=None,
                value_weight: float = 0.0, puct_c: float = 0.5, on_step=None) -> Found:
    """MCTS for a program: from the root down through the children worth
    most, one new position a time.

    Of `policy` it reads c, widening, tries and, if `rng` is not given, rng.
    With `prior_fn(env, position) -> NodePrior`, family/name exploration uses
    PUCT, wordings are ordered by prior, and `value_weight` blends the prior's
    value estimate into node backup. `on_step(position, action, before, after)`
    is called on every applied step when given (for trajectory harvesting).
    """
    policy = policy if policy is not None else SearchPolicy(**PROGRAM_POLICY)
    rng = policy.rng if rng is None else rng
    names = names if names is not None else NameRecord()
    search = _Search(env, steps)
    root = ProgramNode(search.start, 0.0)
    while not search.over and not root.spent:
        node = root
        while True:
            below = [child for child in node.children if not child.spent]
            untried = node.depth < env.max_steps and node.names_left(env)
            if not untried and not below:
                node.spent = True
                break
            wide = policy.widening is None or len(node.children) < widening_limit(node.visits, policy.widening)
            if untried and (wide or not below):
                node = _expand(search, node, names, policy.tries, rng, prior_fn, value_weight, puct_c, on_step) or node
                break
            node = node.next_child(policy.c)
        node.update()
    return search.found


def _expand(search: _Search, node: ProgramNode, names: NameRecord, tries: int, rng,
            prior_fn=None, value_weight: float = 0.0, puct_c: float = 0.5,
            on_step=None) -> Optional[ProgramNode]:
    if prior_fn is not None and node.prior is None:
        node.prior = prior_fn(search.env, node.position)
    for _ in range(tries):
        by_family = node.families_left(search.env)
        if not by_family or search.over:
            return None
        name = names.pick(by_family, rng, prior=node.prior, puct_c=puct_c)
        action = node.take(search.env, name, rng, prior=node.prior)
        after = search.try_step(node.path(), node.position, action)
        if on_step is not None:
            on_step(node.position, action, node.value, None if after is None else after[1])
        names.record(name, 0.0 if after is None else after[1] - node.value)
        if after is not None:
            pos, closeness = after
            child_val = closeness
            child_prior = None
            if prior_fn is not None and value_weight > 0.0:
                child_prior = prior_fn(search.env, pos)
                child_val = (1.0 - value_weight) * closeness + value_weight * child_prior.value
            child = ProgramNode(pos, child_val, parent=node, action=action)
            child.prior = child_prior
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
