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

import heapq
import itertools
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from rl.action_structure import parse_name
from rl.mcts import SearchPolicy, widening_limit
from rl.program_env import Action, Position, ProgramEnv, pattern_of, position_key
from rl.strokes import parse_stroke


@lru_cache(maxsize=None)
def _reuse_group_of(name: str) -> tuple:
    """Group key for actions that share work inside `Scene` (`scene.changes`
    for `PAINTERS` patterns, `scene.areas` for strokes). Grouping colours of
    the same pattern together turns cache misses into consecutive cache hits."""
    pattern = pattern_of(name)
    if pattern is not None:
        return ("paint", pattern.parts)
    stroke = parse_stroke(name)
    if stroke is not None:
        return ("stroke", stroke.shape)
    return ("name", name)


@lru_cache(maxsize=None)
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
                seconds: Optional[float] = None, names: Optional["NameRecord"] = None,
                prior_fn=None, on_step=None) -> Found:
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
    prior_fn: as for mcts_search, asked once for each position opened. The
        steps are then drawn without replacement as the prior weighs them.
        Still all of them: it matters when the time ends before they do.
    """
    if names is not None and prior_fn is not None:
        raise ValueError("steps are ordered by the names' record or by a prior, not by both")
    rng = np.random.default_rng() if rng is None else rng
    search = _Search(env, steps, seconds)
    beam = [([], search.start, 0.0)]
    for _ in range(env.max_steps):
        reached = []
        for path, position, value in beam:
            steps_from = _in_order(env, position, names, rng) if prior_fn is None \
                else _by_prior(env, position, prior_fn(env, position), rng)
            for action in steps_from:
                if search.over:
                    return search.found
                after = search.try_step(path, position, action)
                if on_step is not None:
                    on_step(position, action, value, None if after is None else after[1])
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


def _shares(weights) -> np.ndarray:
    weights = np.asarray(weights, dtype=float)
    return weights / weights.sum()


def _by_prior(env: ProgramEnv, position: Position, prior, rng) -> Iterator[Action]:
    """Every step from a position, drawn without replacement with the
    prior's probabilities: of the family, of the name in its family, of the
    words after it. So a family of hundreds of names weighs no more than
    one of a few.

    Colours that share a `reuse` pattern (or stroke mask) are grouped with the
    same `(group, wording)` draw and yielded together in descending `name_prior`
    order, so one expensive transform/mask computation immediately amortizes
    across all of its colours (highest-prior paint roles first).
    """
    wordings = env.wordings(position)
    words = [np.log(_shares(np.exp([prior.wording_score(w) for w in kind]))) if kind else np.zeros(0)
             for kind in wordings]
    families: Dict[str, List[int]] = {}
    for i, name in enumerate(env.names):
        if wordings[env.follows[i]]:
            families.setdefault(family_of(name), []).append(i)
    if not families:
        return
    even = 1.0 / len(families)
    unseen = min(prior.family.values()) if prior.family else even
    # For `recolor` (follow_kind == 2), `wordings[2]` concatenates object wordings
    # and background-region wordings (`REGION_LEVELS`). Splitting their log-probabilities
    # with a minimum 0.25 share for regions prevents rare REGION_LEVELS from being
    # crushed 20-50x below object wordings when filling enclosed cavities.
    n_obj_wordings = len(wordings[0])
    if len(wordings[2]) > n_obj_wordings and n_obj_wordings > 0:
        obj_p = np.exp(words[2][:n_obj_wordings])
        reg_p = np.exp(words[2][n_obj_wordings:])
        reg_mass = max(float(reg_p.sum()), 0.25)
        obj_scaled = (obj_p / max(float(obj_p.sum()), 1e-12)) * (1.0 - reg_mass)
        reg_scaled = (reg_p / max(float(reg_p.sum()), 1e-12)) * reg_mass
        words[2] = np.log(np.concatenate([obj_scaled, reg_scaled]))
    groups: List[Tuple[int, List[int]]] = []
    scores, of_group, of_words = [], [], []
    for family, members in families.items():
        share = math.log(prior.family.get(family, unseen))
        member_own = np.log(_shares([prior.name_prior(env.names[i]) for i in members]))
        by_group: Dict[tuple, List[Tuple[float, int]]] = {}
        for i, own in zip(members, member_own):
            gkey = (_reuse_group_of(env.names[i]), int(env.follows[i]))
            by_group.setdefault(gkey, []).append((float(own), i))
        for (_, follow_kind), items in by_group.items():
            # Best paint role / name_prior first inside each reuse pattern.
            items.sort(key=lambda pair: (-pair[0], pair[1]))
            log_owns = np.array([own for own, _ in items], dtype=float)
            top = float(log_owns[0])
            group_log_mass = share + top + math.log(float(np.exp(log_owns - top).sum()))
            g_idx = len(groups)
            groups.append((follow_kind, [idx for _, idx in items]))
            kind = words[follow_kind]
            scores.append(group_log_mass + kind)
            of_group.append(np.full(len(kind), g_idx, dtype=np.int64))
            of_words.append(np.arange(len(kind), dtype=np.int64))
    scores = np.concatenate(scores)
    of_group, of_words = np.concatenate(of_group), np.concatenate(of_words)
    # Sorting by the logarithm with Gumbel noise added draws groups without replacement.
    for k in np.argsort(-(scores + rng.gumbel(size=len(scores))), kind="stable"):
        follow_kind, member_indices = groups[int(of_group[k])]
        wording = wordings[follow_kind][int(of_words[k])]
        for i in member_indices:
            yield Action(env.names[i], *wording)


class _BeamEntry:
    """One position held by `progressive_beam_search`, with its prior-ordered
    step iterator resumed across widening rounds without repeating a step."""

    __slots__ = ("path", "position", "value", "score", "steps_iter", "expanded", "exhausted")

    def __init__(self, path, position: Position, value: float, score: float):
        self.path = path
        self.position = position
        self.value = value
        self.score = score
        self.steps_iter: Optional[Iterator[Action]] = None
        self.expanded = 0
        self.exhausted = False


def progressive_beam_search(
    env: ProgramEnv,
    steps: Optional[int] = None,
    widths: Sequence[int] = (1, 3, 2, 1),
    schedule: Sequence[int] = (4000, 12000),
    rng=None,
    seconds: Optional[float] = None,
    prior_fn=None,
    value_weight: float = 0.0,
    on_step=None,
    max_depth: Optional[int] = None,
) -> Found:
    """Iterative-widening tapered beam search ordered by a learned prior.

    Unlike plain `beam_search`, which must exhaust every step of the root
    before reaching depth 2, this caps each opened node at `per_node` steps
    per round (`schedule`, then unbounded) across tapered depth widths.
    Large per-node chunks preserve `reuse` cache amortization (~10k+ steps/5s)
    while still allowing large grids (>10k root actions) to reach depths 2-4.
    """
    rng = np.random.default_rng() if rng is None else rng
    search = _Search(env, steps, seconds)
    if search.found.solved:
        return search.found
    depth_limit = env.max_steps if max_depth is None else min(env.max_steps, max_depth)
    root_pos = env.shared(search.start)
    levels: List[List[_BeamEntry]] = [[] for _ in range(depth_limit)]
    levels[0].append(_BeamEntry([], root_pos, 0.0, 0.0))
    rounds: List[Optional[int]] = [*schedule, None]

    for per_node in rounds:
        progressed = False
        for depth in range(depth_limit):
            pool = levels[depth]
            if not pool:
                continue
            width = widths[depth] if depth < len(widths) else widths[-1]
            pool_cap = max(width * 4, 12)
            pool.sort(key=lambda e: -e.score)
            if len(pool) > pool_cap:
                for dropped in pool[pool_cap:]:
                    env.forget(dropped.position)
                del pool[pool_cap:]
            active = [e for e in pool if not e.exhausted][:width]
            if not active:
                continue
            target_per_node = per_node
            for entry in active:
                if entry.steps_iter is None:
                    if prior_fn is None:
                        entry.steps_iter = _in_order(env, entry.position, None, rng)
                    else:
                        prior = prior_fn(env, entry.position)
                        entry.steps_iter = _by_prior(env, entry.position, prior, rng)
                while target_per_node is None or entry.expanded < target_per_node:
                    if search.over:
                        return search.found
                    action = next(entry.steps_iter, None)
                    if action is None:
                        entry.exhausted = True
                        env.forget(entry.position)
                        break
                    progressed = True
                    entry.expanded += 1
                    after = search.try_step(entry.path, entry.position, action)
                    if on_step is not None:
                        on_step(entry.position, action, entry.value, None if after is None else after[1])
                    if search.found.solved:
                        return search.found
                    if after is not None and depth + 1 < depth_limit:
                        pos, closeness = env.shared(after[0]), after[1]
                        rank_score = closeness
                        if prior_fn is not None and value_weight > 0.0:
                            rank_score = (1.0 - value_weight) * closeness + value_weight * prior_fn(env, pos).value
                        levels[depth + 1].append(
                            _BeamEntry([*entry.path, (entry.position, action)], pos, closeness, rank_score)
                        )
        if not progressed or search.over:
            break
    return search.found


def _transition_stats(env: ProgramEnv, before: Position, after: Position) -> Tuple[int, float, int]:
    """`(broken_cells, broken_frac, main_fixed_colour)`:
    counts cells that were right in `before` and became wrong in `after`, and
    identifies the dominant target colour newly fixed by this transition (-1 if none)."""
    broken = 0
    frac = 0.0
    fixed_hist = np.zeros(10, dtype=np.int64)
    for sc_b, sc_a, tgt, dist in zip(before, after, env.targets, env._distance):
        was_right = sc_b.grid == tgt
        now_right = sc_a.grid == tgt
        reg = int((was_right & ~now_right).sum())
        broken += reg
        frac += reg / max(dist, 1)
        fixed = (~was_right) & now_right
        if fixed.any():
            fixed_hist += np.bincount(tgt[fixed], minlength=10)
    main_col = int(fixed_hist.argmax()) if fixed_hist.any() else -1
    return broken, frac / max(len(env.targets), 1), main_col


def best_first_search(
    env: ProgramEnv,
    steps: Optional[int] = None,
    seconds: Optional[float] = None,
    chunk: int = 800,
    max_per_colour: int = 1,
    visit_decay: float = 0.08,
    depth_penalty: float = 0.06,
    value_weight: float = 0.10,
    monotone_bonus: float = 0.45,
    regression_penalty: float = 2.0,
    root_every: int = 3,
    max_depth: Optional[int] = None,
    rng=None,
    prior_fn=None,
    on_step=None,
) -> Found:
    """Colour-diverse A*-style best-first search over `ProgramEnv`.

    Expands nodes in prior-ordered chunks (`chunk` steps per pop) so large
    grids reach depths 2-4 in seconds, advances the root periodically
    (`root_every` pops), caps new children per `(parent, main_fixed_colour)`
    so one majority colour cannot monopolize the frontier across multiple
    stroke/contour families, decays a node's priority after each chunk
    (`visit_decay`), and prefers monotone edits (`monotone_bonus`,
    `regression_penalty`) with A* depth cost (`depth_penalty`).
    """
    rng = np.random.default_rng() if rng is None else rng
    search = _Search(env, steps, seconds)
    if search.found.solved:
        return search.found
    depth_limit = env.max_steps if max_depth is None else min(env.max_steps, max_depth)
    root_pos = env.shared(search.start)
    # Heap entries for depth >= 1: (-priority, tie_id, depth, chunks_done, _BeamEntry)
    heap: List[tuple] = []
    seq = itertools.count()
    root_entry = _BeamEntry([], root_pos, 0.0, 0.0)
    max_frontier = 96
    pops = 0
    parent_best_by_col: Dict[int, Dict[int, float]] = {}

    def expand_chunk(entry: _BeamEntry, depth: int, chunks_done: int, is_root: bool) -> bool:
        if entry.exhausted:
            return False
        if entry.steps_iter is None:
            if prior_fn is None:
                entry.steps_iter = _in_order(env, entry.position, None, rng)
            else:
                prior = prior_fn(env, entry.position)
                entry.steps_iter = _by_prior(env, entry.position, prior, rng)
        best_by_col = parent_best_by_col.setdefault(id(entry), {})
        new_children: List[Tuple[float, int, _BeamEntry]] = []
        taken = 0
        while taken < chunk:
            if search.over:
                return True
            action = next(entry.steps_iter, None)
            if action is None:
                entry.exhausted = True
                env.forget(entry.position)
                break
            taken += 1
            entry.expanded += 1
            after = search.try_step(entry.path, entry.position, action)
            if on_step is not None:
                on_step(entry.position, action, entry.value, None if after is None else after[1])
            if search.found.solved:
                return True
            if after is not None and depth + 1 < depth_limit:
                pos, closeness = env.shared(after[0]), after[1]
                if closeness <= entry.value + 1e-4:
                    continue
                broken, reg_frac, main_col = _transition_stats(env, entry.position, pos)
                rank = closeness - regression_penalty * reg_frac - depth_penalty * (depth + 1)
                if broken == 0:
                    rank += monotone_bonus
                if prior_fn is not None and value_weight > 0.0:
                    rank = (1.0 - value_weight) * rank + value_weight * prior_fn(env, pos).value
                child = _BeamEntry([*entry.path, (entry.position, action)], pos, closeness, rank)
                new_children.append((rank, main_col, child))
        new_children.sort(key=lambda item: -item[0])
        col_added: Counter = Counter()
        for rank, main_col, child in new_children:
            if col_added[main_col] >= max_per_colour:
                continue
            prev_best = best_by_col.get(main_col, -math.inf)
            if rank <= prev_best + 1e-4:
                continue
            best_by_col[main_col] = rank
            col_added[main_col] += 1
            heapq.heappush(heap, (-rank, next(seq), depth + 1, 0, child))
        if not is_root and not entry.exhausted:
            next_chunks = chunks_done + 1
            re_prio = entry.score - visit_decay * next_chunks
            heapq.heappush(heap, (-re_prio, next(seq), depth, next_chunks, entry))
        return False

    while (not root_entry.exhausted or heap) and not search.over:
        if not root_entry.exhausted and (not heap or pops % root_every == 0):
            if expand_chunk(root_entry, 0, 0, is_root=True):
                if search.found.solved:
                    search.found.path = simplify_program(env, search.found.path)
                return search.found
        elif heap:
            _, _, depth, chunks_done, entry = heapq.heappop(heap)
            if expand_chunk(entry, depth, chunks_done, is_root=False):
                if search.found.solved:
                    search.found.path = simplify_program(env, search.found.path)
                return search.found
        pops += 1
        if len(heap) > max_frontier * 2:
            heap.sort(key=lambda item: item[0])
            for _, _, _, _, dropped in heap[max_frontier:]:
                env.forget(dropped.position)
            del heap[max_frontier:]
            heapq.heapify(heap)
    if search.found.solved:
        search.found.path = simplify_program(env, search.found.path)
    return search.found


def two_phase_search(
    env: ProgramEnv,
    steps: Optional[int] = None,
    seconds: Optional[float] = None,
    beam_fraction: float = 0.50,
    width: int = 12,
    prog_max_depth: int = 4,
    prog_schedule: Sequence[int] = (2500, 8000),
    phase2: str = "best_first",
    rng=None,
    prior_fn=None,
    value_weight: float = 0.0,
    on_step=None,
) -> Found:
    """Breadth-first `beam_search` first (shortest-program-first for high @1
    precision), falling back on the remaining budget to either colour-diverse
    A* `best_first_search` (`phase2="best_first"`, default) or depth-capped
    `progressive_beam_search` (`phase2="progressive"`), followed by MDL
    `simplify_program` compression when solved."""
    if steps is None and seconds is None:
        raise ValueError("a search needs a budget, in steps or in seconds")
    rng = np.random.default_rng() if rng is None else rng
    began = time.process_time()
    p1_steps = None if steps is None else max(1, int(steps * beam_fraction))
    p1_secs = None if seconds is None else seconds * beam_fraction
    first = beam_search(
        env, steps=p1_steps, width=width, rng=rng, seconds=p1_secs,
        prior_fn=prior_fn, on_step=on_step,
    )
    if first.solved:
        first.path = simplify_program(env, first.path)
        return first
    # If Phase 1 exhausted the whole space before hitting its budget, Phase 2 cannot help.
    hit_steps = p1_steps is not None and first.steps >= p1_steps
    hit_secs = p1_secs is not None and first.seconds >= p1_secs - 0.05
    if not (hit_steps or hit_secs):
        return first
    rem_steps = None if steps is None else max(0, steps - first.steps)
    rem_secs = None if seconds is None else max(0.0, seconds - (time.process_time() - began))
    if (rem_steps is not None and rem_steps <= 0) or (rem_secs is not None and rem_secs <= 0.05):
        return first
    if phase2 == "best_first":
        second = best_first_search(
            env, steps=rem_steps, seconds=rem_secs, rng=rng, prior_fn=prior_fn,
            max_depth=min(env.max_steps, prog_max_depth), on_step=on_step,
        )
    else:
        second = progressive_beam_search(
            env, steps=rem_steps, widths=(1, 4, 3), schedule=prog_schedule,
            rng=rng, seconds=rem_secs, prior_fn=prior_fn, value_weight=value_weight,
            on_step=on_step, max_depth=min(env.max_steps, prog_max_depth),
        )
    winner = second if (second.solved or second.closeness > first.closeness) else first
    return Found(
        solved=winner.solved,
        path=simplify_program(env, winner.path) if winner.solved else winner.path,
        closeness=winner.closeness,
        steps=first.steps + second.steps,
        seconds=time.process_time() - began,
    )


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

    def __init__(self, names: Sequence[str] = (), c: float = 0.1):
        self.c = c
        self.names = list(names)
        self.index = {name: i for i, name in enumerate(self.names)}
        self.tried = np.zeros(len(self.names))
        self.gain = np.zeros(len(self.names))
        self._extra_tried: Counter = Counter()
        self._extra_gain: Counter = Counter()
        self.family_tried: Counter = Counter()
        self.family_gain: Counter = Counter()
        self.total = 0
        self._scores: Optional[np.ndarray] = None

    def record(self, name: str, gain: float):
        positive = max(gain, 0.0)
        i = self.index.get(name)
        if i is not None:
            self.tried[i] += 1
            self.gain[i] += positive
        else:
            self._extra_tried[name] += 1
            self._extra_gain[name] += positive
        family = family_of(name)
        self.family_tried[family] += 1
        self.family_gain[family] += positive
        self.total += 1
        self._scores = None

    def _stats(self, name: str) -> Tuple[float, float]:
        i = self.index.get(name)
        if i is not None:
            return float(self.tried[i]), float(self.gain[i])
        return float(self._extra_tried[name]), float(self._extra_gain[name])

    def score(self, name: str) -> float:
        tried, gain = self._stats(name)
        if not tried:
            return math.inf
        return gain / tried + self.c * math.sqrt(math.log(max(self.total, 1)) / tried)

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

    def family_score(self, family: str) -> float:
        tried = self.family_tried[family]
        if not tried:
            return math.inf
        return self.family_gain[family] / tried + self.c * math.sqrt(math.log(max(self.total, 1)) / tried)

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
            if self.index:
                vec = self.scores()
                n_scores = np.array([vec[self.index[n]] if n in self.index else self.score(n) for n in candidates])
            else:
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
            (gain / tried if tried else 0.0) + puct_c * prior.name_prior(n) * f_scale / (1.0 + tried)
            for n in candidates
            for tried, gain in (self._stats(n),)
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
        #: Which names have something left to try from here, by their place
        #: in env.names; None until the node is opened.
        self._open: Optional[np.ndarray] = None
        #: Name index -> its wordings not tried yet, in random or prior order.
        #: Made when the name is first taken: there are hundreds of names, and
        #: most nodes are visited a few times.
        self._left: Dict[int, List[tuple]] = {}
        self._by_family: Optional[Dict[str, List[str]]] = None
        self._wordings: Tuple[List[tuple], ...] = ()
        self.prior = None

    def _init_open(self, env: ProgramEnv):
        if self._open is None:
            self._wordings = env.wordings(self.position)
            self._open = np.array([len(words) > 0 for words in self._wordings])[env.follows]

    def names_left(self, env: ProgramEnv) -> np.ndarray:
        """Marks the names with something left to try from here."""
        self._init_open(env)
        return self._open

    def families_left(self, env: ProgramEnv) -> Dict[str, List[str]]:
        """Open names grouped by `family_of(name)`."""
        self._init_open(env)
        if self._by_family is None:
            self._by_family = {}
            for idx in np.flatnonzero(self._open):
                name = env.names[int(idx)]
                self._by_family.setdefault(family_of(name), []).append(name)
        return self._by_family

    def take(self, env: ProgramEnv, index: Union[int, str], rng, prior=None) -> Action:
        """A step under this name (or its index in `env.names`) that was not
        taken before. With `prior`, wordings are ordered highest prior first
        (with small tie-break noise)."""
        if isinstance(index, str):
            name = index
            index = env._index[name]
        else:
            name = env.names[index]
        left = self._left.get(index)
        if left is None:
            words = self._wordings[env.follows[index]]
            if prior is None:
                left = self._left[index] = [words[i] for i in rng.permutation(len(words))]
            else:
                scored = [(prior.wording_score(w) + float(rng.normal(0.0, 0.05)), w) for w in words]
                scored.sort(key=lambda item: item[0])
                left = self._left[index] = [w for _, w in scored]
        words = left.pop()
        if not left:
            self._open[index] = False
            if self._by_family is not None:
                fam = family_of(name)
                group = self._by_family.get(fam)
                if group is not None:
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


def mcts_search(env: ProgramEnv, steps: Optional[int] = None, policy: Optional[SearchPolicy] = None,
                names: Optional[NameRecord] = None, rng=None, seconds: Optional[float] = None,
                prior_fn=None, value_weight: float = 0.0, puct_c: float = 0.5,
                on_step=None) -> Found:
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
            pos, closeness = search.env.shared(after[0]), after[1]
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


#: General (non-positional, non-rank) selectors preferred by `simplify_program`
#: when compressing or generalizing a solved program on the training pairs (MDL).
GENERAL_SELECTORS: Tuple[str, ...] = (
    "all", "with_hole", "without_hole", "fills_its_box", "not_its_box",
    "single_colour", "multi_colour", "many_cells", "single_cell",
    "touching_edge", "not_touching_edge", "horizontal", "vertical",
)


def _rebuild_path(env: ProgramEnv, program: Sequence[Action]) -> Optional[List[Tuple[Position, Action]]]:
    """Run `program` from `env.start()` and return its `(position, action)` path if it solves every pair."""
    pos = env.start()
    path: List[Tuple[Position, Action]] = []
    for act in program:
        nxt = env.apply(pos, act)
        if nxt is None:
            return None
        path.append((pos, act))
        pos = nxt
    return path if env.solved(pos) else None


def simplify_program(env: ProgramEnv, path: List[Tuple[Position, Action]]) -> List[Tuple[Position, Action]]:
    """Minimum-Description-Length compression of a solved program on the training pairs.

    Never reads the test grid. In order:
    1. Drops any redundant step whose removal still closes every training pair.
    2. Merges two steps with the same `action.name` into a single step with a
       general selector (`GENERAL_SELECTORS`, starting with `'all'`).
    3. Replaces brittle selectors (e.g. `bottom`, `not_largest`) with the most
       general selector that still closes every training pair.
    """
    if not path:
        return path
    prog = [act for _, act in path]
    changed = True
    while changed:
        changed = False
        # 1. Drop redundant step
        for i in range(len(prog)):
            cand = prog[:i] + prog[i + 1:]
            if cand and _rebuild_path(env, cand) is not None:
                prog = cand
                changed = True
                break
        if changed:
            continue
        # 2. Merge two steps sharing the same action.name (adjacent or separated)
        for i in range(len(prog)):
            for j in range(i + 1, len(prog)):
                if prog[i].name != prog[j].name or prog[i].second is not None or prog[j].second is not None:
                    continue
                for sel in GENERAL_SELECTORS:
                    for lv in (prog[i].level, prog[j].level):
                        merged = prog[:i] + [Action(prog[i].name, lv, sel, None)] + prog[i + 1:j] + prog[j + 1:]
                        if _rebuild_path(env, merged) is not None:
                            prog = merged
                            changed = True
                            break
                    if changed:
                        break
                if changed:
                    break
            if changed:
                break
        if changed:
            continue
        # 3. Generalize any non-general selector on a 1-object action
        for i, act in enumerate(prog):
            if act.second is not None:
                continue
            cur_rank = GENERAL_SELECTORS.index(act.first) if act.first in GENERAL_SELECTORS else len(GENERAL_SELECTORS)
            for idx, sel in enumerate(GENERAL_SELECTORS[:cur_rank]):
                cand = prog[:i] + [Action(act.name, act.level, sel, None)] + prog[i + 1:]
                if _rebuild_path(env, cand) is not None:
                    prog = cand
                    changed = True
                    break
            if changed:
                break
    rebuilt = _rebuild_path(env, prog)
    return rebuilt if rebuilt is not None else path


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
