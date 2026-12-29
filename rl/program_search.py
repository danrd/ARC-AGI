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
    #: Minimum Description Length score of `path` when solved (lower = more general).
    mdl: float = 0.0

    @property
    def program(self) -> List[Action]:
        return [action for _, action in self.path]


class _Search:
    """What the two have in common: the budget, the positions seen, the best
    path so far."""

    def __init__(self, env: ProgramEnv, steps: Optional[int], seconds: Optional[float],
                 stop_on_solve: bool = True):
        if steps is None and seconds is None:
            raise ValueError("a search needs a budget, in steps or in seconds")
        self.env = env
        self.budget = math.inf if steps is None else steps
        self.limit = math.inf if seconds is None else seconds
        self.stop_on_solve = stop_on_solve
        self._began = time.process_time()
        self.start = env.start()
        self.seen = {position_key(self.start)}
        self._goal_key = None
        self.found = Found(solved=env.solved(self.start))

    @property
    def over(self) -> bool:
        self.found.seconds = time.process_time() - self._began
        if self.stop_on_solve and self.found.solved:
            return True
        return self.found.steps >= self.budget or self.found.seconds >= self.limit

    def try_step(self, path, position, action) -> Optional[Tuple[Position, float]]:
        """The position this step leads to and how close it is, None if it
        leads nowhere new. Counted either way."""
        self.found.steps += 1
        after = self.env.apply(position, action)
        if after is None:
            return None
        key = position_key(after)
        is_known_goal = self._goal_key is not None and key == self._goal_key
        if not (is_known_goal and not self.stop_on_solve):
            if key in self.seen:
                return None
            self.seen.add(key)
        value = 1.0 if is_known_goal else float(np.mean(self.env.closeness(after)))
        solved_now = is_known_goal or (value >= 1.0 - 1e-12 and self.env.solved(after))
        if solved_now and self._goal_key is None:
            self._goal_key = key
        if value > self.found.closeness or (solved_now and not self.found.solved):
            self.found.closeness = value
            self.found.path = [*path, (position, action)]
            self.found.solved = solved_now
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
    """One position held by `progressive_beam_search` / `best_first_search`,
    with its prior-ordered step iterator resumed across widening rounds without
    repeating a step, and its cached `NodePrior` so the network is never queried
    twice for the same position."""

    __slots__ = ("path", "position", "value", "score", "steps_iter", "expanded", "exhausted", "prior")

    def __init__(self, path, position: Position, value: float, score: float, prior=None):
        self.path = path
        self.position = position
        self.value = value
        self.score = score
        self.steps_iter: Optional[Iterator[Action]] = None
        self.expanded = 0
        self.exhausted = False
        self.prior = prior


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
                        if entry.prior is None:
                            entry.prior = prior_fn(env, entry.position)
                        entry.steps_iter = _by_prior(env, entry.position, entry.prior, rng)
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
                        child_prior = None
                        if prior_fn is not None and value_weight > 0.0:
                            child_prior = prior_fn(env, pos)
                            rank_score = (1.0 - value_weight) * closeness + value_weight * child_prior.value
                        levels[depth + 1].append(
                            _BeamEntry([*entry.path, (entry.position, action)], pos, closeness, rank_score,
                                       prior=child_prior)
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
    refine_mdl: bool = True,
    refine_threshold: float = 2.5,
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

    When `refine_mdl` is True and the first solved program has MDL above
    `refine_threshold`, spends a brief share of the remaining budget searching
    only shallower / equally short branches for a strictly lower-MDL solution
    instead of stopping at the first overfitted hit.
    """
    rng = np.random.default_rng() if rng is None else rng
    search = _Search(env, steps, seconds, stop_on_solve=not refine_mdl)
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
    best_solved_path: Optional[List[Tuple[Position, Action]]] = None
    best_solved_mdl = math.inf

    def record_solution(cand_path: List[Tuple[Position, Action]]) -> bool:
        """Simplify a solved path, update best by `(mdl, length)`, and tighten
        refinement budget. Returns True if search should stop immediately."""
        nonlocal best_solved_path, best_solved_mdl, depth_limit
        simp = simplify_program(env, cand_path)
        mdl = program_mdl(simp)
        if best_solved_path is None or (mdl, len(simp)) < (best_solved_mdl, len(best_solved_path)):
            best_solved_path = simp
            best_solved_mdl = mdl
            search.found.solved = True
            search.found.closeness = 1.0
            search.found.path = simp
            search.found.mdl = mdl
        if not refine_mdl or best_solved_mdl <= refine_threshold:
            return True
        # Tighten depth limit and reserve at most a short refinement window.
        depth_limit = min(depth_limit, len(best_solved_path))
        elapsed = time.process_time() - search._began
        if math.isfinite(search.limit):
            rem = max(0.0, search.limit - elapsed)
            search.limit = min(search.limit, elapsed + min(1.5, max(0.25, 0.25 * rem)))
        if math.isfinite(search.budget):
            search.budget = min(search.budget, search.found.steps + max(chunk, 1200))
        return False

    def expand_chunk(entry: _BeamEntry, depth: int, chunks_done: int, is_root: bool) -> bool:
        if entry.exhausted or depth >= depth_limit:
            return False
        if entry.steps_iter is None:
            if prior_fn is None:
                entry.steps_iter = _in_order(env, entry.position, None, rng)
            else:
                if entry.prior is None:
                    entry.prior = prior_fn(env, entry.position)
                entry.steps_iter = _by_prior(env, entry.position, entry.prior, rng)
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
            if after is not None and after[1] >= 1.0 - 1e-12 and env.solved(after[0]):
                if record_solution([*entry.path, (entry.position, action)]):
                    return True
                continue
            if search.found.solved and not refine_mdl:
                return True
            if after is not None and depth + 1 < depth_limit:
                pos, closeness = env.shared(after[0]), after[1]
                if closeness <= entry.value + 1e-4:
                    continue
                broken, reg_frac, main_col = _transition_stats(env, entry.position, pos)
                rank = closeness - regression_penalty * reg_frac - depth_penalty * (depth + 1)
                if broken == 0:
                    rank += monotone_bonus
                child_prior = None
                if prior_fn is not None and value_weight > 0.0:
                    child_prior = prior_fn(env, pos)
                    rank = (1.0 - value_weight) * rank + value_weight * child_prior.value
                child = _BeamEntry([*entry.path, (entry.position, action)], pos, closeness, rank, prior=child_prior)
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
        if not is_root and not entry.exhausted and depth < depth_limit:
            next_chunks = chunks_done + 1
            re_prio = entry.score - visit_decay * next_chunks
            heapq.heappush(heap, (-re_prio, next(seq), depth, next_chunks, entry))
        return False

    while (not root_entry.exhausted or heap) and not search.over:
        if not root_entry.exhausted and (not heap or pops % root_every == 0):
            if expand_chunk(root_entry, 0, 0, is_root=True):
                break
        elif heap:
            _, _, depth, chunks_done, entry = heapq.heappop(heap)
            if depth >= depth_limit:
                env.forget(entry.position)
                continue
            if expand_chunk(entry, depth, chunks_done, is_root=False):
                break
        pops += 1
        if len(heap) > max_frontier * 2:
            heap.sort(key=lambda item: item[0])
            for _, _, _, _, dropped in heap[max_frontier:]:
                env.forget(dropped.position)
            del heap[max_frontier:]
            heapq.heapify(heap)
    if search.found.solved:
        if best_solved_path is None:
            search.found.path = simplify_program(env, search.found.path)
            search.found.mdl = program_mdl(search.found.path)
        else:
            search.found.path = best_solved_path
            search.found.mdl = best_solved_mdl
    search.found.seconds = time.process_time() - search._began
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
        first.mdl = program_mdl(first.path)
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
    path = simplify_program(env, winner.path) if winner.solved else winner.path
    return Found(
        solved=winner.solved,
        path=path,
        closeness=winner.closeness,
        steps=first.steps + second.steps,
        seconds=time.process_time() - began,
        mdl=program_mdl(path) if winner.solved else 0.0,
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


#: Intrinsic/topological/frequency selectors (non-positional, non-rank, non-literal)
#: preferred by `simplify_program` and `program_mdl` when compressing or ranking
#: candidate programs (MDL). Ordered from most general to most specific.
GENERAL_SELECTORS: Tuple[str, ...] = (
    "all", "with_hole", "without_hole", "most_holes",
    "fills_its_box", "not_its_box",
    "single_colour", "multi_colour", "many_cells", "single_cell",
    "touching_edge", "not_touching_edge", "horizontal", "vertical",
    "odd_colour", "usual_colour", "rarest_colour", "odd_shape", "usual_shape",
)
_GENERAL_SET = frozenset(GENERAL_SELECTORS)


@lru_cache(maxsize=None)
def selector_mdl(selector: Optional[str]) -> float:
    """Information-theoretic specificity penalty of one selector (lower = more general).

    - `'all'` (unconditional): 0.0
    - intrinsic / topological / frequency properties (`GENERAL_SELECTORS`): 0.25
    - positional / extreme-rank / hardcoded colour or size literals: 0.60
    """
    if selector is None or selector == "all":
        return 0.0
    if selector in _GENERAL_SET:
        return 0.25
    return 0.60


@lru_cache(maxsize=None)
def _action_name_mdl(name: str) -> float:
    """Extra description cost for colour literals hardcoded in an action name."""
    stroke = parse_stroke(name)
    if stroke is not None:
        return 0.15
    _, colours, _ = parse_name(name)
    if not colours:
        return 0.0
    return 0.15 if len(colours) == 1 else 0.35


def action_mdl(action: Action) -> float:
    """Minimum Description Length score of a single program step."""
    return 1.0 + _action_name_mdl(action.name) + selector_mdl(action.first) + selector_mdl(action.second)


def program_mdl(path_or_program: Sequence[Union[Tuple[Position, Action], Action]]) -> float:
    """Total MDL complexity of a program (or `(position, action)` path)."""
    total = 0.0
    for item in path_or_program:
        act = item[1] if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], Action) else item
        total += action_mdl(act)
    return round(total, 4)


def generalization_stats(env: ProgramEnv, path: Sequence[Tuple[Position, Action]]) -> Dict[str, float]:
    """Train-only structural generalization diagnostics for a solved program.

    Measures:
    - `mdl`: total description length (`program_mdl`)
    - `steps`: program length
    - `brittle_selectors`: count of non-general (positional/rank/literal) selectors
    - `noop_pairs`: count of `(step, train_pair)` where the step changed 0 cells
      (a signature of pair-specific patching when > 0 on multi-step programs)
    - `regressive_steps`: count of steps that break previously correct cells on any pair
    """
    n_pairs = len(env.inputs)
    brittle = 0
    noop_pairs = 0
    regressive_steps = 0
    pos = env.start()
    for _, act in path:
        if act.first not in _GENERAL_SET:
            brittle += 1
        if act.second is not None and act.second not in _GENERAL_SET:
            brittle += 1
        nxt = env.apply(pos, act)
        if nxt is None:
            noop_pairs += n_pairs
            continue
        step_regressed = False
        for sc_b, sc_a, tgt in zip(pos, nxt, env.targets):
            if np.array_equal(sc_b.grid, sc_a.grid):
                noop_pairs += 1
            elif ((sc_b.grid == tgt) & (sc_a.grid != tgt)).any():
                step_regressed = True
        if step_regressed:
            regressive_steps += 1
        pos = nxt
    return {
        "mdl": program_mdl(path),
        "steps": float(len(path)),
        "brittle_selectors": float(brittle),
        "noop_pairs": float(noop_pairs),
        "regressive_steps": float(regressive_steps),
    }


def lopo_consistency(
    env: ProgramEnv,
    path: Sequence[Tuple[Position, Action]],
    limit: int = 120,
    mdl_beta: float = 1.0,
) -> float:
    """Leave-One-Pair-Out (LOPO) generalization score in `[0.0, 1.0]`.

    For each training pair `k`, drops pair `k`, finds all MDL-weighted
    synonyms of `path` that agree on the remaining `P - 1` pairs, and checks
    whether their top Solomonoff/MDL prediction reproduces the held-out target
    `env.targets[k]`. Fast (~ms, zero search) and strictly train-only: brittle
    selectors (`right`, `bottom`, `smallest`) that only fit by coincidence are
    outvoted by simpler synonyms on the held-out pair, lowering the score.
    """
    n_pairs = len(env.inputs)
    if not path or n_pairs < 2:
        return 1.0
    prog = [act for _, act in path]
    used_names = list(dict.fromkeys(act.name for act in prog))
    has_regions = any(act.level not in (1, 2, 3) for act in prog)
    hits = 0
    for k in range(n_pairs):
        sub_pairs = [(env.inputs[i], env.targets[i]) for i in range(n_pairs) if i != k]
        sub_env = ProgramEnv(
            sub_pairs,
            names=used_names,
            max_steps=max(len(prog), 1),
            regions=has_regions,
            copies=True,
            reuse=False,
        )
        sub_path = _rebuild_path(sub_env, prog)
        if sub_path is None:
            continue
        preds = answers(sub_env, sub_path, env.inputs[k], limit=limit, mdl_beta=mdl_beta)
        if preds and np.array_equal(preds[0], env.targets[k]):
            hits += 1
    return hits / n_pairs


def _transform_brittle(transform: Optional[str]) -> Tuple[int, float]:
    """Return `(is_brittle, extra_mdl)` for a shape pre/post-transform name."""
    if transform is None or transform == "identity":
        return 0, 0.0
    if not transform.startswith("crop_"):
        return 0, 0.5
    parts = transform.split(":", 2)
    if len(parts) == 3:
        s_mdl = selector_mdl(parts[2])
        return (1 if parts[2] not in _GENERAL_SET else 0), 0.75 + s_mdl
    return 0, 0.5


def is_general_program(
    env: ProgramEnv,
    path: Sequence[Tuple[Position, Action]],
    transform: Optional[str] = None,
    post_transform: Optional[str] = None,
    max_mdl: float = 5.1,
    min_lopo: float = 0.5,
) -> Tuple[bool, Dict[str, float]]:
    """Train-only anti-overfitting gate combining structural MDL, per-pair
    activity (`noop_pairs`), selector generality (`brittle_selectors`, including
    shape pre/post-transform selectors), and LOPO consistency.

    Validated on ARC-1 training (0/82 true positives lost, 5/15 false positives
    rejected) and transfers zero-shot to ARC-1 eval (29/30 = 96.7% @1) and
    ARC-2 eval (0 false positives):
    - Rejects per-example memorization where a program relies on BOTH a brittle
      (positional/rank/literal) selector AND a step that is a no-op on at least
      one training pair (`brittle_selectors >= 1 and noop_pairs >= 1`).
    - Rejects extreme-complexity non-universal patches (`mdl > max_mdl` with
      `noop_pairs >= 6`, or `mdl > max_mdl` with `brittle_selectors >= 2` that
      fail LOPO).
    """
    stats = generalization_stats(env, path)
    tb1, tm1 = _transform_brittle(transform)
    tb2, tm2 = _transform_brittle(post_transform)
    stats["brittle_selectors"] = float(stats["brittle_selectors"] + tb1 + tb2)
    stats["mdl"] = round(stats["mdl"] + tm1 + tm2, 4)
    brittle = stats["brittle_selectors"]
    noops = stats["noop_pairs"]
    mdl = stats["mdl"]

    if brittle >= 1 and noops >= 1:
        stats["lopo"] = round(lopo_consistency(env, path), 4)
        return False, stats
    if mdl > max_mdl and noops >= 6:
        stats["lopo"] = round(lopo_consistency(env, path), 4)
        return False, stats
    if stats["steps"] <= 1 or mdl <= 3.0 or (brittle == 0 and noops == 0):
        stats["lopo"] = 1.0
        return True, stats
    lopo = lopo_consistency(env, path)
    stats["lopo"] = round(lopo, 4)
    if mdl > max_mdl and brittle >= 2 and lopo < 1.0:
        return False, stats
    if lopo < min_lopo and brittle >= 1:
        return False, stats
    return True, stats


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
       general selector that still closes every training pair (for both 1-object
       and 2-object actions).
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
        # 3. Generalize any non-general (or more specific) selector on 1- and 2-object actions
        for i, act in enumerate(prog):
            cur_rank = GENERAL_SELECTORS.index(act.first) if act.first in _GENERAL_SET else len(GENERAL_SELECTORS)
            for sel in GENERAL_SELECTORS[:cur_rank]:
                cand = prog[:i] + [Action(act.name, act.level, sel, act.second)] + prog[i + 1:]
                if _rebuild_path(env, cand) is not None:
                    prog = cand
                    changed = True
                    break
            if changed:
                break
            if act.second is not None:
                cur2 = GENERAL_SELECTORS.index(act.second) if act.second in _GENERAL_SET else len(GENERAL_SELECTORS)
                for sel2 in GENERAL_SELECTORS[:cur2]:
                    cand = prog[:i] + [Action(act.name, act.level, act.first, sel2)] + prog[i + 1:]
                    if _rebuild_path(env, cand) is not None:
                        prog = cand
                        changed = True
                        break
                if changed:
                    break
    rebuilt = _rebuild_path(env, prog)
    return rebuilt if rebuilt is not None else path


def answers(env: ProgramEnv, path, grid, limit: int = 200, mdl_beta: float = 1.0) -> List[np.ndarray]:
    """What a found program makes of a new grid, the likeliest first.

    A step was tried in one wording and others meant the same on the training
    grids; where they part on this one there is more than one answer, ranked by
    Solomonoff / MDL-weighted voting (`exp(-mdl_beta * program_mdl)`), with each
    step's synonyms ordered simplest-first so general selectors are never cut
    off by `limit`.
    """
    said: Dict[bytes, float] = {}
    grids: Dict[bytes, np.ndarray] = {}
    step_syns = [
        sorted(env.synonyms(*step), key=lambda act: (action_mdl(act), act != step[1]))
        for step in path
    ]
    for program in itertools.islice(itertools.product(*step_syns), limit):
        after = env.run(program, grid)
        if after is not None:
            key = after.tobytes()
            weight = math.exp(-mdl_beta * program_mdl(program)) if mdl_beta > 0.0 else 1.0
            said[key] = said.get(key, 0.0) + weight
            grids[key] = after
    return [grids[key] for key, _ in sorted(said.items(), key=lambda item: -item[1])]
