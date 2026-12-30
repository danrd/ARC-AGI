"""A whole-grid transformation, then the cell rule search: the rule explains what the rearrangement leaves.

For every transformation of symbolic.grid_transforms that gives each training input the shape of its output (and applies
to the test input), the cell rules are searched on the pairs (transformed input, output). The identity is one of them,
so a task the plain search solves is still found. A transformation is one more thing to have guessed from the examples,
so a rule behind one is ranked as `PENALTY` longer per transform step than the same rule without it.

`verify_candidate_loo` / `checked_candidates` apply strict Leave-One-Out generalization verification (matching
`symbolic.symbolic_module.checked_solve`): re-searching the rule on every `(P - 1)` subset of training pairs and
requiring the held-out pair to be reproduced exactly.
"""
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from symbolic import rule_search
from symbolic.grid_transforms import ALL_TRANSFORMS, D4_NAMES, TRANSFORMS, transformed

#: What each transformation step adds to the length of the rule behind it.
PENALTY = 1.0


@dataclass
class Candidate:
    transform: str
    feature_set: str
    rules: list
    test_input: np.ndarray
    loo_rate: Optional[float] = None

    @property
    def transform_penalty(self) -> float:
        if self.transform == "identity":
            return 0.0
        return PENALTY * (self.transform.count("->") + 1)

    @property
    def cost(self) -> float:
        return self.rules[0].cost + self.transform_penalty


def reachable(
    train,
    test_input,
    extended: bool = False,
    compose_d4: bool = False,
    extra_names: Sequence[str] = (),
):
    """[(name, pairs, test input)] of every transformation that gives each training input the shape of its output and
    applies to the test input, deduplicated by the transformed training grids (the identity first).

    - `extended=True` searches the full shared Core Knowledge registry (`ALL_TRANSFORMS`).
    - `compose_d4=True` also considers 2-step `base->d4` compositions for shape-changing base transforms.
    - `extra_names` allows injecting verified macro compositions (e.g. from `MacroBank`).
    """
    inputs = [np.asarray(p["input"]) for p in train]
    outputs = [np.asarray(p["output"]) for p in train]
    test_arr = np.asarray(test_input)
    base_pool = list(ALL_TRANSFORMS if extended else TRANSFORMS)
    for name in extra_names:
        if name not in base_pool:
            base_pool.append(name)

    out = []
    seen_keys = set()

    def try_register(name: str, moved_tr: List[np.ndarray], moved_te: Optional[np.ndarray]):
        if moved_te is None or any(m is None or m.shape != o.shape for m, o in zip(moved_tr, outputs)):
            return
        key = tuple((m.shape, m.tobytes()) for m in moved_tr)
        if key in seen_keys:
            return
        seen_keys.add(key)
        out.append((name, [{"input": m, "output": o} for m, o in zip(moved_tr, outputs)], moved_te))

    # 1. Single-step transforms (and any pre-supplied macros)
    d4_set = set(D4_NAMES)
    shape_bases = []
    for name in base_pool:
        moved = [transformed(name, g) for g in inputs]
        test = transformed(name, test_arr)
        try_register(name, moved, test)
        if compose_d4 and name != "identity" and name not in d4_set and "->" not in name:
            if test is not None and all(m is not None for m in moved):
                # Only compose with D4 if the base transform's rotated/flipped shape could match outputs.
                if all(m.shape == o.shape or m.shape[::-1] == o.shape for m, o in zip(moved, outputs)):
                    shape_bases.append((name, moved, test))

    # 2. 2-step `base->D4` compositions (zero new primitives; pure Core Knowledge composition)
    if compose_d4:
        for base_name, base_tr, base_te in shape_bases:
            for d4 in D4_NAMES:
                moved = [transformed(d4, m) for m in base_tr]
                test = transformed(d4, base_te)
                try_register(f"{base_name}->{d4}", moved, test)

    return out


def candidates(
    train,
    test_input,
    feature_sets: Sequence[str] = ("core", "rich"),
    seconds: Optional[float] = None,
    clock=time.time,
    extended: bool = False,
    compose_d4: bool = False,
    extra_names: Sequence[str] = (),
) -> List[Candidate]:
    """Every transformation with a rule that reproduces all the pairs, cheapest first. `seconds` is how long the
    searches may take altogether: when it is spent the transformations not tried yet are left out."""
    started, found = clock(), []
    deadline = None if seconds is None else started + seconds
    pass_deadline = deadline is not None and clock is time.time
    for name, pairs, test in reachable(
        train, test_input, extended=extended, compose_d4=compose_d4, extra_names=extra_names,
    ):
        if deadline is not None and clock() > deadline:
            break
        for feature_set in feature_sets:
            if pass_deadline:
                if time.time() > deadline:
                    break
                rules = rule_search.search(pairs, feature_set, deadline=deadline)
            else:
                rules = rule_search.search(pairs, feature_set)
            if rules:
                found.append(Candidate(name, feature_set, rules, test))
                break
    return sorted(found, key=lambda c: c.cost)


def verify_candidate_loo(
    candidate: Candidate,
    train,
    deadline: Optional[float] = None,
    min_rate: float = 1.0,
) -> Tuple[bool, float]:
    """Strict Leave-One-Out generalization check on `train` (no test target read).

    For each training pair `k`, drops pair `k`, re-runs `rule_search.search` on
    the remaining `P - 1` transformed pairs, and checks whether the top induced
    rule reproduces the held-out pair `k` exactly. Pure 0-change transforms
    (`change == ()`, e.g. `dedup_both` matching every pair outright) pass with
    1.0 automatically when `P >= 2`.
    """
    n = len(train)
    if n < 2:
        return False, 0.0
    t_pairs = []
    for p in train:
        m = transformed(candidate.transform, p["input"])
        o = np.asarray(p["output"])
        if m is None or m.shape != o.shape:
            return False, 0.0
        t_pairs.append({"input": m, "output": o})
    # Pure whole-grid transform that closes every training pair with 0 cell changes:
    if candidate.rules and candidate.rules[0].change == ():
        return True, 1.0
    hits = 0
    for k in range(n):
        if deadline is not None and time.time() > deadline:
            return False, hits / n
        sub = t_pairs[:k] + t_pairs[k + 1:]
        sub_rules = rule_search.search(sub, candidate.feature_set, deadline=deadline)
        if not sub_rules:
            continue
        pred = sub_rules[0].apply(t_pairs[k]["input"])
        if pred.shape == t_pairs[k]["output"].shape and np.array_equal(pred, t_pairs[k]["output"]):
            hits += 1
    rate = hits / n
    return rate >= min_rate - 1e-9, round(rate, 4)


def checked_candidates(
    train,
    test_input,
    feature_sets: Sequence[str] = ("core", "rich", "rich_ext"),
    seconds: Optional[float] = None,
    clock=time.time,
    extended: bool = True,
    compose_d4: bool = True,
    extra_names: Sequence[str] = (),
    min_loo_rate: float = 1.0,
) -> List[Candidate]:
    """Like `candidates`, keeping only rules that pass Leave-One-Out generalization
    verification on the training pairs (`verify_candidate_loo`), sorted cheapest first."""
    started = clock()
    deadline = None if seconds is None else started + seconds
    raw = candidates(
        train, test_input, feature_sets=feature_sets, seconds=seconds, clock=clock,
        extended=extended, compose_d4=compose_d4, extra_names=extra_names,
    )
    verified: List[Candidate] = []
    for cand in raw:
        if deadline is not None and clock() > deadline:
            break
        ok, rate = verify_candidate_loo(cand, train, deadline=deadline, min_rate=min_loo_rate)
        cand.loo_rate = rate
        if ok:
            verified.append(cand)
    return sorted(verified, key=lambda c: (-float(c.loo_rate or 0.0), c.cost))


def attempts(found: Sequence[Candidate], tries: int = 2) -> List[np.ndarray]:
    """The first `tries` different outputs, taking the rules of all the candidates by their length with the
    transformation counted in."""
    ranked = sorted(((c.transform_penalty + r.cost, i, r, c) for i, c in enumerate(found) for r in c.rules),
                    key=lambda item: item[:2])
    out = []
    for _, _, rule, candidate in ranked:
        guess = rule.apply(candidate.test_input)
        if not any(g.shape == guess.shape and np.array_equal(g, guess) for g in out):
            out.append(guess)
        if len(out) == tries:
            break
    return out
