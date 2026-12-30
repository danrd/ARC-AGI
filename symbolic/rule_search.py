"""The shortest cell rule that turns every training input into its output, found by search rather than grown greedily.

The feature probe's decision tree showed which cell features carry a coordinate task's rule to its test (7 of 23 on
the right ones, none on position); RL on the same features solved none. A greedy tree is still a poor solver: it takes
the split that is best at one step, so a spurious one - "the box is at most 3 high" - can win over the rule, and among
the many rules that fit two or three pairs it has no way to prefer the plain one. This enumerates the rules instead,
shortest first, and keeps the ones that reproduce every training pair exactly:

    which cells change   a formula over atoms ("nearest_left == red", "distance_up <= 2"): one atom, a conjunction of
                         up to three, or a disjunction of up to three conjunctions of up to two
    what they become     one label for all of them - a colour, or a role such as "the colour of the nearest cell to
                         the left" - or two labels with a condition between them, or one colour per group

A rule is scored by its length (atoms, and a threshold costs a little more than an equality), the shortest first, and
the two shortest that give different test outputs are the two attempts ARC allows. Only tasks whose outputs keep their
inputs' shape, and where each cell follows from its own features, can be solved this way.
"""
import itertools
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from symbolic.cell_features import cell_features

#: Popcount lookup table for packed uint8 bitsets (8x less RAM and ~10-20x faster than bool masks).
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

#: How many of the shortest rules for "which cells change" and for "what they become" are combined.
KEEP = 12
#: A threshold reads more into the examples than an equality does: it costs this much more in a rule's length.
THRESHOLD_COST = 0.25
#: Conditions that compare two colour features of the cell ("colour == mirror_both") besides those that compare one with
#: a value; off by default, for the features in RELATIONAL below.
RELATIONAL = False
#: The colour features the relational conditions are made from: the cell, its neighbours and nearest colours, and its
#: mirror images. All pairs of more than these would be the product of two hundred features with each other.
RELATIONAL_FEATURES = ("colour", "next_left", "next_right", "next_up", "next_down", "nearest_left", "nearest_right",
                       "nearest_up", "nearest_down", "mirror_left_right", "mirror_up_down", "mirror_both",
                       "mirror_diagonal", "box_mirror_lr", "box_mirror_ud", "box_mirror_both", "turn_90",
                       "turn_270", "turn_anti")
#: How many terms (and how many supersets) the formulas for "which cells change" are built from.
WIDE = 400
SUPERSET_CAP = 120


@dataclass(frozen=True)
class Atom:
    """One condition on one feature of a cell: equal to a value, at most a value, or more than it."""
    feature: str
    op: str            # "==", "!=" (colours: "nearest_left != none"), "<=", ">", "==f" and "!=f" (against `other`)
    value: int
    other: str = ""

    def holds(self, column, other=None):
        if self.op == "==f":
            return column == other
        if self.op == "!=f":
            return column != other
        if self.op == "==":
            return column == self.value
        if self.op == "!=":
            return column != self.value
        if self.op == "<=":
            return column <= self.value
        return column > self.value

    @property
    def cost(self):
        return 1.0 if self.op in ("==", "!=", "==f", "!=f") else 1.0 + THRESHOLD_COST

    def __str__(self):
        return f"{self.feature} {self.op} {self.other if self.other else self.value}"


def table(grids, feature_set):
    """(cells, features) matrix over every cell of the grids, the feature names, and which of them are colours."""
    blocks, names, colours = [], None, None
    for grid in grids:
        features, colours = cell_features(np.asarray(grid), feature_set)
        names = sorted(features)
        blocks.append(np.stack([features[name].ravel() for name in names], axis=1))
    return np.concatenate(blocks), names, colours


def atoms(x, names, colours):
    """Every distinct condition the training cells can tell apart, the cheapest description of each mask kept: an
    equality on every value of a colour or of a feature with two values, a threshold between the values of any other.
    Returns the atoms and their (atoms, cells) masks."""
    found, masks, seen = [], [], set()

    def add(atom, mask):
        if mask.all() or not mask.any():
            return
        key = np.packbits(mask).tobytes()
        if key in seen:
            return
        seen.add(key)
        found.append(atom)
        masks.append(mask)

    for j, name in enumerate(names):
        column = x[:, j]
        values = np.unique(column)
        if name in colours or len(values) <= 2:
            for value in values:
                add(Atom(name, "==", int(value)), column == value)
        if name in colours:
            for value in values:
                add(Atom(name, "!=", int(value)), column != value)
    if RELATIONAL:
        usable = [j for j, name in enumerate(names) if name in RELATIONAL_FEATURES and name in colours]
        for a, b in itertools.combinations(usable, 2):
            same = x[:, a] == x[:, b]
            add(Atom(names[a], "==f", 0, names[b]), same)
            add(Atom(names[a], "!=f", 0, names[b]), ~same)
    for j, name in enumerate(names):
        if name in colours:
            continue
        column = x[:, j]
        values = np.unique(column)
        if len(values) <= 2:
            continue
        for value in values[:-1]:
            add(Atom(name, "<=", int(value)), column <= value)
            add(Atom(name, ">", int(value)), column > value)
    return found, (np.array(masks) if masks else np.zeros((0, len(x)), dtype=bool))


# ---------------------------------------------------------------------------
# which cells change
# ---------------------------------------------------------------------------

def term_cost(term, found):
    return sum(found[i].cost for i in term)


def _pack_masks(masks: np.ndarray) -> np.ndarray:
    """Pack an `(atoms, cells)` boolean array into `(atoms, ceil(cells/8))` uint8 bitsets."""
    if masks.size == 0:
        return np.zeros((masks.shape[0], 0), dtype=np.uint8)
    return np.packbits(masks, axis=1)


def formulas_for(target, found, masks, keep=None, wide=None, superset_cap=None,
                 deadline: Optional[float] = None, clock=time.time):
    """The cheapest formulas in disjunctive form (tuples of terms, a term a tuple of atom indices) that are true on
    exactly the `target` cells: a single atom, a conjunction of two or three, or a disjunction of two or three
    conjunctions of at most two. Returns [(cost, formula)], cheapest first."""
    keep = KEEP if keep is None else keep
    wide = WIDE if wide is None else wide
    superset_cap = SUPERSET_CAP if superset_cap is None else superset_cap
    found_rules = []
    if not target.any():
        return [(0.0, ())]                                     # nothing changes
    if len(masks) == 0:
        return []
    n_target = int(target.sum())
    in_bits = _pack_masks(masks[:, target])
    out_bits = _pack_masks(masks[:, ~target])
    has_out = out_bits.shape[1] > 0
    inside = _POPCOUNT[in_bits].sum(axis=1, dtype=np.int32)
    outside = _POPCOUNT[out_bits].sum(axis=1, dtype=np.int32) if has_out else np.zeros(len(masks), dtype=np.int32)

    # Single atoms and pure atoms (true on target cells only).
    for i in np.nonzero((inside == n_target) & (outside == 0))[0]:
        found_rules.append((found[i].cost, ((int(i),),)))

    # Deduplicate pure terms by their covered subset of `target` (packed `in_bits`),
    # keeping only the cheapest term per distinct mask and bounding peak memory to O(wide).
    pure_by_mask: Dict[bytes, Tuple[int, float, tuple, np.ndarray]] = {}
    pure_cap = max(wide * 8, 2048)

    def add_pure(term: tuple, cost: float, cov: int, bits_1d: np.ndarray):
        key = bits_1d.tobytes()
        prev = pure_by_mask.get(key)
        if prev is None or (cost, term) < (prev[1], prev[2]):
            # Copy the tiny 1D packed slice so the parent 2D batch array can be freed immediately.
            pure_by_mask[key] = (cov, cost, term, bits_1d.copy())

    def prune_pure():
        if len(pure_by_mask) > pure_cap:
            top = sorted(pure_by_mask.items(), key=lambda kv: (-kv[1][0], kv[1][1], kv[1][2]))[:wide * 4]
            pure_by_mask.clear()
            pure_by_mask.update(top)

    for i in np.nonzero((outside == 0) & (inside > 0))[0]:
        term = (int(i),)
        add_pure(term, found[i].cost, int(inside[i]), in_bits[i])

    # Conjunctions of two: both atoms hold on every target cell (supersets), or the pair is pure.
    candidates = np.nonzero(inside > 0)[0]
    supersets = np.nonzero(inside == n_target)[0]
    supersets = supersets[np.argsort(outside[supersets])][:superset_cap]
    atom_costs = [a.cost for a in found]
    for idx, a in enumerate(candidates):
        if deadline is not None and (idx & 63) == 0 and clock() > deadline:
            break
        rest = candidates[idx + 1:]
        if len(rest) == 0:
            break
        if has_out:
            pure_rel = np.nonzero(~(out_bits[a] & out_bits[rest]).any(axis=1))[0]
            if len(pure_rel) == 0:
                continue
            b_ids = rest[pure_rel]
        else:
            b_ids = rest
        in_and = in_bits[a] & in_bits[b_ids]
        cover = _POPCOUNT[in_and].sum(axis=1, dtype=np.int32)
        pos_rel = np.nonzero(cover > 0)[0]
        if len(pos_rel) == 0:
            continue
        a_int = int(a)
        a_cost = atom_costs[a_int]
        for k in pos_rel:
            b_int = int(b_ids[k])
            term = (a_int, b_int)
            cost = a_cost + atom_costs[b_int]
            cov = int(cover[k])
            if cov == n_target:
                found_rules.append((cost, (term,)))
            add_pure(term, cost, cov, in_and[k])
        if len(pure_by_mask) > pure_cap:
            prune_pure()

    # Conjunctions of three supersets.
    if has_out and len(supersets) >= 3:
        for i in range(len(supersets)):
            if deadline is not None and (i & 15) == 0 and clock() > deadline:
                break
            a = supersets[i]
            a_int = int(a)
            for j in range(i + 1, len(supersets)):
                b = supersets[j]
                ab_out = out_bits[a] & out_bits[b]
                if not ab_out.any():
                    continue
                rest_sup = supersets[j + 1:]
                if len(rest_sup) == 0:
                    continue
                for k in np.nonzero(~(ab_out & out_bits[rest_sup]).any(axis=1))[0]:
                    c_int = int(rest_sup[k])
                    term = (a_int, int(b), c_int)
                    found_rules.append((atom_costs[a_int] + atom_costs[int(b)] + atom_costs[c_int], (term,)))

    # Disjunctions of two or three pure terms.
    pure_terms = sorted(pure_by_mask.values(), key=lambda item: (-item[0], item[1], item[2]))[:wide]
    if pure_terms and (deadline is None or clock() <= deadline):
        cover_bits = np.stack([item[3] for item in pure_terms], axis=0)
        for i in range(len(pure_terms)):
            if deadline is not None and (i & 31) == 0 and clock() > deadline:
                break
            if i + 1 >= len(pure_terms):
                break
            union = cover_bits[i] | cover_bits[i + 1:]
            for k in np.nonzero(_POPCOUNT[union].sum(axis=1, dtype=np.int32) == n_target)[0]:
                j = i + 1 + int(k)
                rule = (pure_terms[i][2], pure_terms[j][2])
                found_rules.append((pure_terms[i][1] + pure_terms[j][1], rule))
        small_n = min(len(pure_terms), 80)
        small = cover_bits[:small_n]
        for i in range(small_n):
            if deadline is not None and (i & 7) == 0 and clock() > deadline:
                break
            for j in range(i + 1, small_n):
                union = small[i] | small[j]
                if int(_POPCOUNT[union].sum(dtype=np.int32)) == n_target:
                    continue
                if j + 1 >= small_n:
                    continue
                rest = union | small[j + 1:]
                for k in np.nonzero(_POPCOUNT[rest].sum(axis=1, dtype=np.int32) == n_target)[0]:
                    m = j + 1 + int(k)
                    rule = (pure_terms[i][2], pure_terms[j][2], pure_terms[m][2])
                    found_rules.append((pure_terms[i][1] + pure_terms[j][1] + pure_terms[m][1], rule))
    return cheapest(found_rules, keep)


def cheapest(rules, keep):
    """The `keep` cheapest distinct rules."""
    out, seen = [], set()
    for cost, rule in sorted(rules, key=lambda item: (item[0], str(item[1]))):
        if rule in seen:
            continue
        seen.add(rule)
        out.append((cost, rule))
        if len(out) == keep:
            break
    return out


def holds(formula, found, x, names):
    """Where a formula is true on the cells of `x`, a table over `names`."""
    result = np.zeros(len(x), dtype=bool)
    for term in formula:
        part = np.ones(len(x), dtype=bool)
        for i in term:
            atom = found[i]
            part &= atom.holds(x[:, names.index(atom.feature)], x[:, names.index(atom.other)] if atom.other else None)
        result |= part
    return result


# ---------------------------------------------------------------------------
# what they become
# ---------------------------------------------------------------------------

def label_candidates(x, names, colours, targets):
    """label -> (cells) mask of the changed cells the label gives the right colour: "abs:<c>" for a colour, and
    "src:<feature>" for each colour feature holding the new colour there."""
    out = {f"abs:{c}": targets == c for c in np.unique(targets)}
    for name in sorted(colours):
        mask = x[:, names.index(name)] == targets
        if mask.any():
            out[f"src:{name}"] = mask
    return out


#: Tiny MDL tie-breaker favouring colour-invariant role labels (`src:feature`)
#: over hardcoded colour literals (`abs:<c>`), so rules transfer to test grids
#: with unseen or permuted colour palettes.
ABS_LABEL_COST = 0.05


def label_cost(label):
    """0.0 for a relational colour role (`src:`), `ABS_LABEL_COST` for a literal colour (`abs:`)."""
    return ABS_LABEL_COST if label.startswith("abs:") else 0.0


def colour_models(x, names, colours, targets, found, masks, keep=None,
                  deadline: Optional[float] = None, clock=time.time):
    """The cheapest ways to give the changed cells (`x`, `targets` restricted to them) their colours: one label for
    all; two labels split by a term of one or two atoms; or one colour per group, each group but the largest picked
    out by a term. A model is a list of (term or None, label), read in order, the last with no condition."""
    keep = KEEP if keep is None else keep
    models = []
    allowed = label_candidates(x, names, colours, targets)
    for label, mask in allowed.items():
        if mask.all():
            models.append((label_cost(label), [(None, label)]))
    if models:
        return cheapest_models(models, keep)
    if len(masks) == 0:
        return []
    res_bits = _pack_masks(masks)
    res_counts = _POPCOUNT[res_bits].sum(axis=1, dtype=np.int32)
    # Two labels: cells where the term holds take the first.
    allowed_items = list(allowed.items())
    not_allowed_bits = {lbl: _pack_masks((~m)[None, :])[0] for lbl, m in allowed_items}
    for first, a1 in allowed_items:
        if deadline is not None and clock() > deadline:
            break
        not_a1_b = not_allowed_bits[first]
        for second, a2 in allowed_items:
            if first == second or not (a1 | a2).all():
                continue
            must = ~a2                                         # these can only be the first
            if not must.any():
                continue
            must_b = not_allowed_bits[second]
            n_must = int(must.sum())
            has_must = _POPCOUNT[res_bits & must_b].sum(axis=1, dtype=np.int32) == n_must
            no_bad = ~(res_bits & not_a1_b).any(axis=1)
            fits = has_must & no_bad
            lbl_extra = label_cost(first) + label_cost(second)
            for i in np.nonzero(fits)[0]:
                models.append((found[i].cost + lbl_extra, [(((int(i),),), first), (None, second)]))
            supers = np.nonzero(has_must)[0][:150]
            if len(supers) >= 2:
                sup_bad = res_bits[supers] & not_a1_b
                for i in range(len(supers)):
                    a = int(supers[i])
                    rest_bad = sup_bad[i] & sup_bad[i + 1:]
                    for k in np.nonzero(~rest_bad.any(axis=1))[0]:
                        b = int(supers[i + 1 + int(k)])
                        term = (a, b)
                        models.append((term_cost(term, found) + lbl_extra, [((term,), first), (None, second)]))
    # Three labels: a first one where an atom holds, then two split by another atom (single atoms only), e.g. the
    # nearest colour on the left, on the right, and a colour of its own between them.
    if len(models) < keep and (deadline is None or clock() <= deadline):
        for first, a1 in allowed_items:
            if deadline is not None and clock() > deadline:
                break
            pure = np.nonzero(~(res_bits & not_allowed_bits[first]).any(axis=1) & (res_counts > 0))[0]
            pure = pure[np.argsort(-res_counts[pure])][:30]
            for i in pure:
                if deadline is not None and clock() > deadline:
                    break
                left = ~masks[i]
                left_b = _pack_masks(left[None, :])[0]
                for second, a2 in allowed_items:
                    if second == first:
                        continue
                    left_not_a2_b = left_b & not_allowed_bits[second]
                    no_bad2 = ~(res_bits & left_not_a2_b).any(axis=1)
                    if not no_bad2.any():
                        continue
                    for third, a3 in allowed_items:
                        if third in (first, second) or not (left <= (a2 | a3)).all():
                            continue
                        must_b = left_b & not_allowed_bits[third]
                        n_must = int(_POPCOUNT[must_b].sum(dtype=np.int32))
                        fits = no_bad2 & (_POPCOUNT[res_bits & must_b].sum(axis=1, dtype=np.int32) == n_must)
                        for j in np.nonzero(fits)[0][:3]:
                            models.append((found[i].cost + found[j].cost,
                                           [(((int(i),),), first), (((int(j),),), second), (None, third)]))
    # One colour per group (the colours themselves), each group but the largest picked out exactly by a term.
    colours_here, counts = np.unique(targets, return_counts=True)
    if 2 <= len(colours_here) <= 4 and (deadline is None or clock() <= deadline):
        order = np.argsort(-counts)
        rest_colour = colours_here[order[0]]
        steps, total = [], 0.0
        for c in colours_here[order[1:]]:
            group = targets == c
            rules = formulas_for(group, found, masks, keep=1, deadline=deadline, clock=clock)
            if not rules:
                steps = None
                break
            total += rules[0][0]
            steps.append((rules[0][1], f"abs:{c}"))
        if steps is not None:
            models.append((total, steps + [(None, f"abs:{rest_colour}")]))
    return cheapest_models(models, keep)


def cheapest_models(models, keep):
    out, seen = [], set()
    for cost, model in sorted(models, key=lambda item: (item[0], str(item[1]))):
        key = str(model)
        if key not in seen:
            seen.add(key)
            out.append((cost, model))
        if len(out) == keep:
            break
    return out


def paint(model, found, x, names):
    """The colours a model gives cells (rows of `x`)."""
    out = np.full(len(x), -1)
    left = np.ones(len(x), dtype=bool)
    for condition, label in model:
        where = left.copy() if condition is None else left & holds(condition, found, x, names)
        kind, what = label.split(":", 1)
        out[where] = int(what) if kind == "abs" else x[where, names.index(what)]
        left &= ~where
    return out


# ---------------------------------------------------------------------------
# the whole rule
# ---------------------------------------------------------------------------

@dataclass
class Rule:
    cost: float
    change: tuple
    colour: list
    found: list
    names: list
    feature_set: str

    def apply(self, grid):
        grid = np.asarray(grid)
        x, names, _ = table([grid], self.feature_set)
        will = holds(self.change, self.found, x, names)
        out = grid.ravel().copy()
        if will.any():
            out[will] = paint(self.colour, self.found, x[will], names)
        return out.reshape(grid.shape)

    def describe(self):
        def term(t):
            return " and ".join(str(self.found[i]) for i in t)
        change = " or ".join(f"({term(t)})" for t in self.change) or "nothing"
        colour = "; ".join(f"{'otherwise' if c is None else ' or '.join(term(t) for t in c)} -> {label}"
                           for c, label in self.colour)
        return f"change where {change}; {colour}"


def search(train, feature_set="core", keep=None, deadline: Optional[float] = None, clock=time.time) -> List[Rule]:
    """The rules that reproduce every training pair, cheapest first. Empty when the pairs change shape, when a
    cell's change does not follow from its features, or when no rule short enough is found."""
    keep = KEEP if keep is None else keep
    inputs = [np.asarray(p["input"]) for p in train]
    outputs = [np.asarray(p["output"]) for p in train]
    if any(i.shape != o.shape for i, o in zip(inputs, outputs)):
        return []
    x, names, colours = table(inputs, feature_set)
    before = np.concatenate([g.ravel() for g in inputs])
    after = np.concatenate([g.ravel() for g in outputs])
    changed = after != before
    found, masks = atoms(x, names, colours)
    change_formulas = formulas_for(changed, found, masks, keep, deadline=deadline, clock=clock)
    if not change_formulas:
        return []
    rules = []
    if not changed.any():
        for change_cost, change in change_formulas:
            rules.append(Rule(change_cost, change, [], found, names, feature_set))
        rules.sort(key=lambda rule: rule.cost)
        return rules
    # Colour models depend only on the changed cells, never on which change formula picked them:
    # compute once instead of repeating up to `keep` times.
    sub = x[changed]
    sub_found, sub_masks = atoms(sub, names, colours)
    c_models = colour_models(sub, names, colours, after[changed], sub_found, sub_masks, keep,
                             deadline=deadline, clock=clock)
    found_index = {atom: idx for idx, atom in enumerate(found)}
    mapped_models = [
        (colour_cost, model_with(model, sub_found, found, found_index))
        for colour_cost, model in c_models
    ]
    for change_cost, change in change_formulas:
        for colour_cost, mapped in mapped_models:
            rules.append(Rule(change_cost + colour_cost, change, mapped, found, names, feature_set))
    # Every rule reproduces the pairs by construction: the change formula is exact on the training cells and the
    # colour model on the changed ones.
    rules.sort(key=lambda rule: rule.cost)
    return rules


def model_with(model, sub_found, found, found_index: Optional[Dict[Atom, int]] = None):
    """A colour model whose atoms index `sub_found` re-indexed into `found` (one list for the rule to keep)."""
    if found_index is None:
        found_index = {atom: idx for idx, atom in enumerate(found)}
    out = []
    for condition, label in model:
        if condition is None:
            out.append((None, label))
            continue
        terms = []
        for term in condition:
            indices = []
            for i in term:
                atom = sub_found[i]
                idx = found_index.get(atom)
                if idx is None:
                    idx = len(found)
                    found.append(atom)
                    found_index[atom] = idx
                indices.append(idx)
            terms.append(tuple(indices))
        out.append((tuple(terms), label))
    return out


STRATEGIES = ("shortest", "vote", "loo")


def attempts(rules: Sequence[Rule], grid, tries=2, strategy="shortest", train=None,
             feature_set="core") -> List[np.ndarray]:
    """The outputs to hand in for `grid` out of the rules that fit the training pairs (cheapest first).

    shortest  the outputs of the cheapest rules, the first `tries` that differ
    vote      the outputs grouped, each rule voting 1 / (1 + cost) for its output; the heaviest groups first. Many
              long rules that agree outweigh one short rule that stands alone
    loo       the same groups, ranked first by how many of the leave-one-pair-out searches (the rules that fit all
              the pairs but one) give that output as their cheapest, then by their weight: an output that survives
              losing any one example is less likely to hang on a coincidence of it. Needs `train`
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy is one of {STRATEGIES}, not {strategy!r}")
    if strategy == "shortest":
        out = []
        for rule in rules:
            guess = rule.apply(grid)
            if not any(np.array_equal(guess, g) for g in out):
                out.append(guess)
            if len(out) == tries:
                break
        return out
    groups = []                                       # [output, weight, votes from leave-one-out]
    for rule in rules:
        guess = rule.apply(grid)
        for group in groups:
            if np.array_equal(group[0], guess):
                group[1] += 1.0 / (1.0 + rule.cost)
                break
        else:
            groups.append([guess, 1.0 / (1.0 + rule.cost), 0])
    if strategy == "loo":
        if train is None:
            raise ValueError("the loo strategy needs the training pairs")
        for i in range(len(train)):
            fewer = search(list(train[:i]) + list(train[i + 1:]), feature_set)
            if not fewer:
                continue
            guess = fewer[0].apply(grid)
            for group in groups:
                if np.array_equal(group[0], guess):
                    group[2] += 1
                    break
    groups.sort(key=lambda group: (-group[2], -group[1]))
    return [group[0] for group in groups[:tries]]


def solve(train, test_input, feature_sets=("core", "rich"), tries=2) -> Tuple[List[np.ndarray], Optional[Rule]]:
    """The attempts for a test input from the first feature set that has a rule, and the rule behind the first."""
    for feature_set in feature_sets:
        rules = search(train, feature_set)
        if rules:
            return attempts(rules, test_input, tries), rules[0]
    return [], None
