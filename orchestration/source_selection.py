"""One answer per task out of the answers of several sources.

A source (the symbolic modules, the cell rules behind a transformation, the language model) gives at most one grid for a
task. The system hands in one, so something has to choose; this holds the choosing, separate from the sources, so that
strategies can be compared on the answers the sources gave.

    cascade   the first source that answers, in the order given; a rule answers only when its length is at most `limit`
    agree     a grid two or more sources give wins; with none, the cascade chooses

`answers` is {source: (grid, cost)}; cost is the rule's length, None for a source that has none.
"""
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

ORDER = ("modules", "program", "rules", "llm")


def same(a, b) -> bool:
    return a.shape == b.shape and bool(np.array_equal(a, b))


def cascade(answers: Dict[str, Tuple[np.ndarray, Optional[float]]], limit: float = float("inf"),
            order: Sequence[str] = ORDER) -> Optional[Tuple[str, np.ndarray]]:
    for source in order:
        if source not in answers:
            continue
        grid, cost = answers[source]
        if source == "rules" and cost is not None and cost > limit:
            continue
        return source, grid
    return None


def agree(answers: Dict[str, Tuple[np.ndarray, Optional[float]]], limit: float = float("inf"),
          order: Sequence[str] = ORDER) -> Optional[Tuple[str, np.ndarray]]:
    """The grid most sources give, when two or more give it (the first source in `order` that gives it names it);
    otherwise the cascade's choice."""
    best = None
    for source in order:
        if source not in answers:
            continue
        grid = answers[source][0]
        votes = sum(same(grid, answers[other][0]) for other in order if other in answers)
        if votes >= 2 and (best is None or votes > best[0]):
            best = (votes, source, grid)
    if best is not None:
        return "agree:" + best[1], best[2]
    return cascade(answers, limit, order)


def top2(answers: Dict[str, Tuple[np.ndarray, Optional[float]]], limit: float = float("inf"),
         order: Sequence[str] = ORDER) -> Tuple[Tuple[str, np.ndarray], ...]:
    """Up to two distinct candidate grids ranked by multi-source agreement, then `order`."""
    ranked = []
    for idx, source in enumerate(order):
        if source not in answers:
            continue
        grid, cost = answers[source]
        if source == "rules" and cost is not None and cost > limit:
            continue
        votes = sum(same(grid, answers[other][0]) for other in order if other in answers)
        ranked.append((votes, -idx, source, grid))
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    picked = []
    for votes, _, source, grid in ranked:
        if any(same(grid, prev[1]) for prev in picked):
            continue
        label = ("agree:" + source) if votes >= 2 else source
        picked.append((label, grid))
        if len(picked) == 2:
            break
    return tuple(picked)


STRATEGIES = {"cascade": cascade, "agree": agree}


def score(per_task: Dict[str, Dict[str, Tuple[np.ndarray, Optional[float]]]], solutions: Dict[str, np.ndarray],
          strategy: str, limit: float = float("inf")) -> Dict[str, object]:
    """{right, answered, by_source: {name: [right, answered]}} of `strategy` over the tasks' answers."""
    choose = STRATEGIES[strategy]
    right, answered, by = 0, 0, {}
    for task, answers in per_task.items():
        picked = choose(answers, limit)
        if picked is None:
            continue
        name, grid = picked
        ok = same(np.asarray(grid), np.asarray(solutions[task]))
        answered += 1
        right += ok
        counts = by.setdefault(name, [0, 0])
        counts[0] += ok
        counts[1] += 1
    return {"right": right, "answered": answered, "by_source": by}


def score_pass2(per_task: Dict[str, Dict[str, Tuple[np.ndarray, Optional[float]]]], solutions: Dict[str, np.ndarray],
                limit: float = float("inf")) -> Dict[str, int]:
    """ARC Prize 2-attempt (`pass@2`) score using `top2` distinct grids."""
    right, answered = 0, 0
    for task, answers in per_task.items():
        attempts = top2(answers, limit)
        if not attempts:
            continue
        answered += 1
        sol = np.asarray(solutions[task])
        if any(same(np.asarray(grid), sol) for _, grid in attempts):
            right += 1
    return {"right": right, "answered": answered}
