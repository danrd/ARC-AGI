"""Lightweight object-level transition analysis bridging `symbolic` and `rl`.

Distills the `ObjectChange` matching concept from `symbolic/analyzer.py` onto
the fast `Piece` representation of `symbolic/selectors.py` (no heavy
`GridSummary` / `RelationEmbeddings` overhead), so it runs in sub-millisecond
time per grid pair and directly informs zero-training search priors
(`rl/zero_shot_prior.py`) about *what happened to objects*:

- `unchanged`: exact same coords and colours
- `recolored`: exact same coords/shape in place, different colour(s)
  (and whether one input colour splits into multiple output colours -> relational!)
- `moved`: exact same shape translated to a new position, plus compass direction
- `turned`: same bounding size (or transposed) and matching shape under D4 turn/flip
- `copied`: an added output object shares the exact shape of a surviving input object
- `deleted`: input object removed cleanly
- `added`: new output object with no matching input shape
- `best_level`: which segmentation level (`1` vs `2`) yields the cleanest object match
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from symbolic.selectors import Piece, pieces_of

#: Eight compass directions matching `data.configs.env_configs.ALL_DIRECTIONS`.
COMPASS_DIRS: Tuple[str, ...] = ("N", "S", "E", "W", "NE", "NW", "SE", "SW")


def _compass_of(di: int, dj: int) -> Optional[str]:
    if di == 0 and dj == 0:
        return None
    ns = "N" if di < 0 else ("S" if di > 0 else "")
    ew = "W" if dj < 0 else ("E" if dj > 0 else "")
    return ns + ew


def _turned_shapes(piece: Piece) -> Tuple[tuple, ...]:
    """Normalized relative shapes of `piece` under the 7 non-identity D4 symmetries."""
    h, w = piece.height, piece.width
    pts = piece.shape
    out = []
    # fliplr, flipud, rot180
    out.append(tuple(sorted((r, w - 1 - c) for r, c in pts)))
    out.append(tuple(sorted((h - 1 - r, c) for r, c in pts)))
    out.append(tuple(sorted((h - 1 - r, w - 1 - c) for r, c in pts)))
    # transpose, rot90, rot270, anti_transpose
    out.append(tuple(sorted((c, r) for r, c in pts)))
    out.append(tuple(sorted((w - 1 - c, r) for r, c in pts)))
    out.append(tuple(sorted((c, h - 1 - r) for r, c in pts)))
    out.append(tuple(sorted((w - 1 - c, h - 1 - r) for r, c in pts)))
    return tuple(out)


@dataclass
class ObjectTransitionSummary:
    """Aggregated object-level transition statistics across all training pairs."""
    n_in_objects: int = 0
    n_out_objects: int = 0
    unchanged_frac: float = 0.0
    recolored_frac: float = 0.0
    contextual_recolor: float = 0.0
    moved_frac: float = 0.0
    turned_frac: float = 0.0
    copied_frac: float = 0.0
    deleted_frac: float = 0.0
    added_frac: float = 0.0
    direction_weights: Dict[str, float] = field(default_factory=dict)
    level_scores: Dict[int, float] = field(default_factory=dict)

    @property
    def best_level(self) -> int:
        if not self.level_scores:
            return 1
        return max(self.level_scores, key=lambda lv: (self.level_scores[lv], -lv))


def _match_pair_at_level(
    in_pieces: Sequence[Piece],
    out_pieces: Sequence[Piece],
) -> Tuple[Dict[str, float], Counter]:
    """Classify object transitions between `in_pieces` and `out_pieces` at one level."""
    n_in = len(in_pieces)
    n_out = len(out_pieces)
    dirs: Counter = Counter()
    if n_in == 0 and n_out == 0:
        return {
            "n_in": 0, "n_out": 0, "unchanged": 0, "recolored": 0, "contextual": 0,
            "moved": 0, "turned": 0, "copied": 0, "deleted": 0, "added": 0, "match_score": 0.0,
        }, dirs

    used_in = set()
    used_out = set()
    unchanged = 0
    recolored = 0
    moved = 0
    turned = 0
    copied = 0
    recolor_map: Dict[int, set] = {}

    # 1. Exact same coordinates in place (unchanged or recolored)
    out_by_coords: Dict[tuple, int] = {p.coords: j for j, p in enumerate(out_pieces)}
    for i, ip in enumerate(in_pieces):
        j = out_by_coords.get(ip.coords)
        if j is None or j in used_out:
            continue
        op = out_pieces[j]
        used_in.add(i)
        used_out.add(j)
        if ip.main_colour == op.main_colour and ip.colours == op.colours:
            unchanged += 1
        else:
            recolored += 1
            recolor_map.setdefault(ip.main_colour, set()).add(op.main_colour)

    # 2. Exact same shape at a new position (moved)
    unmatched_out_by_shape: Dict[tuple, List[int]] = {}
    for j, op in enumerate(out_pieces):
        if j not in used_out:
            unmatched_out_by_shape.setdefault(op.shape, []).append(j)

    for i, ip in enumerate(in_pieces):
        if i in used_in:
            continue
        cands = unmatched_out_by_shape.get(ip.shape)
        if not cands:
            continue
        # Pick nearest matching output object (preferring same main colour).
        best_j = min(
            cands,
            key=lambda j: (
                out_pieces[j].main_colour != ip.main_colour,
                abs(out_pieces[j].min_i - ip.min_i) + abs(out_pieces[j].min_j - ip.min_j),
            ),
        )
        cands.remove(best_j)
        used_in.add(i)
        used_out.add(best_j)
        moved += 1
        op = out_pieces[best_j]
        di = (op.min_i + op.max_i) - (ip.min_i + ip.max_i)
        dj = (op.min_j + op.max_j) - (ip.min_j + ip.max_j)
        d_name = _compass_of(di, dj)
        if d_name is not None:
            dirs[d_name] += 1

    # 3. Same shape under a D4 turn/flip (only for non-trivial multi-cell shapes)
    for i, ip in enumerate(in_pieces):
        if i in used_in or ip.size < 2:
            continue
        t_shapes = set(_turned_shapes(ip))
        hit_j = None
        for j, op in enumerate(out_pieces):
            if j in used_out or op.size != ip.size:
                continue
            if op.shape in t_shapes:
                hit_j = j
                break
        if hit_j is not None:
            used_in.add(i)
            used_out.add(hit_j)
            turned += 1

    # 4. Remaining unmatched output objects that copy an existing input object's shape
    in_shapes = {ip.shape for ip in in_pieces if ip.size >= 2}
    for j, op in enumerate(out_pieces):
        if j not in used_out and op.size >= 2 and op.shape in in_shapes:
            used_out.add(j)
            copied += 1

    deleted = n_in - len(used_in)
    added = n_out - len(used_out)
    # Contextual recolouring: one input colour mapped to >= 2 distinct output colours.
    contextual = sum(1 for dsts in recolor_map.values() if len(dsts) >= 2)
    matched_total = unchanged + recolored + moved + turned + copied
    denom = float(max(n_in, n_out, 1))
    # Cleanliness score: fraction of objects cleanly explained at this segmentation level.
    match_score = matched_total / denom
    return {
        "n_in": n_in, "n_out": n_out,
        "unchanged": unchanged, "recolored": recolored, "contextual": contextual,
        "moved": moved, "turned": turned, "copied": copied,
        "deleted": deleted, "added": added,
        "match_score": match_score,
    }, dirs


def analyze_object_transitions(
    pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    backgrounds: Sequence[int],
    levels: Sequence[int] = (1, 2),
    in_pieces_by_level: Optional[Dict[int, Sequence[Sequence[Piece]]]] = None,
    out_pieces_by_level: Optional[Dict[int, Sequence[Sequence[Piece]]]] = None,
) -> ObjectTransitionSummary:
    """Summarize object-level transitions across `(current_grid, target_grid)` pairs.

    `in_pieces_by_level` and `out_pieces_by_level` optionally pass pre-segmented
    `Piece` lists so repeated calls during search avoid redundant segmentation.
    """
    if not pairs:
        return ObjectTransitionSummary()

    per_level_totals: Dict[int, Dict[str, float]] = {}
    per_level_dirs: Dict[int, Counter] = {}
    level_scores: Dict[int, float] = {}

    for lv in levels:
        totals = Counter()
        dirs = Counter()
        score_sum = 0.0
        cached_in = in_pieces_by_level.get(lv) if in_pieces_by_level is not None else None
        cached_out = out_pieces_by_level.get(lv) if out_pieces_by_level is not None else None
        for idx, ((grid, target), bg) in enumerate(zip(pairs, backgrounds)):
            in_pcs = cached_in[idx] if cached_in is not None else pieces_of(grid, bg, lv)
            out_pcs = cached_out[idx] if cached_out is not None else pieces_of(target, bg, lv)
            st, d_cnt = _match_pair_at_level(in_pcs, out_pcs)
            for k, v in st.items():
                if k != "match_score":
                    totals[k] += v
            score_sum += st["match_score"]
            dirs.update(d_cnt)
        per_level_totals[lv] = dict(totals)
        per_level_dirs[lv] = dirs
        level_scores[lv] = score_sum / max(len(pairs), 1)

    best_lv = max(level_scores, key=lambda lv: (level_scores[lv], -lv))
    t = per_level_totals[best_lv]
    n_in = int(t.get("n_in", 0))
    n_out = int(t.get("n_out", 0))
    denom_in = float(max(n_in, 1))
    denom_out = float(max(n_out, 1))
    changed_in = float(max(n_in - t.get("unchanged", 0), 1))

    dirs = per_level_dirs[best_lv]
    dir_total = sum(dirs.values())
    dir_weights: Dict[str, float] = {}
    if dir_total > 0:
        for d in COMPASS_DIRS:
            dir_weights[d] = 0.25 + 1.5 * (dirs.get(d, 0) / dir_total)
    else:
        for d in COMPASS_DIRS:
            dir_weights[d] = 1.0

    return ObjectTransitionSummary(
        n_in_objects=n_in,
        n_out_objects=n_out,
        unchanged_frac=t.get("unchanged", 0) / denom_in,
        recolored_frac=t.get("recolored", 0) / changed_in,
        contextual_recolor=1.0 if t.get("contextual", 0) > 0 else 0.0,
        moved_frac=t.get("moved", 0) / changed_in,
        turned_frac=t.get("turned", 0) / changed_in,
        copied_frac=t.get("copied", 0) / denom_out,
        deleted_frac=t.get("deleted", 0) / changed_in,
        added_frac=t.get("added", 0) / denom_out,
        direction_weights=dir_weights,
        level_scores=level_scores,
    )
