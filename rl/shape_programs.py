"""Extend ProgramEnv search to ARC tasks whose output grid changes shape.

`ProgramEnv` assumes `inp.shape == out.shape` for every pair because object
transforms, strokes and `ProgramPriorNet`'s diff features act in place on a
grid of fixed size. On ARC-1 evaluation 130/400 tasks (and on ARC-2 evaluation
39/120 tasks) change shape and were previously skipped outright.

This module bridges that gap cleanly without altering `ProgramEnv` or
`ProgramPriorNet`:

1. Enumerate general shape-changing pre-transforms:
   - Whole-grid transforms from `symbolic.grid_transforms.TRANSFORMS` (crop,
     upscale, downscale, tile, mirror, halves, dedup, split-and-combine).
   - Additional tiling and symmetry-complete transforms (`tile_*`,
     `mirror_left/up`, odd-axis mirrors sharing the centre line, 2x2 rotational
     tiling, fractal self-tiling, and divider-grid panel ops).
   - Selector-based object and background-region crops (`crop_bbox`,
     `crop_mask`, `crop_inner`, `crop_region`) built directly on
     `symbolic.selectors`.
2. Keep only transforms whose output shape matches every training target's
   shape and that apply cleanly to every test input, grouping synonyms that
   yield identical training grids.
3. Rank candidates by initial cell match to the targets, solve immediately when
   match is 1.0 (0 program steps), or run `ProgramEnv` + `ProgramPriorNet` on
   the top candidates under a shared CPU budget.
4. On test grids, vote across both shape-transform synonyms and `ProgramEnv`
   selector synonyms (`shape_answers`), preserving high @1 precision.
"""
from __future__ import annotations

import itertools
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from rl.program_env import ProgramEnv
from rl.program_search import (
    Found,
    action_mdl,
    answers,
    beam_search,
    best_first_search,
    program_mdl,
    progressive_beam_search,
    selector_mdl,
    simplify_program,
    two_phase_search,
)
from rl.search_hints import output_colours
from symbolic.cell_features import background as background_of
from symbolic.grid_transforms import TRANSFORMS, transformed
from symbolic.selectors import REGION_LEVELS, SELECTOR_NAMES, SELECTORS, pieces_of

#: Maximum grid side produced by any expanding shape transform (ARC grids <= 30x30).
MAX_SIDE = 30


def _bounded(out: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if out is None or out.size == 0 or out.shape[0] > MAX_SIDE or out.shape[1] > MAX_SIDE:
        return None
    return np.ascontiguousarray(out)


def _mirror_odd(grid: np.ndarray, horizontal: bool, vertical: bool, flip_first: bool = False) -> Optional[np.ndarray]:
    """Mirror a grid sharing its border row/column (produces 2w-1 or 2h-1)."""
    out = grid
    if horizontal:
        if out.shape[1] < 2:
            return None
        out = np.hstack([out[:, :0:-1], out]) if flip_first else np.hstack([out, out[:, -2::-1]])
    if vertical:
        if out.shape[0] < 2:
            return None
        out = np.vstack([out[:0:-1, :], out]) if flip_first else np.vstack([out, out[-2::-1, :]])
    return _bounded(out)


def _rot_tile_2x2(grid: np.ndarray, ccw: bool = False) -> Optional[np.ndarray]:
    if grid.shape[0] != grid.shape[1] or grid.shape[0] * 2 > MAX_SIDE:
        return None
    k1, k3 = (1, 3) if ccw else (3, 1)
    top = np.hstack([grid, np.rot90(grid, k1)])
    bot = np.hstack([np.rot90(grid, k3), np.rot90(grid, 2)])
    return _bounded(np.vstack([top, bot]))


def _fractal_tile(grid: np.ndarray, invert: bool = False) -> Optional[np.ndarray]:
    """Replace every foreground (or background, if `invert`) cell with a copy of `grid`."""
    h, w = grid.shape
    if h * h > MAX_SIDE or w * w > MAX_SIDE or min(h, w) < 2:
        return None
    bg = background_of(grid)
    mask = (grid == bg) if invert else (grid != bg)
    out = np.full((h * h, w * w), bg, dtype=grid.dtype)
    for r, c in zip(*np.nonzero(mask)):
        out[r * h:(r + 1) * h, c * w:(c + 1) * w] = grid
    return _bounded(out)


def _divider_panels(grid: np.ndarray) -> Optional[List[np.ndarray]]:
    """Split `grid` into equal-sized panels separated by uniform full-row/col divider lines."""
    h, w = grid.shape
    if max(h, w) < 3:
        return None
    bg = background_of(grid)
    # Candidate divider colours: colours appearing as an entire uniform row or column.
    row_unif = [int(grid[r, 0]) for r in range(h) if np.all(grid[r] == grid[r, 0])]
    col_unif = [int(grid[0, c]) for c in range(w) if np.all(grid[:, c] == grid[0, c])]
    candidates = [c for c in dict.fromkeys(row_unif + col_unif) if c != bg] or list(dict.fromkeys(row_unif + col_unif))
    for sep in candidates:
        row_seps = [r for r in range(h) if np.all(grid[r] == sep)]
        col_seps = [c for c in range(w) if np.all(grid[:, c] == sep)]

        def spans(length: int, cuts: List[int]) -> List[Tuple[int, int]]:
            out, prev = [], 0
            for cut in cuts:
                if cut > prev:
                    out.append((prev, cut))
                prev = cut + 1
            if prev < length:
                out.append((prev, length))
            return out

        r_spans = spans(h, row_seps)
        c_spans = spans(w, col_seps)
        if len(r_spans) * len(c_spans) < 2:
            continue
        r_lens = {b - a for a, b in r_spans}
        c_lens = {b - a for a, b in c_spans}
        if len(r_lens) != 1 or len(c_lens) != 1:
            continue
        if next(iter(r_lens)) == h and next(iter(c_lens)) == w:
            continue
        return [grid[r0:r1, c0:c1] for r0, r1 in r_spans for c0, c1 in c_spans]
    return None


def _panel_op(grid: np.ndarray, how: str) -> Optional[np.ndarray]:
    panels = _divider_panels(grid)
    if not panels:
        return None
    bg = background_of(grid)
    if how == "or":
        out = np.full_like(panels[0], bg)
        for p in panels:
            mask = (out == bg) & (p != bg)
            out[mask] = p[mask]
        return _bounded(out)
    if how == "and":
        fg_all = np.ones(panels[0].shape, dtype=bool)
        for p in panels:
            fg_all &= (p != bg)
        return _bounded(np.where(fg_all, panels[0], bg))
    if how == "xor":
        counts = sum((p != bg).astype(int) for p in panels)
        out = np.full_like(panels[0], bg)
        for p in panels:
            mask = (counts == 1) & (p != bg)
            out[mask] = p[mask]
        return _bounded(out)
    if how == "odd":
        keys = [p.tobytes() for p in panels]
        freq = Counter(keys)
        alone = [p for p, k in zip(panels, keys) if freq[k] == 1]
        return _bounded(alone[0]) if len(alone) == 1 else None
    if how == "most_fg":
        scores = [int((p != bg).sum()) for p in panels]
        best = max(scores)
        return _bounded(panels[scores.index(best)]) if scores.count(best) == 1 else None
    if how == "least_fg":
        scores = [int((p != bg).sum()) for p in panels]
        best = min(scores)
        return _bounded(panels[scores.index(best)]) if scores.count(best) == 1 else None
    return None


EXTRA_SHAPE_TRANSFORMS: Dict[str, Callable[[np.ndarray], Optional[np.ndarray]]] = {
    "tile_1x3": lambda g: _bounded(np.tile(g, (1, 3))),
    "tile_3x1": lambda g: _bounded(np.tile(g, (3, 1))),
    "tile_2x3": lambda g: _bounded(np.tile(g, (2, 3))),
    "tile_3x2": lambda g: _bounded(np.tile(g, (3, 2))),
    "mirror_left": lambda g: _bounded(np.hstack([g[:, ::-1], g])),
    "mirror_up": lambda g: _bounded(np.vstack([g[::-1], g])),
    "mirror_left_up": lambda g: _bounded(np.vstack([np.hstack([g[::-1, ::-1], g[::-1]]), np.hstack([g[:, ::-1], g])])),
    "mirror_odd_right": lambda g: _mirror_odd(g, True, False, False),
    "mirror_odd_left": lambda g: _mirror_odd(g, True, False, True),
    "mirror_odd_down": lambda g: _mirror_odd(g, False, True, False),
    "mirror_odd_up": lambda g: _mirror_odd(g, False, True, True),
    "mirror_odd_both": lambda g: _mirror_odd(g, True, True, False),
    "rot_tile_2x2": lambda g: _rot_tile_2x2(g, ccw=False),
    "rot_tile_2x2_ccw": lambda g: _rot_tile_2x2(g, ccw=True),
    "fractal_tile": lambda g: _fractal_tile(g, invert=False),
    "fractal_tile_inv": lambda g: _fractal_tile(g, invert=True),
    "trim_2": lambda g: _bounded(g[2:-2, 2:-2]) if min(g.shape) > 4 else None,
    "panel_or": lambda g: _panel_op(g, "or"),
    "panel_and": lambda g: _panel_op(g, "and"),
    "panel_xor": lambda g: _panel_op(g, "xor"),
    "panel_odd": lambda g: _panel_op(g, "odd"),
    "panel_most_fg": lambda g: _panel_op(g, "most_fg"),
    "panel_least_fg": lambda g: _panel_op(g, "least_fg"),
}

WHOLE_GRID_NAMES: Tuple[str, ...] = tuple(
    [name for name in TRANSFORMS if name != "identity"] + list(EXTRA_SHAPE_TRANSFORMS)
)


def _crop_pieces(grid: np.ndarray, bg: int, picked_pieces, mode: str) -> Optional[np.ndarray]:
    if not picked_pieces:
        return None
    min_i = min(p.min_i for p in picked_pieces)
    max_i = max(p.max_i for p in picked_pieces)
    min_j = min(p.min_j for p in picked_pieces)
    max_j = max(p.max_j for p in picked_pieces)
    if mode == "bbox":
        return _bounded(grid[min_i:max_i + 1, min_j:max_j + 1].copy())
    if mode == "inner":
        if max_i - min_i < 2 or max_j - min_j < 2:
            return None
        return _bounded(grid[min_i + 1:max_i, min_j + 1:max_j].copy())
    if mode == "mask":
        h, w = max_i - min_i + 1, max_j - min_j + 1
        out = np.full((h, w), bg, dtype=grid.dtype)
        for piece in picked_pieces:
            for r, c in piece.coords:
                out[r - min_i, c - min_j] = grid[r, c]
        return _bounded(out)
    return None


def apply_shape_transform(name: str, grid) -> Optional[np.ndarray]:
    """Apply any named shape transform (whole-grid or selector-based crop) to `grid`."""
    arr = np.asarray(grid)
    if name == "identity":
        return np.ascontiguousarray(arr)
    if name in TRANSFORMS:
        return _bounded(transformed(name, arr))
    if name in EXTRA_SHAPE_TRANSFORMS:
        return _bounded(EXTRA_SHAPE_TRANSFORMS[name](arr))
    if name.startswith("crop_"):
        parts = name.split(":", 2)
        if len(parts) != 3:
            return None
        kind, level_str, selector = parts
        bg = background_of(arr)
        if kind == "crop_region":
            if level_str not in REGION_LEVELS or selector not in SELECTORS:
                return None
            pieces = pieces_of(arr, bg, level_str)
            picked = SELECTORS[selector](pieces)
            return _crop_pieces(arr, bg, [pieces[i] for i in picked], "bbox") if picked else None
        mode = kind.removeprefix("crop_")
        if mode not in ("bbox", "mask", "inner") or level_str not in ("1", "2", "3") or selector not in SELECTORS:
            return None
        pieces = pieces_of(arr, bg, int(level_str))
        picked = SELECTORS[selector](pieces)
        return _crop_pieces(arr, bg, [pieces[i] for i in picked], mode) if picked else None
    return None


def shape_transform_mdl(name: Optional[str]) -> float:
    """MDL cost of a shape pre/post-transform (lower = more general)."""
    if name is None or name == "identity":
        return 0.0
    if not name.startswith("crop_"):
        return 0.5
    parts = name.split(":", 2)
    if len(parts) == 3:
        return 0.75 + selector_mdl(parts[2])
    return 0.5


def _priority_of(name: str) -> int:
    """Simplicity tier for tie-breaking synonyms: whole-grid < bbox/region < inner < mask."""
    if not name.startswith("crop_"):
        return 0
    if name.startswith("crop_bbox:") or name.startswith("crop_region:"):
        return 1
    if name.startswith("crop_inner:"):
        return 2
    return 3


@dataclass
class ShapeCandidate:
    """One unique set of shape-matched training pairs produced by one or more synonym transforms."""
    name: str
    synonyms: List[str]
    pairs: List[Tuple[np.ndarray, np.ndarray]]
    test_inputs: List[np.ndarray]
    initial_match: float


def reachable_shape_candidates(
    pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    test_inputs: Sequence[np.ndarray] = (),
) -> List[ShapeCandidate]:
    """Find every shape transform that maps all training inputs to their targets' exact shapes
    (and applies to every test input), deduplicated by training output grids and ranked by
    initial cell match to the training targets."""
    inputs = [np.asarray(inp) for inp, _ in pairs]
    targets = [np.asarray(out) for _, out in pairs]
    tests = [np.asarray(t) for t in test_inputs]
    target_shapes = [t.shape for t in targets]

    grouped: Dict[tuple, Tuple[List[str], List[np.ndarray], List[np.ndarray], float]] = {}

    def register(name: str, tr_grids: List[np.ndarray], te_grids: List[np.ndarray]):
        key = tuple((g.shape, g.tobytes()) for g in tr_grids)
        if key in grouped:
            grouped[key][0].append(name)
            return
        match = float(np.mean([(g == t).mean() for g, t in zip(tr_grids, targets)]))
        grouped[key] = ([name], tr_grids, te_grids, match)

    # 1. Whole-grid transforms (grid_transforms + extra tile/symmetry/panel ops)
    for name in WHOLE_GRID_NAMES:
        tr_grids = []
        ok = True
        for inp, shape in zip(inputs, target_shapes):
            out = apply_shape_transform(name, inp)
            if out is None or out.shape != shape:
                ok = False
                break
            tr_grids.append(out)
        if not ok:
            continue
        te_grids = []
        for t in tests:
            out = apply_shape_transform(name, t)
            if out is None:
                ok = False
                break
            te_grids.append(out)
        if ok:
            register(name, tr_grids, te_grids)

    # 2. Selector-based object crops (bbox, inner, mask) and background-region crops
    all_grids = inputs + tests
    bgs = [background_of(g) for g in all_grids]
    n_tr = len(inputs)

    for level in (1, 2, 3):
        pieces_per_grid = [pieces_of(g, bg, level) for g, bg in zip(all_grids, bgs)]
        if any(not pcs for pcs in pieces_per_grid):
            continue
        for selector in SELECTOR_NAMES:
            picked_per_grid = []
            for pcs in pieces_per_grid:
                idx = SELECTORS[selector](pcs)
                if not idx:
                    break
                picked_per_grid.append([pcs[i] for i in idx])
            else:
                # Check bbox shape before allocating cropped grids
                tr_boxes = [
                    (
                        min(p.min_i for p in chosen),
                        max(p.max_i for p in chosen),
                        min(p.min_j for p in chosen),
                        max(p.max_j for p in chosen),
                    )
                    for chosen in picked_per_grid[:n_tr]
                ]
                bbox_ok = all(
                    (b[1] - b[0] + 1, b[3] - b[2] + 1) == shape
                    for b, shape in zip(tr_boxes, target_shapes)
                )
                inner_ok = all(
                    (b[1] - b[0] - 1, b[3] - b[2] - 1) == shape and b[1] - b[0] >= 2 and b[3] - b[2] >= 2
                    for b, shape in zip(tr_boxes, target_shapes)
                )
                if bbox_ok:
                    for mode in ("bbox", "mask"):
                        tr_out = [_crop_pieces(all_grids[i], bgs[i], picked_per_grid[i], mode) for i in range(n_tr)]
                        te_out = [_crop_pieces(all_grids[i], bgs[i], picked_per_grid[i], mode)
                                  for i in range(n_tr, len(all_grids))]
                        if all(x is not None for x in tr_out) and all(x is not None for x in te_out):
                            register(f"crop_{mode}:{level}:{selector}", tr_out, te_out)
                if inner_ok:
                    tr_out = [_crop_pieces(all_grids[i], bgs[i], picked_per_grid[i], "inner") for i in range(n_tr)]
                    te_out = [_crop_pieces(all_grids[i], bgs[i], picked_per_grid[i], "inner")
                              for i in range(n_tr, len(all_grids))]
                    if all(x is not None for x in tr_out) and all(x is not None for x in te_out):
                        register(f"crop_inner:{level}:{selector}", tr_out, te_out)

    for rlevel in REGION_LEVELS:
        pieces_per_grid = [pieces_of(g, bg, rlevel) for g, bg in zip(all_grids, bgs)]
        if any(not pcs for pcs in pieces_per_grid):
            continue
        for selector in SELECTOR_NAMES:
            picked_per_grid = []
            for pcs in pieces_per_grid:
                idx = SELECTORS[selector](pcs)
                if not idx:
                    break
                picked_per_grid.append([pcs[i] for i in idx])
            else:
                ok = all(
                    (max(p.max_i for p in chosen) - min(p.min_i for p in chosen) + 1,
                     max(p.max_j for p in chosen) - min(p.min_j for p in chosen) + 1) == shape
                    for chosen, shape in zip(picked_per_grid[:n_tr], target_shapes)
                )
                if not ok:
                    continue
                tr_out = [_crop_pieces(all_grids[i], bgs[i], picked_per_grid[i], "bbox") for i in range(n_tr)]
                te_out = [_crop_pieces(all_grids[i], bgs[i], picked_per_grid[i], "bbox")
                          for i in range(n_tr, len(all_grids))]
                if all(x is not None for x in tr_out) and all(x is not None for x in te_out):
                    register(f"crop_region:{rlevel}:{selector}", tr_out, te_out)

    candidates = []
    for syns, tr_grids, te_grids, match in grouped.values():
        syns.sort(key=lambda n: (shape_transform_mdl(n), _priority_of(n), n))
        candidates.append(ShapeCandidate(
            name=syns[0],
            synonyms=syns,
            pairs=list(zip(tr_grids, targets)),
            test_inputs=te_grids,
            initial_match=match,
        ))
    candidates.sort(key=lambda c: (-c.initial_match, shape_transform_mdl(c.name), _priority_of(c.name), -len(c.synonyms), c.name))
    return candidates


@dataclass
class ShapeFound:
    """Result of searching a shape-changing (or same-shape) task with `ProgramEnv`."""
    solved: bool = False
    transform: Optional[str] = None
    synonyms: List[str] = field(default_factory=list)
    found: Optional[Found] = None
    env: Optional[ProgramEnv] = None
    closeness: float = 0.0
    steps: int = 0
    seconds: float = 0.0
    #: When set, the program runs on the raw input grid FIRST and this shape
    #: transform (e.g. `crop_content`) is applied AFTER (`edit-then-crop`).
    post_transform: Optional[str] = None
    post_synonyms: List[str] = field(default_factory=list)

    @property
    def mdl(self) -> float:
        base = shape_transform_mdl(self.transform) + shape_transform_mdl(self.post_transform)
        if self.found is not None and self.found.path:
            base += program_mdl(self.found.path)
        return round(base, 4)

    @property
    def program(self) -> List[str]:
        parts = [] if self.transform in (None, "identity") else [self.transform]
        if self.found is not None:
            parts.extend(str(a) for a in self.found.program)
        if self.post_transform is not None:
            parts.append(self.post_transform)
        return parts


#: Fast whole-grid crops checked after a 1-step edit on shrink tasks (`edit-then-crop`).
_POST_CROPS: Tuple[str, ...] = (
    "crop_content", "crop_largest", "crop_smallest", "crop_rarest_colour", "crop_commonest_colour",
    "trim", "trim_2", "dedup_rows", "dedup_columns", "dedup_both",
    "panel_or", "panel_and", "panel_xor", "panel_odd", "panel_most_fg", "panel_least_fg",
)


def _post_crop_match(
    inputs: List[np.ndarray],
    mid_grids: List[np.ndarray],
    targets: List[np.ndarray],
    test_mids: List[np.ndarray],
) -> Optional[Tuple[str, List[str]]]:
    """Return `(crop_name, synonyms)` if a fast crop maps every `mid_grid` exactly to its target
    AND the edit actually changed the cropped result on at least one training pair."""
    syns: List[str] = []
    for name in _POST_CROPS:
        ok = True
        changed_crop = False
        for inp, g, t in zip(inputs, mid_grids, targets):
            out = apply_shape_transform(name, g)
            if out is None or out.shape != t.shape or not np.array_equal(out, t):
                ok = False
                break
            raw_out = apply_shape_transform(name, inp)
            if raw_out is None or raw_out.shape != out.shape or not np.array_equal(raw_out, out):
                changed_crop = True
        if ok and changed_crop and all(apply_shape_transform(name, tm) is not None for tm in test_mids):
            syns.append(name)
    if syns:
        return syns[0], syns
    return None


def _search_edit_then_crop(
    pairs: List[Tuple[np.ndarray, np.ndarray]],
    test_inputs: List[np.ndarray],
    seconds: float,
    began: float,
    regions: bool = True,
) -> Optional[ShapeFound]:
    """Try a curated 1-step edit on the full input grids (erase, recolor, region fill,
    turns, shifts) followed by an exact crop matching every training target."""
    if seconds <= 0.1:
        return None
    inputs = [inp for inp, _ in pairs]
    targets = [out for _, out in pairs]
    out_cols = output_colours(*targets)
    names = ["erase", "flipud", "fliplr", "rotate90", "shift_clip_N", "shift_clip_S", "shift_clip_E", "shift_clip_W"]
    names += [f"{c}_recolor" for c in out_cols]
    names += [f"{c}_stroke_inside_behind" for c in out_cols]
    names += [f"{c}_stroke_box_behind" for c in out_cols]
    names += [f"{c}_stroke_halo8_behind" for c in out_cols]
    env = ProgramEnv([(inp, inp) for inp in inputs], test_inputs=test_inputs, names=names,
                     max_steps=1, regions=regions, copies=False, reuse=True)
    start = env.start()
    steps = 0
    for action in env.choices(start):
        if time.process_time() - began >= seconds:
            break
        steps += 1
        after = env.apply(start, action)
        if after is None:
            continue
        mid_grids = [sc.grid for sc in after]
        # Skip no-op edits (already checked by pre-transform).
        if all(np.array_equal(m, inp) for m, inp in zip(mid_grids, inputs)):
            continue
        test_mids = []
        valid_test = True
        for tin in test_inputs:
            tm = env.run([action], tin)
            if tm is None:
                valid_test = False
                break
            test_mids.append(tm)
        if not valid_test:
            continue
        matched = _post_crop_match(inputs, mid_grids, targets, test_mids)
        if matched is not None:
            crop_name, crop_syns = matched
            return ShapeFound(
                solved=True,
                transform="identity",
                synonyms=["identity"],
                found=Found(solved=True, path=[(start, action)], closeness=1.0, steps=steps,
                            seconds=time.process_time() - began),
                env=env,
                closeness=1.0,
                steps=steps,
                seconds=time.process_time() - began,
                post_transform=crop_name,
                post_synonyms=crop_syns,
            )
    return None


def search_shape_program(
    pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    test_inputs: Sequence[np.ndarray] = (),
    *,
    seconds: float = 4.0,
    max_steps: int = 4,
    max_candidates: int = 4,
    search_kind: str = "beam",
    rng=None,
    prior_fn=None,
    regions: bool = True,
    copies: bool = True,
    reuse: bool = True,
) -> ShapeFound:
    """Search for a shape pre-transform + `ProgramEnv` program on a task (same-shape or diff-shape).

    On same-shape tasks runs `ProgramEnv` directly (`transform="identity"`).
    On diff-shape tasks enumerates `reachable_shape_candidates`, returns immediately
    if any candidate matches all training outputs in 0 steps, or splits `seconds`
    across the top `max_candidates` candidates.
    """
    began = time.process_time()
    rng = np.random.default_rng() if rng is None else rng
    norm_pairs = [(np.asarray(i), np.asarray(o)) for i, o in pairs]
    norm_tests = [np.asarray(t) for t in test_inputs]

    def run_env(env: ProgramEnv, budget_s: float) -> Found:
        if search_kind == "progressive":
            f = progressive_beam_search(env, seconds=budget_s, rng=rng, prior_fn=prior_fn)
        elif search_kind == "best_first":
            f = best_first_search(env, seconds=budget_s, rng=rng, prior_fn=prior_fn)
        elif search_kind == "two_phase":
            f = two_phase_search(env, seconds=budget_s, rng=rng, prior_fn=prior_fn)
        else:
            f = beam_search(env, seconds=budget_s, rng=rng, prior_fn=prior_fn)
        if f.solved:
            f.path = simplify_program(env, f.path)
        return f

    if all(i.shape == o.shape for i, o in norm_pairs):
        env = ProgramEnv(norm_pairs, test_inputs=norm_tests, max_steps=max_steps,
                         regions=regions, copies=copies, reuse=reuse)
        found = run_env(env, seconds)
        return ShapeFound(
            solved=found.solved,
            transform="identity",
            synonyms=["identity"],
            found=found,
            env=env,
            closeness=found.closeness,
            steps=found.steps,
            seconds=time.process_time() - began,
        )

    is_shrink = all(o.shape[0] <= i.shape[0] and o.shape[1] <= i.shape[1] for i, o in norm_pairs)
    candidates = reachable_shape_candidates(norm_pairs, norm_tests)
    if not candidates:
        if is_shrink:
            etc = _search_edit_then_crop(norm_pairs, norm_tests, seconds=min(seconds, 3.0),
                                         began=began, regions=regions)
            if etc is not None:
                return etc
        return ShapeFound(seconds=time.process_time() - began)

    # 0-step exact match: pure shape transform closes every training pair.
    if candidates[0].initial_match >= 1.0 - 1e-12:
        top = candidates[0]
        env = ProgramEnv(top.pairs, test_inputs=top.test_inputs, max_steps=max_steps,
                         regions=regions, copies=copies, reuse=reuse)
        return ShapeFound(
            solved=True,
            transform=top.name,
            synonyms=list(top.synonyms),
            found=Found(solved=True, path=[], closeness=1.0, steps=0, seconds=time.process_time() - began),
            env=env,
            closeness=1.0,
            steps=0,
            seconds=time.process_time() - began,
        )

    # Reserve a small slice for edit-then-crop on shrink tasks if pre-transforms don't close.
    pre_budget = seconds * 0.8 if is_shrink else seconds
    selected = candidates[:max_candidates]
    raw_weights = [0.45, 0.25, 0.15, 0.15][:len(selected)]
    if len(selected) > len(raw_weights):
        raw_weights += [0.1] * (len(selected) - len(raw_weights))
    w_sum = sum(raw_weights)
    shares = [w / w_sum for w in raw_weights]

    best = ShapeFound(seconds=0.0)
    total_steps = 0
    for cand, share in zip(selected, shares):
        remaining = pre_budget - (time.process_time() - began)
        if remaining <= 0.05:
            break
        budget_s = min(remaining, max(pre_budget * share, 0.25))
        env = ProgramEnv(cand.pairs, test_inputs=cand.test_inputs, max_steps=max_steps,
                         regions=regions, copies=copies, reuse=reuse)
        found = run_env(env, budget_s)
        total_steps += found.steps
        # Score combines initial shape match and program closing progress.
        overall = cand.initial_match + (1.0 - cand.initial_match) * max(found.closeness, 0.0)
        if found.solved:
            return ShapeFound(
                solved=True,
                transform=cand.name,
                synonyms=list(cand.synonyms),
                found=found,
                env=env,
                closeness=1.0,
                steps=total_steps,
                seconds=time.process_time() - began,
            )
        if overall > best.closeness:
            best = ShapeFound(
                solved=False,
                transform=cand.name,
                synonyms=list(cand.synonyms),
                found=found,
                env=env,
                closeness=overall,
                steps=total_steps,
                seconds=time.process_time() - began,
            )
    if is_shrink:
        etc_rem = seconds - (time.process_time() - began)
        if etc_rem > 0.1:
            etc = _search_edit_then_crop(norm_pairs, norm_tests, seconds=seconds, began=began, regions=regions)
            if etc is not None:
                etc.steps += total_steps
                return etc
    best.steps = total_steps
    best.seconds = time.process_time() - began
    return best


def shape_answers(
    result: ShapeFound,
    grid,
    limit: int = 200,
    max_shape_synonyms: int = 16,
    mdl_beta: float = 1.0,
) -> List[np.ndarray]:
    """Predict test grid(s) from a `ShapeFound` by Solomonoff / MDL-weighted voting
    across shape-transform synonyms and `ProgramEnv` selector synonyms."""
    if not result.solved or result.transform is None or result.found is None or result.env is None:
        return []
    if result.post_transform is not None:
        post_syns = sorted(
            (result.post_synonyms or [result.post_transform]),
            key=lambda n: (shape_transform_mdl(n), _priority_of(n), n),
        )[:max_shape_synonyms]
        said: Dict[tuple, float] = {}
        grids: Dict[tuple, np.ndarray] = {}
        path_syns = [
            sorted(result.env.synonyms(*step), key=lambda act: (action_mdl(act), act != step[1]))
            for step in result.found.path
        ]
        per_post = max(1, limit // max(len(post_syns), 1))
        for program in itertools.islice(itertools.product(*path_syns), per_post):
            mid = result.env.run(program, grid)
            if mid is None:
                continue
            p_mdl = program_mdl(program)
            for pname in post_syns:
                after = apply_shape_transform(pname, mid)
                if after is not None:
                    key = (after.shape, after.tobytes())
                    w = math.exp(-mdl_beta * (p_mdl + shape_transform_mdl(pname))) if mdl_beta > 0.0 else 1.0
                    said[key] = said.get(key, 0.0) + w
                    grids[key] = after
        return [grids[key] for key, _ in sorted(said.items(), key=lambda item: -item[1])]
    if result.transform == "identity":
        return answers(result.env, result.found.path, grid, limit=limit, mdl_beta=mdl_beta)
    syns = sorted(
        (result.synonyms or [result.transform]),
        key=lambda n: (shape_transform_mdl(n), _priority_of(n), n),
    )[:max_shape_synonyms]
    said: Dict[tuple, float] = {}
    grids: Dict[tuple, np.ndarray] = {}
    per_syn = max(1, limit // max(len(syns), 1))
    path_syns = [
        sorted(result.env.synonyms(*step), key=lambda act: (action_mdl(act), act != step[1]))
        for step in result.found.path
    ] if result.found.path else []
    for t_name in syns:
        pre = apply_shape_transform(t_name, grid)
        if pre is None:
            continue
        t_mdl = shape_transform_mdl(t_name)
        if not result.found.path:
            key = (pre.shape, pre.tobytes())
            w = math.exp(-mdl_beta * t_mdl) if mdl_beta > 0.0 else 1.0
            said[key] = said.get(key, 0.0) + w
            grids[key] = pre
            continue
        for program in itertools.islice(itertools.product(*path_syns), per_syn):
            after = result.env.run(program, pre)
            if after is not None:
                key = (after.shape, after.tobytes())
                w = math.exp(-mdl_beta * (t_mdl + program_mdl(program))) if mdl_beta > 0.0 else 1.0
                said[key] = said.get(key, 0.0) + w
                grids[key] = after
    return [grids[key] for key, _ in sorted(said.items(), key=lambda item: -item[1])]
