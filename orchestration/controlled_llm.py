"""Controlled, interpretable multi-step LLM inference protocol without opaque thinking.

Instead of a single-pass blind grid dump or 20,000 tokens of opaque `<think>`
search, this module runs a small, fixed sequence (2–4 short calls,
`temperature=0`, `thinking=False`) with deterministic cross-module grounding:

0. **Input grounding (Symbolic + RL, zero bloated dumps):**
   - A compact ≤ 5-line contract from `symbolic.invariants` (expected test
     shape, colour constraints, output symmetries, change density).
   - Optional **Residual RL Handoff**: if `rl.shape_programs` finds a short,
     low-MDL, non-lossy, strictly monotone prefix (`closeness >= 0.65`, 0
     broken cells, 0 brittle selectors), the LLM solves the simpler residual
     task `(mid_in -> out)` instead of starting from scratch.
   - Automatic **Sparse Patch** output mode on large (`> 6x6`) same-shape tasks
     where every training example changes ≤ 20% of cells, eliminating manual
     copy-paste / row-length slips while keeping the LLM purely transductive.

1. **`INDUCE`** (~300 tokens): formulate the rule in 3 concise bullets (no grid).
2. **`VERIFY_ON_TRAIN`** (~500 tokens): apply the Stage-1 rule to the last
   training input *without seeing its target*, then compare deterministically
   against the true target. On mismatch, emit a compact exact cell diff and run
   at most 1 **`REVISE`** call (~300 tokens) to fix the rule.
3. **`APPLY_TEST`** (~1200 tokens): apply the verified/revised rule to the test
   input, then check `symbolic.invariants`. On parse failure or strong invariant
   violation, run at most 1 targeted **`REPAIR`** call.

Supports four clean ablation arms on the same `ask_fn(prompt, max_tokens) -> str`:
`baseline_1pass`, `induce_apply`, `controlled_full`, `residual_controlled`.
"""
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np

from orchestration.llm_only import final_answer, read_grid
from subsymbolic.arc_grid_formatting import format_grid
from symbolic.invariants import STRONG, Invariants, _expected_shape, check, learn

ARMS: Tuple[str, ...] = (
    "baseline_1pass",
    "induce_apply",
    "controlled_full",
    "residual_controlled",
    "code_controlled",
    "code_rl_complete",
    "residual_code",
    "perception_code",
    "contrastive_code",
    "ir_shared",
    "ir_bidirectional",
)

AskFn = Callable[[str, int], str]

# ---------------------------------------------------------------------------
# Compact grid & symbolic contract rendering
# ---------------------------------------------------------------------------

def format_grid_compact(grid: np.ndarray, with_col_ruler: bool = False) -> str:
    """Concise `H,W:` numbered-row grid, optionally with a 1-indexed column ruler for PATCH mode."""
    arr = np.asarray(grid, dtype=int)
    h, w = arr.shape
    lines = [f"{h},{w}:"]
    if with_col_ruler:
        pad = " " * (len(str(h)) + 1)
        if w >= 10:
            tens = "".join(str(c // 10) if c >= 10 else " " for c in range(1, w + 1))
            lines.append(f"{pad}{tens}")
        ones = "".join(str(c % 10) for c in range(1, w + 1))
        lines.append(f"{pad}{ones}")
    width_pad = len(str(h))
    for r in range(h):
        row = "".join(str(int(v)) for v in arr[r])
        lines.append(f"{r + 1:>{width_pad}} {row}")
    return "\n".join(lines)


def is_sparse_patch_eligible(
    pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    max_change_frac: float = 0.20,
    min_cells: int = 37,
) -> bool:
    """True when every pair is same-shape, grids are >6x6, and ≤20% of cells change."""
    if not pairs:
        return False
    arrs = [(np.asarray(i), np.asarray(o)) for i, o in pairs]
    if not all(i.shape == o.shape for i, o in arrs):
        return False
    if max(i.size for i, _ in arrs) < min_cells:
        return False
    fracs = [float((i != o).mean()) for i, o in arrs]
    return all(0.0 < f <= max_change_frac for f in fracs)


def format_sparse_diff(inp: np.ndarray, out: np.ndarray, max_edits: int = 24) -> str:
    """Compact 1-indexed `(r, c): old->new` summary of changed cells for one example pair."""
    a, b = np.asarray(inp), np.asarray(out)
    if a.shape != b.shape:
        return ""
    coords = np.argwhere(a != b)
    if len(coords) == 0:
        return "Changes: none"
    shown = [f"({int(r) + 1},{int(c) + 1})={int(b[r, c])}" for r, c in coords[:max_edits]]
    suffix = f" ... (+{len(coords) - max_edits} more)" if len(coords) > max_edits else ""
    return f"Changed cells ({len(coords)}/{a.size}): " + ", ".join(shown) + suffix


def format_invariants_contract(
    pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    test_input: np.ndarray,
    invariants: Optional[Invariants] = None,
) -> str:
    """Strict ≤5-line verified symbolic contract (never a noisy object dump)."""
    arrs = [(np.asarray(i), np.asarray(o)) for i, o in pairs]
    test_arr = np.asarray(test_input)
    inv = invariants if invariants is not None else learn(arrs)
    lines: List[str] = []

    if inv.shape_rule is not None:
        exp = _expected_shape(inv.shape_rule, test_arr.shape)
        kind = inv.shape_rule[0]
        lines.append(f"- Output shape for test input: {exp[0]}x{exp[1]} (consistent '{kind}' rule across all examples).")
    else:
        shapes = ", ".join(f"{i.shape[0]}x{i.shape[1]}->{o.shape[0]}x{o.shape[1]}" for i, o in arrs)
        lines.append(f"- Output shape varies by example: {shapes}.")

    if inv.introduced:
        cols = ", ".join(str(c) for c in sorted(inv.introduced))
        lines.append(f"- New colours introduced in outputs (never others): {{{cols}}}.")
    else:
        lines.append("- Outputs only use colours already present in their inputs.")

    # Check colours present in every input that disappear in every output.
    removed = None
    for i, o in arrs:
        rem = set(int(v) for v in np.unique(i)) - set(int(v) for v in np.unique(o))
        removed = rem if removed is None else (removed & rem)
    if removed:
        lines.append(f"- Colours always erased from input: {{{', '.join(str(c) for c in sorted(removed))}}}.")

    if inv.symmetries:
        lines.append(f"- Every example output has symmetry: {', '.join(inv.symmetries)}.")

    if inv.unchanged_range is not None:
        lo_chg = max(0.0, (1.0 - inv.unchanged_range[1]) * 100.0)
        hi_chg = max(0.0, (1.0 - inv.unchanged_range[0]) * 100.0)
        lines.append(f"- Fraction of cells changed per example: {lo_chg:.1f}%..{hi_chg:.1f}%.")

    return "\n".join(lines[:5])


# ---------------------------------------------------------------------------
# Sparse PATCH parsing and deterministic application
# ---------------------------------------------------------------------------

_RECT_RE = re.compile(
    r"\(\s*(\d+)(?:\s*(?:\.\.|-)\s*(\d+))?\s*,\s*(\d+)(?:\s*(?:\.\.|-)\s*(\d+))?\s*\)\s*(?:=|->|:)\s*(\d)(?!\d)"
)
_CELL_RE = re.compile(
    r"\(?\s*(\d+)\s*,\s*(\d+)\s*\)?\s*(?:=|->)\s*(\d)(?!\d)"
)


def parse_patch(text: str, shape: Tuple[int, int]) -> Optional[List[Tuple[int, int, int, int, int]]]:
    """Parse 1-indexed cell `(r, c) = v`, line `(r, c1..c2) = v` / `(r1..r2, c) = v`,
    or rectangle `(r1..r2, c1..c2) = v` edits.

    Returns a list of 0-indexed `(r1, r2, c1, c2, colour)` inclusive regions,
    or None if no valid PATCH edits were found.
    """
    h, w = shape
    body = text
    # Prefer the last explicit PATCH section if the model wrote prose before it.
    match = list(re.finditer(r"(?im)^\s*PATCH\s*:?\s*$", text))
    if match:
        body = text[match[-1].end():]
    edits: List[Tuple[int, int, int, int, int]] = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Stop if another section header starts after edits were collected.
        if edits and re.match(r"^[A-Z][A-Z _]{2,}:\s*$", line):
            break
        rect_hits = list(_RECT_RE.finditer(line))
        if rect_hits:
            for m in rect_hits:
                r1 = int(m.group(1))
                r2 = int(m.group(2)) if m.group(2) is not None else r1
                c1 = int(m.group(3))
                c2 = int(m.group(4)) if m.group(4) is not None else c1
                col = int(m.group(5))
                if r1 > r2:
                    r1, r2 = r2, r1
                if c1 > c2:
                    c1, c2 = c2, c1
                if 1 <= r1 <= r2 <= h and 1 <= c1 <= c2 <= w and 0 <= col <= 9:
                    edits.append((r1 - 1, r2 - 1, c1 - 1, c2 - 1, col))
            continue
        for m in _CELL_RE.finditer(line):
            r, c, col = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if 1 <= r <= h and 1 <= c <= w and 0 <= col <= 9:
                edits.append((r - 1, r - 1, c - 1, c - 1, col))
    return edits if edits else None


def apply_patch(base_grid: np.ndarray, edits: Sequence[Tuple[int, int, int, int, int]]) -> np.ndarray:
    """Apply parsed 0-indexed `(r1, r2, c1, c2, colour)` edits onto a copy of `base_grid`."""
    out = np.asarray(base_grid, dtype=int).copy()
    for r1, r2, c1, c2, col in edits:
        out[r1:r2 + 1, c1:c2 + 1] = col
    return out


def parse_reply(
    reply: str,
    base_grid: Optional[np.ndarray] = None,
    allow_patch: bool = False,
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Extract a grid from `reply`, accepting either a `PATCH:` block or a concise `n,m:` grid."""
    clean = final_answer(reply) if isinstance(reply, str) else ""
    if not clean.strip():
        return None, None
    if allow_patch and base_grid is not None:
        edits = parse_patch(clean, base_grid.shape)
        if edits is not None:
            return apply_patch(base_grid, edits), "patch"
    # Prefer the LAST valid `n,m:` grid in case the model echoed prose or drafts.
    lines = [line for line in clean.splitlines() if line.strip()]
    header_re = re.compile(r"^\s*(\d+)\s*,\s*(\d+)\s*:?\s*$")
    starts = [i for i, line in enumerate(lines) if header_re.match(line)]
    for idx in reversed(starts):
        sub = "\n".join(lines[idx:])
        grid = read_grid(sub)
        if grid is not None:
            return grid, "grid"
    grid = read_grid(clean)
    return (grid, "grid") if grid is not None else (None, None)


def format_grid_diff(
    predicted: Optional[np.ndarray],
    expected: np.ndarray,
    max_cells: int = 15,
) -> Tuple[bool, float, str]:
    """Compare `predicted` to `expected` and return `(exact_match, accuracy, concise_feedback)`."""
    exp = np.asarray(expected, dtype=int)
    if predicted is None:
        return False, 0.0, "Your reply could not be parsed as a valid grid or PATCH."
    pred = np.asarray(predicted, dtype=int)
    if pred.shape != exp.shape:
        return (
            False,
            0.0,
            f"Shape mismatch: your prediction is {pred.shape[0]}x{pred.shape[1]}, "
            f"but the expected grid is {exp.shape[0]}x{exp.shape[1]}.",
        )
    same = pred == exp
    acc = float(same.mean())
    if bool(same.all()):
        return True, 1.0, "Exact match (100% of cells correct)."
    wrong = np.argwhere(~same)
    diffs = [
        f"({int(r) + 1},{int(c) + 1}): got {int(pred[r, c])}, expected {int(exp[r, c])}"
        for r, c in wrong[:max_cells]
    ]
    more = f" (+{len(wrong) - max_cells} more)" if len(wrong) > max_cells else ""
    msg = (
        f"Cell accuracy: {acc * 100:.1f}% ({len(wrong)}/{exp.size} cells wrong). "
        f"Mismatches (1-indexed row, col): " + "; ".join(diffs) + more
    )
    return False, acc, msg


# ---------------------------------------------------------------------------
# Safe Residual RL Handoff (RL -> LLM without losing context or overfitting)
# ---------------------------------------------------------------------------

@dataclass
class ResidualPrefix:
    """Verified non-lossy monotone partial transformation produced by RL/shape search."""
    transform: str
    program: List[str]
    closeness: float
    train_pairs: List[Tuple[np.ndarray, np.ndarray]]
    test_input: np.ndarray
    description: str


def extract_residual_prefix(
    pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    test_input: np.ndarray,
    shape_found: Any,
    min_closeness: float = 0.65,
    max_steps: int = 2,
) -> Optional[ResidualPrefix]:
    """Accept a partial (unsolved) `ShapeFound` as a residual handoff for the LLM
    ONLY if it is non-lossy, low-MDL, and strictly monotone on every training pair.

    Safety guarantees:
    1. Rejects lossy `crop_*` transforms (which might discard external keys/legends).
    2. Requires `closeness >= min_closeness` and `len(path) <= max_steps`.
    3. Requires zero brittle selectors and zero per-pair no-op steps (`generalization_stats`).
    4. On same-shape tasks, requires 0 broken cells and strict error reduction on EVERY pair.
    5. Must cleanly transform `test_input`.
    """
    if shape_found is None or shape_found.solved or shape_found.closeness < min_closeness:
        return None
    tf = shape_found.transform or "identity"
    if tf.startswith("crop_") or shape_found.post_transform is not None:
        return None
    found = shape_found.found
    env = shape_found.env
    path = found.path if (found is not None and found.path) else []
    if not path and tf == "identity":
        return None

    from rl.program_search import generalization_stats
    from rl.shape_programs import apply_shape_transform

    norm_pairs = [(np.asarray(i, dtype=int), np.asarray(o, dtype=int)) for i, o in pairs]
    norm_test = np.asarray(test_input, dtype=int)

    # Try longest clean prefix first down to 0 (pure shape transform like `crop_*`/`panel_*`).
    k_start = min(len(path), max_steps)
    k_end = 0 if tf != "identity" else 1
    for k in range(k_start, k_end - 1, -1):
        sub_path = path[:k]
        if sub_path and env is not None:
            stats = generalization_stats(env, sub_path)
            if stats["brittle_selectors"] > 0 or stats["noop_pairs"] > 0 or stats["regressive_steps"] > 0:
                continue

        prog_actions = [act for _, act in sub_path]
        mid_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
        ok_all = True
        pair_closes: List[float] = []
        for inp, tgt in norm_pairs:
            pre = inp if tf == "identity" else apply_shape_transform(tf, inp)
            if pre is None or pre.shape != tgt.shape:
                ok_all = False
                break
            mid = env.run(prog_actions, pre) if (prog_actions and env is not None) else pre
            if mid is None or mid.shape != tgt.shape:
                ok_all = False
                break
            if inp.shape == tgt.shape:
                # Strict monotonicity on same-shape tasks: never break already-correct cells.
                if ((inp == tgt) & (mid != tgt)).any():
                    ok_all = False
                    break
                init_err = max(int((inp != tgt).sum()), 1)
                cur_err = int((mid != tgt).sum())
                if cur_err >= init_err:
                    ok_all = False
                    break
                pair_closes.append(1.0 - cur_err / init_err)
            else:
                pair_closes.append(float((mid == tgt).mean()))
            mid_pairs.append((mid, tgt))
        if not ok_all:
            continue
        mean_close = float(np.mean(pair_closes)) if pair_closes else 0.0
        if mean_close < min_closeness:
            continue

        pre_test = norm_test if tf == "identity" else apply_shape_transform(tf, norm_test)
        if pre_test is None:
            continue
        mid_test = env.run(prog_actions, pre_test) if (prog_actions and env is not None) else pre_test
        if mid_test is None:
            continue

        parts = ([] if tf == "identity" else [tf]) + [f"{a.name}({a.first})" for a in prog_actions]
        desc = (
            f"A verified preliminary transform ({' -> '.join(parts)}) already aligned the grids "
            f"and closed {mean_close * 100:.0f}% of the difference without breaking any "
            f"training cells. Only the remaining difference below needs to be completed."
        )
        return ResidualPrefix(
            transform=tf,
            program=parts,
            closeness=mean_close,
            train_pairs=mid_pairs,
            test_input=mid_test,
            description=desc,
        )
    return None


# ---------------------------------------------------------------------------
# Prompt builders for each controlled stage
# ---------------------------------------------------------------------------

def _render_examples(
    pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    with_col_ruler: bool = False,
    include_sparse_diffs: bool = False,
) -> str:
    blocks = []
    for idx, (inp, out) in enumerate(pairs, 1):
        lines = [
            f"Example {idx} Input:",
            format_grid_compact(inp, with_col_ruler=with_col_ruler),
            f"Example {idx} Output:",
            format_grid_compact(out, with_col_ruler=with_col_ruler),
        ]
        if include_sparse_diffs:
            lines.append(format_sparse_diff(inp, out))
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def build_baseline_prompt(
    pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    test_input: np.ndarray,
) -> str:
    """Clean single-pass baseline prompt (comparable to `orchestration.llm_only`)."""
    ex_blocks = []
    for idx, (inp, out) in enumerate(pairs, 1):
        ex_blocks.append(
            f"Example {idx}:\nInput:\n{format_grid(np.asarray(inp), 'concise')}"
            f"Output:\n{format_grid(np.asarray(out), 'concise')}"
        )
    test_str = format_grid(np.asarray(test_input), "concise")
    return (
        "You are solving an ARC grid transformation puzzle. Digits 0-9 represent colours.\n"
        "Study the training examples and output ONLY the final test output grid in the exact format:\n"
        "rows,cols:\n1 <row1 digits>\n...\nrows <last row digits>\n\n"
        + "\n".join(ex_blocks)
        + f"\nTest Input:\n{test_str}\nTest Output:\n"
    )


def build_induce_prompt(
    pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    test_input: np.ndarray,
    contract: str,
    residual_note: Optional[str] = None,
    use_patch: bool = False,
) -> str:
    """Stage 1: formulate a concise, unambiguous transformation rule (NO grid yet)."""
    intro = (
        "You are analyzing an ARC grid transformation puzzle (digits 0-9 are colours).\n"
        "DO NOT output the full grid yet. First, state the exact transformation rule.\n"
    )
    if residual_note:
        intro += f"\nNote: {residual_note}\n"
    return (
        f"{intro}\nVerified facts across all examples:\n{contract}\n\n"
        f"{_render_examples(pairs, with_col_ruler=use_patch, include_sparse_diffs=use_patch)}\n\n"
        f"Test Input:\n{format_grid_compact(test_input, with_col_ruler=use_patch)}\n\n"
        "Respond concisely in 3 numbered bullets (under 150 words total):\n"
        "1. Unchanged structure: what stays the same from input to output?\n"
        "2. Exact rule: which cells/objects change, under what exact condition, and to what colour/shape?\n"
        "3. Test plan: how does this rule apply specifically to the Test Input?"
    )


def _output_format_instructions(use_patch: bool, expected_shape: Optional[Tuple[int, int]] = None) -> str:
    if use_patch:
        return (
            "Output ONLY a PATCH block listing every cell that changes from the input grid "
            "(1-indexed row, col; unchanged cells are copied automatically).\n"
            "You may list single cells `(r, c) = colour` or inclusive rectangles `(r1..r2, c1..c2) = colour`:\n"
            "PATCH:\n(r, c) = colour\n"
        )
    shape_hint = f" (exact shape {expected_shape[0]},{expected_shape[1]})" if expected_shape else ""
    return (
        f"Output ONLY the resulting grid{shape_hint} in this exact format:\n"
        "rows,cols:\n1 <digits>\n...\nrows <digits>\n"
    )


def build_verify_train_prompt(
    hypothesis: str,
    check_input: np.ndarray,
    use_patch: bool = False,
    expected_shape: Optional[Tuple[int, int]] = None,
) -> str:
    """Stage 2: test the Stage-1 rule on a training input WITHOUT showing its target."""
    return (
        "Apply the transformation rule below strictly and literally to the input grid.\n\n"
        f"Rule:\n{hypothesis.strip()}\n\n"
        f"Input Grid:\n{format_grid_compact(check_input, with_col_ruler=use_patch)}\n\n"
        + _output_format_instructions(use_patch, expected_shape)
    )


def build_revise_prompt(
    pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    test_input: np.ndarray,
    contract: str,
    previous_hypothesis: str,
    diff_feedback: str,
    check_index: int,
    use_patch: bool = False,
) -> str:
    """Stage 2b: revise the rule once using the exact deterministic diff on the checked training pair."""
    return (
        "Your previous rule did not exactly reproduce Example "
        f"{check_index + 1} when applied literally.\n\n"
        f"Previous rule:\n{previous_hypothesis.strip()}\n\n"
        f"Deterministic check on Example {check_index + 1}:\n{diff_feedback}\n\n"
        f"Verified facts across all examples:\n{contract}\n\n"
        f"{_render_examples(pairs, with_col_ruler=use_patch, include_sparse_diffs=use_patch)}\n\n"
        f"Test Input:\n{format_grid_compact(test_input, with_col_ruler=use_patch)}\n\n"
        "Write a CORRECTED, exact rule in 3 concise numbered bullets (under 150 words, NO grid yet) "
        f"that fixes every mismatch on Example {check_index + 1} and matches all examples."
    )


def build_apply_test_prompt(
    pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    test_input: np.ndarray,
    contract: str,
    hypothesis: str,
    use_patch: bool = False,
    expected_shape: Optional[Tuple[int, int]] = None,
    residual_note: Optional[str] = None,
) -> str:
    """Stage 3: controlled execution on the test input given the verified/revised rule."""
    note = f"\nNote: {residual_note}\n" if residual_note else ""
    return (
        "Apply the verified rule below to produce the Test Output grid."
        f"{note}\n\nVerified facts:\n{contract}\n\n"
        f"Rule:\n{hypothesis.strip()}\n\n"
        f"{_render_examples(pairs, with_col_ruler=use_patch, include_sparse_diffs=use_patch)}\n\n"
        f"Test Input:\n{format_grid_compact(test_input, with_col_ruler=use_patch)}\n\n"
        + _output_format_instructions(use_patch, expected_shape)
    )


def build_repair_prompt(
    test_input: np.ndarray,
    hypothesis: str,
    contract: str,
    previous_reply: str,
    violations: Sequence[str],
    use_patch: bool = False,
    expected_shape: Optional[Tuple[int, int]] = None,
) -> str:
    """Stage 3b: targeted single repair when a strong symbolic invariant or parser failed."""
    issues = "\n".join(f"- {v}" for v in violations)
    return (
        "Your previous Test Output violated verified constraints from the training examples.\n\n"
        f"Violations:\n{issues}\n\n"
        f"Rule:\n{hypothesis.strip()}\n\n"
        f"Verified facts:\n{contract}\n\n"
        f"Test Input:\n{format_grid_compact(test_input, with_col_ruler=use_patch)}\n\n"
        f"Previous reply (excerpt):\n{previous_reply[:1200]}\n\n"
        "Fix all violations above.\n"
        + _output_format_instructions(use_patch, expected_shape)
    )


# ---------------------------------------------------------------------------
# Sandboxed Python code synthesis & verification (`code_controlled` / `residual_code`)
# ---------------------------------------------------------------------------

_ALLOWED_IMPORTS = frozenset({
    "numpy", "scipy", "math", "collections", "itertools", "functools", "copy", "heapq", "typing", "symbolic",
})
_FORBIDDEN_CALLS = frozenset({
    "open", "exec", "eval", "compile", "__import__", "input", "breakpoint", "getattr", "setattr", "delattr",
})

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
_SANDBOX_RUNNER = (
    f"import sys\nsys.path.insert(0, {_REPO_ROOT!r})\n"
    + r"""
import json, collections, itertools, math, copy, heapq
import numpy as np
from scipy import ndimage
from symbolic.cell_features import background
from symbolic.core_ir import CORE_IR_NAMESPACE
from symbolic.selectors import pieces_of

payload = json.loads(sys.stdin.read())
code = payload["code"]
train_ins = [np.asarray(g, dtype=int) for g in payload["train_ins"]]
test_in = np.asarray(payload["test_in"], dtype=int)

ns = {
    "np": np, "numpy": np, "ndimage": ndimage,
    "collections": collections, "Counter": collections.Counter, "defaultdict": collections.defaultdict,
    "deque": collections.deque, "itertools": itertools, "math": math, "copy": copy, "heapq": heapq,
    "background": background, "pieces_of": pieces_of,
}
ns.update(CORE_IR_NAMESPACE)
exec(code, ns, ns)
fn = ns.get("transform")
if not callable(fn):
    raise ValueError("Code must define callable `transform(grid)`")

def _to_grid(val):
    arr = np.asarray(val)
    if arr.ndim != 2 or arr.size == 0 or arr.shape[0] > 60 or arr.shape[1] > 60:
        raise ValueError(f"Invalid output shape {arr.shape}")
    arr = arr.astype(int)
    if arr.min() < 0 or arr.max() > 9:
        raise ValueError(f"Output values out of 0..9: [{int(arr.min())}, {int(arr.max())}]")
    return arr.tolist()

train_outs = [_to_grid(fn(g.copy())) for g in train_ins]
test_out = _to_grid(fn(test_in.copy()))
print(json.dumps({"ok": True, "train_outs": train_outs, "test_out": test_out}))
"""
)


def extract_python_code(reply: str) -> Optional[str]:
    """Extract the `transform(grid)` Python snippet from an LLM reply."""
    if not reply:
        return None
    fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", reply, flags=re.IGNORECASE | re.DOTALL)
    for block in reversed(fenced):
        if "def transform" in block:
            return block.strip()
    if fenced:
        return fenced[-1].strip()
    idx = reply.find("def transform")
    if idx != -1:
        return reply[idx:].strip()
    return None


def _check_code_ast(code: str) -> Optional[str]:
    """Return an error message if `code` fails syntax or sandbox AST safety checks."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _ALLOWED_IMPORTS:
                    return f"Disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in _ALLOWED_IMPORTS:
                return f"Disallowed import from: {node.module}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                return f"Disallowed call: {node.func.id}"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return f"Disallowed dunder attribute: {node.attr}"
    return None


@dataclass
class CodeExecResult:
    ok: bool
    all_exact: bool = False
    mean_acc: float = 0.0
    train_grids: Optional[List[np.ndarray]] = None
    test_grid: Optional[np.ndarray] = None
    feedback: str = ""
    error: Optional[str] = None


def execute_transform_code(
    code: str,
    train_pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    test_input: np.ndarray,
    timeout_s: float = 2.5,
) -> CodeExecResult:
    """Safely execute `transform(grid)` in an isolated subprocess with hard timeout."""
    ast_err = _check_code_ast(code)
    if ast_err is not None:
        return CodeExecResult(ok=False, error=ast_err, feedback=f"Code rejected: {ast_err}")

    payload = json.dumps({
        "code": code,
        "train_ins": [np.asarray(i, dtype=int).tolist() for i, _ in train_pairs],
        "test_in": np.asarray(test_input, dtype=int).tolist(),
    })
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _SANDBOX_RUNNER],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return CodeExecResult(ok=False, error="TimeoutExpired", feedback=f"Execution timed out after {timeout_s}s.")

    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "RuntimeError").strip().splitlines()
        msg = " | ".join(err_tail[-3:])[:400]
        return CodeExecResult(ok=False, error=msg, feedback=f"Execution failed: {msg}")

    try:
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        train_preds = [np.asarray(g, dtype=int) for g in data["train_outs"]]
        test_pred = np.asarray(data["test_out"], dtype=int)
    except Exception as exc:  # noqa: BLE001
        return CodeExecResult(ok=False, error=str(exc), feedback=f"Malformed sandbox output: {exc}")

    fb_lines = []
    accs = []
    all_exact = True
    for idx, ((_, tgt), pred) in enumerate(zip(train_pairs, train_preds), 1):
        exact, acc, diff_msg = format_grid_diff(pred, tgt)
        accs.append(acc)
        if not exact:
            all_exact = False
        fb_lines.append(f"Example {idx}: {diff_msg}")
    return CodeExecResult(
        ok=True,
        all_exact=all_exact,
        mean_acc=float(np.mean(accs)) if accs else 0.0,
        train_grids=train_preds,
        test_grid=test_pred,
        feedback="\n".join(fb_lines),
    )


_CODE_HELPERS_SPEC = (
    "Available pre-imported helpers (do NOT use external files/network):\n"
    "- `np` (numpy), `ndimage` (scipy.ndimage), `Counter`, `defaultdict`, `deque`, `math`, `itertools`\n"
    "- `background(grid) -> int` (most frequent colour, 0 on tie)\n"
    "- `pieces_of(grid, bg, level) -> list[Piece]` where level=1 (8-conn any fg), level=2 (8-conn per colour), "
    "'regions'/'enclosed'/'open' (4-conn background patches). Each `Piece` has `.coords` (list of (r,c)), "
    "`.size`, `.min_i/.max_i/.min_j/.max_j`, `.height`, `.width`, `.colours`, `.main_colour`, `.holes`."
)


def format_object_perception(
    pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    test_input: np.ndarray,
    max_objects: int = 14,
) -> str:
    """Deterministic Core Knowledge object-transition perception report (~150-250 tokens).

    Gives code-synthesis arms an explicit view of objects (colours, sizes, bboxes,
    holes) and Example-1 input->output object transitions so the LLM does not have
    to mentally segment large 20x20-30x30 ASCII grids from scratch.
    """
    from symbolic.cell_features import background as bg_of
    from symbolic.object_transitions import analyze_object_transitions
    from symbolic.selectors import pieces_of

    if not pairs:
        return ""
    bgs = [bg_of(inp) for inp, _ in pairs]
    trans = analyze_object_transitions(pairs, bgs)
    lvl = trans.best_level
    parts = []
    if trans.unchanged_frac > 0.02:
        parts.append(f"{trans.unchanged_frac * 100:.0f}% unchanged")
    if trans.recolored_frac > 0.02:
        ctx = " (contextual: 1 col -> multi)" if trans.contextual_recolor > 0.02 else ""
        parts.append(f"{trans.recolored_frac * 100:.0f}% recolored{ctx}")
    if trans.moved_frac > 0.02:
        top_dirs = sorted(trans.direction_weights.items(), key=lambda kv: -kv[1])[:3]
        d_txt = ",".join(f"{d}:{w:.1f}" for d, w in top_dirs if w > 0.05)
        parts.append(f"{trans.moved_frac * 100:.0f}% moved" + (f" ({d_txt})" if d_txt else ""))
    if trans.turned_frac > 0.02:
        parts.append(f"{trans.turned_frac * 100:.0f}% turned/flipped")
    if trans.copied_frac > 0.02:
        parts.append(f"{trans.copied_frac * 100:.0f}% copied")
    if trans.deleted_frac > 0.02:
        parts.append(f"{trans.deleted_frac * 100:.0f}% deleted")
    if trans.added_frac > 0.02:
        parts.append(f"{trans.added_frac * 100:.0f}% added")
    summary = ", ".join(parts) if parts else "shape-changing / global redraw"
    lines = [f"- Object segmentation (level={lvl}, bg={bgs[0]}): {summary}."]

    def _fmt_piece(p) -> str:
        h_txt = f",h={p.holes}" if getattr(p, "holes", 0) else ""
        return f"c={p.main_colour},sz={p.size},box=({p.min_i}:{p.max_i},{p.min_j}:{p.max_j}){h_txt}"

    # Compact Example-1 object diff when segmentation is clean (not pixel-soup)
    inp0, out0 = pairs[0]
    in_pcs = pieces_of(inp0, bgs[0], lvl)
    out_pcs = pieces_of(out0, bg_of(out0), lvl)
    if 1 <= len(in_pcs) <= max_objects and 1 <= len(out_pcs) <= max_objects:
        out_by_coords = {p.coords: j for j, p in enumerate(out_pcs)}
        used_in, used_out = set(), set()
        recol, moved, unch = [], [], 0
        for i, ip in enumerate(in_pcs):
            j = out_by_coords.get(ip.coords)
            if j is not None and j not in used_out:
                used_in.add(i)
                used_out.add(j)
                op = out_pcs[j]
                if ip.main_colour == op.main_colour and ip.colours == op.colours:
                    unch += 1
                else:
                    recol.append(f"[{_fmt_piece(ip)} -> c={op.main_colour}]")
        out_by_shape = {}
        for j, op in enumerate(out_pcs):
            if j not in used_out:
                out_by_shape.setdefault(op.shape, []).append(j)
        for i, ip in enumerate(in_pcs):
            if i in used_in:
                continue
            cands = out_by_shape.get(ip.shape)
            if not cands:
                continue
            best_j = min(
                cands,
                key=lambda j: (
                    out_pcs[j].main_colour != ip.main_colour,
                    abs(out_pcs[j].min_i - ip.min_i) + abs(out_pcs[j].min_j - ip.min_j),
                ),
            )
            cands.remove(best_j)
            used_in.add(i)
            used_out.add(best_j)
            op = out_pcs[best_j]
            moved.append(f"[{_fmt_piece(ip)} -> dr={op.min_i - ip.min_i:+d},dc={op.min_j - ip.min_j:+d}]")
        deleted = [_fmt_piece(in_pcs[i]) for i in range(len(in_pcs)) if i not in used_in]
        added = [_fmt_piece(out_pcs[j]) for j in range(len(out_pcs)) if j not in used_out]
        ex_bits = [f"unchanged={unch}"]
        if recol:
            ex_bits.append("recolored=" + "; ".join(recol[:6]))
        if moved:
            ex_bits.append("moved=" + "; ".join(moved[:6]))
        if deleted:
            ex_bits.append("deleted=" + "; ".join(deleted[:5]))
        if added:
            ex_bits.append("added=" + "; ".join(added[:5]))
        lines.append("- Example 1 object transitions: " + " | ".join(ex_bits))

    te_bg = bg_of(test_input)
    te_pcs = pieces_of(test_input, te_bg, lvl)
    if 1 <= len(te_pcs) <= max_objects:
        lines.append(
            f"- Test input objects ({len(te_pcs)}, level={lvl}, bg={te_bg}): "
            + "; ".join(_fmt_piece(p) for p in te_pcs[:max_objects])
        )
    return "\n".join(lines)


def build_code_induce_prompt(
    pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    test_input: np.ndarray,
    contract: str,
    residual_note: Optional[str] = None,
    perception_note: Optional[str] = None,
) -> str:
    note = f"\nNote: {residual_note}\n" if residual_note else ""
    perc = f"\n\nCore Knowledge object perception:\n{perception_note}" if perception_note else ""
    return (
        "Write a general Python function `def transform(grid: np.ndarray) -> np.ndarray:` that solves "
        "this ARC grid puzzle for EVERY training example and generalizes to the test input. "
        "Do NOT hardcode example-specific coordinates or sizes."
        f"{note}\n\nVerified facts across all examples:\n{contract}{perc}\n\n"
        f"{_CODE_HELPERS_SPEC}\n\n"
        f"{_render_examples(pairs, with_col_ruler=False, include_sparse_diffs=False)}\n\n"
        f"Test Input:\n{format_grid_compact(test_input)}\n\n"
        "First state the rule in 2 short lines, then output a single ```python``` block defining `def transform(grid):`."
    )


def build_code_revise_prompt(
    pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    test_input: np.ndarray,
    contract: str,
    previous_code: str,
    exec_feedback: str,
) -> str:
    return (
        "Your previous `transform(grid)` failed deterministic verification on the training examples.\n\n"
        f"Previous code:\n```python\n{previous_code[:2200]}\n```\n\n"
        f"Exact deterministic test results:\n{exec_feedback}\n\n"
        f"Verified facts:\n{contract}\n\n"
        f"{_CODE_HELPERS_SPEC}\n\n"
        f"{_render_examples(pairs, with_col_ruler=False, include_sparse_diffs=False)}\n\n"
        f"Test Input:\n{format_grid_compact(test_input)}\n\n"
        "Fix the algorithmic bug cleanly (do NOT hardcode per-example outputs) and output a single ```python``` "
        "block with the corrected `def transform(grid):`."
    )


def build_code_contrastive_prompt(
    pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    test_input: np.ndarray,
    contract: str,
    perception_note: str,
    failed_code: str,
    exec_feedback: str,
    mean_acc: float,
) -> str:
    return (
        f"Your first hypothesis only reached {mean_acc * 100:.1f}% accuracy on the training examples "
        "and is likely the WRONG conceptual rule. Do NOT patch or tweak the previous code — abandon that "
        "idea and propose a FUNDAMENTALLY DIFFERENT, clean general Python `def transform(grid):` grounded "
        "in the Core Knowledge object perception below.\n\n"
        f"Failed approach summary (do NOT repeat):\n```python\n{failed_code[:1200]}\n```\n"
        f"Why it failed:\n{exec_feedback[:800]}\n\n"
        f"Verified facts across all examples:\n{contract}\n\n"
        f"Core Knowledge object perception:\n{perception_note}\n\n"
        f"{_CODE_HELPERS_SPEC}\n\n"
        f"{_render_examples(pairs, with_col_ruler=False, include_sparse_diffs=False)}\n\n"
        f"Test Input:\n{format_grid_compact(test_input)}\n\n"
        "First state your NEW, different rule in 2 short lines, then output a single ```python``` block "
        "defining `def transform(grid):`."
    )


def build_ir_induce_prompt(
    pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    test_input: np.ndarray,
    contract: str,
    *,
    rl_ir_starter: Optional[str] = None,
    residual_note: Optional[str] = None,
) -> str:
    from symbolic.core_ir import CORE_IR_SPEC

    starter_block = ""
    if rl_ir_starter:
        starter_block = (
            "\n\nPartial Shared-IR starter program found by RL search (edit, keep, or extend it):\n"
            f"```python\n{rl_ir_starter}\n```"
        )
    note = f"\nNote: {residual_note}\n" if (residual_note and not rl_ir_starter) else ""
    return (
        "Write a SHORT, general `def transform(grid: np.ndarray) -> np.ndarray:` using the Shared "
        "Core-Knowledge IR primitives below (prefer high-level IR ops over manual BFS/flood-fill loops). "
        "Do NOT hardcode example-specific coordinates or sizes."
        f"{note}\n\nVerified facts across all examples:\n{contract}{starter_block}\n\n"
        f"{CORE_IR_SPEC}\n\n"
        f"{_render_examples(pairs, with_col_ruler=False, include_sparse_diffs=False)}\n\n"
        f"Test Input:\n{format_grid_compact(test_input)}\n\n"
        "First state the rule in 2 short lines OUTSIDE the code block, then output a concise ```python``` block "
        "defining `def transform(grid):` (no multi-line docstrings inside the function)."
    )


def build_ir_revise_prompt(
    pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    test_input: np.ndarray,
    contract: str,
    previous_code: str,
    exec_feedback: str,
) -> str:
    from symbolic.core_ir import CORE_IR_SPEC

    return (
        "Your previous Shared-IR `transform(grid)` failed deterministic verification on the training examples.\n\n"
        f"Previous code:\n```python\n{previous_code[:2200]}\n```\n\n"
        f"Exact deterministic test results:\n{exec_feedback}\n\n"
        f"Verified facts:\n{contract}\n\n"
        f"{CORE_IR_SPEC}\n\n"
        f"{_render_examples(pairs, with_col_ruler=False, include_sparse_diffs=False)}\n\n"
        f"Test Input:\n{format_grid_compact(test_input)}\n\n"
        "First state the bug fix in 2 short lines OUTSIDE the code block, then output a single concise ```python``` "
        "block with the corrected `def transform(grid):` (no hardcoding, no multi-line docstrings inside the function)."
    )


# ---------------------------------------------------------------------------
# Protocol execution engine
# ---------------------------------------------------------------------------

@dataclass
class ControlledConfig:
    """Configuration for one run of `run_controlled_protocol`."""
    arm: str = "controlled_full"
    use_patch: bool = True
    patch_max_change_frac: float = 0.20
    induce_max_tokens: int = 350
    verify_max_tokens: int = 600
    revise_max_tokens: int = 350
    apply_max_tokens: int = 1200
    code_max_tokens: int = 1100
    max_revisions: int = 1
    code_max_revisions: int = 2
    max_repairs: int = 1
    code_timeout_s: float = 2.5


@dataclass
class StepRecord:
    """Transparent audit entry for one LLM call inside the controlled protocol."""
    stage: str
    prompt_chars: int
    reply_chars: int
    seconds: float
    outcome: str
    reply_excerpt: str = ""


@dataclass
class ControlledResult:
    """Structured output of `run_controlled_protocol`, including confidence signals."""
    arm: str
    grid: Optional[np.ndarray] = None
    hypothesis: str = ""
    revised_hypothesis: Optional[str] = None
    train_check_passed: bool = False
    train_check_accuracy: float = 0.0
    invariants_ok: bool = False
    invariants_notes: List[str] = field(default_factory=list)
    used_residual: bool = False
    residual_desc: Optional[str] = None
    used_patch_format: bool = False
    parse_mode: Optional[str] = None
    calls: int = 0
    total_prompt_chars: int = 0
    total_reply_chars: int = 0
    seconds: float = 0.0
    trace: List[StepRecord] = field(default_factory=list)


def make_runner_ask_fn(runner: Any) -> AskFn:
    """Wrap a `subsymbolic.llm_runtime.BaseRunner` as `ask_fn(prompt, max_tokens) -> str`
    without reloading the server between stages."""
    def ask(prompt: str, max_tokens: int) -> str:
        gen_kwargs = getattr(runner, "generation_kwargs", None)
        if isinstance(gen_kwargs, dict) and "max_tokens" in gen_kwargs:
            prev = gen_kwargs["max_tokens"]
            gen_kwargs["max_tokens"] = max_tokens
            try:
                return runner.generate(prompt)
            finally:
                gen_kwargs["max_tokens"] = prev
        return runner.generate(prompt)

    return ask


def run_controlled_protocol(
    pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    test_input: np.ndarray,
    ask_fn: AskFn,
    config: Optional[ControlledConfig] = None,
    residual: Optional[ResidualPrefix] = None,
) -> ControlledResult:
    """Execute the configured ablation arm (`ARMS`) using `ask_fn(prompt, max_tokens) -> str`."""
    cfg = config if config is not None else ControlledConfig()
    if cfg.arm not in ARMS:
        raise ValueError(f"Unknown arm {cfg.arm!r}; expected one of {ARMS}")

    began = time.perf_counter()
    res = ControlledResult(arm=cfg.arm)

    # Apply residual handoff:
    # - For `ir_bidirectional`, prefer exporting RL's shape prefix as editable Shared-IR code
    #   on the ORIGINAL clean grids (true shared language!) instead of mutating grids opaquely.
    # - For legacy residual arms (or non-exportable prefixes), hand over residual grids.
    active_pairs = [(np.asarray(i, dtype=int), np.asarray(o, dtype=int)) for i, o in pairs]
    active_test = np.asarray(test_input, dtype=int)
    residual_note: Optional[str] = None
    rl_ir_starter: Optional[str] = None
    if cfg.arm == "ir_bidirectional":
        from symbolic.core_ir import detect_structural_ir_starter, rl_prefix_to_ir

        if residual is not None:
            rl_steps = residual.program[1:] if (residual.program and residual.program[0] == residual.transform) else residual.program
            rl_ir_starter = rl_prefix_to_ir(residual.transform, rl_steps)
            res.used_residual = True
            res.residual_desc = " -> ".join(residual.program)
            if rl_ir_starter is None:
                active_pairs = residual.train_pairs
                active_test = residual.test_input
                residual_note = residual.description
        if rl_ir_starter is None and not res.used_residual:
            detected = detect_structural_ir_starter(active_pairs, active_test)
            if detected is not None:
                tag, rl_ir_starter = detected
                res.used_residual = True
                res.residual_desc = tag
    elif cfg.arm in ("residual_controlled", "residual_code", "perception_code", "contrastive_code") and residual is not None:
        active_pairs = residual.train_pairs
        active_test = residual.test_input
        residual_note = residual.description
        res.used_residual = True
        res.residual_desc = " -> ".join(residual.program)

    def call_llm(stage: str, prompt: str, max_tokens: int) -> Tuple[str, float]:
        t0 = time.perf_counter()
        reply = ask_fn(prompt, max_tokens) or ""
        dt = time.perf_counter() - t0
        res.calls += 1
        res.total_prompt_chars += len(prompt)
        res.total_reply_chars += len(reply)
        return reply, dt

    inv = learn(active_pairs)
    expected_shape = _expected_shape(inv.shape_rule, active_test.shape) if inv.shape_rule is not None else None

    # ---- Arm A: single-pass baseline ----
    if cfg.arm == "baseline_1pass":
        prompt = build_baseline_prompt(active_pairs, active_test)
        reply, dt = call_llm("baseline_1pass", prompt, cfg.apply_max_tokens)
        grid, mode = parse_reply(reply, base_grid=active_test, allow_patch=False)
        res.grid = grid
        res.parse_mode = mode
        if grid is not None:
            viols = check(inv, active_test, grid)
            res.invariants_notes = [v.message for v in viols]
            res.invariants_ok = not any(v.severity == STRONG for v in viols)
        res.trace.append(StepRecord(
            stage="baseline_1pass", prompt_chars=len(prompt), reply_chars=len(reply),
            seconds=round(dt, 2), outcome=f"parsed={grid is not None} inv_ok={res.invariants_ok}",
            reply_excerpt=reply[:400],
        ))
        res.seconds = round(time.perf_counter() - began, 2)
        return res

    # ---- Arms E..K: verified code / Shared-IR synthesis ----
    if cfg.arm in (
        "code_controlled",
        "code_rl_complete",
        "residual_code",
        "perception_code",
        "contrastive_code",
        "ir_shared",
        "ir_bidirectional",
    ):
        is_ir = cfg.arm in ("ir_shared", "ir_bidirectional")
        contract = format_invariants_contract(active_pairs, active_test, invariants=inv)
        perception_note = (
            format_object_perception(active_pairs, active_test)
            if cfg.arm in ("perception_code", "contrastive_code")
            else None
        )
        if is_ir:
            prompt = build_ir_induce_prompt(
                active_pairs, active_test, contract,
                rl_ir_starter=rl_ir_starter, residual_note=residual_note,
            )
        else:
            prompt = build_code_induce_prompt(
                active_pairs, active_test, contract,
                residual_note=residual_note,
                perception_note=perception_note if cfg.arm == "perception_code" else None,
            )
        best_grid: Optional[np.ndarray] = None
        best_train_grids: Optional[List[np.ndarray]] = None
        best_acc = -1.0
        best_exact = False
        best_inv_ok = False
        best_inv_notes: List[str] = []
        best_code = ""
        best_feedback = ""
        last_code = ""
        last_feedback = ""
        last_acc = 0.0

        for attempt in range(1 + cfg.code_max_revisions):
            if attempt == 0:
                stage = "ir_induce" if is_ir else "code_induce"
                cur_prompt = prompt
            elif cfg.arm == "contrastive_code" and attempt == 1 and last_acc < 0.85:
                stage = "code_contrastive_1"
                cur_prompt = build_code_contrastive_prompt(
                    active_pairs, active_test, contract, perception_note or "",
                    last_code, last_feedback, last_acc,
                )
            else:
                stage = (f"ir_revise_{attempt}" if is_ir else f"code_revise_{attempt}")
                # For contrastive_code attempt >= 2, debug whichever branch scored highest
                rev_code = best_code if (cfg.arm == "contrastive_code" and best_code) else last_code
                rev_fb = best_feedback if (cfg.arm == "contrastive_code" and best_code) else last_feedback
                cur_prompt = (
                    build_ir_revise_prompt(active_pairs, active_test, contract, rev_code, rev_fb)
                    if is_ir
                    else build_code_revise_prompt(active_pairs, active_test, contract, rev_code, rev_fb)
                )
            reply, dt = call_llm(stage, cur_prompt, cfg.code_max_tokens)
            code = extract_python_code(reply)
            if attempt == 0:
                res.hypothesis = (code or reply).strip()[:4000]
            else:
                res.revised_hypothesis = (code or reply).strip()[:4000]

            if not code:
                last_code = ""
                last_feedback = "No ```python``` block defining `def transform(grid):` was found."
                last_acc = 0.0
                res.trace.append(StepRecord(
                    stage=stage, prompt_chars=len(cur_prompt), reply_chars=len(reply),
                    seconds=round(dt, 2), outcome="no_code", reply_excerpt=reply[:400],
                ))
                continue

            exec_res = execute_transform_code(code, active_pairs, active_test, timeout_s=cfg.code_timeout_s)
            last_code = code
            last_feedback = exec_res.feedback
            last_acc = exec_res.mean_acc if exec_res.ok else 0.0
            inv_ok = False
            inv_notes: List[str] = []
            if exec_res.test_grid is not None:
                viols = check(inv, active_test, exec_res.test_grid)
                inv_notes = [v.message for v in viols]
                inv_ok = not any(v.severity == STRONG for v in viols)
                if not inv_ok:
                    last_feedback += "\nTest output invariant warnings: " + "; ".join(inv_notes)

            res.trace.append(StepRecord(
                stage=stage, prompt_chars=len(cur_prompt), reply_chars=len(reply),
                seconds=round(dt, 2),
                outcome=f"ok={exec_res.ok} exact={exec_res.all_exact} acc={exec_res.mean_acc:.3f} inv_ok={inv_ok}",
                reply_excerpt=exec_res.feedback[:400],
            ))
            if exec_res.ok and exec_res.test_grid is not None:
                score = (int(exec_res.all_exact), int(inv_ok), exec_res.mean_acc)
                best_score = (int(best_exact), int(best_inv_ok), best_acc)
                if best_grid is None or score > best_score:
                    best_grid = exec_res.test_grid
                    best_train_grids = exec_res.train_grids
                    best_acc = exec_res.mean_acc
                    best_exact = exec_res.all_exact
                    best_inv_ok = inv_ok
                    best_inv_notes = inv_notes
                    best_code = code
                    best_feedback = last_feedback
            if exec_res.all_exact and inv_ok:
                break

        # Direction 2 (LLM -> CPU-RL completion): if `code_rl_complete` or `ir_bidirectional`
        # produced a strong shape-exact partial program (`0.65 <= acc < 1.0`), let zero-training
        # CPU RL (`cellular_rl` with input-preservation -> `reactive_policy`) finish the residual
        # with strict LOO verification (zero extra LLM tokens).
        if (
            cfg.arm in ("code_rl_complete", "ir_bidirectional")
            and not (best_exact and best_inv_ok)
            and best_grid is not None
            and best_train_grids is not None
            and best_acc >= 0.65
            and all(m.shape == tgt.shape for m, (_, tgt) in zip(best_train_grids, active_pairs))
        ):
            res_pairs = [(m, tgt) for m, (_, tgt) in zip(best_train_grids, active_pairs)]
            orig_ins = [inp for inp, _ in active_pairs]
            t_rl = time.perf_counter()
            from rl.cellular_rl import solve_cellular_policy
            from rl.reactive_policy import solve_reactive_policy

            cf = solve_cellular_policy(
                res_pairs, best_grid, seconds=0.55, min_loo_rate=0.75,
                orig_inputs=orig_ins, orig_test=active_test,
            )
            completed_grid: Optional[np.ndarray] = None
            comp_stage = ""
            comp_desc = ""
            if cf.verified and cf.test_grid is not None:
                completed_grid = cf.test_grid
                comp_stage = "rl_complete_cellular"
                comp_desc = "; ".join(cf.program)
            else:
                rf = solve_reactive_policy(
                    res_pairs, best_grid, seconds=1.2, min_loo_rate=0.75,
                    orig_inputs=orig_ins, orig_test=active_test,
                )
                if rf.verified and rf.test_grid is not None:
                    completed_grid = rf.test_grid
                    comp_stage = "rl_complete_reactive"
                    comp_desc = "; ".join(rf.program)
            if completed_grid is not None:
                viols = check(inv, active_test, completed_grid)
                c_inv_ok = not any(v.severity == STRONG for v in viols)
                res.trace.append(StepRecord(
                    stage=comp_stage, prompt_chars=0, reply_chars=0,
                    seconds=round(time.perf_counter() - t_rl, 2),
                    outcome=f"ok=True exact=True acc=1.000 inv_ok={c_inv_ok}",
                    reply_excerpt=comp_desc[:400],
                ))
                if c_inv_ok:
                    best_grid = completed_grid
                    best_exact = True
                    best_acc = 1.0
                    best_inv_ok = True
                    best_inv_notes = [v.message for v in viols]
                    res.used_residual = True
                    res.residual_desc = (
                        (res.residual_desc + " + " if res.residual_desc else "") + f"{comp_stage}: {comp_desc}"
                    )

        res.grid = best_grid
        res.parse_mode = ("core_ir" if is_ir else "python") if best_grid is not None else None
        res.train_check_passed = best_exact and best_inv_ok
        res.train_check_accuracy = round(max(best_acc, 0.0), 4)
        res.invariants_ok = best_inv_ok
        res.invariants_notes = best_inv_notes
        res.seconds = round(time.perf_counter() - began, 2)
        return res

    # ---- Controlled arms (B, C, D) ----
    use_patch = (
        cfg.use_patch
        and cfg.arm in ("controlled_full", "residual_controlled")
        and is_sparse_patch_eligible(active_pairs, max_change_frac=cfg.patch_max_change_frac)
    )
    res.used_patch_format = use_patch
    contract = format_invariants_contract(active_pairs, active_test, invariants=inv)

    # Stage 1: INDUCE (concise rule without rendering a grid)
    induce_prompt = build_induce_prompt(
        active_pairs, active_test, contract, residual_note=residual_note, use_patch=use_patch,
    )
    hypothesis, dt = call_llm("induce", induce_prompt, cfg.induce_max_tokens)
    res.hypothesis = hypothesis.strip()
    res.trace.append(StepRecord(
        stage="induce", prompt_chars=len(induce_prompt), reply_chars=len(hypothesis),
        seconds=round(dt, 2), outcome="ok", reply_excerpt=res.hypothesis[:500],
    ))

    active_hypothesis = res.hypothesis

    # Stage 2: VERIFY_ON_TRAIN (+ at most 1 REVISE on deterministic diff)
    if cfg.arm in ("controlled_full", "residual_controlled") and len(active_pairs) >= 1:
        check_idx = len(active_pairs) - 1
        chk_in, chk_out = active_pairs[check_idx]
        chk_exp_shape = _expected_shape(inv.shape_rule, chk_in.shape) if inv.shape_rule is not None else None

        v_prompt = build_verify_train_prompt(
            active_hypothesis, chk_in, use_patch=use_patch, expected_shape=chk_exp_shape,
        )
        v_reply, dt = call_llm("verify_train", v_prompt, cfg.verify_max_tokens)
        v_grid, v_mode = parse_reply(v_reply, base_grid=chk_in, allow_patch=use_patch)
        exact, acc, diff_msg = format_grid_diff(v_grid, chk_out)
        res.train_check_passed = exact
        res.train_check_accuracy = round(acc, 4)
        res.trace.append(StepRecord(
            stage="verify_train", prompt_chars=len(v_prompt), reply_chars=len(v_reply),
            seconds=round(dt, 2), outcome=f"exact={exact} acc={acc:.3f} mode={v_mode}",
            reply_excerpt=diff_msg[:400],
        ))

        if not exact and cfg.max_revisions >= 1:
            rev_prompt = build_revise_prompt(
                active_pairs, active_test, contract, active_hypothesis, diff_msg, check_idx,
                use_patch=use_patch,
            )
            revised, dt = call_llm("revise", rev_prompt, cfg.revise_max_tokens)
            res.revised_hypothesis = revised.strip()
            active_hypothesis = res.revised_hypothesis or active_hypothesis
            res.trace.append(StepRecord(
                stage="revise", prompt_chars=len(rev_prompt), reply_chars=len(revised),
                seconds=round(dt, 2), outcome="revised", reply_excerpt=active_hypothesis[:500],
            ))

    # Stage 3: APPLY_TEST (+ at most 1 targeted REPAIR on parse failure / strong invariant violation)
    apply_prompt = build_apply_test_prompt(
        active_pairs, active_test, contract, active_hypothesis,
        use_patch=use_patch, expected_shape=expected_shape, residual_note=residual_note,
    )
    reply, dt = call_llm("apply_test", apply_prompt, cfg.apply_max_tokens)
    grid, mode = parse_reply(reply, base_grid=active_test, allow_patch=use_patch)
    strong_msgs: List[str] = []
    all_msgs: List[str] = []
    if grid is None:
        strong_msgs = ["Reply could not be parsed as a valid grid or PATCH block."]
        all_msgs = list(strong_msgs)
    else:
        viols = check(inv, active_test, grid)
        all_msgs = [v.message for v in viols]
        strong_msgs = [v.message for v in viols if v.severity == STRONG]
    res.trace.append(StepRecord(
        stage="apply_test", prompt_chars=len(apply_prompt), reply_chars=len(reply),
        seconds=round(dt, 2), outcome=f"parsed={grid is not None} mode={mode} strong_viols={len(strong_msgs)}",
        reply_excerpt=reply[:400],
    ))

    if strong_msgs and cfg.max_repairs >= 1:
        rep_prompt = build_repair_prompt(
            active_test, active_hypothesis, contract, reply, strong_msgs,
            use_patch=use_patch, expected_shape=expected_shape,
        )
        rep_reply, dt = call_llm("repair_test", rep_prompt, cfg.apply_max_tokens)
        rep_grid, rep_mode = parse_reply(rep_reply, base_grid=active_test, allow_patch=use_patch)
        rep_strong: List[str] = []
        rep_all: List[str] = []
        if rep_grid is None:
            rep_strong = ["Reply could not be parsed as a valid grid or PATCH block."]
            rep_all = list(rep_strong)
        else:
            viols2 = check(inv, active_test, rep_grid)
            rep_all = [v.message for v in viols2]
            rep_strong = [v.message for v in viols2 if v.severity == STRONG]
        res.trace.append(StepRecord(
            stage="repair_test", prompt_chars=len(rep_prompt), reply_chars=len(rep_reply),
            seconds=round(dt, 2), outcome=f"parsed={rep_grid is not None} mode={rep_mode} strong_viols={len(rep_strong)}",
            reply_excerpt=rep_reply[:400],
        ))
        # Accept repaired grid if it is parsed and has strictly fewer strong violations (or original failed to parse).
        if rep_grid is not None and (grid is None or len(rep_strong) < len(strong_msgs)):
            grid, mode, strong_msgs, all_msgs = rep_grid, rep_mode, rep_strong, rep_all

    res.grid = grid
    res.parse_mode = mode
    res.invariants_notes = all_msgs
    res.invariants_ok = grid is not None and len(strong_msgs) == 0
    res.seconds = round(time.perf_counter() - began, 2)
    return res
