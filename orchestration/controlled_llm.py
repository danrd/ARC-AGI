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

import re
import time
from dataclasses import dataclass, field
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
    if len(path) > max_steps:
        return None
    if not path and tf == "identity":
        return None

    from rl.program_search import generalization_stats
    from rl.shape_programs import apply_shape_transform

    if path and env is not None:
        stats = generalization_stats(env, path)
        if stats["brittle_selectors"] > 0 or stats["noop_pairs"] > 0 or stats["regressive_steps"] > 0:
            return None

    norm_pairs = [(np.asarray(i, dtype=int), np.asarray(o, dtype=int)) for i, o in pairs]
    norm_test = np.asarray(test_input, dtype=int)
    prog_actions = [act for _, act in path]

    mid_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    for inp, tgt in norm_pairs:
        pre = inp if tf == "identity" else apply_shape_transform(tf, inp)
        if pre is None or pre.shape != tgt.shape:
            return None
        mid = env.run(prog_actions, pre) if (prog_actions and env is not None) else pre
        if mid is None or mid.shape != tgt.shape:
            return None
        if inp.shape == tgt.shape:
            # Strict monotonicity: must not break any already-correct cell, and must reduce error.
            if ((inp == tgt) & (mid != tgt)).any():
                return None
            if int((mid != tgt).sum()) >= int((inp != tgt).sum()):
                return None
        mid_pairs.append((mid, tgt))

    pre_test = norm_test if tf == "identity" else apply_shape_transform(tf, norm_test)
    if pre_test is None:
        return None
    mid_test = env.run(prog_actions, pre_test) if (prog_actions and env is not None) else pre_test
    if mid_test is None:
        return None

    parts = ([] if tf == "identity" else [tf]) + [f"{a.name}({a.first})" for a in prog_actions]
    desc = (
        f"A verified preliminary transform ({' -> '.join(parts)}) already aligned the grids "
        f"and closed {shape_found.closeness * 100:.0f}% of the difference without breaking any "
        f"training cells. Only the remaining difference below needs to be completed."
    )
    return ResidualPrefix(
        transform=tf,
        program=list(shape_found.program),
        closeness=float(shape_found.closeness),
        train_pairs=mid_pairs,
        test_input=mid_test,
        description=desc,
    )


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
    max_revisions: int = 1
    max_repairs: int = 1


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

    # Apply residual handoff only for `residual_controlled` when a verified prefix is supplied.
    active_pairs = [(np.asarray(i, dtype=int), np.asarray(o, dtype=int)) for i, o in pairs]
    active_test = np.asarray(test_input, dtype=int)
    residual_note: Optional[str] = None
    if cfg.arm == "residual_controlled" and residual is not None:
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
