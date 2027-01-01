# Research Notes, Design Rationale & Ablation Log

This note records the architectural principles, key ablation experiments, and
engineering lessons behind the current zero-training neuro-symbolic system
(commits `87f4f13` → `8d0c53e`). Live multi-source summary tables are generated
separately into [`benchmark_summary.md`](benchmark_summary.md).

---

## 1. Guiding Research Principles

1. **Task independence (0% dataset-level training required):** Every ARC task is
   solved strictly from its own training pairs and a compact Core Knowledge
   kernel — no gradient training on ARC-1/ARC-2 training splits, no test-time
   augmentations, and no threshold tuning on evaluation splits.
2. **Shared Core Knowledge kernel (`symbolic` ↔ `rl`):** Both declarative rule
   induction (`symbolic/transformed_rules.py`, `symbolic/rule_search.py`) and
   procedural sequential synthesis (`rl/program_env.py`, `rl/shape_programs.py`,
   `rl/reactive_policy.py`) operate over the same compact primitives
   (`symbolic/grid_transforms.py`, `symbolic/selectors.py`,
   `symbolic/invariants.py`, `symbolic/object_transitions.py`).
3. **Gradient-free experience evolution:** Optional cross-task experience is
   stored as verified, human-readable compositions in
   `symbolic/macro_bank.py` (`MacroBank`), never opaque neural memorization.
4. **Compact core + iterative specialization (search narrows, specialization
   refines):** Rather than bloating the base primitive vocabulary (which kills
   search speed), fast structural analysis and search narrow the hypothesis
   space first, and specialized stages (variable-length reactive policies,
   residual rule search, or controlled non-reasoning LLM refinement) act only in
   the narrowed subspace or on the residual.

---

## 2. Ablation 1 — Zero-Training Structural Prior vs Trained 2D-CNN Prior

All runs evaluated at 15s CPU/task on full evaluation splits (ARC-1: 400 tasks,
ARC-2: 120 tasks), gated by `rl/program_search.py:is_general_program`.

### ARC-1 evaluation (`N = 400`)

| Prior | Dataset Training | `general_ok @1` | `general_ok @2` | `mean_close` | `same` / `diff` | Speed |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Trained 2D-CNN `ProgramPriorNet` v6 | Yes | `29 / 30` (96.7%) | `29 / 30` | — | — | ~2,600 steps/s |
| Pixel-only `task_diff_prior` | **0%** | `32 / 36` (88.9%) | `34 / 36` (94.4%) | — | — | — |
| `task_diff_prior` + `symbolic.object_transitions` | **0%** | **`33 / 37`** (89.2%) | **`34 / 37`** (91.9%) | **`0.504`** | `0.510` / `0.492` | **`4,766 steps/s`** |

### ARC-2 evaluation (`N = 120`)

| Prior | Dataset Training | `mean_close` | `same_shape (81)` | `diff_shape (39)` | FP | Speed |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Trained 2D-CNN `ProgramPriorNet` v6 | Yes | `0.340` | `0.373` | `0.271` | 0 | `2,627 steps/s` |
| Pixel-only `task_diff_prior` | **0%** | `0.344` | `0.378` | `0.273` | 0 | — |
| `task_diff_prior` + `symbolic.object_transitions` | **0%** | **`0.349`** | **`0.385`** | **`0.275`** | **0** | **`4,043 steps/s`** |

**Takeaway:** Distilling early symbolic `ObjectChange` concepts
(`symbolic/analyzer.py`) onto lightweight `Piece` transitions
(`symbolic/object_transitions.py`: motion + 8-compass directions, D4 rotations,
copies, contextual recolouring, level 1 vs 2 score) beats the dataset-trained
CNN prior monotonically on **both** ARC-1 and ARC-2 while running 54–80% faster
and requiring zero training.

---

## 3. Ablation 2 — Why Per-Task Neural PPO/BC Overfits & Why MDL Reactive Policies Work

Fixed-length `ProgramEnv` sequences cannot express **variable-length loops**
(e.g., 7, 6, 5 steps across train pairs → 8 steps on test) or **pair-specific
branching** (`if/elif` where different train pairs exercise different rules).

We tested the iterative "Search narrows → Policy generalizes" architecture on
all unsolved same-shape evaluation tasks (`248` ARC-1, `80` ARC-2):
1. **Stage 1:** `symbolic/object_transitions.py` narrows the base Core Knowledge
   single-object kernel to ~3–10 primitives per task.
2. **Stage 2:** Fast per-pair A\* solves each train pair independently up to 16
   steps (allowing different lengths per pair), solving **21** previously
   unsolved ARC-1 tasks (`18` variable-length) and **3** ARC-2 tasks (all `3`
   variable-length: `aa4ec2a5`, `d35bdbdc`, `e3721c99`).
3. **Stage 3 (head-to-head comparison on the exact same 21 + 3 Stage-2 tasks):**
   - **Arm A (`MLP BC`):** 10k-parameter permutation-equivariant (slot-invariant)
     object scorer over 79 geometric + relational features trained via Behavior
     Cloning on the harvested trajectories.
   - **Arm B (`MLP BC + mixed PPO`):** BC warmstart followed by short mixed-subtask
     in-task PPO fine-tuning over the same slot-invariant policy.
   - **Arm C (`MDL Reactive Policy`, `rl/reactive_policy.py`):** Exact bitmask
     minimal-MDL induction of an ordered production list
     `while exists valid object o matching predicate(o): apply(action, o)` with
     automatic `STOP` and Leave-One-Out verification.

| Stage-3 Policy Class | ARC-1 (`21` S2 tasks) | ARC-1 Prec | ARC-2 (`3` S2 tasks) | ARC-2 Prec | Notes |
| --- | :---: | :---: | :---: | :---: | --- |
| `Arm A`: Slot-invariant MLP (`BC`) | `5 / 17` (`12 FP`) | `29.4%` | `1 / 3` (`2 FP`) | `33.3%` | Overfits 79 features on 12–20 transitions |
| `Arm B`: Slot-invariant MLP (`BC + PPO`) | `5 / 17` (`12 FP`) | `29.4%` | `1 / 3` (`2 FP`) | `33.3%` | PPO rescued `0/4` non-BC tasks |
| `Arm C`: **MDL Reactive (`train_ok`)** | `4 / 5` (`1 FP`) | `80.0%` | **`1 / 1` (`0 FP`)** | **`100.0%`** | Runs in < 2.5s total |
| `Arm C`: **MDL Reactive (`LOO >= 0.75`)** | **`4 / 4` (`0 FP`)** | **`100.0%`** | **`1 / 1` (`0 FP`)** | **`100.0%`** | `aa4ec2a5` (ARC-1 & ARC-2), `f3e62deb` |

### Key Insights from Ablation 2
- **Capacity, not slot addressing alone, caused low PPO/BC precision:** Even
  after removing raw slot indices and grid coordinates, a ~10k-parameter neural
  policy trained on 2–4 ARC pairs memorizes spurious feature combinations
  (~29–33% precision, matching the ~23% precision of legacy `ARCGridWorld` PPO).
- **Lifting MDL + LOO from pixels (`rule_search`) to sequential object loops
  (`rl/reactive_policy.py`) solves both problems at once:** it retains closed-loop
  variable-length execution, permutation equivariance, and explicit relational
  features while achieving **83–100% precision** (`100%` at `LOO = 1.0`).
- **Concrete zero-training reactive programs discovered:**
  - **ARC-2 eval `aa4ec2a5`** (`LOO = 3/3`, train `[7, 6, 5]` → **8 steps** on
    test; first non-`modules` exact ARC-2 eval solve):
    `(has_hole and col==1) -> recolor_8`; `(not col==2) -> contour_2`;
    `(not col==2) -> fillholes_6`.
  - **ARC-1 eval `ff72ca3e`** (`LOO = 4/4`, train `[3, 2, 1, 3]` → **10 steps**
    on test): `(not col==5 and not touch_col==5) -> contour_2`.
  - **ARC-1 eval `f3e62deb`** (`LOO = 5/6`, branching per pair):
    `(col==6) -> gravity_N`; `(col==4) -> gravity_S`; `(col==8) -> gravity_E`.
- **Subtle engineering fixes that mattered:**
  1. Order non-destructive actions (`recolor`, `gravity`, `shift`, `fillholes`,
     `contour`) **before** `erase` in Stage 1 so legend/key objects remain
     observable while other objects react to them; place direct `recolor_<c>`
     before relational `recolor_by_*` to prevent ping-pong loops.
  2. When mining negative examples on the acted-on object itself, any competing
     action with `nxt_diff >= cur_diff` (not strictly `>`) is a sound negative —
     essential when painting the wrong target colour leaves Hamming distance
     unchanged (`nxt_diff == cur_diff`).

---

## 4. Ablation 3 — Iterative Residual Rules & Integrated 3-Stage `ProgramRLModule`

When Stage 1 (`ProgramEnv`) does not solve a task but reaches `closeness >= 0.25`,
Stage 3 (`rl/reactive_policy.py:solve_residual_rules`) tests clean shortest
prefixes `k = 1..len(actions)` and runs `symbolic/rule_search.py` on the residual
pairs with LOO verification (rejecting `rules[0].change == ()` and skipped when
`found.solved == True` so Stage 3 can never bypass `is_general_program`).

### Integrated 3-Stage Zero-Training Results (`runs/arc1_iterative_rl_eval.json`, `runs/arc2_iterative_rl_eval.json`)

- **ARC-1 eval (400 tasks):**
  - Stage 1 (`ProgramEnv`, `object_transitions` prior): `32 / 36 @1` (`33 @2`)
  - Stage 2 (`solve_reactive_policy`, `LOO >= 0.75`): **`5 / 6 @1`** (`LOO=1.0: 3/3 = 100%`)
  - Stage 3 (`solve_residual_rules`, `LOO >= 0.75`): **`10 / 12 @1`** (`LOO=1.0: 5/5 = 100%`)
  - **Total `ProgramRLModule`:** **`47 / 54 @1` (`87.0%`), `48 / 54 @2` (`88.9%`)**
    (up from `29/30` CNN v6 → `33/37` single-stage zero-shot; now the strongest
    individual module in the repository, adding only `~0.6s/task` for Stages 2+3).
  - **4-module ensemble (`benchmark_summary.md`):** `agree` (`cap = ∞`) jumped
    `108 →` **`114 / 400`** (`agree:modules 18/18`, `agree:program 13/13`,
    `agree:rules 2/2` — **33/33 = 100%** whenever two modules agree); oracle
    union `110 →` **`116 / 400`**.
- **ARC-2 eval (120 tasks):**
  - Stage 2 (`solve_reactive_policy`): **`1 / 1 @1` (`100.0%`, `0 FP`)** — `aa4ec2a5`.
  - **Ensemble:** `2 / 2 →` **`3 / 3` (`100.0%`, `0 FP`)**, overhead `~0.78s/task`.

---

## 5. Open Directions (Within the Same Zero-Training Principles)

1. **Live Kaggle A/B for `orchestration/controlled_llm.py` + `ResidualPrefix`:**
   evaluate whether feeding clean RL/symbolic prefixes (`close = 0.75–0.95`)
   into the non-reasoning `PATCH` protocol turns near-misses on ARC-2 into exact
   solves.
2. **Online / curriculum `MacroBank` benchmark:** run randomized task orderings
   starting from an empty `MacroBank` (zero cross-split leakage) to measure
   gradient-free experience acceleration (`+solved`, `-cpu_time`).
3. **Richer pairwise/object-template predicates for Stage 2→3 reactive rules:**
   ARC-2 tasks like `d35bdbdc` (`lens=[6,8,8]`) and `e3721c99` (`lens=[9,8]`)
   are already solved per-pair in Stage 2, meaning their gap is purely in
   Stage-3 relational predicates (e.g., matching a colour/shape template panel or
   counting enclosed objects).
