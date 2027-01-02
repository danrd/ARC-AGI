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

## 5. Ablation 4 — Relational Match Actions, Joint MDL & Cascade `erase`

Diagnosing Stage-2 ARC-2 misses (`e3721c99`, `d35bdbdc`) revealed three general
Core Knowledge gaps in `rl/reactive_policy.py`:

1. **Property-match lookups (`recolor_by_holes_match`, `recolor_by_area_match`,
   `recolor_by_enclosed_match`):** colour-free generalizations of
   `recolor_by_shape_match` with grid-spanning divider filtering (`_is_divider`:
   thin/hollow objects touching ≥ 2 grid edges are panel dividers, not legend
   samples) plus corresponding predicates (`has_*_twin_diff_col`,
   `has_enclosed_match`, `is_col_inside_other`, `enclosed_cnt_*`).
2. **Joint MDL across rules:** penalising extra distinct predicate symbols
   (`+0.35 * len(distinct_preds)`) prefers reusing an active predicate across
   rules rather than inventing spurious 1-pair predicates during LOO folds.
3. **Decision-list cascade negatives for `erase` + clean two-pass narrowing:**
   `Pass 0` keeps direct actions lean (preserving speed on large grids like
   `aa4ec2a5`), while `Pass 1` replaces constant `recolor_<c>` with colour-free
   relational lookups; `erase` also mines cascade negatives outside objects
   already handled by higher-priority non-destructive rules.

### Updated Zero-Training Results (`benchmark_summary.md`)

- **ARC-2 eval (120 tasks):**
  - Stage 2 `reactive_policy`: **`2 / 2 @1` (`100.0%`, `0 FP`)** — doubled from
    `1/1` by solving **`e3721c99`** (`LOO = 2/2`, `lens = [9, 8] -> 11` steps on
    test, all `900/900` cells exact in `2.79s`):
    `((col==5)) -> recolor_by_holes_match; ((col==5)) -> erase`.
  - **Ensemble:** `3 / 3 ->` **`4 / 4` (`100.0%`, `0 FP`)** (`modules 2/2`,
    `program 2/2`).
- **ARC-1 eval (400 tasks):**
  - Stage 2 `reactive_policy` (3-pass narrowing with spatial/morphological Core
    Knowledge actions `extend_{N,S,E,W}`, `connect_same_col`, `fill_bbox`,
    `hollow_interior`, `dock_aligned_{diff,same}` in Pass 2 +
    `has_unique_touch_col`): **`8 / 10 @1`** (gaining **`fc754716`**, `LOO=4/4`,
    `0.11s` via `gravity_N` + `extend_S/E/W` + `hollow_interior`, and
    **`d931c21c`**, `LOO=3/4`, `1.03s` via `fill_bbox` + `has_unique_touch_col`
    + `contour_2` + `fillholes_3` — **unique across all 4 sources**!).
  - **Total `ProgramRLModule`:** **`51 / 58 @1` (`87.9%`, `20` unique)** —
    combining Stage 1 (`ProgramEnv`), Stage 2 (`reactive_policy` + centroid A*
    tie-breaker: `+d931c21c`, `+fc754716`), and new **Stage 2b
    (`rl/cellular_rl.py`, iterative closed-loop cellular RL)**:
    - `solve_cellular_policy` runs colour-free synchronous cellular propagation
      (`adopt_4nb_nonwall`, `adopt_8nb_nonwall`, `adopt_between_ray`,
      `adopt_dir_{N..SW}`, `paint_<c>`) up to fixed point with strict LOO:
      **`5 / 5` (`100.0%` precision, `0 FP`)** on ARC-1 in just **`7.9s`** total
      (`~30ms/task`), adding 2 new `ProgramRLModule` solves — **`e69241bd`**
      (`7`-step colour-free flood-fill `((not col==5)) -> adopt_4nb_nonwall`,
      `LOO=3/3`) and **`e9ac8c9e`** (`3`-step 2-rule diffusion+erase
      `((col==5)) -> adopt_8nb_nonwall; ((n4_fg_eq_0)) -> paint_0`, `LOO=3/3`).
    - ARC-2 Stage 2 holds **`2 / 2` (`100.0%`, `0 FP`)** with zero regressions
      (Stage 2b cellular: `0/0` in `2.9s`).
- **Negative probes (honestly pruned, zero bloat added):**
  - `diff-shape` Stage-2 handoff (`0 / 76`: `0/14` ARC-2, `0/62` ARC-1):
    cropping removes exterior legend/reference objects needed by reactive rules.
  - Independent divider-panel decomposition (`0 / 27` preserved-divider tasks:
    `split_panels -> CellularRL/ProgramEnv` & `cross_panel_mirror`) and strict
    single-template marker stamping (`0 / 520`): real ARC-2 divider/copy tasks
    couple cross-panel legends rather than operating independently per panel.

---

## 6. Ablation 5 — Online / Curriculum `MacroBank` Benchmark (`scripts/macro_bank_eval.py`)

Starting from an empty `MacroBank()` (0% training split leakage, 0% gradient
updates), we evaluated both the `N = 120` family-boost version (`seconds = 3.0`,
`runs/macro_bank_online.json`) and the upgraded **executable multi-step macro-chunk**
version (`MacroBank.top_program_macros` + `_probe_program_macros` in
`rl/shape_programs.py`, `N = 400`, `seconds = 2.0`, `runs/macro_bank_online_400.json`):

| Condition | `ok1 / general_ok` | `mean_close` | Total CPU | Median `t` (solved) / Speedup | Gained / Lost |
| --- | :---: | :---: | :---: | :---: | --- |
| `cold` (ARC-1, `N=120`, `3s`) | `7 / 8` (87.5%) | `0.4377` | `308.2s` | `1.00×` | baseline |
| `online seed=0..2` (`N=120`, `4` macros) | **`8 / 9` (88.9%)** | **`0.4492`** | `300.7s` | **`1.16–1.25×`** | `+e41c6fd3` / `0` (all 3 seeds) |
| `transfer ARC-1 -> ARC-2` (`N=120`) | `0 / 0` vs `0 / 0` | `0.2854` vs `0.2877` | `325.2s` | — | neutral (`-0.0023`, 1 FP pruned) |
| `cold` (ARC-1, `N=400`, `2s`, chunks) | `27 / 27` (100.0%) | `0.4238` | `700.2s` | `0.125s` (`1.00×`) | baseline |
| `online seed=0` (`N=400`, `6` chunks) | `26 / 27` (96.3%) | **`0.4353`** | `695.9s` | **`0.054s` (`1.31×`)** | `0` / `-32e9702f` |
| `online seed=1` (`N=400`, `5` chunks) | `26 / 26` (100.0%) | **`0.4353`** | `694.2s` | **`0.062s` (`1.40×`)** | `0` / `-32e9702f` |

**Takeaway:** Within-distribution online macro promotion reliably lifts search
closeness (`+0.0115` across all 400 tasks, both seeds) and with executable
multi-step macro chunks pushes median solution speedup from `1.16–1.25×` up to
**`1.31–1.40×`** (`0.125s -> 0.054–0.062s`) with zero gradient updates.
Signature-gating `_probe_program_macros` with a single cached `root_prior` and a
`0.03s` budget cap removes redundant probe overhead cleanly (while diagnostic
testing on `32e9702f` confirmed the borderline `2.0s` miss is from bank family
reordering rather than probe latency). `MacroBank` now also supports **Stage-2
reactive schemas (`ReactiveMacro`)** — colour-abstracting verified Stage-2
action sequences and structural predicates (`recolor_8 -> recolor`,
`col==2 -> col==`), prioritizing verified families and applying gentle MDL
discounts online (recording 2 live ARC-2 schemas from `aa4ec2a5` and `e3721c99`
with zero gradient updates). Direct transfer of ARC-1 Stage-1 macros to ARC-2
remains neutral.

---

## 7. Ablation 6 — Controlled Non-Reasoning LLM & Verified Code Synthesis (`scripts/controlled_llm_eval.py`)

Evaluated `google/gemma-4-31b-it` via OpenRouter with **`reasoning` disabled**
(`temperature = 0`) and `--zero-shot-prior` across **6 arms** — adding sandboxed
Python code synthesis (`code_controlled`) and RL-prefix + code synthesis
(`residual_code`, using improved clean-prefix `extract_residual_prefix` and Core
Knowledge helpers `np`, `ndimage`, `background`, `pieces_of`) — on the ARC-1
(`N = 24`, `runs/controlled_llm_arc1_openrouter.jsonl`), ARC-2 panel (`N = 20`,
`runs/controlled_llm_arc2_openrouter.jsonl`), and full ARC-2 (`N = 120`,
`runs/controlled_llm_arc2_full120_openrouter.jsonl`):

| Split & Arm | N | Solved | Train-Verified (Right/Pass) | Parsed | Shape OK | Inv OK | Mean Cell Acc | Avg Calls | Avg Sec |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ARC-1 `baseline_1pass` | 24 | **5** | — | 16 | 16 | 14 | `58.3%` | 1.00 | 6.7 |
| ARC-1 `induce_apply` | 24 | **5** | — | 23 | 23 | 23 | **`87.0%`** | 2.04 | 5.3 |
| ARC-1 `controlled_full` | 24 | **6** | `0 / 1` (0%) | 22 | 22 | 22 | `82.8%` | 4.08 | 11.0 |
| ARC-1 `residual_controlled` | 24 | **6** | `0 / 1` (0%) | 22 | 22 | 22 | `83.2%` | 4.21 | 10.9 |
| ARC-1 **`code_controlled`** | 24 | **10** | **`9 / 9` (100%)** | 23 | 23 | 23 | `86.7%` | 2.58 | 14.7 |
| ARC-1 **`residual_code`** | 24 | **8** | **`7 / 7` (100%)** | 22 | 22 | 22 | `81.7%` | 2.54 | 13.2 |
| ARC-1 **`perception_code`** | 24 | **10** | **`9 / 9` (100%)** | **24** | **24** | **24** | **`88.5%`** | 2.71 | 21.9 |
| ARC-2 `baseline_1pass` | 20 | **0** | — | 12 | 8 | 11 | `34.0%` | 1.00 | 4.4 |
| ARC-2 `induce_apply` | 20 | **0** | — | 18 | 12 | 18 | `51.1%` | 2.20 | 6.4 |
| ARC-2 `controlled_full` | 20 | **0** | `0 / 0` | **20** | **16** | **18** | **`66.1%`** | 4.15 | 10.8 |
| ARC-2 `residual_controlled` | 20 | **0** | `0 / 0` | 19 | 14 | 17 | `55.6%` | 4.25 | 11.7 |
| ARC-2 `code_controlled` (panel) | 20 | **0** | `0 / 1` (0%) | 17 | 13 | 16 | `54.1%` | 2.90 | 18.2 |
| ARC-2 `residual_code` (panel) | 20 | **0** | `0 / 1` (0%) | 17 | 13 | 16 | `53.7%` | 2.90 | 21.5 |
| ARC-2 **`perception_code` (panel)** | 20 | **0** | `0 / 1` (0%) | 18 | 14 | 17 | `56.9%` | 2.90 | 26.1 |
| ARC-2 **`contrastive_code` (panel)** | 20 | **0** | `0 / 1` (0%) | 18 | **15** | 17 | **`61.1%`** | 2.95 | 27.1 |
| ARC-2 **`code_controlled` (all 120)** | 120 | **1** | **`1 / 2` (50%)** | 101 | 83 | 98 | `52.8%` | 2.98 | 20.9 |
| ARC-1 **`code_controlled` (all 400, fp8)** | 400 | **89** | **`75 / 81` (92.6%)** | 367 | 350 | 359 | `71.9%` | 2.77 | 35.6 |
| ARC-1 **`residual_code` cascade (17 w/ prefix)** | 17 | **2** | **`1 / 1` (100%)** | 14 | 14 | 14 | `68.4%` | 2.94 | 42.1 |
| ARC-1 **`perception_code` cascade (318 rem, fp8)** | 318 | **43** | **`29 / 30` (96.7%)** | 278 | 264 | 269 | `68.0%` | 2.92 | 24.2 |

**Key findings:**
- **Core Knowledge perception & contrastive hypothesis switching (`perception_code`, `contrastive_code`):**
  - On the ARC-1 panel (`N = 24`), `perception_code` lifts structural validity
    to **`24/24` (`100%`)** with the highest cell accuracy (`88.5%`), `9/9`
    calibration, and uniquely solves `00dbd492` (`code_controlled ->
    perception_code` panel cascade = **`12 / 24` = `50.0%`, `100%` precision**).
  - On the ARC-2 panel (`N = 20`), adding object perception and contrastive
    hypothesis switching (`contrastive_code` — switching from visual grid to
    `object_transitions` whenever `attempt 0 < 85%` train acc, then debugging
    the best branch) monotonically lifts `shape_ok` (`13 -> 14 -> 15/20`) and
    mean cell accuracy (**`54.1% -> 56.9% -> 61.1%`**, `+7.0%` over
    `code_controlled` at identical `≤ 3` short non-reasoning calls), though
    exact ARC-2 solves on this panel remain `0/20`.
- **Full 400-task ARC-1 neuro-symbolic cascade (`code_controlled -> residual_code -> perception_code`,
  `--quantizations fp8 --cascade`, 0 API errors):**
  - Running `perception_code` on the `318` tasks where `code_controlled` did not
    pass train-check added **`+43` solves** and **`+29 / 30` (`96.7%`
    precision!)** strictly train-verified programs!
  - Combined `llm` source reaches **`105 / 112` (`93.8%` precision, `67`
    unique)** on strictly verified programs (nearly **3× solves and 8×
    precision** vs the prior `39 / 336`, `11.6%` raw-grid LLM — zero `<think>`,
    zero synthetic data!), and **`122 / 387`** across all parsed grids.
  - **4-source ensemble breakthrough (`benchmark_summary.md`, strictly
    verified-only discipline across all 4 independent paradigms):**
    - `modules`: **`44 / 47`** (`93.6%`, `18` unique)
    - `program` (RL: Stage 1 + Stage 2 + Stage 2b Cellular): **`51 / 58`** (`87.9%`, `20` unique)
    - `rules`: **`30 / 32`** (`93.8%`, `5` unique)
    - `llm` (verified neuro-symbolic code cascade): **`105 / 112`** (`93.8%`, `67` unique)
    - **Oracle union:** `117 ->` **`158 / 400`** (`92.4%` precision);
      **`agree` (`cap = ∞`):** **`157 / 171 @1` (`91.8%` precision, `48 / 48 =
      100.0%` on all multi-source agreements!)** and **`158 / 171 @2` (`pass@2`,
      100.0% of verified oracle union!)**.
  - **With unverified parsed fallback (`--include-unverified`, `390/400` answered):**
    **`agree @1 = 166 / 400` (`41.5%`)**, **`pass@2 = 167 / 400` (`41.8%` of
    full ARC-1 eval)** — **`+52` tasks** above the prior `115/400` baseline
    without `<think>` tokens or synthetic training data.
- **Full ARC-2 `code_controlled` (`N = 120`) & provider variance:** across all
  120 ARC-2 evaluation tasks, `code_controlled` achieved `train_check_passed` on
  `2` tasks: **`45a5af55`** (`solved = True`, 3 calls — unique to LLM, unsolved
  by `modules`/`program`/`rules`) and `7b5033c1` (`solved = False`, 1 FP).
  Re-running `45a5af55` alone (both default and `--quantizations fp8`) did not
  reproduce the verified pass, so `source_answers_arc2_eval.json["llm"]` stores
  only `7b5033c1` (`0/1`) while the full 120-task run log records `45a5af55`
  (`1/2` verified).

---

## 8. Ablation 7 — Generation Frugality & 4B–31B Parameter Scaling (`scripts/code_ablation_and_scaling.py`)

To determine **what can be stripped from LLM generation** and **how non-reasoning
code synthesis scales with model weights (dense & MoE)** under strict `@1`
evaluation (`max_calls = 2`, `reasoning = False`), we ran two controlled
benchmarks on a fixed 40-task ARC-1 evaluation panel (`runs/code_ablation_40.jsonl`
and `runs/code_scaling_40.jsonl`):

### A. Generation Component Ablation (`google/gemma-4-31b-it fp8`, `N = 40`, `max_calls = 2`)

| Variant | 1-call Ver `@1` | 2-call Ver `@1` | All-Parsed `@1` | Mean Acc | ~In Tok/task | ~Out Tok/task | Avg Sec |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **`full_prose`** (2-line rule + code, `max_tok=1100`) | **`6 / 7`** | **`11 / 12`** | **12** | **`73.8%`** | `2 611` | `1 170` | `12.9` |
| `lean_code_only` (no prose/comments, `max_tok=500`) | `1 / 1` | `4 / 4` | 6 | `46.4%` | `2 345` | `771` | `8.2` |
| `lean_no_helpers` (lean, pure `numpy`, no `pieces_of`) | `3 / 3` | `5 / 5` | 8 | `48.4%` | `2 151` | `701` | `7.4` |
| `lean_no_invariants` (lean, no `symbolic.invariants`) | `2 / 2` | `5 / 5` | 6 | `39.7%` | `2 208` | `748` | `8.9` |
| `lean_with_perception` (lean + `object_transitions`) | `2 / 2` | `5 / 5` | 7 | `45.5%` | `2 465` | `768` | `8.5` |

- **What CANNOT be removed:** forbidding the 2-line rule / comments and capping
  `max_tokens = 500` collapses `1-call` verified solves **6×** (`6/7 -> 1/1`)
  and `2-call` solves nearly **3×** (`11/12 -> 4/4`, mean acc `-27.4%`). With
  `reasoning = False`, those ~200 tokens of short prose + comments act as the
  model's structured micro-scratchpad before emitting Python. Removing the
  `≤ 5`-line `symbolic.invariants` contract also hurts cell accuracy (`-6.7%`).
- **What CAN be removed:** custom helper specs (`pieces_of`/`background`) in the
  prompt are unnecessary — `lean_no_helpers` (pure `numpy`) actually outperforms
  `lean_code_only` (`5/5`, `48.4%` vs `4/4`, `46.4%`) while saving `~200` input
  tokens/call. And keeping the budget at `max_calls = 2` (vs 2-pass `5.21` calls)
  captures the steepest efficiency knee (`~1.1k` output tokens/task total).

### B. Dense & MoE Weight-Scaling Curve (`full_prose`, `N = 40`, `max_calls = 2`, 0 API errors)

| Model | Params (Active) | `exec_ok` | `trunc` | `best_train_acc` | 1-call Ver `@1` | 2-call Ver `@1` | ~Out Tok/task |
| --- | --- | :---: | :---: | ---: | :---: | :---: | ---: |
| `google/gemma-3-4b-it` | 4B dense (4B) | `23/40` | `1/40` | `33.0%` | `0 / 0` | `0 / 0` | `566` |
| `google/gemma-3-12b-it` | 12B dense (12B) | `35/40` | `0/40` | `45.7%` | `0 / 0` | `0 / 0` | `595` |
| `google/gemma-3-27b-it` | 27B dense (27B) | `36/40` | `0/40` | `53.4%` | `0 / 0` | `0 / 0` | `616` |
| `qwen/qwen3-14b` | 14B dense (14B) | `39/40` | `4/40` | `58.4%` | `0 / 0` | `0 / 0` | `1 053` |
| `qwen/qwen3-30b-a3b` | 30B MoE (3B act) | `17/40` | `27/40` | `32.6%` | `0 / 0` | `0 / 0` | `1 900` |
| `google/gemma-4-26b-a4b` | 26B MoE (4B act) | `16/40` | `27/40` | `30.0%` | **`2 / 2`** | **`2 / 2`** | `1 826` |
| `qwen/qwen3.5-9b` | 9B dense (9B) | `21/40` | `24/40` | `40.4%` | `0 / 0` | `0 / 1` | `1 734` |
| `qwen/qwen3.8-27b` | 27B dense (27B) | `18/40` | `18/40` | `35.8%` | **`1 / 1`** | **`3 / 3`** | `1 623` |
| **`qwen/qwen4-35b-a3b`** | **35B MoE (3B act)** | **`38/40`** | `4/40` | **`74.9%`** | `0 / 0` | **`4 / 4`** | **`1 029`** |
| **`google/gemma-4-31b-it`** | **31B dense (31B)** | **`36/40`** | `6/40` | **`77.1%`** | **`7 / 8`** | **`13 / 14`** | **`1 132`** |

- **Sharp capability phase transition (generation × active weights):**
  - Across **10 models**, generation leap is dramatic: `Qwen 4 35B-A3B` (**only
    3B active params**, `38/40` clean execution, `74.9%` train acc, `69.8%` test
    cell acc, **`4/4 = 100%` verified @1** in `7.0s/task`) decisively beats
    older `Gemma 3 27B dense` (`0/0`, `53.4%`), `Qwen 3 14B` (`0/0`, `58.4%`),
    and `Qwen 3 30B-A3B` (`0/0`, `32.6%`) at **9× fewer active FLOPs**.
  - However, exact `@1` algorithmic synthesis still scales sharply with active
    capacity inside the newest generation: **`Gemma 4 31B dense`** (`31B`
    active) solves **more than 3× as many tasks (`13 / 14` vs `4 / 4`)** as
    `Qwen 4 35B-A3B` (`3B` active) and `Gemma 4 26B-A4B` (`4B` active, `2 / 2`).
- **Strategic takeaway:** small `4B–14B` dense non-reasoning LLMs cannot
  substitute for symbolic/RL search on CPU (`0/40`), while newest-generation
  **3B-active MoE (`Qwen 4 35B-A3B`)** opens a genuine CPU-speed toe-hold
  (`4/4` verified, `74.9%` train acc) — still ~3× behind `Gemma 4 31B dense`
  (`13/14`). Pure-CPU modules (`modules` `44/47` + `program` RL `51/58` +
  `rules` `30/32` = **`91 / 100 @1`** at zero LLM compute) remain the primary
  low-resource engine, paired with `Gemma 4 31B` (`1–2` calls) only on
  CPU-unsolved tasks (`-25%` calls).

---

## 9. ARC-2 NumPy Complexity Audit & Shared Core-Knowledge IR (`RL ↔ LLM`)

### 9.1 Empirical NumPy Token Complexity on ARC-2 (`N = 10` diverse evaluation tasks)

Before introducing a shared intermediate language, we wrote verified pure `numpy`
+ `scipy.ndimage` reference solutions for 10 representative ARC-2 evaluation tasks
(`aa4ec2a5`, `dbff022c`, `e3721c99`, `7b5033c1`, `20270e3b`, `28a6681f`,
`d35bdbdc`, `dd6b8c4b`, `3dc255db`, `136b0064`) to measure true minimal code
length vs realistic LLM generation length under a strict `1,000`-token ceiling:

- **Stripped minimal `numpy + ndimage`:** median **`26.5` lines / `~300` tokens**
  (range `19–41` lines, `~210–470` tokens).
- **Realistic LLM output (`2`-line rule + comments + defensive checks):**
  **`~660–1,375` tokens** — directly clipping the `1,000`-token ceiling on
  multi-stage tasks (`aa4ec2a5`, `e3721c99`, `dbff022c`, `d35bdbdc`).
- **Boilerplate anatomy:** `60–70%` of every raw NumPy solution repeats the same
  6 perception/geometry operations (`bg`, connected-component extraction with
  holes/shape descriptors, divider/panel splitting, hole filling & contours,
  template/key-value matching, and collision-aware sliding/stamping).
- **Shared Core-Knowledge IR (`symbolic/core_ir.py`):** collapses those recurring
  idioms into ~18 Python-native composable operators (`bg`, `Obj`, `objects`,
  `dividers`, `split_panels`, `join_panels`, `extract_kv`, `paint`, `erase`,
  `fill_holes`, `contour`, `recolor_by_match`, `slide`, `stamp`, `flood_fill`,
  `connect_aligned`, `crop_content`, `tile`, `rescale`) plus `rl_prefix_to_ir`.
  Real ARC-2 tasks drop dramatically: `aa4ec2a5` = **8 lines** and `e3721c99` =
  **5 lines** (100% verified on all train + test pairs in `tests/test_core_ir.py`).

### 9.2 Live Frugal Bidirectional A/B (`Gemma 4 31B fp8`, `reasoning=False`, `max_calls=2`, strictly `@1`)

We wired two new arms in `orchestration/controlled_llm.py` and evaluated them
head-to-head against raw `code_controlled` on the exact same `fp8` endpoint and
frugal `2`-call budget (`--max-revisions 1`, `--zero-shot-prior`):
- `ir_shared`: LLM writes `transform(grid)` using `symbolic/core_ir.py`.
- `ir_bidirectional`: adds **both** RL↔LLM directions:
  1. **Direction 1 (`RL -> LLM`):** clean shape prefixes export as editable
     Shared-IR starters via `rl_prefix_to_ir` on the original uncorrupted grids
     (falling back to residual grids only when non-exportable).
  2. **Direction 2 (`LLM -> CPU-RL`):** when LLM's best Shared-IR program gets
     `0.65 <= train_acc < 1.0` with exact train shapes, its intermediate grids
     are handed to zero-training CPU `solve_cellular_policy (0.45s)` →
     `solve_reactive_policy (1.2s)` with strict LOO verification.

**ARC-1 panel (`N = 24`, `data/experiments/runs/shared_ir_arc1_ab.jsonl`):**

| Arm | Parsed | Shape OK | Inv OK | Mean Test Acc | Mean Train Acc | Verified `@1` (Solved/Passed) | Avg Reply (~tok) | Avg Sec |
| --- | :---: | :---: | :---: | ---: | ---: | :---: | ---: | ---: |
| `code_controlled` | `22/24` | `22/24` | `22/24` | `85.1%` | `85.3%` | **`10 / 10`** (`100%`) | `~976` | `12.6` |
| `ir_shared` | `23/24` | `22/24` | `22/24` | `78.9%` | `81.6%` | `5 / 5` (`100%`) | **`~733` (`-25%`)** | **`10.4`** |
| **`ir_bidirectional`** | **`24/24`** | **`24/24`** | **`24/24`** | **`86.3%`** | **`91.5%`** | `6 / 7` (`86%`) | `~872` (`-11%`) | `12.6` |

**ARC-2 panel (`N = 20`, `data/experiments/runs/shared_ir_arc2_ab.jsonl`):**

| Arm | Parsed | Shape OK | Inv OK | Mean Test Acc | Mean Train Acc | Verified `@1` (Solved/Passed) | Avg Reply (~tok) | Avg Sec |
| --- | :---: | :---: | :---: | ---: | ---: | :---: | ---: | ---: |
| `code_controlled` | `17/20` | `14/20` | `16/20` | `51.7%` | `62.4%` | `0 / 1` (`0%`) | `~1,388` | `18.0` |
| `ir_shared` | `15/20` | `12/20` | `14/20` | `47.9%` | `47.8%` | `0 / 1` (`0%`) | **`~980` (`-29%`)** | **`12.8`** |
| **`ir_bidirectional`** | **`18/20`** | **`15/20`** | **`17/20`** | **`61.3%`** | **`62.6%`** | `0 / 1` (`0%`) | **`~1,053` (`-24%`)** | `15.2` |

**Key scientific findings:**

1. **Token budget compression confirmed:** Shared IR cuts output length by
   **`-25%` on ARC-1 (`976 → 733 tok`)** and **`-29%` on ARC-2 (`1,388 → 980 tok`)**,
   bringing ARC-2 right back inside the `1,000`-token envelope.
2. **Live `LLM -> CPU-RL` completion works end-to-end (`4 / 5 = 80%` exact `@1` solves):**
   on ARC-1, Direction 2 fired **5 times** (`1` `rl_complete_cellular` + `4`
   `rl_complete_reactive`) and produced **4 exact 100% test solves**:
   - `84f2aca1`: **`code_controlled` failed (`98%`)** and `ir_shared` failed (`96%`);
     LLM wrote a 10-line `objects` + `fill_holes` structural draft (`97.1%` train acc),
     and CPU `reactive_policy` induced `((area_le_1)) -> recolor_5` on the residual →
     **100% verified `@1` solve**.
   - `009d5c81`: **`code_controlled` failed (`0%`, unparsed)**; solved by `ir_shared`
     (2 calls) AND by `ir_bidirectional` via `rl_complete_reactive` after LLM's
     1-call `96.8%` draft.
   - `aa18de87`: LLM stuck at `74.4%` → CPU `cellular_rl` (`is_bg and between_EW_ray`)
     completed to **100% verified `@1` solve**.
   - `ae58858e`: LLM stuck at `92.2%` → CPU `reactive_policy` (`not area_le_3 -> recolor`)
     completed to **100% verified `@1` solve**.
   - Combined `code_controlled` + `ir_bidirectional` on ARC-1 panel rises from
     `10/10` → **`12/13` verified (`+009d5c81`, `+84f2aca1`)**.
3. **ARC-2 structural boost (`+9.6 pp` mean cell acc):** `ir_bidirectional` beat
   both raw `numpy` (`51.7%`) and standalone `ir_shared` (`47.9%`), reaching
   **`61.3%`** mean test accuracy with major per-task jumps (`31f7f899`: `19% → 90%`,
   `4c3d4a41`: `79% → 98%`, `16de56c4`: `39% → 62%`, `3dc255db`: `71% → 91%`).
4. **Honest friction uncovered in standalone `ir_shared` (`5/5` vs `10/10` on ARC-1):**
   unfamiliar API return shapes — notably `split_panels(grid)` returning a 2D
   grid `[[left, right]]` where LLM naturally indexed `panels[0], panels[1]`
   (`d47aa2ff` `IndexError`, `93b4f4b3`, `136b0064`) — caused avoidable misses on
   simple coordinate/panel tasks where raw `numpy` already has strong priors.

### 9.3 v2 Core-IR API Polish, `code_rl_complete` & Input-Aware CPU-RL (`restore_orig`)

Forensic replay of all v1 errors exposed 5 mechanical bugs/frictions:
1. `Obj` auto-generated `__eq__` crashed on `np.ndarray` comparisons (`93b4f4b3`,
   `d37a1ef5`, `31f7f899`) → fixed with explicit identity `__eq__`/`__hash__`.
2. `split_panels` returned 2D `[[L, R]]` on 1-axis splits & `join_panels` raised
   `AxisError` on 1D lists (`d47aa2ff`, `4c3d4a41`, `136b0064`, `78332cb0`) →
   auto-1D `split_panels` + auto-1D/2D `join_panels`.
3. `obj.holes` (`int`) was iterated or passed to `len()` (`00dbd492`, `551d5bf1`,
   `aa4ec2a5`, `8f215267`) → clarified `.holes (int count, NOT a list!)` in `CORE_IR_SPEC`.
4. Revision prompt allowed multi-line `"""..."""` docstrings inside `def transform`,
   causing 7 truncation `SyntaxError`s → moved 2-line explanation outside code block.
5. **Input-aware `cellular_rl` (`orig_inputs` / `restore_orig`):** upstream LLM drafts
   frequently over-painted protected input markers (e.g. `00dbd492` centre dots).
   Exposing `orig_inputs` adds `restore_orig` + `changed_from_orig` / `orig_is_bg` /
   `orig_is_fg` / `orig_col==c` under strict LOO verification (offline check on v1
   immediately solved `00dbd492` at `4/4` LOO with `0` false positives across all 44 tasks).
   We also added arm **`code_rl_complete`** (raw NumPy `code_controlled` + `<1.6s`
   input-aware CPU-RL finisher, zero extra LLM tokens).

**Live v2 A/B (`Gemma 4 31B fp8`, `reasoning=False`, `max_calls=2`, strictly `@1`):**

*ARC-1 panel (`N = 24`, `data/experiments/runs/shared_ir_v2_arc1_ab.jsonl`):*

| Arm | Parsed | Shape OK | Inv OK | Mean Test Acc | Mean Train Acc | Verified `@1` (Solved/Passed) | Avg Reply (~tok) | Avg Sec |
| --- | :---: | :---: | :---: | ---: | ---: | :---: | ---: | ---: |
| `code_rl_complete` | `22/24` | `22/24` | `22/24` | `83.4%` | `84.1%` | **`9 / 9`** (`100%`) | `~1,010` | `13.2` |
| `ir_shared` (v2) | **`24/24`** | **`24/24`** | **`24/24`** | `80.5%` | `83.8%` | `3 / 3` (`100%`) | **`~597` (`-41%`)** | **`8.8`** |
| **`ir_bidirectional` (v2)** | **`24/24`** | **`24/24`** | **`24/24`** | **`85.8%`** | **`91.2%`** | **`6 / 6`** (`100%`) | **`~580` (`-43%`)** | `9.0` |

*ARC-2 panel (`N = 20`, `data/experiments/runs/shared_ir_v2_arc2_ab.jsonl`):*

| Arm | Parsed | Shape OK | Inv OK | Mean Test Acc | Mean Train Acc | Verified `@1` (Solved/Passed) | Avg Reply (~tok) | Avg Sec |
| --- | :---: | :---: | :---: | ---: | ---: | :---: | ---: | ---: |
| `code_rl_complete` | `16/20` | `14/20` | `15/20` | `48.7%` | `51.7%` | `0 / 0` | `~1,520` | `18.0` |
| `ir_shared` (v2) | **`20/20`** | **`16/20`** | **`19/20`** | **`60.8%`** (`+12.1 pp`) | **`66.8%`** | `0 / 1` (`0%`) | **`~770` (`-49%`)** | `10.7` |
| **`ir_bidirectional` (v2)** | `19/20` | `15/20` | **`19/20`** | **`61.5%`** (`+12.8 pp`) | `66.4%` | **`1 / 2`** (`50%`, **`+aa4ec2a5`**) | **`~715` (`-53%`)** | **`10.6`** |

**Key v2 takeaways:**
- **API & docstring polish cut output tokens in half and pushed validity to ~100%:**
  `ir_shared` jumped on ARC-2 from `15/20 → 20/20` Parsed, `47.9% → 60.8%` Mean
  Test Acc (`+12.9 pp`), and dropped output tokens by **`-49%` (`1,520 → 770`)**;
  `ir_bidirectional` cut ARC-2 tokens by **`-53%` (`1,520 → 715`)** and nearly
  doubled speed (`18.0s → 10.6s`). On ARC-1 both IR arms hit **`24/24` Parsed /
  Shape OK / Inv OK** with **`100%` calibration** (`3/3`, `6/6`, `9/9`).
- **Live `LLM → CPU-RL` completion hit `4 / 4` (`100%`) exact `@1` solves across v2:**
  - `ARC-1 fc754716 [ir_bidirectional]`: our new input-aware predicate fired live —
    `((not changed_from_orig)) -> paint_0` (`rl_complete_cellular`) cleared the
    leftover input marker LLM forgot to erase → **100% verified `@1`**.
  - `ARC-1 84f2aca1` (solved in **both** `code_rl_complete` and `ir_bidirectional`):
    `rl_complete_reactive` closed the `97.5%` structural draft → **100% verified `@1`**.
  - `ARC-2 aa4ec2a5 [ir_bidirectional]`: **first frugal 2-call verified `@1` ARC-2
    panel solve** (`rl_complete_reactive` in `0.86s`; honestly note LLM wrote
    `paint(res, ...)` without assigning `res = paint(...)`, leaving `grid.copy()` at
    `71.2%` so CPU `reactive_policy` closed it directly — highlighting one last
    `CORE_IR_SPEC` hint: explicitly remind LLM that IR ops are pure and return a
    new grid).
  - Combined `code_rl_complete` + `ir_bidirectional` on ARC-1 v2 reaches
    **`10 / 10` (`100%`)** verified (`ir_bidirectional` adds `32e9702f` via RL→LLM).

### 9.4 Full 120-Task ARC-2 `ir_bidirectional` Sweep & Input-Aware Object RL

We extended `orig_inputs`/`orig_test` (`restore_orig` + `changed_from_orig`,
`orig_all_bg`, `orig_has_fg`, `orig_col==c`) to object-level `rl/reactive_policy.py`
under strict LOO verification (zero false positives on 45 high-acc ARC-2 `code_controlled`
drafts) and ran frugal 2-call **`ir_bidirectional`** (`Gemma 4 31B fp8`,
`reasoning=False`, `--max-revisions 1`, `--zero-shot-prior`, pure-return `CORE_IR_SPEC`)
across **all 120 ARC-2 evaluation tasks** (`data/experiments/runs/shared_ir_arc2_full120.jsonl`):

| Method (`ARC-2 evaluation`, `N = 120`) | Parsed | Shape OK | Inv OK | Mean Train Acc | Mean Test Acc | Verified `@1` | Avg Calls | Avg Reply (~tok) | Avg Sec |
| --- | :---: | :---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `code_controlled` (3-call raw NumPy) | `101/120` (`84.2%`) | `83/120` | `98/120` | `57.7%` | `52.7%` | `1 / 2` (`+45a5af55`) | `2.98` | `~2 174` | `20.9` |
| **`ir_bidirectional` (2-call Shared IR)** | **`116/120` (`96.7%`)** | **`89/120`** | **`112/120`** | **`63.6%`** | **`59.1%`** | **`1 / 2` (`+1818057f`)** | **`1.99`** | **`~821` (`-62%`)** | **`12.0`** |

- **2.65× fewer output tokens & +6.4 pp cell accuracy across all 120 ARC-2 tasks:**
  frugal 2-call `ir_bidirectional` beats 3-call raw NumPy on every single structural
  metric (`+15` parsed, `+6` shape OK, `+14` inv OK, `+6.4 pp` mean test cell acc)
  while cutting output tokens by **`-62%` (`2 174 → 821 tok`)**, calls by **`-33%`**,
  and latency by **`-43%` (`20.9s → 12.0s`)**.
- **Brand-new unique ARC-2 `@1` solve (`1818057f`):** `ir_bidirectional` solved
  `1818057f` cleanly in 2 calls (`8.32s`, `0.855 → 1.000`, 3×3 cross-pattern
  recolouring); `code_controlled` only reached `78.5%` in 3 calls, and none of
  `modules`, `program RL`, or `rules` solved it. Merging `shared_ir_arc2_full120.jsonl`
  into `data/experiments/source_answers_arc2_eval.json` updates the 4-source ARC-2
  `@1` ensemble from **`4 / 5` → `5 / 6` (`83.3%`, `modules 2/2`, `program 2/2`,
  `rules 0/0`, `llm 1/2` reproducible `pred` grids)**.
- **Honest ARC-2 bottleneck revealed at scale (`N = 120`):**
  on ARC-2, RL prefix search fired on only `2 / 120` tasks (`136b0064`, `4c3d4a41`)
  and Direction-2 CPU-RL completion fired on `0 / 120` tasks under strict LOO.
  Closing ARC-2 beyond `5 / 120` without inflating LLM calls/reasoning requires
  **stronger multi-object relational & compositional search in CPU RL** (paired
  donor/target objects, object-copy/stamp, subgrid-legend extraction) plus
  **targeted multi-pass Shared-IR decomposition** (splitting perception/hypothesis
  checking before writing the full transform).

### 9.5 D4-Equivariant Legend RL, Structural Shared-IR Starters & ARC-1 229-Task Sweep

1. **D4-equivariant `extract_kv` + `fillholes_by_kv` / `recolor_by_kv` (pure CPU RL):**
   upgraded `symbolic/core_ir.py:extract_kv` to align edge-mounted 2-row/2-col
   colour-pair legends geometrically (outer border row/col = keys, interior-facing
   row/col = values, making it invariant to all 8 dihedral rotations/reflections
   and mid-rollout painting), and added `fillholes_by_kv`, `recolor_by_kv`, and
   `has_kv_match` to `rl/reactive_policy.py`:
   - **Pure-CPU ARC-2 solve (`dbff022c`):** `ProgramRLModule` now solves `dbff022c`
     in **`0.49s` (`LOO = 3/3`, `ALL -> fillholes_by_kv`)** with `0` false positives
     across all 520 ARC-1 + ARC-2 tasks, lifting pure-CPU `program` on ARC-2 to
     **`3 / 3` (`100%`, `aa4ec2a5`, `e3721c99`, `dbff022c`)**.
2. **Non-mutating Structural Shared-IR Starters (`detect_structural_ir_starter`):**
   detects 4 verified Core-Knowledge structures across all train + test inputs
   (`structural_kv`, `structural_panels`, `structural_crop`, `structural_holes`)
   without mutating grids — lifting ARC-2 starter coverage **13× (`2/120 → 26/120`,
   `21.7%`)** and ARC-1 to **`74/400` (`18.5%`)**.
   - **Live ARC-2 structural-26 verification (`data/experiments/runs/shared_ir_arc2_structural26.jsonl`):**
     jumped from **`0 / 26` → `2 / 2` (`100%` calibration)** on the exact same 26 tasks:
     - **`dbff022c`** (`structural_kv`): LLM wrote an 8-line Shared-IR program in
       **1 single call (`5.98s`)** → `100%` verified `@1`.
     - **`aa4ec2a5`** (`structural_holes`): genuine 3-stage `Symbolic → LLM → CPU-RL`
       win — LLM reached `91.5%` (`contour 2` + `paint(hole_mask, 6)`), and CPU
       `reactive_policy` closed the exact residual in `1.96s` with one 1-literal rule
       **`((touch_col==6)) -> recolor_8`** → `100%` verified `@1`.
   - **Updated ARC-2 4-source ensemble (`N = 120`, strictly `@1`):**
     `modules 2/2`, `program 3/3`, `rules 0/0`, `llm 3/4` (`75.0%`, `+1818057f`,
     `+aa4ec2a5`, `+dbff022c`) → **`agree: 6 / 7 @1` (`85.7%`)**, including our
     **first-ever multi-source agreement on ARC-2 (`program ∩ llm = 2/2 = 100%`)**.
3. **Frugal 2-call `ir_bidirectional` sweep on all `229` remaining unanswered ARC-1 tasks
   (`data/experiments/runs/shared_ir_arc1_unanswered229.jsonl`):**
   - `221 / 229` (`96.5%`) Parsed, `215 / 229` Inv OK, `66.6%` Mean Test Acc,
     `~760` out-tok/task (`12.7s/task`), `56 / 229` structural starters fired.
   - **`2 / 2` (`100%` calibration) brand-new verified `@1` solves**, both solved on
     the **very first call (`calls = 1`)**: **`639f5a19` (`8.38s`)** and
     **`e57337a4` (`3.11s`)** (+4 unverified exact solves: `1990f7a8`, `3a301edc`,
     `4852f2fa`, `e21a174a`).
   - **Updated ARC-1 4-source ensemble (`N = 400`, strictly `@1`):**
     `modules 44/47`, `program 51/58`, `rules 30/32`, `llm 107/114` (`93.9%`) →
     **`agree: 159 / 173 @1` (`91.9%`, `160 / 173 @2 = 40.0%`, `48 / 48 = 100%`
     multi-source agreement)**.

---

## 10. Next Research Directions

1. **Paired-object / chained-container CPU RL (`d35bdbdc` & ARC-2 Stage 2→3):**
   extend `rl/reactive_policy.py` with multi-step donor→target transfer + selective
   donor erasure (`recolor_by_enclosed_match` + `erase` on container-side objects)
   and template stamping (`stamp` onto marker objects) under strict LOO.
2. **Richer `structural_panels` sub-task hints (`51` ARC-1 / `15` ARC-2 tasks):**
   currently `structural_panels` passes a generic `split_panels` skeleton; adding
   exact panel-to-panel diff/match summaries (e.g. which panel has unique colour or
   matches output shape) can turn the 15 ARC-2 panel tasks into exact solves without
   hurting `mean_acc`.
3. **Lightweight 2-step hypothesis verification before code synthesis on hard ARC-2:**
   when 2-call `ir_bidirectional` stalls at `80–95%` on ARC-2 (`4c3d4a41`,
   `3dc255db`, `31f7f899`, `8f215267`), feed compact object-level diff tables
   (`symbolic/object_transitions.py`) on the 1 revision call to pinpoint the exact
   missing condition within the same 2-call frugal budget.
