# Architecture

One ARC-AGI task, three ways of attacking it, and the plumbing that lets
them be compared: a **symbolic** layer that describes what a task does, an
**rl** layer that searches for a sequence of grid transforms that does it,
and a **subsymbolic** layer that asks a language model. `orchestration`
picks between them; `scripts` measures them.

Read this file for the shape of the thing. It is written by hand above the
generated marker and generated below it - what a package is *for* is
nobody's inference, what depends on what is nobody's memory.

    python scripts/module_map.py --check    # fails when the map is stale
    python scripts/module_map.py --write    # regenerates it
    lint-imports                            # fails when a layer is crossed

## The layering

Read downwards; a module may import anything below it and nothing above.
The contract is in `pyproject.toml` under `[tool.importlinter]`, so this is
checked, not claimed.

    scripts
    orchestration
    rl | subsymbolic
    utils.plotting
    data.datasets
    symbolic
    data.configs | utils.utils

`data` is split because its halves sit at opposite ends: `configs` are
leaves everything reads, `datasets` is a loader that legitimately needs the
analysis layer. `rl` and `subsymbolic` are held independent of each other -
they are alternative answers to the same question, joined by
`orchestration`, and an import either way would make one unrunnable without
the other's dependencies (`rl` alone pulls torch, stable-baselines3 and
gymnasium). `scripts` is above `orchestration` because it measures it.

Four imports are exempted in the contract, listed there with the reason.
Two of them are `rl/arc_task.py`, the task container with the highest fan-in
in the repository, which is not an RL module - and those two are
cosmetic. Importing it pulls in `rl` and `rl.arc_task` and nothing else: no
torch, no gymnasium. So the two indirect chains by which `subsymbolic`
reaches `rl` cost nothing at runtime, and moving the file would tidy the
graph, break every notebook that imports it from its current home, and buy
nothing.

## Design principles & shared Core Knowledge kernel

1. **Task independence (zero dataset-level training required):** every ARC
   task is treated as an independent problem. Solving, verifying, and
   generalizing a hypothesis (`checked_solve`, Leave-One-Out rule verification,
   MDL / `is_general_program`, `controlled_llm`) work strictly within the
   given task's training pairs, with zero dependency on dataset-wide gradient
   training. Optional accumulated experience (a gradient-free `MacroBank` of
   verified compositions, or an amortized search prior) may accelerate search
   under tight time budgets, but must never be required for correctness or
   generalization.
2. **Shared Core Knowledge kernel (`symbolic` ↔ `rl`):** both the declarative
   symbolic search (`symbolic/transformed_rules.py`) and the procedural RL
   search (`rl/shape_programs.py`, `rl/program_env.py`) draw from the **same**
   compact, human-interpretable Core Knowledge primitives:
   - Whole-grid geometry & structure (`symbolic/grid_transforms.py`: D4
     symmetries, scaling/tiling, mirroring, cropping/splitting, panel logic,
     plus 2-step compositions `a->b`).
   - Object segmentation & relational selectors (`symbolic/selectors.py`:
     connected components, background regions, intrinsic/topological selectors).
   - Task-level invariants (`symbolic/invariants.py`: shape, palette, symmetry,
     change-density contracts shared with `orchestration/controlled_llm.py`).
3. **Composition & gradient-free experience evolution:** capabilities beyond
   the compact core come from *composing* core primitives within a task and
   optionally promoting verified (LOO-consistent, low-MDL) compositions into a
   reusable `symbolic/macro_bank.py` (`MacroBank`), rather than hand-coding
   dataset-specific rules or fine-tuning models on benchmark splits.

## Where to look

| you want | start at |
| --- | --- |
| run the whole pipeline on one task | `orchestration/__main__.py`, `orchestration/graph.py`; with the order of trust below, `orchestration/hierarchy.py:solve_with_hierarchy` |
| who is believed when the sources disagree | `orchestration/hierarchy.py`: symbolic (checked against the training pairs), then RL (`rl/rl_module.py`: `ProgramRLModule` accepted directly when a shared program, LOO-verified reactive object policy, or LOO-verified residual rule closes every training pair; `RLModule` PPO checked by a second model) and the model, only if a second model agrees (`subsymbolic/answer_check.py:LlmVerifier`) |
| how a grid becomes objects | `symbolic/objects_analysis.py` (`GridObject`, the component retrieval) |
| the shortest rule for a cell that reproduces every pair | `symbolic/rule_search.py:search` over the features of `symbolic/cell_features.py`; behind one whole-grid transformation, `symbolic/transformed_rules.py` and `symbolic/grid_transforms.py:TRANSFORMS` |
| a symbolic answer checked before it is believed | `symbolic/symbolic_module.py:checked_solve` (each training pair held out in turn) |
| one answer out of several sources' | `orchestration/source_selection.py`, scored by `scripts/source_answers.py` |
| what the analyser claims about a task | `symbolic/findings.py`, then `symbolic/summaries.py` |
| the action vocabulary | `data/configs/env_configs.py`, expanded by `rl/utils.py:define_feasible_actions` and `rl/search_hints.py:build_vocabulary` |
| what an action does to a grid | `rl/arc_world.py:apply_transform`, dispatching into `rl/arc_transformators.py` |
| the environment an agent or a search sees | `rl/arc_env.py` (`ARCGridWorld`): grid, deltas, object and relation embeddings |
| one program over all of a task's pairs at once | `rl/program_env.py` (`ProgramEnv`): objects named by what they are (`symbolic/selectors.py`), cells by the object they start from (`rl/strokes.py`); switched on separately, patches of background to fill (`REGION_LEVELS` in `symbolic/selectors.py`), copies of one object at another (`rl/copies.py`), and relational marker-recolouring (`RELATIONAL_NAMES`). Searched by `rl/program_search.py` (`mcts_search`, `beam_search`, `progressive_beam_search`, `best_first_search`, `two_phase_search`, `simplify_program`, `is_general_program`), extended to shape-changing tasks by `rl/shape_programs.py` (`search_shape_program`), guided by zero-training `rl/zero_shot_prior.py` (`task_diff_prior` + `symbolic/object_transitions.py`) by default (or optional `rl/program_policy.py` `ProgramPriorNet`). Extended to variable-length closed-loop reactive object policies and iterative residual rules by `rl/reactive_policy.py` (`solve_reactive_policy`, `solve_residual_rules`) |
| controlled non-reasoning LLM protocol | `orchestration/controlled_llm.py` (`PATCH` sparse output, invariant-checked repair loop, safe `ResidualPrefix` handoff), evaluated by `scripts/controlled_llm_eval.py` |
| experiment log & ablation findings | `data/experiments/benchmark_summary.md` (multi-source tables) and `data/experiments/research_notes.md` (design rationale, zero-training vs CNN / BC / PPO / MDL ablations, and open directions) |
| the search over object actions | `rl/mcts.py` (`SearchPolicy` says how an iteration is spent); `rl/search_hints.py` runs it per task (base action types first, then the agent rosters) |
| the search over strokes, for coordinate-addressed tasks | `rl/coordinate_search.py` |
| what a verified search finding says to an LLM | `rl/search_hints.py:hints_for`, joined to a prompt by `orchestration/context.py:with_search_hints` through the build context, and shown by the `search_hints` block (`subsymbolic/arc_resolvers.py`) |
| what the agent's action is made of | `rl/action_structure.py` (type, colour, direction as separate choices) |
| how observations become features | `rl/features.py` (`ARCCombinedExtractor`), read by the heads in `rl/policy.py` |
| PPO training | `rl/training.py`, `rl/policy.py`, launched by `rl/rl_job.py`, which narrows the vocabulary per task |
| how a prompt is assembled | `subsymbolic/prompt_builder.py`, blocks in `data/prompts`, resolvers in `subsymbolic/registry.py` |
| running a model over many tasks | `subsymbolic/llm_run.py`, backend in `subsymbolic/llm_setup.py` and `llm_runtime.py` |
| a model's answer checked without a second model | `symbolic/invariants.py` (what every example agrees on); measured by `scripts/check_invariants.py` |
| the orchestrator as a model, guarded by the rule | `orchestration/llm_orchestrator.py`: `llm_decision_fn`, `llm_coordinator_fn`; the options in `orchestration/configs.py:OrchestrationOptions`, put together by `orchestration/assemble.py` |
| asking the model again with what was wrong | `orchestration/refine.py` (the loop), `orchestration/feedback.py` (the history, the reasons) |
| the model asking for information | `orchestration/tools.py` (`REQUEST: summary` / `search_hints`) |
| where a run's time goes | `orchestration/trace.py`, read by `orchestration/run.py` (the driver) |
| what can be computed for a prompt without a model | `orchestration/data_requests.py:AIDS`, put in by `orchestration/llm_only.py --aids` |
| the task files of either dataset | `data/datasets/splits.py:load_split` (`ARC`, `ARC2`) |
| what runs on Kaggle, and what has run | `scripts/kaggle_queue.py`, `data/experiments/queue.json`, the jobs beside it and their results in `runs/kaggle` |
| comparing two prompt arms | `scripts/compare_llm_arms.py` |
| which tasks each way of solving solves, and what they add to one another | `scripts/solved_by_source.py`, reading the files the measuring scripts write |
| measuring the search over the dataset | `scripts/compare_reward_approaches.py`, `scripts/search_budget.py`, then `scripts/harvest_traces.py` |
| whether the program search lacks time or actions | `scripts/program_search_budget.py`, results in `data/experiments/runs/program_search_budget.jsonl` |
| what filling regions and copying objects add to it | `scripts/program_vocabulary_check.py`, results in `data/experiments/runs/program_vocabulary_check.jsonl` |
| what not working a transform out twice is worth to it (`reuse`) | `scripts/program_reuse_check.py`, results in `data/experiments/runs/program_reuse_check.jsonl` |

## The packages

**`symbolic`** turns a task into statements about it. `objects_analysis`
finds objects and their properties, `summaries` and `patterns` compare
input against output across examples, `object_transitions` provides a fast
`Piece`-level transition summary (`moved`, `turned`, `copied`, `recolored`,
`contextual_recolor`, compass directions, segmentation level scores) shared
directly with zero-training RL search, `macro_bank` stores gradient-free
verified compositions, `findings` is the typed result -
the contract everything downstream reads - and `symbolic_module` wraps the
solvers that answer some tasks outright. Beside the analysis, and
independent of it, is the rule search: `cell_features` describes each cell,
`rule_search` looks for the shortest rule over those features that every
pair obeys, and `transformed_rules` does so behind one of the whole-grid
transformations of `grid_transforms` (with strict Leave-One-Out verification
via `checked_candidates`). It is the only layer that claims
to *understand* a task, and the only one whose output a human can check by
reading it.

**`rl`** is the grid as a state machine. It carries two complementary backends
selected by `rl_backend`:
- **Zero-training iterative program & reactive-policy synthesis (`ProgramRLModule`,
  `rl_backend="program"`):** `program_env` steps all training pairs
  simultaneously under one symbolic action; `shape_programs` wraps it with
  Core Knowledge pre/post-transforms; `zero_shot_prior` guides search from
  task diffs and `symbolic/object_transitions` without dataset-level training;
  and `reactive_policy` adds two iterative fallbacks — (1) narrowed per-pair
  variable-length search distilled into a slot-invariant MDL closed-loop
  object policy (`while`-loop + automatic `STOP`, LOO-verified), and (2) clean
  partial prefix → `symbolic/rule_search` on the residual (LOO-verified).
- **Per-task PPO (`RLModule`, `rl_backend="ppo"`):** `arc_task` carries a task,
  `arc_world` applies one transform to one or two objects (or, under
  coordinate addressing, to two cells), `arc_transformators` holds the
  transforms themselves, `arc_env` wraps it as a Gymnasium env, and `mcts`
  searches it. `search_hints` and `rl_job` narrow the action vocabulary per
  task before PPO starts; `features` and `policy` hold the learned neural
  representations (`training`, `callbacks`, `evaluation`).

**`subsymbolic`** is everything about talking to a language model.
`prompt_builder` composes blocks under a token budget, `arc_resolvers`
supplies the blocks that need computing rather than templating,
`llm_setup` gets a backend into memory, `llm_runtime` generates, and
`llm_run` walks a dataset with checkpointing and wandb logging.
`analyst` is the piece that reads symbolic findings and picks agents.

**`orchestration`** is the multi-agent skeleton (LangGraph) that routes a
task between those three, plus the system-level config. `graph` runs the
paths - symbolic first, then RL in a background process beside the model -
and leaves the choice of answer to a decision function; `hierarchy` is the
one that ranks them by what each can show for its answer without the target
(symbolic: its rule reproduces every training pair; RL: the policy closed
every training pair, which is far from proof - see
`rl/rl_module.py` - so a second model must agree; the model: nothing, until a
second model agrees). The rule search is not in that order yet: its answers
are made and weighed offline (`source_selection`). `context`
adds the search's verified hint to the model's prompt.

**`data`** is configuration and datasets: the action vocabulary and agent
rosters in `configs`, ARC-AGI-1 in `datasets/ARC` and ARC-AGI-2 in `datasets/ARC2`, prompt templates in
`prompts`. Beside the task files, `datasets/ARC/idx2agent.pkl` labels each
task with the agent that suits it, and `evaluation_difficulty.json` grades
the 400 evaluation tasks by hand (easy, medium, hard, very_hard,
impossible; the 27 the symbolic modules solve are `symbolic`, and were never
shown to an LLM; two that they do not solve, put there at first, are
graded `medium` and left to the LLM, and a third, f9d67f8b, is `oversized`:
its four 30 x 30 pairs need far more context than the rest of the split, so
it is left out of the LLM runs). `task2difficulty.json` is not that
grade - it says 'easy' for every training task and 'hard' for every
evaluation one.

**`scripts`** are the measurement tools. They are not part of any run -
each exists because a question came up that the code could not answer by
being read, and its docstring says which. By what they measure: the search
(`search_budget`, `search_census`, `stroke_census`,
`compare_reward_approaches`, `harvest_traces`), the symbolic layer
(`symbolic_coverage`, `rule_probe`, `transform_probe`, `failure_probe`,
`feature_probe`, `check_invariants`), training (`rl_compare`,
`rl_evaluation`), prompts (`compare_llm_arms`, `prompt_variants`,
`run_prompt_variants`, `prompt_oracles`, `tpu_gemma_probe`), the model with room to reason, on a hosted service under a spending limit (`llm_hosted`), and the sources
together (`solved_by_source`, `source_answers`). The rest is upkeep:
`module_map`, `sync_llm_kit`, and the Kaggle queue (`kaggle_queue`,
`kaggle_launch`, `kaggle_worker`).

**`utils`** is plotting and small shared helpers.

## Hypotheses, evidence, and who decides

A task is treated as a set of hypotheses about the rule, from three generators (the object search, the
learned policy, the language model), and an answer is a hypothesis's prediction on the test input. What
makes a hypothesis believed is the evidence it can show *without the target*, which differs by source and
is what `orchestration/hierarchy.py` ranks: a solver's rule that reproduces every training pair with that
pair held out; a policy that closed every pair and whose answer a second model accepted; a model's
answer that a second model accepted. The facts are separated from the assumptions in the code, not
in prose: acceptance is the deterministic rule's and is never the model's.

Around that rule there are options, each off by default and each leaving the rule as the fallback.

- **The orchestrator as a model** (`llm_orchestrator`). A model is shown the evidence and the actions that
  are open - retry the model, wait once for RL, give up - and chooses among them. It cannot open a closed
  action and cannot validate what the evidence does not support; a reply it cannot make sense of is
  the rule's choice, and the log records that. The coordinator that hands a task to the next agent works
  the same way.
- **Checking an answer without a model** (`symbolic/invariants`). What every training pair does - the
  output's shape, the colours it brings in, a symmetry, how much is left alone - is held against the
  answer. It can refuse and cannot confirm. Measured on ARC's own tasks (`scripts/check_invariants.py`): the
  real test output is refused in 0.7% of tasks, the output of another task in 95-97%, a test input handed
  back unchanged in 26-28%, and a near miss (1-3 cells recoloured with the answer's own colours) in
  7-9% - flagged by a weak condition in about 36%. So it catches the gross failures and almost none of the
  fine ones, which is where a second model, or a search, is still wanted.
- **The refinement loop** (`refine`, `feedback`). The model is asked again with its answer and the reasons
  the checks gave, "the answer is 5x5, the examples give 3x3", and not just the fact of a refusal. Whether
  this helps is a measurement the driver makes, with the attempts of every run kept.
- **Tools the model may ask for** (`tools`): the symbolic summary, the search's hint. Given up front,
  both moved little on the evaluation tasks (the summary: 5 won, 2 lost, p = 0.45); asking for them on
  demand is built and has not been shown to pay.
- **A trace** (`trace`). Every piece reports the time and tokens of its phase, so a run says whether the
  seconds went to the solvers, the prompt, the model, the second model, the decisions or the wait for RL.

## Things that bite

- **An action is several numbers**, not one. Object addressing is
  `(transform, object_1, object_2)` over object slots; coordinate addressing
  is `(transform, i1, j1, i2, j2)` over the rows and columns of the grid.
  The slots are the objects the task's grids fill when the job narrows them
  to the task (a median of 3), and `MAX_OBJECTS = 16` when nothing does. A
  slot beyond the objects a grid actually has is a legal action that does
  nothing.
  `rl/program_env.py` is the exception: its action is `(name, cut, selector,
  selector)`, the same words for every grid of the task.
- **Turning an object of even size moves it.** `rotate90`, `fliplr` and
  `flipud` turn about the centre cell, and an even side has none, so in
  `ARCGridWorld` the object also shifts by one, or is not turned at the
  grid's edge. `ProgramEnv` turns it in its box.
- **Colours and directions are baked into action names.** `red_recolor` is
  "recolor to colour 2"; the vocabulary is generated per colour and per
  direction, so its size depends on which colours you build it with -
  89 names at two colours and two directions, 145 at three colours, 1669
  at ten colours and the four main directions, 3037 at all ten and all
  eight. The search narrows it per task before anything learns over it.
- **`max_int` counts `2 * matches - valid`**, so fixing one cell moves it
  by two. Gains read off it are in those units, not in cells.
- **A transform that cannot apply returns the grid untouched.** It never
  half-applies and never raises, which is why "nothing happened" and "this
  was refused" look identical from outside.
- **`repr_level` decides what an object is**: level 1 is colour-agnostic
  connected components, level 2 is per colour. Relations that hold at one
  level are absent at the other - `touches` never fires at level 1.
- **Prompt `blocks` and `resolvers` are separate lists.** A block whose
  name matches a resolver is computed; otherwise a template of that name is
  rendered. `overrides` wins over both.
- **Background is decided in two ways.** The rule search takes the most
  common colour, 0 on a tie (`symbolic/cell_features.py:background`); the
  analysis (`symbolic/utils.py:resolve_background`) may say a grid has none.
- **Most measuring scripts read only a task's first test input.** 19 tasks
  of the ARC-AGI-1 evaluation split have more than one, and 49 of the 120 of
  ARC-AGI-2. `rule_probe` and `transform_probe` score them all.
- **ARC-AGI-2's training split holds most of ARC-AGI-1**: 391 of its training
  tasks and 376 of its evaluation tasks. Anything learnt from the one has
  seen the other.
- **Search shards are only poolable within one vocabulary.** Action 47 is a
  name, not a number.
- **A hint is said only when it is verified.** `hints_for` reproduces every
  training pair with the same kinds of step, or says nothing; the summary
  the LLM reads (`symbolic/findings.py`) states a fact only when it holds
  in every example. Both are computed for the task in hand, not read from a
  file.
- **Observation padding is not grid padding.** When a task's examples
  differ in size the observation is padded to the largest and carries
  `grid_shape`, and the extractor crops it back; the env's own grid is never
  padded.

<!-- generated by scripts/module_map.py - do not edit below -->

```mermaid
graph TD
  data["data (9)"]
  orchestration["orchestration (24)"]
  rl["rl (29)"]
  scripts["scripts (35)"]
  subsymbolic["subsymbolic (15)"]
  symbolic["symbolic (20)"]
  tests["tests (118)"]
  utils["utils (3)"]
  tests -->|149| rl
  tests -->|53| symbolic
  tests -->|48| subsymbolic
  tests -->|46| orchestration
  scripts -->|37| rl
  orchestration -->|33| subsymbolic
  rl -->|32| symbolic
  tests -->|25| data
  scripts -->|17| data
  tests -->|16| scripts
  rl -->|14| data
  orchestration -->|13| symbolic
  orchestration -->|12| rl
  scripts -->|12| symbolic
  scripts -->|11| orchestration
  scripts -->|10| subsymbolic
  orchestration -->|5| data
  data -->|3| rl
  rl -->|3| utils
  subsymbolic -->|2| symbolic
  data -->|1| symbolic
  data -->|1| utils
  scripts -->|1| utils
  subsymbolic -->|1| data
  subsymbolic -->|1| utils
  symbolic -->|1| rl
  tests -->|1| utils
  utils -->|1| data
  utils -->|1| symbolic
```

| module | imported by |
| --- | ---: |
| `data.configs.agents_config` | 6 |
| `data.configs.env_configs` | 18 |
| `data.configs.rl_configs` | 15 |
| `data.datasets.ARC.arc_dataset` | 4 |
| `data.datasets.splits` | 19 |
| `orchestration.__main__` | 0 |
| `orchestration.assemble` | 3 |
| `orchestration.bench` | 0 |
| `orchestration.blocks` | 3 |
| `orchestration.configs` | 17 |
| `orchestration.context` | 1 |
| `orchestration.controlled_llm` | 3 |
| `orchestration.data_requests` | 3 |
| `orchestration.elicit_trace_needs` | 1 |
| `orchestration.feedback` | 4 |
| `orchestration.graph` | 13 |
| `orchestration.hierarchy` | 7 |
| `orchestration.llm_only` | 7 |
| `orchestration.llm_orchestrator` | 2 |
| `orchestration.refine` | 2 |
| `orchestration.refine_core` | 2 |
| `orchestration.regrade_llm_only` | 1 |
| `orchestration.roster` | 3 |
| `orchestration.rule_report` | 1 |
| `orchestration.run` | 8 |
| `orchestration.source_selection` | 0 |
| `orchestration.tools` | 6 |
| `orchestration.trace` | 11 |
| `rl.action_structure` | 10 |
| `rl.arc_env` | 15 |
| `rl.arc_hp_search` | 1 |
| `rl.arc_task` | 47 |
| `rl.arc_transformators` | 6 |
| `rl.arc_world` | 5 |
| `rl.callbacks` | 3 |
| `rl.cellular_rl` | 3 |
| `rl.coordinate_search` | 4 |
| `rl.copies` | 4 |
| `rl.evaluation` | 5 |
| `rl.features` | 10 |
| `rl.mcts` | 10 |
| `rl.optimization` | 2 |
| `rl.plotting` | 4 |
| `rl.policy` | 5 |
| `rl.program_env` | 18 |
| `rl.program_policy` | 7 |
| `rl.program_search` | 17 |
| `rl.reactive_policy` | 3 |
| `rl.rl_job` | 7 |
| `rl.rl_module` | 9 |
| `rl.search_hints` | 20 |
| `rl.shape_programs` | 9 |
| `rl.strokes` | 5 |
| `rl.training` | 15 |
| `rl.utils` | 10 |
| `rl.zero_shot_prior` | 6 |
| `scripts.benchmark_summary` | 0 |
| `scripts.check_invariants` | 0 |
| `scripts.code_ablation_and_scaling` | 0 |
| `scripts.compare_llm_arms` | 0 |
| `scripts.compare_reward_approaches` | 2 |
| `scripts.controlled_llm_eval` | 1 |
| `scripts.failure_probe` | 0 |
| `scripts.feature_probe` | 0 |
| `scripts.harvest_traces` | 0 |
| `scripts.kaggle_launch` | 0 |
| `scripts.kaggle_queue` | 0 |
| `scripts.kaggle_worker` | 0 |
| `scripts.llm_hosted` | 1 |
| `scripts.macro_bank_eval` | 0 |
| `scripts.module_map` | 0 |
| `scripts.program_prior_check` | 0 |
| `scripts.program_reuse_check` | 0 |
| `scripts.program_search_budget` | 2 |
| `scripts.program_vocabulary_check` | 0 |
| `scripts.prompt_oracles` | 0 |
| `scripts.prompt_variants` | 0 |
| `scripts.rl_compare` | 3 |
| `scripts.rl_evaluation` | 0 |
| `scripts.rule_probe` | 0 |
| `scripts.run_prompt_variants` | 0 |
| `scripts.search_budget` | 0 |
| `scripts.search_census` | 0 |
| `scripts.solved_by_source` | 0 |
| `scripts.source_answers` | 1 |
| `scripts.stroke_census` | 0 |
| `scripts.symbolic_coverage` | 3 |
| `scripts.sync_llm_kit` | 0 |
| `scripts.tpu_gemma_probe` | 0 |
| `scripts.train_program_prior` | 0 |
| `scripts.transform_probe` | 0 |
| `subsymbolic.analyst` | 4 |
| `subsymbolic.answer_check` | 2 |
| `subsymbolic.arc_evaluators` | 1 |
| `subsymbolic.arc_grid_formatting` | 5 |
| `subsymbolic.arc_resolvers` | 4 |
| `subsymbolic.llm_run` | 4 |
| `subsymbolic.llm_runtime` | 6 |
| `subsymbolic.llm_setup` | 10 |
| `subsymbolic.local_config` | 6 |
| `subsymbolic.logging` | 1 |
| `subsymbolic.prompt_builder` | 30 |
| `subsymbolic.registry` | 14 |
| `subsymbolic.subsymbolic_module` | 8 |
| `subsymbolic.utils` | 12 |
| `symbolic.analyzer` | 3 |
| `symbolic.cell_features` | 10 |
| `symbolic.color_names` | 1 |
| `symbolic.core_ir` | 2 |
| `symbolic.findings` | 5 |
| `symbolic.grid_transforms` | 4 |
| `symbolic.invariants` | 7 |
| `symbolic.macro_bank` | 5 |
| `symbolic.object_transitions` | 4 |
| `symbolic.objects_analysis` | 21 |
| `symbolic.patterns` | 6 |
| `symbolic.rule_diagnosis` | 0 |
| `symbolic.rule_search` | 1 |
| `symbolic.rule_solver` | 2 |
| `symbolic.selectors` | 14 |
| `symbolic.summaries` | 12 |
| `symbolic.symbolic_module` | 11 |
| `symbolic.transformed_rules` | 0 |
| `symbolic.utils` | 11 |
| `utils.plotting` | 5 |
| `utils.utils` | 2 |

Packages that import each other:

- `data` -> `rl` (3) against `rl` -> `data` (14):
  - `data.configs.rl_configs imports rl.policy`
  - `data.configs.rl_configs imports rl.utils`
  - `data.datasets.ARC.arc_dataset imports rl.arc_task`
- `symbolic` -> `rl` (1) against `rl` -> `symbolic` (32):
  - `symbolic.summaries imports rl.arc_task`
- `data` -> `utils` (1) against `utils` -> `data` (1):
  - `data.datasets.ARC.arc_dataset imports utils.utils`

<!-- end generated -->
