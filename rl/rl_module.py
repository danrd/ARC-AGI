"""Aggregates the RL-training solving path: trains a PPO agent on a task
via rl.training.train_on_task.

Symmetric to symbolic.symbolic_module.SymbolicModule /
subsymbolic.subsymbolic_module.SubsymbolicModule: this is what actually
runs inside the background training subprocess started by
rl.rl_job.RLJobHandle — training an RL policy takes real wall-clock time,
unlike the other two modules' calls, which is exactly why it needs to run
in the background rather than block the agent-level graph.

For now: just train_on_task, the one entry point that already exists.
Loading a previously-trained policy and logging can layer on top later.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class RlConfig(BaseModel):
    """Env/reward/training settings for one RL run, by analogy with
    subsymbolic.llm_setup.LlmConfig / subsymbolic.llm_runtime.GenerationConfig.
    PPO hyperparameters stay a plain dict (see rl.rl_job.default_rl_start_fn) -
    they carry non-pydantic-friendly objects (a policy class, an nn.Module,
    a learning-rate schedule function), unlike these plain values."""
    model_config = ConfigDict(validate_assignment=True, extra="forbid", frozen=False)

    model_type: str = "PPO"
    total_steps: int = 200000  # see data.configs.rl_configs.rl_config
    n_eval_episodes: int = 1
    n_envs: int = 1
    seed: int = 42
    evaluations: int = 20
    log_path: str = ".data/logs/rl/"
    max_episode_len: int = 25
    stop_on_solve: bool = False  # see data.configs.rl_configs.rl_config
    right_placement_reward: float = 5.0
    action_penalty: float = 1.0
    repetitive_actions_penalty: float = 1.0
    font_color: float = 0.0
    padding: bool = False
    input_pattern: str = "start"
    milestones_rewards: List[int] = [1, 2, 3, 4]
    reward_approach: int = 3  # see data.configs.rl_configs.rl_config
    pad_val: int = 10
    feasible_actions: Dict[int, str] = Field(default_factory=lambda: {0: "submit"})
    repr_level: int = 1
    observation_space_elements: List[str] = ["objects_emb", "relations_emb",
                                             "delta_input", "delta_target"]
    observation_grid_shape: Optional[Tuple[int, int]] = None
    max_objects: Optional[int] = None  # None: per task, see rl_config
    addressing: Optional[str] = None  # None: per task, see rl_config
    coordinate_shape: Optional[Tuple[int, int]] = None


class RLModule:
    def __init__(self, rl_config: RlConfig, ppo_config: Optional[dict] = None,
                 mode: str = "mixed"):
        self.rl_config = rl_config
        self.ppo_config = ppo_config
        self.mode = mode

    def solve(self, task) -> Dict[str, Any]:
        from rl.training import train_on_task

        accs, lens, agent, train_metrics = train_on_task(
            task=task, rl_config=self.rl_config.model_dump(), PPO_config=self.ppo_config,
            mode=self.mode,
        )
        self.agent = agent
        # The policy's grid on the held-out input is offered as the answer
        # when the policy closed every training pair - the one thing that is
        # known without the answer. The held-out accuracy in train_metrics is
        # measured against the target, which exists only when an experiment
        # scores itself, so a gate on it would open in the benchmark and
        # nowhere else. The gate is not certainty: a policy can fit each pair
        # with its own actions without finding the rule. Over the first 945
        # comparison runs 47 of the 201 that closed every training pair also
        # closed the held-out pair (0.23); over all the training-split runs
        # since it is 0.68, but most of those are on a panel of tasks chosen
        # because something had solved them; and on the evaluation split it
        # was 4 of 7. So the
        # orchestration offers this grid to a second model before taking it
        # (orchestration.hierarchy).
        solved = bool(accs) and all(acc == 1.0 for acc in accs.values())
        return {
            "solution": train_metrics.get("test_grid") if solved else None,
            "module_results": {
                "accuracies": accs,
                "episode_lengths": lens,
                "train_metrics": train_metrics,
            },
        }


DEFAULT_PROGRAM_PRIOR = Path(__file__).resolve().parent.parent / "data" / "experiments" / "program_prior.pt"


class ProgramRLModule:
    """Program-synthesis RL solver using `ProgramEnv` + shape pre/post-transforms
    + `ProgramPriorNet` (`rl.shape_programs.search_shape_program`).

    Unlike per-task PPO (`RLModule`), a solution here is one shared symbolic/RL
    program that reproduces every training pair simultaneously (~96.7% @1
    precision on ARC-1 evaluation), so it sets `rl_verified=True` when solved.
    """

    def __init__(self, seconds: float = 15.0, max_steps: int = 4, search_kind: str = "two_phase",
                 prior_path: Optional[Path] = DEFAULT_PROGRAM_PRIOR, seed: int = 0,
                 temperature: float = 1.2, floor: float = 0.05):
        self.seconds = seconds
        self.max_steps = max_steps
        self.search_kind = search_kind
        self.prior_path = Path(prior_path) if prior_path is not None else None
        self.seed = seed
        self.temperature = temperature
        self.floor = floor
        self._prior = None

    def _load_prior(self):
        if self._prior is None and self.prior_path is not None and self.prior_path.exists():
            import torch

            from rl.program_policy import load_prior

            torch.set_num_threads(1)
            self._prior = load_prior(self.prior_path)
        return self._prior

    def solve(self, task) -> Dict[str, Any]:
        from rl.program_search import is_general_program
        from rl.shape_programs import search_shape_program, shape_answers

        pairs = [(np.asarray(s.train_inp), np.asarray(s.train_out)) for s in task.subtasks]
        test_inp = np.asarray(task.test_subtask.train_inp)
        net = self._load_prior()
        if net is None:
            from rl.zero_shot_prior import task_diff_prior

            prior_fn = task_diff_prior
        else:
            prior_fn = lambda e, p: net.predict(e, p, temperature=self.temperature, floor=self.floor)  # noqa: E731
        found = search_shape_program(
            pairs, test_inputs=[test_inp], seconds=self.seconds, max_steps=self.max_steps,
            search_kind=self.search_kind, rng=np.random.default_rng(self.seed), prior_fn=prior_fn,
        )
        guesses = shape_answers(found, test_inp) if found.solved else []
        grid = guesses[0] if guesses else None
        general_ok = True
        gen_stats: Dict[str, float] = {}
        if found.solved and found.env is not None and found.found is not None and found.found.path:
            general_ok, gen_stats = is_general_program(
                found.env, found.found.path,
                transform=found.transform, post_transform=found.post_transform,
            )
        return {
            "solution": grid,
            "rl_verified": grid is not None and general_ok,
            "module_results": {
                "source": "program",
                "solved": found.solved,
                "general_ok": general_ok,
                "mdl": found.mdl,
                "generalization": gen_stats,
                "transform": found.transform,
                "post_transform": found.post_transform,
                "program": found.program,
                "n_answers": len(guesses),
                "steps": found.steps,
                "seconds": round(found.seconds, 3),
                "closeness": round(found.closeness, 4),
            },
        }
