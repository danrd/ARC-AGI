## About ARC-AGI

The **Abstraction and Reasoning Corpus for Artificial General Intelligence (ARC-AGI)** is a benchmark designed to measure an AI system's fluid intelligence — its ability to efficiently learn new skills and solve novel, unseen problems. 

Unlike traditional machine learning benchmarks that test pattern matching on vast amounts of specialized training data, ARC-AGI focuses on few-shot learning based on core human knowledge priors (e.g., object cohesion, basic geometry, and topology). The fundamental goal of the benchmark is to shift AI research away from brute-force memorization and toward systems capable of genuine abstraction, reasoning, and generalization.

### Challenge Milestones
The ARC-AGI dataset has evolved through three primary iterations, each expanding the scope of the challenge:

* **Version 1 (Classic):** The original dataset establishing the baseline for artificial fluid intelligence. It focuses on core cognitive priors — such as object cohesion, basic geometry, and topology — evaluated through static input-output grids.
* **Version 2 (Advanced):** A scaled progression of the classic dataset. It maintains the fundamental spirit and structural format of the original tasks but introduces significantly higher conceptual complexity and compositional difficulty.
* **Version 3 (Current / Interactive):** The latest and most ambitious iteration of the benchmark. This version shifts the paradigm from static grid transformations to interactive problem-solving, emphasizing sequential decision-making and environmental feedback.

---

## Proposed Approach: A Neuro-Symbolic Multi-Agent Architecture

This repository tries several ways of solving an ARC task side by side and joins them with an orchestrator, rather than building one solver. The design combines **Multi-Agent Systems (MAS)** with **Neuro-Symbolic AI**, and each way works on its own representation of a task:

* **Symbolic:** exact rules, structural descriptions and discrete transformations, each checked against the training pairs.
* **Sub-symbolic:** a language model that is shown the task and, optionally, what the other two found about it.
* **Interactive:** the grid as an environment that a tree search and a reinforcement-learning agent act on.

What decides between their answers is the evidence each can show without the target: a rule that reproduces a training pair it was not fitted on is trusted more than a policy that closed every pair, and that more than a model's own word (see [ARCHITECTURE.md](ARCHITECTURE.md), "Hypotheses, evidence, and who decides").

---

## Implementation

* `symbolic/` - the **symbolic** path: solvers, the cell-rule search, and the analysis of a task into findings.
* `subsymbolic/` - the **sub-symbolic** path: prompt construction and inference backends.
* `rl/` - the **interactive** path: the grid environment, the tree search over its actions, and PPO training per task.
* `orchestration/` - the coordinator/agent graph (LangGraph) that runs the three and chooses an answer.
* `data/` - datasets (ARC-AGI-1 and ARC-AGI-2), prompt templates, per-module configs, and the records of past experiments in `data/experiments/`.
* `scripts/` - the measuring tools, and the queue that runs them on Kaggle.
* `utils/`, `tests/` - shared helpers and the test suite.

`ARCHITECTURE.md` says how the packages depend on each other, where to start reading for a given question, and what tends to bite. Its module map at the bottom is generated (`python scripts/module_map.py --write`), and the layering it describes is a checked contract (`lint-imports`).

### Working on it

```
pip install -e ".[rl,test]"          # or the extras you need: hf, vllm, llama-cpp, openrouter, logging
uv sync --extra rl --extra test      # the same at the versions of uv.lock, with the dev tools (ruff, import-linter)
pytest                               # the test suite, a few minutes
ruff check .                         # lint and import order (--fix sorts the imports)
lint-imports                         # the layering contract
python scripts/module_map.py --check # ARCHITECTURE.md's module map is current
python -m orchestration              # one task through the coordinator -> agent -> module graph
```

---

## Status

This is ongoing research. The code and the records of the experiments so far (`data/experiments/`) are in this repository; the evaluation is not finished, so nothing here should be read as a benchmark result. The results will be written up in the accompanying paper.

---

## License

This repository is licensed under the [MIT License](LICENSE).
