"""LangGraph-based multi-agent orchestration skeleton for ARC-AGI solving.

Two-level graph:
  - System graph (Coordinator): picks an Agent, gets its solution, validates
    it, delegates to another Agent if rejected. Bounded by
    SystemRunConfig.max_system_iterations.
  - Agent graph (Decision module): gated + parallel module execution.
        1. Symbolic runs synchronously first (cheap) — if it validates, done.
        2. Otherwise RL training starts as a background subprocess
           (RLJobHandle — non-blocking, cancellable) and, without waiting on
           it, the LLM (Subsymbolic) is called (blocking, but fast — it's a
           request to an already-running server).
        3. Each time the LLM answers, the decision module looks at what's
           available (LLM's answer, and RL's result if it happened to
           already be ready) and picks ONE of: accept, retry the LLM with
           different params (RL keeps running), or wait on RL once with a
           bounded timeout. Whichever path ends the agent's turn cancels RL
           if it's still running and wasn't the accepted source.
    Bounded by AgentRunConfig.max_agent_iterations (counts symbolic + every
    LLM attempt) and AgentRunConfig.rl_wait_timeout (the RL wait is one-shot
    and bounded, never an open-ended loop).
    Compiled as its own graph and invoked as a single node from the system
    graph (standard LangGraph pattern for hierarchical agents).

The graph only routes; which answer to believe is the decision function's
call. default_decision_fn accepts whatever came last, and
orchestration.hierarchy.hierarchical_decision_fn ranks the sources.
"""
from __future__ import annotations

import operator
from dataclasses import dataclass, field
from typing import Annotated, Any, Callable, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from orchestration.configs import AgentRunConfig, SystemRunConfig
from rl.rl_job import RLJobHandle, default_rl_start_fn

# ============================================================================
# IDENTITY DATACLASSES
# ============================================================================

@dataclass
class ModuleInvConfig:
    """Identifies a module invocation (which module, with what params)."""
    module_index: int
    module_name: str
    config_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentInvConfig:
    """Identifies an agent invocation (which agent, its modules).

    `strict` makes `available_modules` the whole truth. By default a module the agent does not list
    falls back to `initial_module`, which is how a one-module agent still runs both steps of the
    graph. A strict agent has what it lists and nothing else: without a symbolic module it skips the
    symbolic gate, without a subsymbolic one it never calls the model, and without an `interactive`
    one (the RL module) no RL job is started.
    """
    agent_index: int
    agent_name: str
    initial_module: ModuleInvConfig
    available_modules: List[Dict]
    strict: bool = False


@dataclass
class InteractionRecord:
    """One entry in the interaction history (agent- or system-level)."""
    iteration: int
    level: str      # 'symbolic' | 'llm' | 'rl' | 'agent'
    name: str        # module_name or agent_name
    solution: str
    status: str       # 'VALIDATED' | 'INVALID' | 'ERROR' | 'PENDING' | 'CANCELLED'


# ============================================================================
# AGENT-LEVEL GRAPH: symbolic gate -> (LLM retry loop || background RL)
# ============================================================================

class AgentState(TypedDict, total=False):
    task: Any
    task_repr: str
    auxiliary_info: Dict[str, Any]
    prompts_modifications: Dict[str, str]

    current_module: ModuleInvConfig       # whichever module module_dispatch_fn should act on right now
    symbolic_module: ModuleInvConfig
    llm_module: ModuleInvConfig
    available_modules: List[Dict]
    run_config: AgentRunConfig

    iteration: int
    solution: str                          # last dispatched candidate's text (symbolic or llm)
    module_results: Dict[str, Any]         # last dispatched candidate's raw results
    last_dispatch: str                     # 'symbolic' | 'llm' — who state["solution"] came from

    rl_handle: Optional[RLJobHandle]
    rl_solution: Optional[Any]
    rl_status: Optional[str]               # None (not resolved yet) | 'ok' | 'error'
    rl_verified: bool
    rl_wait_used: bool

    agent_name: str                        # who is running: its role text is what makes one agent's prompt differ from another's
    rl_enabled: bool                       # False: this agent has no interactive (RL) module; no job is started
    status: str
    validated: bool
    accepted_source: Optional[str]         # 'symbolic' | 'llm' | 'rl'
    next_action: Optional[str]             # 'retry_llm' | 'wait_rl' | 'give_up' (set by decision nodes)

    module_dispatch_fn: Callable[["AgentState"], Dict[str, Any]]
    rl_start_fn: Callable[[Any], RLJobHandle]
    decision_fn: Callable[["AgentState"], Dict[str, Any]]

    history: Annotated[List[InteractionRecord], operator.add]


def _dispatch_transformed_rules(task: Any, cost_limit: float = 5.0, seconds: float = 15.0,
                                require_loo: bool = True) -> Optional[Dict[str, Any]]:
    """Run `symbolic.transformed_rules` (shared Core Knowledge transforms + cell rule search)
    when the 3 fast symbolic solvers did not solve `task`.

    When `require_loo=True` (default), verifies candidates via strict Leave-One-Out
    (`checked_candidates`) across the task's own training pairs; otherwise falls back
    to the cost ceiling `cost_limit`.
    """
    import numpy as np

    from symbolic import rule_search, transformed_rules

    rule_search.RELATIONAL = True
    train = [{"input": np.asarray(s.train_inp), "output": np.asarray(s.train_out)} for s in task.subtasks]
    test_inp = np.asarray(task.test_subtask.train_inp)
    try:
        if require_loo:
            found = transformed_rules.checked_candidates(
                train, test_inp, ("core", "rich", "rich_ext"), seconds=seconds,
                extended=True, compose_d4=True,
            )
        else:
            found = transformed_rules.candidates(
                train, test_inp, ("core", "rich", "rich_ext"), seconds=seconds,
                extended=True, compose_d4=True,
            )
            found = [c for c in found if c.cost <= cost_limit]
    except MemoryError:
        return None
    if not found:
        return None
    guesses = transformed_rules.attempts(found, tries=1)
    if not guesses:
        return None
    top = found[0]
    return {
        "solution": guesses[0],
        "module_results": {
            "source": "rules",
            "transform": top.transform,
            "cost": round(float(top.cost), 3),
            "loo_rate": top.loo_rate,
            "debug": f"transformed_rules:{top.transform} cost={top.cost:.2f} loo={top.loo_rate}",
        },
    }


def _dispatch_symbolic(task: Any, symbolic_module: Optional[Any] = None,
                       include_rules: bool = False, rule_cost_limit: float = 5.0,
                       rule_seconds: float = 15.0) -> Dict[str, Any]:
    """Tries each of SymbolicModule's solvers in turn, returns the first
    success. Solvers need no model/config, so default instances are built
    here if the caller didn't supply one.

    Through checked_solve rather than solve: a claim these solvers make is
    right 7-9% of the time, and holding it to the task's own examples takes
    that to 100% on training and 93.5% on evaluation - see checked_solve. A solver that cannot reproduce an example it was shown comes
    back as a failure here, so the next solver gets its turn instead of
    the first claim winning. When `include_rules=True`, falls back to
    `symbolic.transformed_rules` capped at `rule_cost_limit` and `rule_seconds`.
    """
    from symbolic.symbolic_module import SymbolicModule, checked_solve

    # One module per font colour the task's training pairs suggest, unless
    # the caller fixed one: a solver told the wrong colour for the missing or
    # background cells finds nothing where the right one solves the task.
    modules = [symbolic_module] if symbolic_module else SymbolicModule.for_task(task)
    errors = []
    for module in modules:
        for solver in (module.mixer, module.upscale_or_covering, module.color_restore):
            result = checked_solve(solver, task)
            if result.success:
                return {"solution": result.grid, "module_results": {"debug": result.debug}}
            errors.append(result.debug)
    if include_rules:
        rule_hit = _dispatch_transformed_rules(task, cost_limit=rule_cost_limit, seconds=rule_seconds)
        if rule_hit is not None:
            return rule_hit
    return {"solution": "", "module_results": {"error": "; ".join(errors)}}


def default_module_dispatch(state: AgentState) -> Dict[str, Any]:
    """Runs `current_module`. Symbolic solvers need no model/config, so
    they get a real default here. Subsymbolic (LLM) needs a tokenizer and
    inference backend configured at the system level — pass
    module_dispatch_fn=make_module_dispatch_fn(subsymbolic_module=...) to
    solve_task() instead of relying on this default for that case."""
    module_name = state["current_module"].module_name.lower()
    if module_name == "symbolic":
        return _dispatch_symbolic(state["task"])
    return {"solution": "", "module_results": {
        "error": f"no default dispatch for module {module_name!r} — "
                 "configure it via make_module_dispatch_fn()",
    }}


def make_module_dispatch_fn(
    symbolic_module: Optional[Any] = None,
    subsymbolic_module: Optional[Any] = None,
    include_rules: bool = False,
    rule_cost_limit: float = 5.0,
    rule_seconds: float = 15.0,
) -> Callable[[AgentState], Dict[str, Any]]:
    """Builds a module_dispatch_fn for solve_task(), routing to real module
    instances assembled once at the system level — pass a
    symbolic.symbolic_module.SymbolicModule and/or a
    subsymbolic.subsymbolic_module.SubsymbolicModule (the latter needs a
    tokenizer + inference backend, too expensive/config-dependent to build
    a working default for here)."""
    def dispatch(state: AgentState) -> Dict[str, Any]:
        module_name = state["current_module"].module_name.lower()
        task = state["task"]

        if module_name == "symbolic":
            return _dispatch_symbolic(
                task, symbolic_module,
                include_rules=include_rules,
                rule_cost_limit=rule_cost_limit,
                rule_seconds=rule_seconds,
            )
        if module_name == "subsymbolic":
            if subsymbolic_module is None:
                return {"solution": "", "module_results": {"error": "no SubsymbolicModule configured"}}
            return subsymbolic_module.solve(task, context=state.get("auxiliary_info", {}))
        return {"solution": "", "module_results": {"error": f"unknown module: {module_name!r}"}}

    return dispatch


def default_decision_fn(state: AgentState) -> Dict[str, Any]:
    """Accepts whatever was most recently (successfully) dispatched, never
    retries or waits on RL. Placeholder — replace with the real validator."""
    solution = state.get("solution")
    no_solution = solution is None or (isinstance(solution, str) and solution == "")
    # not "not solution": solution may be a numpy grid, whose truth value
    # (for anything but a single cell) is ambiguous to bool().
    if "error" in state.get("module_results", {}) or no_solution:
        return {"status": "INVALID", "action": "give_up"}
    return {"status": "VALIDATED", "source": state.get("last_dispatch", "symbolic")}


def _cancel_rl_if_unused(state: AgentState, accepted_source: Optional[str]) -> None:
    handle: Optional[RLJobHandle] = state.get("rl_handle")
    if handle is not None and accepted_source != "rl" and handle.process.is_alive():
        handle.cancel()


def _max_iterations(state: AgentState) -> int:
    run_config: AgentRunConfig = state.get("run_config") or AgentRunConfig()
    return run_config.max_agent_iterations


# -- nodes -------------------------------------------------------------------

def _execute_symbolic_node(state: AgentState) -> Dict[str, Any]:
    iteration = state.get("iteration", 0) + 1
    dispatch_fn = state.get("module_dispatch_fn", default_module_dispatch)
    result = dispatch_fn({**state, "current_module": state["symbolic_module"]})
    solution = result.get("solution", "")
    module_results = result.get("module_results", {})

    record = InteractionRecord(
        iteration=iteration, level="symbolic", name=state["symbolic_module"].module_name,
        solution=solution, status="ERROR" if "error" in module_results else "PENDING",
    )
    return {
        "iteration": iteration, "solution": solution, "module_results": module_results,
        "last_dispatch": "symbolic", "history": [record],
    }


def _decide_symbolic_node(state: AgentState) -> Dict[str, Any]:
    decision_fn = state.get("decision_fn", default_decision_fn)
    decision = decision_fn(state)
    if decision.get("status") == "VALIDATED":
        return {"validated": True, "accepted_source": "symbolic"}
    return {"validated": False}


def _dispatch_parallel_node(state: AgentState) -> Dict[str, Any]:
    rl_start_fn = state.get("rl_start_fn", default_rl_start_fn)
    rl_handle = rl_start_fn(state["task"]) if state.get("rl_enabled", True) else None

    iteration = state.get("iteration", 0) + 1
    dispatch_fn = state.get("module_dispatch_fn", default_module_dispatch)
    result = dispatch_fn({**state, "current_module": state["llm_module"]})
    solution = result.get("solution", "")
    module_results = result.get("module_results", {})

    record = InteractionRecord(
        iteration=iteration, level="llm", name=state["llm_module"].module_name,
        solution=solution, status="ERROR" if "error" in module_results else "PENDING",
    )
    return {
        "rl_handle": rl_handle, "rl_solution": None, "rl_status": None, "rl_verified": False, "rl_wait_used": False,
        "iteration": iteration, "solution": solution, "module_results": module_results,
        "last_dispatch": "llm", "history": [record],
    }


def _call_llm_again_node(state: AgentState) -> Dict[str, Any]:
    iteration = state.get("iteration", 0) + 1
    dispatch_fn = state.get("module_dispatch_fn", default_module_dispatch)
    result = dispatch_fn({**state, "current_module": state["llm_module"]})
    solution = result.get("solution", "")
    module_results = result.get("module_results", {})

    record = InteractionRecord(
        iteration=iteration, level="llm", name=state["llm_module"].module_name,
        solution=solution, status="ERROR" if "error" in module_results else "PENDING",
    )
    return {
        "iteration": iteration, "solution": solution, "module_results": module_results,
        "last_dispatch": "llm", "history": [record],
    }


def _poll_rl(state: AgentState) -> Dict[str, Any]:
    handle: Optional[RLJobHandle] = state.get("rl_handle")
    if handle is None or state.get("rl_status") is not None:
        return {}
    result = handle.poll()
    if result is None:
        return {}
    return {
        "rl_solution": result.get("solution"),
        "rl_status": result.get("status"),
        "rl_verified": bool(result.get("rl_verified", False)),
    }


def _decide_after_llm_node(state: AgentState) -> Dict[str, Any]:
    update = _poll_rl(state)
    merged_state = {**state, **update}

    decision_fn = merged_state.get("decision_fn", default_decision_fn)
    decision = decision_fn(merged_state)
    status = decision.get("status", "INVALID")

    if status == "VALIDATED":
        source = decision.get("source", "llm")
        solution = merged_state["solution"] if source != "rl" else merged_state.get("rl_solution")
        _cancel_rl_if_unused(merged_state, source)
        update.update({"validated": True, "accepted_source": source, "solution": solution, "next_action": None})
        return update

    action = decision.get("action", "give_up")
    if action == "retry_llm" and merged_state.get("iteration", 0) < _max_iterations(merged_state):
        next_module = decision.get("next_module") or merged_state["llm_module"]
        update.update({"validated": False, "next_action": "retry_llm", "llm_module": next_module})
        return update

    if action == "wait_rl" and not merged_state.get("rl_wait_used") and merged_state.get("rl_handle") is not None:
        update.update({"validated": False, "next_action": "wait_rl"})
        return update

    _cancel_rl_if_unused(merged_state, accepted_source=None)
    update.update({"validated": False, "next_action": "give_up"})
    return update


def _wait_for_rl_node(state: AgentState) -> Dict[str, Any]:
    run_config: AgentRunConfig = state.get("run_config") or AgentRunConfig()
    handle: Optional[RLJobHandle] = state.get("rl_handle")
    result = handle.wait(timeout=run_config.rl_wait_timeout) if handle is not None else None

    update: Dict[str, Any] = {"rl_wait_used": True}
    if result is not None:
        update["rl_solution"] = result.get("solution")
        update["rl_status"] = result.get("status")
        update["rl_verified"] = bool(result.get("rl_verified", False))
        record = InteractionRecord(iteration=state.get("iteration", 0), level="rl",
                                    name="rl", solution=str(result.get("solution")),
                                    status="PENDING" if result.get("status") == "ok" else "ERROR")
        update["history"] = [record]
    else:
        # timed out — give up on RL, we already spent the one wait we get
        if handle is not None:
            handle.cancel()
        record = InteractionRecord(iteration=state.get("iteration", 0), level="rl",
                                    name="rl", solution="", status="CANCELLED")
        update["history"] = [record]
    return update


def _decide_final_node(state: AgentState) -> Dict[str, Any]:
    decision_fn = state.get("decision_fn", default_decision_fn)
    decision = decision_fn(state)
    status = decision.get("status", "INVALID")

    if status == "VALIDATED":
        source = decision.get("source", "llm")
        solution = state["solution"] if source != "rl" else state.get("rl_solution")
        _cancel_rl_if_unused(state, source)
        return {"validated": True, "accepted_source": source, "solution": solution, "next_action": None}

    action = decision.get("action", "give_up")
    if action == "retry_llm" and state.get("iteration", 0) < _max_iterations(state):
        next_module = decision.get("next_module") or state["llm_module"]
        return {"validated": False, "next_action": "retry_llm", "llm_module": next_module}

    _cancel_rl_if_unused(state, accepted_source=None)
    return {"validated": False, "next_action": "give_up"}


# -- routing ------------------------------------------------------------------

def _route_start(state: AgentState) -> str:
    """The symbolic gate when the agent has one, the model when it has only that, nothing when neither."""
    if state.get("symbolic_module") is not None:
        return "execute_symbolic"
    return "dispatch_parallel" if state.get("llm_module") is not None else END


def _route_after_symbolic(state: AgentState) -> str:
    if state.get("validated") or state.get("llm_module") is None:
        return END
    return "dispatch_parallel"


def _route_after_llm_decision(state: AgentState) -> str:
    if state.get("validated"):
        return END
    action = state.get("next_action")
    if action == "retry_llm":
        return "call_llm_again"
    if action == "wait_rl":
        return "wait_for_rl"
    return END


def _route_after_final_decision(state: AgentState) -> str:
    if state.get("validated"):
        return END
    if state.get("next_action") == "retry_llm":
        return "call_llm_again"
    return END


def build_agent_graph():
    graph = StateGraph(AgentState)
    graph.add_node("execute_symbolic", _execute_symbolic_node)
    graph.add_node("decide_symbolic", _decide_symbolic_node)
    graph.add_node("dispatch_parallel", _dispatch_parallel_node)
    graph.add_node("call_llm_again", _call_llm_again_node)
    graph.add_node("decide_after_llm", _decide_after_llm_node)
    graph.add_node("wait_for_rl", _wait_for_rl_node)
    graph.add_node("decide_final", _decide_final_node)

    graph.add_conditional_edges(START, _route_start)
    graph.add_edge("execute_symbolic", "decide_symbolic")
    graph.add_conditional_edges("decide_symbolic", _route_after_symbolic)

    graph.add_edge("dispatch_parallel", "decide_after_llm")
    graph.add_edge("call_llm_again", "decide_after_llm")
    graph.add_conditional_edges("decide_after_llm", _route_after_llm_decision)

    graph.add_edge("wait_for_rl", "decide_final")
    graph.add_conditional_edges("decide_final", _route_after_final_decision)

    return graph.compile()


AGENT_GRAPH = build_agent_graph()


# ============================================================================
# SYSTEM-LEVEL GRAPH (coordinator <-> agents)
# ============================================================================

class SystemState(TypedDict, total=False):
    task: Any
    task_repr: str
    auxiliary_info: Dict[str, Any]
    prompts_modifications: Dict[str, str]

    current_agent: AgentInvConfig
    available_agents: List[Dict]
    run_config: SystemRunConfig

    iteration: int
    solution: str
    status: str
    validated: bool
    accepted_source: Optional[str]         # who the accepted answer came from, as in AgentState
    has_next: bool

    module_dispatch_fn: Callable[[AgentState], Dict[str, Any]]
    rl_start_fn: Callable[[Any], RLJobHandle]
    agent_decision_fn: Callable[[AgentState], Dict[str, Any]]
    coordinator_fn: Callable[["SystemState"], Dict[str, Any]]

    history: Annotated[List[InteractionRecord], operator.add]


def default_coordinator_fn(state: SystemState) -> Dict[str, Any]:
    """System-level coordinator: accept the agent's solution or delegate to
    another agent. Placeholder — replace with the real LLM-backed validator."""
    return {"status": "VALIDATED", "next_agent": None}


def _find_module_by_type(available_modules: List[Dict], type_name: str) -> Optional[ModuleInvConfig]:
    """Exact (case-insensitive) match on module name — not substring, since
    "symbolic" is itself a substring of "subsymbolic" and a substring match
    would silently pick the wrong module depending on list order."""
    for module in available_modules:
        if module.get("name", "").lower() == type_name:
            return ModuleInvConfig(module_index=module["index"], module_name=module["name"], config_params={})
    return None


def _run_agent_node(state: SystemState) -> Dict[str, Any]:
    iteration = state.get("iteration", 0) + 1
    agent = state["current_agent"]
    run_config: SystemRunConfig = state.get("run_config") or SystemRunConfig()

    symbolic_module = _find_module_by_type(agent.available_modules, "symbolic")
    llm_module = _find_module_by_type(agent.available_modules, "subsymbolic")
    if not agent.strict:
        symbolic_module = symbolic_module or agent.initial_module
        llm_module = llm_module or agent.initial_module
    rl_enabled = not agent.strict or _find_module_by_type(agent.available_modules, "interactive") is not None

    agent_state: AgentState = {
        "task": state["task"],
        "task_repr": state["task_repr"],
        "auxiliary_info": state["auxiliary_info"],
        "prompts_modifications": state["prompts_modifications"],
        "symbolic_module": symbolic_module,
        "llm_module": llm_module,
        "available_modules": agent.available_modules,
        "run_config": run_config.agent_run_config,
        "iteration": 0,
        "module_dispatch_fn": state.get("module_dispatch_fn", default_module_dispatch),
        "rl_start_fn": state.get("rl_start_fn", default_rl_start_fn),
        "decision_fn": state.get("agent_decision_fn", default_decision_fn),
        "rl_enabled": rl_enabled,
        "agent_name": agent.agent_name,
    }
    agent_result = AGENT_GRAPH.invoke(agent_state)
    solution = agent_result.get("solution", "")

    record = InteractionRecord(
        iteration=iteration, level="agent", name=agent.agent_name,
        solution=str(solution),
        status="VALIDATED" if agent_result.get("validated") else "INVALID",
    )
    return {
        "iteration": iteration,
        "solution": solution,
        "accepted_source": agent_result.get("accepted_source"),
        "history": [record],
    }


def _coordinator_node(state: SystemState) -> Dict[str, Any]:
    coordinator_fn = state.get("coordinator_fn", default_coordinator_fn)
    decision = coordinator_fn(state)
    status = decision.get("status", "INVALID")
    next_agent = decision.get("next_agent")

    update: Dict[str, Any] = {"status": status, "validated": status == "VALIDATED", "has_next": False}
    if status != "VALIDATED" and next_agent is not None:
        update["current_agent"] = next_agent
        update["has_next"] = True
    return update


def _system_should_continue(state: SystemState) -> str:
    if state.get("validated"):
        return END
    run_config: SystemRunConfig = state.get("run_config") or SystemRunConfig()
    if state.get("iteration", 0) >= run_config.max_system_iterations:
        return END
    if not state.get("has_next"):
        return END
    return "run_agent"


def build_system_graph():
    graph = StateGraph(SystemState)
    graph.add_node("run_agent", _run_agent_node)
    graph.add_node("coordinate", _coordinator_node)
    graph.add_edge(START, "run_agent")
    graph.add_edge("run_agent", "coordinate")
    graph.add_conditional_edges("coordinate", _system_should_continue)
    return graph.compile()


SYSTEM_GRAPH = build_system_graph()

# ============================================================================
# ENTRY POINT
# ============================================================================

def solve_task(
    task: Any,
    initial_agent: AgentInvConfig,
    available_agents: List[Dict],
    system_run_config: Optional[SystemRunConfig] = None,
    task_repr: str = "",
    auxiliary_info: Optional[Dict[str, Any]] = None,
    prompts_modifications: Optional[Dict[str, str]] = None,
    module_dispatch_fn: Callable[[AgentState], Dict[str, Any]] = default_module_dispatch,
    rl_start_fn: Callable[[Any], RLJobHandle] = default_rl_start_fn,
    agent_decision_fn: Callable[[AgentState], Dict[str, Any]] = default_decision_fn,
    coordinator_fn: Callable[[SystemState], Dict[str, Any]] = default_coordinator_fn,
) -> Dict[str, Any]:
    """Run the full coordinator -> agent -> module loop for a single task.

    Returns the final SystemState dict (solution text, solution validated
    flag, interaction history). Grid parsing and scoring against the target
    are intentionally left to the caller — hook them onto result["solution"].
    """
    initial_state: SystemState = {
        "task": task,
        "task_repr": task_repr,
        "auxiliary_info": auxiliary_info or {},
        "prompts_modifications": prompts_modifications or {},
        "current_agent": initial_agent,
        "available_agents": available_agents,
        "run_config": system_run_config or SystemRunConfig(),
        "iteration": 0,
        "module_dispatch_fn": module_dispatch_fn,
        "rl_start_fn": rl_start_fn,
        "agent_decision_fn": agent_decision_fn,
        "coordinator_fn": coordinator_fn,
    }
    return SYSTEM_GRAPH.invoke(initial_state)
