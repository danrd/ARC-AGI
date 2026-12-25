"""Pictures of a rollout: its grids step by step, and several evaluations side by side."""
import textwrap

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle

from rl.utils import crop_pad, get_step_description, grid_formatting
from utils.plotting import (  # noqa: F401 - plot_grids_comparison/plot_rewards re-exported, RL-specific callers import them from here
    ARC_CMAP_HIGHLIGHT,
    ARC_NORM_HIGHLIGHT,
    plot_grids_comparison,
    plot_rewards,
)


def _select_step_indices(total_steps, num_steps_to_plot, rewards, prioritize_eventful):
    """Which of the 0..total_steps-1 real steps to actually draw.

    Uniform spacing (np.linspace) is the simple default, but on a long
    episode it can step right over the one action that mattered - a big
    reward swing (or penalty) a few steps wide, sitting between two evenly
    spaced samples. When prioritize_eventful is on (the default), the
    first/last step are always kept and the remaining slots go to the
    steps with the largest |reward| instead, so an interesting moment
    can't be silently skipped just because of where the even spacing fell.
    """
    if num_steps_to_plot >= total_steps:
        return list(range(total_steps))
    if not prioritize_eventful or not rewards:
        return list(np.linspace(0, total_steps - 1, num_steps_to_plot, dtype=int))

    must_include = {0, total_steps - 1}
    remaining_slots = max(0, num_steps_to_plot - len(must_include))
    reward_padded = list(rewards) + [0.0] * (total_steps - len(rewards))
    candidates = sorted(
        (i for i in range(total_steps) if i not in must_include),
        key=lambda i: abs(reward_padded[i]),
        reverse=True,
    )
    chosen = must_include | set(candidates[:remaining_slots])
    return sorted(chosen)


def _match_pct(grid, target):
    if target is None:
        return None
    target = crop_pad(grid_formatting(target))
    if grid.shape != target.shape:
        return None
    return float(np.mean(grid == target))


def _highlight_changed_cells(ax, grid, prev_grid):
    """Outline every cell that changed since the previous *real* step (not
    the previous displayed one, even when downsampled) - the grids
    themselves only show two full snapshots, this points at exactly where
    the action in between actually acted."""
    if prev_grid is None or grid.shape != prev_grid.shape:
        return
    for y, x in np.argwhere(grid != prev_grid):
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, edgecolor='red', linewidth=2))


def plot_rollout_grid_trace(rollout, num_steps_to_plot=None, action_mapping=None,
                            figsize=(15, 10), include_descriptions=True, include_info=True,
                            target_grid=None, highlight_changes=True, prioritize_eventful_steps=True):
    """Plots the grid states from a rollout to monitor a trace with textual descriptions.

    Args:
        rollout (dict): a dictionary with keys ['observations', 'actions', 'rewards', 'dones', 'infos', 'total_reward', 'length'].
        where 'observations' contains states with 'grid' attributes representing grid states.
        num_steps_to_plot (int), optional: number of steps to plot. If None, plots all steps.
        plot_rewards (bool), optional: whether to plot rewards alongside the grids.
        figsize (tuple), optional: figure size (width, height).
        include_descriptions (bool), optional: whether to include textual descriptions of each step.
        target_grid (np.ndarray), optional: the goal grid (e.g. subtask.train_out) - when given,
            each step's title also shows its % match to it.
        highlight_changes (bool): outline cells that changed since the previous step.
        prioritize_eventful_steps (bool): when downsampling, prefer the steps with the
            largest |reward| over uniform spacing - see _select_step_indices.

    Returns:
        fig (matplotlib.figure.Figure): the figure containing the grid trace plots.
    """
    # Extract the grid states and other data from the rollout
    states = rollout['observations']
    grids = [crop_pad(grid_formatting(state['grid'])) for state in states if 'grid' in state]
    actions = rollout['actions'] if 'actions' in rollout else []
    rewards = rollout['rewards'] if 'rewards' in rollout else []
    infos = rollout['infos'] if 'infos' in rollout else []

    # Determine number of steps to plot
    total_steps = len(grids)
    if num_steps_to_plot is None:
        num_steps_to_plot = total_steps
    else:
        num_steps_to_plot = min(num_steps_to_plot, total_steps)

    if num_steps_to_plot == 0:
        fig = plt.figure(figsize=figsize)
        fig.text(0.5, 0.5, "Rollout has no steps to plot", ha='center', va='center')
        return fig

    indices = _select_step_indices(total_steps, num_steps_to_plot, rewards, prioritize_eventful_steps)
    rewards_to_plot = [rewards[i] if i < len(rewards) else None for i in indices]
    actions_to_plot = [actions[i] if i < len(actions) else None for i in indices]
    num_steps_to_plot = len(indices)  # _select_step_indices is the source of truth now

    # Determine grid dimensions for plotting
    n_cols = min(5, num_steps_to_plot)
    n_rows = (num_steps_to_plot + n_cols - 1) // n_cols

    # Create figure and GridSpec to organize subplots
    fig = plt.figure(figsize=figsize)

    # Calculate row heights: one summary row for reward-vs-step (if any
    # rewards exist), then one grid row (+ optional description row) per
    # row of the grid trace itself.
    show_reward_summary = len(rewards) > 0
    row_heights = [1.2] if show_reward_summary else []
    for _ in range(n_rows):
        row_heights.append(3)  # Grid height
        if include_descriptions:
            row_heights.append(1)  # Description height

    gs = GridSpec(len(row_heights), n_cols, figure=fig, height_ratios=row_heights)
    row_offset = 0

    if show_reward_summary:
        ax_reward = fig.add_subplot(gs[0, :])
        ax_reward.plot(range(len(rewards)), rewards, marker='o', markersize=3, color='tab:blue')
        ax_reward.axhline(0, color='grey', linewidth=0.5)
        for idx in indices:
            ax_reward.axvline(idx, color='tab:orange', linestyle=':', linewidth=1, alpha=0.6)
        ax_reward.set_xlabel('step')
        ax_reward.set_ylabel('reward')
        ax_reward.set_title('Reward per step (dotted lines mark the steps shown below)', fontsize=9)
        row_offset = 1

    # Plot each grid state
    for i in range(num_steps_to_plot):
        row, col = divmod(i, n_cols)
        row_idx = row_offset + row * (1 + int(include_descriptions))

        # Plot the grid
        ax_grid = fig.add_subplot(gs[row_idx, col])
        step_idx = indices[i]
        grid = grids[step_idx]
        ax_grid.imshow(grid, cmap=ARC_CMAP_HIGHLIGHT, norm=ARC_NORM_HIGHLIGHT)
        if highlight_changes and step_idx > 0:
            _highlight_changed_cells(ax_grid, grid, grids[step_idx - 1])

        reward_i = rewards_to_plot[i]
        title = f'Step {step_idx}, Reward: {reward_i if reward_i is not None else 0:.2f}'
        match_pct = _match_pct(grid, target_grid)
        if match_pct is not None:
            title += f', match: {match_pct:.0%}'
        ax_grid.set_title(title, fontsize=9)
        ax_grid.set_xticks([])
        ax_grid.set_yticks([])

        # Add textual description if enabled
        if include_descriptions:
            desc_row = row_idx + 1
            ax_desc = fig.add_subplot(gs[desc_row, col])

            # Get step info
            observation = states[step_idx] if step_idx < len(states) else None
            action = actions_to_plot[i] if i < len(actions_to_plot) else None
            reward = rewards_to_plot[i] if i < len(rewards_to_plot) else None

            # Get info for this step
            raw_info = infos[step_idx] if step_idx < len(infos) else {}
            step_info = {k:v for k, v in raw_info.items() if k!='TimeLimit.truncated'}
            if not include_info:
                step_info = None
            # Create description text
            description = get_step_description(step_idx, observation, action,
                                             reward if reward is not None else 0,
                                             action_mapping, step_info)

            # Remove axis ticks and labels
            ax_desc.set_xticks([])
            ax_desc.set_yticks([])
            ax_desc.set_frame_on(False)

            # Add description text
            ax_desc.text(0.5, 1.9, description,
                       ha='center', va='top',
                       fontsize=6, wrap=True)

    # Add a main title with rollout information
    suptitle = f'Rollout Grid Trace (Total Reward: {sum(rewards):.2f}, Length: {len(actions)})'
    final_match = _match_pct(grids[-1], target_grid) if grids else None
    if final_match is not None:
        suptitle += f', Final match to target: {final_match:.0%}'
    plt.suptitle(suptitle, fontsize=16)

    plt.tight_layout()
    plt.subplots_adjust(top=0.92)

    return fig


def collapsed_steps(trace):
    """An episode's steps with each run of repeats folded into one.

    A repeat is the same action again leaving the grid as it was - which is
    how an untrained or collapsed policy spends most of a 25-step horizon,
    and 24 identical panels say it less clearly than one marked x24. A
    repeat that changes the grid is a step of its own and stays.

    Yields (first, last, label, grid, reward), step numbers from 1, reward
    summed over the run.
    """
    runs = []
    previous = trace.get("start") if trace else None
    for number, (label, grid, reward) in enumerate(trace.get("steps", []) if trace else [],
                                                   start=1):
        unchanged = previous is not None and np.array_equal(grid, previous)
        if runs and unchanged and runs[-1][2] == label:
            first, _last, _label, _grid, total = runs[-1]
            runs[-1] = (first, number, label, grid, total + reward)
        else:
            runs.append((number, number, label, grid, reward))
        previous = grid
    return runs


def _step_span(first, last):
    return f"{first}" if first == last else f"{first}-{last} (x{last - first + 1})"


def describe_trace(trace) -> str:
    """An evaluated episode as lines: where it ended and what it did, one
    step a line in the words step_label gives them, repeats folded as
    collapsed_steps folds them."""
    if not trace:
        return "no episode recorded"
    head = (f"{trace.get('subtask') or 'episode'}: closed {trace['accuracy']:+.3f} "
            f"of the distance in {len(trace['steps'])} steps")
    lines = [f"  {_step_span(first, last):>11}. {label}  (reward {reward:+.3f})"
             for first, last, label, _grid, reward in collapsed_steps(trace)]
    return "\n".join([head] + lines)


def plot_evaluation(trace, title=None, max_columns=6, cell_inches=2.2):
    """An evaluated episode as a picture: what it started from, what it had
    to reach and where it ended, then every step with what it did.

    The accuracy a run prints is a fraction of a distance and says nothing
    about what the policy did to get it - a submit on step one and a
    twenty-step detour that ends in the same place score alike. Each step
    here is the grid after it, titled with the action as step_label reads
    it - colour and cells for a coordinate action, colour, size and extent
    for an object - with the cells it changed outlined in red, and the
    share of the grid that matches the target.

    Repeats are folded into one panel (see collapsed_steps), so a policy
    that spends the horizon on one action draws as one panel marked with
    how many times.

    `trace` is what evaluate_ARC_policy fills when handed one. Returns the
    figure; showing or saving it is the caller's business.
    """
    steps = collapsed_steps(trace)
    columns = max(3, min(max_columns, max(len(steps), 1)))
    step_rows = (len(steps) + columns - 1) // columns
    # Constrained rather than tight_layout: it makes room for three-line
    # panel titles and for the suptitle, where tight_layout let the titles
    # of one row run into the panels of the row above.
    fig = plt.figure(figsize=(columns * cell_inches, (1 + step_rows) * cell_inches * 1.3),
                     layout="constrained")
    gs = GridSpec(1 + step_rows, columns, figure=fig)
    target = trace.get("target") if trace else None

    start = crop_pad(grid_formatting(trace["start"])) if trace else None
    final = crop_pad(grid_formatting(steps[-1][3])) if steps else start
    target_grid = crop_pad(grid_formatting(target)) if target is not None else None
    for column, (grid, name) in enumerate([(start, "start"), (target_grid, "target"),
                                           (final, "result")]):
        ax = fig.add_subplot(gs[0, column])
        if grid is not None:
            ax.imshow(grid, cmap=ARC_CMAP_HIGHLIGHT, norm=ARC_NORM_HIGHLIGHT)
        match = _match_pct(grid, target) if (grid is not None and name != "target") else None
        ax.set_title(name + (f" - {match:.0%} match" if match is not None else ""), fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    previous = start
    for index, (first, last, label, grid, reward) in enumerate(steps):
        row, column = divmod(index, columns)
        ax = fig.add_subplot(gs[1 + row, column])
        grid = crop_pad(grid_formatting(grid))
        ax.imshow(grid, cmap=ARC_CMAP_HIGHLIGHT, norm=ARC_NORM_HIGHLIGHT)
        _highlight_changed_cells(ax, grid, previous)
        match = _match_pct(grid, target)
        # Wrapped by hand: matplotlib's own wrap=True measures against the
        # figure rather than the panel. An object label runs to eighty
        # characters.
        heading = textwrap.fill(f"{_step_span(first, last)}. {label}",
                                width=int(cell_inches * 14))
        if match is not None:
            heading += f"\n{match:.0%} match, reward {reward:+.3f}"
        ax.set_title(heading, fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
        previous = grid

    if trace:
        headline = title or trace.get("subtask") or "evaluation"
        fig.suptitle(f"{headline}: closed {trace['accuracy']:+.3f} of the distance "
                     f"in {len(trace['steps'])} steps", fontsize=11)
    return fig


def plot_overview(traces, title=None, cell_inches=1.8, max_lines=8):
    """Several evaluated episodes at a glance, one row each: start, target,
    result, and what the policy did, folded as collapsed_steps folds it.

    The compact counterpart of plot_evaluation, for when there is one
    episode per training example and an evaluation every few thousand
    steps: a filmstrip for every example at every evaluation is dozens of
    figures a run. Runs past `max_lines` are elided in the middle - the
    first actions and the last are the ones that say what the policy
    settled on.

    `traces` is the list evaluate_ARC_policy fills; None entries (an env
    that finished no episode) are skipped. Returns the figure.
    """
    traces = [trace for trace in traces if trace]
    rows = max(len(traces), 1)
    fig = plt.figure(figsize=(cell_inches * 3 + 5.5, rows * cell_inches * 1.1),
                     layout="constrained")
    gs = GridSpec(rows, 4, figure=fig, width_ratios=[1, 1, 1, 5.5 / cell_inches])
    for row, trace in enumerate(traces):
        runs = collapsed_steps(trace)
        target = trace.get("target")
        start = crop_pad(grid_formatting(trace["start"]))
        final = crop_pad(grid_formatting(runs[-1][3])) if runs else start
        target_grid = crop_pad(grid_formatting(target)) if target is not None else None
        for column, (grid, name) in enumerate([(start, "start"), (target_grid, "target"),
                                               (final, "result")]):
            ax = fig.add_subplot(gs[row, column])
            if grid is not None:
                ax.imshow(grid, cmap=ARC_CMAP_HIGHLIGHT, norm=ARC_NORM_HIGHLIGHT)
            match = _match_pct(grid, target) if (grid is not None and name != "target") else None
            heading = name + (f" {match:.0%}" if match is not None else "")
            if column == 0:
                heading = f"{trace.get('subtask') or ''}\n{heading}"
            ax.set_title(heading, fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
        lines = [f"{_step_span(first, last)}. {label}  ({reward:+.2f})"
                 for first, last, label, _grid, reward in runs]
        if len(lines) > max_lines:
            keep = max_lines // 2
            lines = lines[:keep] + [f"... {len(lines) - 2 * keep} more ..."] + lines[-keep:]
        ax = fig.add_subplot(gs[row, 3])
        ax.axis("off")
        ax.text(0, 1, f"closed {trace['accuracy']:+.3f} in {len(trace['steps'])} steps\n"
                # Wrapped, not shortened: the second object of a
                # two-object action is at the end of the line.
                + "\n".join(textwrap.fill(line, 90, subsequent_indent="      ")
                            for line in lines),
                va="top", ha="left", fontsize=7, family="monospace",
                transform=ax.transAxes)
    if title:
        fig.suptitle(title, fontsize=11)
    return fig


#: Backends that draw to a file or to nothing. Anything else - a notebook's
#: inline backend, ipympl, a GUI window - puts a figure where someone sees it.
_FILE_BACKENDS = {"agg", "cairo", "pdf", "pgf", "ps", "svg", "template"}


def _in_notebook() -> bool:
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    return shell is not None and "IPKernelApp" in getattr(shell, "config", {})


def showing_figures() -> bool:
    """Whether a figure drawn now would be seen: in a notebook kernel, or
    under a backend that opens windows. Not under Agg - a test, a script
    on a server, the subprocess rl_job trains in - where drawing costs a
    second a figure and shows nothing."""
    if _in_notebook():
        return True
    return matplotlib.get_backend().lower() not in _FILE_BACKENDS


def display_figure(fig):
    """Put `fig` in front of the reader and let go of it.

    Through IPython's display in a notebook rather than plt.show(): show()
    only draws when the backend is the inline one, and a notebook whose
    backend something switched to Agg shows nothing and warns about it,
    where display() renders the figure whatever the backend is.
    """
    if _in_notebook():
        from IPython.display import display
        display(fig)
    else:
        plt.show()
    plt.close(fig)
