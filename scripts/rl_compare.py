#!/usr/bin/env python3
"""Compare ways of building an agent's observation and features on the same
tasks, the same narrowed vocabulary and the same seeds.

An arm is what changes: which observations the agent gets and any PPO setting
that goes with them. Held-out accuracy - the share of the distance closed on
the test pair, 1.0 when solved - is the score; a single run says little (the
same agent on the same task ranges from -0.4 to 1.0 across seeds), so every
task is run under three seeds and arms are compared over tasks.

    python scripts/rl_compare.py select --peaks agent_searches.jsonl --symbolic sym.jsonl
    python scripts/rl_compare.py narrow --tasks $(python scripts/rl_compare.py select ...) --out configs.json
    python scripts/rl_compare.py train --configs configs.json --arms default gd_ch gd_wide \\
        --steps 250000 --shard 0 --shards 4 --out runs.jsonl
    python scripts/rl_compare.py summary --out runs.jsonl

`select` picks the tasks: see below. `narrow` decides, once per task, what rl_config leaves open (the vocabulary
the search narrows to, the object slots, the observation shape) so that every
arm trains over the same one. `train` runs one shard of the (task, arm, seed)
grid and appends a line per finished run, skipping what is already in the
file, so a run cut short - the machine restarts, a shard is killed - is
resumed by starting it again. `summary` reads the file.

Which tasks. An arm is told apart from another only on a task some agent can
make progress on: where every arm scores zero (a48eeaf7 and dc433765 in the
short series) there is nothing to compare. `select` keeps the tasks the
object search got somewhere on - a peak above zero, from a census
(search_census.py) or a roster search (agent_searches: the best over rosters)
- and drops the ones the symbolic solvers already solve, which the agents are
never asked. Those that the search solves outright stay: they say whether an
arm finds what is findable, and the rest say how far it gets.

Spreading it over machines. The grid is 1071 runs for 51 tasks, seven arms and
three seeds, about 460 s each at 250k steps, and is meant to be shared between
notebooks. `--shard k --shards K` gives a notebook the k-th of K shares of the
grid (by a hash of the run, so each holds every arm); `--workers W` runs W
processes in it, one thread each; `--hours H` stops it starting a run that
would end after H hours, so a notebook with a 12 hour limit ends by itself
with its file written. What the notebooks leave undone - a notebook that died,
a limit that came first - is what `--skip` is for: a later wave is given the
earlier outputs and does what is not in them, split however the new
notebooks are. `--tasks` and `--arms` narrow a wave the same way.

    # on Kaggle, a notebook of the first of three
    !git clone https://github.com/danrd/ARC-AGI && pip install -e "ARC-AGI[rl]"
    !cd ARC-AGI && python scripts/rl_compare.py train \\
        --configs data/experiments/rl_compare_configs.json \\
        --shard 0 --shards 3 --workers 4 --hours 11 --out /kaggle/working/runs_0.jsonl
    # after: the files of the notebooks, in a dataset, for a second wave or the table
    !python ARC-AGI/scripts/rl_compare.py summary --out /kaggle/input/runs/*.jsonl

The narrowed configs are data/experiments/rl_compare_configs.json, made once by
`narrow` and kept: the search that narrows a task's vocabulary is random, and
every arm, seed and notebook has to train over the same one.

Screening more tasks. data/experiments/rl_compare_configs_screen.json holds the
narrowed configs of the tasks the search verifies on the training split
(screen_tasks.txt) and RL has not been run on. RL solves a task all or nothing,
so one seed says whether it is solvable at all, and a second wave of three
seeds confirms the ones that were:

    !python scripts/rl_compare.py train --arms default --seeds 0 \\
        --configs data/experiments/rl_compare_configs_screen.json \\
        --shard 0 --shards 5 --workers 4 --hours 11 --out /kaggle/working/screen_0.jsonl

Longer runs. `--steps 500000` trains each run twice as long; the record has the
`steps` it was trained for, but `read_runs` keys runs by task, arm and seed, so a
wave of another length goes to its own files and is not given the others in
`--skip` or in `summary`.

The arms, and what each was for:

    objonly     the grid and the objects, nothing else added
    objrel      plus the relations between objects: default without the deltas
    default     objects, relations, both deltas: rl_config's default
    g           the grid alone, object actions - the grid encoder on its own
    gd          plus the deltas, each through a DeltaReadout of its own
    gd_ch       the deltas as planes of the grid encoder's convolutions
    gd_wide     the same, with the two convolutions 32 wide instead of 8 and 16

The second series, how the objects are processed (OBJECT_ARMS), each one change
from `default` and run only on the tasks where the object arms respond, with
`default`'s runs of the first series as the reference:

    o_nopos     the object branch without absolute position: a rule is
                mostly translation invariant, and position is a field a policy
                can fit without transferring
    o_noself    without self-attention among the objects
    o_nocross   without the branch's cross-attention
    o_drop3     dropout 0.3 in the object branch instead of 0.1
    o_spatial   the grid map read over each object's box (SpatialBackbone, 32
                channels)
    o_factored  per-slot scoring heads: the slot an action names is scored from
                its own embedding rather than from the pooled vector
    o_pointer64 per-object rows for the pointer heads 64 wide instead of 32

The third series, how the grid and the deltas are read (GRID_ARMS), asks what in
o_spatial does the work. SpatialBackbone puts the colours and each delta as planes
into one stack of convolutions at full resolution, pools it by mean and max, and
lets each object read it over its box:

    s_grid      the grid and the deltas, no objects, with the map: is the map enough
    s_nodelta   objects and relations with the map and no deltas: do the deltas
                matter once the map has the colours
    s_ch        default with the deltas as planes of the pooled grid encoder
                instead of the readouts: the channels beside objects, without
                the map
    s_chmap     the deltas only as planes - of the pooled grid encoder and of the
                map - with no readout of their own: o_spatial without the
                readouts, the channels read at full resolution and nothing else

The fourth series, around o_spatial (MAP_ARMS), each one change from it:

    m_norel     without the relations between objects: are they needed beside the map
    m_w16       the map 16 channels wide instead of 32
    m_w64       the map 64 channels wide
    m_nopos     without absolute position in the object branch: the map now says where
    m_ptr64     per-object rows for the pointer heads 64 wide

The fifth series, how the map is read (READ_ARMS), each one change from o_spatial
(`spatial_arch`, rl.features.SPATIAL_ARCH). m_w16 .. m_ptr64 moved sizes and left
the map's use as it was; these move the use:

    r_deep      five convolutions instead of three: a wider view of the neighbourhood
    r_shallow   two convolutions: less of it
    r_peak      the objects read the max over their box beside the mean
    r_noctx     the pooled map is not given to the context: only the objects read it
    r_nobox     the objects do not read it: only the context (and the coordinate rows)

and three that change what an object reads the map over - not the size or depth of the map, which the
others and the m_ series moved, but the way it is read:

    r_cells     the mean over the object's own cells (the cells of its colours in its box) instead of its box
    r_ring      that, and the mean over the ring of cells around it: what it lies next to
    r_attn      attention: the object's numbers make a query, and it reads a weighted mean of the whole grid

and five that change how the map itself is built (SpatialBackbone):

    r_dilated   dilations 1, 2, 4 in the three layers: 15 cells across instead of 7, with the same layers
    r_pyramid   two coarser paths (by 2 and by 4), convolved, upsampled and added: a far cell is heard by a short way
    r_resid     each layer's input added to its output from the second on
    r_norm      each cell's channels normalised, one cell at a time (padding stays out of it)
    r_resnorm   both

The sixth series, how the relations between objects are read (RELATION_ARMS), each one change from o_spatial
(`relation_arch` is RelationMessages' arguments, `relation_mode` how relations enter). `m_norel` is the series'
other end, o_spatial without relations:

    e_end       the message depends on both objects as well as the relation (endpoints), their rows raw
    e_endnorm   the same, the rows projected to 32 and normalised first so that they do not drown the relation
    e_sum       an object sums what its partners sent, so that it can tell two partners from five
    e_max       it takes the max: "is any partner like this"
    e_rounds2   two rounds of messages: partners' partners, what a rule spanning three objects needs
    e_wide      the message 64 wide instead of 32
    e_full      endpoints (normalised), max and two rounds together
    e_bias      the relations as a bias on the objects' self-attention instead of messages
    e_flat      the Flatten-and-two-Linears branch relations first shipped as
    e_attn      an object weighs what its partners sent by a learned attention (graph attention) instead of a mean

The seventh series, the relation between the objects an action names (PAIR_ARMS), under factored heads, where the
second object is chosen knowing the first. `f_base` is o_spatial with factored heads, the control; the others each
one change from it:

    f_pair      the relation between the first object and each candidate is a term in that candidate's logit
                (rl.features.PairScores), starting at zero
    f_pairattn  that, and the messages aggregated by attention

The eighth series, the coordinate-addressed tasks (COORD_ARMS), against o_spatial run beside it:

    c_nosub     the coordinate heads cannot submit; an episode ends solved or at max_episode_len
    c_half      submit is held back for the first half of the steps and offered after (two phases)
    c_cell      c_half, with each corner of a stroke chosen as one cell from the map at that cell, the second knowing
                the first
    c_colour    c_cell choosing the stroke's shape, its corners, then its colour - scored from whether it is a corner's
                colour and its share of the stroke's box and of the grid, never from a weight of its own
    c_feat      c_cell with each cell read from its features (symbolic.cell_features: neighbours, the nearest colour
                along each direction, its object and blob, its mirror images) in place of its row and column, which
                the policy memorised; on those features a tree carries 7 of the 23 tasks to the test (feature_probe)
    c_core      c_feat with the plainest 25 of the 103 features (symbolic.cell_features.CORE) - on which a tree alone
                solves 6 tests, more than on all 103

The ninth series, when to submit (HONEST_ARMS), judged by held_out_honest against o_spatial's:

    h_nostop    a training episode does not end on the answer; only the policy's submit or max_episode_len ends it

The tenth series, the vocabulary's colours (VOCAB_ARMS): every arm trains over every colour the task shows (its
examples' inputs and outputs and its test input, search_hints.with_task_colours); against f_base:

    v_narrow    f_base over the colours the search kept only - every run before 2026-10-19

It won (nostop_a, nostop_b) and is the default since 2026-10-18 (stop_on_solve in rl_configs), so o_spatial now trains
the same way; h_nostop stays the name of the runs that measured it. `held_out` is the policy's own grid since then, as
held_out_honest was; `held_out_oracle` is the episode stopped on the answer, what held_out was before, and
`stop_on_solve` says how the run trained.

`gd_wide` used to run as gd_ch: its widths were a PPO setting nothing read,
so its runs were a second sample of gd_ch. The width is now the encoder
factory it has to be, and a test holds it to that.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import copy
import io
import json
import multiprocessing
import pickle
import sys
import time
import zlib
from functools import partial
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from data.datasets.splits import DATASETS, load_split  # noqa: E402 - after the path is set

DATA = REPO_ROOT / "data" / "datasets" / "ARC"
_DEFAULT_DATA = DATA
DELTAS = ["delta_input", "delta_target"]
DEFAULT_ELEMENTS = ["objects_emb", "relations_emb", *DELTAS]
#: Steps of one run: the full length, not the shortened series' 100k.
STEPS = 250_000
#: What a worker assumes a run takes before it has finished one (seconds).
FIRST_RUN_SECONDS = 900

#: The fifteen training tasks the observation experiments have run on: one
#: to a few objects, shape-preserving, from the object agents' rosters.
DEFAULT_TASKS = ("05f2a901", "25ff71a9", "25d487eb", "68b16354", "d4a91cb9", "63613498", "a2fd1cf0",
                 "a5313dff", "dc433765", "4093f84a", "6cdd2623", "91714a58", "a48eeaf7", "d2abd087",
                 "d687bc17")
#: Three that respond differently: one or two steps, a few objects, several
#: objects and several steps. What the shortened series ran on.
SHORT_TASKS = ("05f2a901", "dc433765", "a48eeaf7")

#: arm -> (observation elements, PPO settings). The settings are values, or a
#: function of nothing that builds one where it must be built afresh.
ARMS = {
    "objonly": (["objects_emb"], {}),
    "objrel": (["objects_emb", "relations_emb"], {}),
    "default": (DEFAULT_ELEMENTS, {}),
    "g": ([], {}),
    "gd": (DELTAS, {}),
    "gd_ch": (DELTAS, {"delta_in_grid": True}),
    "gd_wide": (DELTAS, {"delta_in_grid": True, "extr_arch": "wide"}),
    # The second series: how the objects are processed, each arm one change
    # from `default` (same observation). The settings are PPO config keys.
    "o_nopos": (DEFAULT_ELEMENTS, {"object_arch": {"use_position": False}}),
    "o_noself": (DEFAULT_ELEMENTS, {"object_arch": {"self_attention": False}}),
    "o_nocross": (DEFAULT_ELEMENTS, {"object_arch": {"cross_attention": False}}),
    "o_drop3": (DEFAULT_ELEMENTS, {"object_arch": {"dropout": 0.3}}),
    "o_spatial": (DEFAULT_ELEMENTS, {"spatial_channels": 32}),
    "o_factored": (DEFAULT_ELEMENTS, {"object_heads": "factored"}),
    "o_pointer64": (DEFAULT_ELEMENTS, {"pointer_dim": 64}),
    # The third series, how the grid and the deltas are read: what in o_spatial
    # does the work - the deltas in the full-resolution map, the objects reading
    # the map over their boxes, or the map by itself - and whether the deltas as
    # planes of the pooled grid encoder do anything beside objects.
    "s_grid": (DELTAS, {"spatial_channels": 32}),
    "s_nodelta": (["objects_emb", "relations_emb"], {"spatial_channels": 32}),
    "s_ch": (DEFAULT_ELEMENTS, {"delta_in_grid": True}),
    "s_chmap": (DEFAULT_ELEMENTS, {"delta_in_grid": True, "spatial_channels": 32}),
    # The fourth series, around o_spatial (default with the map, 32 channels):
    # each arm one change from it.
    "m_norel": (["objects_emb", *DELTAS], {"spatial_channels": 32}),
    "m_w16": (DEFAULT_ELEMENTS, {"spatial_channels": 16}),
    "m_w64": (DEFAULT_ELEMENTS, {"spatial_channels": 64}),
    "m_nopos": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "object_arch": {"use_position": False}}),
    "m_ptr64": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "pointer_dim": 64}),
    # The fifth series, how the map is read: each arm one change to
    # `spatial_arch` from o_spatial.
    "r_deep": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "spatial_arch": {"layers": 5}}),
    "r_shallow": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "spatial_arch": {"layers": 2}}),
    "r_peak": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "spatial_arch": {"box_peak": True}}),
    "r_noctx": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "spatial_arch": {"context": False}}),
    "r_nobox": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "spatial_arch": {"boxes": False}}),
    "r_cells": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "spatial_arch": {"read": "cells"}}),
    "r_ring": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "spatial_arch": {"read": "ring"}}),
    "r_attn": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "spatial_arch": {"read": "attn"}}),
    "r_dilated": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "spatial_arch": {"dilations": [1, 2, 4]}}),
    "r_pyramid": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "spatial_arch": {"scales": 2}}),
    "r_resid": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "spatial_arch": {"residual": True}}),
    "r_norm": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "spatial_arch": {"norm": "cell"}}),
    "r_resnorm": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "spatial_arch": {"residual": True, "norm": "cell"}}),
    # The sixth series, how the relations are read: each arm one change from
    # o_spatial, in `relation_arch` (rl.features.RelationMessages) or `relation_mode`.
    "e_end": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "relation_arch": {"endpoints": True}}),
    "e_endnorm": (DEFAULT_ELEMENTS, {"spatial_channels": 32,
                                     "relation_arch": {"endpoints": True, "endpoint_dim": 32}}),
    "e_sum": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "relation_arch": {"aggregation": "sum"}}),
    "e_max": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "relation_arch": {"aggregation": "max"}}),
    "e_rounds2": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "relation_arch": {"rounds": 2}}),
    "e_wide": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "relation_arch": {"hidden": 64}}),
    "e_full": (DEFAULT_ELEMENTS, {"spatial_channels": 32,
                                  "relation_arch": {"endpoints": True, "endpoint_dim": 32, "aggregation": "max",
                                                    "rounds": 2}}),
    "e_bias": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "relation_mode": "bias"}),
    "e_flat": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "relation_mode": "flat"}),
    "e_attn": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "relation_arch": {"aggregation": "attn"}}),
    # The seventh series, the relation between the objects an action names, under factored heads: `f_base` is
    # o_spatial with them, and each other arm one change from it.
    "f_base": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "object_heads": "factored"}),
    "f_pair": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "object_heads": "factored", "relation_pointer": True}),
    "f_pairattn": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "object_heads": "factored", "relation_pointer": True,
                                      "relation_arch": {"aggregation": "attn"}}),
    # The eighth series, the coordinate tasks: o_spatial with the coordinate heads unable to submit, so an episode
    # ends solved or at max_episode_len (coordinate_submit_from in rl_configs, 1 = never).
    "c_nosub": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "coordinate_submit_from": 1.0}),
    # Two phases: no submit for the first half of the steps, so the policy learns to paint before giving up is on
    # offer; submit after, paid only on a solved grid since no episode ends on the answer by itself.
    "c_half": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "coordinate_submit_from": 0.5}),
    # c_half with each corner chosen as a cell from the map at that cell, instead of a row and then a column:
    # one change from c_half, because without the two phases a coordinate policy gives up on the first step
    # (coord_b: 163 of 216 training episodes one step long).
    "c_cell": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "coordinate_submit_from": 0.5, "coordinate_heads": "cells"}),
    # c_cell choosing the stroke's shape, then its corners, then its colour from what the grid shows of each colour.
    "c_colour": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "coordinate_submit_from": 0.5,
                                    "coordinate_heads": "cell_colours"}),
    # c_cell reading each cell from its features in place of its position (rl.features.CoordinateRows).
    "c_feat": ([*DEFAULT_ELEMENTS, "cell_features"], {"spatial_channels": 32, "coordinate_submit_from": 0.5,
                                                      "coordinate_heads": "cells"}),
    # c_feat over the core features only (symbolic.cell_features.CORE).
    "c_core": ([*DEFAULT_ELEMENTS, "cell_features_core"], {"spatial_channels": 32, "coordinate_submit_from": 0.5,
                                                           "coordinate_heads": "cells"}),
    # The ninth series, when to submit: o_spatial trained with episodes that do not end by themselves on the
    # answer (stop_on_solve in rl_configs, an environment setting and not a PPO one - see ENV_SETTINGS).
    "h_nostop": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "stop_on_solve": False}),
    # The tenth series, the vocabulary's colours: f_base trained over only the colours the search kept, which is
    # what every run before 2026-10-19 had - the control for the full vocabulary every other arm now gets.
    "v_narrow": (DEFAULT_ELEMENTS, {"spatial_channels": 32, "object_heads": "factored", "task_colours": False}),
}
#: Arm settings that belong to the environment's config and not to PPO's.
ENV_SETTINGS = ("stop_on_solve",)
#: The arms of the first series, what `train` runs unless told which.
OBSERVATION_ARMS = ("objonly", "objrel", "default", "g", "gd", "gd_ch", "gd_wide")
#: The second series, run against `default`'s runs already made.
OBJECT_ARMS = tuple(arm for arm in ARMS if arm.startswith("o_"))
#: The third series, against `default`'s and `o_spatial`'s runs.
GRID_ARMS = tuple(arm for arm in ARMS if arm.startswith("s_"))
#: The fourth series, against `o_spatial`.
MAP_ARMS = tuple(arm for arm in ARMS if arm.startswith("m_"))
#: The fifth series, against `o_spatial`.
READ_ARMS = tuple(arm for arm in ARMS if arm.startswith("r_"))
#: The sixth series, against `o_spatial` (and `m_norel`, the same without relations).
RELATION_ARMS = tuple(arm for arm in ARMS if arm.startswith("e_"))
#: The seventh series, against `f_base`.
PAIR_ARMS = tuple(arm for arm in ARMS if arm.startswith("f_"))
#: The eighth series, on the coordinate tasks, against `o_spatial` run beside it.
COORD_ARMS = tuple(arm for arm in ARMS if arm.startswith("c_"))
#: The ninth series, against `o_spatial`'s held_out_honest (honest_a, the same seeds).
HONEST_ARMS = tuple(arm for arm in ARMS if arm.startswith("h_"))
#: The tenth series, against `f_base`.
VOCAB_ARMS = tuple(arm for arm in ARMS if arm.startswith("v_"))


def arm_settings(arm):
    """The PPO settings of an arm, with the named encoder built."""
    elements, settings = ARMS[arm]
    settings = copy.deepcopy(settings)
    if settings.get("extr_arch") == "wide":
        from data.configs.rl_configs import lin
        settings["extr_arch"] = partial(lin, widths=(32, 32))
    return list(elements), settings


# ---------------------------------------------------------------------------
# tasks and their narrowed configs
# ---------------------------------------------------------------------------

def load_task(task_id, split="training", dataset="ARC"):
    """An ARCTask with its agent label read from idx2agent.pkl."""
    from rl.arc_task import ARCSubtask, ARCTask

    if dataset == "ARC" and DATA != _DEFAULT_DATA:
        with open(DATA / f"{split}_challenges.json") as handle:
            challenges = json.load(handle)
        with open(DATA / f"{split}_solutions.json") as handle:
            solutions = json.load(handle)
    else:
        challenges, solutions = load_split(split, dataset)
    challenge = challenges[task_id]
    task = ARCTask(label=task_id,
                   subtasks=[ARCSubtask(f"{task_id}_{i}", np.array(p["input"]), np.array(p["output"]))
                             for i, p in enumerate(challenge["train"])],
                   test_inp=np.array(challenge["test"][0]["input"]), test_out=np.array(solutions[task_id][0]))
    if dataset == "ARC" and split == "training":
        with open(DATA / "idx2agent.pkl", "rb") as handle:
            labels = pickle.load(handle)
        task.agent = labels.get(list(challenges).index(task_id))
    return task


def narrow(tasks, out, split="training", dataset="ARC"):
    """Write each task's narrowed rl_config to `out` (marked with its `split` when that is not the training one, and
    its `dataset` when that is not ARC, which is where one_run finds the task), one task at a time: a
    task already in the file is kept and not searched again, so a run cut
    short resumes. The search is random, which is why the result is kept and
    every arm, seed and machine trains over this one."""
    from data.configs.rl_configs import rl_config
    from rl.rl_job import narrowed_for_task

    configs = {}
    if Path(out).exists():
        with open(out) as handle:
            configs = json.load(handle)
    for task_id in tasks:
        if task_id in configs:
            continue
        task = load_task(task_id, split) if dataset == "ARC" else load_task(task_id, split, dataset)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            config = narrowed_for_task(task, rl_config)
        config["feasible_actions"] = {int(k): v for k, v in config["feasible_actions"].items()}
        if split != "training":
            config["split"] = split
        if dataset != "ARC":
            config["dataset"] = dataset
        configs[task_id] = config
        print(task_id, getattr(task, "agent", None), config["addressing"], len(config["feasible_actions"]),
              "actions", flush=True)
        with open(out, "w") as handle:
            json.dump(configs, handle, default=list)
    return configs


def best_peak(record):
    """How far the search got on a task's first pair, from either kind of
    record: a census line has `peak`, a roster search the best over `agents`."""
    if "peak" in record:
        return float(record["peak"])
    return max((float(found["peak"]) for found in record.get("agents", {}).values()), default=0.0)


def select_tasks(records, excluded=()):
    """The tasks of `records` whose search peak is above zero and that are not
    in `excluded`, sorted. A census record that was skipped (the grids change
    size) has no peak, reads as zero, and is not a candidate."""
    return sorted(record["task"] for record in records
                  if best_peak(record) > 0 and record["task"] not in set(excluded))


def read_lines(path):
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


# ---------------------------------------------------------------------------
# the runs
# ---------------------------------------------------------------------------

def run_grid(configs, arms, seeds=(0, 1, 2)):
    """Every (task, arm, seed), tasks first: a partial file covers every arm
    on the tasks it reached."""
    return [(task_id, arm, seed) for task_id in sorted(configs) for seed in seeds for arm in arms]


def share(grid, index, total):
    """The runs of `grid` that worker `index` of `total` does.

    The runs are put in the order of a hash of each and dealt out like cards,
    so the shares differ in size by at most one run however few runs there are
    - the leftover of a wave can be a few dozen - and every share is a mixture
    of arms: dealt in the grid's own order, a stride that divides by the number
    of arms would give a worker one arm and lose that arm whole if its
    notebook died. The hash is crc32, not hash(), the same on every machine;
    a worker's runs are returned in the grid's tasks-first order, so a partial
    file covers every arm on the tasks it reached."""
    ranked = sorted(grid, key=lambda run: (zlib.crc32("|".join(map(str, run)).encode()), run))
    mine = set(ranked[index::total])
    return [run for run in grid if run in mine]


def read_runs(path):
    """The runs already in `path`, by (task, arm, seed); a torn line, or a line that is not a run, is ignored."""
    runs = {}
    if not Path(path).exists():
        return runs
    with open(path) as handle:
        for line in handle:
            try:
                run = json.loads(line)
                runs[(run["task"], run["arm"], run["seed"])] = run
            except (ValueError, KeyError, TypeError):
                continue                        # a torn line, or a line of another kind of file in the same folder
    return runs


def one_run(config, arm, seed, steps, task_id):
    """Train one agent and return the record of the run."""
    from data.configs.rl_configs import load_PPO_config
    from rl.search_hints import task_colours, with_task_colours
    from rl.training import train_on_task

    elements, settings = arm_settings(arm)
    config = dict(config)
    split, dataset = config.pop("split", "training"), config.pop("dataset", "ARC")
    task = load_task(task_id, split) if dataset == "ARC" else load_task(task_id, split, dataset)
    config = dict(config, seed=seed, total_steps=steps, log_path=f"/tmp/rl_compare/{task_id}_{arm}_{seed}/")
    # The stored configs hold what the search kept, in the colours the examples' answers were reached in; the
    # vocabulary trained with has every colour the task shows (narrowed_for_task does the same).
    config["feasible_actions"] = {int(k): v for k, v in config["feasible_actions"].items()}
    if settings.pop("task_colours", True):
        config["feasible_actions"] = with_task_colours(config["feasible_actions"], task_colours(task))
    for key in ("observation_grid_shape", "coordinate_shape"):
        if config.get(key) is not None:
            config[key] = tuple(config[key])
    config["observation_space_elements"] = elements
    config.update({key: settings.pop(key) for key in ENV_SETTINGS if key in settings})
    ppo = load_PPO_config()
    ppo["verbose"] = 0
    ppo["object_heads"] = "flat"
    ppo["direction_keys"] = "both"
    ppo["spatial_channels"] = 0
    ppo.update(settings)
    started = time.time()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        accuracies, lengths, _agent, metrics = train_on_task(task, config, ppo, show_plots=False)
    return {"task": task_id, "arm": arm, "seed": seed, "held_out": round(float(metrics["test_acc"]), 4),
            "held_out_honest": round(float(metrics["test_acc_honest"]), 4),
            "held_out_oracle": round(float(metrics.get("test_acc_oracle", metrics["test_acc"])), 4),
            "stop_on_solve": bool(config.get("stop_on_solve", False)),
            "actions": len(config["feasible_actions"]),
            "train": [round(float(a), 4) for a in accuracies.values()],
            "steps_to_solve": [round(float(v), 2) for v in lengths.values()],
            "steps": steps, "seconds": round(time.time() - started, 1)}


def _work(configs, arms, steps, index, total, out, seeds, deadline, skip=()):
    """One worker's share of the grid, appending each run as it ends. Stops
    before a run that would not be done by `deadline` (a time, or None): the
    longest run this worker has seen, or FIRST_RUN_SECONDS before it has seen
    one, is what it assumes a run takes."""
    import torch

    torch.set_num_threads(1)   # one thread a worker: several workers share the cores
    skipped = {}
    for path in skip:
        skipped.update(read_runs(path))
    # The shares are cut from what the skip files leave, so that every
    # notebook of a wave, given the same files, cuts the same; what this
    # worker has already written is taken out after, or a restart would move
    # the cuts and hand it other workers' runs.
    grid = [run for run in run_grid(configs, arms, seeds) if run not in skipped]
    done = read_runs(out)
    longest = None
    with open(out, "a", buffering=1) as handle:
        for task_id, arm, seed in share(grid, index, total):
            if (task_id, arm, seed) in done:
                continue
            if deadline is not None and time.time() + (longest or FIRST_RUN_SECONDS) > deadline:
                print(f"worker {index}: out of time, stopping before {task_id} {arm} {seed}", flush=True)
                return
            record = one_run(configs[task_id], arm, seed, steps, task_id)
            longest = max(longest or 0, record["seconds"])
            handle.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)


def train(configs, arms, steps, shard, shards, out, seeds=(0, 1, 2), workers=1, hours=None, skip=()):
    """This shard's share of the grid - shard `shard` of `shards`, one per
    machine or notebook - run by `workers` processes that split it between
    them and append to `out`; `hours` is how long to keep starting runs.
    Runs in the `skip` files count as done: the outputs of earlier notebooks,
    so a later wave picks up what is left however the first was split."""
    deadline = None if hours is None else time.time() + hours * 3600
    total = shards * workers
    if workers == 1:
        return _work(configs, arms, steps, shard, total, out, seeds, deadline, skip)
    context = multiprocessing.get_context("spawn")
    processes = [context.Process(target=_work, args=(configs, arms, steps, shard * workers + w, total, out,
                                                      seeds, deadline, skip)) for w in range(workers)]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    failed = [p.exitcode for p in processes if getattr(p, "exitcode", 0)]
    if failed:
        raise RuntimeError(f"{len(failed)} of {workers} workers died (exit codes {failed}): "
                           f"the runs of this shard are not all done")


# ---------------------------------------------------------------------------
# reading them
# ---------------------------------------------------------------------------

def summarise(runs):
    """{arm: {tasks, mean held-out, solved runs, runs, gate precision}}.

    The gate is "every training pair closed" - what the orchestrator's RL
    step asks before it answers - and its precision is how often such a run
    also closed the held-out pair. A mean over runs treats every run alike;
    the per-task means are what the arms are compared on."""
    by_arm = collections.defaultdict(list)
    for run in runs:
        by_arm[run["arm"]].append(run)
    out = {}
    for arm, rows in by_arm.items():
        per_task = collections.defaultdict(list)
        for run in rows:
            per_task[run["task"]].append(run["held_out"])
        gated = [run for run in rows if run["train"] and all(a == 1.0 for a in run["train"])]
        out[arm] = {"tasks": len(per_task), "runs": len(rows),
                    "mean_over_tasks": round(float(np.mean([np.mean(v) for v in per_task.values()])), 3),
                    "solved_runs": sum(run["held_out"] == 1.0 for run in rows),
                    "gated": len(gated),
                    "gate_precision": (round(sum(run["held_out"] == 1.0 for run in gated) / len(gated), 3)
                                       if gated else None)}
    return out


def render(summary):
    lines = [f"{'arm':<10}{'tasks':>6}{'runs':>6}{'mean':>8}{'solved':>8}{'gated':>7}{'precision':>11}"]
    for arm, row in sorted(summary.items()):
        precision = "-" if row["gate_precision"] is None else f"{row['gate_precision']:.2f}"
        lines.append(f"{arm:<10}{row['tasks']:>6}{row['runs']:>6}{row['mean_over_tasks']:>8.3f}"
                     f"{row['solved_runs']:>8}{row['gated']:>7}{precision:>11}")
    return "\n".join(lines)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    selecting = sub.add_parser("select", help="print the ids of the tasks worth comparing arms on")
    selecting.add_argument("--peaks", required=True, help="a census or roster-search jsonl")
    selecting.add_argument("--symbolic", help="symbolic_coverage jsonl: its solved training tasks are left out")
    narrowing = sub.add_parser("narrow", help="write each task's narrowed rl_config")
    narrowing.add_argument("--tasks", nargs="*", default=list(DEFAULT_TASKS))
    narrowing.add_argument("--out", default="rl_compare_configs.json")
    narrowing.add_argument("--dataset", default="ARC", choices=tuple(DATASETS))
    narrowing.add_argument("--split", default="training", choices=("training", "evaluation"))
    training = sub.add_parser("train", help="run one shard of the (task, arm, seed) grid")
    training.add_argument("--configs", default="rl_compare_configs.json")
    training.add_argument("--arms", nargs="+", default=list(OBSERVATION_ARMS), choices=sorted(ARMS))
    training.add_argument("--tasks", nargs="*", help="only these tasks of the configs file")
    training.add_argument("--steps", type=int, default=STEPS)
    training.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                          help="seeds of every task and arm; one is enough to see whether a task is solvable at all")
    training.add_argument("--shard", type=int, default=0, help="this machine's number, of --shards")
    training.add_argument("--shards", type=int, default=1, help="how many machines or notebooks share the grid")
    training.add_argument("--workers", type=int, default=1, help="processes on this machine")
    training.add_argument("--skip", nargs="*", default=[], help="runs files of other notebooks: what is in them is done")
    training.add_argument("--hours", type=float, help="stop starting runs that would end after this long")
    training.add_argument("--out", default="rl_compare_runs.jsonl")
    reading = sub.add_parser("summary", help="summarise runs files (one per notebook)")
    reading.add_argument("--out", nargs="+", default=["rl_compare_runs.jsonl"])
    return parser


def main():
    args = build_parser().parse_args()

    if args.command == "select":
        from scripts.symbolic_coverage import solved_ids
        solved = set()
        if args.symbolic:
            for ids in solved_ids(read_lines(args.symbolic), "training").values():
                solved.update(ids)
        records = read_lines(args.peaks)
        chosen = select_tasks(records, solved)
        print(f"{len(records)} tasks searched, {len(solved)} solved symbolically, {len(chosen)} chosen",
              file=sys.stderr)
        print(" ".join(chosen))
    elif args.command == "narrow":
        narrow(args.tasks, args.out, args.split, args.dataset)
    elif args.command == "train":
        with open(args.configs) as handle:
            configs = json.load(handle)
        if args.tasks:
            configs = {task: configs[task] for task in args.tasks}
        train(configs, args.arms, args.steps, args.shard, args.shards, args.out,
              seeds=tuple(args.seeds), workers=args.workers, hours=args.hours, skip=args.skip)
    else:
        runs = {}
        for path in args.out:
            runs.update(read_runs(path))
        print(render(summarise(runs.values())))


if __name__ == "__main__":
    main()
