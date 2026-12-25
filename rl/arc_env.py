"""ARCGridWorld: one training pair as a Gymnasium environment - the grid, the actions on it, the observation, the reward."""
from copy import copy, deepcopy

import gymnasium
import numpy as np
from gymnasium import spaces

from rl.arc_world import World
from rl.utils import repad
from symbolic import cell_features
from symbolic.objects_analysis import OBJECT_DIM
from symbolic.summaries import RELATION_DIM, GridSummary
from symbolic.utils import pad_grid

#: Embeddings are real-valued, unlike every other part of the observation
#: (grids and the action space are integer). Casting them to the grid's dtype
#: rounds every fraction away - `shape_similarity`, `normalized_distance` and
#: the rest collapse to 0 or 1 - so they carry their own.
EMBEDDING_DTYPE = np.float32

#: How many objects an observation has room for. Object-derived parts of the
#: observation are padded to this, and the action space is sized by it, so
#: both are the same shape for every task - which is what lets one agent see
#: rollouts from several subtasks instead of being trained on one at a time.
#: Without it the shapes follow each task's object count and a vec env over
#: two subtasks cannot even be built.
#:
#: 16 covers 97.2% of grids in ARC-AGI-2's training set (median 2 objects,
#: p90 8, p99 23, max 73 at representation level 1). Past that the cost grows
#: quadratically - the relation block is MAX_OBJECTS x (MAX_OBJECTS-1) x
#: RELATION_DIM - for a thinning tail: 24 buys 99.1% at 2.3x the width. What
#: to do about the grids that overflow is open; today the extra objects are
#: neither shown nor addressable (see visible_object_count).
MAX_OBJECTS = 16

#: A padded row is all zeros, and a real object's embedding never is -
#: checked over 742 objects, and it follows from OBJECT_SCHEMA, whose size
#: and bounding-box fields are positive for any non-empty object. So the
#: padding is distinguishable without a separate mask, which is the
#: convention ARCGNNExtractor already reads (`obj_emb.sum(dim=1) != 0`).

#: `input_pattern` answers two independent questions, and until now one
#: setting decided both of them together:
#:
#:   what the working grid starts as | is the example's input its own
#:                                   | observation key
#:   'start'           the input     | no
#:   'separate'        zeros         | yes
#:   'start_separate'  the input     | yes
#:   False             zeros         | no
#:
#: The third combination had no spelling, which is why the measured
#: advantage of 'separate' over 'start' could not be attributed: it moves
#: the starting state and the observation at the same time.
#:
#: A zeroed start does not currently work, whatever the measurement said.
#: set_subtask builds initial_objects from `subtask.train_inp`, not from the
#: grid the episode starts on, so a zeroed start hands the policy a full
#: object block and an action space addressing objects that are nowhere in
#: its grid - two objects claimed against a grid of no cells, in the probe
#: below. It is a state no repair of the observation reaches: the objects
#: would have to come from the starting grid, and then a zeroed start holds
#: none, which the object block and the (transform, object, object) action
#: space have no representation for. It belongs to a setup that builds
#: objects up by recolouring cells - one this env does not implement - and
#: is kept only against that.
#:
#: It also moves the ruler. base_int is the intersection at reset, and the
#: accuracy every arm is scored on is a fraction of (target_int - base_int).
#: Over six shape-preserving training tasks that span is 4/32/84/86/24/40
#: from the input and 16/40/112/98/20/496 from zeros - the same task scored
#: against a denominator up to 12x larger. Arms that differ here are not
#: comparable, so 'separate' is not a candidate and not a control.
#:
#: 'start_separate' is the question that remains: the same starting grid as
#: 'start', the same ruler, and the input additionally carried as its own
#: key. Under 'start' the grid drifts 2-16% of its cells over an episode,
#: so the key is close to a duplicate of the grid - which is what makes it
#: worth measuring rather than assuming.
def starts_from_input(input_pattern) -> bool:
    """Does the working grid begin as the example's input?"""
    return input_pattern in ('start', 'start_separate')


def shows_input(input_pattern) -> bool:
    """Does the observation carry the example's input as its own key?"""
    return input_pattern in ('separate', 'start_separate')


class ARCGridWorld(gymnasium.Env):
    def __init__(
                self, max_episode_len=25, right_placement_reward=5.0, action_penalty=1.0, repetitive_actions_penalty=1.0,
                seed=None, font_color=0, padding=False, input_pattern=False,
                milestones_rewards=(1, 2, 3, 4), pad_val=10, reward_approach=1, repr_level=1,
                observation_space_elements = ["objects_emb", "relations_emb"],
                feasible_actions={0:'submit'},
                max_objects=MAX_OBJECTS,
                observation_grid_shape=None,
                action_whitelist=None,
                addressing="objects",
                coordinate_shape=None,
                ):
        #: What the action names, fixed at construction and never per
        #: transform. "objects": (transform, object, object), each object a
        #: connected component at repr_level. "coordinates": (transform, i1,
        #: j1, i2, j2), two cells of the grid named by row and column - the
        #: action space the coordinate vocabulary (fill, line, triangle)
        #: lives in, where there are no objects to name.
        if addressing not in ("objects", "coordinates"):
            raise ValueError(f"unknown addressing: {addressing}")
        if addressing == "coordinates":
            if coordinate_shape is None:
                raise ValueError(
                    "addressing='coordinates' needs coordinate_shape: the "
                    "action space is sized by it, and it has to be the same "
                    "for every subtask one agent trains across")
            if action_whitelist is not None:
                raise ValueError(
                    "action_whitelist lists (transform, object, object) "
                    "triples and has no meaning under coordinate addressing")
        self.addressing = addressing
        #: (rows, cols) the coordinate dimensions of the action space span.
        #: The largest grid any subtask of the task works on, so one action
        #: space fits all of them; a coordinate past the grid in hand names
        #: no cell and is scored like any other action that changes nothing.
        self.coordinate_shape = (tuple(int(v) for v in coordinate_shape)
                                 if coordinate_shape is not None else None)
        self.max_objects = max_objects
        self.step_no = 0
        self.right_placement_reward = right_placement_reward
        self.action_penalty = action_penalty
        self.repetitive_actions_penalty = repetitive_actions_penalty
        self.max_episode_len = max_episode_len
        self.right_placement = 0
        self.wrong_placement = 0
        self.prev_action = None
        self.seed = seed
        self.font_color = font_color
        self.padding = padding
        self.pad_val = pad_val
        self.low_val = self.pad_val if self.pad_val < 0 else 0
        self.max_val = self.pad_val if self.pad_val > 0 else 9
        # Padding that exists only in the observation. `padding` above pads
        # the grid itself, which moves the objects, the intersection and
        # every reward derived from them; this pads nothing but the array
        # handed to stable-baselines3, whose buffers need one shape per key
        # for every env in a vector. The env's grid, objects, max_int and
        # rewards are computed on the real grid throughout, and the true
        # shape rides along in the observation as `grid_shape` so the
        # policy can crop the padding back off before it looks at anything.
        self.obs_grid_shape = tuple(observation_grid_shape) if observation_grid_shape else None
        self.input_pattern = input_pattern
        self.milestones_rewards = milestones_rewards
        self.reward_approach = reward_approach
        #: Whether reaching the answer ends the episode. The env holds the
        #: answer - for a training pair, and for the held-out pair it is
        #: scored on - so a solved grid has always stopped the episode by
        #: itself: the policy never decides to stop, and on a grid whose
        #: answer nobody has it would carry on and could paint over it.
        #: False ends the episode only by submit or at max_episode_len, and
        #: the grid it ends with is the answer - what the honest held-out
        #: score (train_on_task's test_acc_honest) is measured with.
        self.stop_on_solve = True
        self.repr_level = repr_level
        self.observation_space_elements = observation_space_elements
        self.grid_dtype = np.int64
        self.actions_dict = feasible_actions
        self.action_name_to_idx = {name: idx for idx, name in self.actions_dict.items()}
        self.objects = []
        # An explicit list of (transform, object, object) triples the policy
        # may choose from, or None for the full product.
        #
        # Narrowing by transform, which feasible_actions does, cannot express
        # what is actually dead here: a transform is useful on one object and
        # a no-op on another, so the property belongs to the triple. Measured
        # from the reset state, 28% of the distinguishable triples move the
        # grid at all, and the rate varies widely by task - 4.5% on a grid of
        # eight objects, 23-31% on one of three or four. The rest are legal
        # moves that do nothing.
        #
        # An earlier probe read 6.4% and was measuring the get_state bug
        # below: with the objects left where the previous trial had moved
        # them, transforms that would have worked came back as no-ops. The
        # correction went the wrong way from the guess that preceded it -
        # the same probe on 045e512c went from 66 live triples to 340.
        #
        # Rank 3 is kept so that everything reading this space - World.
        # parse_action, rl.mcts's enumeration, the buffer shapes - keeps
        # working unchanged, but that is the shape only, not the structure.
        # A whitelist is Discrete in everything but spelling: [N, 1, 1]
        # gives ARCCustomNetwork one head of N logits and two of one, where
        # the full space gives it three real heads. On 22eb0ac0 that is 5011
        # logits in one categorical against 64 + 10 + 10 = 84 across three -
        # a different optimisation problem, not a narrower one, and the
        # measured cost is large: the live-only whitelist scored -4.5 on the
        # held-out pair there against -0.125 for the full space. On a small
        # task (dc433765: 25 against 14 + 2 + 2) the two are comparable and
        # the whitelist was worth +0.5 on the same measure.
        #
        # What the ablation this was built for found, over six tasks at one
        # seed (scratchpad noop_ablation.py, arms live / touched / solving
        # against random lists of the same size and against the full space):
        #
        # - Narrowing helps on the examples it was built from. At 21 actions
        #   against 6300 on 22eb0ac0, a list of the triples an MCTS rollout
        #   used to solve a subtask scored +0.667 against +0.208 for the
        #   full space; a random list of the same 21 scored +0.333. Three
        #   same-size comparisons were run - 25 and 41 on dc433765, 21 on
        #   22eb0ac0 - and selection beat random in all three, so the gain
        #   is the selection and not the size.
        # - It does not help on the held-out pair. That column stayed at
        #   zero for every search-derived list on every task. A whitelist
        #   addresses objects by slot index, and slot 2 on an unseen grid is
        #   a different object, so the list carries coordinates rather than
        #   a rule.
        # - Four of the six tasks did not move at all under any list, from
        #   14 actions to 6300, selected or random.
        #
        # So narrowing is a cheap way to fit the examples better and not a
        # way to generalise. An action that named its objects by property
        # rather than by slot would be worth narrowing; this one is not.
        #
        # Mixed training also takes most of it back: one agent means one
        # action space, so the whitelist is the union over the subtasks, and
        # the union is much larger than any of them. Per subtask the search
        # narrows 4x to 448x; as a union it is 1.0x on dc433765 (48 triples,
        # the whole space) and 40x on 22eb0ac0.
        #
        # So this is an instrument for measuring what narrowing is worth on
        # small spaces, and evidence against moving the shipped space to
        # Discrete on large ones. Narrowing a large space wants a policy
        # that stays factored - conditional heads, where the object head
        # reads the transform the first head chose.
        self.action_whitelist = ([tuple(int(i) for i in triple)
                                  for triple in action_whitelist]
                                 if action_whitelist is not None else None)
        # Sized by max_objects - or by coordinate_shape - rather than by the
        # subtask, and so identical for every subtask one agent trains on.
        if self.addressing == "coordinates":
            rows, cols = self.coordinate_shape
            self.action_space = spaces.MultiDiscrete([
                len(self.actions_dict),  # Action types
                rows, cols,              # First cell
                rows, cols,              # Second cell
            ])
        else:
            self.action_space = spaces.MultiDiscrete(
                [len(self.action_whitelist), 1, 1] if self.action_whitelist
                else [
                    len(self.actions_dict),  # Action types
                    self.max_objects,        # Object 1 index
                    self.max_objects,        # Object 2 index
                ])
        # Initialize observation space
        self.observation_space = {
            'grid': spaces.Box(low=self.low_val, high=self.max_val, shape=(30, 30), dtype=self.grid_dtype),
        }
        self.observation_space = spaces.Dict(self.observation_space)

    def _add_deltas(self, obs):
        """The delta planes this observation asked for, if any.

        Compared on the real grids and padded afterwards, so the padding is
        never mistaken for a difference: pad_val is outside the colour range
        and differs from whatever the reference holds there, which would
        mark every padded cell as changed.

        Shapes need not agree - a task can have an input larger or smaller
        than its output - so the comparison runs over the overlap and the
        rest reads as different, which is what it is.
        """
        for key, reference in (('delta_input', self.train_inp),
                               ('delta_target', self.train_out)):
            if key not in self.observation_space_elements:
                continue
            grid = np.asarray(self.grid)
            other = np.asarray(reference)
            plane = np.ones(grid.shape, dtype=self.grid_dtype)
            rows = min(grid.shape[0], other.shape[0])
            cols = min(grid.shape[1], other.shape[1])
            plane[:rows, :cols] = (grid[:rows, :cols]
                                   != other[:rows, :cols]).astype(self.grid_dtype)
            obs[key] = self.observed_grid(plane) if self.obs_grid_shape is None \
                else self._padded_delta(plane)

    def _add_cell_features(self, obs):
        """Each cell's features (symbolic.cell_features.encoded) of the example's input, when the observation asked
        for them: its neighbours, the nearest colour along each direction, its object and blob, its mirror images -
        what the coordinate policy reads of a cell in place of where it is. A function of the input alone, so the
        test pair has them like any other, and computed once per input rather than on every step."""
        name = cell_features.feature_key(self.observation_space_elements)
        if name is None:
            return
        shape = self.observation_space[name].shape[:2]
        key = (np.asarray(self.train_inp).tobytes(), np.asarray(self.train_inp).shape, shape, name)
        if getattr(self, "_cell_features_key", None) != key:
            self._cell_features = cell_features.encoded(self.train_inp, shape,
                                                        cell_features.observed_set(name)).astype(np.int16)
            self._cell_features_key = key
        obs[name] = self._cell_features.copy()

    def _padded_delta(self, plane):
        """A delta padded with zeros rather than pad_val.

        observed_grid pads with pad_val so a policy ignoring grid_shape sees
        something that cannot be a colour. A delta is not a colour: its
        alphabet is {0, 1}, pad_val would be the largest value in the plane,
        and a convolution reading it would treat the padding as the
        strongest possible signal of "changed". Zero is the same thing the
        unchanged cells say, which is the safe reading.
        """
        padded = np.zeros(self.obs_grid_shape, dtype=self.grid_dtype)
        rows, cols = plane.shape
        padded[:rows, :cols] = plane
        return padded

    def observed_grid(self, grid):
        """A grid as the observation carries it: padded when a fixed
        observation shape was asked for, untouched otherwise.

        Top-left aligned, not centred, so `grid_shape` alone names the
        valid region - centred padding would need the offsets carried too.
        Padded with pad_val, which is outside the colour range, so a policy
        that ignores grid_shape sees something it cannot mistake for a
        colour rather than something plausible.
        """
        grid = np.asarray(grid).astype(self.grid_dtype)
        if self.obs_grid_shape is None:
            return grid
        rows, cols = grid.shape
        if rows > self.obs_grid_shape[0] or cols > self.obs_grid_shape[1]:
            raise ValueError(
                f"grid is {grid.shape}, larger than the observation shape "
                f"{self.obs_grid_shape} it would have to be padded into")
        padded = np.full(self.obs_grid_shape, self.pad_val, dtype=self.grid_dtype)
        padded[:rows, :cols] = grid
        return padded

    def true_grid_shape(self):
        """The shape the policy should crop an observed grid back to."""
        return np.array(self.grid.shape, dtype=np.int64)

    def real_grid(self, grid):
        """An observed grid with the observation padding taken back off.

        For everything outside the policy that gets handed an observation
        rather than the env's own grid - scoring a terminal observation, for
        one, where feeding the padded array to maximal_intersection compares
        it against a target of another shape.
        """
        grid = np.asarray(grid)
        if self.obs_grid_shape is None:
            return grid
        rows, cols = np.asarray(self.train_out).shape
        return grid[:rows, :cols]

    def step_intersection(self, grid:np.array):
        """Calculates the difference between the maximal intersection at previous step and the current one.
        Parameters
        ----------
        grid : np.array
            Current grid state.
        """
        max_int = self.maximal_intersection(grid)
        done = (max_int==self.target_int)
        right_placement = (max_int-self.max_int)
        self.max_int = max_int
        self.right_placement = right_placement
        return right_placement, done

    @property
    def train_out(self):
        return self._train_out

    @train_out.setter
    def train_out(self, value):
        """Sets the validity mask maximal_intersection reads along with it.

        A property rather than two assignments side by side, because the
        mask is derived from the target and the two are only meaningful
        together - set_subtask is not the only place the target is assigned,
        and one that forgot the mask would leave it describing the previous
        subtask, scoring every grid against the wrong region.
        """
        self._train_out = np.asarray(value)
        self._target_valid = (self._train_out != self.pad_val)

    def maximal_intersection(self, grid:np.array):
        """Cells matching the target, less cells contradicting it, over the
        region both grids call real.

        The same count as before, arrived at with a third of the work. Both
        halves ranged over the same valid region, so their sizes add up to
        it: matches - misses is matches - (valid - matches). That leaves one
        comparison instead of two, and the target's half of the validity
        mask is fixed for the subtask rather than rebuilt per call - which
        matters at the ~117k calls a single MCTS search makes.
        """
        grid = np.asarray(grid)
        valid = (grid != self.pad_val) & self._target_valid
        matches = np.count_nonzero((grid == self.train_out) & valid)
        return 2 * matches - np.count_nonzero(valid)

    def set_subtask(self, subtask):
        """Assigns provided task into the environment. On each .reset, the env
        Queries the .reset method for the task object. This method should drop
        the task state to the initial one.
        Note that the env can only work with non-None task or task generator.
        """
        self.subtask = deepcopy(subtask)
        if self.padding:
            self.subtask = repad(self.subtask, max_shape=self.padding, pad_val=self.pad_val)
            grid_without_padding = copy(self.subtask.train_inp)
            grid_without_padding[grid_without_padding==self.pad_val] = self.font_color
            self.initial_grid_summary = GridSummary(grid=grid_without_padding, shape=self.subtask.train_inp_shape, levels=[self.repr_level])
        else:
            self.initial_grid_summary = GridSummary(grid=self.subtask.train_inp, shape=self.subtask.train_inp_shape, levels=[self.repr_level])
        self.initial_objects = self.initial_grid_summary.repr_levels[self.repr_level].objects
        self.train_inp = self.subtask.train_inp
        self.train_out = self.subtask.train_out
        self.subtask_label = self.subtask.label
        # The action space stays as __init__ built it: sized by max_objects,
        # the same for every subtask. Indices past this subtask's object
        # count address nothing and are handled in step().
        if "objects_emb" in self.observation_space_elements:
            self.initial_objects_emb = self._pad_objects(
                [obj.create_embedding() for obj in self.initial_objects])
        if "relations_emb" in self.observation_space_elements:
            self.initial_relation_emb = self._pad_relations(
                self.initial_grid_summary.get_relation_embeddings_as_numpy(level=self.repr_level))
        self.reset(seed=self.seed)

    def visible_object_count(self) -> int:
        """Objects this env shows and lets actions address. Objects past
        max_objects are still in self.objects - World reads that list, and
        cell2obj maps cells to it - but they have no row in the observation
        and no index in the action space, so nothing can name them.

        Public because the action space is sized by max_objects whatever the
        subtask holds, so anything enumerating actions (rl.mcts) needs to
        know where the real objects stop - the slots past this point are all
        the same no-op, and there are (max_objects/n)^2 of them.

        Object addressing only: under coordinates an action names cells, and
        which of them exist is names_nothing's question.
        """
        return min(len(self.objects) or len(self.initial_objects), self.max_objects)

    def names_nothing(self, action, grid, objects) -> bool:
        """Whether this action's indices address nothing at all.

        The action space is sized for the largest subtask, so an index can
        point past what the one in hand holds: a slot no object occupies, or
        a row or column past the grid's edge. Either way it is an action
        that does nothing, scored like any other ineffective one - not an
        error, and not silently redirected somewhere else, which would teach
        the policy that a wrong index still works.

        One function for step() and simulate_action() both, which used to
        count the visible slots separately and did not always agree.
        """
        if self.addressing == "coordinates":
            rows, cols = np.asarray(grid).shape
            return not (int(action[1]) < rows and int(action[3]) < rows
                        and int(action[2]) < cols and int(action[4]) < cols)
        visible = min(len(objects), self.max_objects)
        return int(action[1]) >= visible or int(action[2]) >= visible

    def apply_slots(self, add, transform, action, grid, objects):
        """The grid after this action, whatever its indices name.

        The one place an action's indices are resolved, so step() and
        simulate_action() cannot come to disagree about what they mean - a
        search that values an action the real env does not is the kind of
        bug that shows up as a bad policy rather than as a crash.
        """
        if self.addressing == "coordinates":
            first = (int(action[1]), int(action[2]))
            second = (int(action[3]), int(action[4]))
            return self.world.apply_coordinate_transform(
                add, transform, first, second, grid)
        return self.world.step(
            add, transform, objects[int(action[1])], objects[int(action[2])],
            grid, objects,
            self.initial_grid_summary.repr_levels[self.repr_level].cell2obj)

    def _pad_objects(self, embeddings) -> np.ndarray:
        """(max_objects, OBJECT_DIM), zero-padded. A real object's embedding
        is never all zeros, so the padding stays distinguishable."""
        padded = np.zeros((self.max_objects, OBJECT_DIM), dtype=EMBEDDING_DTYPE)
        rows = np.asarray(embeddings, dtype=EMBEDDING_DTYPE).reshape(-1, OBJECT_DIM)
        keep = min(len(rows), self.max_objects)
        padded[:keep] = rows[:keep]
        return padded

    def _pad_relations(self, embeddings) -> np.ndarray:
        """(max_objects, (max_objects - 1) * RELATION_DIM), zero-padded.

        Each row holds one object's vectors against the others laid end to
        end, so a row from a grid with fewer objects is shorter than the slot
        it goes into and the remainder stays zero - the same "no relation
        recorded" that an absent pair leaves.
        """
        padded = np.zeros((self.max_objects, (self.max_objects - 1) * RELATION_DIM),
                          dtype=EMBEDDING_DTYPE)
        rows = np.asarray(embeddings, dtype=EMBEDDING_DTYPE)
        if rows.ndim == 2 and rows.size:
            keep_rows = min(rows.shape[0], self.max_objects)
            keep_cols = min(rows.shape[1], padded.shape[1])
            padded[:keep_rows, :keep_cols] = rows[:keep_rows, :keep_cols]
        return padded

    def initialize_observation_space(self, subtask):
        shape_x = self.subtask.train_out_shape[0]
        shape_y = self.subtask.train_out_shape[1]
        shape_x_inp = self.subtask.train_inp_shape[0]
        shape_y_inp = self.subtask.train_inp_shape[1]
        if starts_from_input(self.input_pattern):
            starting_grid = copy(self.subtask.train_inp)
            if shape_x_inp < shape_x or shape_y_inp < shape_y:
                starting_grid = pad_grid(starting_grid, (shape_x, shape_y), self.font_color)
        else:
            # self.grid_dtype, not np.zeros' float64: self.grid is compared
            # against the integer target, handed to GridSummary and written
            # back by World, and only observed_grid ever cast it - so the
            # observation looked right while the env's own grid was float.
            starting_grid = np.zeros(self.subtask.train_out_shape,
                                     dtype=self.grid_dtype)
        if self.padding:
            if shape_x != self.padding[0] or shape_y != self.padding[1]:
                starting_grid = pad_grid(starting_grid, self.padding, self.pad_val)
                assert (starting_grid.shape==self.padding), f"Grids shapes are not {self.padding}, instead: {starting_grid.shape}"
                shape_x, shape_y = self.padding
        self.grid = starting_grid
        self.world = World(objects=self.initial_objects, actions_dict=self.actions_dict, font_color=self.font_color)
        # Update observation space for current grid size
        self.observation_space = {}
        grid_shape = self.obs_grid_shape or (shape_x, shape_y)
        self.observation_space['grid'] = spaces.Box(low=self.low_val, high=self.max_val, shape=grid_shape, dtype=self.grid_dtype)
        if self.obs_grid_shape is not None:
            # The one entry that makes the padding reversible. Bounded by
            # the observation shape because that is the largest grid it can
            # describe.
            self.observation_space['grid_shape'] = spaces.Box(
                low=1, high=max(self.obs_grid_shape), shape=(2,), dtype=np.int64)
        if shows_input(self.input_pattern):
            self.observation_space['input_pattern'] = spaces.Box(low=self.low_val, high=self.max_val,
                shape=self.obs_grid_shape or (shape_x_inp, shape_y_inp), dtype=self.grid_dtype)
        if "target" in self.observation_space_elements:
            self.observation_space['target'] = spaces.Box(low=self.low_val, high=self.max_val,
                shape=self.obs_grid_shape or (shape_x, shape_y), dtype=self.grid_dtype)
        # One plane per cell saying whether the working grid still differs
        # from the example's input, rather than ten planes carrying the
        # input itself.
        #
        # The input and the target are constant for the whole episode, so
        # carrying either as its own grid spends ten one-hot channels on
        # something that never moves - and the extractor pools each grid to
        # its own handful of numbers, so a per-cell comparison between two
        # of them is not expressible however many are supplied. A delta is
        # one channel, it changes on every step because the grid does, and
        # it puts the comparison where a convolution can read it.
        #
        # 'delta_input' is what the agent has changed. It is available at
        # inference - the test pair has an input like any other - so the
        # actor may read it.
        #
        # 'delta_target' is what is still wrong, and that is the answer:
        # an actor reading it would pick the object overlapping the wrong
        # cells and could not run on a test pair at all. It exists for the
        # critic, which is only called during training (see
        # ARCCustomActorCriticPolicy.critic_only_keys), and belongs in
        # critic_only_keys whenever it is switched on.
        for key in ('delta_input', 'delta_target'):
            if key in self.observation_space_elements:
                self.observation_space[key] = spaces.Box(
                    low=0, high=1,
                    shape=self.obs_grid_shape or (shape_x, shape_y),
                    dtype=self.grid_dtype)
        named = cell_features.feature_key(self.observation_space_elements)
        if named is not None:
            # Fixed for the episode and read by the coordinate policy's cells: see _add_cell_features. Sized by the
            # observed grid, the cells past the input's own size zero. int16, not uint8: stable-baselines takes a
            # 0-255 uint8 box of three dimensions for an image, divides it by 255 (every count and colour then
            # floors to 0 in the policy) and may move its last axis first - coord_g trained on zeros and crashed on
            # a transposed batch.
            # 'cell_features' carries the rich set, 'cell_features_<set>' another (symbolic.cell_features).
            self.observation_space[named] = spaces.Box(
                low=0, high=255, shape=(*(self.obs_grid_shape or (shape_x, shape_y)),
                                        len(cell_features.schema(cell_features.observed_set(named))[0])),
                dtype=np.int16)
        # Both embedding blocks are sized by max_objects, not by this
        # subtask's object count, so they are the same shape for every
        # subtask - see MAX_OBJECTS.
        if "objects_emb" in self.observation_space_elements:
            # Width and bounds from OBJECT_SCHEMA, which is what
            # GridObject.create_embedding fills: every field it declares is
            # normalised into [0, 1], and zero rows are padding.
            self.observation_space['objects_emb'] = spaces.Box(
                low=0, high=1, shape=(self.max_objects, OBJECT_DIM), dtype=EMBEDDING_DTYPE)
        if "relations_emb" in self.observation_space_elements:
            # One row per object slot, holding its vector against each of the
            # others - see GridSummary.get_relation_embeddings_as_numpy, which
            # this shape has to agree with. Unbounded: size_ratio is a ratio of
            # areas (379 at the widest measured over ARC-AGI-2's training set)
            # and the offsets are signed, so any finite bound here would be a
            # guess that observations fall outside of.
            self.observation_space['relations_emb'] = spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(self.max_objects, (self.max_objects - 1) * RELATION_DIM),
                dtype=EMBEDDING_DTYPE)
        self.observation_space = spaces.Dict(self.observation_space)

    def initialize_targets(self):
        self.target_int = (self.train_out!=self.pad_val).sum()
        if self.target_int == self.max_int:
            self.milestones = {self.target_int:self.right_placement_reward * self.milestones_rewards[step] for step in range(len(self.milestones_rewards)-1)}
            self.max_reward = self.right_placement_reward
        else:
            milestone_step = (self.target_int - self.max_int) / 4
            self.max_reward = (self.target_int - self.max_int) * self.right_placement_reward
            self.milestones = {int(self.max_int + milestone_step * (step+1)):self.max_reward * self.milestones_rewards[step] for step in range(len(self.milestones_rewards)-1)}
            self.milestones[self.target_int] = self.max_reward * self.milestones_rewards[-1]
        self.base_int = copy(self.max_int)
        # What the milestone rewards are counted in: the whole distance
        # closed cell by cell, before max_reward grows by the milestones.
        # _submit_reward returns multiples of milestones_rewards, which are
        # multiples of this - see paid_submit_reward.
        self.reward_unit = self.max_reward
        if self.reward_approach == 2:
            self.max_reward += sum(self.milestones.values())
        elif self.reward_approach == 4:
            # Normalised exactly like 3, because 4 is 3 with a gradient and
            # the comparison between them should not also be a comparison
            # of scales. This used to double max_reward, which would have
            # halved every reward under 4 against the same outcome under 3.
            self.max_reward += self.milestones[self.target_int]
        elif self.reward_approach in [1,3]:
            self.max_reward += self.milestones[self.target_int]

    def paid_submit_reward(self, max_int):
        """What a submit - or a solve - actually pays: _submit_reward on the
        scale every step is paid on.

        A step is divided by max_reward, and _submit_reward used to be
        paid raw. max_reward counts the milestones as well as the cells,
        so the steps of a whole solve summed to 0.2 under approaches 1, 3
        and 4 while a submit paid up to 4.0 - and under 4, which pays by
        the share of the distance closed, stopping halfway and submitting
        (0.1 + 2.0) was worth ten times solving (0.2). The milestones are
        in reward_unit, the cells' own scale, so this is them divided by
        the same max_reward: 0.8 for a solve under 1, 3 and 4, making a
        solve worth 1.0 in all, and a submit short of it the share each
        approach gives it.

        A subtask whose input already is its output has no cells to pay
        for, and initialize_targets builds its milestones differently - one
        of them, which approach 2 pays a quarter for. There the solve alone
        is the whole reward, so everything is divided by what it pays.
        """
        reward = self._submit_reward(max_int)
        if self.target_int == self.base_int:
            return reward / self._submit_reward(self.target_int)
        return reward * self.reward_unit / self.max_reward

    def _submit_reward(self, max_int):
        """Milestone-based reward for a submit action, parameterized on
        max_int (rather than reading self.max_int) so it can be reused by
        simulate_action() for MCTS tree search without touching self.*."""
        reward = 0
        i = 0
        if self.reward_approach in [1, 3]:
            for idx, milestone_int in enumerate(self.milestones.keys()):
                if max_int >= milestone_int:
                    i = idx+1
            if i==len(self.milestones.keys()):
                reward = self.milestones_rewards[-1]
            else:
                if self.reward_approach == 1:
                   reward = -1 * list(reversed(self.milestones_rewards))[i] # reward only for the whole result
                elif self.reward_approach == 3: # no negative rewards for partial result
                    reward = 0

        elif self.reward_approach == 2: # partial reward for some achieved milestones
            # The partial credit is kept at the first milestone that was not
            # reached, not overwritten by the penalty. Assigning there paid
            # the same -milestones_rewards[-1] for every submit short of the
            # solved one, so this approach was flat where it is meant to have
            # a gradient - and the only positive submit in any approach was
            # the fully solved one, which is why nothing positive ever came
            # out of a search. The penalty is now what a submit that achieved
            # nothing is worth, so giving up still costs.
            for idx, milestone_int in enumerate(self.milestones.keys()):
                if max_int >= milestone_int:
                    reward += self.milestones_rewards[idx]
                else:
                    break
            if reward == 0:
                reward = -1 * self.milestones_rewards[-1]
        elif self.reward_approach == 4:
            # Monotonic in how much of the distance to the target was
            # closed, which is the thing 1, 2 and 3 all fail to be.
            #
            # 3 pays milestones_rewards[-1] for a solved grid and 0 for
            # everything else, so giving up on the first step is the best
            # return it offers and PPO finds it: four of six runs submitted
            # on 100% of steps. 2 pays partial credit by milestone, which
            # stopped the giving up and scored no better on any task and
            # worse on two - it is a staircase, so within a step nothing
            # is gained by getting closer. 1 charges for falling short,
            # which punishes trying.
            #
            # This pays the same milestones_rewards[-1] for a solved grid,
            # so a solve is worth what it was worth, and that fraction of
            # it for a partial one. Negative when the grid ends further
            # from the target than it started, which is not an oversight:
            # held-out runs have scored -2.7 by wrecking the grid, and
            # under 3 that costs exactly as much as stopping straight away.
            #
            # `max_int` rather than self.max_int so simulate_action can
            # reuse it, like the branches above.
            span = self.target_int - self.base_int
            closed = 1.0 if span <= 0 else (max_int - self.base_int) / span
            reward = self.milestones_rewards[-1] * closed
        return reward

    def submit_grid(self):
        obs = {}
        obs['grid'] = self.observed_grid(self.grid)
        if self.obs_grid_shape is not None:
            obs['grid_shape'] = self.true_grid_shape()
        if shows_input(self.input_pattern):
            obs['input_pattern'] = self.observed_grid(self.train_inp)
        if "target" in self.observation_space_elements:
            obs['target'] = self.observed_grid(self.train_out)
        self._add_deltas(obs)
        self._add_cell_features(obs)
        if "objects_emb" in self.observation_space_elements:
            obs['objects_emb'] = self.objects_emb.copy().astype(EMBEDDING_DTYPE)
        if "relations_emb" in self.observation_space_elements:
            obs['relations_emb'] = self.relations_emb.copy().astype(EMBEDDING_DTYPE)
        truncated = False
        info = {}
        reward = self.paid_submit_reward(self.max_int)
        done = True
        return obs, reward, done, truncated, info

    def reset(self, seed=None, options=None):
        # options: unused, but gymnasium.Env.reset()'s signature requires it -
        # every wrapper gym.make() adds (OrderEnforcing, PassiveEnvChecker, ...)
        # calls reset(seed=..., options=...) unconditionally.
        super().reset(seed=seed)
        self.objects = deepcopy(self.initial_objects)
        self.grid_summary = copy(self.initial_grid_summary)
        self.initialize_observation_space(self.subtask)
        self.max_int = self.maximal_intersection(self.grid)
        self.initialize_targets()
        self.step_no = 0
        self.prev_action = None

        obs = {'grid': self.observed_grid(self.grid)}
        if self.obs_grid_shape is not None:
            obs['grid_shape'] = self.true_grid_shape()

        if shows_input(self.input_pattern):
            obs['input_pattern'] = self.observed_grid(self.train_inp)
        if "target" in self.observation_space_elements:
            obs['target'] = self.observed_grid(self.train_out)
        self._add_deltas(obs)
        self._add_cell_features(obs)
        if "objects_emb" in self.observation_space_elements:
            self.objects_emb = self.initial_objects_emb.copy()
            obs['objects_emb'] = self.objects_emb.copy().astype(EMBEDDING_DTYPE)
        if "relations_emb" in self.observation_space_elements:
            self.relations_emb = self.initial_relation_emb.copy()
            obs['relations_emb'] = self.relations_emb.copy().astype(EMBEDDING_DTYPE)

        info = {}
        return (obs, info)

    def resolved_action(self, action):
        """The (transform, object, object) this action names.

        With no whitelist that is the action itself. With one, the policy
        chooses an index into the whitelist and this is where it becomes a
        triple - see `action_whitelist` in __init__ for why the choice is
        shaped that way.
        """
        if self.action_whitelist is None:
            return action
        return np.asarray(self.action_whitelist[int(np.asarray(action).reshape(-1)[0])])

    def step(self, action):
        reward = 0
        if self.subtask is None:
            raise ValueError('Subtask is not initialized!')
        action = self.resolved_action(action)
        self.right_placement = 0
        self.step_no += 1
        # Submit grid (final action)
        if self.actions_dict[action[0]] == 'submit':
           return self.submit_grid()
        # Parse action with MultiDiscrete functionality
        add, transform = self.world.parse_action(action)
        # The action space has max_objects slots whatever the subtask holds,
        # so an index can name a slot no object occupies. That is an action
        # that does nothing, scored like any other ineffective one - not an
        # error, and not silently redirected to some other object, which
        # would teach the policy that a wrong index still works.
        if self.names_nothing(action, self.grid, self.objects):
            new_grid = self.grid
            eq_check = True
        else:
            new_grid = self.apply_slots(add, transform, action, self.grid, self.objects)
            eq_check = np.array_equal(new_grid, self.grid)

        # Update grid if it was transformed
        if new_grid is not None and eq_check:
            reward += -1 * self.action_penalty # penalty for ineffective actions

        obs = {}
        obs['grid'] = self.observed_grid(new_grid)
        self.grid = copy(new_grid)
        if self.obs_grid_shape is not None:
            obs['grid_shape'] = self.true_grid_shape()


        if shows_input(self.input_pattern):
            obs['input_pattern'] = self.observed_grid(self.train_inp)
        if "target" in self.observation_space_elements:
            obs['target'] = self.observed_grid(self.train_out)
        self._add_deltas(obs)
        self._add_cell_features(obs)
        if "objects_emb" in self.observation_space_elements:
            # Same shape and dtype as reset() and submit_grid() hand back: an
            # episode whose observations change shape or type partway through
            # is one the policy sees two different things in.
            self.objects_emb = self._pad_objects([obj.create_embedding() for obj in self.objects])
            obs['objects_emb'] = self.objects_emb.copy()
        if "relations_emb" in self.observation_space_elements:
            # Only the objects the action named, and only the ones that
            # exist: an index past them named nothing and moved nothing.
            visible = self.visible_object_count()
            for obj_idx in list(set([action[1], action[2]])):
                if obj_idx < visible:
                    self.grid_summary.update_representation_level(self.repr_level, self.objects[obj_idx])
            self.relations_emb = self._pad_relations(
                self.grid_summary.get_relation_embeddings_as_numpy(level=self.repr_level))
            obs['relations_emb'] = self.relations_emb.copy()

        right_placement, done = self.step_intersection(self.grid)
        done = done and self.stop_on_solve
        reward += right_placement * self.right_placement_reward  # Bonus for effective transformations

        # Discourage action repetition
        if self.prev_action is not None and np.array_equal(self.prev_action, action):
            reward += -1 * self.repetitive_actions_penalty

        self.prev_action = action.copy()

        # Reward normalization
        # Normalised but not rounded. round(x, 2) used to sit here, and
        # max_reward scales with the distance to the target, so on any task
        # further away than a few cells the penalty for a useless action -
        # -1/max_reward - rounded to exactly 0.00. Measured over 2000 random
        # steps per task: with the rounding, 93% to 99% of steps paid exactly
        # zero on three of four tasks; without it, 0.1% to 0.7%. A search
        # does not care - playouts pick actions without consulting reward,
        # and removing the rounding changed nothing over 24 tasks - but PPO
        # learns from nothing else, and was being trained on a signal that
        # was zero almost everywhere.
        reward = reward / self.max_reward
        # A solve ends the episode on this step, so the submit that would
        # have paid for it never comes: the solved grid's submit reward is
        # paid here instead. Without it a solve was worth the cells alone,
        # 0.2, and under approach 4 less than stopping halfway and
        # submitting - see paid_submit_reward.
        if done:
            reward += self.paid_submit_reward(self.max_int)

        truncated = (self.step_no >= self.max_episode_len)
        info = {
            'right_placement': right_placement,
            'change_of_grid': not eq_check,
            'action_space_shape': self.action_space.nvec,
        }
        return obs, reward, done, truncated, info

    def simulate_action(self, action, objects, grid, max_int, prev_action):
        """Side-effect-free version of one step's physics + reward: runs
        against caller-supplied objects/grid/max_int/prev_action instead of
        self.objects/self.grid/self.max_int/self.prev_action, and never
        touches them or self.step_no/self.right_placement - only the two
        objects the action targets get mutated (World.apply_transform's
        usual contract), and only if the caller passed in copies of those.

        Built for MCTS tree search (rl.mcts.EnvironmentSimulator), which
        needs to explore many candidate actions per real step without
        paying for a full env.reset()/deepcopy of every object on every
        simulated node. Does not build a full observation (no objects_emb/
        relations_emb refresh) - simulated nodes only need the reward/done
        signal, not something to hand to a policy.

        Returns (new_grid, objects, new_max_int, reward, done). `objects`
        is returned as received (its 1-2 mutated entries are exactly the
        ones the caller should hold onto for the next simulated step).
        """
        if self.actions_dict[action[0]] == 'submit':
            return grid, objects, max_int, self.paid_submit_reward(max_int), True

        add, transform = self.world.parse_action(action)
        # An index can name a slot no object occupies, or a cell past the
        # grid in hand - the action space is sized for the largest subtask.
        # Scored exactly as step() scores it, or a simulated rollout would
        # value an action the real env does not.
        if self.names_nothing(action, grid, objects):
            new_grid, eq_check = grid, True
        else:
            new_grid = self.apply_slots(add, transform, action, grid, objects)
            eq_check = np.array_equal(new_grid, grid)

        reward = -1 * self.action_penalty if (new_grid is not None and eq_check) else 0.0

        new_max_int = self.maximal_intersection(new_grid)
        done = (new_max_int == self.target_int)
        right_placement = new_max_int - max_int
        reward += right_placement * self.right_placement_reward

        if prev_action is not None and np.array_equal(prev_action, action):
            reward += -1 * self.repetitive_actions_penalty

        # Normalised but not rounded. round(x, 2) used to sit here, and
        # max_reward scales with the distance to the target, so on any task
        # further away than a few cells the penalty for a useless action -
        # -1/max_reward - rounded to exactly 0.00. Measured over 2000 random
        # steps per task: with the rounding, 93% to 99% of steps paid exactly
        # zero on three of four tasks; without it, 0.1% to 0.7%. A search
        # does not care - playouts pick actions without consulting reward,
        # and removing the rounding changed nothing over 24 tasks - but PPO
        # learns from nothing else, and was being trained on a signal that
        # was zero almost everywhere.
        reward = reward / self.max_reward
        # As step() pays it: the solve's submit reward on the solving step.
        if done:
            reward += self.paid_submit_reward(new_max_int)
        return new_grid, objects, new_max_int, reward, done

    def get_state(self):
        """Capture the state of the environment for later restoration.

        The grid was the only part of the episode this used to carry,
        although it called itself complete. World.apply_transform mutates
        the GridObjects in place, so a restore that put the grid back and
        left the objects moved gave an env whose objects described a grid it
        no longer had; max_int stayed where the last step left it, and every
        reward after the restore was a delta from the wrong baseline. It
        shows up wherever the same starting state is used twice - probing
        which actions do anything from a fixed state found a different
        answer depending on the order it tried them in.
        """
        state = {
            'grid': self.grid.copy(),
            'step_no': self.step_no,
            'prev_action': self.prev_action.copy() if self.prev_action is not None else None,
            'right_placement': self.right_placement,
            'wrong_placement': self.wrong_placement,
            # Deep: the objects are mutated in place, so a shallow list holds
            # the same objects the env is about to move.
            'objects': deepcopy(self.objects),
            'grid_summary': deepcopy(self.grid_summary),
            'max_int': self.max_int,
        }
        for key in ('objects_emb', 'relations_emb'):
            block = getattr(self, key, None)
            if block is not None:
                state[key] = block.copy()
        return state

    def set_state(self, state):
        """Restore the environment to a previously captured state.

        Args:
            state: State dictionary returned by get_state().
        """
        self.grid = state['grid'].copy()
        self.step_no = state['step_no']
        self.prev_action = state['prev_action'].copy() if state['prev_action'] is not None else None
        self.right_placement = state['right_placement']
        self.wrong_placement = state['wrong_placement']
        if 'objects' in state:
            self.objects = deepcopy(state['objects'])
            self.grid_summary = deepcopy(state['grid_summary'])
            self.max_int = state['max_int']
            for key in ('objects_emb', 'relations_emb'):
                if key in state:
                    setattr(self, key, state[key].copy())

def create_env(
                max_episode_len=25, right_placement_reward=5.0, action_penalty=1.0, repetitive_actions_penalty=1.0,
                seed=None, font_color=0, padding=False, input_pattern=False, milestones_rewards=(1, 2, 3, 4),
                pad_val=10, reward_approach=1, repr_level=1, observation_space_elements = ["objects_emb", "relations_emb"],
                feasible_actions={0:"submit"}, observation_grid_shape=None,
                max_objects=MAX_OBJECTS, action_whitelist=None, addressing="objects",
                coordinate_shape=None,
               ):
    env = ARCGridWorld(
        max_episode_len=max_episode_len, right_placement_reward=right_placement_reward,
        action_penalty=action_penalty, repetitive_actions_penalty=repetitive_actions_penalty,
        seed=seed, font_color=font_color, padding=padding, input_pattern=input_pattern, repr_level=repr_level,
        reward_approach=reward_approach, milestones_rewards=milestones_rewards, pad_val=pad_val,
        feasible_actions=feasible_actions,observation_space_elements=observation_space_elements,
        observation_grid_shape=observation_grid_shape, max_objects=max_objects,
        action_whitelist=action_whitelist, addressing=addressing,
        coordinate_shape=coordinate_shape,
        )
    return env

gymnasium.envs.register(
     id='ARC-Gridworld-v1',
     entry_point='rl.arc_env:create_env',
     kwargs={}
)
