"""What a task is to the rest of the code: its training pairs (ARCSubtask) and its test pair (ARCTask)."""
from typing import List, Optional

import numpy as np


class ARCSubtask:
    def __init__(self, label:str, train_inp:np.array, train_out:np.array):
        self.label = label
        self.train_inp = train_inp
        self.train_out = train_out
        self.train_inp_shape = train_inp.shape
        self.train_out_shape = train_out.shape
        self.prev_grid_size = 0
        self.max_int = 0

class ARCTask:
    """Class for storing information for a task."""
    def __init__(self, label:str, subtasks:List[ARCSubtask], test_inp:np.array, test_out:np.array,
                 index:Optional[int]=None):
        self.label = label
        self.subtasks = subtasks
        self.test_inp = test_inp
        self.test_out = test_out
        self.test_subtask =  ARCSubtask(f'{label}_test', self.test_inp, self.test_out)
        # The 0..N-1 numbering people actually work with day to day (task
        # #37), as opposed to `label`/`id` (the ARC task's own hex-ish
        # string key) - unset by default since it only means something
        # relative to a specific dataset ordering; ARCDataset stamps it on
        # after building self.tasks (see its own __init__).
        self.index = index

    @property
    def id(self):
        """subsymbolic.llm_run.run_llm_over_tasks' generic task-id
        contract - an alias, not a second identity: `label` remains the
        name used throughout symbolic analysis."""
        return self.label
