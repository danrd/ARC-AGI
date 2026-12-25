"""ARC-AGI-1 and ARC-AGI-2 split loader (data.datasets.splits) and --dataset wiring."""
import pytest

from data.datasets.splits import DATASETS, load_split, split_paths
from orchestration.run import load_task as run_load_task
from scripts.rl_compare import load_task as rl_load_task
from scripts.symbolic_coverage import load_task as cov_load_task
from scripts.symbolic_coverage import load_task_ids


def test_split_paths_point_to_existing_arc1_and_arc2_files():
    for dataset in DATASETS:
        for split in ("training", "evaluation"):
            ch_path, sol_path = split_paths(split, dataset)
            assert ch_path.exists(), ch_path
            assert sol_path.exists(), sol_path


def test_unknown_dataset_is_refused():
    with pytest.raises(ValueError, match="dataset"):
        split_paths("evaluation", "ARC3")


def test_load_split_and_task_loaders_read_arc2_evaluation():
    challenges, solutions = load_split("evaluation", "ARC2")
    assert len(challenges) == 120 and set(challenges) == set(solutions)
    ids = load_task_ids("evaluation", "ARC2")
    assert len(ids) == 120 and ids[0] in challenges
    t1 = run_load_task("evaluation", ids[0], dataset="ARC2")
    t2 = cov_load_task("evaluation", ids[0], dataset="ARC2")
    t3 = rl_load_task(ids[0], split="evaluation", dataset="ARC2")
    assert t1.label == ids[0] == t2.label == t3.label
    assert t1.test_out.shape == t2.test_out.shape == t3.test_out.shape
