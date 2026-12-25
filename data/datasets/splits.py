"""Paths and loaders for ARC-AGI-1 (`ARC`) and ARC-AGI-2 (`ARC2`) splits."""
import json
from pathlib import Path
from typing import Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATASETS_ROOT = REPO_ROOT / "data" / "datasets"

DATASETS: Dict[str, Tuple[str, str]] = {
    "ARC": ("ARC", ""),
    "ARC2": ("ARC2", "arc-agi_"),
}


def split_paths(split: str, dataset: str = "ARC", root: Path = DATASETS_ROOT) -> Tuple[Path, Path]:
    """(challenges_path, solutions_path) for one split of `ARC` or `ARC2`."""
    if dataset not in DATASETS:
        raise ValueError(f"dataset is one of {tuple(DATASETS)}, not {dataset!r}")
    folder, prefix = DATASETS[dataset]
    base = root / folder
    return base / f"{prefix}{split}_challenges.json", base / f"{prefix}{split}_solutions.json"


def load_split(split: str, dataset: str = "ARC", root: Path = DATASETS_ROOT) -> Tuple[dict, dict]:
    """(challenges, solutions) dicts for one split of `ARC` or `ARC2`."""
    challenges_path, solutions_path = split_paths(split, dataset, root)
    return json.loads(challenges_path.read_text()), json.loads(solutions_path.read_text())
