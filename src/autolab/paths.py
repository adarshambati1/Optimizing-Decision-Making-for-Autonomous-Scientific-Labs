"""Locations of the repo's data and results, independent of the working directory.

    results(study)            where a study WRITES: results/<study>/ (created if missing)
    reference(study, name)    where a study READS an input produced by another study
                              (trained gate weights, tuned settings, saved models)

Set AUTOLAB_RESULTS=/some/folder to send a run's outputs there instead of results/.
Inputs are then read from that folder when this run has produced them, and otherwise
from the committed copies in the repo's results/, so a run can start from an empty folder.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
REPO_RESULTS = REPO_ROOT / "results"          # the committed results, always
RESULTS_DIR = Path(os.environ.get("AUTOLAB_RESULTS", REPO_RESULTS))


def results(study: str) -> Path:
    """results/<study>/, created if missing."""
    p = RESULTS_DIR / study
    p.mkdir(parents=True, exist_ok=True)
    return p


def reference(study: str, name: str) -> Path:
    """An input file: this run's copy if it exists, else the committed one."""
    mine = RESULTS_DIR / study / name
    return mine if mine.exists() else REPO_RESULTS / study / name
