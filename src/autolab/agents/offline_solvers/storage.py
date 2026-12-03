"""Read solved models: pickles of (AbstractParams, value function).

Models saved before the repo was reorganized (commit 9517532 and earlier) recorded
their classes under the old top-level module names (`abstraction`, `solvers`,
`triangulation`). The classes are unchanged, only their module moved, so
load_model maps those names to the package and old files keep working.
"""
from __future__ import annotations

import pickle

LEGACY_MODULES = {
    "abstraction": "autolab.agents.offline_solvers.abstraction",
    "solvers": "autolab.agents.offline_solvers.solvers",
    "triangulation": "autolab.agents.offline_solvers.triangulation",
}


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        return super().find_class(LEGACY_MODULES.get(module, module), name)


def load_model(path: str):
    """(AbstractParams, value function) from a solved-model pickle, old or new layout."""
    with open(path, "rb") as fh:
        return _Unpickler(fh).load()


def check_models(paths, regenerate: str) -> None:
    """Fail fast, before any worker starts, if a model file is missing or unreadable."""
    for p in paths:
        try:
            load_model(p)
        except FileNotFoundError:
            raise SystemExit(f"missing model {p}\n  regenerate with: {regenerate}")
        except Exception as e:  # noqa: BLE001  (any unreadable file gets the same advice)
            raise SystemExit(f"cannot read model {p}: {type(e).__name__}: {e}\n  regenerate with: {regenerate}")
