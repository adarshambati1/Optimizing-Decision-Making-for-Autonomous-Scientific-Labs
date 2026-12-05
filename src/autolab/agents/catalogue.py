"""Every agent in the project, with the facts the information audit established.

    cat = catalogue()
    entry = cat["voi_rule"]
    policy = entry.build("p3ht")          # a fresh policy for that dataset

Each entry records its family, how it decides (plans while it runs, or fitted ahead of
time), what it was fitted on, and the note the leaderboard prints for it
(docs/information_audit.md). The LLM agent is not included.
"""
from __future__ import annotations

import glob
import json
from dataclasses import dataclass
from typing import Callable

from autolab.agents.exploration import PICKERS, STOPS
from autolab.agents.offline_rl.model_based import KINDS
from autolab.agents.offline_solvers.solvers import ALL_METHODS
from autolab.agents.registry import ONLINE_PLANNERS, make_policy
from autolab.paths import reference

LEARNED = ["bc_voi", "bc_mcts", "batch_q", "fitted_q"]

LIVE, FITTED = "plans while it runs", "fitted ahead of time"

# the same agent under a second name (identical decisions by construction, confirmed by the audit)
ALIASES = {"never_ei": "ei", "voi_ei": "voi_rule", "mcts_mcts": "mcts", "mcts_cem_default": "mcts"}


@dataclass(frozen=True)
class Entry:
    name: str
    family: str
    decides: str
    fitted_on: str
    note: str
    build: Callable


def catalogue() -> dict[str, Entry]:
    cat = {}

    def add(name, family, decides, build, fitted_on="nothing", note=""):
        cat[name] = Entry(name, family, decides, fitted_on, note, build)

    fixed_budget = "fixed budget by design (no stopping rule)"
    add("ei", "baseline", LIVE, lambda ds: make_policy("ei"), note=fixed_budget)
    add("mcts", "baseline", LIVE, lambda ds: make_policy("mcts", n_sims=200))
    add("voi_rule", "baseline", LIVE, lambda ds: make_policy("voi_rule"))
    add("pandora_stop", "baseline", LIVE, lambda ds: make_policy("pandora_stop"),
        note="Xie et al. 2025 cost-aware stopping (Pandora's Box)")
    add("kg", "baseline", LIVE, lambda ds: make_policy("kg"), note=fixed_budget + "; knowledge gradient picks")
    add("kg_voi", "baseline", LIVE, lambda ds: make_policy("kg_voi"), note="knowledge gradient picks, VOI stops")
    for lam in (0.25, 1.0, 4.0):
        add(f"kg_stop_{lam:g}", "baseline", LIVE, lambda ds, lam=lam: make_policy("kg_stop", lam=lam),
            note=f"cost-aware KG stopping, {lam:g} payoff per objective sd")
    for s in STOPS:
        for p in PICKERS:
            add(f"{s}_{p}", "picker x stopper", LIVE, lambda ds, n=f"{s}_{p}": make_policy(n),
                note=fixed_budget if s == "never" else "")
    add("mcts_mcts", "picker x stopper", LIVE, lambda ds: make_policy("mcts_mcts"))
    for n in ONLINE_PLANNERS:
        add(n, "online planner (ch. 22)", LIVE, lambda ds, n=n: make_policy(n))
    for mt in ALL_METHODS:
        add(f"pomdp_{mt}", "offline solver (ch. 21)", FITTED, lambda ds, mt=mt: make_policy(
            f"pomdp_{mt}", path=str(reference("offline_solvers", f"solved/{ds}_{mt}.pkl"))),
            fitted_on="no data: solved from the task model")
    for n in LEARNED:
        add(f"learned_{n}", "offline RL, learned stopper", FITTED, lambda ds, n=n: make_policy(
            f"learned_{n}", path=str(reference("offline_rl", f"models/{n}.json"))),
            fitted_on="logs on made-up pools")
    for k in KINDS:
        for mode in ("stop_only", "full"):
            add(f"model_{k}_{mode}", "offline RL, model-based", FITTED,
                lambda ds, k=k, mode=mode: make_policy(f"model_{k}_{mode}", kind=k, mode=mode),
                fitted_on="logs on made-up pools", note="reading model estimated from simulator labels")
    gate_dir = reference("gate", "gate_weights_easy.json").parent
    for path in sorted(glob.glob(str(gate_dir / "gate_weights_*.json"))):
        w = json.load(open(path))
        tag = w.get("tag", w["pools"])
        add(f"gate_{tag}", "learned gate", FITTED, lambda ds, th=w["theta"]: make_policy("gate", theta=th),
            fitted_on="made-up pools", note="" if tag.endswith("voi") else "no cost input")
    from autolab import tuning
    add("mcts_cem_default", "tuned MCTS", LIVE, lambda ds: tuning.make_policy(tuning.DEFAULT))
    for k, fitted_on, note in [("real", "real pools, seeds 10,000+", "tuned on the test pools (other seeds)"),
                               ("synthetic", "made-up pools", "")]:
        params = json.load(open(reference("tuning", f"cem_best_{k}.json")))["params"]
        add(f"mcts_cem_{k}", "tuned MCTS", FITTED, lambda ds, pr=params: tuning.make_policy(pr),
            fitted_on=fitted_on, note=note)
    return cat
