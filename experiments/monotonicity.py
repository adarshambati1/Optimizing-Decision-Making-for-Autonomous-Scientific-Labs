"""Is the stopping problem monotone? (one-step look-ahead optimality, Chow-Robbins-Siegmund)

    python experiments/monotonicity.py               # 100 seeds per dataset, default settings
    python experiments/monotonicity.py --seeds 5     # quick smoke run

The one-step rule (voi_rule) stops the first time no experiment's one-step value of
information exceeds its cost (VOI/cost <= 1). A stopping problem is *monotone* when that
stopping region is closed: once one more experiment is not worth its cost, it never
becomes worth it again along the way. For monotone problems the one-step look-ahead
rule is optimal.

Test: run GP-EI to the full budget (GP-EI's picks are exactly what the one-step rule
would have done had it kept going, on the same seeds) and compute VOI/cost at every
decision. A campaign VIOLATES monotonicity if, after the first "stop" state, a later
state says "continue" (VOI/cost > 1). Each re-entry is attributed to what changed the
belief on the step just before it:
    refit     the GP hyperparameters were refit (a non-Bayesian jump in the belief)
    reading   an ordinary Bayesian update from an accepted reading
    other     a failed or rejected reading (belief unchanged; only the budget moved)

Writes results/monotonicity/{steps.csv, campaigns.csv, summary.txt}.
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import multiprocessing as mp  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from autolab.agents.baselines import EIPolicy, Policy, terminal_action  # noqa: E402
from autolab.agents.voi import voi_ratio  # noqa: E402
from autolab.paths import results  # noqa: E402
from autolab.sim.datasets import DATASETS, load_pool  # noqa: E402
from autolab.sim.pomdp import LabTask, TaskConfig  # noqa: E402
from autolab.sim.runner import run_episode  # noqa: E402

RESULTS = results("monotonicity")
CFG = TaskConfig()


class Recorder(Policy):
    """GP-EI to the full budget, logging VOI/cost and what changed the belief at every step."""
    name = "ei_recorded"

    def __init__(self, task: LabTask):
        self.ei, self.task, self.log = EIPolicy(), task, []
        self._prev = None

    def reset(self, rng):
        self.ei.reset(rng)

    def act(self, state):
        cause = "start"
        if self._prev is not None:
            hyper, n_obs, n_good = self._prev
            if state.hyper is not hyper:
                cause = "refit"
            elif len(state.obs) > n_obs and len(state.good) > n_good and state.good[-1]:
                cause = "reading"
            else:
                cause = "other"
        self._prev = (state.hyper, len(state.obs), len(state.good))
        r = voi_ratio(state, cap=1e9)
        a = terminal_action(state)
        stop_reward = (self.task.commit_reward(a[1]) if a[0] == "commit" else 0.0) - state.spent
        self.log.append(dict(step=state.n_attempts, ratio=r, cause=cause, stop_utility=stop_reward))
        return self.ei.act(state)


_POOLS = {}


def job(args):
    ds, seed = args
    if ds not in _POOLS:
        _POOLS[ds] = load_pool(ds)
    pol = Recorder(LabTask(_POOLS[ds], CFG))
    run_episode(_POOLS[ds], CFG, pol, seed)
    return [dict(dataset=ds, seed=seed, **row) for row in pol.log]


def per_campaign(steps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, seed), g in steps.groupby(["dataset", "seed"]):
        g = g.sort_values("step")
        cont = (g.ratio > 1.0).to_numpy()
        stop_idx = np.flatnonzero(~cont)
        if len(stop_idx) == 0:
            rows.append(dict(dataset=ds, seed=seed, first_stop=np.nan, violated=False, n_reentries=0,
                             max_ratio_after=np.nan, cause=None, steps_after=0, frac_continue_after=np.nan,
                             u_first_stop=np.nan, u_last_stop=np.nan))
            continue
        i0 = stop_idx[0]
        after = g.iloc[i0 + 1:]
        cont_after = (after.ratio > 1.0).to_numpy()
        # re-entries: stop -> continue transitions after the first stop, with their cause
        prev_cont = np.concatenate([[False], cont_after[:-1]])
        entries = after[cont_after & ~prev_cont]
        # where a rule that followed every re-entry would stop: the first stop after the last re-entry
        if len(entries):
            j = g.index.get_loc(entries.index[-1])
            last_stop = g.iloc[j + np.flatnonzero(~cont[j:])[0]]
        else:
            last_stop = g.iloc[i0]
        rows.append(dict(dataset=ds, seed=seed, first_stop=int(g.iloc[i0].step), violated=bool(len(entries)),
                         n_reentries=len(entries),
                         max_ratio_after=float(after.ratio.max()) if len(after) else np.nan,
                         cause=entries.cause.iloc[0] if len(entries) else None,
                         steps_after=len(after),
                         frac_continue_after=float(cont_after.mean()) if len(after) else np.nan,
                         u_first_stop=float(g.iloc[i0].stop_utility), u_last_stop=float(last_stop.stop_utility)))
    return pd.DataFrame(rows)


def summarize(steps, camp) -> str:
    out = [f"Monotonicity of the one-step stopping problem: default settings, "
           f"{camp.seed.nunique()} seeds per dataset, GP-EI run to the full budget.\n"]
    reent = steps.merge(camp[["dataset", "seed", "first_stop"]], on=["dataset", "seed"])
    reent = reent[reent.step > reent.first_stop].sort_values(["dataset", "seed", "step"])
    reent["cont"] = reent.ratio > 1.0
    reent["prev"] = reent.groupby(["dataset", "seed"]).cont.shift(fill_value=False)
    ent = reent[reent.cont & ~reent.prev]
    for ds, g in list(camp.groupby("dataset")) + [("ALL", camp)]:
        e = ent if ds == "ALL" else ent[ent.dataset == ds]
        causes = e.cause.value_counts(normalize=True).reindex(["refit", "reading", "other"]).fillna(0)
        out.append(
            f"{ds:15s} campaigns {len(g):4d} | violate {g.violated.mean():5.1%} | "
            f"post-stop steps saying 'continue' {np.nanmean(g.frac_continue_after):5.1%} | "
            f"median max VOI/cost after stop {np.nanmedian(g.max_ratio_after):.2f} | "
            f"re-entries caused by refit {causes['refit']:.0%}, reading {causes['reading']:.0%}, "
            f"other {causes['other']:.0%} | "
            f"utility: first stop {g.u_first_stop.mean():+.3f}, after following re-entries "
            f"{g.u_last_stop.mean():+.3f}")
    v = camp[camp.violated]
    d = v.u_last_stop - v.u_first_stop
    out.append(f"\nIn violating campaigns, following the re-entries instead of stopping at the first stop "
               f"changes net utility by {d.mean():+.3f} on average (SE {d.std(ddof=1) / np.sqrt(len(d)):.3f}, "
               f"n={len(d)}).")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    a = ap.parse_args()
    jobs = [(ds, s) for ds in a.datasets for s in range(a.seeds)]
    rows = []
    with mp.Pool(os.cpu_count()) as pool:
        for r in pool.imap_unordered(job, jobs, chunksize=2):
            rows.extend(r)
    steps = pd.DataFrame(rows).sort_values(["dataset", "seed", "step"])
    camp = per_campaign(steps)
    steps.to_csv(RESULTS / "steps.csv", index=False)
    camp.to_csv(RESULTS / "campaigns.csv", index=False)
    text = summarize(steps, camp)
    (RESULTS / "summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
