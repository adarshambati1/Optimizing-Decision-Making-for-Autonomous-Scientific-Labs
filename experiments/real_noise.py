"""Real lab noise on AgNP: do the results hold when readings are real repeat measurements?

    python experiments/real_noise.py                 # 250 paired seeds
    python experiments/real_noise.py --seeds 5       # quick smoke run

Every other study draws a reading as  true score + Gaussian noise (+ a synthetic outlier
5% of the time), and every agent plans with exactly that model. AgNP is the one dataset
with enough repeats to do better: each of its 164 recipes was measured 4-48 times
(median 21). Under "real" noise, measuring recipe k returns one of ITS OWN recorded
measurements, drawn at random, so the noise is whatever the real lab produced (skew,
heavy tails, real outliers). Failures still happen at the simulator's 10% rate (the data
has no failed runs). The agents are NOT changed: they still believe the Gaussian model,
so under real noise their model is slightly wrong. Nothing is tuned on these runs.

The true score of a recipe is the mean of the same repeats readings are drawn from (a mild
dependence, negligible at ~20 repeats per recipe).

Writes results/real_noise/{campaigns.csv, summary.txt}.
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import multiprocessing as mp  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import autolab.sim.runner as runner  # noqa: E402
from autolab.agents.catalogue import catalogue  # noqa: E402
from autolab.paths import results  # noqa: E402
from autolab.sim.datasets import DATA_DIR, DATASETS, load_pool  # noqa: E402
from autolab.sim.pomdp import LabTask, TaskConfig  # noqa: E402

RESULTS = results("real_noise")
DS = "agnp"
CFG = TaskConfig()
# ds3 (DESPOT) and the offline-RL stoppers were sunsetted; results/real_noise/ still has their rows
AGENTS = ["ei", "mcts", "voi_rule", "pandora_stop", "fs2", "ss2", "gate_hard_voi"]


def replicates(name: str = DS) -> list[np.ndarray]:
    """Each candidate's raw repeat measurements, in load_pool's order and standardized units."""
    spec, pool = DATASETS[name], load_pool(name)
    df = pd.read_csv(os.path.join(DATA_DIR, spec["file"]))
    feats = [c for c in df.columns if c != spec["target"]]
    y = df[spec["target"]].to_numpy(float)
    if spec["transform"] == "log":
        y = np.log(y)
    if spec["goal"] == "min":
        y = -y
    df = df[feats].round(6).copy()
    df["_y"] = (y - pool.f_mean) / pool.f_std
    reps = [g.to_numpy(float) for _, g in df.groupby(feats, sort=False)["_y"]]
    assert len(reps) == pool.K and np.allclose([r.mean() for r in reps], pool.f)
    return reps


class RealNoiseTask(LabTask):
    """A reading is one of the candidate's real recorded measurements (failures still simulated)."""
    REPS: list | None = None

    def measure(self, k, rng):
        if rng.random() < self.cfg.fail_prob:
            return True, None
        r = RealNoiseTask.REPS[k]
        return False, float(r[rng.integers(len(r))])


_POOL, _CAT = None, None


def job(args):
    global _POOL, _CAT
    agent, noise, seed = args
    if _POOL is None:
        _POOL, _CAT = load_pool(DS), catalogue()
        RealNoiseTask.REPS = replicates(DS)
    runner.LabTask = RealNoiseTask if noise == "real" else LabTask
    r = runner.run_episode(_POOL, CFG, _CAT[agent].build(DS), seed)
    return dict(agent=agent, noise=noise, seed=seed, net_utility=r["net_utility"], hit_target=r["hit_target"],
                committed=r["committed"], n_measure=r["n_measure"])


def summarize(df: pd.DataFrame) -> str:
    g = df.groupby(["noise", "agent"]).net_utility
    m = g.mean().unstack(0)
    se = (g.std(ddof=1) / np.sqrt(g.count())).unstack(0)
    exp = df.groupby(["noise", "agent"]).n_measure.mean().unstack(0)
    hit = df.groupby(["noise", "agent"]).hit_target.mean().unstack(0)
    piv = df.pivot_table(index=["agent", "seed"], columns="noise", values="net_utility")
    d = (piv["real"] - piv["gaussian"]).groupby(level="agent")
    t = pd.DataFrame({
        "gaussian": m["gaussian"], "gaussian_se": se["gaussian"], "real": m["real"], "real_se": se["real"],
        "real_minus_gaussian": d.mean(), "z": d.mean() / (d.std(ddof=1) / np.sqrt(d.count())),
        "rank_gaussian": m["gaussian"].rank(ascending=False).astype(int),
        "rank_real": m["real"].rank(ascending=False).astype(int),
        "experiments_gaussian": exp["gaussian"], "experiments_real": exp["real"],
        "hit_gaussian": hit["gaussian"], "hit_real": hit["real"],
    }).sort_values("real", ascending=False)
    out = [f"AgNP, default settings, {df.seed.nunique()} paired seeds. 'real' = readings drawn from the "
           f"recipe's own recorded repeats.\n", t.to_string(float_format=lambda v: f"{v:.3f}"), ""]
    rho = t[["gaussian", "real"]].corr(method="spearman").iloc[0, 1]
    out.append(f"Spearman rank correlation of agents, Gaussian vs real noise: {rho:.2f}")
    for ref in ("voi_rule", "mcts"):
        lines = []
        for noise in ("gaussian", "real"):
            p = df[df.noise == noise].pivot(index="seed", columns="agent", values="net_utility")
            dd = p.sub(p[ref], axis=0).drop(columns=ref)
            z = dd.mean() / (dd.std(ddof=1) / np.sqrt(len(dd)))
            lines.append(f"  {noise:8s} " + "  ".join(f"{a} {dd[a].mean():+.3f} (z {z[a]:+.1f})" for a in dd))
        out.append(f"\nPaired difference vs {ref} (agent - {ref}):\n" + "\n".join(lines))
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=250)
    ap.add_argument("--agents", nargs="+", default=AGENTS)
    a = ap.parse_args()
    jobs = [(ag, nz, s) for ag in a.agents for nz in ("gaussian", "real") for s in range(a.seeds)]
    jobs.sort(key=lambda j: j[0] not in ("mcts", "ss2"))     # slow ones first
    with mp.Pool(os.cpu_count()) as pool:
        rows = list(pool.imap_unordered(job, jobs, chunksize=2))
    df = pd.DataFrame(rows).sort_values(["agent", "noise", "seed"])
    df.to_csv(RESULTS / "campaigns.csv", index=False)
    text = summarize(df)
    (RESULTS / "summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
