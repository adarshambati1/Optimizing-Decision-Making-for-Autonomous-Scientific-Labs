"""Golden-snapshot probes: exact outputs of every component, through an adapter.

    python sunsetted_models/golden_snapshot/golden/probes.py --check                  # verify (what sunsetted_models/golden_snapshot/test_golden.py runs)
    python sunsetted_models/golden_snapshot/golden/probes.py --out sunsetted_models/golden_snapshot/golden/golden.json   # re-record, ONLY after an intended change

golden.json was recorded with the pre-refactor code (commit 9517532, before the repo was
reorganized by function) and the refactored package reproduces all of it bit for bit.
It pins the code's behavior given the fitted inputs it reads (gate weights, learned
stoppers, tuned MCTS settings). Those are frozen in sunsetted_models/golden_snapshot/golden/inputs, copies of the
results/ files the snapshot was recorded with (commit 8fb4d7f), so rerunning the studies
does not change what the snapshot checks.

Each probe returns a JSON-safe payload. Floats are kept at full precision (JSON
round-trips Python floats exactly) and arrays are fingerprinted with sha256 of
their float64 bytes plus a few summary numbers. --check requires every payload
to be identical.

BLAS is pinned to one thread before numpy loads: multithreaded matrix products
can round differently between runs, which would make bit-for-bit checks meaningless.
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"
# the snapshot reads the fitted inputs it was recorded with (gate weights, learned stoppers,
# tuned MCTS settings), frozen in sunsetted_models/golden_snapshot/golden/inputs, never the live results/ that reruns overwrite
os.environ["AUTOLAB_RESULTS"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs")

import argparse
import hashlib
import importlib
import inspect
import json
import multiprocessing as mp
import pickle
import sys
import tempfile
from dataclasses import replace

import numpy as np
import pandas as pd

C = None
ADAPTER = None


def init(adapter_name):
    global C, ADAPTER
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    ADAPTER = adapter_name
    C = importlib.import_module(adapter_name).components()
    from autolab.paths import REPO_ROOT
    os.chdir(REPO_ROOT)


def fp(a):
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
    return {"sha": hashlib.sha256(a.tobytes()).hexdigest()[:20], "shape": list(a.shape),
            "sum": float(a.sum()) if a.size else 0.0}


def outcome(r):
    return {k: (float(r[k]) if isinstance(r[k], (float, np.floating)) else
                int(r[k]) if isinstance(r[k], (bool, np.bool_, int, np.integer)) else r[k])
            for k in ("net_utility", "n_measure", "committed", "hit_target")}


def gate_theta(tag):
    return json.load(open(os.path.join(C["gate_weights_dir"], f"gate_weights_{tag}.json")))["theta"]


# --------------------------------------------------------------- agent factory --
def make_agent(spec):
    """spec -> fresh policy object. Every agent the repo benchmarks."""
    kind, kw = spec
    if kind == "ei": return C["EIPolicy"]()
    if kind == "mcts": return C["BeliefMCTS"](**kw)
    if kind == "voi_rule": return C["VOIRulePolicy"]()
    if kind == "gate": return C["GatePolicy"](theta=gate_theta(kw["tag"]))
    if kind == "fs": return C["ForwardSearchPolicy"](**kw)
    if kind == "ss": return C["SparseSamplingPolicy"](**kw)
    if kind == "ds": return C["DespotPolicy"](**kw)
    if kind == "gs": return C["GapSearchPolicy"](**kw)
    if kind == "picker": return C["PickerPolicy"](**kw)
    if kind == "robust": return C["robustness"].make_agent(kw["name"])
    if kind == "trade": return C["trade"].make(kw["name"])
    if kind == "cem": return C["cem"].make_policy(kw["params"])
    if kind == "learned_stop": return C["rl_deploy"].LearnedStopPolicy(path=os.path.join(C["rl_models_dir"], kw["file"]))
    raise ValueError(kind)


AGENTS = [("ei", {}), ("mcts", {"n_sims": 200}), ("voi_rule", {})]
AGENTS += [("gate", {"tag": t}) for t in ("easy", "easy_voi", "hard", "hard_voi")]
AGENTS += [("fs", {"depth": d}) for d in (1, 2, 3)] + [("fs", {"depth": d, "picker": "ei"}) for d in (2, 3)]
AGENTS += [("ss", {"depth": 2, "n_samples": 10}), ("ss", {"depth": 3, "n_samples": 5}),
           ("ss", {"depth": 2, "n_samples": 10, "picker": "ei"}), ("ss", {"depth": 3, "n_samples": 5, "picker": "ei"}),
           ("ss", {"depth": 2, "n_samples": 3})]
AGENTS += [("ds", {"depth": 2}), ("ds", {"depth": 3}), ("ds", {"depth": 2, "picker": "ei"}),
           ("ds", {"depth": 3, "picker": "ei"}), ("ds", {"depth": 3, "n_particles": 100, "min_particles": 8})]
AGENTS += [("gs", {"depth": 3, "k_max": 30}), ("gs", {"depth": 3, "k_max": 30, "picker": "ei"}),
           ("gs", {"depth": 6, "k_max": 60})]
AGENTS += [("picker", {"stop": s, "picker": p}) for s in ("never", "voi", "mcts")
           for p in ("ei", "greedy", "quantile", "ucb1", "thompson")] + [("picker", {"stop": "mcts", "picker": "mcts"})]
AGENTS += [("robust", {"name": n}) for n in ("ei", "mcts", "voi_rule", "gate", "fs2_ei", "ds3_ei", "bc_mcts")]
AGENTS += [("learned_stop", {"file": f}) for f in ("bc_voi.json", "bc_mcts.json", "batch_q.json", "fitted_q.json")]


def trade_agents():
    return [("trade", {"name": n}) for n in C["trade"].policy_names()]


def cem_agents():
    out = [("cem", {"params": C["cem"].DEFAULT})]
    for k in ("real", "synthetic"):
        p = os.path.join(C["cem_results_dir"], f"cem_best_{k}.json")
        out.append(("cem", {"params": json.load(open(p))["params"]}))
    return out


# --------------------------------------------------------------------- probes --
def probe_campaign(args):
    """One campaign through the generic runner (policy object; agent assumes the world's config)."""
    spec, ds, seed, cfg_kw, assumed_kw = args
    pool = C["load_pool"](ds)
    r = C["run_mismatched"](pool, C["TaskConfig"](**cfg_kw), C["TaskConfig"](**assumed_kw), make_agent(spec), seed)
    return outcome(r)


def probe_runner_by_name(args):
    """run_episode, called by agent name (the path every old benchmark used)."""
    name, kw, ds, seed, cfg_kw = args
    return outcome(C["runner_run_episode"](C["load_pool"](ds), C["TaskConfig"](**cfg_kw), name, seed, kw))


# the datasets the snapshot was recorded on (AgNP was added later and has no golden values)
ORIGINAL_DATASETS = ("p3ht", "perovskite", "crossed_barrel")


def probe_datasets(_):
    out = {}
    for ds in ORIGINAL_DATASETS:
        p = C["load_pool"](ds)
        out[ds] = {"X": fp(p.X), "f": fp(p.f), "replicate_sd": float(p.replicate_sd), "K": int(p.K),
                   "names": list(p.feature_names)}
    return out


def probe_raw_data(_):
    dfs = C["raw_data"].load_data()
    out = []
    for df in dfs:
        tr, te = C["raw_data"].split_data(df)
        out.append({"cols": list(df.columns), "values": fp(df.to_numpy(float)),
                    "train_idx": fp(np.sort(tr.index.to_numpy())), "test_idx": fp(np.sort(te.index.to_numpy()))})
    return out


def probe_synthetic(_):
    out = []
    for seed in range(6):
        for hard in (False, True):
            p = C["synthetic_pool"](np.random.default_rng([seed, 0]), hard)
            out.append({"X": fp(p.X), "f": fp(p.f), "sd": float(p.replicate_sd)})
    return out


def probe_gate_training(_):
    theta = gate_theta("hard_voi")
    batch = [C["rollout"]((theta, 1_000_000 + s, bool(s % 2))) for s in range(6)]
    eps = [{k: fp(v) if isinstance(v, np.ndarray) else float(v) for k, v in ep.items()} for ep in batch]
    return {"episodes": eps, "gradient": fp(C["gate_gradient"](np.asarray(theta), batch))}


def _small_abstraction():
    m = C["AgentModel"].from_task(C["LabTask"](C["load_pool"]("p3ht"), C["TaskConfig"]()))
    return C["abstraction"].DiscretePOMDP(C["abstraction"].params_from_model(m, n_slots=3, horizon=4))


def probe_offline_solver(method):
    P = _small_abstraction()
    vf, info = C["solvers"].solve(P, method, n_points=40, n_seed=8, search_starts=6, tri_m=3)
    B = C["solvers"].sample_beliefs(P, 12, np.random.default_rng(5))
    return {"values": [float(v) for v in vf.values(B)], "size": int(info["size"])}


def probe_offline_solver_misc(_):
    P = _small_abstraction()
    F = C["triangulation"].Freudenthal(8, 3)
    ids, lam = F.weights(np.random.default_rng(2).dirichlet(np.ones(8), 50))
    return {"T": fp(P.T), "O": fp(P.O), "R": fp(P.R), "freud_ids": fp(ids), "freud_lam": fp(lam),
            "best_action": [C["abstraction"].best_action(q) for q in ([0.1, 0.3, 0.3 - 1e-16], [0.5, 0.2], [-np.inf, 0.0])]}


def probe_solver_policy(args):
    method, ds, seed = args
    P = _small_abstraction()
    vf, _ = C["solvers"].solve(P, method, n_points=40, n_seed=8, search_starts=6, tri_m=3)
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as fh:
        pickle.dump((P.p, vf), fh)
    try:
        pol = C["solver_policy"].OfflinePOMDPPolicy(path=fh.name)
        r = C["run_mismatched"](C["load_pool"](ds), C["TaskConfig"](), C["TaskConfig"](), pol, seed)
    finally:
        os.unlink(fh.name)
    return outcome(r)


def probe_rl_logging(_):
    rows = []
    for i, (name, eps) in enumerate([("ei", 0.1), ("voi_rule", 0.1), ("gate", 0.1), ("gate_greedy", 0.0),
                                     ("hazard_0.05", 0.0), ("mcts", 0.1)]):
        for j in range(2):
            tr, me, ca = C["rl_logger"].run_campaign((name, eps, 9_100_000 + 100 * i + j, len(rows)))
            rows.append({"tr": fp(pd.DataFrame(tr).drop(columns=["behavior"]).to_numpy(float)),
                         "me": fp(pd.DataFrame(me).fillna(-999).to_numpy(float)),
                         "ca": {k: (float(v) if isinstance(v, (float, np.floating)) else v)
                                for k, v in ca.items() if k != "behavior"}})
    return rows


def _small_log():
    out = [C["rl_logger"].run_campaign((name, eps, 9_200_000 + 100 * i + j, 10 * i + j))
           for i, (name, eps) in enumerate([("voi_rule", 0.1), ("gate", 0.1), ("hazard_0.1", 0.0), ("ei", 0.1)])
           for j in range(8)]
    tr = pd.DataFrame([r for t, _, _ in out for r in t])
    me = pd.DataFrame([r for _, m, _ in out for r in m])
    ca = pd.DataFrame([c for _, _, c in out])
    return tr, me, ca


def probe_rl_learning(_):
    M, ope = C["rl_methods"], C["rl_ope"]
    tr, me, ca = _small_log()
    res = {}
    for name, pol in (("always", ope.always_continue), ("voi", ope.voi_rule), ("gate", ope.gate(gate_theta("hard_voi")))):
        r = ope.evaluate(tr, ca, pol)
        res[f"ope_{name}"] = [r.ordinary, r.weighted, r.per_decision, r.ess, r.se_ordinary]
    Phi, y = M.expert_labels(tr, "voi_rule", 0.1)
    res["bc"] = fp(M.BehavioralCloning().fit(Phi, y).theta)
    res["fitted_q"] = fp(M.FittedQ(n_iter=8).fit(tr).theta)
    res["batch_q"] = fp(M.BatchQLearning(n_updates=1500).fit(tr).theta)
    for kind in ("mle", "bayes_mean", "bayes_pess"):
        e = M.estimate_reading_model(me, ca, 0.4, kind)
        res[kind] = [e["fail_prob"], e["p_high_good"], e["p_high_bad"]]
    return res


def probe_learned_model_policy(args):
    kind, mode, ds, seed = args
    mb = C["rl_model_based"]
    tr, me, ca = _small_log()
    with tempfile.TemporaryDirectory() as d:
        mb.MODELS = d
        mb._CACHE.clear()
        for band in range(len(mb.band_centers())):
            mb.solve_one((me, ca, band, kind, "fast_lower"))
        pol = mb.LearnedModelPolicy(kind=kind, mode=mode, method="fast_lower")
        r = C["run_mismatched"](C["load_pool"](ds), C["TaskConfig"](), C["TaskConfig"](), pol, seed)
        mb._CACHE.clear()
    return outcome(r)


def probe_planner_internals(_):
    pool = C["load_pool"]("crossed_barrel")
    task = C["LabTask"](pool, C["TaskConfig"]())
    rng = np.random.default_rng(0)
    st = C["AgentState"](pool.X, C["AgentModel"].from_task(task), np.random.default_rng(0))
    for k in rng.choice(pool.K, 8, replace=False):
        st.observe(int(k), *task.measure(int(k), rng))
    S = C["ForwardSearchPolicy"]().working_set(st)
    mu, Sig, av = st.belief.mu[S], st.belief.Sigma[np.ix_(S, S)], st.measurable()[S]
    m = st.model
    fs = C["ForwardSearch"](m, n_actions=3)
    ss = C["SparseSampling"](m, np.random.default_rng(1), n_samples=6, n_actions=3)
    L = np.linalg.cholesky(Sig + 1e-9 * np.eye(len(S)))
    r2 = np.random.default_rng(2)
    F, Phi = mu + r2.standard_normal((20, len(S))) @ L.T, r2.random((20, 2, 3))
    dt = C["Despot"](m, F, Phi, 3, 3, 4)
    gs = C["GapSearch"](m)
    ks = [int(k) for k in fs.actions(mu, Sig, av)]
    return {"fs_U": [fs.value(mu, Sig, av, d) for d in (0, 1, 2)], "fs_q": [fs.q(mu, Sig, av, k, 2) for k in ks],
            "ss_q": [ss.q(mu, Sig, av, k, 2) for k in ks],
            "ds_q": [dt.q_particles(mu, Sig, av, np.arange(20), k, 0, 2) for k in ks],
            "gs_bounds": [gs.lower(mu, np.diag(Sig)), gs.upper(mu, Sig), gs.p_any_bound(mu, Sig)],
            "gs_plan": list(map(lambda x: None if x is None else int(x), [gs.plan(mu, Sig, av, 3, 10)[0]])),
            "voi_ratio": C["voi_ratio"](st), "features": fp(C["features"](st, 8)),
            "picker_scores": {p: fp(np.where(np.isinf(s := C["picker_scores"](st, p, np.random.default_rng(3))), -1e300, s))
                              for p in ("greedy", "quantile", "ucb1", "thompson")}}


def probe_stats(_):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"dataset": np.repeat(["a", "b"], 40), "policy": np.tile(np.repeat(["ei", "mcts"], 20), 2),
                       "seed": np.tile(np.arange(20), 4), "net_utility": rng.normal(size=80),
                       "frac_oracle": rng.normal(size=80), "hit_target": rng.random(80) > 0.5,
                       "committed": rng.random(80) > 0.3, "regret": rng.random(80), "spend": rng.random(80),
                       "n_measure": rng.integers(3, 50, 80), "wall_time": rng.random(80)})
    s = C["summarize"](df)
    d = C["paired_difference"](df, "mcts", "ei")
    pts = pd.DataFrame(dict(n_measure=[10, 20, 15, 30, 12], hit_target=[0.5, 0.6, 0.4, 0.6, 0.55]))
    return {"summary": fp(s.select_dtypes("number").to_numpy(float)), "paired": fp(d[["diff", "se", "z"]].to_numpy(float)),
            "pareto": [bool(x) for x in C["trade"].pareto(pts)]}


def probe_cem(_):
    cem = C["cem"]
    target = np.array([1.0, -2.0, 0.5])
    noise = np.random.default_rng(1)
    mu, Sig = cem.cross_entropy(lambda Z, it: -((Z - target) ** 2).sum(1) + 0.01 * noise.standard_normal(len(Z)),
                                np.zeros(3), np.eye(3) * 4, 6, 20, 5, np.random.default_rng(0))
    return {"mu": fp(mu), "Sigma": fp(Sig), "roundtrip": cem.to_params(cem.to_z(cem.DEFAULT)),
            "campaigns": [list(map(str, c)) for c in cem.campaigns_for("real", 2, 6, 10_000, *(
                [ORIGINAL_DATASETS] if "datasets" in inspect.signature(cem.campaigns_for).parameters else []))]}


# ------------------------------------------------------------------ the plan --
def plan():
    DS = list(ORIGINAL_DATASETS)
    jobs = []                                                   # (key, function, args)
    for spec in AGENTS + trade_agents() + cem_agents():
        slow = spec[0] in ("mcts", "cem") or (spec[0] == "picker" and spec[1]["stop"] == "mcts") or \
            (spec[0] == "trade" and spec[1]["name"].startswith("mcts")) or (spec[0] == "robust" and spec[1]["name"] == "mcts")
        for ds in DS:
            for seed in ((0,) if slow else (0, 1)):
                jobs.append((f"campaign|{json.dumps(spec, sort_keys=True)}|{ds}|{seed}", "probe_campaign",
                             (spec, ds, seed, {}, {})))
    for cond, (true_kw, assumed_kw) in C["robustness"].CONDITIONS.items():
        for spec in (("voi_rule", {}), ("ei", {})):
            for ds in DS:
                jobs.append((f"robust|{cond}|{spec[0]}|{ds}", "probe_campaign", (spec, ds, 0, true_kw, assumed_kw)))
    nocost = {"cost": 1e-9, "budget": 50 * 1e-9}
    for name, kw in (("ei", {}), ("mcts", {"n_sims": 200})):
        for ds in DS:
            jobs.append((f"runner|{name}|{ds}|default", "probe_runner_by_name", (name, kw, ds, 0, {})))
            jobs.append((f"runner|{name}|{ds}|nocost", "probe_runner_by_name", (name, kw, ds, 0, nocost)))
    for method in C["solvers"].ALL_METHODS:
        jobs.append((f"solver|{method}", "probe_offline_solver", method))
        for ds in DS:
            jobs.append((f"solver_policy|{method}|{ds}", "probe_solver_policy", (method, ds, 0)))
    for kind in ("mle", "bayes_mean", "bayes_pess"):
        for mode in ("stop_only", "full"):
            jobs.append((f"learned_model|{kind}|{mode}", "probe_learned_model_policy", (kind, mode, "p3ht", 0)))
    for key in ("datasets", "raw_data", "synthetic", "gate_training", "offline_solver_misc", "rl_logging",
                "rl_learning", "planner_internals", "stats", "cem"):
        jobs.append((key, f"probe_{key}", None))
    return jobs


def run_job(job):
    key, fn, args = job
    return key, globals()[fn](args)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="adapter")
    ap.add_argument("--out")
    ap.add_argument("--check", nargs="?", const=os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden.json"))
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    init(a.adapter)
    jobs = plan()
    jobs.sort(key=lambda j: not any(s in j[0] for s in ('"mcts"', '"cem"', '"stop": "mcts"', "mcts_", "rl_logging")))
    print(f"{len(jobs)} probes", flush=True)
    with mp.get_context("fork").Pool(a.workers, initializer=init, initargs=(a.adapter,)) as pool:
        results = dict(pool.imap_unordered(run_job, jobs, chunksize=1))
    blob = json.loads(json.dumps(results, sort_keys=True, default=float))
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(blob, fh, sort_keys=True, indent=0)
        print(f"wrote {a.out}: {len(blob)} probes")
    if a.check:
        ref = json.load(open(a.check))
        missing = sorted(set(ref) - set(blob))
        extra = sorted(set(blob) - set(ref))
        diff = sorted(k for k in set(ref) & set(blob) if ref[k] != blob[k])
        print(f"checked {len(ref)} probes: {len(ref) - len(missing) - len(diff)} identical, "
              f"{len(diff)} different, {len(missing)} missing, {len(extra)} new")
        for k in diff[:20]:
            print("  DIFF", k)
        for k in missing[:20]:
            print("  MISSING", k)
        sys.exit(1 if (diff or missing) else 0)
