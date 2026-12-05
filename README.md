# Optimizing Decision Making for Autonomous Scientific Labs

CS 238 final project (Adarsh Ambati, Keira Cornwell, Antonio Noyola). We model an
autonomous materials lab as a POMDP and compare decision-making methods from
*Algorithms for Decision Making* (Kochenderfer, Wheeler & Wray; free at
<https://algorithmsbook.com/files/dm.pdf>) on four real datasets from Liang et al. (2021).

**The problem.** Each campaign looks for one material that meets spec (the top 5% of a
pool). The agent runs noisy experiments that sometimes fail or give outlier readings, keeps
a Gaussian-process belief over every candidate's true score, and at each step either
measures another candidate or stops. Stopping means committing to the best candidate or
abandoning the campaign. The score is **net utility**: 1 if the committed candidate truly
meets spec, minus 0.1 to commit, minus 0.01 per experiment, up to 50 experiments. The real
datasets are P3HT/CNT, Perovskite, Crossed barrel and AgNP. AgNP was added after the saved
results were made, so those cover only the first three; the pending rerun includes it.
AutoAM, the fifth dataset in `data/`, is left out: it has no repeated measurements to
set the noise level from.

**How everything is compared.** Every agent runs in the same simulator with the same task,
on the same random seeds (250 per dataset in most studies). So every comparison is
**paired**: same pools, same noise, same failures. Differences are reported with a paired
z-score; |z| ≥ 2 is treated as significant.

## Setup

```bash
conda env create -f environment.yml && conda activate autolab   # the pinned reference environment
pip install -e . --no-build-isolation                           # once, from the repo root
```

That makes the code importable as `autolab` from anywhere. Any recent numpy, scipy, pandas
and matplotlib work. `environment.yml` pins the exact versions the golden snapshot was
recorded with; the snapshot test is skipped, with a message, in any other environment,
because other library versions change results at the level of floating-point rounding. The
LLM agent also needs `pip install -e ".[llm]"` for anthropic and pydantic.

Any agent can be built by name, with settings that override its preset:
`make_policy("ss2", n_samples=100)`. A setting the agent does not use raises `TypeError`.

## Layout

```
src/autolab/              the package (all reusable code)
  sim/                    the POMDP simulator: datasets, GP belief, the lab task, the episode runner
  agents/                 every decision maker; registry.make_policy builds any of them by name
  analysis/               parallel campaign runner, paired statistics, plot style
  studies/                definitions of the robustness and trade studies
  tuning.py               the cross-entropy method (ch. 10)
  paths.py                where data/ and results/ live
experiments/              one script per study (+ plots/), run from anywhere
results/<study>/          each study's CSVs, summaries and figures
docs/<study>.md           write-up of each of Antonio's studies; docs/simulator_changes.md
tests/                    every test, including a golden snapshot of exact behavior
data/                     the five dataset CSVs
benchmarking_model/       clone of the paper's repository (untouched)
```

## Studies

| Study | Author | Book | Run | Headline result |
|---|---|---|---|---|
| **Baselines**: GP-EI vs. MCTS | Keira | ch. 9, 22.5 | `experiments/baselines.py` | MCTS beats GP-EI by stopping early (or giving up on Perovskite); GP-EI always spends the full budget |
| **Learned stopping gate** and the **one-step value-of-information rule** | Adarsh | ch. 11–12 | `experiments/gate_train.py`, `gate_benchmark.py`, `gate_diagnose.py` | A simple one-step rule ties or beats MCTS. Gates trained on made-up pools beat GP-EI but fail on Perovskite, because the made-up pools lack hopeless campaigns |
| **No-cost experiments** | Adarsh | ch. 22.5 | `experiments/no_cost.py` | With free experiments, MCTS's advantage disappears: it came from saving experiment costs |
| **LLM agent** | Adarsh | none | `experiments/llm.py` | A pilot (5 seeds): Claude learns to stop early; too few seeds to conclude |
| **Offline POMDP solvers** ([docs](docs/offline_solvers.md)) | Antonio | ch. 21 | `experiments/offline_solvers_solve.py`, `offline_solvers.py` | Valid bounds in seconds, but no solver beats the one-step rule; 8 of 9 fail on P3HT by over-experimenting |
| **Offline RL** ([docs](docs/offline_rl.md)) | Antonio | 16–18, A.14 | `experiments/offline_rl_log.py`, `offline_rl_train.py`, `offline_rl_benchmark.py` | Cloning MCTS beats MCTS on Crossed barrel; batch Q-learning inherits the gate's Perovskite failure; importance sampling is unreliable over long campaigns |
| **Online belief planning** ([docs](docs/online_planning.md)) | Antonio | ch. 22 | `experiments/online_planning.py` | Looking further ahead than one step barely helps; sparse sampling over-experiments |
| **Exploration strategies** ([docs](docs/exploration.md)) | Antonio | 15.3–15.4 | `experiments/exploration.py` | None beats GP-EI as the way to pick the experiment |
| **Robustness and trade analysis** ([docs](docs/validation.md)) | Antonio | 14.3–14.4 | `experiments/robustness.py`, `trade.py` | The simple planners are the most robust; adaptive stopping beats any fixed budget |
| **Tuning MCTS** ([docs](docs/tuning.md)) | Antonio | 10.4 | `experiments/tune_mcts.py` | Tuning does not significantly improve MCTS; its defaults sit on a flat optimum |
| **Information audit** ([docs](docs/information_audit.md)) | Antonio | none | `experiments/information_audit.py` | No agent is held back by information we withhold; the offline solvers and model-based agents have the default costs built in, which matters for a sweep |
| **Leaderboard** | Antonio | all | `experiments/leaderboard.py` | Every agent (59, from `autolab.agents.catalogue`) on the four datasets, default settings, 250 paired seeds. Results in `results/leaderboard/` (`summary.txt`, `ranking.csv`) |

Each `experiments/` script takes `--seeds` and similar flags, writes to `results/<study>/`,
and has a matching `experiments/plots/<study>.py`.

## What the project shows, across all of it

1. **Deciding *when to stop* is what matters.** Every agent that beats GP-EI does it by
   stopping early, or by giving up on hopeless pools like Perovskite. *Which* experiment to
   run is effectively solved by GP-EI: no exploration strategy from ch. 15 beats it under
   any stopping rule ([exploration](docs/exploration.md)).
2. **The one-step value-of-information rule is very hard to beat.** Deeper lookahead ties it
   on P3HT and Perovskite; the largest consistent gain is +0.04
   ([online planning](docs/online_planning.md)). Offline solvers
   ([ch. 21](docs/offline_solvers.md)), learned models ([offline RL](docs/offline_rl.md))
   and tuned MCTS ([tuning](docs/tuning.md)) don't beat it either. It is also among the most
   robust agents when the world differs from its model ([validation](docs/validation.md)).
3. **Pairing MCTS's stop decision with GP-EI's pick does at least as well as MCTS, but this
   is significant only on Crossed barrel.** The behavioral clone of MCTS's stopping
   decision beats MCTS there (+0.10, z = 2.4) and leans ahead on P3HT (z = 1.6); MCTS
   stopping with GP-EI picking leans the same way (z = 1.8 and 1.1), but it is the policy
   the clone imitates, so the two are not independent. No ch. 22 planner is significantly
   worse when GP-EI picks its experiment.
4. **The right amount of experimenting depends on the pool.** Crossed barrel (600
   candidates) rewards experimenting more; P3HT and Perovskite reward stopping early.
   Sparse sampling's 0.41 on Crossed barrel came from running more experiments, not from
   better planning. Still, adaptive stopping beats every fixed budget, even one tuned per
   dataset.
5. **Learned stopping rules don't transfer well; planners and imitators do.** The gate and
   batch Q-learning, trained on made-up pools, fail on Perovskite. Told the true noise
   level in robustness tests, the learned rules get *worse*, while planners use the
   information correctly.
6. **Overestimating noise is the safer modeling mistake.** Readings noisier than assumed
   hurt everyone (up to −0.55); readings more precise than assumed are mostly harmless.
7. **Two methodological cautions.** Importance-sampling estimates from a log can't replace
   real runs here. The discrete abstraction behind ch. 21 fails on P3HT because of its
   structure, not miscalibration.

## Results status

- **The saved results in `results/` predate three code fixes.** An outside review found five
  issues, all confirmed and fixed (details: [docs/simulator_changes.md](docs/simulator_changes.md)
  for the simulator):
  1. the GP refit order in the simulator. Measured impact on GP-EI, MCTS and the one-step
     rule: every change within noise (|z| ≤ 1.8).
  2. tie-breaking between equivalent ch. 21 solvers
  3. the gap-search upper bound
  4. a leaky train/test split, which was never used and is now disabled in
     `experiments/explore_data.py`
  5. overstated write-up claims
- **A full rerun is pending.** Rankings and conclusions are not expected to change.
- **The repo was reorganized by function** (from per-person folders). A golden snapshot of
  about 580 exact outputs, recorded with the old code, is reproduced bit for bit by the new
  code (`tests/test_golden.py`). 11 of 14 figures regenerate byte-identical to the committed
  files. The other 3 were made on teammates' machines, and match exactly when the old code
  renders them on the same machine.

## Open threads

- **P3HT abstraction failure:** count re-shortlisted candidates as already tested.
- **Sparse sampling:** separate small-sample optimism from modeling outliers.
- **Gap search:** an upper bound that charges for the experiments needed to learn the scores.
- **Bad pickers make the stopping rule run longer**; why is untested.
- **Learned stopping on Perovskite:** train on made-up pools that include hopeless campaigns.
- **Tuning MCTS:** a budget about 10× larger.
- **Optional methods not built:** actor-critic with MCTS (13.4), a particle-filter belief (19.6).
- **Terminology:** "offline RL" can mean offline *planning* (ch. 21) or learning from logged
  data (offline RL study). Say which.

## Tests and reruns

```bash
for t in tests/test_*.py; do python "$t"; done     # 56 tests, about 2 minutes
bash scripts/run_all.sh                            # tests + every study + figures (several hours)
```

Generated files that git ignores, and rebuilds:
- `results/offline_solvers/solved/` (`experiments/offline_solvers_solve.py`, ~1 min)
- `results/offline_rl/data/` (`experiments/offline_rl_log.py`, ~30 s)
- `results/offline_rl/models/*.pkl` (`experiments/offline_rl_train.py`)

Benchmarks check for these files before starting and say which script rebuilds a missing
one. Model files saved before the reorganization still load.

Set `AUTOLAB_RESULTS=/some/folder` to write a run somewhere other than `results/` (for
example a quick smoke test). Studies write only there. Inputs one study takes from another
(the trained gate weights, the MCTS clone) are read from that folder if it has them, and
otherwise from the committed `results/`. The tests never depend on it.
