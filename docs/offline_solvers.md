# Chapter 21: offline POMDP solvers

*Author: Antonio. Code: `src/autolab/agents/offline_solvers/`; runners: `experiments/offline_solvers_solve.py` (solve) and `experiments/offline_solvers.py` (benchmark).*

Benchmarks the nine offline belief-state planning methods from ch. 21 against GP-EI, MCTS
and the one-step rule, on 250 paired seeds.

| Method | Kind |
|---|---|
| Fully observable value approximation (QMDP) | upper bound |
| Fast informed bound (FIB) | upper bound |
| Fast lower bound (blind lower bound) | lower bound |
| Point-based value iteration (PBVI) | lower bound |
| Randomized point-based value iteration (Perseus) | lower bound |
| Sawtooth upper bound | upper bound |
| Point selection (exploratory belief expansion, then PBVI) | lower bound |
| Sawtooth heuristic search | lower + upper bound (policy from the lower) |
| Triangulated value functions (Freudenthal) | interpolation |

## Why an abstraction

These are offline solvers for **discrete** POMDPs: they need the state space written down
as matrices. Keira's POMDP has a continuous hidden state (the true score of each of up to
600 candidates), so they cannot be run on it directly. `abstraction.py` builds a small
discrete POMDP that keeps the decision that matters (keep measuring, commit, or give up):

- **slots:** 4 shortlisted candidates
- **state:** experiments still affordable h ∈ {0..10} (fully observed) × which slots truly
  meet spec (2⁴), plus a terminal state: **177 states**
- **actions:** measure(i), commit(i), abandon: **9 actions**
- **observations:** fail / reading below spec / reading above spec: **3 observations**
- **rewards:** Keira's costs: −0.01 per experiment, payoff 1 for a candidate that meets
  spec, −0.1 to commit

The reading probabilities come only from what Keira's agent knows (noise, outlier and
failure rates, the spec threshold). A "near miss" slot is modeled as a score between the
75th percentile and the spec.

Each method is **solved once per dataset, offline**. Online, every decision maps the
current GP belief onto the abstraction (top 2 commit candidates + top 2 untested
candidates by P(meets spec), slots treated as independent), and takes the one-step
lookahead action on that method's value function. So the nine methods differ only in how
they approximate the value function.

## Results on the abstraction itself (`results/offline_solvers/solver_summary.txt`, `results/offline_solvers/figures/solvers.png`)

- **Every solver is correct on a POMDP small enough to solve exactly** (`tests/test_offline_solvers.py`): upper
  bounds sit above the exact value, lower bounds below it. PBVI, Perseus, point selection
  and sawtooth search land within ~0.003 of it.
- **QMDP and FIB are identical here.** FIB only improves on QMDP when transitions are
  random, and in this problem they are deterministic. *Their different rows in the
  simulator table below are tie-breaking noise, not a real difference.* The policies'
  top actions were often exactly tied, and plain `argmax` broke the ties by 1e-16
  roundoff (outcomes differed on 148–167 of 250 seeds per dataset, never significantly).
  Ties now break deterministically (`abstraction.best_action`), and a test checks that
  the two play identical campaigns; the table is pending a rerun.
- **The sawtooth bound is a little looser than FIB at the test beliefs:** away from its
  sampled points it falls back on interpolating the corner values, which is looser than FIB.
- **Lower-bound methods make the better policies.** Their lookahead policies earn
  0.58–0.65 on the abstraction, vs 0.51–0.62 for the upper-bound and triangulated methods,
  which overvalue experimenting.
- Offline cost: under 25 s per method per dataset.

## Results in Keira's simulator (`results/offline_solvers/benchmark_summary.txt`, `results/offline_solvers/figures/benchmark.png`)

Net utility, 250 paired seeds (± ≈ 0.03):

| | P3HT | Perovskite | Crossed barrel |
|---|---|---|---|
| GP-EI (baseline) | −0.05 | −0.44 | 0.20 |
| MCTS | 0.28 | −0.08 | 0.29 |
| One-step rule | **0.39** | −0.06 | 0.30 |
| QMDP | 0.04 | −0.13 | 0.29 |
| Fast informed bound | 0.08 | −0.11 | 0.30 |
| Fast lower bound (blind) | **0.38** | **−0.05** | 0.19 |
| PBVI | 0.04 | −0.06 | 0.28 |
| Randomized PBVI | 0.06 | −0.07 | 0.23 |
| Sawtooth upper bound | 0.02 | −0.16 | 0.27 |
| Point selection + PBVI | 0.06 | −0.06 | 0.28 |
| Sawtooth heuristic search | 0.06 | −0.08 | **0.33** |
| Triangulated | 0.02 | −0.16 | 0.27 |

- **Every method beats GP-EI on P3HT and Perovskite** (z from 1.9 to 22). On Crossed
  barrel, all but the blind lower bound beat it.
- **Perovskite:** the lower-bound methods (blind, PBVI, point selection, Perseus, sawtooth
  search) tie MCTS and the one-step rule. All give up early, after 6–9 experiments. The
  upper-bound methods keep experimenting and do significantly worse (z ≤ −2).
- **Crossed barrel:** most methods tie MCTS and the one-step rule. Sawtooth heuristic
  search scores highest (0.33), but not significantly (z = 0.8 vs MCTS).
- **P3HT is the failure case:** every method except the blind lower bound runs 35–43
  experiments and nets ~0.05, far below MCTS (0.28) and the one-step rule (0.39), at
  z ≈ −5 to −9. The blind lower bound stops after ~12 experiments and ties the one-step
  rule. It is the only lookahead that does not count on future experiments.

**Cause of the P3HT failure.** The original guess was a miscalibrated reading model.
[offline RL](offline_rl.md) later re-estimated the reading model from logged data
and the failure stayed, so the more likely cause is the abstraction's structure: slots
treated as independent, and the shortlist refilled with a fresh contender after every
reading, so the model always sees one more experiment worth running.

**Overall:** solving a discrete abstraction offline is fast and gives valid bounds, but no
method beats the one-step rule, which needs no solver. The lower-bound methods (the ones
pessimistic about future information) transfer best to the real simulator.

## Files

| File | What it is |
|---|---|
| `src/autolab/agents/offline_solvers/abstraction.py` | the discrete POMDP, belief mapping and the deterministic tie-break |
| `src/autolab/agents/offline_solvers/solvers.py` | the nine methods |
| `src/autolab/agents/offline_solvers/triangulation.py` | Freudenthal triangulation |
| `src/autolab/agents/offline_solvers/policy.py` | solved value function → policy in the simulator |
| `experiments/offline_solvers_solve.py` | offline solves and the abstraction-level benchmark (writes `results/offline_solvers/solved/`, git-ignored, ~1 min) |
| `experiments/offline_solvers.py` | end-to-end benchmark |
| `experiments/plots/offline_solvers.py` | both figures |
| `tests/test_offline_solvers.py` | correctness tests |
