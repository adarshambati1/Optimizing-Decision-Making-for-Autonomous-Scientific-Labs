# Raw learned gate (side experiment)

**Question.** The learned gate in the main table reads hand-designed inputs computed from the
task's payoff model, and one version even reads our VOI ratio. Can a learner find good stopping
from the GP belief alone?

This is a side experiment, not part of the main results. It changes nothing in the main experiment (`results_fail05/`,
`paper_figures/`, the catalogue, the leaderboard or the headline).

## The agent

Code: `src/autolab/agents/raw_gate.py`. GP-EI picks experiments; a small neural net decides
whether to continue. On stop, the shared terminal rule commits to the best candidate or
abandons, as for every stopping rule.

**Input: a top-10 belief summary (33 numbers).**

| Input | Meaning |
|---|---|
| constant 1 | lets the network learn a default lean |
| budget left | fraction of the 50-experiment budget remaining |
| noise level | standard deviation of one reading |
| for each of the top 10 candidates by UCB: μ − τ | predicted score minus the spec threshold |
| … σ | GP uncertainty |
| … tested | 1 if already measured |

It never sees the payoff, the commit cost, the experiment cost or anything computed from them.

**Network:** 33 → 16 tanh → 1, giving P(continue). Evaluated greedily (continue if p > 0.5).

**Training:** likelihood-ratio policy gradient with reward-to-go and baseline subtraction
(ADM 11.3–11.5) and Adam steps. The baseline is the value of stopping now; the policy never sees
it. 120 iterations × 280 campaigns on the hard synthetic GP labs, the same training labs as the
learned gate. The weights are the average of the last 10 iterates.

## Same setup as the other agents

- Same simulator and task: `run_episode`, default `TaskConfig` with 5% failures, the same as
  `results_fail05/`.
- Same 4 datasets and seeds 0–249, paired with every agent in `results_fail05/leaderboard/`.
  The untrained gate reproduces GP-EI campaign for campaign (the pairing check).
- Tests: `tests/test_raw_gate.py`. They check backprop against finite differences, that
  changing the payoff and costs leaves the inputs unchanged, and the rollout shapes.

## Results (5% failures, Matern-5/2)

Real datasets, 4 × 250 paired seeds (`results_fail05/summary.txt` here):

| Agent | P3HT/CNT | Perovskite | Crossed barrel | AgNP | Mean | Experiments |
|---|---|---|---|---|---|---|
| One-step VOI rule (ours) | 0.372 | −0.033 | 0.265 | 0.505 | **0.277** | 12.6 |
| **Raw learned gate** | 0.375 | −0.274 | 0.340 | 0.591 | 0.258 | 21.3 |
| Learned gate (hand features) | 0.362 | −0.314 | 0.351 | 0.612 | 0.253 | 22.0 |
| Learned gate + VOI input | 0.359 | −0.338 | 0.349 | 0.624 | 0.249 | 24.1 |
| GP-EI (never stops) | 0.005 | −0.464 | 0.208 | 0.292 | 0.010 | 50.0 |

- **Raw learned gate − VOI rule:** −0.019 (z −1.7), not significant.
- **Raw learned gate − hand-feature gates:** +0.005 and +0.009, a tie.
- **Raw learned gate − GP-EI:** +0.248 (z +17.0).

Held-out synthetic labs (1,000 hard labs never used in training):

| Agent | Mean net utility |
|---|---|
| Raw learned gate | **+0.261** |
| One-step VOI rule | +0.213 |
| GP-EI | +0.059 |

Raw learned gate − VOI rule: **+0.048 (z +3.3)**.

## What it says

1. **Learning works where it was trained.** From the belief alone, the gate beats the one-step
   rule on its own kind of lab.
2. **It does not learn to quit hopeless real labs.** It loses badly on Perovskite (−0.274 vs
   −0.033), runs about 21 experiments where the rule runs 13, and wins on Crossed barrel and AgNP.
3. **Hand-designed utility features did not help.** It ties the gates that were given them.
4. **The VOI rule needs no training.** It computes the value of the next experiment from the
   lab's own payoff and cost.

At 10% failures the pattern was the same, and the gap to the VOI rule was larger: −0.035
(z −3.0).
