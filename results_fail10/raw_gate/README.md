# Raw-belief learned gate (no utility-derived inputs)

**Question.** The learned gate in the main table reads hand-designed inputs computed from the
task's payoff model, including our VOI ratio itself. Can a learner find good stopping from the
raw GP belief alone?

**Agent** (`src/autolab/agents/raw_gate.py`). GP-EI picks; a small neural net decides whether
to continue. It sees 33 numbers:
- for the top 10 candidates by UCB: predicted score minus the spec threshold, uncertainty,
  and whether it has been tested;
- the fraction of the budget left, the reading-noise level and a constant.

It never sees the payoff, the commit cost or the experiment cost.
- **Network:** one hidden layer of 16 tanh units.
- **Training:** likelihood-ratio policy gradient with reward-to-go and baseline subtraction
  (ADM 11.3–11.5) and Adam steps. 120 iterations × 280 campaigns on the same hard synthetic GP
  labs as the learned gate.

The agent is separate from every other study. It is not in the agent catalogue, so the
leaderboard and headline do not include it.

**Run.** `AUTOLAB_RESULTS=results_fail10 python experiments/raw_gate.py`, about 10 minutes.
Matern-5/2, 10% failures, same paired seeds as the leaderboard.

## Results

Real datasets, 4 × 250 paired seeds:

| Agent | P3HT/CNT | Perovskite | Crossed barrel | AgNP | Mean | Experiments |
|---|---|---|---|---|---|---|
| One-step VOI rule (ours) | 0.385 | −0.058 | 0.295 | 0.487 | **0.277** | 13.0 |
| Learned gate (hand features) | 0.363 | −0.325 | 0.367 | 0.583 | 0.247 | 22.0 |
| **Raw-belief gate** | 0.335 | −0.264 | 0.341 | 0.559 | 0.243 | 20.5 |
| Learned gate + VOI input | 0.319 | −0.375 | 0.384 | 0.604 | 0.233 | 25.2 |
| GP-EI (never stops) | −0.006 | −0.450 | 0.213 | 0.296 | 0.013 | 50.0 |

The learned gates use the 7-input (`gate_hard`) and 8-input (`gate_hard_voi`) versions.

- **Raw gate − VOI rule:** −0.035 (z −3.0).
- **Raw gate − learned gates:** within ±0.01, a tie.
- **Raw gate − GP-EI:** +0.229 (z +14.3).

Held-out synthetic labs (1,000 hard labs never used in training):

| Agent | Mean net utility |
|---|---|
| Raw-belief gate | **+0.257** |
| One-step VOI rule | +0.196 |
| GP-EI | +0.048 |

Raw gate − VOI rule: **+0.061 (z +4.3)**.

## What it says

1. **Learning works where it was trained.** From the raw belief alone, the gate beats the
   one-step VOI rule on its own kind of lab. It can see value beyond one step, which the
   myopic rule cannot.
2. **It does not transfer to the real labs.** On the real datasets it loses to the VOI rule
   and still fails on Perovskite (−0.264 vs −0.058). It runs 20 experiments where the rule
   runs 13.
3. **Hand-designed utility features did not help.** The raw gate ties the gates that were given
   them, including the one given our VOI ratio.
4. **The VOI rule needs no training and no training distribution.** It computes the value of
   the next experiment from the lab's own payoff and cost, so it carries over to labs unlike
   anything a learner has seen.
