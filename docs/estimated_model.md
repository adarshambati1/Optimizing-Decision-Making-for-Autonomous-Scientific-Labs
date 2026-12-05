# Agents that estimate the lab instead of being told it

**Question.** Every other study hands each agent the simulator's noise level, failure rate
and outlier rate. A real lab does not know these. Do the results survive when agents must
estimate them from their own readings?

**Answer.** Yes. For every non-learned agent, estimating instead of being told changes the
score by at most 0.03, and no change is significant. Stopping still adds about +0.28 over
never stopping in every arm, and forward search stays the best agent in every arm. One
caution: within a single campaign the **noise level is barely learnable** from one reading
per material, so in practice "estimated" behaves close to "a fixed guess". The robustness
study ([validation.md](validation.md)) already covers fixed guesses.

Code: `src/autolab/sim/estimate.py` (estimator), `experiments/estimated_model.py`,
`tests/test_estimate.py`. Results: `results/estimated_model/`. 4 datasets × 8 worlds ×
3 arms × 7 agents × **250 paired seeds, the leaderboard's** (161,000 campaigns). With the
true model in the default world, the study reproduces the leaderboard: the same
campaigns are 98–100% identical, and the means agree to within 0.003 (forward search
0.298 vs 0.300, the one-step rule 0.277 vs 0.277).

## Setup

Worlds: the defaults, and one setting moved at a time: reading noise 0.5× / 2× / 4×,
outlier rate 0 / 0.2, failure rate 0 / 0.3 (the robustness study's conditions).

| Arm | What the agent plans with |
|---|---|
| fixed | the default settings, whatever the world is |
| estimated | the defaults as a prior guess, updated from its own readings: failure and outlier rates by Beta posterior means (prior worth 10 and 20 pretend observations); noise variance fitted with the GP hyperparameters at every refit (log-normal prior on the guess, log-sd 1) |
| known | the true world (what every other study does) |

Cost, payoff, target and budget stay given in every arm, because the lab sets them.
Agents and planners are unchanged; they read the current estimates at every decision.
The agents are the headline table's configurations (forward search is `fs2`), plus the
MCTS clone used in the robustness study.

**Fairness** (`tests/test_estimate.py`):
- Every agent starts from the same default guess, never the true values.
- Every agent uses the same estimator with the same priors. Two agents that see the same
  readings get exactly the same estimated model.
- The runner's default path is unchanged.

Three uneven effects remain, by design:
- Agents that stop early collect fewer readings, so their estimates stay nearer the guess.
- The learned agents (gate, MCTS clone) were trained on the default model, so a changing
  estimate feeds them inputs off their training range.
- In the default world the guess is the truth, so the mismatched worlds are the real test.

## Results

Mean net utility, average of the 4 datasets (± ≈ 0.013):

| World | Arm | GP-EI | One-step rule | Pandora | Forward search d2 | MCTS | Gate | MCTS clone |
|---|---|---|---|---|---|---|---|---|
| default | fixed = known | 0.01 | 0.28 | 0.24 | 0.30 | 0.26 | 0.22 | 0.26 |
| | estimated | 0.02 | 0.27 | 0.24 | 0.29 | 0.26 | 0.21 | 0.26 |
| noise 0.5× | fixed | 0.07 | 0.36 | 0.29 | 0.37 | 0.34 | 0.29 | 0.31 |
| | estimated | 0.08 | 0.35 | 0.30 | 0.36 | 0.35 | 0.29 | 0.31 |
| | known | 0.12 | 0.39 | 0.36 | 0.38 | 0.38 | 0.40 | 0.36 |
| noise 2× | fixed | −0.12 | 0.17 | 0.13 | 0.17 | 0.12 | 0.15 | 0.14 |
| | estimated | −0.11 | 0.17 | 0.10 | 0.16 | 0.14 | 0.11 | 0.13 |
| | known | −0.11 | 0.19 | 0.04 | 0.21 | 0.17 | 0.06 | 0.09 |
| noise 4× | fixed | −0.33 | 0.01 | −0.04 | −0.01 | −0.01 | −0.03 | −0.02 |
| | estimated | −0.30 | 0.02 | −0.04 | −0.01 | −0.04 | −0.06 | −0.02 |
| | known | −0.21 | 0.07 | −0.14 | 0.07 | 0.04 | −0.10 | −0.07 |
| failures 30% | fixed | −0.02 | 0.25 | 0.17 | 0.23 | 0.23 | 0.20 | 0.20 |
| | estimated | 0.00 | 0.24 | 0.19 | 0.24 | 0.24 | 0.18 | 0.22 |
| | known | −0.02 | 0.25 | 0.17 | 0.23 | 0.26 | 0.20 | 0.19 |
| outliers 20% | fixed | −0.14 | 0.20 | 0.12 | 0.20 | 0.19 | 0.16 | 0.16 |
| | estimated | −0.12 | 0.19 | 0.12 | 0.21 | 0.16 | 0.11 | 0.15 |
| | known | −0.08 | 0.20 | 0.13 | 0.21 | 0.18 | 0.14 | 0.15 |

Full tables, including no-failure and no-outlier worlds and paired z-scores:
`results/estimated_model/summary.txt`.

Best stopping agent minus never-stop GP-EI, over all worlds and datasets: **fixed +0.29,
estimated +0.28, known +0.28** (forward search is the best agent in all three).

## Findings

1. **Estimating instead of being told barely matters.** For GP-EI, the one-step rule,
   Pandora, forward search and MCTS, estimated − fixed is within ±0.03 in every world and
   never significant (largest |z| 1.9). The only significant changes, 4 of 56 cells, are
   all the learned gate, which loses 0.03–0.05 because its inputs move off its training
   range. The planners' lead does not depend on being handed the true model.
2. **Stopping still dominates.** The gain from stopping (+0.28) is the same whether the
   model is fixed, estimated or known.
3. **The ranking holds where agents differ.** Spearman correlation of the agents' scores,
   known vs estimated, is 0.93–1.00 in the default, no-failure, 2×-noise, 4×-noise and
   20%-outlier worlds. It is lower only where the stopping agents are bunched within a
   few hundredths (0.5× noise: 0.32; no outliers: 0.68; 30% failures: 0.79), so their
   order there is noise.
4. **Knowing the true noise helps the noise-aware agents, in both directions.**
   - At 4× noise, known − estimated is +0.055 for the one-step rule (z 3.5), +0.077 for
     forward search (z 5.1), +0.074 for MCTS and +0.096 for GP-EI.
   - At 0.5× noise (the guess is too pessimistic), knowing helps every agent by
     +0.02–0.05, and the gate by +0.12.
   - It **hurts** Pandora at 2× and 4× noise (−0.06 and −0.10, z −3.5 and −5.7), and the
     two learned agents. Pandora's stopping ignores reading noise, so once its GP believes
     the noise is large it keeps experimenting: 39.3 experiments at 4× noise when known,
     against 19.0 estimated and 14.8 fixed.
5. **The noise level is barely learnable inside one campaign.** The estimate moves in
   75–100% of campaigns but stays near the guess. At 4× true noise the stopping agents
   end at 0.065–0.074 of the true variance, against a starting guess of 0.0625. Even
   GP-EI, after 50 readings, reaches only 0.27. With one reading per material, noise cannot
   be separated from real differences between materials. Failure rates are learnable:
   0.22 estimated for a true 0.30, against the 0.10 guess.

**For the paper:** the "planners were handed the true simulator" objection is answered by
this study and the robustness study together. Results hold whether the model is fixed,
estimated or known. Practical lesson: a lab cannot learn its own noise level from single
readings during a short campaign. A few replicate measurements (as the AgNP data has) are
the way to set it, and getting it right is worth up to about 0.08 for the planners.
