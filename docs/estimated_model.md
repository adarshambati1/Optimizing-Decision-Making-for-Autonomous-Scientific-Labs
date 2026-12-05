# Agents that estimate the lab instead of being told it

**Question.** Every other study hands each agent the simulator's noise level, failure rate
and outlier rate. A real lab does not know these. Do the results survive when agents must
estimate them from their own readings?

**Answer.** Yes. Estimating instead of being told changes no agent's score by more than
0.05, and almost no change is significant. Stopping still adds about +0.27 over never
stopping in every arm, and the planners stay in the lead. One caution: within a single
campaign the **noise level is barely learnable** from one reading per material, so in
practice "estimated" behaves close to "a fixed guess". The robustness study
([validation.md](validation.md)) already covers fixed guesses: the one-step rule and
forward search stay within about 0.02 of the best agent (median over 39 mismatched worlds).

Code: `src/autolab/sim/estimate.py` (estimator), `experiments/estimated_model.py`,
`tests/test_estimate.py`. Results: `results/estimated_model/`. 4 datasets × 8 worlds ×
3 arms × 7 agents × 100 paired seeds (64,400 campaigns).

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

Mean net utility, average of the 4 datasets (± ≈ 0.02):

| World | Arm | GP-EI | One-step rule | Pandora | Forward search d2 | MCTS | Gate | MCTS clone |
|---|---|---|---|---|---|---|---|---|
| default | fixed = known | −0.02 | 0.23 | 0.21 | 0.24 | 0.27 | 0.18 | 0.22 |
| | estimated | −0.01 | 0.22 | 0.20 | 0.24 | 0.23 | 0.17 | 0.21 |
| noise 0.5× | fixed | 0.08 | 0.36 | 0.29 | 0.36 | 0.32 | 0.28 | 0.30 |
| | estimated | 0.07 | 0.33 | 0.30 | 0.35 | 0.35 | 0.27 | 0.31 |
| | known | 0.09 | 0.37 | 0.35 | 0.38 | 0.39 | 0.38 | 0.34 |
| noise 2× | fixed | −0.14 | 0.16 | 0.12 | 0.17 | 0.08 | 0.15 | 0.14 |
| | estimated | −0.13 | 0.15 | 0.09 | 0.15 | 0.11 | 0.10 | 0.12 |
| | known | −0.11 | 0.18 | 0.03 | 0.16 | 0.16 | 0.06 | 0.08 |
| noise 4× | fixed | −0.36 | −0.01 | −0.06 | −0.02 | −0.03 | −0.07 | −0.04 |
| | estimated | −0.32 | 0.01 | −0.05 | 0.01 | −0.03 | −0.09 | −0.03 |
| | known | −0.23 | 0.06 | −0.14 | 0.06 | 0.01 | −0.11 | −0.08 |
| failures 30% | fixed | −0.02 | 0.24 | 0.15 | 0.23 | 0.21 | 0.18 | 0.18 |
| | estimated | 0.00 | 0.24 | 0.19 | 0.24 | 0.21 | 0.19 | 0.23 |
| | known | −0.02 | 0.23 | 0.15 | 0.23 | 0.27 | 0.19 | 0.18 |
| outliers 20% | fixed | −0.17 | 0.17 | 0.12 | 0.18 | 0.18 | 0.13 | 0.14 |
| | estimated | −0.13 | 0.17 | 0.10 | 0.17 | 0.15 | 0.10 | 0.13 |
| | known | −0.11 | 0.18 | 0.13 | 0.19 | 0.18 | 0.11 | 0.13 |

Full tables, including no-failure and no-outlier worlds and paired z-scores:
`results/estimated_model/summary.txt`.

Best stopping agent minus never-stop GP-EI, over all worlds and datasets: **fixed +0.28,
estimated +0.27, known +0.27.**

## Findings

1. **Estimating instead of being told barely matters.** Estimated − fixed is within about
   ±0.05 for every agent and world, and only 5 of 56 cells reach |z| ≥ 2, all for the two
   learned agents (largest: the gate −0.05 at 2× noise, the MCTS clone +0.05 at 30%
   failures). The planners' lead does not
   depend on being handed the true model.
2. **Stopping still dominates.** The gain from stopping (+0.27) is the same whether the
   model is fixed, estimated or known.
3. **The ranking holds where agents differ.** Spearman correlation of the agents' scores,
   known vs estimated, is 0.93–0.96 in the default, 2×-noise, 4×-noise and 20%-outlier
   worlds. It drops (0.43–0.75) only in the easy worlds (no failures, no outliers, 0.5×
   noise), where the agents are within a few hundredths of each other and the order is noise.
4. **Knowing the true noise helps the planners, and only when the world is noisier than
   guessed.** At 4× noise, known − estimated is +0.055 for the one-step rule (z 2.1) and
   forward search (z 2.2), and +0.09 for GP-EI. It **hurts** Pandora (−0.09, z −3.3),
   because Pandora's stopping ignores reading noise, and once the GP knows the noise is large it
   keeps experimenting (38.9 experiments at 4× noise when known, against 19.0 estimated).
5. **The noise level is barely learnable inside one campaign.** The estimate moves in
   75–100% of campaigns but stays near the guess: at 4× true noise, the planners end at
   0.07 of the true variance against a starting guess of 0.0625. Even GP-EI, after 50
   readings, reaches only 0.25. With one reading per material, noise cannot be separated
   from real differences between materials. Failure rates are learnable: 0.22 estimated
   for a true 0.30, against the 0.10 guess.

**For the paper:** the "planners were handed the true simulator" objection is answered by
this study and the robustness study together. Results hold whether the model is fixed,
estimated or known. Practical lesson: a lab cannot learn its own noise level from single
readings during a short campaign. A few replicate measurements (as the AgNP data has) are
the way to set it. Overestimating noise is the safer error (robustness study).
