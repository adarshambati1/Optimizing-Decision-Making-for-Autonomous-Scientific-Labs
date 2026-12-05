# Statement of novelty (draft)

**Status:** draft, written 2026-12-05 after a first related-work pass (sources at the bottom).
Before submission, read the closest paper (Xie et al. 2025) in full, not just its abstract.

## One-paragraph statement

Bayesian optimization (BO) for self-driving labs is normally benchmarked on *which experiment to
run next*: the surrogate model and the acquisition function, under a fixed experiment budget
(e.g. Liang et al. 2021, whose datasets we reuse). We model a lab campaign as a POMDP whose
reward is the lab's own economics: each experiment costs money, readings can fail or be outliers,
and at the end the lab either commits to a candidate (it pays off if it meets the spec) or
abandons. On four real materials datasets we separate *what to test* (the picker) from *when to
stop* (the stopper). Stopping is worth about +0.28 net utility. The picker is worth about nothing:
the knowledge gradient (KG) vs GP expected improvement (GP-EI) differs by +0.004, which is not
significant. A one-step value-of-information rule computed on the task's commit/abandon reward
ties depth-2 forward search, sparse sampling and MCTS at a third of the compute or less. Standard
BO stoppers do worse:

- Pandora's-box / Gittins stopping (Xie et al.) is significantly worse.
- Cost-aware KG stopping only ties, and only with an exchange rate tuned in hindsight that
  changes 10× between datasets.
- Regret-bound (UCB–LCB) stopping (Makarova et al.) is significantly worse even with its
  threshold tuned in hindsight; at the paper's default threshold it almost never stops.

The ranking holds when agents must estimate noise, failure and outlier rates online instead of
being told them.

## Claims, with the evidence for each

| # | Claim | Evidence | Where |
|---|---|---|---|
| 1 | When to stop matters far more than what to test | Stopping adds +0.28 in every arm. Picker swap KG vs GP-EI: +0.004 (z 0.3); KG-picks + VOI-stop vs `voi_rule`: −0.005 (z −0.3) | `docs/estimated_model.md`, `docs/kg.md` |
| 2 | Stopping on the task's commit/abandon reward is what makes the one-step rule work | `voi_rule` 0.277 vs Pandora 0.241 (worse, Holm p 0.019); vs cost-aware KG at its best-in-hindsight λ 0.269 (n.s.), best λ differs 10× by dataset; vs UCB–LCB at its best-in-hindsight threshold 0.213 (worse, Holm p < 0.001) | `docs/headline.md`, `docs/kg.md`, `docs/ucb_lcb.md` |
| 3 | Look-ahead buys little over the one-step rule | fs2 0.300, ss2 0.274, MCTS 0.259 vs `voi_rule` 0.277, all n.s. after Holm; branch and bound reproduces fs2 exactly with fewer nodes | `docs/headline.md`, `docs/branch_and_bound.md` |
| 4 | The result is not an artifact of handing agents the true model | Estimated − fixed within ±0.03 for every non-learned agent; known vs estimated ranking Spearman ≥ 0.79 except at noise × 0.5 | `docs/estimated_model.md`, `results/estimated_model/figures/arms.png` |
| 5 | It holds across lab settings | 8-setting sweep (cost, cap, commit cost, spec, noise, failure, outliers, initial experiments) × 4 datasets | `docs/sweep.md`, `results/sweep/figures/` |

## What is *not* new (say so in the paper)

- **The tools are textbook.** POMDP belief planning, one-step value of information, forward
  search, sparse sampling, MCTS and branch and bound are all standard (Kochenderfer et al.,
  *Algorithms for Decision Making*).
- **Our one-step rule belongs to a known family.** It is myopic VOI, the same family as KG and
  as EI-per-cost stopping. What's new is the reward it is computed on, not the method.
- **Others have already argued that stopping matters:**
  - Xie et al. 2025 make this point for cost-aware BO.
  - Makarova et al. 2022, Ishibashi et al. 2023 and Wilson 2024 give regret-based stopping rules.
  - arXiv 2509.21734 frames stop/continue as Bayesian optimal stopping for experimental design.

## How we differ from the closest work

- **Xie et al. 2025 (cost-aware stopping, Pandora's-box Gittins index).**
  - *Their setting:* reward is cost-adjusted simple regret; tasks are synthetic,
    hyperparameter optimization and architecture search.
  - *Our setting:*
    - the reward is the lab's commit/abandon economics against a spec;
    - readings fail and contain outliers;
    - the datasets are real experimental ones.
  - *Result:* under that reward their stopper is significantly worse than the one-step rule.
  - *Framing:* this is a reward-mismatch finding, not a claim that their method is wrong in
    its own setting.
- **Liang et al. 2021 (BO benchmark on these datasets).**
  - *Their study:* compares surrogates and acquisitions at a fixed budget.
  - *Our addition:* we add the stop decision and show it dominates the picker choice they
    benchmarked.
- **Regret-based stopping (Makarova, Ishibashi, Wilson).**
  - These rules stop once the optimum is found to a tolerance.
  - They do not trade experiment cost against a payoff, so they answer a different question.
  - We benchmark Makarova et al.'s UCB–LCB rule (`docs/ucb_lcb.md`). At their default
    threshold it almost never stops (0.015, the same as never stopping). Even at the best
    threshold in hindsight it is significantly worse than the one-step rule (0.213 vs 0.277).
  - Ishibashi's and Wilson's rules are not run. They also stop on regret, not on cost against
    payoff, so we expect the same picture, but that is untested.

## Threats to the claim (put in limitations)

- **Simulated campaigns.** Campaigns are replayed from fixed datasets (a pool-based simulator),
  not run on a live lab.
- **Economics are set by us.** Payoff, costs and the spec are our choices. The sweep covers a
  range, but a real lab's numbers could fall outside it.
- **Four datasets, all from one benchmark.** The datasets all come from Liang et al.; their
  fifth (AutoAM) was dropped because it has no replicate measurements to set the noise level.
- **Noise is barely learnable with few replicates.** The estimated arm mostly tests failure and
  outlier estimation.

## Sources (first pass)

- Xie, Cai, Terenin, Frazier, Scully. *Cost-aware Stopping for Bayesian Optimization*. arXiv
  2507.12453 (2025). https://arxiv.org/abs/2507.12453
- Liang et al. *Benchmarking the performance of Bayesian optimization across multiple experimental
  materials science domains*. npj Comput. Mater. 7 (2021). https://doi.org/10.1038/s41524-021-00656-9
- Makarova et al. *Automatic Termination for Hyperparameter Optimization*. ICLR 2022.
- Ishibashi et al. *A stopping criterion for Bayesian optimization by the gap of expected minimum
  simple regrets*. AISTATS 2023. https://proceedings.mlr.press/v206/ishibashi23a/ishibashi23a.pdf
- Wilson. *Stopping Bayesian Optimization with Probabilistic Regret Bounds*. arXiv 2402.16811 (2024).
- *Bayesian optimal stopping for sequential experimental design* (RL formulation). arXiv 2509.21734 (2025).
- Frazier, Powell, Dayanik. *The knowledge-gradient policy for correlated normal beliefs*. INFORMS
  J. Comput. (2009).
