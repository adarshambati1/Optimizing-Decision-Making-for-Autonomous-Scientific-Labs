# Knowledge-gradient baselines

**Question.** The knowledge gradient (KG; Frazier, Powell & Dayanik 2009) is the standard
one-step value-of-information method in Bayesian optimization. A reviewer will ask: is
our one-step VOI rule just KG, and would off-the-shelf KG do as well?

**Answer.** Our rule *is* a one-step KG computation, with KG's reward ("the best predicted
score at the end") replaced by the task's reward (payoff if the committed material meets
the target, minus the commit cost, or abandon for 0). As a picker KG ties GP-EI. As a
stopping rule, standard cost-aware KG ties our rule only after its free exchange rate
`lam` is tuned in hindsight. Its best `lam` differs by 10× between datasets, and the
wrong one costs up to 0.12. The task's reward supplies that exchange rate, so our rule
needs no tuning.

Code: `src/autolab/agents/kg.py`, `experiments/kg.py`. Results: `results/kg/`. Default
settings, 250 paired seeds per dataset, all 4 datasets.

## Agents

| Agent | Picks with | Stops when |
|---|---|---|
| `kg` | KG | never (whole budget, like GP-EI) |
| `kg_voi` | KG | one-step VOI ≤ cost (the `voi_rule` stopping) |
| `kg_stop_<lam>` | KG | (1 − fail) · lam · max KG ≤ cost. KG is in objective units and cost in payoff units, so `lam` (payoff per objective sd) is needed; the task does not give one |
| `voi_rule` | GP-EI | one-step VOI ≤ cost |

KG is computed exactly as in Frazier et al. (correlated GP belief, max over all
posterior means), by 32-point Gauss–Hermite quadrature. It matches Monte Carlo to
within 2%.

## Results

| Agent | P3HT | Perovskite | C. barrel | AgNP | Mean | Experiments |
|---|---|---|---|---|---|---|
| fs2 (reference, #1 overall) | 0.399 | −0.063 | 0.314 | 0.545 | **0.298** | 13.0 |
| voi_rule | 0.385 | −0.058 | 0.295 | 0.487 | **0.277** | 13.0 |
| kg_voi | 0.344 | −0.072 | 0.323 | 0.495 | 0.273 | 12.2 |
| kg_stop, lam = 1 (best in hindsight) | 0.337 | −0.109 | 0.342 | 0.505 | 0.268 | 16.2 |
| kg_stop, lam = 3 | 0.338 | −0.155 | 0.320 | 0.500 | 0.251 | 22.3 |
| pandora_stop | 0.307 | −0.115 | 0.314 | 0.457 | 0.241 | 22.9 |
| kg_stop, lam = 0.3 | 0.319 | −0.049 | 0.251 | 0.431 | 0.238 | 10.4 |
| kg_stop, lam = 10 | 0.299 | −0.240 | 0.302 | 0.452 | 0.203 | 29.1 |
| kg_stop, lam = 0.1 | 0.347 | −0.043 | 0.110 | 0.206 | 0.155 | 5.7 |
| kg (never stops) | −0.038 | −0.413 | 0.233 | 0.288 | 0.017 | 50 |
| ei (never stops) | −0.006 | −0.450 | 0.213 | 0.296 | 0.013 | 50 |

Paired differences (z from per-seed means):
- **Picker:** KG − EI = +0.004 (z 0.3) with no stopping; kg_voi − voi_rule = −0.005 (z −0.3)
  with VOI stopping. KG is no better a picker than GP-EI.
- **Stopping reward:** voi_rule − kg_stop(best lam) = +0.009 (z 0.5). They tie, but only
  after `lam` is chosen with hindsight on these same runs.
- **lam does not transfer:** the best `lam` is 0.1 on P3HT and Perovskite and 1 on Crossed
  barrel and AgNP. A single `lam` loses up to 0.12 against voi_rule (lam = 0.1, mean
  0.155).

## Findings

1. **Stopping is again what matters.** Adding any stopping rule to KG lifts it from 0.017
   to 0.16–0.27. Changing the picker from EI to KG changes nothing.
2. **Our VOI rule = one-step KG under the task's reward.** Present it that way and cite
   Frazier et al. It is not a new method.
3. **The task's reward is what makes one-step stopping usable without tuning.** Standard
   cost-aware KG needs a payoff-per-unit-objective exchange rate that a lab does not
   naturally have. The payoff-for-meeting-the-target reward provides it, and it matches
   the best hindsight-tuned KG.
