# Information audit

**Question.** Does any agent score worse (or better) only because it gets different
information from the others? The concern raised by the group was, for example, scoring
MCTS on a cost-based evaluation if it never saw the costs.

**Answer.** At the default task settings, no agent is held back by information we withhold.
Every agent is handed the same task model and the same belief, and nobody sees ground
truth. MCTS does use the costs: told experiments cost twice as much, it changes its decisions in
95% of campaigns and runs about 4 fewer experiments. The differences that do exist are
choices built into the methods themselves, or settings fixed when an agent was fitted.
The second kind does not matter for the baseline ranking (they were fitted at the default
settings) but does matter for a sweep over those settings.

Code: `experiments/information_audit.py`. Results: `results/information_audit/`
(`access.csv`, `sensitivity.csv`, `summary.txt`, `campaigns.csv.gz`). 63 agents, 4
datasets, 20 paired seeds each, 6 settings: 30,240 campaigns. The models are the ones the
leaderboard uses: the default runs match the leaderboard campaign for campaign (4,720 shared
campaigns, same net utility, experiments, commit or abandon, and target hit).

## What every agent is given

Each campaign builds one task model (`AgentModel`) and one belief state (`AgentState`)
that every agent receives:

- **Task model:** reading noise, outlier rate and spread, failure rate, cost per experiment,
  budget, spec threshold, payoff, commit cost (and the GP refit schedule, which only the
  simulator uses).
- **Belief state:** the candidates' features, the readings so far, which candidates have
  been tested, money spent, and the GP belief over every candidate's score.

The belief state holds no ground truth: no true scores, no record of which candidates meet
spec. The only time an agent sees the truth is the payoff after it commits, the same
information a real lab gets.

## How it was checked

1. **Access log.** Each agent's state, task model and belief were wrapped so every field
   its own code reads is recorded (`access.csv`). The simulator's own bookkeeping is not
   counted. A value an agent captured when it was fitted, rather than reading it during
   the campaign, does not show up here. Step 2 catches those.
2. **Sensitivity test.** The world stays at the default settings. Only the model the agent
   is *told* changes, one setting at a time. A campaign counts as changed if the agent's
   sequence of decisions differs from its default run on the same seed (`sensitivity.csv`).
   The settings:
   - `cost`: 0.02 per experiment, with the budget doubled to 1.0, so the 50-experiment cap
     is unchanged;
   - `commit_cost`: 0.3 instead of 0.1;
   - `noise`: told the readings are twice as noisy as they are;
   - `budget`: 0.25, a 25-experiment cap;
   - `repeat`: the default again.

   `repeat` changed nothing for any agent, so every agent is deterministic per seed and
   any change comes from the setting. A told noise level also changes the shared belief
   update, so every agent responds to it (85–100% of campaigns). The access log shows
   whose own logic reads it as well.
3. **Seen-data check.** For every agent that was fitted ahead of time: which pools and
   seeds it was fitted on, read from the training code.

## Findings

### 1. Withheld by us: nothing at the default settings

No agent lacks a piece of information that the others get.

### 2. Discarded by the method's own design (kept, with a note)

| Agents | What they leave out | Evidence |
|---|---|---|
| GP-EI and every never-stop picker | the costs when choosing experiments and how many to run: no stopping rule, always spends the full budget. Only the final commit-or-abandon uses the commit cost (`baselines.py:20`) | cost changes 0% of campaigns; a 25-experiment cap changes 100% (−25 experiments); a higher commit cost turns a few final commits into abandons with the same 50 experiments (GP-EI 2 of 80 campaigns, the never-stop pickers 1–7) |
| `gate_easy`, `gate_hard` | the experiment cost. Their 7 features have none; the variants with the value-of-information input (`_voi`) do | never read `cost`; cost changes 0% of campaigns, vs. 21–41% for the `_voi` gates |
| Forward search, gap search, the one-step rule and its pickers, the gates, the learned stoppers, the offline solvers, the model-based agents | outliers in their lookahead (they rely on the belief's outlier filter). MCTS, sparse sampling and DESPOT model outliers | never read `outlier_prob` / `outlier_var` |
| Gates and learned stoppers | the full belief: they see 8 summary features | by design |
| Offline solvers and model-based agents | the full belief: they plan on a 4-candidate shortlist abstraction | by design |

### 3. Built in when the agent was fitted (fine for the baseline, matters for a sweep)

| Agents | Fixed at fitting | Evidence |
|---|---|---|
| 9 offline solvers (ch. 21) | cost, commit cost, payoff, noise, outlier and failure rates. Solved once per dataset at the default settings (`experiments/offline_solvers_solve.py:44`) | they read `cost` and `commit_cost` but neither changes a single decision (0–5% of campaigns, no change in experiments); they never read the noise |
| 6 model-based offline-RL agents | cost, commit cost, payoff: from the default settings (`model_based.py:53`) | cost and commit cost change 0–3% of campaigns. They do pick a model by the told noise level |
| 4 gates, 4 learned stoppers | trained at the default settings, so their response to any other setting is extrapolation | they respond to costs, but with a fitted rule; told a higher commit cost, every gate and two of the learned stoppers (batch Q-learning, cloning MCTS) run **more** experiments (+0.3 to +6.7), the opposite direction from the planners (−0.3 to −4.6; MCTS tuned on real pools is unchanged, +0.03) |
| MCTS tuned by CEM (real and made-up pools) | its search settings, tuned at the default costs | responds like MCTS |

### 4. Extra information the others don't get (marked in the ranking)

- **MCTS tuned on real pools** (`mcts_cem_real`) was tuned on campaigns from the real
  datasets, on seeds 10,000 and up, never the benchmark seeds 0–249. So it saw the test
  pools, though not the test campaigns. It was retuned on all four datasets, AgNP included. The version tuned
  on made-up pools (`mcts_cem_synthetic`) saw no real pool and is the main tuned entry.
- **Model-based offline-RL agents** estimate their reading model ("how often does a good
  candidate give a high reading?") from logged experiments labeled with whether each
  candidate truly meets spec (`learners.py:198`). A real lab's log would have that label
  only for candidates it committed to. The logs come from made-up pools only, so nothing
  leaks from the test pools, but the labels are simulator knowledge.

### 5. Different training data (a note, not an information gap)

| Agents | Fitted on | Overlap with the test campaigns |
|---|---|---|
| Gates | made-up pools (easy or hard), seeds from 1,000,000 | none |
| Learned stoppers, model-based agents | logs on made-up pools, seeds from 70,000,000 | none |
| Offline solvers | no data: built from the task model of each dataset | none |
| MCTS tuned on made-up pools | made-up pools, seeds from 510,000 | none |
| MCTS tuned on real pools | real pools, seeds from 10,000 | same pools, different seeds |
| Everything else | nothing | none |

The made-up pools never include a hopeless campaign, which is why the gates and batch
Q-learning fail to give up on Perovskite ([gate_diagnose](../experiments/gate_diagnose.py)).

### 6. Duplicates

Identical decisions on all 80 campaigns:

- **The same agent under two names (show once):**
  - `never_ei` = `ei` (GP-EI)
  - `voi_ei` = `voi_rule` (the one-step rule)
  - `mcts_mcts` = `mcts_cem_default` = `mcts`
- **Different methods that happen to choose the same (keep both, note it):**
  - `pomdp_fib` = `pomdp_qmdp`

  Before the refit, `model_mle_stop_only` and `model_bayes_mean_stop_only` also matched on
  every campaign; with the refit models they no longer do.

## Compute per decision

Median seconds per decision, measured while all cores were busy, so useful only for
comparing agents:

| Agents | Seconds per decision |
|---|---|
| One-step rule, gates, learned stoppers, offline solvers, model-based, GP-EI and the pickers | 0.002–0.004 |
| Forward search (depth 1–2), DESPOT (depth 2), sparse sampling (depth 2) | 0.004–0.03 |
| DESPOT (depth 3) | 0.05 |
| MCTS and its pickers, tuned MCTS | 0.07–0.10 |
| DESPOT (100 particles), gap search (depth 3) | 0.14–0.18 |
| Forward search, sparse sampling (depth 3) | 0.25–0.26 |
| Gap search (depth 6) | 0.9 |

## The leaderboard this supports

- **One ranking:** 4 datasets, default settings, 250 paired seeds, net utility.
- **59 rows:** all 63 audited agents minus the 4 duplicate names above. The LLM agent is
  out. The no-cost and robustness studies stay separate sections.
- **Columns:** how the agent decides (plans while it runs / fitted ahead of time), what it
  was fitted on (section 5), seconds per decision.
- **Notes:**
  - GP-EI: "fixed budget by design".
  - `gate_easy`, `gate_hard`: "no cost input".
  - `mcts_cem_real`: "tuned on the test pools (other seeds)".
  - Model-based agents: "reading model estimated from simulator labels".
- **Reference row, not ranked:** the all-knowing agent.

## For the parameter sweep

The sensitivity test changes only what an agent is *told*. A sweep changes the world too.
Sorting agents by who can follow a sweep over each setting:

- **Follow every setting** (they read it during the campaign and are not fitted): MCTS and
  its pickers, the one-step rule and its pickers, and the ch. 22 planners (forward search,
  sparse sampling, DESPOT, gap search). Fair at every sweep point.
- **Respond, but with a rule fitted at the default:** the 4 gates and 4 learned stoppers.
  `gate_easy` and `gate_hard` ignore the experiment cost entirely. Off the default, either
  retrain them at each sweep point or mark them "fitted at default".
- **Fixed at the default:** the 9 offline solvers and 6 model-based agents (costs; the
  solvers also noise). Off the default they are held back by settings we built in, which
  is exactly the unfairness this audit is meant to prevent. Either re-solve them at each
  sweep point (about 20 s per dataset for the solvers) or leave them out of the sweep.
- **GP-EI and the never-stop pickers** ignore costs by design when choosing and counting
  experiments at every point; only their final commit-or-abandon follows the commit cost.
  That is a finding, not a handicap.

## Limits

- 80 campaigns per agent and setting: a share changed of 0.50 is ±0.06.
- The access log sees what an agent reads through its state during a campaign. Values
  captured when the agent was fitted are caught only by the sensitivity test.
- The sensitivity test tells *whether* an agent responds to a setting, not whether its
  response is good. That is a question for the sweep.
