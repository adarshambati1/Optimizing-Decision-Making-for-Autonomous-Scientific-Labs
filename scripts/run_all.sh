#!/usr/bin/env bash
# Every test, then every study and figure, from the repo root. Several hours on 10 cores.
# Rerunning studies overwrites results/. Set AUTOLAB_RESULTS=/some/folder to write elsewhere.
# The LLM study is skipped: it needs ANTHROPIC_API_KEY and the [llm] extras (run it by hand).
set -e
cd "$(dirname "$0")/.."
P=${PYTHON:-python}

for t in tests/test_*.py; do $P "$t"; done

$P experiments/baselines.py --seeds 50
for pools in easy hard; do
  $P experiments/gate_train.py --pools $pools
  $P experiments/gate_train.py --pools $pools --voi
done
$P experiments/gate_benchmark.py --seeds 250
$P experiments/gate_diagnose.py --seeds 1000
$P experiments/no_cost.py --seeds 50

$P experiments/offline_solvers_solve.py
$P experiments/offline_solvers.py --seeds 250

$P experiments/offline_rl_log.py
$P experiments/offline_rl_train.py
$P experiments/offline_rl_benchmark.py --seeds 250

$P experiments/online_planning.py --seeds 250
$P experiments/exploration.py --seeds 250
$P experiments/robustness.py --seeds 100
$P experiments/trade.py --seeds 100
$P experiments/tune_mcts.py --pools real
$P experiments/tune_mcts.py --pools synthetic
$P experiments/tune_mcts.py --test
$P experiments/information_audit.py --seeds 20
$P experiments/leaderboard.py

for p in experiments/plots/*.py; do $P "$p"; done
