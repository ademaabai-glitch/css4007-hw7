# HW7 — how to run

From the repository root (VS Code terminal):

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip freeze > outputs/requirements-frozen.txt   # record exact versions
```

## Part C — paper replay (one command)
```bash
python paper_replay.py
```
Reads `data/paper-games.csv`, `data/states.csv`, `paper/paper-results.csv`.
Writes to `outputs/paper-replay/`:
`replay_log.txt` (every count, sweep, return and update), `model.csv`,
`model_based_sweeps.csv`, `mc_returns.csv`, `mc_values.csv`, `td_updates.csv`,
`q_updates.csv`, `final_tables.csv`, `comparison.csv` (paper vs program vs difference).

`paper/paper-results.csv` must contain the numbers from your handwritten paper work.
Rows flagged `CHECK` differ by >= 5e-4; explain them in SUBMISSION.md.

## Part D — simulated games
```bash
python simulate.py              # all (~1 min)
python simulate.py --part fixed # fixed-policy evaluation only
python simulate.py --part q     # Q-learning only
```
Writes to `outputs/simulated/`:
- `versions.txt`, `run_log_*.txt`
- `fixed_policy/logs/games_seed{11,22,33}.csv` — every transition
- `fixed_policy/values_seed*.csv`, `value_tables_seed*.txt` — MB / MC / TD after 100, 1,000, 10,000 games, visits, `--` = missing
- `fixed_policy/model_based_convergence.csv`, `state_comparison.csv`
- `q_learning/eps0.2/`, `q_learning/eps0.0/` — Q-tables, visit counts, H/S policy grids, training blocks
- `q_learning/evaluation_summary.csv`, `training_vs_evaluation.png`
