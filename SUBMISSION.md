# HW7 submission — Blackjack

## AI-use declaration

I used Claude (Anthropic) to explain the assignment, to check the Part A and Part B calculations, and to write the code (`learners.py`, `paper_replay.py`, `simulate.py`) and a draft of this file. I ran all the experiments myself, checked the outputs, and can explain every method and result.

## Versions and commands
| Item | Value |
|---|---|
| Python | 3.15.2 |
| Gymnasium | 1.4.0 (`Blackjack-v1`, `natural=False`, `sab=False`) |
| NumPy / Matplotlib | 2.5.5 / 3.11.2 |
| Full list | `outputs/requirements-frozen.txt` |

```bash
pip install -r requirements.txt
python paper_replay.py   # Part C -> outputs/paper-replay/
python simulate.py       # Part D -> outputs/simulated/
```

## Paper work (Parts A and B)
- Scans: `paper/scans/`
- **Commit order note:** the scans were committed after the code commit `d51092c`, not before it. The paper calculations were done first, but I committed them late. <!-- edit to describe what actually happened -->
- Corrections: <!-- list any corrections; originals remain visible on the scans -->

### Part A summary
| Game | Representation | State-count formula | Type of count | Action labels | Legal in example | Hidden information |
|---|---|---|---|---|---|---|
| Blackjack | (sum 12–21, dealer 1–10, usable ace) | 10·10·2 = 200; Q: 400 | exact for restricted table; part of full state | 2 | 2 | dealer hidden card, future cards |
| Durak | six-card hand | C(36,6) = 1,947,792; opponent C(29,6) = 475,020 | components only | one card / pick up / end attack | 6 opening; 4 defense | opponent hand, stock order |
| Tic-tac-toe | 9 squares × {., X, O} | 3⁹ = 19,683 | upper bound (5,478 legal) | 9 | 5 | none |
| Nim (2,3,4) | (a,b,c) + player to move | 3·4·5·2 = 120 | encodings | (pile, n) | 9 / 3 / 0 | none |

## Part C — paper vs program
`outputs/paper-replay/comparison.csv`: **94 values compared, 0 differences ≥ 5e-4.**
The remaining differences (~3e-5) come only from hand rounding of 1/3 and 2/3. The program keeps full precision.

| Method | A | B | C | D | E |
|---|---|---|---|---|---|
| Model-based V₂ | −0.33333 | 0 | 0 | 0 | 0 |
| Every-visit MC | −0.33333 (n=3) | 0 (n=2) | 0 (n=1) | 0 (n=1) | 0 (n=1) |
| TD(0), 2 passes | −0.14003 | −0.01810 | 0 | 0 | 0 |
| Q(s, policy action), 2 passes | −0.13922 | −0.01810 | 0 | 0 | 0 |

Greedy Q actions: A stick, B hit (both are untried zeros), C/D/E tie.
Why the tables differ: MB and MC average all the data, while TD and Q take α = 0.1 steps from 0 and bootstrap. In addition, Q maximizes over untried zeros, and there are only 4 games.

## Part D — fixed policy (hit below 20), 10,000 games per seed
| Seed | Transitions | Cut-offs |
|---|---|---|
| 11 | 17,958 | 0 |
| 22 | 18,036 | 0 |
| 33 | 17,912 | 0 |

Model-based: tolerance 1e-6, at most 10,000 sweeps. Convergence per checkpoint is in `fixed_policy/model_based_convergence.csv`.
Unobserved pairs: the fixed policy never tries the other action, so roughly half of the state-action pairs stay unobserved. Unvisited states are shown as `--` and are never filled with zeros. No state was affected by missing successors, because every successor under this policy is itself visited.

### Frequent vs rare states (seed 11, 10,000 games)
| State (sum, dealer, ace) | Visits | MB | MC | TD |
|---|---|---|---|---|
| (20, 10, 0) | 606 | +0.416 | +0.416 | +0.439 |
| (19, 10, 0) | 447 | −0.729 | −0.736 | −0.723 |
| (18, 10, 0) | 415 | −0.759 | −0.737 | −0.943 |
| (16, 10, 0) | 412 | −0.634 | −0.646 | −0.706 |
| (4, 6, 0) | 1 | −0.693 | −1.000 | 0.000 |
| (4, 9, 0) | 1 | −0.488 | +1.000 | 0.000 |
| (12, 4, 1) | 1 | −0.666 | −1.000 | −0.074 |
| (12, 8, 1) | 1 | −0.114 | −1.000 | −0.007 |

- **Frequent states:** MB ≈ MC (differences ≤ 0.02). TD is noisier (up to 0.21 at (18, 10, 0)) because a constant α = 0.1 weights recent games heavily.
- **Rare states (n = 1):** MC equals a single return (±1). TD has moved only one step from 0. MB passes information through the learned successors, so it gives moderate values, but they still rest on few samples.
- With more games (100 → 1,000 → 10,000) visit counts grow and the three methods converge for frequent states. Full tables: `fixed_policy/value_tables_seed*.txt`.

## Part D — Q-learning (50,000 training games, α = 0.1, γ = 1)
Evaluation: frozen greedy table, 10,000 games, seeds 1011/1022/1033, no exploration, no updates.

| ε | Seed | Train mean | Eval Q mean | W / L / D | Baseline mean | Baseline W / L / D | Δ |
|---|---|---|---|---|---|---|---|
| 0.2 | 11 | −0.1464 | **−0.0690** | 4204 / 4894 / 902 | −0.3500 | 2962 / 6462 / 576 | +0.281 |
| 0.2 | 22 | −0.1519 | **−0.0638** | 4209 / 4847 / 944 | −0.3546 | 2935 / 6481 / 584 | +0.291 |
| 0.2 | 33 | −0.1471 | **−0.0763** | 4178 / 4941 / 881 | −0.3546 | 2950 / 6496 / 554 | +0.278 |
| 0.0 | 11 | −0.0842 | **−0.0798** | 4102 / 4900 / 998 | −0.3500 | 2962 / 6462 / 576 | +0.270 |
| 0.0 | 22 | −0.0801 | **−0.0748** | 4161 / 4909 / 930 | −0.3546 | 2935 / 6481 / 584 | +0.280 |
| 0.0 | 33 | −0.0755 | **−0.0650** | 4227 / 4877 / 896 | −0.3546 | 2950 / 6496 / 554 | +0.290 |
| | **Mean** | | ε=0.2: **−0.0697**; ε=0: **−0.0732** | | **−0.3531** | | ≈ **+0.28** |

Cut-offs (100-action limit): 0 in training and in evaluation.
Plot: `q_learning/training_vs_evaluation.png`. Training is shown as solid lines (block means of 1,000 games), evaluation as markers and dashed lines.

**Did Q-learning beat the baseline?** Yes, on all 6 runs, by about +0.28 mean reward per game. The baseline hits on 18–19, which is why it busts so often (≈ 65% losses).
- ε = 0.2: training mean (≈ −0.15) is worse than evaluation (≈ −0.07), because 20% of actions are random.
- ε = 0: training and evaluation are close (≈ −0.08). Evaluation is slightly worse on average than with ε = 0.2: without exploration, some actions are never tried and rest on initial zeros. Random tie-breaking still provides a little variation.
- This is finite training: the policy tables (`q_learning/eps*/policy_seed*.txt`) still contain noisy cells in rarely visited states.

## Explanations
| | Learns | Evaluates a given policy / chooses actions |
|---|---|---|
| Model-based | model P̂, R̂, then V | evaluates |
| Monte Carlo | V from complete returns | evaluates |
| TD(0) | V by bootstrapping | evaluates |
| Q-learning | Q(s, a) | chooses actions (greedy) |

- **Terminal transitions:** the successor value is 0, so the target equals the reward. MC needs a complete game, which is why cut-off games are excluded from it.
- **Usable ace:** soft totals cannot bust on one hit, so the learned policies hit on higher sums when they hold a usable ace. Compare the ace and no-ace grids in the policy files.
- **Exploration and limited visits:** untried actions stay at 0, which is not evidence that they are good. Rare states get noisy estimates in every method.


### Explain your results

Address prediction versus control, terminal updates, usable aces, exploration,
coverage, variation across seeds and whether the learned policy improved.
