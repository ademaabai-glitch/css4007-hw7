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


## Part B — Four methods on paper

**Setup.** The dealer shows 6 in every history. γ = 1, α = 0.1, all tables start at 0, and V(END) = 0.

| Label | Player sum | Usable ace | Fixed policy (hit below 20) |
|---|---|---|---|
| A | 18 | no | hit |
| B | 20 | no | stick |
| C | 17 | yes | hit |
| D | 17 | no | hit |
| E | 21 | no | stick |

**Histories:**

| Game | Path | Final reward |
|---|---|---|
| 1 | A →hit→ B →stick→ END | +1 (dealer 19) |
| 2 | A →hit→ END | −1 (bust) |
| 3 | C →hit→ D →hit→ E →stick→ END | 0 (draw at 21) |
| 4 | A →hit→ B →stick→ END | −1 (dealer 21) |

In game 3, C → D shows why the usable-ace flag matters. Drawing a ten turns the ace from 11 into 1, so the total stays 17, but the state changes from soft 17 to hard 17.

---

### B1. Model-based learning

**Rule.**
- Model estimates: P̂(s′ | s, a) = N(s, a, s′) / N(s, a), and R̂(s, a, s′) = the mean of the observed rewards.
- Policy evaluation (synchronous, no max): V_{k+1}(s) = Σ_{s′} P̂(s′ | s, π(s)) · [R̂(s, π(s), s′) + γ · V_k(s′)]

**Counts and learned model:**

| (s, a) | N(s, a) | s′ | N(s, a, s′) | P̂ | Rewards seen | R̂ |
|---|---|---|---|---|---|---|
| (A, hit) | 3 | B | 2 | 2/3 | 0, 0 | 0 |
| | | END | 1 | 1/3 | −1 | −1 |
| (B, stick) | 2 | END | 2 | 2/2 = 1 | +1, −1 | (+1 − 1)/2 = 0 |
| (C, hit) | 1 | D | 1 | 1 | 0 | 0 |
| (D, hit) | 1 | E | 1 | 1 | 0 | 0 |
| (E, stick) | 1 | END | 1 | 1 | 0 | 0 |

**Unobserved pairs (no model):** (A, stick), (B, hit), (C, stick), (D, stick), (E, hit).

**Sweep 1** (V₀ = 0 for every state):
- V₁(A) = 2/3 · (0 + 0) + 1/3 · (−1 + 0) = −1/3 ≈ −0.3333
- V₁(B) = 1 · (0 + 0) = 0
- V₁(C) = 1 · (0 + V₀(D)) = 0
- V₁(D) = 1 · (0 + V₀(E)) = 0
- V₁(E) = 1 · (0 + 0) = 0

**Sweep 2** (uses only the V₁ values):
- V₂(A) = 2/3 · (0 + V₁(B)) + 1/3 · (−1 + 0) = 2/3 · 0 − 1/3 = −0.3333
- V₂(B) = 1 · (0 + 0) = 0
- V₂(C) = 1 · (0 + V₁(D)) = 0
- V₂(D) = 1 · (0 + V₁(E)) = 0
- V₂(E) = 0

| Sweep | A | B | C | D | E |
|---|---|---|---|---|---|
| V₀ | 0 | 0 | 0 | 0 | 0 |
| V₁ | −0.3333 | 0 | 0 | 0 | 0 |
| V₂ | −0.3333 | 0 | 0 | 0 | 0 |

**Why the sample probabilities need not match the true ones.** The model is built from only 3 tries at (A, hit), and the histories were constructed by hand. The model estimates the bust probability at 18 as 1/3. In the real game, hitting hard 18 busts on any card from 4 to 10 (10 of 13 card values), so the true probability is about 0.77. With so few samples, the estimates can be far from the true game probabilities.

---

### B2. Direct evaluation (every-visit Monte Carlo)

**Rule.** For each nonterminal visit, the return is G_t = r_{t+1} + γ · r_{t+2} + … up to the end of the game. Then V(s) = the average of all returns observed from s, and N(s) is the number of visits.

| Game | Visit | Calculation of G | G |
|---|---|---|---|
| 1 | A | 0 + 1 | +1 |
| 1 | B | 1 | +1 |
| 2 | A | −1 | −1 |
| 3 | C | 0 + 0 + 0 | 0 |
| 3 | D | 0 + 0 | 0 |
| 3 | E | 0 | 0 |
| 4 | A | 0 + (−1) | −1 |
| 4 | B | −1 | −1 |

| State | Returns | N | V |
|---|---|---|---|
| A | +1, −1, −1 | 3 | (1 − 1 − 1)/3 = −0.3333 |
| B | +1, −1 | 2 | (1 − 1)/2 = 0 |
| C | 0 | 1 | 0 |
| D | 0 | 1 | 0 |
| E | 0 | 1 | 0 |

---

### B3. TD(0)

**Rule.**
- target = r + γ · V(s′), with V(END) = 0
- V(s) ← V(s) + α · (target − V(s)), with α = 0.1

Updates are applied immediately after each transition. Values are kept between games and between the two passes.

**Pass 1**

| Game | Step | Transition | Old V(s) | r | V(s′) | Target | New V(s) |
|---|---|---|---|---|---|---|---|
| 1 | 1 | A → B | 0 | 0 | 0 | 0 | 0 + 0.1·(0 − 0) = 0 |
| 1 | 2 | B → END | 0 | +1 | 0 | 1 | 0 + 0.1·(1 − 0) = 0.1 |
| 2 | 1 | A → END | 0 | −1 | 0 | −1 | 0 + 0.1·(−1 − 0) = −0.1 |
| 3 | 1 | C → D | 0 | 0 | 0 | 0 | 0 |
| 3 | 2 | D → E | 0 | 0 | 0 | 0 | 0 |
| 3 | 3 | E → END | 0 | 0 | 0 | 0 | 0 |
| 4 | 1 | A → B | −0.1 | 0 | 0.1 | 0.1 | −0.1 + 0.1·(0.1 + 0.1) = −0.08 |
| 4 | 2 | B → END | 0.1 | −1 | 0 | −1 | 0.1 + 0.1·(−1 − 0.1) = −0.01 |

**Pass 2** (no reset)

| Game | Step | Transition | Old V(s) | r | V(s′) | Target | New V(s) |
|---|---|---|---|---|---|---|---|
| 1 | 1 | A → B | −0.08 | 0 | −0.01 | −0.01 | −0.08 + 0.1·(−0.01 + 0.08) = −0.073 |
| 1 | 2 | B → END | −0.01 | +1 | 0 | 1 | −0.01 + 0.1·(1 + 0.01) = 0.091 |
| 2 | 1 | A → END | −0.073 | −1 | 0 | −1 | −0.073 + 0.1·(−1 + 0.073) = −0.1657 |
| 3 | 1 | C → D | 0 | 0 | 0 | 0 | 0 |
| 3 | 2 | D → E | 0 | 0 | 0 | 0 | 0 |
| 3 | 3 | E → END | 0 | 0 | 0 | 0 | 0 |
| 4 | 1 | A → B | −0.1657 | 0 | 0.091 | 0.091 | −0.1657 + 0.1·(0.091 + 0.1657) = −0.14003 |
| 4 | 2 | B → END | 0.091 | −1 | 0 | −1 | 0.091 + 0.1·(−1 − 0.091) = −0.0181 |

| After | A | B | C | D | E |
|---|---|---|---|---|---|
| Pass 1 | −0.08 | −0.01 | 0 | 0 | 0 |
| Pass 2 | −0.14003 | −0.0181 | 0 | 0 | 0 |

---

### B4. Q-learning

**Rule.**
- target = r + γ · max(Q(s′, stick), Q(s′, hit)), with max over END = 0
- Q(s, a) ← Q(s, a) + α · (target − Q(s, a))

The table starts fresh at zero. The max includes untried actions, which still hold their initial value 0.

**Pass 1**

| Game | Step | (s, a) → s′ | Old Q | r | max Q(s′, ·) | Target | New Q |
|---|---|---|---|---|---|---|---|
| 1 | 1 | (A, hit) → B | 0 | 0 | max(0, 0) = 0 | 0 | 0 |
| 1 | 2 | (B, stick) → END | 0 | +1 | 0 | 1 | 0 + 0.1·1 = 0.1 |
| 2 | 1 | (A, hit) → END | 0 | −1 | 0 | −1 | 0 + 0.1·(−1) = −0.1 |
| 3 | 1 | (C, hit) → D | 0 | 0 | max(0, 0) = 0 | 0 | 0 |
| 3 | 2 | (D, hit) → E | 0 | 0 | max(0, 0) = 0 | 0 | 0 |
| 3 | 3 | (E, stick) → END | 0 | 0 | 0 | 0 | 0 |
| 4 | 1 | (A, hit) → B | −0.1 | 0 | max(stick 0.1, hit 0) = 0.1 | 0.1 | −0.1 + 0.1·(0.1 + 0.1) = −0.08 |
| 4 | 2 | (B, stick) → END | 0.1 | −1 | 0 | −1 | 0.1 + 0.1·(−1 − 0.1) = −0.01 |

**Pass 2** (no reset)

| Game | Step | (s, a) → s′ | Old Q | r | max Q(s′, ·) | Target | New Q |
|---|---|---|---|---|---|---|---|
| 1 | 1 | (A, hit) → B | −0.08 | 0 | max(stick −0.01, hit 0) = 0 | 0 | −0.08 + 0.1·(0 + 0.08) = −0.072 |
| 1 | 2 | (B, stick) → END | −0.01 | +1 | 0 | 1 | −0.01 + 0.1·(1 + 0.01) = 0.091 |
| 2 | 1 | (A, hit) → END | −0.072 | −1 | 0 | −1 | −0.072 + 0.1·(−1 + 0.072) = −0.1648 |
| 3 | 1 | (C, hit) → D | 0 | 0 | 0 | 0 | 0 |
| 3 | 2 | (D, hit) → E | 0 | 0 | 0 | 0 | 0 |
| 3 | 3 | (E, stick) → END | 0 | 0 | 0 | 0 | 0 |
| 4 | 1 | (A, hit) → B | −0.1648 | 0 | max(stick 0.091, hit 0) = 0.091 | 0.091 | −0.1648 + 0.1·(0.091 + 0.1648) = −0.13922 |
| 4 | 2 | (B, stick) → END | 0.091 | −1 | 0 | −1 | 0.091 + 0.1·(−1 − 0.091) = −0.0181 |

In the first update of pass 2, Q-learning diverges from TD. At B the max picks the untried hit (0) instead of stick (−0.01), so the new value is −0.072, while TD gives −0.073.

**Final Q-table and greedy actions:**

| State | Q(s, stick) | Q(s, hit) | Greedy action |
|---|---|---|---|
| A | 0 (untried) | −0.13922 | stick |
| B | −0.0181 | 0 (untried) | hit |
| C | 0 (untried) | 0 | tie |
| D | 0 (untried) | 0 | tie |
| E | 0 | 0 (untried) | tie |

**Why an untried action's zero estimate does not establish that it is good.** The 0 is only the initial value; it is not based on any experience. Stick at A and hit at B look best only because the action that was actually tried received negative rewards and fell below 0. Hitting on 20 is in fact almost always a bad move. To evaluate such actions, the agent must try them, which requires exploration (for example, ε-greedy).

---

### Why the four final tables need not agree

| Method | V(A) / Q(A, hit) | V(B) / Q(B, stick) | Reason |
|---|---|---|---|
| Model-based (V₂) | −0.3333 | 0 | full average over the learned model |
| Monte Carlo | −0.3333 | 0 | full average of the actual returns |
| TD(0), 2 passes | −0.14003 | −0.0181 | small steps (α = 0.1) from 0; bootstraps on V(s′); depends on game order |
| Q-learning, 2 passes | −0.13922 | −0.0181 | like TD, but the max can pick untried zeros |

- **Little experience.** There are only 4 games and 8 transitions, so none of the estimates is reliable.
- **Different amounts of processing.** Model-based uses 2 sweeps over a model built from all the data; Monte Carlo uses 1 pass; TD and Q-learning use 2 passes of small incremental steps. TD and Q-learning have not yet moved far from their initial zeros.
- **Different targets.** Model-based and Monte Carlo average the data. TD bootstraps on its own current estimates. Q-learning evaluates actions and maximizes, so it learns about the greedy policy rather than the fixed one.

The prescribed replay checks that the update rules are computed correctly, because the actions were fixed in advance. It does not test action selection or exploration; those are tested in Part D, where Q-learning chooses its own actions.

### Which method fits Blackjack best?

- **To evaluate a given policy:** Monte Carlo or model-based. Games are short and always terminate, so complete returns are cheap, and the state space is small (about 280 observations), so the model is easy to learn. In Part D, MB and MC agreed closely at frequent states (for example, +0.416 for both at (20, 10, no ace)), while TD with a constant α was noisier.
- **To find a better policy:** Q-learning, the only one of the four methods that chooses actions. In Part D it improved the mean reward from −0.353 (hit below 20) to about −0.07 in all 6 runs. Even optimal play still loses slightly on average, which is the house edge.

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
