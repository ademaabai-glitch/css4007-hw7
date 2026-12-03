"""Part D: learn from simulated Blackjack games (Gymnasium Blackjack-v1).

Run from the repository root:
    python simulate.py                 # everything (fixed policy + Q-learning)
    python simulate.py --part fixed    # only fixed-policy evaluation
    python simulate.py --part q        # only Q-learning

Learners see only observations, actions, rewards and transitions; they never
read hidden cards or env internals. Terminal transitions become END.
Outputs go to outputs/simulated/.
"""
import argparse
import csv
import os
import platform
import sys

import numpy as np
import gymnasium as gym

from learners import (ACTIONS, ACTION_NAME, END, HIT, STICK, EveryVisitMC,
                      ModelBased, QLearner, TD0, fixed_policy_obs)

GAMMA, ALPHA = 1.0, 0.1
SEEDS = (11, 22, 33)
EVAL_SEED = {11: 1011, 22: 1022, 33: 1033}
FIXED_GAMES = 10_000
CHECKPOINTS = (100, 1_000, 10_000)
Q_GAMES = 50_000
EPSILONS = (0.2, 0.0)
EVAL_GAMES = 10_000
BLOCK = 1_000
MAX_ACTIONS = 100
MB_TOL, MB_MAX_SWEEPS = 1e-6, 10_000
DEALER = range(1, 11)
SUMS = {0: range(4, 22), 1: range(12, 22)}   # observable decision sums by ace flag
SEED_COLORS = {11: "#257de0", 22: "#f47230", 33: "#00b894"}


def make_env():
    return gym.make("Blackjack-v1", natural=False, sab=False)


def obs_state(obs):
    return (int(obs[0]), int(obs[1]), int(obs[2]))


def play_game(env, choose, seed=None, on_step=None):
    """Play one game. Returns (steps, total_reward, cut_off).

    steps: list of (s, a, r, s2, raw_next_obs, terminated). s2 == END when the
    game ended. seed is passed only on the first reset of a run.
    """
    obs, _ = env.reset(seed=seed) if seed is not None else env.reset()
    s, steps, total = obs_state(obs), [], 0.0
    for _ in range(MAX_ACTIONS):
        a = choose(s)
        obs2, r, terminated, truncated, _ = env.step(a)
        r = float(r)
        s2 = END if terminated else obs_state(obs2)
        steps.append((s, a, r, s2, obs_state(obs2), terminated))
        total += r
        if on_step:
            on_step(s, a, r, s2)
        if terminated:
            return steps, total, False
        if truncated:
            break
        s = s2
    return steps, total, True


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def all_states():
    return [(p, d, ace) for ace in (0, 1) for p in SUMS[ace] for d in DEALER]


def grid_text(title, ace, cell):
    """Rows = player sum, columns = dealer showing card."""
    lines = [f"{title}  [{'usable ace' if ace else 'no usable ace'}]",
             "sum |" + "".join(f"{('A' if d == 1 else d):>8}" for d in DEALER)]
    for p in SUMS[ace]:
        lines.append(f"{p:3d} |" + "".join(f"{cell((p, d, ace)):>8}" for d in DEALER))
    return "\n".join(lines) + "\n"


# ===================================================== fixed-policy evaluation
def run_fixed(out_dir, log):
    base = os.path.join(out_dir, "fixed_policy")
    conv_rows, compare_rows = [], []
    snapshots = {}
    for seed in SEEDS:
        env = make_env()
        games, cutoffs, log_rows = [], [], []
        for g in range(1, FIXED_GAMES + 1):
            steps, total, cut = play_game(env, fixed_policy_obs, seed=seed if g == 1 else None)
            for i, (s, a, r, s2, raw, term) in enumerate(steps, 1):
                log_rows.append([seed, g, i, *s, a, ACTION_NAME[a], r, *raw, int(term),
                                 "END" if s2 == END else "%d|%d|%d" % s2, int(cut)])
            games.append((g, steps, cut))
            if cut:
                cutoffs.append(g)
        env.close()
        write_csv(os.path.join(base, "logs", f"games_seed{seed}.csv"),
                  ["seed", "game", "step", "player_sum", "dealer_showing", "usable_ace",
                   "action", "action_name", "reward", "next_player_sum", "next_dealer_showing",
                   "next_usable_ace", "terminal", "learner_next_state", "cut_off"], log_rows)
        log(f"[fixed] seed {seed}: {FIXED_GAMES} games, {len(log_rows)} transitions, "
            f"{len(cutoffs)} cut-offs {cutoffs[:10]}")

        mb, mc, td = ModelBased(), EveryVisitMC(GAMMA), TD0(ALPHA, GAMMA)
        value_rows, text = [], []
        for g, steps, cut in games:
            if not cut:   # cut-off games are excluded: no complete return / end
                ep = [(s, a, r, s2) for s, a, r, s2, *_ in steps]
                for s, a, r, s2 in ep:
                    mb.observe(s, a, r, s2)
                    td.update(s, r, s2)
                mc.process_episode(ep)
            if g not in CHECKPOINTS:
                continue
            res = mb.evaluate(fixed_policy_obs, GAMMA, tol=MB_TOL, max_sweeps=MB_MAX_SWEEPS)
            Vmc = mc.V()
            unobserved_pairs = sum(1 for s in all_states() for a in ACTIONS
                                   if mb.n_sa[(s, a)] == 0)
            conv_rows.append([seed, g, res["sweeps"], res["converged"], res["last_delta"],
                              len(res["missing"]), len(res["affected"]),
                              sum(1 for s in all_states() if mc.n[s] == 0), unobserved_pairs])
            if not res["converged"]:
                log(f"[fixed] WARNING seed {seed} after {g} games: model-based did NOT converge "
                    f"({res['sweeps']} sweeps, delta {res['last_delta']:.2e})")
            snap = {}
            for s in all_states():
                n = mc.n[s]
                if n == 0:
                    mbv = mcv = tdv = None
                    status = "missing (never visited)"
                else:
                    mbv, mcv, tdv = res["V"][s], Vmc[s], td.V[s]
                    status = "affected by missing successor" if s in res["affected"] else "observed"
                snap[s] = (mbv, mcv, tdv, n)
                value_rows.append([seed, g, *s, n, "" if mbv is None else mbv,
                                   "" if mcv is None else mcv, "" if tdv is None else tdv, status])
            snapshots[(seed, g)] = snap
            for ace in (0, 1):
                fmt = lambda v: "--" if v is None else f"{v:+.3f}"
                text.append(grid_text(f"seed {seed}, {g} games, VISITS", ace,
                                      lambda s: snap[s][3] or "--"))
                for k, name in enumerate(("MODEL-BASED V", "MONTE CARLO V", "TD(0) V")):
                    text.append(grid_text(f"seed {seed}, {g} games, {name}", ace,
                                          lambda s, k=k: fmt(snap[s][k])))
        write_csv(os.path.join(base, f"values_seed{seed}.csv"),
                  ["seed", "games", "player_sum", "dealer_showing", "usable_ace", "visits",
                   "model_based", "monte_carlo", "td0", "status"], value_rows)
        with open(os.path.join(base, f"value_tables_seed{seed}.txt"), "w") as f:
            f.write("'--' = no observed estimate (never visited). Values are NOT zero-filled.\n\n")
            f.write("\n".join(text))

    write_csv(os.path.join(base, "model_based_convergence.csv"),
              ["seed", "games", "sweeps", "converged", "last_delta", "missing_states",
               "affected_states", "unvisited_states_of_280", "unobserved_state_action_pairs_of_560"],
              conv_rows)

    # frequent vs rare states, chosen from seed 11 after 10,000 games
    final = snapshots[(SEEDS[0], CHECKPOINTS[-1])]
    visited = sorted((v[3], s) for s, v in final.items() if v[3] > 0)
    picks = [s for _, s in visited[-4:][::-1]] + [s for _, s in visited[:4]]
    for s in picks:
        for seed in SEEDS:
            for g in CHECKPOINTS:
                mbv, mcv, tdv, n = snapshots[(seed, g)][s]
                compare_rows.append(["frequent" if s in picks[:4] else "rare", *s, seed, g, n,
                                     mbv, mcv, tdv])
    write_csv(os.path.join(base, "state_comparison.csv"),
              ["kind", "player_sum", "dealer_showing", "usable_ace", "seed", "games", "visits",
               "model_based", "monte_carlo", "td0"], compare_rows)
    log("[fixed] frequent/rare comparison (seed 11, 10,000 games):")
    for s in picks:
        mbv, mcv, tdv, n = final[s]
        log(f"   {s}: n={n:5d}  MB {mbv:+.3f}  MC {mcv:+.3f}  TD {tdv:+.3f}")


# ================================================================ Q-learning
def evaluate_policy(choose, eval_seed):
    env = make_env()
    w = l = d = cut = 0
    total = 0.0
    for g in range(1, EVAL_GAMES + 1):
        _, r, c = play_game(env, choose, seed=eval_seed if g == 1 else None)
        if c:
            cut += 1
            continue
        total += r
        w += r > 0
        l += r < 0
        d += r == 0
    env.close()
    n = EVAL_GAMES - cut
    return dict(games=n, wins=w, losses=l, draws=d, mean=total / n if n else float("nan"), cutoffs=cut)


def run_q(out_dir, log):
    base = os.path.join(out_dir, "q_learning")
    summary, curves, baselines = [], {}, {}
    for seed in SEEDS:
        baselines[seed] = evaluate_policy(fixed_policy_obs, EVAL_SEED[seed])
    for eps in EPSILONS:
        tag = f"eps{eps}"
        for seed in SEEDS:
            env = make_env()
            rng = np.random.default_rng(seed)      # seeded action generator
            q = QLearner(ALPHA, GAMMA)

            def choose(s):
                if eps > 0 and rng.random() < eps:  # exploration branch
                    return int(rng.integers(len(ACTIONS)))
                return q.greedy(s, rng)

            rewards, train_cut = [], 0
            for g in range(1, Q_GAMES + 1):
                _, r, cut = play_game(env, choose, seed=seed if g == 1 else None,
                                      on_step=lambda s, a, r, s2: q.update(s, a, r, s2))
                if cut:
                    train_cut += 1
                rewards.append(r)
            env.close()
            curves[(eps, seed)] = np.array(rewards).reshape(-1, BLOCK).mean(axis=1)

            # frozen table -> greedy evaluation (no exploration, no updates)
            Qf = dict(q.Q)
            frozen = QLearner(ALPHA, GAMMA)
            frozen.Q.update(Qf)
            eval_rng = np.random.default_rng(EVAL_SEED[seed])
            ev = evaluate_policy(lambda s: frozen.greedy(s, eval_rng), EVAL_SEED[seed])
            bl = baselines[seed]
            for name, res in (("q_greedy", ev), ("baseline_hit_below_20", bl)):
                summary.append([eps, seed, EVAL_SEED[seed], name, res["games"], res["wins"],
                                res["losses"], res["draws"], res["mean"], res["cutoffs"],
                                train_cut if name == "q_greedy" else ""])
            log(f"[Q] eps={eps} seed={seed}: train mean {np.mean(rewards):+.4f}, cut-offs {train_cut}; "
                f"eval Q {ev['mean']:+.4f} (W{ev['wins']}/L{ev['losses']}/D{ev['draws']}) vs "
                f"baseline {bl['mean']:+.4f} (W{bl['wins']}/L{bl['losses']}/D{bl['draws']})")

            # tables
            rows = []
            for s in all_states():
                qs, qh = q.Q[(s, STICK)], q.Q[(s, HIT)]
                ns, nh = q.N[(s, STICK)], q.N[(s, HIT)]
                g_ = q.greedy_actions(s)
                greedy = "unvisited" if ns + nh == 0 else ("tie" if len(g_) > 1 else ACTION_NAME[g_[0]])
                rows.append([*s, qs, qh, ns, nh, greedy])
            write_csv(os.path.join(base, tag, f"q_table_seed{seed}.csv"),
                      ["player_sum", "dealer_showing", "usable_ace", "Q_stick", "Q_hit",
                       "N_stick", "N_hit", "greedy"], rows)
            sym = {"hit": "H", "stick": "S", "tie": "=", "unvisited": "."}
            gmap = {tuple(r[:3]): sym[r[-1]] for r in rows}
            with open(os.path.join(base, tag, f"policy_seed{seed}.txt"), "w") as f:
                f.write("H = hit, S = stick, '=' = tie, '.' = never visited\n\n")
                for ace in (0, 1):
                    f.write(grid_text(f"eps={eps} seed {seed} GREEDY POLICY", ace, lambda s: gmap[s]))
                    f.write(grid_text(f"eps={eps} seed {seed} VISITS stick/hit", ace,
                                      lambda s: f"{q.N[(s, STICK)]}/{q.N[(s, HIT)]}"))
                    f.write("\n")
            write_csv(os.path.join(base, tag, f"training_blocks_seed{seed}.csv"),
                      ["block_end_game", "mean_reward"],
                      [[(i + 1) * BLOCK, v] for i, v in enumerate(curves[(eps, seed)])])

    write_csv(os.path.join(base, "evaluation_summary.csv"),
              ["epsilon", "train_seed", "eval_seed", "policy", "games", "wins", "losses", "draws",
               "mean_reward", "eval_cutoffs", "train_cutoffs"], summary)
    plot(base, curves, summary)


def plot(base, curves, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(EPSILONS), figsize=(12, 4.6), sharey=True)
    x = np.arange(1, Q_GAMES // BLOCK + 1) * BLOCK
    for ax, eps in zip(axes, EPSILONS):
        for seed in SEEDS:
            c = SEED_COLORS[seed]
            ax.plot(x, curves[(eps, seed)], color=c, lw=2, label=f"training, seed {seed}")
            ev = next(r for r in summary if r[0] == eps and r[1] == seed and r[3] == "q_greedy")
            bl = next(r for r in summary if r[0] == eps and r[1] == seed and r[3] != "q_greedy")
            ax.axhline(ev[8], color=c, lw=1.5, ls="--")
            ax.plot(Q_GAMES * 1.04, ev[8], "o", color=c, ms=8, clip_on=False)
            ax.plot(Q_GAMES * 1.08, bl[8], "s", mfc="white", mec=c, mew=2, ms=8, clip_on=False)
        ax.set_title(f"Q-learning, epsilon = {eps}")
        ax.set_xlabel("training games (mean reward per block of 1,000)")
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xlim(0, Q_GAMES * 1.1)
    axes[0].set_ylabel("mean reward")
    from matplotlib.lines import Line2D
    extra = [Line2D([], [], color="#555", lw=1.5, ls="--", marker="o", ms=7,
                    label="evaluation: frozen greedy Q (10,000 games)"),
             Line2D([], [], color="#555", lw=0, marker="s", mfc="white", mew=2, ms=7,
                    label="evaluation: baseline hit-below-20")]
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h + extra, l + [e.get_label() for e in extra], loc="lower center", ncol=5,
               frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(os.path.join(base, "training_vs_evaluation.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("all", "fixed", "q"), default="all")
    ap.add_argument("--out", default="outputs/simulated")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, f"run_log_{args.part}.txt"), "w")

    def log(msg):
        print(msg)
        logf.write(msg + "\n")
        logf.flush()

    import matplotlib
    versions = (f"python {platform.python_version()}\ngymnasium {gym.__version__}\n"
                f"numpy {np.__version__}\nmatplotlib {matplotlib.__version__}\n"
                "env: Blackjack-v1, natural=False, sab=False\n")
    with open(os.path.join(args.out, "versions.txt"), "w") as f:
        f.write(versions)
    log(versions)
    if args.part in ("all", "fixed"):
        run_fixed(args.out, log)
    if args.part in ("all", "q"):
        run_q(args.out, log)
    log(f"Done. Outputs in {args.out}/")


if __name__ == "__main__":
    main()
