"""Part C: reproduce the Part B paper calculations from the supplied histories.

Run from the repository root:
    python paper_replay.py
Reads data/paper-games.csv, data/states.csv and paper/paper-results.csv.
Writes everything to outputs/paper-replay/.
"""
import argparse
import csv
import os
import sys
from collections import OrderedDict

from learners import (ACTIONS, ACTION_NAME, END, HIT, STICK, EveryVisitMC,
                      ModelBased, QLearner, TD0)

GAMMA, ALPHA = 1.0, 0.1
MB_SWEEPS, MC_PASSES, TD_PASSES, Q_PASSES = 2, 1, 2, 2

# Accepted header names (case-insensitive). Add yours here if the CSV differs.
ALIASES = {
    "game": ["game", "game_id", "episode", "episode_id"],
    "step": ["step", "t", "step_id"],
    "state": ["state", "s", "state_label", "label"],
    "action": ["action", "a"],
    "next_state": ["next_state", "next", "s_next", "next state", "successor"],
    "reward": ["reward", "r"],
}
STATE_ALIASES = {
    "label": ["label", "state", "state_label", "name"],
    "player_sum": ["player_sum", "player sum", "sum", "player"],
    "dealer": ["dealer_showing", "dealer shows", "dealer", "dealer_card"],
    "ace": ["usable_ace", "usable ace", "usable ace?", "ace"],
}


class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, *args):
        line = " ".join(str(a) for a in args)
        print(line)
        self.f.write(line + "\n")


def find_cols(header, aliases, path):
    norm = {h.strip().lower(): h for h in header}
    cols = {}
    for key, names in aliases.items():
        for n in names:
            if n in norm:
                cols[key] = norm[n]
                break
    return cols


def parse_action(x):
    x = str(x).strip().lower()
    if x in ("1", "hit", "h"):
        return HIT
    if x in ("0", "stick", "s", "stand"):
        return STICK
    raise ValueError(f"unknown action {x!r}")


def parse_next(x):
    x = str(x).strip()
    return END if x.lower() in ("end", "terminal", "") else x


def load_games(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = find_cols(reader.fieldnames, ALIASES, path)
        need = [k for k in ALIASES if k not in cols]
        if need:
            sys.exit(f"{path}: columns {reader.fieldnames} do not match; missing {need}. "
                     "Add the header names to ALIASES in paper_replay.py.")
        rows = list(reader)
    games = OrderedDict()
    for row in sorted(rows, key=lambda r: (int(r[cols["game"]]), int(r[cols["step"]]))):
        g = int(row[cols["game"]])
        games.setdefault(g, []).append((
            row[cols["state"]].strip(), parse_action(row[cols["action"]]),
            float(row[cols["reward"]]), parse_next(row[cols["next_state"]])))
    return games


def load_states(path):
    if not os.path.exists(path):
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = find_cols(reader.fieldnames, STATE_ALIASES, path)
        if "label" not in cols:
            return {}
        return {r[cols["label"]].strip(): {k: r[c].strip() for k, c in cols.items()}
                for r in reader}


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default="data/paper-games.csv")
    ap.add_argument("--states", default="data/states.csv")
    ap.add_argument("--paper", default="paper/paper-results.csv")
    ap.add_argument("--out", default="outputs/paper-replay")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    out = Tee(os.path.join(args.out, "replay_log.txt"))

    games = load_games(args.games)
    states_info = load_states(args.states)
    labels = sorted({s for g in games.values() for s, *_ in g}
                    | {s2 for g in games.values() for *_, s2 in g if s2 != END})

    # Fixed policy, read from the histories and checked against "hit below 20".
    policy_map = {}
    for g in games.values():
        for s, a, _, _ in g:
            if policy_map.setdefault(s, a) != a:
                sys.exit(f"state {s} has two different actions in the histories")
    for s in labels:
        info = states_info.get(s, {})
        if "player_sum" in info:
            expected = HIT if int(info["player_sum"]) < 20 else STICK
            if s in policy_map and policy_map[s] != expected:
                out(f"WARNING: state {s} action differs from hit-below-20")
            policy_map.setdefault(s, expected)
    policy = lambda s: policy_map[s]

    out(f"Parameters: gamma={GAMMA}, alpha={ALPHA}, init=0")
    out("States:", ", ".join(f"{s}={states_info.get(s, {})}" for s in labels))
    out("Policy:", ", ".join(f"{s}:{ACTION_NAME[policy_map[s]]}" for s in labels))
    out("Histories:")
    for g, eps in games.items():
        for i, (s, a, r, s2) in enumerate(eps, 1):
            out(f"  game {g} step {i}: {s} {ACTION_NAME[a]} -> {s2}  r={r:+g}")

    prog = OrderedDict()   # (method, item, stage) -> value

    # ------------------------------------------------------------ model-based
    out("\n=== Model-based learning ===")
    mb = ModelBased()
    for eps in games.values():
        for s, a, r, s2 in eps:
            mb.observe(s, a, r, s2)
    model = mb.model()
    rows = []
    for (s, a), outs in model.items():
        out(f"  N({s},{ACTION_NAME[a]}) = {mb.n_sa[(s, a)]}")
        for s2, n, p, rbar in outs:
            out(f"    -> {s2}: count {n}, P = {n}/{mb.n_sa[(s, a)]} = {p:.6f}, mean R = {rbar:+.6f}")
            rows.append([s, ACTION_NAME[a], s2, n, mb.n_sa[(s, a)], p, rbar])
            prog[("model_based", f"P({s},{ACTION_NAME[a]}->{s2})", "model")] = p
            prog[("model_based", f"R({s},{ACTION_NAME[a]}->{s2})", "model")] = rbar
    unobserved = [(s, a) for s in labels for a in ACTIONS if (s, a) not in model]
    out("  Unobserved pairs:", ", ".join(f"({s},{ACTION_NAME[a]})" for s, a in unobserved))
    for s, a in unobserved:
        rows.append([s, ACTION_NAME[a], "UNOBSERVED", 0, 0, "", ""])
    write_csv(os.path.join(args.out, "model.csv"),
              ["state", "action", "next_state", "count", "n_state_action", "prob", "mean_reward"], rows)

    res = mb.evaluate(policy, GAMMA, n_sweeps=MB_SWEEPS)
    rows = [[0] + [0.0] * len(labels)]
    prevV = {s: 0.0 for s in labels}
    for k, V in enumerate(res["history"], 1):
        out(f"  Sweep {k}:")
        for s in labels:
            terms = " + ".join(f"{p:.4f}*({r:+g} + {0.0 if s2 == END else prevV[s2]:.4f})"
                               for s2, _, p, r in model[(s, policy(s))])
            out(f"    V{k}({s}) = {terms} = {V[s]:.6f}")
            prog[("model_based", f"V({s})", f"sweep{k}")] = V[s]
        rows.append([k] + [V[s] for s in labels])
        prevV = V
    write_csv(os.path.join(args.out, "model_based_sweeps.csv"), ["sweep"] + labels, rows)

    # ------------------------------------------------------------ Monte Carlo
    out("\n=== Every-visit Monte Carlo ===")
    mc = EveryVisitMC(GAMMA)
    rows = []
    for _ in range(MC_PASSES):
        for g, eps in games.items():
            for s, G in mc.process_episode(eps):
                out(f"  game {g}: return from {s} = {G:+g}")
                rows.append([g, s, G])
    write_csv(os.path.join(args.out, "mc_returns.csv"), ["game", "state", "return"], rows)
    Vmc = mc.V()
    for s in labels:
        out(f"  V({s}) = {mc.total[s]:+g}/{mc.n[s]} = {Vmc.get(s, float('nan')):.6f}")
        prog[("mc", f"V({s})", "final")] = Vmc.get(s, 0.0)
        prog[("mc", f"N({s})", "final")] = mc.n[s]
    write_csv(os.path.join(args.out, "mc_values.csv"), ["state", "n", "sum_returns", "V"],
              [[s, mc.n[s], mc.total[s], Vmc.get(s, "")] for s in labels])

    # ------------------------------------------------------------------ TD(0)
    out("\n=== TD(0) ===")
    td = TD0(ALPHA, GAMMA)
    rows = []
    for p in range(1, TD_PASSES + 1):
        for g, eps in games.items():
            for i, (s, a, r, s2) in enumerate(eps, 1):
                u = td.update(s, r, s2)
                out(f"  pass {p} game {g} step {i}: V({s}) old {u['old']:.6f}, r {r:+g}, "
                    f"V({s2}) {u['successor']:.6f}, target {u['target']:.6f}, new {u['new']:.6f}")
                rows.append([p, g, i, s, s2, u["old"], r, u["successor"], u["target"], u["new"]])
                prog[("td", f"V({s})", f"pass{p} game{g} step{i}")] = u["new"]
        for s in labels:
            prog[("td", f"V({s})", f"after pass{p}")] = td.V[s]
        out(f"  after pass {p}: " + ", ".join(f"{s}={td.V[s]:.6f}" for s in labels))
    write_csv(os.path.join(args.out, "td_updates.csv"),
              ["pass", "game", "step", "state", "next_state", "old", "reward", "successor_value",
               "target", "new"], rows)

    # ------------------------------------------------------------- Q-learning
    out("\n=== Q-learning ===")
    q = QLearner(ALPHA, GAMMA)
    rows = []
    for p in range(1, Q_PASSES + 1):
        for g, eps in games.items():
            for i, (s, a, r, s2) in enumerate(eps, 1):
                u = q.update(s, a, r, s2)
                an = ACTION_NAME[a]
                out(f"  pass {p} game {g} step {i}: Q({s},{an}) old {u['old']:.6f}, r {r:+g}, "
                    f"maxQ({s2}) {u['max_next']:.6f}, target {u['target']:.6f}, new {u['new']:.6f}")
                rows.append([p, g, i, s, an, s2, u["old"], r, u["max_next"], u["target"], u["new"]])
                prog[("q", f"Q({s},{an})", f"pass{p} game{g} step{i}")] = u["new"]
        for s in labels:
            for a in ACTIONS:
                prog[("q", f"Q({s},{ACTION_NAME[a]})", f"after pass{p}")] = q.Q[(s, a)]
    write_csv(os.path.join(args.out, "q_updates.csv"),
              ["pass", "game", "step", "state", "action", "next_state", "old", "reward",
               "max_next", "target", "new"], rows)

    # ---------------------------------------------------------- final tables
    out("\n=== Final tables ===")
    out(f"{'state':6}{'MB V2':>10}{'MC V':>10}{'MC N':>6}{'TD V':>10}"
        f"{'Q stick':>10}{'Q hit':>10}  greedy")
    rows = []
    for s in labels:
        g = q.greedy_actions(s)
        greedy = "tie" if len(g) > 1 else ACTION_NAME[g[0]]
        untried = [ACTION_NAME[a] for a in ACTIONS if q.N[(s, a)] == 0]
        out(f"{s:6}{res['V'][s]:10.5f}{Vmc.get(s, 0):10.5f}{mc.n[s]:6d}{td.V[s]:10.5f}"
            f"{q.Q[(s, STICK)]:10.5f}{q.Q[(s, HIT)]:10.5f}  {greedy}"
            + (f"  (untried: {', '.join(untried)})" if untried else ""))
        rows.append([s, res["V"][s], Vmc.get(s, ""), mc.n[s], td.V[s],
                     q.Q[(s, STICK)], q.Q[(s, HIT)], greedy, ";".join(untried)])
    write_csv(os.path.join(args.out, "final_tables.csv"),
              ["state", "model_based_V2", "mc_V", "mc_N", "td_V", "Q_stick", "Q_hit",
               "greedy", "untried"], rows)

    # ------------------------------------------------- paper vs program
    out("\n=== Paper vs program ===")
    paper = OrderedDict()
    if os.path.exists(args.paper):
        with open(args.paper, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                paper[(r["method"], r["item"], r["stage"])] = r["paper_value"]
    else:
        out(f"  {args.paper} not found: only program values are written.")
    rows, n_diff = [], 0
    for key, val in prog.items():
        pv = paper.get(key, "")
        diff = "" if pv == "" else val - float(pv)
        flag = "" if diff == "" or abs(diff) < 5e-4 else "CHECK"
        n_diff += flag == "CHECK"
        rows.append(list(key) + [pv, repr(val), diff, flag])
    write_csv(os.path.join(args.out, "comparison.csv"),
              ["method", "item", "stage", "paper", "program", "difference", "flag"], rows)
    out(f"  {len(rows)} values compared, {sum(1 for r in rows if r[3] != '')} with paper values, "
        f"{n_diff} differences >= 5e-4 (see comparison.csv)")
    out(f"\nOutputs written to {args.out}/")


if __name__ == "__main__":
    main()
