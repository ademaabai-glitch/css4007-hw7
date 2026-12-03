"""Tabular learners for HW7 Blackjack, written from scratch (no RL library).

All learners consume transitions (state, action, reward, next_state), where
next_state == END for terminal transitions. States are any hashable value
(paper labels like "A" or Gymnasium observations (sum, dealer, ace)).
"""
from collections import defaultdict

END = "END"
STICK, HIT = 0, 1
ACTIONS = (STICK, HIT)
ACTION_NAME = {STICK: "stick", HIT: "hit"}


def fixed_policy_obs(state):
    """Baseline for Gymnasium observations: hit below 20, stick at 20/21."""
    return HIT if state[0] < 20 else STICK


# ---------------------------------------------------------------- model-based
class ModelBased:
    """Learns counts, transition probabilities and mean rewards."""

    def __init__(self):
        self.n_sa = defaultdict(int)
        self.n_sas = defaultdict(int)
        self.r_sum = defaultdict(float)
        self.states = set()

    def observe(self, s, a, r, s2):
        self.n_sa[(s, a)] += 1
        self.n_sas[(s, a, s2)] += 1
        self.r_sum[(s, a, s2)] += r
        self.states.add(s)
        if s2 != END:
            self.states.add(s2)

    def model(self):
        """{(s,a): [(s2, count, prob, mean_reward), ...]}"""
        out = defaultdict(list)
        for (s, a, s2), n in sorted(self.n_sas.items(), key=lambda kv: str(kv[0])):
            out[(s, a)].append((s2, n, n / self.n_sa[(s, a)], self.r_sum[(s, a, s2)] / n))
        return dict(out)

    def evaluate(self, policy, gamma=1.0, tol=1e-6, max_sweeps=10000, n_sweeps=None):
        """Synchronous policy evaluation on the learned model (no max).

        n_sweeps fixed -> run exactly that many sweeps (paper replay).
        Otherwise stop when max change < tol or max_sweeps reached.
        States whose policy pair was never observed are 'missing': they keep
        a placeholder 0 that is NOT an estimate. States whose successors lead
        (directly or transitively) to a missing state are 'affected'.
        """
        model = self.model()
        states = sorted(self.states, key=str)
        missing = {s for s in states if (s, policy(s)) not in model}
        V = {s: 0.0 for s in states}
        history, converged, delta = [], False, 0.0
        limit = n_sweeps if n_sweeps is not None else max_sweeps
        sweeps = 0
        for _ in range(limit):
            newV = {}
            for s in states:
                if s in missing:
                    newV[s] = 0.0
                    continue
                newV[s] = sum(p * (r + gamma * (0.0 if s2 == END else V[s2]))
                              for s2, _, p, r in model[(s, policy(s))])
            delta = max((abs(newV[s] - V[s]) for s in states), default=0.0)
            V = newV
            sweeps += 1
            history.append(dict(V))
            if n_sweeps is None and delta < tol:
                converged = True
                break
        # transitive closure of "depends on a missing state"
        affected, changed = set(), True
        while changed:
            changed = False
            for s in states:
                if s in missing or s in affected:
                    continue
                succ = [s2 for s2, *_ in model[(s, policy(s))] if s2 != END]
                if any(x in missing or x in affected for x in succ):
                    affected.add(s)
                    changed = True
        return dict(V=V, history=history, sweeps=sweeps, converged=converged,
                    last_delta=delta, missing=missing, affected=affected)


# ------------------------------------------------------------ Monte Carlo
class EveryVisitMC:
    def __init__(self, gamma=1.0):
        self.gamma = gamma
        self.n = defaultdict(int)
        self.total = defaultdict(float)

    def process_episode(self, episode):
        """episode: list of (s, a, r, s2). Returns [(s, G)] in time order."""
        G, out = 0.0, []
        for s, a, r, s2 in reversed(episode):
            G = r + self.gamma * G
            out.append((s, G))
        out.reverse()
        for s, g in out:
            self.n[s] += 1
            self.total[s] += g
        return out

    def V(self):
        return {s: self.total[s] / n for s, n in self.n.items() if n > 0}


# ------------------------------------------------------------------- TD(0)
class TD0:
    def __init__(self, alpha=0.1, gamma=1.0):
        self.alpha, self.gamma = alpha, gamma
        self.V = defaultdict(float)
        self.n = defaultdict(int)

    def update(self, s, r, s2):
        old = self.V[s]
        succ = 0.0 if s2 == END else self.V[s2]
        target = r + self.gamma * succ
        new = old + self.alpha * (target - old)
        self.V[s] = new
        self.n[s] += 1
        return dict(state=s, old=old, reward=r, successor=succ, target=target, new=new)


# -------------------------------------------------------------- Q-learning
class QLearner:
    def __init__(self, alpha=0.1, gamma=1.0):
        self.alpha, self.gamma = alpha, gamma
        self.Q = defaultdict(float)
        self.N = defaultdict(int)

    def max_q(self, s):
        if s == END:
            return 0.0
        return max(self.Q[(s, a)] for a in ACTIONS)

    def update(self, s, a, r, s2):
        old = self.Q[(s, a)]
        m = self.max_q(s2)
        target = r + self.gamma * m
        new = old + self.alpha * (target - old)
        self.Q[(s, a)] = new
        self.N[(s, a)] += 1
        return dict(state=s, action=a, old=old, reward=r, max_next=m, target=target, new=new)

    def greedy_actions(self, s):
        best = max(self.Q[(s, a)] for a in ACTIONS)
        return [a for a in ACTIONS if self.Q[(s, a)] == best]

    def greedy(self, s, rng):
        """Greedy action; ties broken randomly with the seeded generator."""
        best = self.greedy_actions(s)
        return best[0] if len(best) == 1 else int(rng.choice(best))
