"""
Smart Baggage Tug Fleet  (v2)
=============================
A fleet of goal-based (utility-aware) tugs that move bags through single-lane
luggage tunnels to the correct flight gates.

What is new compared with v1
----------------------------
1. FLEET with V2V sharing   - tugs pool what they sense about blocked tunnels.
2. ONLINE RISK LEARNING     - the fleet estimates each tunnel's blockage hazard
                              from observations and routes by *expected* cost.
3. DEADLINE-AWARE TOURS     - a tug carries up to 3 bags and picks the gate
                              ORDER that minimises travel + weighted lateness.
4. SMART BATCHING           - bags are loaded by urgency and by how cheaply they
                              fit into the tour (not first-come-first-served).
5. NOISY TAG SCANNING       - low-confidence reads are re-scanned; wrong
                              deliveries are caught by gate verification.
6. TRAFFIC RULES            - single-lane tunnels: no head-on entry, max 2 tugs
                              per direction; congestion is priced into routes.
7. ENERGY AWARENESS         - tours are only started if the tug can finish and
                              still reach the charger; chargers have limited slots.
8. BASELINE COMPARISON      - same bags, same blockages, naive policy vs smart.

Run :  python baggage_tug_v2.py                     (demo + comparison + plots)
       python baggage_tug_v2.py --seeds 30 --tugs 3 --bags 30
       In Colab/Jupyter:  main()   or   compare(20)
"""
import argparse
import heapq
import itertools
import math
import random
import statistics
from collections import defaultdict
from dataclasses import dataclass, field

# ======================================================================
# 1. MAP
# ======================================================================
NODES = {
    "HUB": (0, 0), "CHG": (0, 3),
    "J1": (3, 0), "J2": (6, 0), "J3": (3, 3), "J4": (6, 3), "J5": (9, 1.5),
    "G1": (8, -2), "G2": (11, 3), "G3": (3, 6), "G4": (7, 6),
}
EDGES = [
    ("HUB", "J1"), ("HUB", "CHG"), ("CHG", "J3"), ("J1", "J2"), ("J1", "J3"),
    ("J2", "J4"), ("J3", "J4"), ("J2", "G1"), ("J4", "G4"), ("J3", "G3"),
    ("G3", "G4"), ("J2", "J5"), ("J4", "J5"), ("J5", "G2"),
]
GATES = ["G1", "G2", "G3", "G4"]

SPEED = 1.5            # distance units per tick (1 tick = 1 minute)
MAX_BATTERY = 70.0
CHARGE_RATE = 5.0      # battery units per tick
CHARGER_SLOTS = 2
CAPACITY = 3
MEAN_BLOCK = 12        # expected blockage duration (ticks)
RISK_PENALTY = 12.0    # extra ticks a blocked tunnel is assumed to cost
LATE_WEIGHT = 4.0      # utility weight of one weighted minute of lateness
BATCH_THRESHOLD = 12.0 # max utility loss accepted when adding a bag to a tour


def dist(a, b):
    (x1, y1), (x2, y2) = NODES[a], NODES[b]
    return math.hypot(x1 - x2, y1 - y2)


def ek(a, b):
    """Undirected edge key."""
    return (a, b) if a < b else (b, a)


GRAPH = {n: {} for n in NODES}
for _a, _b in EDGES:
    GRAPH[_a][_b] = GRAPH[_b][_a] = dist(_a, _b)

# Hidden truth the agents must LEARN: some tunnels are accident-prone.
TRUE_HAZARD = {ek(a, b): 0.004 for a, b in EDGES}
TRUE_HAZARD[ek("J3", "J4")] = 0.035
TRUE_HAZARD[ek("J2", "J4")] = 0.030
TRUE_HAZARD[ek("J1", "J3")] = 0.020
PROTECTED = {ek(a, b) for a, b in EDGES if {"HUB", "CHG"} & {a, b}}

# flight -> (gate, bag cut-off time in minutes)
FLIGHTS = {"EK404": ("G4", 70), "AI101": ("G1", 85), "BA202": ("G2", 100),
           "LH303": ("G3", 110), "QF505": ("G2", 140)}


# ======================================================================
# 2. BAGS, BELIEFS, ENVIRONMENT
# ======================================================================
@dataclass
class Bag:
    bid: int
    flight: str
    arrive: int
    weight: int                      # 1 normal, 3 tight connection
    read_flight: str = None          # what the scanner *thinks* the tag says
    conf: float = 1.0

    @property
    def gate(self):      return FLIGHTS[self.flight][0]        # truth
    @property
    def bgate(self):     return FLIGHTS[self.read_flight][0]   # believed
    @property
    def deadline(self):  return FLIGHTS[self.flight][1]


def noisy_scan(bag, rng):
    if rng.random() < 0.12:
        wrong = rng.choice([f for f in FLIGHTS if f != bag.flight])
        return wrong, rng.uniform(0.35, 0.85)
    return bag.flight, rng.uniform(0.88, 1.0)


class Beliefs:
    """What a tug (or the whole fleet, if shared) believes about tunnels."""
    def __init__(self):
        self.blocked_until = {}
        self.events = defaultdict(float)
        self.exposure = defaultdict(float)
        self.last_state, self.last_t = {}, {}

    def observe(self, e, blocked, t):
        if self.last_t.get(e) == t:
            return
        self.last_t[e] = t
        self.exposure[e] += 1
        if blocked:
            if not self.last_state.get(e):
                self.events[e] += 1                 # a new blockage episode
            self.blocked_until[e] = t + MEAN_BLOCK
        else:
            self.blocked_until.pop(e, None)
        self.last_state[e] = blocked

    def is_blocked(self, e, t):
        return self.blocked_until.get(e, -1) > t

    def hazard(self, e):                            # blockages per tick
        return (self.events[e] + 0.3) / (self.exposure[e] + 60.0)

    def p_block(self, e):                           # P(blocked when we arrive)
        lam = self.hazard(e) * MEAN_BLOCK
        return lam / (1 + lam)


class Env:
    def __init__(self, seed, n_bags, blocks=True):
        self.world_rng = random.Random(seed * 7 + 1)    # blockages
        self.scan_rng = random.Random(seed * 13 + 5)    # re-scans
        bag_rng = random.Random(seed)                   # bag stream
        self.t = 0
        self.blocks = blocks
        self.total = n_bags
        self.blocked = {}
        self.traffic = defaultdict(list)                # edge -> [(tid,(a,b))]
        self.charging = set()
        self.hub_queue, self.delivered, self.logs = [], [], []
        bags = []
        for i in range(n_bags):
            f = bag_rng.choice(list(FLIGHTS))
            b = Bag(i + 1, f, bag_rng.randint(0, 60), 3 if bag_rng.random() < 0.12 else 1)
            b.read_flight, b.conf = noisy_scan(b, bag_rng)
            bags.append(b)
        self.pending = sorted(bags, key=lambda b: b.arrive)

    def log(self, msg):
        self.logs.append(f"[t={self.t:4d}] {msg}")

    def is_blocked(self, e):
        return self.blocked.get(e, -1) > self.t

    def step_world(self):
        while self.pending and self.pending[0].arrive <= self.t:
            self.hub_queue.append(self.pending.pop(0))
        if self.blocks:
            for e, h in TRUE_HAZARD.items():
                if e in PROTECTED or self.is_blocked(e):
                    continue
                if self.world_rng.random() < h:
                    self.blocked[e] = self.t + self.world_rng.randint(8, 18)
                    self.log(f"!! tunnel {e[0]}-{e[1]} blocked")

    # traffic rules --------------------------------------------------------
    def can_enter(self, e, a, b):
        same = sum(1 for _, d in self.traffic[e] if d == (a, b))
        opp = sum(1 for _, d in self.traffic[e] if d == (b, a))
        return opp == 0 and same < 2

    def opposed(self, e, a, b):
        return any(d == (b, a) for _, d in self.traffic[e])

    def done(self):
        return len(self.delivered) == self.total


# ======================================================================
# 3. THE TUG (goal formulation -> planning -> action)
# ======================================================================
class Tug:
    def __init__(self, tid, smart, beliefs):
        self.tid, self.smart, self.beliefs = tid, smart, beliefs
        self.node, self.cargo = "HUB", []
        self.battery = MAX_BATTERY
        self.moving, self.edge, self.dest, self.remaining = False, None, None, 0
        self.busy_until = 0
        self.need_charge = self.charging = False
        self.goal, self.expected_next = None, None
        self.trace = [(0, "HUB")]
        self.distance = 0.0
        self.waits = self.replans = self.rescans = self.misroutes = self.tows = 0

    # ---- cost model --------------------------------------------------------
    def edge_cost(self, a, b, env):
        e = ek(a, b)
        if self.beliefs.is_blocked(e, env.t):
            return math.inf
        c = dist(a, b) / SPEED
        if self.smart:
            c += self.beliefs.p_block(e) * RISK_PENALTY      # learned risk
            if env.opposed(e, a, b):
                c += 3.0                                     # congestion
        return c

    def astar(self, start, goal, env):
        h = lambda n: dist(n, goal) / SPEED                  # admissible
        pq, best = [(h(start), 0.0, start, [start])], {start: 0.0}
        while pq:
            _, g, n, path = heapq.heappop(pq)
            if n == goal:
                return path, g
            if g > best.get(n, 1e9):
                continue
            for nb in GRAPH[n]:
                c = self.edge_cost(n, nb, env)
                if g + c < best.get(nb, 1e9):
                    best[nb] = g + c
                    heapq.heappush(pq, (g + c + h(nb), g + c, nb, path + [nb]))
        return None, math.inf

    @staticmethod
    def path_len(path):
        return sum(dist(a, b) for a, b in zip(path, path[1:]))

    # ---- tour planning (smart) --------------------------------------------
    def tour_value(self, order, bags, start, env, cache):
        """Utility cost of visiting gates in `order`: time + weighted lateness."""
        t, node, tot_dist, arrival = env.t, start, 0.0, {}
        for g in order:
            if (node, g) not in cache:
                cache[(node, g)] = self.astar(node, g, env)
            path, c = cache[(node, g)]
            if path is None:
                return math.inf, math.inf, None
            t += c + 1                                        # +1 unloading
            tot_dist += self.path_len(path)
            arrival[g] = t
            node = g
        late = sum(b.weight * max(0.0, arrival[b.bgate] - b.deadline) for b in bags)
        return (t - env.t) + LATE_WEIGHT * late, tot_dist, node

    def best_tour(self, bags, start, env, cache=None):
        cache = {} if cache is None else cache
        gates = sorted({b.bgate for b in bags})
        results = []
        for order in itertools.permutations(gates):
            v, d, last = self.tour_value(order, bags, start, env, cache)
            results.append((v, order, d, last))
        return min(results, key=lambda r: r[0])

    # ---- loading policy -----------------------------------------------------
    def choose_load(self, env):
        room = CAPACITY - len(self.cargo)
        if not self.smart:
            return env.hub_queue[:room]                       # FIFO
        cache = {}
        cands = sorted(env.hub_queue, key=lambda b: (b.deadline - env.t) / b.weight)[:10]
        chosen = list(self.cargo) + [cands[0]]
        cands = cands[1:]
        base = self.best_tour(chosen, "HUB", env, cache)[0]
        while len(chosen) < CAPACITY and cands:
            trial = min(((self.best_tour(chosen + [b], "HUB", env, cache)[0], b)
                         for b in cands), key=lambda x: x[0])
            if trial[0] - base <= BATCH_THRESHOLD:
                chosen.append(trial[1]); cands.remove(trial[1]); base = trial[0]
            else:
                break
        return [b for b in chosen if b not in self.cargo]

    def verify(self, bag, env):
        tries = 0
        while bag.conf < 0.9 and tries < 2:
            f, c = noisy_scan(bag, env.scan_rng)
            tries += 1
            self.rescans += 1
            if c > bag.conf:
                bag.read_flight, bag.conf = f, c
        return tries

    # ---- goal formulation ---------------------------------------------------
    def low_threshold(self):
        return 0.4 * MAX_BATTERY if self.smart else 20.0

    def formulate_goal(self, env):
        if self.need_charge:
            return "CHG"
        if self.cargo:
            if self.smart:
                v, order, d, last = self.best_tour(self.cargo, self.node, env)
                if math.isinf(v):
                    return None                       # no known route: wait for tunnels to clear
                if order:
                    # hysteresis: avoid flip-flopping between equal tours
                    keep = [self.best_tour_first(self.goal, env)] if self.goal in order else []
                    first = order[0]
                    if keep and keep[0] is not None and keep[0] <= v + 1.5:
                        first = self.goal
                    back, _ = self.astar(last, "CHG", env)
                    need = d + (self.path_len(back) if back else 20) + 6
                    if self.battery < need:
                        self.need_charge = True
                        env.log(f"T{self.tid} battery {self.battery:.0f} < {need:.0f} needed -> charge first")
                        return "CHG"
                    return first
            gates = {b.bgate for b in self.cargo}             # baseline: nearest
            return min(gates, key=lambda g: self.astar(self.node, g, env)[1])
        if self.battery < self.low_threshold() and (env.hub_queue or not self.smart):
            self.need_charge = True
            return "CHG"
        if env.hub_queue or env.pending:
            return "HUB"
        if self.smart and self.battery < 0.7 * MAX_BATTERY and not env.done():
            self.need_charge = True                           # opportunistic top-up
            return "CHG"
        return None

    def best_tour_first(self, first, env):
        gates = sorted({b.bgate for b in self.cargo})
        cache, vals = {}, []
        for order in itertools.permutations(gates):
            if order[0] == first:
                vals.append(self.tour_value(order, self.cargo, self.node, env, cache)[0])
        return min(vals) if vals else None

    def charge_target(self, env):
        if self.smart and len(env.hub_queue) >= 4:
            return 0.7 * MAX_BATTERY
        return MAX_BATTERY

    # ---- acting at a node ------------------------------------------------------
    def sense(self, env):
        for nb in GRAPH[self.node]:
            e = ek(self.node, nb)
            self.beliefs.observe(e, env.is_blocked(e), env.t)

    def act_at_node(self, env):
        t = env.t
        if self.node in GATES and self.cargo:                 # unload + verify
            mine = [b for b in self.cargo if b.bgate == self.node]
            for b in mine:
                self.cargo.remove(b)
                if b.gate == self.node:
                    env.delivered.append((b, t))
                    late = max(0, t - b.deadline)
                    env.log(f"T{self.tid} delivered bag {b.bid} ({b.flight}) at {self.node}"
                            + (f"  LATE by {late}" if late else ""))
                else:
                    self.misroutes += 1
                    b.read_flight, b.conf = b.flight, 1.0
                    self.cargo.append(b)
                    env.log(f"T{self.tid} gate scanner REJECTED bag {b.bid}: belongs to {b.gate}")
            if mine:
                self.busy_until = t + 1
                return
        if (self.node == "HUB" and env.hub_queue and len(self.cargo) < CAPACITY
                and not self.need_charge and self.battery >= self.low_threshold()):
            chosen = self.choose_load(env)
            if chosen:
                extra = sum(self.verify(b, env) for b in chosen) if self.smart else 0
                for b in chosen:
                    env.hub_queue.remove(b)
                    self.cargo.append(b)
                env.log(f"T{self.tid} loaded bags {[b.bid for b in chosen]} -> gates "
                        f"{sorted({b.bgate for b in chosen})}" + (f" (+{extra} re-scans)" if extra else ""))
                self.busy_until = t + len(chosen) + extra
                return
        if self.node == "CHG" and self.need_charge:
            if not self.charging:
                if len(env.charging) < CHARGER_SLOTS:
                    self.charging = True
                    env.charging.add(self.tid)
                    env.log(f"T{self.tid} charging ({self.battery:.0f}/{MAX_BATTERY:.0f})")
                else:
                    self.waits += 1
                    self.busy_until = t + 1
                    return
            self.battery = min(MAX_BATTERY, self.battery + CHARGE_RATE)
            if self.battery >= self.charge_target(env):
                self.charging, self.need_charge = False, False
                env.charging.discard(self.tid)
            else:
                self.busy_until = t + 1
                return

    def decide_and_move(self, env):
        goal = self.formulate_goal(env)
        if goal != self.goal:
            self.expected_next = None
            if goal:
                env.log(f"T{self.tid} new goal: {goal}")
        self.goal = goal
        if goal is None or goal == self.node:
            return
        path, _ = self.astar(self.node, goal, env)
        if path is None:
            self.waits += 1
            return
        nxt = path[1]
        if self.expected_next is not None and nxt != self.expected_next:
            self.replans += 1
            env.log(f"T{self.tid} REROUTE: now going via {nxt}")
        e, d = ek(self.node, nxt), dist(self.node, nxt)
        if not env.can_enter(e, self.node, nxt):
            self.waits += 1
            return
        if self.battery < d:                                   # stranded
            self.tows += 1
            self.battery += 25
            self.busy_until = env.t + 15
            env.log(f"T{self.tid} STRANDED - towed")
            return
        self.expected_next = path[2] if len(path) > 2 else None
        env.traffic[e].append((self.tid, (self.node, nxt)))
        self.moving, self.edge, self.dest = True, e, nxt
        self.remaining = math.ceil(d / SPEED)
        self.battery -= d
        self.distance += d
        self.src = self.node

    def update(self, env):
        if self.moving:
            self.remaining -= 1
            if self.remaining > 0:
                return
            env.traffic[self.edge] = [x for x in env.traffic[self.edge] if x[0] != self.tid]
            self.node, self.moving = self.dest, False
            self.trace.append((env.t, self.node))
        self.sense(env)
        if env.t < self.busy_until:
            return
        self.act_at_node(env)
        if env.t < self.busy_until:
            return
        self.decide_and_move(env)


# ======================================================================
# 4. SIMULATION + METRICS
# ======================================================================
def simulate(seed=1, n_bags=30, n_tugs=3, smart=True, blocks=True, max_t=700):
    env = Env(seed, n_bags, blocks)
    shared = Beliefs()
    tugs = [Tug(i + 1, smart, shared if smart else Beliefs()) for i in range(n_tugs)]
    while not env.done() and env.t < max_t:
        env.step_world()
        k = env.t % n_tugs                                    # rotate priority
        for tug in tugs[k:] + tugs[:k]:
            tug.update(env)
        env.t += 1
    late = [max(0, t - b.deadline) for b, t in env.delivered]
    wlate = [b.weight * max(0, t - b.deadline) for b, t in env.delivered]
    res = {
        "on-time %": 100 * sum(1 for x in late if x == 0) / n_bags,
        "avg lateness (min)": sum(late) / n_bags,
        "weighted lateness": sum(wlate),
        "makespan (min)": env.t,
        "distance": sum(t.distance for t in tugs),
        "wait ticks": sum(t.waits for t in tugs),
        "reroutes": sum(t.replans for t in tugs),
        "misdeliveries": sum(t.misroutes for t in tugs),
        "towed": sum(t.tows for t in tugs),
    }
    return res, env, tugs, shared


def compare(n_seeds=20, n_bags=30, n_tugs=3, verbose=True):
    keys, out = None, {"naive": defaultdict(list), "smart": defaultdict(list)}
    for s in range(1, n_seeds + 1):
        for name, smart in (("naive", False), ("smart", True)):
            res = simulate(s, n_bags, n_tugs, smart)[0]
            keys = list(res)
            for k, v in res.items():
                out[name][k].append(v)
    if verbose:
        print(f"\n=== {n_seeds} scenarios, {n_bags} bags, {n_tugs} tugs "
              f"(mean over seeds; same bags & blockages for both) ===")
        print(f"{'metric':22s}{'naive':>10s}{'smart':>10s}{'change':>10s}")
        for k in keys:
            a, b = statistics.mean(out["naive"][k]), statistics.mean(out["smart"][k])
            ch = f"{100 * (b - a) / a:+.0f}%" if a else "  n/a"
            print(f"{k:22s}{a:10.1f}{b:10.1f}{ch:>10s}")
    return out


# ======================================================================
# 5. VISUALISATION
# ======================================================================
def plot_map(shared, tugs, path="baggage_tug_map.png"):
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import cm
    fig, axs = plt.subplots(1, 3, figsize=(17, 5))

    def base(ax, title):
        ax.set_title(title, fontsize=11, pad=22)
        ax.set_aspect("equal"); ax.axis("off")
        for n, (x, y) in NODES.items():
            ax.scatter(x, y, s=260 if n in GATES else 120,
                       marker="s" if n in GATES else "o",
                       color="#264653" if n in GATES else "#9aa5b1", zorder=3)
            ax.text(x, y + 0.45, n, ha="center", fontsize=8)

    def heat(ax, vals, title):
        base(ax, title)
        top = max(vals.values()) or 1
        for (a, b) in EDGES:
            (x1, y1), (x2, y2) = NODES[a], NODES[b]
            v = vals[ek(a, b)]
            ax.plot([x1, x2], [y1, y2], lw=2 + 7 * v / top,
                    color=cm.YlOrRd(0.15 + 0.85 * v / top), zorder=1)

    heat(axs[0], {ek(a, b): 100 * TRUE_HAZARD[ek(a, b)] if ek(a, b) not in PROTECTED else 0
                  for a, b in EDGES}, "TRUE blockage hazard (hidden, % per tick)")
    heat(axs[1], {ek(a, b): 100 * shared.hazard(ek(a, b)) for a, b in EDGES},
         "Hazard LEARNED by the fleet from sensing")
    base(axs[2], "Tug trajectories (smart fleet)")
    for a, b in EDGES:
        (x1, y1), (x2, y2) = NODES[a], NODES[b]
        axs[2].plot([x1, x2], [y1, y2], color="#dddddd", lw=2, zorder=0)
    colors = ["#e76f51", "#2a9d8f", "#e9c46a", "#6a4c93"]
    for tug in tugs:
        pts = [NODES[n] for _, n in tug.trace]
        off = (tug.tid - 2) * 0.12
        axs[2].plot([p[0] + off for p in pts], [p[1] + off for p in pts],
                    color=colors[(tug.tid - 1) % 4], lw=1.4, alpha=0.7,
                    label=f"Tug {tug.tid} ({tug.distance:.0f} u)")
    axs[2].legend(loc="lower left", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    return fig


def plot_compare(out, path="baggage_tug_compare.png"):
    import matplotlib.pyplot as plt
    metrics = ["on-time %", "weighted lateness", "makespan (min)",
               "distance", "wait ticks", "reroutes"]
    fig, axs = plt.subplots(2, 3, figsize=(13, 6))
    for ax, k in zip(axs.flat, metrics):
        vals = [statistics.mean(out[n][k]) for n in ("naive", "smart")]
        errs = [statistics.pstdev(out[n][k]) for n in ("naive", "smart")]
        ax.bar(["naive", "smart"], vals, yerr=errs, capsize=4,
               color=["#b0b7c3", "#2a9d8f"])
        ax.set_title(k, fontsize=10)
    plt.suptitle("Naive tug fleet vs smart tug fleet (mean ± sd over scenarios)")
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    return fig


# ======================================================================
# 6. MAIN
# ======================================================================
def main(seed=1, bags=30, tugs=3, seeds=20, show=45, plots=True):
    res, env, fleet, shared = simulate(seed, bags, tugs, True)
    print(f"--- event log (first {show} of {len(env.logs)} events, smart fleet, seed {seed}) ---")
    print("\n".join(env.logs[:show]))
    print("\n--- smart fleet result ---")
    for k, v in res.items():
        print(f"{k:22s}{v:10.1f}")
    out = compare(seeds, bags, tugs)
    if plots:
        try:
            import matplotlib.pyplot as plt
            plot_map(shared, fleet)
            plot_compare(out)
            print("\nsaved: baggage_tug_map.png, baggage_tug_compare.png")
            plt.show()
        except ImportError:
            print("(matplotlib not installed - skipping plots)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--bags", type=int, default=30)
    ap.add_argument("--tugs", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--log", type=int, default=45)
    ap.add_argument("--no-plots", action="store_true")
    a, _ = ap.parse_known_args()          # tolerant of Jupyter/Colab "-f" arg
    main(a.seed, a.bags, a.tugs, a.seeds, a.log, not a.no_plots)
