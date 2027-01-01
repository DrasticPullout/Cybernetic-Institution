"""A population of hungry learners. Each has its own balance, pays rent and wages, and learns only from money won or lost.
Workers produce signals; a learner hires and fires them. The treasury funds births and never bails anyone out.
usage: python3 eco.py synth | real"""
import heapq, json, math, os, random, statistics as st
FEE = 0.07                 # fee = FEE*p*(1-p) per contract. Assumed coefficient; API confirms only "quadratic".
RENT, WAGE = 0.01, 0.003   # dollars per event seen, and per hired worker per event
YOLK, POP, CAP = 20.0, 200, 600
WORKERS = ["longshot", "drift", "yes_bias", "series", "thin", "noise"]   # noise is a control
K = len(WORKERS)
logit = lambda p: math.log(p / (1 - p))
sig = lambda x: 1 / (1 + math.exp(-max(-30, min(30, x))))
clip = lambda p: max(.01, min(.99, p))

class Board:
    """Runs the workers. Uses only outcomes that have already settled."""
    def __init__(s, rng): s.h, s.rng = {}, rng
    def signals(s, e):
        m = clip((e["bid"] + e["ask"]) / 2); L = logit(m); n, r = s.h.get(e["series"], (0, 0.))
        return [L / 2, max(-2, min(2, L - logit(clip(e["mid6"])))), 1., 4 * r / (n + 5), L / 2 if e["vol"] < 100 else 0., s.rng.gauss(0, 1)]
    def settle(s, e, y):
        n, r = s.h.get(e["series"], (0, 0.)); s.h[e["series"]] = (n + 1, r + y - (e["bid"] + e["ask"]) / 2)

class Learner:
    def __init__(s, rng, bal, p=None):
        s.bal = s.peak = bal; s.alive = True; s.age = 0; s.credit = [0.] * K
        mut = lambda v, a: v * math.exp(rng.gauss(0, a))
        if p:
            s.w = [w + rng.gauss(0, .05) for w in p.w]; s.on = list(p.on)
            s.lr, s.bite, s.pain = mut(p.lr, .2), min(.2, mut(p.bite, .2)), min(.8, mut(p.pain, .1))
        else:
            s.w = [rng.gauss(0, .3) for _ in range(K)]; s.on = [rng.random() < .5 for _ in range(K)]
            s.lr, s.bite, s.pain = 10 ** rng.uniform(-2.5, -.5), rng.uniform(.01, .08), rng.uniform(.15, .5)
    def decide(s, e, x):
        """Returns (side, price, contracts) or None. Appetite is a share of what it has, so hunger shrinks it."""
        q = sig(logit(clip((e["bid"] + e["ask"]) / 2)) + sum(w * v for w, v, o in zip(s.w, x, s.on) if o))
        best = None
        for side, pr, win in ((1, e["ask"], q), (-1, 1 - e["bid"], 1 - q)):
            ev = win - pr - FEE * pr * (1 - pr)
            if ev > 0 and (best is None or ev > best[0]): best = (ev, side, pr)
        if not best: return None
        n = int(min(s.bal * s.bite, 50) / best[2])
        return (best[1], best[2], n) if n >= 1 else None
    def feel(s, rng, side, x, unit):
        """unit = profit per contract. Gains reinforce what was done, losses weaken it, hunger forces rewiring."""
        for k in range(K):
            if s.on[k]:
                g = unit * side * x[k]
                s.w[k] = max(-2, min(2, s.w[k] + s.lr * g)); s.credit[k] = .95 * s.credit[k] + .05 * g * (1 if s.w[k] >= 0 else -1)
        s.peak = max(s.peak, s.bal)
        if s.bal < s.peak * (1 - s.pain):
            hired = [k for k in range(K) if s.on[k]]; idle = [k for k in range(K) if not s.on[k]]
            if hired: s.on[min(hired, key=lambda k: s.credit[k])] = False
            if idle: k = rng.choice(idle); s.on[k] = True; s.w[k] = rng.gauss(0, .3); s.credit[k] = 0.
            s.peak = s.bal

def run(events, seed=0, null=False, pooled=False, hungry=True):
    """null: redraw outcomes from the market's own price, so no edge exists. pooled: everyone shares one stomach."""
    rng = random.Random(seed); board = Board(rng); pop = [Learner(rng, YOLK) for _ in range(POP)]
    treasury = 0.; q = []; c = 0; births = deaths = bets = 0; fees = living = trade = 0.
    def die(a):
        nonlocal treasury, deaths
        a.alive = False; deaths += 1; treasury += max(0, a.bal); a.bal = 0
    def settle(until):
        nonlocal trade
        while q and q[0][0] <= until:
            _, _, e, x, y, book = heapq.heappop(q); board.settle(e, y)
            for a, side, pr, n in book:
                win = y == (side == 1); cash = n if win else 0
                a.bal += cash                       # a dead learner's winnings go to the treasury below
                trade += cash - n * pr
                if a.alive and hungry: a.feel(rng, side, x, (1 if win else 0) - pr - FEE * pr * (1 - pr))
    for e in sorted(events, key=lambda e: e["t"]):
        settle(e["t"]); x = board.signals(e); book = []
        y = (rng.random() < (e["bid"] + e["ask"]) / 2) if null else bool(e["yes"])
        for a in pop:
            if not a.alive:
                if a.bal: treasury += a.bal; a.bal = 0
                continue
            cost = max(0, min(a.bal, RENT + WAGE * sum(a.on))); a.bal -= cost; living += cost; a.age += 1
            d = a.decide(e, x)
            if d:
                side, pr, n = d; f = FEE * pr * (1 - pr) * n
                if a.bal >= pr * n + f: a.bal -= pr * n + f; fees += f; bets += 1; book.append((a, side, pr, n))
        staked = {id(b[0]) for it in q for b in it[5]} | {id(b[0]) for b in book}
        for a in pop:
            if a.alive and a.bal < 1 and id(a) not in staked: die(a)
        if pooled:
            L = [a for a in pop if a.alive]
            if L:
                m = sum(a.bal for a in L) / len(L)
                for a in L: a.bal = m
        for a in [a for a in pop if a.alive and a.bal > 2.5 * YOLK]:      # surplus feeds the treasury
            tax = .1 * (a.bal - 2 * YOLK); a.bal -= tax; treasury += tax
        live = [a for a in pop if a.alive]
        while treasury >= YOLK and 0 < len(live) < CAP:                  # the treasury buys births from the best fed
            par = max(rng.sample(live, min(5, len(live))), key=lambda a: a.bal); treasury -= YOLK
            b = Learner(rng, YOLK, par); pop.append(b); live.append(b); births += 1
        c += 1; heapq.heappush(q, (e["settle"], c, e, x, y, book))
        pop = [a for a in pop if a.alive or a.bal or id(a) in staked]
    settle(float("inf")); live = [a for a in pop if a.alive]
    total = sum(a.bal for a in pop) + treasury
    start = YOLK * POP
    assert abs(start + trade - fees - living - total) < 1e-4, "money leaked"
    return dict(alive=len(live), capital=total / start, trade=trade, fees=fees, living=living, bets=bets, births=births, deaths=deaths,
                hired=[round(sum(a.on[k] for a in live) / max(1, len(live)), 2) for k in range(K)])

def synthetic(n, seed, flip=None, size=.6):
    """A world with one real edge (drift), whose direction reverses every `flip` events."""
    r = random.Random(seed); out = []
    for i in range(n):
        m = r.uniform(.2, .8); m6 = clip(sig(logit(m) - r.gauss(0, .7))); s = -1 if flip and (i // flip) % 2 else 1
        d = logit(m) - logit(m6)
        out.append(dict(t=i * 60, settle=i * 60 + 600, event=str(i), series=f"S{i%20}", bid=round(m, 2) - .01, ask=round(m, 2) + .01, mid6=m6, vol=500, yes=int(r.random() < sig(logit(m) + s * size * d))))
    return out

def report(name, f, seeds=8):
    R = [f(s) for s in range(seeds)]; cap = [r["capital"] for r in R]; m = lambda k: st.mean(r[k] for r in R)
    print(f"{name:34s} capital x{st.mean(cap):.2f} [{min(cap):.2f}-{max(cap):.2f}]  alive {m('alive'):.0f}  bets {m('bets'):.0f}  trade {m('trade'):+.0f} fees -{m('fees'):.0f} living -{m('living'):.0f}  hired {[round(st.mean(r['hired'][k] for r in R),2) for k in range(K)]}", flush=True)

if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["synth"]
    print("start: 200 learners x $20 =", YOLK * POP, "| workers", WORKERS)
    if "synth" in which:
        for nm, fl in (("stable edge", None), ("reversing edge", 500)):
            for lab, kw in (("own stomach", {}), ("shared stomach", dict(pooled=True)), ("no hunger", dict(hungry=False))):
                report(f"{nm}, {lab}", lambda s: run(synthetic(2000, s, fl), s, **kw), 4)
        report("no edge, own stomach", lambda s: run(synthetic(2000, s, size=0.), s), 4)
    if "real" in which:      # needs live.py settle first
        ev = [json.loads(l) for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "live_events.jsonl"))]
        print("real events", len(ev))
        report("KALSHI, own stomach", lambda s: run(ev, s)); report("KALSHI, shared stomach", lambda s: run(ev, s, pooled=True))
        report("KALSHI, outcomes redrawn (no edge)", lambda s: run(ev, s, null=True))
