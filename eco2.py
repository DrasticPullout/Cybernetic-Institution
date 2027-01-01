"""Causal credit and reachable exits, tested against the first design under identical costs.
Nobody escapes BASE rent. Attention is paid only in the niche a learner occupies. Moving costs MOVE and must leave enough to bet.
usage: python3 eco2.py WORLD   (stable | reversing | moving | none)"""
import heapq, random, statistics as st, sys
from eco import Learner, Board, K, WAGE, YOLK, POP, CAP, FEE, sig, logit, clip, synthetic
BASE, ATT, MOVE, N = .004, .006, .25, 4
mid = lambda e: (e["bid"] + e["ask"]) / 2
def unit(e, y, side):
    p = e["ask"] if side == 1 else 1 - e["bid"]; return (1 if y == (side == 1) else 0) - p - FEE * p * (1 - p)
def choice(a, e, x, skip=None):
    """Side a learner would take, optionally as if one worker were absent. 0 = no bet."""
    q = sig(logit(clip(mid(e))) + sum(a.w[k] * x[k] for k in range(K) if a.on[k] and k != skip))
    evs = [(w - p - FEE * p * (1 - p), s) for s, p, w in ((1, e["ask"], q), (-1, 1 - e["bid"], 1 - q))]; b = max(evs)
    return b[1] if b[0] > 0 else 0
def world(kind, n, seed):
    """Four niches in rotation. Exactly one holds a real edge. reversing: its sign flips. moving: it changes niche."""
    r = random.Random(seed + 99); es = []; base = synthetic(n, seed, size=0.)
    for i, e in enumerate(base):
        e["niche"] = i % N; era = i // 1000
        home = era % N if kind == "moving" else 0; s = -1 if kind == "reversing" and era % 2 else 1
        if kind != "none" and e["niche"] == home:
            m = mid(e); e["yes"] = int(r.random() < sig(logit(m) + s * .8 * (logit(m) - logit(e["mid6"]))))
        es.append(e)
    return es
def run(ev, seed, causal, exits):
    rng = random.Random(seed); board = Board(rng); pop = []; t_ = 0.; q = []; c = 0; trade = fees = living = 0.; moves = 0
    def born(par=None):
        a = Learner(rng, YOLK, par); a.home = par.home if par else rng.randrange(N); a.cc = [0.] * K; a.net = 0.; a.seen = 0; return a
    pop = [born() for _ in range(POP)]
    def hungry(a):
        nonlocal moves, living
        a.peak = max(a.peak, a.bal)
        if a.bal >= a.peak * (1 - a.pain): return
        if exits and a.seen > 30 and a.net <= 0 and a.bal >= MOVE + 2:            # unwinnable here, and the exit is reachable
            a.bal -= MOVE; living += MOVE; moves += 1; a.home = (a.home + rng.choice((1, N - 1))) % N; a.net = 0.; a.seen = 0
        else:
            on = [k for k in range(K) if a.on[k]]; off = [k for k in range(K) if not a.on[k]]; cr = a.cc if causal else a.credit
            if on: a.on[min(on, key=lambda k: cr[k])] = False
            if off: k = rng.choice(off); a.on[k] = True; a.w[k] = rng.gauss(0, .3); a.cc[k] = a.credit[k] = 0.
        a.peak = a.bal
    def settle(until):
        nonlocal trade
        while q and q[0][0] <= until:
            _, _, e, x, book = heapq.heappop(q); y = bool(e["yes"]); board.settle(e, y)
            for a, side, n, pr, views in book:
                cash = n if n and y == (side == 1) else 0; a.bal += cash; trade += cash - n * pr
                if not a.alive: continue
                u = unit(e, y, side) if side else 0.; a.seen += 1
                if causal:      # the outcome does not depend on our bet, so skipped bets and absent workers teach too
                    a.net = .98 * a.net + .02 * u
                    for k, alt in views: a.cc[k] = .97 * a.cc[k] + .03 * (u - (unit(e, y, alt) if alt else 0.) - WAGE)
                    g0 = y - mid(e)
                    for k in range(K):
                        if a.on[k]: a.w[k] = max(-2, min(2, a.w[k] + a.lr * g0 * x[k]))
                elif n:
                    a.net = .98 * a.net + .02 * u
                    for k in range(K):
                        if a.on[k]: g = u * side * x[k]; a.w[k] = max(-2, min(2, a.w[k] + a.lr * g)); a.credit[k] = .95 * a.credit[k] + .05 * g * (1 if a.w[k] >= 0 else -1)
                if n or causal: hungry(a)
    for e in ev:
        settle(e["t"]); x = board.signals(e); book = []; busy = {id(b[0]) for it in q for b in it[4] if b[2]}
        for a in pop:
            if not a.alive: t_ += a.bal; a.bal = 0; continue
            here = (not exits) or a.home == e["niche"]
            cost = min(a.bal, BASE + (ATT + WAGE * sum(a.on) if here else 0)); a.bal -= cost; living += cost
            if not here: continue
            s = choice(a, e, x); n = 0; pr = 0.
            if s:
                pr = e["ask"] if s == 1 else 1 - e["bid"]; n = int(min(a.bal * a.bite, 50) / pr); f = FEE * pr * (1 - pr)
                if n and a.bal >= n * (pr + f): a.bal -= n * (pr + f); fees += n * f; busy.add(id(a))
                else: n = 0
            if n or causal: book.append((a, s, n, pr, [(k, choice(a, e, x, k)) for k in range(K) if a.on[k]] if causal else []))
        for a in pop:
            if a.alive and a.bal < 1 and id(a) not in busy: a.alive = False; t_ += a.bal; a.bal = 0
            elif a.alive and a.bal > 2.5 * YOLK: tax = .1 * (a.bal - 2 * YOLK); a.bal -= tax; t_ += tax
        live = [a for a in pop if a.alive]
        while t_ >= YOLK and 0 < len(live) < CAP:
            b = born(max(rng.sample(live, min(5, len(live))), key=lambda a: a.bal)); t_ -= YOLK; pop.append(b); live.append(b)
        pop = [a for a in pop if a.alive or id(a) in busy]; c += 1; heapq.heappush(q, (e["settle"], c, e, x, book))
    settle(9e18); live = [a for a in pop if a.alive]; tot = sum(a.bal for a in pop) + t_
    assert abs(YOLK * POP + trade - fees - living - tot) < 1e-4, "money leaked"
    return tot / (YOLK * POP), len(live), moves, sum(a.home == ev[-1]["niche"] * 0 for a in live) / max(1, len(live)), trade
if __name__ == "__main__":
    kind = sys.argv[1]; S = range(5)
    for nm, c, x in (("first design", 0, 0), ("causal credit", 1, 0), ("exits only", 0, 1), ("causal + exits", 1, 1)):
        R = [run(world(kind, 4000, s), s, c, x) for s in S]; cap = [r[0] for r in R]
        print(f"{kind:10s} {nm:15s} capital x{st.mean(cap):.2f} [{min(cap):.2f}-{max(cap):.2f}] alive {st.mean(r[1] for r in R):.0f} moves {st.mean(r[2] for r in R):.0f} in-niche-0 {st.mean(r[3] for r in R):.2f} trade {st.mean(r[4] for r in R):+.0f}", flush=True)
