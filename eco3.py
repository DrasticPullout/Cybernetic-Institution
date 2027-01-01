"""State estimators. Each learner nudges beliefs over rival explanations, per niche. Same costs, worlds and starting money as eco2.
env:       believes evidence, assumes the world never changes
+state:    also knows its own estimate goes stale (hazard), so old certainty fades
+substrate: also knows its budget: hires only workers that matter, and limits what it spends searching one niche
usage: python3 eco3.py WORLD [first_seed]"""
import sys, random
import numpy as np
from eco2 import world, Board, BASE, ATT, WAGE, MOVE, N, K, YOLK, POP, CAP, FEE, mid
from eco import clip, logit
H = 2 * K + 1                                   # worker k points up, worker k points down, or no edge
def sg(x): return 1 / (1 + np.exp(-np.clip(x, -30, 30)))
def run(ev, seed, state, sub):
    g = np.random.default_rng(seed); board = Board(random.Random(seed)); prior = np.full(H, .5 / (2 * K)); prior[-1] = .5
    M = CAP + 200
    bal = np.zeros(M); alive = np.zeros(M, bool); gen = np.zeros(M, int); home = np.zeros(M, int); B = np.tile(prior, (M, N, 1))
    hz = np.zeros(M); kf = np.zeros(M); size = np.zeros(M); thr = np.zeros(M); spent = np.zeros(M)
    def born(i, p=None):
        alive[i] = True; bal[i] = YOLK; gen[i] += 1; spent[i] = 0
        if p is None: home[i] = g.integers(N); hz[i] = 10 ** g.uniform(-3, -1); kf[i] = g.uniform(.1, .6); size[i] = g.uniform(.3, 1.2); thr[i] = 10 ** g.uniform(-2.5, -1); B[i] = prior
        else:
            m = np.exp(g.normal(0, .15, 4)); home[i] = home[p]; hz[i] = min(.3, hz[p] * m[0]); kf[i] = min(.8, kf[p] * m[1]); size[i] = size[p] * m[2]; thr[i] = min(.3, thr[p] * m[3]); B[i] = B[p]
    for i in range(POP): born(i)
    T = 0.; trade = fees = living = 0.; q = []; moves = 0
    def settle(until):
        nonlocal T, trade
        while q and q[0][0] <= until:
            _, e, ix, gg, n, side, pr, Q = q.pop(0); y = bool(e["yes"]); board.settle(e, y); ok = alive[ix] & (gen[ix] == gg)
            cash = np.where((side == 1) == y, n, 0.); trade += float((cash - n * pr).sum()); bal[ix[ok]] += cash[ok]; T += float(cash[~ok].sum())
            j = ix[ok]; L = Q[ok] if y else 1 - Q[ok]; b = B[j, e["niche"]] * L; B[j, e["niche"]] = b / b.sum(1, keepdims=True)
    for e in ev:
        settle(e["t"]); x = np.array(board.signals(e)); nc = e["niche"]; live = np.flatnonzero(alive)
        if state: B[live, nc] = (1 - hz[live, None]) * B[live, nc] + hz[live, None] * prior      # certainty fades, attended or not
        here = home[live] == nc; c = np.full(len(live), BASE)
        mass = B[live, nc, :K] + B[live, nc, K:2 * K]; on = (mass > thr[live, None]) if sub else np.ones((len(live), K), bool)
        c += here * (ATT + WAGE * on.sum(1)); c = np.minimum(c, bal[live]); bal[live] -= c; living += float(c.sum()); spent[live] += c
        ix = live[here]
        if len(ix):
            o = on[here]; Lm = logit(clip(mid(e))); d = size[ix, None] * x * o
            Q = np.concatenate([sg(Lm + d), sg(Lm - d), np.full((len(ix), 1), sg(Lm))], 1); q_ = (B[ix, nc] * Q).sum(1)
            a, b = e["ask"], 1 - e["bid"]; ca, cb = a + FEE * a * (1 - a), b + FEE * b * (1 - b)
            ea, eb = q_ - ca, 1 - q_ - cb; side = np.where(ea >= eb, 1, -1); edge = np.maximum(ea, eb); pr = np.where(side == 1, a, b); co = np.where(side == 1, ca, cb)
            n = np.floor(np.minimum(bal[ix] * np.clip(kf[ix] * edge / (1 - co), 0, .2), 50) / co); n = np.maximum(n, 0)
            bal[ix] -= n * co; fees += float((n * (co - pr)).sum()); q.append((e["settle"], e, ix, gen[ix].copy(), n, side, pr, Q))
            lost = B[ix, nc, -1] > .8
            if sub: lost |= (spent[ix] > (bal[ix] + spent[ix]) / N) & (B[ix, nc, :-1].max(1) < .5)   # searched here for its share of the runway
            go = ix[lost & (bal[ix] >= MOVE + 2)]
            bal[go] -= MOVE; living += MOVE * len(go); moves += len(go); spent[go] = 0; home[go] = (home[go] + g.choice([1, N - 1], len(go))) % N
        pend = np.zeros(M, bool)
        for it in q: w = it[2][it[4] > 0]; pend[w] = True
        die = alive & (bal < 1) & ~pend; T += float(bal[die].sum()); bal[die] = 0; alive[die] = False
        r = alive & (bal > 2.5 * YOLK); tax = .1 * (bal[r] - 2 * YOLK); bal[r] -= tax; T += float(tax.sum())
        while T >= YOLK and 0 < alive.sum() < CAP:
            L = np.flatnonzero(alive); s = g.choice(L, min(5, len(L)), replace=False); born(int(np.flatnonzero(~alive)[0]), int(s[np.argmax(bal[s])])); T -= YOLK
    settle(9e18); tot = float(bal[alive].sum()) + T
    assert abs(YOLK * POP + trade - fees - living - tot) < 1e-3, "money leaked"
    return tot / (YOLK * POP), int(alive.sum()), moves, float(np.median(hz[alive])) if alive.any() else 0
if __name__ == "__main__":
    k = sys.argv[1]; s0 = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    for nm, a, b in (("env", 0, 0), ("env+substrate", 0, 1), ("env+state", 1, 0), ("env+state+substrate", 1, 1)):
        R = [run(world(k, 4000, s), s, a, b) for s in range(s0, s0 + 12)]; c = sorted(r[0] for r in R)
        print(f"{k:10s} {nm:20s} median x{(c[5]+c[6])/2:.2f} mean x{np.mean(c):.2f} [{c[0]:.2f}-{c[-1]:.2f}] grew {sum(v>1 for v in c)}/12 alive {np.mean([r[1] for r in R]):.0f} moves {np.mean([r[2] for r in R]):.0f} hazard {np.median([r[3] for r in R]):.4f}", flush=True)
