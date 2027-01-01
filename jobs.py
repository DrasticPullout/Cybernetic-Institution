"""Division of labour. 26 cells, $520, at most $100 staked per event, identical living costs in every arm.
all traders:       every cell watches one niche and bets its own beliefs; blood follows profit (circulation)
+explorers:        2 traders, 24 explorers. Explorers never bet; influence follows being right. Traders bet the pooled belief or refuse
+players:          2 traders, 16 explorers, 8 players on a fixed allowance. Players try random combinations of signals and hand over what works
usage: python3 jobs.py WORLD [first_seed]   (stable reversing moving novel none)"""
import sys, random
import numpy as np
from eco2 import world, Board, BASE, ATT, WAGE, N, K, FEE, mid
from eco import clip, logit
from eco3 import sg
X = 3; KX = K + X; H = 2 * KX + 1; START, LIMIT = 520., 100.       # room for 3 inventions per niche
def novel(n, seed):
    """Edge in niche 0 lies only in a combination (price level x drift). No single signal points at it."""
    r = random.Random(seed + 7); es = world("none", n, seed)
    for e in es:
        if e["niche"] == 0:
            L = logit(mid(e)); e["yes"] = int(r.random() < sg(L + .8 * np.clip(L / 2 * (L - logit(e["mid6"])) / .3, -2, 2)))
    return es
def run(ev, seed, arm):
    g = np.random.default_rng(seed); board = Board(random.Random(seed)); nt, ne, npl = {"all traders": (0, 24 + 2, 0), "+explorers": (2, 24, 0), "+players": (2, 16, 8)}[arm]
    prior = np.zeros(H); prior[:K] = prior[KX:KX + K] = .5 / (2 * K); prior[-1] = .5
    P = np.tile(prior, (N, 1)); home = np.arange(ne) % N; B = np.tile(prior, (ne, N, 1)); f = np.full(ne, 1 / ne)
    G = np.stack([10 ** g.uniform(-3, -1, ne), g.uniform(.1, .6, ne), g.uniform(.3, 1.2, ne)], 1); tf = np.array([.5, .5]); tk = np.array([.2, .5])
    lib = [[None] * X for _ in range(N)]; lb = np.zeros((N, X)); ph = np.arange(npl) % N; rms = np.ones((K, K)) * .3
    toy = lambda: dict(p=tuple(sorted(g.integers(0, K, 2))), up=0., dn=0., age=0)
    toys = [toy() for _ in range(npl)]; T = START; q = []; fees = living = trade = 0.; adopted = 0; bets = 0
    def settle(until):
        nonlocal T, trade, f, tf, adopted
        while q and q[0][0] <= until:
            _, e, ix, Q, qi, n, side, co, pr, al, x, lm = q.pop(0); y = bool(e["yes"]); nc = e["niche"]; board.settle(e, y)
            cash = np.where((side == 1) == y, n, 0.); pnl = cash - n * co; T += float(cash.sum()); trade += float((cash - n * pr).sum())
            b = B[ix, nc] * (Q if y else 1 - Q); B[ix, nc] = b / b.sum(1, keepdims=True); m = sg(lm)
            if nt: gain = np.log((qi if y else 1 - qi) / (m if y else 1 - m)); tf = tf * np.exp(np.clip(3 * pnl / np.maximum(al, 1e-9), -1, 1)); tf = .99 * tf / tf.sum() + .005
            else: gain = 3 * pnl / np.maximum(al, 1e-9)
            f[ix] *= np.exp(np.clip(gain, -1, 1)); f = .998 * f / f.sum() + .002 / ne
            for k, t in enumerate(toys):
                if ph[k] != nc: continue
                z = np.clip(x[t["p"][0]] * x[t["p"][1]] / rms[t["p"]], -2, 2); t["age"] += 1
                for s, d in (("up", .6), ("dn", -.6)): p = sg(lm + d * z); t[s] += float(np.log((p if y else 1 - p) / (m if y else 1 - m)))
                best = max(t["up"], t["dn"])
                if best > np.log(50) and t["p"] not in lib[nc]:                                  # handed over only on strong evidence
                    s = int(np.argmin(lb[nc])) if None not in lib[nc] else lib[nc].index(None); lib[nc][s] = t["p"]; lb[nc, s] = best; adopted += 1
                    for c in (K + s, KX + K + s): P[nc, c] = .03; B[:, nc, c] = .05
                    P[nc] /= P[nc].sum(); B[:, nc] /= B[:, nc].sum(1, keepdims=True); toys[k] = toy()
                elif best < -1 or t["age"] > 150: toys[k] = toy()
    for i, e in enumerate(ev):
        settle(e["t"])
        if T < 1 and not q: break
        x = np.array(board.signals(e)); nc = e["niche"]; lm = logit(clip(mid(e))); pp = np.abs(np.outer(x, x)); rms[:] = .99 * rms + .01 * pp
        B[:, nc] = (1 - G[:, :1]) * B[:, nc] + G[:, :1] * P[nc]; ix = np.flatnonzero(home == nc); ext = [0. if p is None else float(np.clip(x[p[0]] * x[p[1]] / rms[p], -2, 2)) for p in lib[nc]]
        cost = BASE * 26 + (ATT + WAGE * (K + sum(p is not None for p in lib[nc]))) * (len(ix)) + (ATT + WAGE * 2) * (ph == nc).sum(); cost = min(T, cost); T -= cost; living += cost
        d = G[ix, 2:3] * np.concatenate([x, ext]); Q = np.concatenate([sg(lm + d), sg(lm - d), np.full((len(ix), 1), sg(lm))], 1); qi = (B[ix, nc] * Q).sum(1)
        if nt: qb = np.full(2, np.average(qi, weights=f[ix])); al = tf * T; kf = tk
        else: qb = qi; al = f[ix] * T; kf = G[ix, 1]
        a, b = e["ask"], 1 - e["bid"]; ca, cb = a + FEE * a * (1 - a), b + FEE * b * (1 - b); ea, eb = qb - ca, 1 - qb - cb
        side = np.where(ea >= eb, 1, -1); edge = np.maximum(ea, eb); pr = np.where(side == 1, a, b); co = np.where(side == 1, ca, cb)
        st = al * np.clip(kf * edge / (1 - co), 0, .2); st *= min(1, LIMIT / max(st.sum(), 1e-9)); n = np.floor(st / co); sp = float((n * co).sum()); T -= sp; fees += float((n * (co - pr)).sum()); bets += sp > 0
        q.append((e["settle"], e, ix, Q, qi, n, side, co, pr, al, x, lm))
        if i % 100 == 99:                                                       # renewal: least useful copies the most useful, with variation
            for z in range(N):
                w = np.flatnonzero(home == z); lo, hi = w[f[w].argmin()], w[f[w].argmax()]
                B[lo] = B[hi]; G[lo] = np.minimum(G[hi] * np.exp(g.normal(0, .15, 3)), [.3, .8, 3]); f[lo] = f[hi] = (f[lo] + f[hi]) / 2
    settle(9e18); assert abs(START + trade - fees - living - T) < 1e-4, "money leaked"
    return T / START, adopted, bets / len(ev)
if __name__ == "__main__":
    k = sys.argv[1]; s0 = int(sys.argv[2]) if len(sys.argv) > 2 else 300; S = range(s0, s0 + 24)
    for arm in ("all traders", "+explorers", "+players"):
        R = [run(novel(4000, s) if k == "novel" else world(k, 4000, s), s, arm) for s in S]; c = np.array([r[0] for r in R])
        print(f"{k:10s} {arm:12s} median x{np.median(c):.2f} mean x{c.mean():.2f} [{c.min():.2f}-{c.max():.2f}] grew {(c>1).sum()}/24 inventions {np.mean([r[1] for r in R]):.1f} bet on {100*np.mean([r[2] for r in R]):.0f}%", flush=True)
