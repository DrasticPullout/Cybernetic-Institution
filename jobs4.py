"""Start with fixed jobs, add real payments, watch whether the community reorganises.
Profit AND loss on each bet pass to the traders (20%) and to the explorers whose views pushed it, then half of whatever rested on an
invented idea goes on to its inventor. A cell's income is payments minus its running cost. No demand formulas, no assignments.
fixed: jobs never change | paid: a cell may copy the job of a random cell that earns more | blind: same copying, ignoring income (control)
usage: python3 jobs4.py WORLD ARM SPLIT [first_seed]   WORLD evolving|none   SPLIT traders-explorers-players, e.g. 2-16-8"""
import sys, random
import numpy as np
from eco2 import world, Board, BASE, ATT, WAGE, MOVE, N, K, FEE, mid
from eco import clip, logit
from eco3 import sg
from jobs import KX, H, X
C, START, LIMIT, ERA, NEV = 26, 1500., 100., 1500, 6000; TR, EX, PL = 0, 1, 2
def evolving(n, seed):
    """Every ERA the edge dies and a new one appears in a random niche. Odd eras need a combination nobody was born knowing."""
    r = random.Random(seed + 11); es = world("none", n, seed); home = s = None
    for i, e in enumerate(es):
        if i % ERA == 0: home = r.choice([h for h in range(N) if h != home]); s = r.choice([-1, 1])
        if e["niche"] == home:
            L = logit(mid(e)); d = L - logit(e["mid6"]); z = d if (i // ERA) % 2 == 0 else np.clip(L / 2 * d / .3, -2, 2); e["yes"] = int(r.random() < sg(L + .8 * s * z))
    return es
def run(ev, seed, arm, split):
    g = np.random.default_rng(seed); board = Board(random.Random(seed)); prior = np.zeros(H); prior[:K] = prior[KX:KX + K] = .5 / (2 * K); prior[-1] = .5
    P = np.tile(prior, (N, 1)); B = np.tile(prior, (C, N, 1)); f = np.ones((C, N)); job = np.repeat([TR, EX, PL], split); home = np.concatenate([np.arange(k) % N for k in split])
    G = np.stack([10 ** g.uniform(-3, -1, C), g.uniform(.1, .6, C), g.uniform(.3, 1.2, C)], 1); inc = np.zeros(C); lib = [[None] * X for _ in range(N)]; lb = np.zeros((N, X)); own = -np.ones((N, X), int)
    rms = np.ones((K, K)) * .3; toy = lambda: dict(p=tuple(sorted(g.integers(0, K, 2))), up=0., dn=0., age=0); toys = [toy() for _ in range(C)]; T = START; q = []; fees = living = trade = 0.; changes = 0; hist = np.full((len(ev), 3), np.nan)
    def settle(until):
        nonlocal T, trade
        while q and q[0][0] <= until:
            _, e, ix, Q, qi, n, side, co, pr, x, lm, who, share, roy = q.pop(0); y = bool(e["yes"]); nc = e["niche"]; board.settle(e, y); m = sg(lm); cash = n if (side == 1) == y else 0.; pnl = cash - n * co; T += cash; trade += cash - n * pr
            if n:
                u = .005 * 1e3 * pnl / max(T, 50); inc[who] += .2 * u / len(who); ei = .8 * u * share; inc[ix] += ei * (1 - .5 * roy.sum(1))
                for s in range(X):
                    if own[nc, s] >= 0: inc[own[nc, s]] += .5 * float((ei * roy[:, s]).sum())
            if len(ix):
                b = B[ix, nc] * (Q if y else 1 - Q); B[ix, nc] = b / b.sum(1, keepdims=True); f[ix, nc] *= np.exp(np.clip(np.log((qi if y else 1 - qi) / (m if y else 1 - m)), -1, 1)); f[:, nc] = .998 * f[:, nc] / f[:, nc].mean() + .002
            for c in np.flatnonzero((job == PL) & (home == nc)):
                t = toys[c]; z = np.clip(x[t["p"][0]] * x[t["p"][1]] / rms[t["p"]], -2, 2); t["age"] += 1
                for s, d in (("up", .6), ("dn", -.6)): p = sg(lm + d * z); t[s] += float(np.log((p if y else 1 - p) / (m if y else 1 - m)))
                best = max(t["up"], t["dn"])
                if best > np.log(50) and t["p"] not in lib[nc]:
                    s = int(np.argmin(lb[nc])) if None not in lib[nc] else lib[nc].index(None); lib[nc][s] = t["p"]; lb[nc, s] = best; own[nc, s] = c
                    for k in (K + s, KX + K + s): P[nc, k] = .03; B[:, nc, k] = .05
                    P[nc] /= P[nc].sum(); B[:, nc] /= B[:, nc].sum(1, keepdims=True); toys[c] = toy()
                elif best < -1 or t["age"] > 150: toys[c] = toy()
    for i, e in enumerate(ev):
        settle(e["t"])
        if T < 1 and not q: break
        hist[i] = [(job == j).sum() for j in range(3)]; x = np.array(board.signals(e)); nc = e["niche"]; lm = logit(clip(mid(e))); rms[:] = .99 * rms + .01 * np.abs(np.outer(x, x)); lb[nc] *= .999
        B[:, nc] = (1 - G[:, :1]) * B[:, nc] + G[:, :1] * P[nc]; ix = np.flatnonzero((job == EX) & (home == nc)); pl = (job == PL) & (home == nc); ext = [0. if p is None else float(np.clip(x[p[0]] * x[p[1]] / rms[p], -2, 2)) for p in lib[nc]]
        c = np.full(C, BASE); c[ix] += ATT + WAGE * (K + sum(p is not None for p in lib[nc])); c[pl] += ATT + WAGE * 2; cost = min(T, c.sum()); T -= cost; living += cost; inc *= .995; inc -= .005 * 1e3 * c / max(T, 50)
        d = G[ix, 2:3] * np.concatenate([x, ext]); Q = np.concatenate([sg(lm + d), sg(lm - d), np.full((len(ix), 1), sg(lm))], 1); qi = (B[ix, nc] * Q).sum(1); m = float(sg(lm)); qb = float(np.average(qi, weights=f[ix, nc])) if len(ix) else m
        ca, cb = e["ask"] + FEE * e["ask"] * (1 - e["ask"]), 1 - e["bid"] + FEE * e["bid"] * (1 - e["bid"]); side, edge, pr, co = (1, qb - ca, e["ask"], ca) if qb - ca >= 1 - qb - cb else (-1, 1 - qb - cb, 1 - e["bid"], cb)
        who = np.flatnonzero(job == TR); n = float(np.floor(min(LIMIT, T * np.clip(G[who, 1].mean() * edge / (1 - co), 0, .2)) / co)) if len(who) else 0.; T -= n * co; fees += n * (co - pr)
        push = np.maximum(0, f[ix, nc] * (qi - m) * side) if len(ix) else np.zeros(0); share = push / push.sum() if push.sum() > 0 else push; bm = B[ix, nc]; lean = np.abs(bm[:, :KX] - bm[:, KX:2 * KX]) ; roy = lean[:, K:] / np.maximum(lean.sum(1, keepdims=True), 1e-9)
        q.append((e["settle"], e, ix, Q, qi, n, side, co, pr, x, lm, who, share, roy))
        if arm != "fixed" and T > 5:
            for k in np.flatnonzero(g.random(C) < (.003 if arm == "paid" else .0015)):
                o = g.integers(C)
                if o != k and (arm == "blind" or inc[o] > inc[k]) and (job[o] != job[k] or home[o] != home[k]): job[k], home[k] = job[o], home[o]; inc[k] = inc[o]; toys[k] = toy(); T -= MOVE; living += MOVE; changes += 1
            for k in np.flatnonzero(g.random(C) < .0003): job[k], home[k] = g.integers(3), g.integers(N); inc[k] = np.median(inc); toys[k] = toy(); T -= MOVE; living += MOVE; changes += 1    # jostle
    settle(9e18); assert abs(START + trade - fees - living - T) < 1e-3, "money leaked"
    return T / START, changes, hist
if __name__ == "__main__":
    k, arm, sp = sys.argv[1:4]; s0 = int(sys.argv[4]) if len(sys.argv) > 4 else 700; split = [int(v) for v in sp.split("-")]
    R = [run(evolving(NEV, s) if k == "evolving" else world("none", NEV, s), s, arm, split) for s in range(s0, s0 + 32)]; c = np.array([r[0] for r in R]); h = np.array([r[2] for r in R])
    t = lambda a, b, j: np.nanmean(h[:, a:b, j]) if np.isfinite(h[:, a:b, j]).any() else float("nan")
    print(f"{k:9s}{arm:6s}{sp:8s} median x{np.median(c):.2f} mean x{c.mean():.2f} grew {(c>1).sum()}/32 changes {np.mean([r[1] for r in R]):.0f} | traders/explorers/players at thirds of each era: " + " || ".join(" ".join(f"{t(E*ERA+a,E*ERA+a+500,0):.0f}/{t(E*ERA+a,E*ERA+a+500,1):.0f}/{t(E*ERA+a,E*ERA+a+500,2):.0f}" for a in (0, 500, 1000)) for E in range(4)) + f" | run-to-run sd of players late {np.nanstd(np.nanmean(h[:, 4500:, 2], 1)) if np.isfinite(h[:,4500:,2]).any() else float('nan'):.1f}")
