"""Does the body's health reach its cells?
fixed | paid: a cell feels its own payments (jobs4) | health: no income at all; every cell grows restless as the treasury falls and settles as it rises
need: a cell feels what the body would have lost without it | both: need, plus restlessness when the treasury falls
usage: python3 jobs5.py WORLD ARM SPLIT [first_seed]   WORLD seasons|evolving|none"""
import sys, random
import numpy as np
from eco2 import world, Board, BASE, ATT, WAGE, MOVE, N, K, FEE, mid
from eco import clip, logit
from eco3 import sg
from jobs import KX, H, X
C, START, LIMIT, ERA, NEV = 26, 800., 100., 1500, 6000; TR, EX, PL = 0, 1, 2
def evolving(n, seed):
    """Every ERA the edge dies and a new one appears in a random niche. Odd eras need a combination nobody was born knowing."""
    r = random.Random(seed + 11); es = world("none", n, seed); home = s = None
    for i, e in enumerate(es):
        if i % ERA == 0: home = r.choice([h for h in range(N) if h != home]); s = r.choice([-1, 1])
        if e["niche"] == home:
            L = logit(mid(e)); d = L - logit(e["mid6"]); z = d if (i // ERA) % 2 == 0 else np.clip(L / 2 * d / .3, -2, 2); e["yes"] = int(r.random() < sg(L + .8 * s * z))
    return es
def seasons(n, seed):
    """Calm (no edge anywhere), burst (edges in three niches, one needing invention), calm, burst."""
    r = random.Random(seed + 13); es = world("none", n, seed); on = {}
    for i, e in enumerate(es):
        if i % ERA == 0: on = {} if (i // ERA) % 2 == 0 else {h: (r.choice([-1, 1]), j == 0) for j, h in enumerate(r.sample(range(N), 3))}
        if e["niche"] in on:
            s, combo = on[e["niche"]]; L = logit(mid(e)); d = L - logit(e["mid6"]); e["yes"] = int(r.random() < sg(L + .8 * s * (np.clip(L / 2 * d / .3, -2, 2) if combo else d)))
    return es
def stakes(qb, e, kf, T):
    """Money the body would win or lose for each opinion qb, given each outcome: returns (pnl if yes, pnl if no)."""
    a, b = e["ask"], 1 - e["bid"]; ca, cb = a + FEE * a * (1 - a), b + FEE * b * (1 - b); ea, eb = qb - ca, 1 - qb - cb; up = ea >= eb; co = np.where(up, ca, cb)
    n = np.minimum(LIMIT, T * np.clip(kf * np.maximum(ea, eb) / (1 - co), 0, .2)) / co; return np.where(up, n * (1 - co), -n * co), np.where(up, -n * co, n * (1 - co))
def run(ev, seed, arm, split):
    g = np.random.default_rng(seed); board = Board(random.Random(seed)); prior = np.zeros(H); prior[:K] = prior[KX:KX + K] = .5 / (2 * K); prior[-1] = .5
    P = np.tile(prior, (N, 1)); B = np.tile(prior, (C, N, 1)); f = np.ones((C, N)); job = np.repeat([TR, EX, PL], split); home = np.concatenate([np.arange(k) % N for k in split])
    G = np.stack([10 ** g.uniform(-3, -1, C), g.uniform(.1, .6, C), g.uniform(.3, 1.2, C)], 1); inc = np.zeros(C); lib = [[None] * X for _ in range(N)]; lb = np.zeros((N, X)); own = -np.ones((N, X), int)
    rms = np.ones((K, K)) * .3; toy = lambda: dict(p=tuple(sorted(g.integers(0, K, 2))), up=0., dn=0., age=0); toys = [toy() for _ in range(C)]; T = START; q = []; fees = living = trade = 0.; changes = 0; hist = np.full((len(ev), 3), np.nan); last = T; tr_ = ab = 0.
    def settle(until):
        nonlocal T, trade
        while q and q[0][0] <= until:
            _, e, ix, Q, qi, n, side, co, pr, x, lm, who, share, roy, mar = q.pop(0); y = bool(e["yes"]); nc = e["niche"]; board.settle(e, y); m = sg(lm); cash = n if (side == 1) == y else 0.; pnl = cash - n * co; T += cash; trade += cash - n * pr
            if arm in ("need", "both") and mar is not None:
                dx, dt, dl = mar; z = .005 * 1e3 / max(T, 50); w_ = 0 if y else 1; inc[ix] += z * dx[w_]
                if len(who) == 1: inc[who] += z * dt[w_]                       # a second trader changes nothing, so it feels nothing
                for s in range(X):
                    if own[nc, s] >= 0: inc[own[nc, s]] += z * dl[w_][s]
            elif n:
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
        mar = None
        if arm in ("need", "both") and len(ix) and len(who):
            kf = G[who, 1].mean(); base = stakes(np.array([qb]), e, kf, T); W = f[ix, nc]; tot = W.sum(); wo = (qb * tot - W * qi) / np.maximum(tot - W, 1e-9) if len(ix) > 1 else np.array([m]); alt = stakes(wo, e, kf, T); nol = []
            for s in range(X):
                keep = np.ones(H); keep[[K + s, KX + K + s]] = 0; bb = B[ix, nc] * keep; bb /= bb.sum(1, keepdims=True); nol.append(float(np.average((bb * Q).sum(1), weights=W)))
            al = stakes(np.array(nol), e, kf, T); mar = ([base[v] - alt[v] for v in (0, 1)], [float(base[v][0]) for v in (0, 1)], [base[v] - al[v] for v in (0, 1)])
        q.append((e["settle"], e, ix, Q, qi, n, side, co, pr, x, lm, who, share, roy, mar))
        worth = T + sum(it[5] * it[8] for it in q); dT = worth - last; last = worth; tr_ = .99 * tr_ + .01 * dT; ab = .99 * ab + .01 * abs(dT); ill = max(0., -tr_ / max(ab, 1e-9))    # 0 = growing, 1 = only ever falling
        if arm != "fixed" and T > 5:
            if arm in ("paid", "need", "both"):
                for k in np.flatnonzero(g.random(C) < .003):
                    o = g.integers(C)
                    if inc[o] > inc[k] and (job[o] != job[k] or home[o] != home[k]): job[k], home[k] = job[o], home[o]; inc[k] = inc[o]; toys[k] = toy(); T -= MOVE; living += MOVE; last -= MOVE; changes += 1
            p = .0003 + (.004 * ill if arm == "health" else .002 * ill if arm == "both" else 0)
            for k in np.flatnonzero(g.random(C) < p): job[k], home[k] = g.integers(3), g.integers(N); inc[k] = np.median(inc); toys[k] = toy(); T -= MOVE; living += MOVE; last -= MOVE; changes += 1
    settle(9e18); assert abs(START + trade - fees - living - T) < 1e-3, "money leaked"
    return T / START, changes, hist
if __name__ == "__main__":
    k, arm, sp = sys.argv[1:4]; s0 = int(sys.argv[4]) if len(sys.argv) > 4 else 700; split = [int(v) for v in sp.split("-")]
    R = [run({"evolving": evolving, "seasons": seasons}.get(k, lambda n, s: world("none", n, s))(NEV, s), s, arm, split) for s in range(s0, s0 + 32)]; c = np.array([r[0] for r in R]); h = np.array([r[2] for r in R])
    t = lambda a, b, j: np.nanmean(h[:, a:b, j]) if np.isfinite(h[:, a:b, j]).any() else float("nan")
    print(f"{k:9s}{arm:7s}{sp:8s} median x{np.median(c):.2f} mean x{c.mean():.2f} grew {(c>1).sum()}/32 changes {np.mean([r[1] for r in R]):.0f} | traders/explorers/players at end of each era: " + " || ".join(" ".join(f"{t(E*ERA+a,E*ERA+a+500,0):.0f}/{t(E*ERA+a,E*ERA+a+500,1):.0f}/{t(E*ERA+a,E*ERA+a+500,2):.0f}" for a in (1000,)) for E in range(4)) + f" | run-to-run sd of players late {np.nanstd(np.nanmean(h[:, 4500:, 2], 1)) if np.isfinite(h[:,4500:,2]).any() else float('nan'):.1f}")
