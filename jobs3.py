"""A labour market. 26 cells, none with a fixed job. Each splits its effort over trading, exploring and playing in each niche,
and shifts every step toward work that is scarce and that it does well. Nobody assigns anyone.
add +commit (one job at a time, the one it leans to most) or +full (no bet cut when traders are scarce)
market+jostle | market (no jostle) | jostle (no market: effort only wanders) | fixed | fixed, no copying
usage: python3 jobs3.py WORLD ARM [first_seed]"""
import sys, random
import numpy as np
from eco2 import world, Board, BASE, ATT, WAGE, N, K, FEE, mid
from eco import clip, logit
from eco3 import sg
from jobs import novel, KX, H, X, START, LIMIT
import jobs2
C = 26; SL = 1 + 2 * N                                   # slots: trade, explore x N, play x N
def run(ev, seed, market, jostle, commit=False, full=False):
    g = np.random.default_rng(seed); board = Board(random.Random(seed)); prior = np.zeros(H); prior[:K] = prior[KX:KX + K] = .5 / (2 * K); prior[-1] = .5
    P = np.tile(prior, (N, 1)); B = np.tile(prior, (C, N, 1)); f = np.ones((C, N)); G = np.stack([10 ** g.uniform(-3, -1, C), g.uniform(.1, .6, C), g.uniform(.3, 1.2, C)], 1)
    lib = [[None] * X for _ in range(N)]; lb = np.zeros((N, X)); rms = np.ones((K, K)) * .3; toy = lambda: dict(p=tuple(sorted(g.integers(0, K, 2))), up=0., dn=0., age=0)
    toys = [[toy() for _ in range(N)] for _ in range(C)]; a = g.normal(0, 1, (C, SL)); skill = np.zeros((C, SL)); T = START; q = []; fees = living = trade = 0.; adopted = 0
    edge_on = np.zeros(N); loss = np.zeros(N); hist = []
    def settle(until):
        nonlocal T, trade, adopted
        while q and q[0][0] <= until:
            _, e, ix, Q, qi, n, side, co, pr, al, x, lm, pl = q.pop(0); y = bool(e["yes"]); nc = e["niche"]; board.settle(e, y); m = sg(lm)
            cash = n if (side == 1) == y else 0 * n; pnl = cash - n * co; T += float(cash.sum()); trade += float((cash - n * pr).sum()); stake = n.sum() * co
            if stake > 0: skill[:, 0] += .03 * (np.clip(pnl / np.maximum(al, 1e-9), -1, 1) * 10 - skill[:, 0]) * (n > 0); loss[nc] = .95 * loss[nc] + .05 * max(0., -pnl.sum() / stake)
            if len(ix):
                b = B[ix, nc] * (Q if y else 1 - Q); B[ix, nc] = b / b.sum(1, keepdims=True); gain = np.log((qi if y else 1 - qi) / (m if y else 1 - m))
                f[ix, nc] *= np.exp(np.clip(gain, -1, 1)); f[:, nc] = .998 * f[:, nc] / f[:, nc].mean() + .002; skill[ix, 1 + nc] += .03 * (gain * 50 - skill[ix, 1 + nc])
            for c in pl:
                t = toys[c][nc]; z = np.clip(x[t["p"][0]] * x[t["p"][1]] / rms[t["p"]], -2, 2); t["age"] += 1
                for s, d in (("up", .6), ("dn", -.6)): p = sg(lm + d * z); t[s] += float(np.log((p if y else 1 - p) / (m if y else 1 - m)))
                best = max(t["up"], t["dn"]); skill[c, 1 + N + nc] *= .98
                if best > np.log(50) and t["p"] not in lib[nc]:
                    s = int(np.argmin(lb[nc])) if None not in lib[nc] else lib[nc].index(None); lib[nc][s] = t["p"]; lb[nc, s] = best; adopted += 1
                    for k in (K + s, KX + K + s): P[nc, k] = .03; B[:, nc, k] = .05
                    P[nc] /= P[nc].sum(); B[:, nc] /= B[:, nc].sum(1, keepdims=True); toys[c][nc] = toy(); skill[c, 1 + N + nc] += 1
                elif best < -1 or t["age"] > 150: toys[c][nc] = toy()
    for i, e in enumerate(ev):
        settle(e["t"])
        if T < 1 and not q: break
        w = np.exp(a - a.max(1, keepdims=True)); w /= w.sum(1, keepdims=True); w = np.eye(SL)[a.argmax(1)] if commit else w; hist.append([w[:, 0].mean(), w[:, 1:1 + N].sum(1).mean(), w[:, 1 + N:].sum(1).mean(), w[:, 1].mean() / max(1e-9, w[:, 1:1 + N].sum(1).mean())])
        x = np.array(board.signals(e)); nc = e["niche"]; lm = logit(clip(mid(e))); rms[:] = .99 * rms + .01 * np.abs(np.outer(x, x)); B[:, nc] = (1 - G[:, :1]) * B[:, nc] + G[:, :1] * P[nc]
        ix = np.flatnonzero(g.random(C) < w[:, 1 + nc]); pl = np.flatnonzero(g.random(C) < w[:, 1 + N + nc])           # effort = chance of attending, so total attention is conserved
        ext = [0. if p is None else float(np.clip(x[p[0]] * x[p[1]] / rms[p], -2, 2)) for p in lib[nc]]
        cost = min(T, BASE * C + (ATT + WAGE * (K + sum(p is not None for p in lib[nc]))) * len(ix) + (ATT + WAGE * 2) * len(pl)); T -= cost; living += cost
        d = G[ix, 2:3] * np.concatenate([x, ext]); Q = np.concatenate([sg(lm + d), sg(lm - d), np.full((len(ix), 1), sg(lm))], 1); qi = (B[ix, nc] * Q).sum(1)
        qb = float(np.average(qi, weights=f[ix, nc])) if len(ix) else float(sg(lm)); ca, cb = e["ask"] + FEE * e["ask"] * (1 - e["ask"]), 1 - e["bid"] + FEE * e["bid"] * (1 - e["bid"])
        side, edge, pr, co = max((qb - ca, 1, e["ask"], ca), (1 - qb - cb, -1, 1 - e["bid"], cb), key=lambda r: r[0])[0:1] and ((1, qb - ca, e["ask"], ca) if qb - ca >= 1 - qb - cb else (-1, 1 - qb - cb, 1 - e["bid"], cb))
        tw = w[:, 0] * np.exp(np.clip(skill[:, 0], -2, 2)); al = T * tw / max(tw.sum(), 1e-9); st = al * np.clip(G[:, 1] * edge / (1 - co), 0, .2) * (1 if full else min(1, w[:, 0].sum() / 2))    # capital goes to those who execute well; under two traders' worth of effort, some edge goes unused
        st *= min(1, LIMIT / max(st.sum(), 1e-9)); n = np.zeros(C); tot = np.floor(st.sum() / co)
        if tot: n = tot * st / st.sum()                                                                             # one order, shared
        sp = float(n.sum() * co); T -= sp; fees += float(n.sum() * (co - pr)); q.append((e["settle"], e, ix, Q, qi, n, side, co, pr, al, x, lm, pl))
        if len(ix): edge_on[nc] += .05 * (1 - float(np.average(B[ix, nc, -1], weights=f[ix, nc])) - edge_on[nc])
        if market:
            need = np.concatenate([[.1 + .3 * edge_on.max()], .7 + 2 * loss, .1 + .5 * (1 - edge_on)]); need /= need.sum(); price = np.log(need / (w.mean(0) + 1e-4))
            a += .02 * (price + .5 * np.clip(skill - skill.mean(0), -2, 2))
        if jostle: a += g.normal(0, .05, a.shape)
        a -= a.mean(1, keepdims=True); np.clip(a, -4, 4, out=a)
    settle(9e18); assert abs(START + trade - fees - living - T) < 1e-4, "money leaked"
    return T / START, adopted, np.mean(hist[len(hist) // 2:], 0)
if __name__ == "__main__":
    k, arm = sys.argv[1:3]; s0 = int(sys.argv[3]) if len(sys.argv) > 3 else 500; R = []
    for s in range(s0, s0 + 24):
        ev = novel(4000, s) if k == "novel" else world(k, 4000, s)
        if arm.startswith("fixed"): r = jobs2.run(ev, s, arm); R.append((r[0], r[1], [.08, .62, .31, .25]))
        else: R.append(run(ev, s, "market" in arm, "jostle" in arm, "commit" in arm, "full" in arm))
    c = np.array([r[0] for r in R]); h = np.mean([r[2] for r in R], 0) * 100
    print(f"{k:10s} {arm:26s} median x{np.median(c):.2f} mean x{c.mean():.2f} max {c.max():.2f} grew {(c>1).sum()}/24 inventions {np.mean([r[1] for r in R]):.1f} | trade {h[0]:.0f}% explore {h[1]:.0f}% play {h[2]:.0f}% | exploring niche 0 {h[3]:.0f}%")
