"""One organism. The treasury is the blood: no cell owns money, and the whole dies together.
equal:  every cell gets the same flow
flow:   flow widens to cells that bring money in and narrows to cells that lose it; a trickle keeps every cell alive
panic:  flow, plus one signal all cells share. Falling short of expectation raises doubt (doubt) and shrinks bets (freeze)
learn:  flow, plus a local signal. A loss beyond ordinary bad luck makes that organ learn faster; it never stops trading, and it passes
Cells never see a balance or P&L as information. It only changes what they can do.
usage: python3 body2.py WORLD [first_seed]"""
import sys, random
import numpy as np
from eco2 import world, Board, BASE, ATT, WAGE, N, K, YOLK, POP, CAP, FEE, mid
from eco import clip, logit
from eco3 import H, sg, run as separate
GAIN, LEAK, MINC = 3., .002, 8
def run(ev, seed, flow, pulse):
    g = np.random.default_rng(seed); board = Board(random.Random(seed)); prior = np.full(H, .5 / (2 * K)); prior[-1] = .5
    c = POP; home = np.arange(c) % N; B = np.tile(prior, (c, N, 1)); f = np.full(c, 1 / c); uid = np.arange(c); nxt = c
    G = np.stack([10 ** g.uniform(-3, -1, c), g.uniform(.1, .6, c), g.uniform(.3, 1.2, c)], 1)      # hazard, boldness, edge size
    T = YOLK * POP; trade = fees = living = 0.; q = []; S = np.zeros(N); dead = None; idle = 0
    def settle(until):
        nonlocal T, trade, f, S
        while q and q[0][0] <= until:
            _, e, u, n, side, pr, co, Q, exp_, sd, al = q.pop(0); y = bool(e["yes"]); board.settle(e, y)
            cash = np.where((side == 1) == y, n, 0.); pnl = cash - n * co; T += float(cash.sum()); trade += float((cash - n * pr).sum())
            pos = {v: i for i, v in enumerate(uid)}; ok = np.array([v in pos for v in u], bool); j = np.array([pos[v] for v in u[ok]], int)
            if len(j):
                b = B[j, e["niche"]] * (Q[ok] if y else 1 - Q[ok]); B[j, e["niche"]] = b / b.sum(1, keepdims=True)
                if flow: f[j] *= np.exp(np.clip(GAIN * pnl[ok] / np.maximum(al[ok], 1e-9), -1, 1)); f = (1 - LEAK) * f / f.sum() + LEAK / len(f)
            if sd > 0: w = e["niche"] if pulse == "learn" else slice(None); S[w] = .9 * S[w] + .1 * np.clip((pnl.sum() - exp_) / sd, -3, 3) / .23         # about unit variance when the body's beliefs are right
    for i, e in enumerate(ev):
        settle(e["t"])
        if T < YOLK and not q: dead = i; break
        x = np.array(board.signals(e)); nc = e["niche"]; z_ = S[nc]; doubt = nerve = 1.
        if pulse in ("panic", "doubt"): doubt = np.clip(np.exp(-z_), .25, 20)
        if pulse in ("panic", "freeze"): nerve = np.clip(1 + z_ / 2, .1, 1.5)
        if pulse == "learn": doubt = np.clip(np.exp(-z_ - 2), 1, 20); S[nc] *= .98      # only beyond ordinary bad luck, only this organ, and it passes
        h = np.clip(G[:, :1] * doubt, 0, .5); B[:, nc] = (1 - h) * B[:, nc] + h * prior
        cost = min(T, BASE * len(f) + (ATT + WAGE * K) * (home == nc).sum()); T -= cost; living += cost
        ix = np.flatnonzero(home == nc)
        if len(ix):
            Lm = logit(clip(mid(e))); d = G[ix, 2:3] * x; Q = np.concatenate([sg(Lm + d), sg(Lm - d), np.full((len(ix), 1), sg(Lm))], 1); q_ = (B[ix, nc] * Q).sum(1)
            a, b = e["ask"], 1 - e["bid"]; ca, cb = a + FEE * a * (1 - a), b + FEE * b * (1 - b); ea, eb = q_ - ca, 1 - q_ - cb
            side = np.where(ea >= eb, 1, -1); edge = np.maximum(ea, eb); pr = np.where(side == 1, a, b); co = np.where(side == 1, ca, cb); al = f[ix] * T
            n = np.maximum(0, np.floor(np.minimum(al * np.clip(G[ix, 1] * nerve * edge / (1 - co), 0, .2), 50) / co)); spend = float((n * co).sum())
            idle += i >= len(ev) - 1000 and spend == 0; T -= spend; fees += float((n * (co - pr)).sum()); net = float((n * side).sum()); p = float(np.average(q_, weights=n)) if n.sum() else .5
            q.append((e["settle"], e, uid[ix].copy(), n, side, pr, co, Q, float((n * edge).sum()), abs(net) * (p * (1 - p)) ** .5, al))
        want = int(np.clip(T / YOLK, MINC, CAP))                                                    # body size follows the blood supply, as in eco3: one cell per $20
        for _ in range(3):
            k = np.bincount(home, minlength=N)
            if len(f) > want:
                z = np.flatnonzero(home == k.argmax()); r = z[f[z].argmin()]; keep = np.arange(len(f)) != r
                home, B, f, uid, G = home[keep], B[keep], f[keep], uid[keep], G[keep]; f = f / f.sum()
            elif len(f) < want:
                z = np.flatnonzero(home == k.argmin()); s = g.choice(z, min(5, len(z)), replace=False); r = s[f[s].argmax()]; f[r] /= 2
                home = np.append(home, home[r]); B = np.concatenate([B, B[r:r + 1]]); f = np.append(f, f[r]); uid = np.append(uid, nxt); nxt += 1
                G = np.concatenate([G, np.minimum(G[r] * np.exp(g.normal(0, .15, 3)), [.3, .8, 3])[None]])
    settle(9e18); assert abs(YOLK * POP + trade - fees - living - T) < 1e-3, "money leaked"
    return T / (YOLK * POP), idle / 1000
if __name__ == "__main__":
    k = sys.argv[1]; s0 = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    for nm in ("flow", "panic", "freeze", "doubt", "learn"):
        R = [run(world(k, 4000, s), s, 1, "" if nm == "flow" else nm) for s in range(s0, s0 + 12)]; c = sorted(r[0] for r in R)
        print(f"{k:10s} {nm:7s} median x{(c[5]+c[6])/2:.2f} mean x{np.mean(c):.2f} [{c[0]:.2f}-{c[-1]:.2f}] grew {sum(v>1 for v in c)}/12  not trading at end {100*np.mean([r[1] for r in R]):.0f}%", flush=True)
