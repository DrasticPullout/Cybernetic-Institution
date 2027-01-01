"""Bodies evolve how their cells respond. Nobody writes the response rules or defines success: treasury buys offspring.
Every cell senses: environment (same market for all), substrate (same treasury and traces for all), beliefs (its own history).
usage: python3 evo.py check | evolve VARIANT GENS OUT | test FILES...     VARIANT full|notraces|notreasury|fixed"""
import os, sys, time, math
CELLS = int(os.environ.get("CELLS", 26)); os.environ["NUMBA_CACHE_DIR"] = os.path.dirname(os.path.abspath(__file__)) + f"/.cache/{CELLS}_{os.environ.get('HURT', 0)}"      # compiled code is per size
import numpy as np
from numba import njit, prange, set_num_threads
# HURT=1: 100 events after an edge appears, every explorer and player in its niche is disabled for good
N, K, X, C, LAG = 4, 6, 3, CELLS, 10; Z = C / 26; HURT = int(os.environ.get("HURT", 0)); KX = K + X; H = 2 * KX + 1; START, LIMIT, ERA, NEV = 800. * Z, 100. * Z, 1500, 6000
BASE, ATT, WAGE, MOVE, FEE = .004, .006, .003, .25, .07; NS = 7; NG = 3 * NS + 6
SIG = ["bias", "treasury falling", "explorer traces", "player traces", "trader traces", "someone was right here", "own belief in edge"]
@njit(cache=True)
def sg(z): return 1 / (1 + math.exp(-max(-30., min(30., z))))
@njit(cache=True)
def lg(p): return math.log(p / (1 - p))
@njit(cache=True)
def clp(v, a, b): return max(a, min(b, v))
@njit(cache=True)
def life(gen, kind, seed, blind):
    """One body, one lifetime. gen: genome. kind 0 evolving, 1 seasons, 2 no edge, 3 fast (edges change every 600 events, never evolved on). Returns final treasury and job counts."""
    np.random.seed(seed * 2 + 1); eh = np.zeros((40, N)); ec = np.zeros((40, N)); per = 600 if kind == 3 else ERA; prev = -1      # the world is drawn first, so every body meets the same one
    for E in range(NEV // per):
        if kind == 0 or kind == 3:
            h = np.random.randint(N)
            while h == prev: h = np.random.randint(N)
            prev = h; eh[E, h] = 1. if np.random.random() < .5 else -1.; ec[E, h] = E % 2 if kind == 0 else (1. if np.random.random() < .5 else 0.)
        if kind == 1 and E % 2 == 1:
            o = np.random.permutation(N)
            for j in range(3): eh[E, o[j]] = 1. if np.random.random() < .5 else -1.; ec[E, o[j]] = (1. if j == 0 else 0.)
    M = np.empty(NEV); D = np.empty(NEV); Y = np.empty(NEV, np.bool_)
    for i in range(NEV):
        m = np.random.uniform(.2, .8); m6 = clp(sg(lg(m) - np.random.normal(0, .7)), .01, .99); m = round(m * 100) / 100; d = lg(m) - lg(m6); L = lg(m); E = i // per; h = i % N
        z = clp(L / 2 * d / .3, -2., 2.) if ec[E, h] else d; M[i] = m; D[i] = d; Y[i] = np.random.random() < sg(L + .8 * eh[E, h] * z)
    np.random.seed(seed * 2 + 2); w = gen[:3 * NS].reshape(3, NS); stay = gen[3 * NS]; r0 = min(.02, math.exp(gen[3 * NS + 1])); r1 = min(.02, math.exp(gen[3 * NS + 2])); sm = np.exp(gen[3 * NS + 3:]); sm = sm / sm.sum() * C
    nt = max(1, int(round(sm[0]))); ne = min(C - nt, int(round(sm[1]))); job = np.empty(C, np.int64); home = np.empty(C, np.int64)
    lame = np.zeros(C, np.bool_)
    for c in range(C): job[c] = 0 if c < nt else 1 if c < nt + ne else 2; home[c] = (c - (0 if c < nt else nt if c < nt + ne else nt + ne)) % N
    if blind != 3:
        for c in range(C): job[c] = np.random.randint(3); home[c] = np.random.randint(N)        # nobody is assigned anything
    prior = np.zeros(H); prior[:K] = .5 / (2 * K); prior[KX:KX + K] = .5 / (2 * K); prior[-1] = .5; P = np.empty((N, H)); B = np.empty((C, N, H))
    for n in range(N): P[n] = prior; B[:, n] = prior
    f = np.ones((C, N)); hz = np.empty(C); bo = np.empty(C); sz = np.empty(C); tp = np.empty((C, 2), np.int64); tu = np.zeros(C); td = np.zeros(C); ta = np.zeros(C)
    for c in range(C): hz[c] = 10 ** np.random.uniform(-3, -1); bo[c] = np.random.uniform(.1, .6); sz[c] = np.random.uniform(.3, 1.2); tp[c, 0] = np.random.randint(K); tp[c, 1] = np.random.randint(K)
    lib = -np.ones((N, X, 2), np.int64); lb = np.zeros((N, X)); rms = np.ones((K, K)) * .3; sn = np.zeros(20); sr = np.zeros(20); T = START; last = T; held = 0.; tr = 0.; ab = 0.
    rQ = np.zeros((LAG, C, H)); rq = np.zeros((LAG, C)); rw = np.zeros((LAG, C), np.bool_); rx = np.zeros((LAG, K)); rn = np.zeros(LAG); rs = np.zeros(LAG); rc = np.zeros(LAG); rp = np.zeros(LAG); x = np.empty(KX); hist = np.zeros((NEV // 250, 3)); te = np.ones(N); tpl = np.ones(N); tt = 1.; ok = np.zeros(N); sc = np.empty(3 * N)
    for i in range(NEV + LAG):
        j = i - LAG; s = i % LAG
        if j >= 0:
            nc = j % N; y = Y[j]; lm = lg(M[j]); m = M[j]; sn[j % 20] += 1; sr[j % 20] += y - m
            if (rs[s] > 0) == y: T += rn[s]
            held -= rn[s] * rp[s]; gs = 0.; gw = 0.; mf = 0.
            for c in range(C):
                if rw[s, c]:
                    t = 0.
                    for k in range(H): B[c, nc, k] *= rQ[s, c, k] if y else 1 - rQ[s, c, k]; t += B[c, nc, k]
                    for k in range(H): B[c, nc, k] /= t
                    g = math.log((rq[s, c] if y else 1 - rq[s, c]) / (m if y else 1 - m)); gs += g; gw += 1; f[c, nc] *= math.exp(clp(g, -1., 1.))
                mf += f[c, nc] / C
            for c in range(C): f[c, nc] = .998 * f[c, nc] / mf + .002
            if gw: ok[nc] = .97 * ok[nc] + .03 * gs / gw * 30
            for c in range(C):
                if lame[c] or job[c] != 2 or home[c] != nc: continue
                a, b = tp[c]; z = clp(rx[s, a] * rx[s, b] / rms[a, b], -2., 2.); ta[c] += 1; p = sg(lm + .6 * z); tu[c] += math.log((p if y else 1 - p) / (m if y else 1 - m)); p = sg(lm - .6 * z); td[c] += math.log((p if y else 1 - p) / (m if y else 1 - m)); best = max(tu[c], td[c]); new = best < -1 or ta[c] > 150
                if best > math.log(50):
                    dup = False
                    for k in range(X): dup |= (lib[nc, k, 0] == min(a, b) and lib[nc, k, 1] == max(a, b))
                    if not dup:
                        k = 0
                        for q in range(X):
                            if lib[nc, q, 0] < 0: k = q; break
                            if lb[nc, q] < lb[nc, k]: k = q
                        lib[nc, k, 0] = min(a, b); lib[nc, k, 1] = max(a, b); lb[nc, k] = best; new = True; P[nc, K + k] = .03; P[nc, KX + K + k] = .03; P[nc] /= P[nc].sum()
                        for o in range(C): B[o, nc, K + k] = .05; B[o, nc, KX + K + k] = .05; B[o, nc] /= B[o, nc].sum()
                if new: tp[c, 0] = np.random.randint(K); tp[c, 1] = np.random.randint(K); tu[c] = td[c] = ta[c] = 0
        rn[s] = 0; rw[s, :] = False
        if i >= NEV: rs[s] = 0; continue
        if T + held < 1: return T, hist
        if HURT and i >= per and i % per == 100:
            for h in range(N):
                if eh[i // per, h]:
                    for c in range(C): lame[c] |= job[c] != 0 and home[c] == h
                    break
        nc = i % N; m = M[i]; lm = lg(m); x[0] = lm / 2; x[1] = clp(D[i], -2., 2.); x[2] = 1; x[3] = 4 * sr[i % 20] / (sn[i % 20] + 5); x[4] = 0; x[5] = np.random.normal()
        for a in range(K):
            rx[s, a] = x[a]
            for b in range(K): rms[a, b] = max(1e-6, .99 * rms[a, b] + .01 * abs(x[a] * x[b]))
        nl = 0
        for k in range(X):
            lb[nc, k] *= .999; x[K + k] = 0.
            if lib[nc, k, 0] >= 0: nl += 1; x[K + k] = clp(x[lib[nc, k, 0]] * x[lib[nc, k, 1]] / rms[lib[nc, k, 0], lib[nc, k, 1]], -2., 2.)
        cost = 0.; num = 0.; den = 0.; kf = 0.; ntr = 0; cx = 0; cp = 0
        for c in range(C):
            if lame[c]: continue
            cost += BASE
            for k in range(H): B[c, nc, k] = (1 - hz[c]) * B[c, nc, k] + hz[c] * P[nc, k]
            if job[c] == 0: kf += bo[c]; ntr += 1
            elif home[c] == nc and job[c] == 2: cost += ATT + 2 * WAGE; cp += 1
            elif home[c] == nc:
                cost += ATT + WAGE * (K + nl); cx += 1; rw[s, c] = True; q = 0.
                for k in range(KX): rQ[s, c, k] = sg(lm + sz[c] * x[k]); rQ[s, c, KX + k] = sg(lm - sz[c] * x[k])
                rQ[s, c, H - 1] = m
                for k in range(H): q += B[c, nc, k] * rQ[s, c, k]
                rq[s, c] = q; num += f[c, nc] * q; den += f[c, nc]
        T -= min(T, cost); te[nc] = .9 * te[nc] + .1 * cx / 4 / Z; tpl[nc] = .9 * tpl[nc] + .1 * cp / 4 / Z; tt = .98 * tt + .02 * ntr / 4 / Z
        if cx and ntr:
            q = num / den; pa = m + .01; pb = 1 - m + .01; ca = pa + FEE * pa * (1 - pa); cb = pb + FEE * pb * (1 - pb); up = q - ca >= 1 - q - cb; ed = q - ca if up else 1 - q - cb; co = ca if up else cb
            n = math.floor(min(LIMIT, T * clp(kf / ntr * ed / (1 - co), 0., .2)) / co); T -= n * co; rn[s] = n; rs[s] = 1. if up else -1.; rp[s] = pa if up else pb; held += n * rp[s]
        dT = T + held - last; last = T + held; tr = .99 * tr + .01 * dT; ab = .99 * ab + .01 * abs(dT); ill = max(0., -tr / max(ab, 1e-9)); ils = 0. if blind == 2 else ill
        for c in range(C):
            if lame[c]: continue
            hist[i // 250, job[c]] += 1 / 250
            if T > 5 and np.random.random() < r0 + r1 * ils:
                tot = 0.
                for jb in range(3):
                    for h in range(N):
                        v = w[jb, 0] + w[jb, 1] * ils + w[jb, 6] * (1 - B[c, h, H - 1])
                        if blind != 1: v += w[jb, 2] * (te[h] - 1) + w[jb, 3] * (tpl[h] - .5) + w[jb, 4] * (tt - .5) + w[jb, 5] * clp(ok[h], -2., 2.)
                        if job[c] == jb and (home[c] == h or jb == 0): v += stay
                        elif jb == 0: v -= 0.
                        sc[jb * N + h] = math.exp(clp(v, -20., 20.)); tot += sc[jb * N + h]
                u = np.random.random() * tot; k = 0
                while k < 3 * N - 1 and u > sc[k]: u -= sc[k]; k += 1
                if k // N != job[c] or (k // N > 0 and k % N != home[c]): job[c] = k // N; home[c] = k % N; T -= MOVE; last -= MOVE; tp[c, 0] = np.random.randint(K); tp[c, 1] = np.random.randint(K); tu[c] = td[c] = ta[c] = 0
    return T, hist
@njit(parallel=True, cache=True)
def many(G, kinds, seeds, blind):
    A, W = len(G), len(seeds); R = np.zeros((A, W)); Hh = np.zeros((A, W, NEV // 250, 3))
    for i in prange(A * W): a, b = i // W, i % W; r = life(G[a], kinds[b], seeds[b], blind); R[a, b] = r[0] / START; Hh[a, b] = r[1]
    return R, Hh
def fixed(split):
    g = np.zeros(NG); g[3 * NS + 1:3 * NS + 3] = -50; g[3 * NS + 3:] = np.log(np.maximum(split, .01)); return g
BL = dict(full=0, notraces=1, notreasury=2, fixed=3)
def evolve(var, gens, out, A=128, W=6):
    """Everyone in a generation meets the same worlds. The richest quarter reproduce."""
    g = np.random.default_rng(5); G = np.tile(fixed([2, 16, 8]), (A, 1)); sd = np.full(NG, .4)
    if var == "fixed": sd[:3 * NS + 3] = 0
    else: G[:, 3 * NS + 1:3 * NS + 3] = np.log(.002); G += g.normal(0, .5, G.shape)
    for t in range(gens):
        R, _ = many(G, np.arange(W) % 2, 10_000 + t * W + np.arange(W), BL[var]); top = np.argsort(-R.sum(1))[:A // 4]
        if t % 10 == 0 or t == gens - 1: print(var, "gen", t, "grew %.0f%%" % (100 * (R > 1).mean()), "mean x%.2f" % R.mean(), flush=True)
        pa, pb = g.choice(top, A), g.choice(top, A); mix = (g.random(G.shape) < .5) & (g.random((A, 1)) < .5); G = np.where(mix, G[pb], G[pa]) + g.normal(0, 1, G.shape) * sd * (g.random(G.shape) < .15)
        np.save(out, G)
def table(named, nw=400):
    for k, nm in enumerate(("evolving", "seasons", "no edge", "fast, never evolved on")):
        for name, G, bl in named:
            G = np.atleast_2d(G); R = np.concatenate([many(G[a:a + 1], np.full(nw // len(G), k), 900_000 + a * (nw // len(G)) + np.arange(nw // len(G)), bl)[0][0] for a in range(len(G))]); gr = (R > 1).mean()
            print(f"{nm:23s} {name:28s} grew {100*gr:5.1f}% +/- {196*(gr*(1-gr)/len(R))**.5:.1f}  median x{np.median(R):.2f} mean x{R.mean():.2f}", flush=True)
if __name__ == "__main__":
    set_num_threads(4 if sys.argv[1] != "evolve" else 1); c = sys.argv[1]
    if c == "check":
        hl = fixed([2, 16, 8]); hl[3 * NS + 1] = np.log(.0003); hl[3 * NS + 2] = np.log(.004); t = time.time(); many(fixed([2, 16, 8])[None], np.zeros(4, int), np.arange(4), 0); print("compile", round(time.time() - t, 1)); t = time.time()
        table([("fixed 2-16-8", fixed([2, 16, 8]), 0), ("fixed 2-8-16", fixed([2, 8, 16]), 0), ("fixed 14-8-4", fixed([14, 8, 4]), 0), ("health rule", hl, 0)]); print("runs/s", round(6400 / (time.time() - t)))
    elif c == "evolve": evolve(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif c == "test":      # whole evolved populations, on worlds none of them has met
        V = ("full", "notraces", "notreasury", "fixed"); E = {v: np.load(f"{sys.argv[2]}_{v}.npy") for v in V}
        table([("unevolved 2-16-8", fixed([2, 16, 8]), 3)] + [("evolved " + v, E[v], BL[v]) for v in V] + [("full, traces cut", E["full"], 1), ("full, treasury cut", E["full"], 2)], 1280)
    elif c == "size":
        f = np.load(sys.argv[2] + "_full.npy"); x = np.load(sys.argv[2] + "_fixed.npy"); print("cells", C); table([("evolved full", f, 0), ("evolved fixed", x, 0)], 600)
    elif c == "look":
        f = np.load(sys.argv[2] + "_full.npy"); m = f.mean(0); sd = f.std(0); print("start mix", np.round(26 * np.exp(m[-3:]) / np.exp(m[-3:]).sum(), 1), "| fixed lineage", np.round(26 * np.mean([np.exp(v[-3:]) / np.exp(v[-3:]).sum() for v in np.load(sys.argv[2] + "_fixed.npy")], 0), 1), "| stay %.2f" % m[3 * NS], "change rate calm %.4f falling adds %.4f" % (np.exp(m[3 * NS + 1]), np.exp(m[3 * NS + 2])))
        for j, n in enumerate(("trade", "explore", "play")): print(n, {SIG[k]: f"{m[j*NS+k]:+.2f}±{sd[j*NS+k]:.2f}" for k in range(NS)})
        for k, nm in enumerate(("evolving", "seasons", "no edge", "fast")):
            _, h = many(f[:60], np.full(20, k), 950_000 + np.arange(20), 0); h = h.reshape(-1, NEV // 250, 3); h[h.sum(2) < C - 1] = np.nan; print(nm, "jobs at end of each quarter", " | ".join("/".join("%.0f" % v for v in np.nanmean(h[:, q], 0)) for q in (5, 11, 17, 23)))
