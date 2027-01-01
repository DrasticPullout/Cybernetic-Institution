"""The collective with hunger, death, and actions that matter. Play money only; simulated edges on recorded prices. No recorded outcome is used.
Each step a cell looks at one of N places (costs money) or rests (costs less). It sees, and learns from, only the place it looks at.
Chains have no length limit, but every link must bring log(S) more evidence before the cell is believed. Chains that lose a link fall apart.
The shared treasury pays for everything. Below $1 the collective is dead. How cells respond to hunger, traces and crowding is evolved, not written.
usage: python3 alive.py evolve VARIANT LINEAGE (0-5) | test
VARIANT full | numb (cannot feel the treasury) | deaf (cannot read others' success or crowding) | stuck (cannot choose where to look, or rest) | short (chains stop at 3)
Decided before any comparison was run: the treasury sense matters if `full` beats `numb` in at least 5 of 6 paired lineages on unseen worlds."""
import json, math, os, sys
D = os.path.dirname(os.path.abspath(__file__)); os.environ["NUMBA_CACHE_DIR"] = os.path.join(D, ".cache", "alive")
import numpy as np
from numba import njit, prange
C, N, S, ERA, NEV, E = 80, 5, 12, 1250, 5000, .9
T0, LOOK, REST, LIMIT, FEE, LS = 400., .006, .0005, 5., .07, math.log(S); DOUBT = 50.      # weight of the market's own price against every cell's guess
VAR = ["full", "numb", "deaf", "stuck", "short"]
GENE = ["reconsider rate", "reconsider when falling", "rest", "rest when poor", "rest when falling", "go where cells succeed", "go where crowded", "crowd when poor", "patience", "patience when poor", "bet size", "bet size when poor", "listen", "go where cells succeed, when poor"]; G = len(GENE)
LO = np.array([-7, -3, -4, -4, -4, -3, -6, -6, 3.5, -2, -3, -3, -2, -3.]); HI = np.array([-2, 3, 4, 4, 4, 3, 6, 6, 6.5, 2, 1, 3, 4, 3.])
@njit(cache=True)
def sg(z): return 1 / (1 + math.exp(-z))
@njit(cache=True)
def life(g, seed, mode, v, bid, ask, R):
    """mode: -1 mixed world (each era: a third of the time no edge, else depth 1-4), 0 never an edge, d>0 always depth d.
    Returns final treasury, step of death, log-score gain, possible gain, longest believed chain, share resting when poor, when rich, amount bet."""
    np.random.seed(2 * seed); ne = NEV // ERA; ep = np.zeros(ne, np.int64); ed_ = np.zeros(ne, np.int64); es = np.zeros(ne); pick = np.zeros((ne, 4), np.int64)
    for k in range(ne):
        ep[k] = np.random.randint(N); es[k] = 1. if np.random.random() < .5 else -1.; pick[k] = np.random.permutation(S)[:4]
        ed_[k] = mode if mode >= 0 else (0 if np.random.random() < 1 / 3 else np.random.randint(1, 5))
    idx = np.random.randint(0, len(bid), (NEV, N)); X = np.empty((NEV, N, S)); U = np.random.random((NEV, N)); nr = R.shape[1]
    for i in range(NEV):
        for n in range(N):
            bits = np.random.randint(0, 1 << S)
            for s in range(S): X[i, n, s] = R[idx[i, n], s] if s < nr else (1. if (bits >> s) & 1 else -1.)
    np.random.seed(2 * seed + 1); place = np.empty(C, np.int64); eye = np.random.randint(0, S, C); ear = -np.ones(C, np.int64); L = np.ones(C, np.int64); eu = np.zeros(C); ed = np.zeros(C); age = np.zeros(C); wu = np.full(C, 1 / S); wd = np.full(C, 1 / S); need = np.zeros(C); tr = np.ones(C); order = np.arange(C); ok = np.zeros(N); redo = np.zeros(C, np.bool_); sc = np.empty(N + 1); cnt = np.zeros(N); here = np.empty((N, C), np.int64); nh = np.zeros(N, np.int64)
    for c in range(C): place[c] = c % N
    T = T0; m1 = m2 = 0.; got = best = bet = 0.; deep = 0; rp = rr = np_ = nr_ = 0.
    for i in range(NEV):
        k = i // ERA; last = T; cnt[:] = 0; rest = 0
        for c in range(C):
            if place[c] >= 0: cnt[place[c]] += 1
            else: rest += 1
        T -= (C - rest) * LOOK + rest * REST; poor = 0. if v == 1 else max(-2., min(3., -math.log(max(T, 1.) / T0)))
        if T < T0: rp += rest / C; np_ += 1
        else: rr += rest / C; nr_ += 1
        if T < 1: return 0., i, got, best, deep, rp / max(np_, 1), rr / max(nr_, 1), bet
        frac = math.exp(g[10] + g[11] * poor); need *= .95; ok *= .99; start = T; nh[:] = 0
        for o in range(C):
            c = order[o]; n = place[c]
            if n >= 0: here[n, nh[n]] = c; nh[n] += 1
        for n in range(N):
            j = idx[i, n]; m = (bid[j] + ask[j]) / 2; lm = math.log(m / (1 - m)); z = 0.
            if n == ep[k] and ed_[k] > 0:
                z = es[k]
                for s in range(ed_[k]): z *= X[i, n, pick[k, s]]
            pt = sg(lm + E * z); y = U[i, n] < pt; best += math.log((pt if y else 1 - pt) / (m if y else 1 - m))
            if cnt[n] == 0: continue
            up = sg(lm + E); dn = sg(lm - E); num = DOUBT * m; den = DOUBT
            for o in range(nh[n]):                                        # in order of arrival: a cell only ever listens to one that was there before it
                c = here[n, o]
                tr[c] = X[i, n, eye[c]] * (tr[ear[c]] if ear[c] >= 0 else 1.); a = wu[c]; b = wd[c]; num += a * (up if tr[c] > 0 else dn) + b * (dn if tr[c] > 0 else up); den += a + b
            q = num / den; got += math.log((q if y else 1 - q) / (m if y else 1 - m)); pa = ask[j]; pb = 1 - bid[j]; ca = pa + FEE * pa * (1 - pa); cb = pb + FEE * pb * (1 - pb); side = q - ca >= 1 - q - cb; co = ca if side else cb; e = (q if side else 1 - q) - co
            if e > 0: st = min(min(LIMIT, start / N), T0 * frac * e / (1 - co)); T += st * ((1. if side == y else 0.) / co - 1); bet += st
            gu = math.log((up if y else 1 - up) / (m if y else 1 - m)); gd = math.log((dn if y else 1 - dn) / (m if y else 1 - m)); fu = math.exp(gu); fd = math.exp(gd); top = math.exp(7.)
            for o in range(nh[n]):
                c = here[n, o]
                a, b = (gu, gd) if tr[c] > 0 else (gd, gu); cap = L[c] * LS + 7; eu[c] = min(cap, eu[c] + a); ed[c] = min(cap, ed[c] + b); wu[c] = min(top, wu[c] * (fu if tr[c] > 0 else fd)); wd[c] = min(top, wd[c] * (fd if tr[c] > 0 else fu)); age[c] += 1; h = max(eu[c], ed[c])
                if h > 1:
                    if ear[c] >= 0: need[ear[c]] = 1.
                    if h > L[c] * LS: ok[n] = max(ok[n], 1.); deep = max(deep, L[c])
        for o in range(C - 1, -1, -1):                                    # a needed cell passes the mark down its chain
            c = order[o]
            if ear[c] >= 0 and need[c] > need[ear[c]]: need[ear[c]] = need[c]
        m1 = .99 * m1 + .01 * (T - last); m2 = .99 * m2 + .01 * abs(T - last); fall = 0. if v == 1 else max(0., -m1 / max(m2, 1e-9)); rate = min(.5, math.exp(g[0] + g[1] * fall)); wait = math.exp(g[8] + g[9] * poor); any_ = False; w = 0; redo[:] = False
        for o in range(C):
            c = order[o]; h = max(eu[c], ed[c])
            if place[c] < 0: redo[c] = np.random.random() < rate
            else: redo[c] = (ear[c] >= 0 and redo[ear[c]]) or (h < 1 and need[c] < .5 and (h < -1.5 or age[c] > wait or np.random.random() < rate))
        for o in range(C):
            if not redo[order[o]]: order[w] = order[o]; w += 1
        if w < C:
            keep = w
            for c in range(C):
                if not redo[c]: continue
                if v == 3: n = c % N
                else:
                    tot = 0.
                    for n in range(N + 1):
                        u = g[2] + g[3] * poor + g[4] * fall if n == N else (0. if v == 2 else (g[5] + g[13] * poor) * ok[n] + (g[6] + g[7] * poor) * (cnt[n] / C - .2))
                        sc[n] = math.exp(max(-20., min(20., u))); tot += sc[n]
                    r = np.random.random() * tot; n = 0
                    while n < N and r > sc[n]: r -= sc[n]; n += 1
                place[c] = n if n < N else -1; eye[c] = np.random.randint(S); ear[c] = -1; L[c] = 1; eu[c] = ed[c] = age[c] = need[c] = 0
                if n < N and np.random.random() < sg(g[12]):              # listen to a cell already at this place, if it meets one
                    for t in range(8):
                        if w == 0: break
                        j = order[np.random.randint(w)]
                        if place[j] == n and (v != 4 or L[j] < 3): ear[c] = j; L[c] = L[j] + 1; break
                wu[c] = wd[c] = math.exp(-L[c] * LS)
                order[w] = c; w += 1
    return T, NEV, got, best, deep, rp / max(np_, 1), rr / max(nr_, 1), bet
@njit(parallel=True, cache=True)
def many(P, seeds, mode, v, bid, ask, R):
    A, W = len(P), len(seeds); out = np.zeros((A * W, 8))
    for q in prange(A * W): out[q] = np.array(life(P[q // W], seeds[q % W], mode, v, bid, ask, R))
    return out.reshape(A, W, 8)
def prices():
    p = os.path.join(D, "snaps.jsonl")
    if not os.path.exists(p):
        g = np.random.default_rng(0); m = g.uniform(.08, .92, 1000).round(2); return m - .01, m + .01, np.zeros((1000, 0))
    r = [json.loads(l) for l in open(p)]; bid, ask = (np.array([e[k] for e in r], float) for k in ("bid", "ask")); m = (bid + ask) / 2; raw = np.stack([m, m - np.array([e["mid6"] for e in r]), ask - bid, np.array([e["vol"] for e in r], float), np.array([e["due"] - e["t"] for e in r], float)], 1)
    md = np.median(raw, 0); tie = np.random.default_rng(0).random(raw.shape) < .5; return bid, ask, np.where(raw > md, 1., np.where(raw < md, -1., np.where(tie, 1., -1.)))
def worth(o): return np.log1p(o[..., 0] / T0)                             # the dead leave nothing; growth compounds
def evolve(v, lin, gens=32, A=32, W=12):
    g = np.random.default_rng(100 + lin); P = g.uniform(LO, HI, (A, G)); data = prices()      # paired: the same lineage number starts from the same genes in every variant
    for t in range(gens):
        o = many(P, np.arange(W) + 10000 * (lin + 1) + t * W, -1, v, *data); f = worth(o).mean(1); r = np.argsort(-f); el = P[r[:10]]
        if t % 15 == 0 or t == gens - 1: print(f"{VAR[v]} {lin} gen {t}: best {f.max():.2f} mean {f.mean():.2f} alive {100*(o[...,0]>0).mean():.0f}%", flush=True)
        if t < gens - 1:
            a, b = g.integers(0, 10, (2, A)); P = np.where(g.random((A, G)) < .5, el[a], el[b]) + g.normal(0, 1, (A, G)) * (HI - LO) * .08 * (g.random((A, G)) < .4); P = np.clip(P, LO, HI); P[:10] = el
    f = worth(many(el, np.arange(200) + 900000 + 1000 * lin, -1, v, *data)).mean(1); np.save(os.path.join(D, f"alive_{VAR[v]}_{lin}.npy"), el[f.argmax()])
if __name__ == "__main__":
    if sys.argv[1] == "evolve": evolve(VAR.index(sys.argv[2]), int(sys.argv[3]))
    else:
        data = prices(); W = 400; seeds = np.arange(W) + 5_000_000; wins = {}
        def line(nm, o, x=""): print(f"{nm:34s} worth {worth(o).mean():.3f} +/- {1.96*worth(o).std()/o[...,0].size**.5:.3f} | alive {100*(o[...,0]>0).mean():5.1f}% | doubled {100*(o[...,0]>2*T0).mean():5.1f}% | resting when poor {100*o[...,5].mean():3.0f}%, when rich {100*o[...,6].mean():3.0f}% | longest chain {o[...,4].mean():.1f}, most {o[...,4].max():.0f} {x}", flush=True)
        fam = {v: np.array([np.load(os.path.join(D, f"alive_{v}_{l}.npy")) for l in range(6)]) for v in VAR if os.path.exists(os.path.join(D, f"alive_{v}_5.npy"))}
        res = {v: many(P, seeds, -1, VAR.index(v), *data) for v, P in fam.items()}; f = worth(res["full"]).mean(1)
        for v, o in res.items(): w = worth(o).mean(1); line(v, o, "" if v == "full" else f"| full better in {(f > w).sum()} of 6")
        line("full, feeling cut after evolving", many(fam["full"], seeds, -1, 1, *data))
        for d in range(5):
            for v in ("full", "short", "numb"):
                if v in fam: o = many(fam[v], seeds, d, VAR.index(v), *data); line(f"{v}, " + (f"edge needs {d} inputs" if d else "no edge exists"), o, f"| gain {o[...,2].mean():+.1f}")
        for i, nm in enumerate(GENE): print(f"  {nm:36s} full " + " ".join(f"{x:+5.1f}" for x in fam["full"][:, i]))
