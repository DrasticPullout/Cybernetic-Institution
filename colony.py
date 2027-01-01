"""Many triad cells on one shared treasury: they learn from prediction error, are fed by being used, sleep, and divide. Simulated world, play money.
World: 4 places, 12 readings. At each place one pattern (one reading, or the product of two) moves the odds, and it changes without warning.
Winters make looking five times dearer, unannounced. In the `returning` world old patterns come back; in the `fresh` world they never do.
Cell: one place, one pattern. It believes an effect with an uncertainty, a chance that the effect is real at all, and a cost of looking.
Each cell corrects itself from what the others failed to explain. Each step it looks only if an imagined draw from its beliefs pays for the look.
Energy: half the betting income flows to cells by how much worse the prediction would have been without them. Looking and being awake burn it.
At zero a cell sleeps and keeps what it learned. A well fed cell divides: the daughter copies it and changes one thing. The treasury also pays for a few new or woken cells, in proportion to its size.
Nothing can exceed MAX cells. Below $1 the colony is dead.
usage: python3 colony.py WORLD      WORLD returning | fresh | barren
Decided before the first run. Six batches of 50 paired worlds, with winters. An ability matters if `full` beats the version without it in at least 5 of 6 batches, in BOTH the returning and the fresh world."""
import math, os, sys
D = os.path.dirname(os.path.abspath(__file__)); os.environ["NUMBA_CACHE_DIR"] = os.path.join(D, ".cache", "colony")
import numpy as np
from numba import njit, prange
from cell import sg, bet, table, pay
N, S, MAX, NEV, HAZ, SEASON = 4, 12, 200, 6000, .001, 1000
T0, LOOK, AWAKE, COLD, BIRTH, SEED, SHARE, REAL, P0 = 100., .002, .0002, 5., .1, .0003, .5, .02, .5
NAMES = ["full", "no self: assumes what looking costs", "wipes instead of sleeping", "never divides", "fixed size, 48 cells, no energy", "fixed size, 200 cells, no energy"]
@njit(cache=True)
def life(v, world, seed, t):
    """Returns final treasury, step of death, insight captured, possible insight, mean awake, peak awake, two-reading share of possible insight captured, awake in late summer, awake in late winter."""
    np.random.seed(2 * seed); pa = np.zeros((N, 3), np.int64); pw = np.zeros((N, 3)); cur = np.zeros(N, np.int64)
    for n in range(N):
        for k in range(3):
            a = np.random.randint(S); b = (a + np.random.randint(1, S)) % S; pa[n, k] = (1 << a) | ((1 << b) if np.random.random() < .4 else 0); pw[n, k] = np.random.uniform(.6, 1.4) * (1 if np.random.random() < .5 else -1)
    TM = np.zeros((NEV, N), np.int64); TW = np.zeros((NEV, N)); M = np.random.uniform(.1, .9, (NEV, N)); U = np.random.random((NEV, N)); X = np.random.randint(0, 1 << S, (NEV, N))
    for n in range(N):
        k = 0
        for i in range(NEV):
            if np.random.random() < HAZ:
                k = (k + np.random.randint(1, 3)) % 3
                if world == 1: a = np.random.randint(S); b = (a + np.random.randint(1, S)) % S; pa[n, k] = (1 << a) | ((1 << b) if np.random.random() < .4 else 0); pw[n, k] = np.random.uniform(.6, 1.4) * (1 if np.random.random() < .5 else -1)
            TM[i, n] = pa[n, k]; TW[i, n] = 0. if world == 2 else pw[n, k]
    np.random.seed(2 * seed + 1); C = 48 if v == 4 else MAX; fixed = v >= 4; st = np.zeros(C, np.int64); pl = np.zeros(C, np.int64); mk = np.zeros(C, np.int64); w = np.zeros(C); P = np.ones(C) * P0; c = np.ones(C) * LOOK; V = np.ones(C) * 1e-6; en = np.zeros(C); use = np.zeros(C); nb = np.zeros(C); sig = np.zeros(C); pi = np.zeros(C); look = np.zeros(C, np.bool_)
    T = T0; income = 0.; got = best = g2 = b2 = aw = su = wi = 0.; peak = 0; l0 = math.log(REAL / (1 - REAL)); q = .0007; cq = 1e-9; cr = 1e-8
    if fixed:
        for j in range(C): st[j] = 1; pl[j] = j % N; mk[j] = 1 << ((j // N) % S) if j < N * S else (1 << np.random.randint(S)) | (1 << np.random.randint(S)); nb[j] = 1. if mk[j] & (mk[j] - 1) == 0 else 2.
    for i in range(NEV):
        cold = (i // SEASON) % 2 == 1; price = LOOK * (COLD if cold else 1.); na = 0
        for j in range(C):
            look[j] = False
            if st[j] == 0: continue
            P[j] = min(P0, P[j] + q); V[j] = min(1e-4, V[j] + cq)
            if st[j] == 2: continue
            na += 1; guess = LOOK if v == 1 else max(0., c[j] + math.sqrt(V[j]) * np.random.normal()); look[j] = pay(t, w[j] + math.sqrt(P[j]) * np.random.normal()) > guess * nb[j]
            if fixed: T -= AWAKE
            else: en[j] -= AWAKE
            pi[j] = 1 / (1 + math.exp(-max(-30., min(30., l0 + .5 * (w[j] ** 2 / P[j] - math.log(P0 / P[j]))))))
        aw += na / NEV; peak = max(peak, na)
        if i % SEASON >= SEASON // 2:
            if cold: wi += na / (NEV / 4)
            else: su += na / (NEV / 4)
        made = 0.; tot = 0.
        for n in range(N):
            m = M[i, n]; lm = math.log(m / (1 - m)); z = X[i, n] & TM[i, n]; s = 1.
            while z: s = -s; z &= z - 1
            pt = sg(lm + TW[i, n] * s); y = U[i, n] < pt; g = math.log((pt if y else 1 - pt) / (m if y else 1 - m)); best += g; two = TM[i, n] & (TM[i, n] - 1) != 0
            if two: b2 += g
            L = 0.; any_ = False
            for j in range(C):
                if look[j] and pl[j] == n:
                    z = X[i, n] & mk[j]; s = 1.
                    while z: s = -s; z &= z - 1
                    sig[j] = s; L += pi[j] * w[j] * s; any_ = True
            if not any_: continue
            L = max(-3., min(3., L)); p = sg(lm + L); g = math.log((p if y else 1 - p) / (m if y else 1 - m)); got += g
            if two: g2 += g
            k, up, co, _ = bet(p, m); k = min(k, max(0., T) / 10); r = k * ((1. if up == y else 0.) / co - 1); T += r; made += r
            for j in range(C):
                if not (look[j] and pl[j] == n): continue
                mine = pi[j] * w[j] * sig[j]; o = sg(lm + L - mine); use[j] = .98 * use[j] + .02 * math.log((p if y else 1 - p) / (o if y else 1 - o)); o = sg(lm + L - mine + w[j] * sig[j]); h = o * (1 - o); w[j] += P[j] / (1 + P[j] * h) * sig[j] * ((1. if y else 0.) - o); P[j] /= 1 + P[j] * h      # learn from what the others missed
                x = price * (1 + .05 * np.random.normal()); G = V[j] / (V[j] + cr); c[j] += G * (x - c[j]); V[j] *= 1 - G
                if fixed: T -= x * nb[j]
                else: en[j] -= x * nb[j]
        if not fixed:
            income = .99 * income + .01 * made
            for j in range(C):
                if st[j] == 1 and use[j] > 0 and en[j] < 1: tot += use[j]
            if tot > 0 and income > 0:                                     # feed the cells that are used
                for j in range(C):
                    if st[j] == 1 and use[j] > 0 and en[j] < 1: f = min(1 - en[j], SHARE * income * use[j] / tot); en[j] += f; T -= f
            for j in range(C):
                if st[j] == 1 and en[j] <= 0: st[j] = 0 if v == 2 else 2; en[j] = use[j] = 0.
            births = 1 if np.random.random() < min(1., SEED * max(0., T) / BIRTH) else 0; par = -1
            if v != 3:
                j = np.random.randint(C)                                   # one cell a step gets the chance to divide
                if st[j] == 1 and en[j] > 4 * BIRTH: par = j
            for h in range(2):
                if h == 0 and not births or h == 1 and par < 0: continue
                wake = -1
                if h == 0 and np.random.random() < .5:                     # wake a sleeper: of a few, the one that imagines the most
                    top = 0.
                    for z in range(8):
                        j = np.random.randint(C)
                        if st[j] == 2: s = abs(w[j] + math.sqrt(P[j]) * np.random.normal()); wake, top = (j, s) if s > top else (wake, top)
                if wake < 0:
                    if h == 0: n = np.random.randint(N); a = 1 << np.random.randint(S); a = a | (1 << np.random.randint(S)) if np.random.random() < .3 else a
                    elif np.random.random() < .5: n = pl[par]; a = mk[par] ^ (1 << np.random.randint(S))
                    else: n = np.random.randint(N); a = mk[par]
                    if a == 0: continue
                    dup = False; slot = -1; low = 1e9
                    for j in range(C):
                        if st[j] and pl[j] == n and mk[j] == a: dup = st[j] == 1; wake = j if st[j] == 2 else -1; slot = -2; break
                        s = -1. if st[j] == 0 else abs(w[j]) if st[j] == 2 else 1e9      # room is made by the sleeper that knows least
                        if s < low: low = s; slot = j
                    if dup or slot == -1: continue
                    if wake < 0:
                        j = slot; pl[j] = n; mk[j] = a; nb[j] = 0
                        while a: nb[j] += 1; a &= a - 1
                        w[j] = 0.; P[j] = P0; c[j] = c[par] if h else LOOK; V[j] = V[par] if h else 1e-4; wake = j
                if h: en[par] -= BIRTH
                else: T -= BIRTH
                st[wake] = 1; en[wake] = BIRTH; use[wake] = 0.
        if T < 1: return 0., i, got, best, aw, peak, g2 / max(b2, 1e-9), su, wi
    return T, NEV, got, best, aw, peak, g2 / max(b2, 1e-9), su, wi
@njit(parallel=True, cache=True)
def many(v, world, W, s0, t):
    o = np.zeros((W, 9))
    for s in prange(W): o[s] = np.array(life(v, world, s0 + s, t))
    return o
if __name__ == "__main__":
    t = table(); nm = sys.argv[1]; world = ["returning", "fresh", "barren"].index(nm); W = 300; R = [many(v, world, W, 7000, t) for v in range(6)]; print(f"{nm}: started with ${T0:.0f}")
    for v, o in enumerate(R):
        d = R[0][:, 0] - o[:, 0]; print(f"  {NAMES[v]:36s} ends ${o[:,0].mean():6.1f} | alive {100*(o[:,0]>0).mean():3.0f}% | insight {100*o[:,2].sum()/o[:,3].sum() if world<2 else 0:4.0f}% | awake mean {o[:,4].mean():4.0f} peak {o[:,5].max():3.0f}, summer {o[:,7].mean():3.0f} winter {o[:,8].mean():3.0f} " + (f"| full better by {d.mean():+6.1f} +/- {1.96*d.std()/W**.5:.1f}, batches {(d.reshape(6, 50).mean(1) > 0).sum()}/6" if v else ""), flush=True)
