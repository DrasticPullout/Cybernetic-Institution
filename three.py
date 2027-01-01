"""Three capable cells, one job each, against one cell doing everything and a colony of tiny ones. Simulated, play money.
World: the varying-work world of divide.py, but half the patterns are the product of two readings. 21 possible ideas for each of 6 kinds of market.
A capable cell watches up to 8 markets a step and can test several ideas on each: 0.01 to watch a market, 0.001 per idea tested, 0.01 per step to be awake.
trader: bets where the group already has a proven idea, testing only that idea | explorer: tests the 6 plain readings where nothing is proven | player: tests 6 random combinations there, which no list contains
What any cell learns is a trace all of them read. Variants:
 jobs     one trader, one explorer, one player, for life
 earned   three cells that pick a job every 100 steps from what each job has brought in. A finder is paid half of what its idea earns
 one      one cell with the capacity of all three: trades where an idea is proven, tests all 21 ideas where none is
 colony   the tiny dividing cells of divide.py, by selection
usage: python3 three.py whole | hurt       hurt: halfway through, one of the three cells stops for good
Decided before the first run. Six batches of 50 paired worlds. A beats B if it ends richer in at least 5 of 6 batches. Anything else is no difference."""
import math, os, sys
D = os.path.dirname(os.path.abspath(__file__)); os.environ["NUMBA_CACHE_DIR"] = os.path.join(D, ".cache", "three")
import numpy as np
from numba import njit, prange
from cell import sg, bet, table, pay
import divide
from divide import draw, sign, K, S, NEV, HAZ, BLOCK, HIGH, T0, LOOK, AWAKE, COLD, REAL, P0
WATCH, THINK, H, TERM = 8, .001, 21, 100
MASK = np.array([1 << a for a in range(S)] + [1 << a | 1 << b for a in range(S) for b in range(a)])
@njit(cache=True)
def life(v, hurt, seed, t):
    """v 0 jobs, 1 earned, 2 one. Returns final treasury, step of death, share of worthwhile work done, watching per step, plain patterns known, combined patterns known, mean traders, explorers, players."""
    np.random.seed(2 * seed); pat = np.zeros((NEV, K), np.int64); eff = np.zeros((NEV, K)); load = np.zeros((NEV, K), np.int64)
    for k in range(K):
        a = 0; e = 0.; n = 1
        for i in range(NEV):
            if i == 0 or np.random.random() < HAZ: a = draw(True); e = np.random.uniform(.7, 1.4) * (1 if np.random.random() < .5 else -1)
            if i % BLOCK == 0: n = HIGH if np.random.random() < .5 else 1
            pat[i, k] = a; eff[i, k] = e; load[i, k] = n
    M = np.random.uniform(.1, .9, (NEV, K, HIGH)); U = np.random.random((NEV, K, HIGH)); X = np.random.randint(0, 1 << S, (NEV, K, HIGH))
    np.random.seed(2 * seed + 1); w = np.zeros((K, H)); P = np.ones((K, H)) * P0; pi = np.zeros((K, H)); by = -np.ones((K, H), np.int64); nc = 1 if v == 2 else 3; job = np.array([0, 1, 2]); slot = np.zeros(3, np.int64); alive = np.ones(3, np.bool_); c = LOOK; V = 1e-4
    val = np.zeros((3, 3)); var = np.ones((3, 3)) * .05; got = np.zeros((3, 3)); T = T0; l0 = math.log(REAL / (1 - REAL)); done = worth = seen = 0.; kn = np.zeros(2); hv = np.zeros(2); mix = np.zeros(3); hs = np.zeros(H, np.int64); u = np.zeros(K); best = np.zeros(K, np.int64)
    for i in range(NEV):
        if hurt and i == NEV // 2: alive[np.random.randint(nc)] = False
        if i % TERM == 0:
            if v == 1:
                for c_ in range(3):
                    if alive[c_] and i: a = job[c_]; b = slot[c_]; g = var[a, b] / (var[a, b] + .02); val[a, b] += g * (got[a, b] / TERM - val[a, b]); var[a, b] *= 1 - g
                var += .0005; cnt = np.zeros(3, np.int64)
                for c_ in np.random.permutation(3):                        # each sees which jobs are already taken
                    if not alive[c_]: continue
                    top = -1e9
                    for a in range(3):
                        z = val[a, cnt[a]] + math.sqrt(var[a, cnt[a]]) * np.random.normal()
                        if z > top: top = z; job[c_] = a
                    slot[c_] = cnt[job[c_]]; cnt[job[c_]] += 1
            got[:] = 0.
        price = LOOK * (COLD if (i // 1000) % 2 else 1.); nxt = np.zeros(K, np.int64); V = min(1e-4, V + 1e-7)
        for k in range(K):
            for h in range(H): P[k, h] = min(P0, P[k, h] + .0004); pi[k, h] = 1 / (1 + math.exp(-max(-30., min(30., l0 + .5 * (w[k, h] ** 2 / P[k, h] - math.log(P0 / P[k, h]))))))
            best[k] = np.argmax(pi[k] * np.abs(w[k])); two = 1 if pat[i, k] & (pat[i, k] - 1) else 0; hv[two] += 1; kn[two] += MASK[best[k]] == pat[i, k] and pi[k, best[k]] > .5
            if pay(t, eff[i, k]) > price: worth += load[i, k]
        left = 0
        for turn in range(2):                                              # trading first, then searching
            for c_ in range(nc):
                if not alive[c_]: continue
                if turn == 0:
                    T -= AWAKE; got[job[c_], slot[c_]] -= AWAKE
                    if v < 2: mix[job[c_]] += 1 / NEV
                if v < 2 and (job[c_] == 0) != (turn == 0): continue
                room = WATCH * (3 if v == 2 and turn == 0 else 1) if v < 2 or turn == 0 else left; j = job[c_]; sl = slot[c_]; guess = max(0., c + math.sqrt(V) * np.random.normal())
                for k in range(K):
                    p_ = pi[k, best[k]] > .5
                    if turn == 0: u[k] = pay(t, w[k, best[k]] + math.sqrt(P[k, best[k]]) * np.random.normal()) - guess - THINK if p_ else -1.
                    else:
                        lo = 0 if v == 2 or j == 1 else S; hi = S if v < 2 and j == 1 else H; z = 0.
                        for h in range(lo, hi): z = max(z, pay(t, w[k, h] + math.sqrt(P[k, h]) * np.random.normal()))
                        u[k] = -1. if p_ else z - guess - THINK * (H if v == 2 else S)
                while room > 0:
                    k = -1; z = 0.
                    for a in range(K):
                        if nxt[a] < load[i, a] and u[a] > z: z = u[a]; k = a
                    if k < 0: break
                    n = nxt[k]; nxt[k] += 1; room -= 1; seen += 1 / NEV; m = M[i, k, n]; lm = math.log(m / (1 - m)); b = best[k]; y = U[i, k, n] < sg(lm + eff[i, k] * sign(X[i, k, n], pat[i, k]))
                    s, up, co, _ = bet(sg(lm + pi[k, b] * w[k, b] * sign(X[i, k, n], MASK[b])), m); r = min(s, max(0., T) / 20) * ((1. if up == y else 0.) / co - 1); T += r; x = price * (1 + .05 * np.random.normal()); g = V / (V + 1e-6); c += g * (x - c); V *= 1 - g
                    if turn == 0: nh = 1; hs[0] = b; done += MASK[b] == pat[i, k] and pay(t, eff[i, k]) > price
                    elif v == 2:
                        nh = H
                        for a in range(H): hs[a] = a
                    elif j == 1:
                        nh = S
                        for a in range(S): hs[a] = a
                    else:
                        nh = S
                        for a in range(S): hs[a] = np.random.randint(S, H)
                    T -= x + THINK * nh; got[j, sl] -= x + THINK * nh
                    if turn == 0 and by[k, b] >= 0: got[j, sl] += r / 2; got[by[k, b] // 3, by[k, b] % 3] += r / 2
                    else: got[j, sl] += r
                    for a in range(nh):
                        h = hs[a]; s = sign(X[i, k, n], MASK[h]); p = sg(lm + w[k, h] * s); q = p * (1 - p); old = pi[k, h]; P[k, h] /= 1 + P[k, h] * q; w[k, h] += P[k, h] * s * ((1. if y else 0.) - p)
                        pi[k, h] = 1 / (1 + math.exp(-max(-30., min(30., l0 + .5 * (w[k, h] ** 2 / P[k, h] - math.log(P0 / P[k, h])))))); by[k, h] = 3 * j + sl if old < .5 <= pi[k, h] else by[k, h]
                left = room
        if T < 1: return 0., i, done / max(worth, 1), seen, kn[0] / max(hv[0], 1), kn[1] / max(hv[1], 1), mix[0], mix[1], mix[2]
        if hurt and v == 2 and not alive[0]: break
    return T, NEV, done / max(worth, 1), seen, kn[0] / max(hv[0], 1), kn[1] / max(hv[1], 1), mix[0], mix[1], mix[2]
@njit(parallel=True, cache=True)
def many(v, hurt, W, s0, t):
    o = np.zeros((W, 9))
    for s in prange(W): o[s] = np.array(life(v, hurt, s0 + s, t))
    return o
@njit(parallel=True, cache=True)
def tiny(W, s0, t):
    o = np.zeros((W, 10)); L = np.zeros((W, 2))
    for s in prange(W): o[s] = np.array(divide.life(0, 0, s0 + s, t, L[s], True))
    return o
if __name__ == "__main__":
    t = table(); hurt = sys.argv[1] == "hurt"; W = 300; R = {nm: many(v, hurt, W, 11000, t) for v, nm in enumerate(("jobs", "earned", "one"))}; R = {k: R[k] for k in R if not (hurt and k == "one")}
    for nm, o in R.items(): print(f"  {nm:7s} ends ${o[:,0].mean():7.0f} | alive {100*(o[:,0]>0).mean():3.0f}% | worthwhile work done {100*o[:,2].mean():3.0f}% | watches {o[:,3].mean():4.1f} a step | knows plain patterns {100*o[:,4].mean():3.0f}%, combined {100*o[:,5].mean():3.0f}% of the time" + (f" | traders {o[:,6].mean():.2f} explorers {o[:,7].mean():.2f} players {o[:,8].mean():.2f}" if nm != "one" else ""))
    if not hurt: o = tiny(W, 11000, t); R["colony"] = o; print(f"  colony  ends ${o[:,0].mean():7.0f} | alive {100*(o[:,0]>0).mean():3.0f}% | worthwhile work done {100*o[:,4].mean():3.0f}% | cells awake {o[:,1].mean():.1f}")
    nm = list(R)
    for a in range(len(nm)):
        for b in range(a): d = R[nm[b]][:, 0] - R[nm[a]][:, 0]; print(f"  {nm[b]} minus {nm[a]}: {d.mean():+.0f} +/- {1.96*d.std()/W**.5:.0f}, richer in {(d.reshape(6, 50).mean(1) > 0).sum()} of 6 batches")
