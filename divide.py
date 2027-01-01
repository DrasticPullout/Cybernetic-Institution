"""Division as an action that has to earn itself. Simulated world, play money.
World: 6 kinds of market, each with one hidden pattern that sometimes changes. The number of markets offered per step is the workload. A cell can watch 2 per step. Winters make watching dearer.
A market already watched is left alone, so a cell is fed only for work that would otherwise have gone undone.
Dividing is an action. Before it, a cell predicts what a daughter would add from four things it can sense: nothing (a constant), work it sees going undone, how good it is, how rich the treasury is.
150 steps later the daughter's real contribution (only work nobody else could have done, minus all its costs) corrects that prediction. Results are left as traces every cell reads.
No rule says when to divide. The daughter is a plain copy. Idle cells are woken before new ones are made.
usage: python3 divide.py WORLD      WORLD varying | scarce | plenty
Decided before the first run. Six batches of 50 paired worlds. Division by selection passes if:
 1. varying work: it ends richer than never dividing AND than dividing when rich, in at least 5 of 6 batches each
 2. scarce work: it keeps at most 1 more cell awake, on average, than never dividing
 3. varying work: it learns on its own that undone work, being good, and being rich each favour dividing (each weight above zero in at least 80% of worlds)"""
import math, os, sys
D = os.path.dirname(os.path.abspath(__file__)); os.environ["NUMBA_CACHE_DIR"] = os.path.join(D, ".cache", "divide")
import numpy as np
from numba import njit, prange
from cell import sg, bet, table, pay
K, S, MAX, NEV, HAZ, CAPACITY, BLOCK, HIGH = 6, 6, 120, 6000, .0005, 2, 750, 10
T0, LOOK, AWAKE, COLD, BIRTH, SEED, SHARE, REAL, P0, TRIAL, NF = 50., .01, .01, 2.5, .5, .0003, .5, .05, .5, 150, 4
NAMES = ["by selection", "written rule: fed, good, overloaded", "when rich (the old rule)", "never"]; WHY = ["constant", "undone work", "being good", "being rich"]
@njit(cache=True)
def draw(combo):
    a = np.random.randint(S); m = 1 << a
    if combo and np.random.random() < .5: m |= 1 << ((a + np.random.randint(1, S)) % S)
    return m
@njit(cache=True)
def sign(x, m):
    s = 1.
    while m:
        if not x & m & -m: s = -s
        m &= m - 1
    return s
@njit(cache=True)
def life(v, world, seed, t, tell, combo=False):
    """Returns final treasury, mean awake, awake when busy, awake when quiet, work done of work worth doing, divisions, learned weights. tell collects divisions by how much work was undone. combo: half the patterns are the product of two readings (used by three.py)."""
    np.random.seed(2 * seed); think = .001 if combo else 0.; pat = np.zeros((NEV, K), np.int64); eff = np.zeros((NEV, K)); load = np.zeros((NEV, K), np.int64)
    for k in range(K):
        a = 0; e = 0.; n = 1
        for i in range(NEV):
            if i == 0 or np.random.random() < HAZ: a = draw(combo); e = np.random.uniform(.7, 1.4) * (1 if np.random.random() < .5 else -1)
            if i % BLOCK == 0: n = 1 if world == 1 else HIGH if world == 2 else (HIGH if np.random.random() < .5 else 1)
            pat[i, k] = a; eff[i, k] = e; load[i, k] = n
    M = np.random.uniform(.1, .9, (NEV, K, HIGH)); U = np.random.random((NEV, K, HIGH)); X = np.random.randint(0, 1 << S, (NEV, K, HIGH))
    np.random.seed(2 * seed + 1); st = np.zeros(MAX, np.int64); kd = np.zeros(MAX, np.int64); ey = np.zeros(MAX, np.int64); w = np.zeros(MAX); P = np.ones(MAX) * P0; c = np.ones(MAX) * LOOK; V = np.ones(MAX) * 1e-5; en = np.zeros(MAX); use = np.zeros(MAX); pi = np.zeros(MAX); did = np.zeros(MAX, np.int64); take = np.zeros((MAX, CAPACITY), np.int64)
    born = -np.ones(MAX, np.int64); net = np.zeros(MAX); F = np.zeros((MAX, NF)); undone = np.zeros(K); B = np.zeros(NF); Q = np.eye(NF) * .5; f = np.zeros(NF); free = np.zeros(K); order = np.arange(MAX)
    T = T0; income = 0.; l0 = math.log(REAL / (1 - REAL)); awake = busy = quiet = nb = nq = done = worth = div = 0.
    for i in range(NEV):
        price = LOOK * (COLD if (i // 1000) % 2 else 1.); na = 0; free[:] = 0.; nxt = np.zeros(K, np.int64); wk = np.zeros(K)
        for j in range(MAX):
            did[j] = 0
            if st[j]: P[j] = min(P0, P[j] + .0004); V[j] = min(1e-4, V[j] + 1e-7)
            if st[j] == 1: na += 1; en[j] -= AWAKE; net[j] -= AWAKE; pi[j] = 1 / (1 + math.exp(-max(-30., min(30., l0 + .5 * (w[j] ** 2 / P[j] - math.log(P0 / P[j]))))))
        awake += na / NEV; ld = load[i].sum()
        if ld > K * HIGH / 2: busy += na; nb += 1
        else: quiet += na; nq += 1
        for z in range(MAX - 1, 0, -1): a = np.random.randint(z + 1); order[z], order[a] = order[a], order[z]
        for turn in range(2):                                              # cells that have proved themselves go first
            for z in range(MAX):
                j = order[z]
                if st[j] != 1 or (pi[j] > .5) != (turn == 0): continue
                k = kd[j]
                if pay(t, w[j] + math.sqrt(P[j]) * np.random.normal()) > max(0., c[j] + math.sqrt(V[j]) * np.random.normal()):
                    while did[j] < CAPACITY and nxt[k] < load[i, k]: take[j, did[j]] = nxt[k]; nxt[k] += 1; did[j] += 1
                    if turn == 0: free[k] += CAPACITY - did[j]; wk[k] += 1
        for k in range(K):
            undone[k] = .95 * undone[k] + .05 * (load[i, k] - nxt[k])
            if pay(t, eff[i, k]) > price: worth += load[i, k]
        made = 0.
        for j in range(MAX):
            if st[j] != 1: continue
            k = kd[j]; g = 0.; r = 0.
            for a in range(did[j]):
                n = take[j, a]; m = M[i, k, n]; lm = math.log(m / (1 - m)); y = U[i, k, n] < sg(lm + eff[i, k] * sign(X[i, k, n], pat[i, k])); s = sign(X[i, k, n], ey[j]); p = sg(lm + pi[j] * w[j] * s); x, up, co, _ = bet(p, m); x = min(x, max(0., T) / 20); x *= (1. if up == y else 0.) / co - 1; r += x; T += x; g += math.log((p if y else 1 - p) / (m if y else 1 - m)); done += ey[j] == pat[i, k] and pi[j] > .5 and pay(t, eff[i, k]) > price
                p = sg(lm + w[j] * s); h = p * (1 - p); P[j] /= 1 + P[j] * h; w[j] += P[j] * s * ((1. if y else 0.) - p); x = price * (1 + .05 * np.random.normal()); h = V[j] / (V[j] + 1e-6); c[j] += h * (x - c[j]); V[j] *= 1 - h; en[j] -= x + think; net[j] -= x + think
            made += r; only = 1.
            if did[j]:                                                     # the part of its work no proven cell had room for
                spare = free[k] - (CAPACITY - did[j] if pi[j] > .5 else 0); only = max(0., did[j] - spare) / did[j]
            use[j] = .98 * use[j] + .02 * g * only; net[j] += r * only
        income = .99 * income + .01 * made; tot = 0.
        for j in range(MAX):
            if st[j] == 1 and use[j] > 0 and en[j] < 3: tot += use[j]
        if tot > 0 and income > 0:
            for j in range(MAX):
                if st[j] == 1 and use[j] > 0 and en[j] < 3: x = min(3 - en[j], SHARE * income * use[j] / tot); en[j] += x; T -= x
        for j in range(MAX):                                               # reality answers each division
            if born[j] >= 0 and (i - born[j] >= TRIAL or en[j] <= 0 and st[j] == 1):
                x = F[j]; h = Q @ x; s = 1. + x @ h; e = net[j] - x @ B; B += h / s * e; Q -= np.outer(h, h) / s; born[j] = -1
            if st[j] == 1 and en[j] <= 0: st[j] = 2; en[j] = use[j] = 0.
        if np.random.random() < SEED * max(0., T) / BIRTH:                 # a little scouting: idle cells first
            j = -1; top = -1.
            for z in range(MAX):
                if st[z] == 2: s = abs(w[z] + math.sqrt(P[z]) * np.random.normal()); j, top = (z, s) if s > top else (j, top)
            if j < 0 or np.random.random() < .5:
                for z in range(MAX):
                    if st[z] == 0: j = z; break
                if j >= 0 and (st[j] == 0 or abs(w[j]) < .3): kd[j] = np.random.randint(K); ey[j] = draw(combo); w[j] = 0.; P[j] = P0; c[j] = LOOK; V[j] = 1e-4
            if j >= 0: st[j] = 1; en[j] = BIRTH; use[j] = net[j] = 0.; born[j] = -1; T -= BIRTH
        j = np.random.randint(MAX)                                         # one cell a step may choose to divide
        if v < 3 and st[j] == 1 and en[j] > BIRTH:
            f[0] = 1.; f[1] = undone[kd[j]] / CAPACITY; f[2] = pi[j] * pay(t, w[j]) / .1; f[3] = max(-2., min(2., math.log(max(T, 1.) / T0)))
            if v == 0: go = f @ (B + np.linalg.cholesky(Q) @ np.random.normal(0., 1., NF)) > 0.
            elif v == 1: go = en[j] > 2 * BIRTH and pi[j] > .5 and f[1] >= 1
            else: go = en[j] > 2
            if go:
                d = -1
                for z in range(MAX):
                    if st[z] == 0 or (st[z] == 2 and d < 0 and abs(w[z]) < .3): d = z
                    if st[z] == 0: break
                if d >= 0: st[d] = 1; kd[d] = kd[j]; ey[d] = ey[j]; w[d] = w[j]; P[d] = P[j]; c[d] = c[j]; V[d] = V[j]; use[d] = net[d] = 0.; en[d] = BIRTH; en[j] -= BIRTH; born[d] = i; F[d] = f; div += 1; tell[0 if f[1] < .5 else 1] += 1
        if T < 1: T = 0.; break
    return T, awake, busy / max(nb, 1), quiet / max(nq, 1), done / max(worth, 1), div, B[0], B[1], B[2], B[3]
@njit(parallel=True, cache=True)
def many(v, world, W, s0, t):
    o = np.zeros((W, 10)); L = np.zeros((W, 2))
    for s in prange(W): o[s] = np.array(life(v, world, s0 + s, t, L[s]))
    return o, L
if __name__ == "__main__":
    t = table(); nm = sys.argv[1]; world = ["varying", "scarce", "plenty"].index(nm); W = 300; R = [many(v, world, W, 9000, t) for v in range(4)]; print(f"{nm} work: started with ${T0:.0f}")
    for v, (o, L) in enumerate(R):
        d = R[0][0][:, 0] - o[:, 0]; print(f"  {NAMES[v]:36s} ends ${o[:,0].mean():7.1f} | alive {100*(o[:,0]>0).mean():3.0f}% | work done {100*o[:,4].mean():3.0f}% | awake {o[:,1].mean():5.1f} (busy {o[:,2].mean():5.1f}, quiet {o[:,3].mean():5.1f}) | divisions {o[:,5].mean():5.0f}, with work undone {100*L[:,1].sum()/max(L.sum(),1):3.0f}%" + (f" | selection better by {d.mean():+7.1f} +/- {1.96*d.std()/W**.5:.1f}, batches {(d.reshape(6, 50).mean(1) > 0).sum()}/6" if v else ""), flush=True)
    o = R[0][0]; print("  what selection learned favours dividing: " + " | ".join(f"{WHY[a]} {o[:,6+a].mean():+.2f}, above zero in {100*(o[:,6+a]>0).mean():.0f}%" for a in range(NF)))
