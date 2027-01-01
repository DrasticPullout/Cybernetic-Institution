"""One cell as a full triad: it senses, estimates, predicts what follows from its own action, acts, and corrects itself from the error. Simulated world, play money.
World: 3 places. Each has a hidden effect that sometimes changes without warning, so a reading there moves the odds by that much (often zero). Looking costs money, resting costs less.
In winter looking costs five times more; nothing announces it. The cell only learns about a place, or the price of looking, by looking.
Belief (fast): the effect at each place and the cost of each action, each with its own uncertainty, which grows while it is not looking.
Model (slow): how fast the world and the costs change, learned from the same errors by following their exact gradient.
Action: it imagines one world drawn from its beliefs and does what would pay best there. So uncertainty itself makes it curious. No exploration rule is written.
usage: python3 cell.py
Decided before the first run. The cell passes if, on 400 paired worlds (95% interval of the paired difference above zero):
 1. it earns more than the old cell (two fixed guesses, wiped on failure) at all three speeds of world
 2. learning the cost of its own actions beats assuming it, when there are winters
 3. the speed of change it learns is ordered like the true speeds, starting from the same guess"""
import math, os
D = os.path.dirname(os.path.abspath(__file__)); os.environ["NUMBA_CACHE_DIR"] = os.path.join(D, ".cache", "cell")
import numpy as np
from numba import njit, prange
K, NEV, LOOK, REST, COLD, FEE, SEASON = 3, 6000, .012, .001, 5., .07, 1000
NAMES = ["full", "old cell: two fixed guesses", "no self: assumes what looking costs", "no slow learning", "no curiosity: trusts its best guess", "acts at random", "knows everything (ceiling)"]
@njit(cache=True)
def sg(z): return 1 / (1 + math.exp(-z))
@njit(cache=True)
def bet(p, m):
    """What to stake and its expected profit, if p is right. This is arithmetic the cell is given."""
    pa = m + .01; pb = 1 - m + .01; ca = pa + FEE * pa * (1 - pa); cb = pb + FEE * pb * (1 - pb); up = p - ca >= 1 - p - cb; co = ca if up else cb; e = (p if up else 1 - p) - co
    if e <= 0: return 0., up, co, 0.
    s = .5 * e / (1 - co); return s, up, co, s * e / co
@njit(cache=True)
def table():
    t = np.zeros(61)
    for a in range(61):
        for j in range(400): m = .1 + .8 * (j + .5) / 400; t[a] += (bet(sg(math.log(m / (1 - m)) + a * .05), m)[3] + bet(sg(math.log(m / (1 - m)) - a * .05), m)[3]) / 800
    return t
@njit(cache=True)
def pay(t, w): z = min(abs(w) / .05, 59.999); i = int(z); return t[i] + (z - i) * (t[i + 1] - t[i])
@njit(cache=True)
def life(v, haz, winter, edge, seed, t, lag):
    """Returns income, insight captured, possible insight where it looked, learned speed, share resting, share looking at the best place, error in predicting its own costs. lag collects looking before and after winter starts."""
    np.random.seed(2 * seed); W = np.zeros((NEV, K)); M = np.random.uniform(.1, .9, NEV); X = np.where(np.random.random(NEV) < .5, 1., -1.); U = np.random.random(NEV); Z = np.random.normal(0, .002, NEV)
    for k in range(K):
        w = 0.
        for i in range(NEV):
            if i == 0 or np.random.random() < haz: w = 0. if (not edge or np.random.random() < .5) else np.random.uniform(.5, 1.5) * (1 if np.random.random() < .5 else -1)
            W[i, k] = w
    np.random.seed(2 * seed + 1); w = np.zeros(K); P = np.ones(K) * .5; dw = np.zeros(K); dP = np.zeros(K); th = math.log(.005); c = np.array([LOOK, REST]); V = np.ones(2) * 1e-4; dc = np.zeros(2); dV = np.zeros(2); tc = math.log(1e-7); inc = got = best = rest = right = err = 0.; eu = np.zeros(K); ed = np.zeros(K)
    for i in range(NEV):
        cold = winter and (i // SEASON) % 2 == 1; look = LOOK * (COLD if cold else 1.); q = math.exp(th); qc = math.exp(tc); b = -1; top = -1e9; ob = -1; ot = -REST
        for k in range(K):
            u = pay(t, W[i, k]) - look
            if u > ot: ot = u; ob = k
        for k in range(K): P[k] = min(.5, P[k] + q); dP[k] = dP[k] + q if P[k] < .5 else 0.      # time passes everywhere, seen or not
        for a in range(2): V[a] = min(4e-3, V[a] + qc); dV[a] = dV[a] + qc if V[a] < 4e-3 else 0.
        cl = c[0]; cr = c[1]
        if v != 4 and v != 2: cl += math.sqrt(V[0]) * np.random.normal(); cr += math.sqrt(V[1]) * np.random.normal()
        if v == 2: cl = LOOK; cr = REST
        for k in range(K):
            if v == 1: a = math.exp(eu[k]); d = math.exp(ed[k]); g = a / (a + d + 2); h = d / (a + d + 2); r = np.random.random(); s = .8 if r < g else -.8 if r < g + h else 0.
            else: s = w[k] + (0. if v == 4 else math.sqrt(P[k]) * np.random.normal())
            u = pay(t, s) - max(0., cl)
            if u > top: top = u; b = k
        if -max(0., cr) > top: b = -1
        if v == 5: b = np.random.randint(-1, K)
        if v == 6: b = ob
        right += b == ob; cost = (REST if b < 0 else look) + Z[i]; a = 1 if b < 0 else 0
        if winter and i >= SEASON: lag[v, i % (2 * SEASON)] += b >= 0
        # the substrate half: what did that action do to us?
        e = cost - c[a]; err += abs(e); S = V[a] + 4e-6; G = V[a] / S; dG = dV[a] * 4e-6 / S ** 2; tc = max(-20., min(-6., tc + .02 * max(-3., min(3., e * dc[a] / S + .5 * (e * e / S - 1) * dV[a] / S)))); dc[a] = dc[a] * (1 - G) + dG * e; c[a] += G * e; V[a] *= 1 - G; dV[a] = dV[a] * (4e-6 / S) ** 2
        inc -= cost
        if b < 0: rest += 1; continue
        m = M[i]; x = X[i]; lm = math.log(m / (1 - m)); pt = sg(lm + W[i, b] * x); y = U[i] < pt
        if v == 1: a = math.exp(eu[b]); d = math.exp(ed[b]); p = (a * sg(lm + .8 * x) + d * sg(lm - .8 * x) + 2 * m) / (a + d + 2)
        elif v == 6: p = pt
        else: p = sg(lm + w[b] * x / math.sqrt(1 + .39 * P[b]))
        s, up, co, _ = bet(p, m); inc += s * ((1. if up == y else 0.) / co - 1); got += math.log((p if y else 1 - p) / (m if y else 1 - m)); best += math.log((pt if y else 1 - pt) / (m if y else 1 - m))
        if v == 1:                                                         # the old way: score two fixed guesses, wipe when both fail
            f = sg(lm + .8 * x); g = sg(lm - .8 * x); eu[b] = min(5., eu[b] + math.log((f if y else 1 - f) / (m if y else 1 - m))); ed[b] = min(5., ed[b] + math.log((g if y else 1 - g) / (m if y else 1 - m)))
            if max(eu[b], ed[b]) < -1: eu[b] = ed[b] = 0
        else:                                                              # the environment half: one error, two speeds of learning
            p = sg(lm + w[b] * x); e = (1. if y else 0.) - p; h = p * (1 - p); S = 1 + P[b] * h
            if v != 3: th = max(-12., min(-1., th + .05 * max(-3., min(3., e * x * dw[b]))))
            dw[b] = dw[b] * (1 - P[b] * h / S) + dP[b] / S ** 2 * x * e; w[b] += P[b] / S * x * e; P[b] /= S; dP[b] /= S ** 2
    return inc, got, best, math.exp(th), rest / NEV, right / NEV, err / NEV
@njit(parallel=True, cache=True)
def many(v, haz, winter, edge, W, s0, t):
    o = np.zeros((W, 7)); L = np.zeros((W, 7, 2 * SEASON))
    for s in prange(W): o[s] = np.array(life(v, haz, winter, edge, s0 + s, t, L[s]))
    return o, L[:, v].sum(0)
if __name__ == "__main__":
    t = table(); W = 400; ci = lambda d: f"{d.mean():+6.2f} +/- {1.96*d.std()/len(d)**.5:.2f}"
    for nm, haz, win, edge in (("slow world", .0005, 0, 1), ("medium world", .003, 0, 1), ("fast world", .02, 0, 1), ("medium world with winters", .003, 1, 1), ("nothing to find", .003, 1, 0)):
        print(f"\n{nm}: play money earned over {NEV} steps"); R = [many(v, haz, win, edge, W, 1000, t) for v in range(7)]
        for v, (o, L) in enumerate(R):
            a = (NEV - SEASON) / (2 * SEASON); x = f" | looking before/after winter starts {100*L[900:1000].mean()/W/3:.0f}%/{100*L[1100:1200].mean()/W/3:.0f}%" if win else ""
            print(f"  {NAMES[v]:38s} {o[:,0].mean():7.2f} | full is better by {ci(R[0][0][:,0]-o[:,0]) if v else '   -':18s} | insight used {100*o[:,1].sum()/max(o[:,2].sum(),1e-9) if edge else 0:4.0f}% | best action {100*o[:,5].mean():3.0f}% | resting {100*o[:,4].mean():3.0f}% | learned speed {np.exp(np.log(o[:,3]).mean()):.4f}{x}")
