"""Tiny reach. Each cell always has all three inputs, each one narrow:
environment: ONE raw input of 12, fixed for life | substrate: ONE neighbour's trace, plus the treasury | state: its own evidence for and against what it is sensing
A cell's trace is its own input combined with the trace it listens to, so chains can sense what no cell can.
It drops a neighbour when the link stops helping, sooner if the treasury is falling, and stays put while another cell relies on it. No jobs, no controller.
The edge is hidden in the product of `depth` inputs: with depth 2 or 3, each input alone says exactly nothing. It changes every 1500 events.
usage: python3 tiny.py"""
import os, math
os.environ["NUMBA_CACHE_DIR"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache", "tiny")
import numpy as np
from numba import njit, prange
S, NEV, ERA, CAP, E = 12, 6000, 1500, 10., .8
@njit(cache=True)
def sg(z): return 1 / (1 + math.exp(-z))
@njit(cache=True)
def life(C, depth, seed, cut):
    """cut: 0 none, 1 traces, 2 own state (remembers only the last outcome), 3 treasury. Returns growth, share of the possible insight captured, events to find each edge."""
    np.random.seed(seed); eye = np.empty(C, np.int64); ear = -np.ones(C, np.int64); eu = np.zeros(C); ed = np.zeros(C); age = np.zeros(C); x = np.empty(S); tr = np.empty(C); need = np.zeros(C)
    for c in range(C):
        eye[c] = np.random.randint(S)
        if cut != 1 and np.random.random() < .8: ear[c] = np.random.randint(C)
    T = 1000.; last = T; m1 = m2 = 0.; got = best = 0.; run = 0.; found = 0.; ft = 0.; seen = False; pick = np.zeros(S, np.int64); s = 1.
    for i in range(NEV):
        if i % ERA == 0:
            if i and not seen: ft += ERA
            pick = np.random.permutation(S); s = 1. if np.random.random() < .5 else -1.; seen = False; run = 0.
        for k in range(S): x[k] = 1. if np.random.random() < .5 else -1.
        m = np.random.uniform(.2, .8); lm = math.log(m / (1 - m)); z = s if depth else 0.
        for k in range(depth): z *= x[pick[k]]
        pt = sg(lm + E * z); y = np.random.random() < pt; up = sg(lm + E); dn = sg(lm - E); num = 2. * C * m; den = 2. * C
        for c in range(C):                                                  # what each cell emits, following at most two links
            v = x[eye[c]]; j = ear[c]
            if j >= 0:
                v *= x[eye[j]]
                if ear[j] >= 0: v *= x[eye[ear[j]]]
            tr[c] = v; a = math.exp(eu[c]); b = math.exp(ed[c]); pu = up if v > 0 else dn; pd = dn if v > 0 else up; num += a * pu + b * pd; den += a + b
        q = num / den; gain = math.log((q if y else 1 - q) / (m if y else 1 - m)); got += gain; best += math.log((pt if y else 1 - pt) / (m if y else 1 - m)); near = 1. if depth and abs(q - pt) < .05 else 0.; run = .9 * run + .1 * near
        if run > .8 and not seen: seen = True; found += 1; ft += i % ERA
        pa = m + .01; pb = 1 - m + .01; ca = pa + .07 * pa * (1 - pa); cb = pb + .07 * pb * (1 - pb); long = q - ca >= 1 - q - cb; co = ca if long else cb; ev = q - ca if long else 1 - q - cb
        n = math.floor(min(100., T * max(0., min(.2, .35 * ev / (1 - co)))) / co); T += n * ((1. if long == y else 0.) - co) - .0005 * C
        if T < 1: T = 0.; break
        m1 = .99 * m1 + .01 * (T - last); m2 = .99 * m2 + .01 * abs(T - last); last = T; ill = 0. if cut == 3 else max(0., -m1 / max(m2, 1e-9)); gu = math.log((up if y else 1 - up) / (m if y else 1 - m)); gd = math.log((dn if y else 1 - dn) / (m if y else 1 - m)); need *= .95
        for c in range(C):
            a, b = (gu, gd) if tr[c] > 0 else (gd, gu)
            if cut == 2: eu[c] = a; ed[c] = b
            else: eu[c] = min(CAP, eu[c] + a); ed[c] = min(CAP, ed[c] + b)
            age[c] += 1; h = max(eu[c], ed[c])
            if h > 1:                                                       # leaves a mark on the cells it relies on
                j = ear[c]
                if j >= 0:
                    need[j] = 1.
                    if ear[j] >= 0: need[ear[j]] = 1.
        for c in range(C):
            h = max(eu[c], ed[c])
            if h < 1 and need[c] < .5 and (h < -1 or age[c] > 60 or np.random.random() < .02 * ill):
                ear[c] = -1 if cut == 1 or np.random.random() < .2 else np.random.randint(C); eu[c] = ed[c] = age[c] = 0
            elif h < -3: eu[c] = ed[c] = 0
    if not seen: ft += ERA
    return T / 1000., got / best if best > 0 else 0., ft / 4, found / 4
@njit(parallel=True, cache=True)
def many(C, depth, W, cut):
    R = np.zeros((W, 4))
    for w in prange(W): R[w] = np.array(life(C, depth, 5000 + w, cut))
    return R
if __name__ == "__main__":
    W = 400
    def show(nm, C, d, cut):
        R = many(C, d, W, cut); g = (R[:, 0] > 1).mean(); print(f"{nm:22s} cells {C:5d} edge needs {d} inputs | insight captured {100*R[:,1].mean():6.1f}% +/- {196*R[:,1].std()/W**.5:.1f} | edges found {100*R[:,3].mean():5.1f}% | events to find {R[:,2].mean():5.0f} of 1500 | grew {100*g:5.1f}% median x{np.median(R[:,0]):.2f}", flush=True)
    for d in (1, 2, 3):
        for C in (12, 50, 200, 1000): show("all three inputs", C, d, 0)
    for cut, nm in ((1, "no traces"), (2, "no memory of its own"), (3, "no treasury sense")):
        for d in (1, 2, 3): show(nm, 200, d, cut)
    for C in (12, 200, 1000): show("no edge exists", C, 0, 0)
