"""The tiny-reach collective on recorded Kalshi prices. Rules are in PLAN.md. Play money only.
Every cell has all three inputs, each narrow: one market reading, one neighbour's trace plus the treasury, and its own evidence.
Markets are predicted a day at a time, by due date, using only outcomes from earlier days. So nothing settled on the same day can leak in.
usage: python3 real.py power   can this batch detect anything? real prices, invented outcomes
       python3 real.py score   the real test, on live_events.jsonl"""
import json, math, os, sys
D = os.path.dirname(os.path.abspath(__file__)); os.environ["NUMBA_CACHE_DIR"] = os.path.join(D, ".cache", "real")
import numpy as np
from numba import njit, prange
C, CAP, NIN = 600, 10., 6; NAMES = ["price level", "daily change", "spread", "volume", "time to close", "series record"]
@njit(cache=True)
def sg(z): return 1 / (1 + math.exp(-z))
@njit(cache=True)
def life(X, bid, ask, day, ser, y, seed):
    """Returns log-score gain over the price for each market, and final play money per $1."""
    np.random.seed(seed); n = len(y); gain = np.zeros(n); eye = np.random.randint(0, NIN, C); ear = np.random.randint(0, C, C); size = np.empty(C); eu = np.zeros(C); ed = np.zeros(C); age = np.zeros(C); need = np.zeros(C); tr = np.zeros((n, C), np.int8); rec = np.zeros(ser.max() + 1); T = 1000.; m1 = m2 = 0.; pnl = np.zeros(n)
    for c in range(C):
        size[c] = math.exp(np.random.uniform(math.log(.1), math.log(.8)))
        if np.random.random() < .3: ear[c] = -1
    x = np.empty(NIN); i0 = 0
    while i0 < n:
        i1 = i0
        while i1 < n and day[i1] == day[i0]: i1 += 1
        T0 = T
        for i in range(i0, i1):                                                       # predict the whole day first
            m = (bid[i] + ask[i]) / 2; lm = math.log(m / (1 - m)); num = 2. * C * m; den = 2. * C; x[:5] = X[i]; x[5] = 1. if rec[ser[i]] > 0 else -1. if rec[ser[i]] < 0 else (1. if np.random.random() < .5 else -1.)
            for c in range(C):
                v = x[eye[c]]; j = ear[c]
                if j >= 0:
                    v *= x[eye[j]]
                    if ear[j] >= 0: v *= x[eye[ear[j]]]
                tr[i, c] = 1 if v > 0 else -1; a = math.exp(eu[c]); b = math.exp(ed[c]); num += a * sg(lm + v * size[c]) + b * sg(lm - v * size[c]); den += a + b
            q = num / den; gain[i] = math.log((q if y[i] else 1 - q) / (m if y[i] else 1 - m)); pa = ask[i]; pb = 1 - bid[i]; ca = pa + .07 * pa * (1 - pa); cb = pb + .07 * pb * (1 - pb); up = q - ca >= 1 - q - cb; co = ca if up else cb; e = q - ca if up else 1 - q - cb
            k = math.floor(T0 * max(0., min(.01, .25 * e / (1 - co))) / co); pnl[i] = k * ((1. if up == y[i] else 0.) - co); T += pnl[i]
        for i in range(i0, i1):                                                       # then learn from it
            m = (bid[i] + ask[i]) / 2; lm = math.log(m / (1 - m)); rec[ser[i]] += y[i] - m; m1 = .99 * m1 + .01 * (pnl[i] - .05); m2 = .99 * m2 + .01 * abs(pnl[i] - .05); ill = max(0., -m1 / max(m2, 1e-9)); need *= .95
            for c in range(C):
                p = sg(lm + tr[i, c] * size[c]); r = sg(lm - tr[i, c] * size[c]); eu[c] = min(CAP, eu[c] + math.log((p if y[i] else 1 - p) / (m if y[i] else 1 - m))); ed[c] = min(CAP, ed[c] + math.log((r if y[i] else 1 - r) / (m if y[i] else 1 - m))); age[c] += 1
                if max(eu[c], ed[c]) > 1 and ear[c] >= 0:
                    need[ear[c]] = 1.
                    if ear[ear[c]] >= 0: need[ear[ear[c]]] = 1.
            for c in range(C):                                                        # a new link starts from the day's start with no evidence: it never re-reads the past
                h = max(eu[c], ed[c])
                if h < 1 and need[c] < .5 and (h < -1 or age[c] > 200 or np.random.random() < .005 * ill):
                    ear[c] = -1 if np.random.random() < .3 else np.random.randint(C); eu[c] = ed[c] = age[c] = 0
                    for o in range(i + 1, i1):
                        v = X[o][eye[c]] if eye[c] < 5 else 1.; j = ear[c]
                        if j >= 0: v *= tr[o, j]
                        tr[o, c] = 1 if v > 0 else -1
        i0 = i1
    return gain, T / 1000.
@njit(parallel=True, cache=True)
def many(X, bid, ask, day, ser, Y, seeds):
    W = len(Y); out = np.zeros((W, 2)); first = day == day[0]
    for w in prange(W):
        for s in range(seeds): g, t = life(X, bid, ask, day, ser, Y[w], 1000 * s + 7); out[w, 0] += g[~first].mean() * 1000 / seeds; out[w, 1] += t / seeds
    return out
def load(path):
    r = sorted((json.loads(l) for l in open(os.path.join(D, path))), key=lambda r: (r["due"], r["ticker"])); bid, ask = (np.array([e[k] for e in r], float) for k in ("bid", "ask")); mid = (bid + ask) / 2
    raw = np.stack([mid, mid - np.array([e["mid6"] for e in r]), ask - bid, np.array([e["vol"] for e in r], float), np.array([e["due"] - e["t"] for e in r], float)], 1); tie = np.random.default_rng(0).random(raw.shape) < .5
    X = np.where(raw > np.median(raw, 0), 1., np.where(raw < np.median(raw, 0), -1., np.where(tie, 1., -1.))); X[:, 0] = np.where(mid > .5, 1., -1.); nm = {s: i for i, s in enumerate(sorted({e["series"] for e in r}))}
    return r, X, bid, ask, np.array([e["due"] // 86400 for e in r]), np.array([nm[e["series"]] for e in r])
def draws(mid, shift, W, seed): return np.random.default_rng(seed).random((W, len(mid))) < 1 / (1 + np.exp(-(np.log(mid / (1 - mid)) + shift)))
if __name__ == "__main__":
    if sys.argv[1] == "power":
        r, X, bid, ask, day, ser = load("snaps.jsonl"); mid = (bid + ask) / 2; W = 200; args = (X, bid, ask, day, ser)
        null = many(*args, draws(mid, 0, 400, 1), 3); bar = np.quantile(null[:, 0], .95); print("markets", len(r), "by day", np.unique(day, return_counts=True)[1], "| control: mean gain %.2f, 95%% bar %.2f, play money x%.3f" % (null[:, 0].mean(), bar, null[:, 1].mean()))
        for nm, f in (("no edge (false alarms)", 0 * mid), ("one reading", X[:, 1]), ("two readings combined", X[:, 1] * X[:, 3]), ("three combined", X[:, 1] * X[:, 3] * X[:, 2])):
            for e in ((0,) if nm.startswith("no") else (.2, .4, .8)):
                R = many(*args, draws(mid, e * f, W, 50 + int(10 * e)), 3); pts = np.abs(1 / (1 + np.exp(-(np.log(mid / (1 - mid)) + e))) - mid).mean() * 100; print(f"{nm:24s} true edge {pts:4.1f} points: flagged {100*(R[:,0]>bar).mean():5.1f}% of the time | gain {R[:,0].mean():+6.2f} | play money x{R[:,1].mean():.3f}", flush=True)
    else:
        r, X, bid, ask, day, ser = load("live_events.jsonl"); mid = (bid + ask) / 2; y = np.array([bool(e["yes"]) for e in r]); real = many(X, bid, ask, day, ser, y[None], 10)[0]; null = many(X, bid, ask, day, ser, draws(mid, 0, 200, 1), 10); p = (null[:, 0] >= real[0]).mean()
        print(f"markets {len(r)} | gain {real[0]:+.2f} thousandths per market | beats {100*(1-p):.1f}% of 200 control runs | play money x{real[1]:.3f}"); print("PROMISING: repeat on a new batch, unchanged" if p < .05 else "FOOLED or nothing there: claim nothing")
