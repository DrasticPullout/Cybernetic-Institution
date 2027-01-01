"""Was survival reachable? One learner is told the true edge (after a lag of `lag` events in its niche) and pays the same costs."""
import statistics as st
from eco2 import *
def oracle(kind, seed, lag, bite=.05):
    b = YOLK; h = []; lo = b
    for i, e in enumerate(world(kind, 4000, seed)):
        era = i // 1000; home = era % N if kind == "moving" else 0; s = -1 if kind == "reversing" and era % 2 else 1
        b -= BASE
        if e["niche"] != home or b < 1: continue
        b -= ATT + WAGE
        if (i % 1000) // N < lag and (era or True): continue      # still working out what changed: pays, does not bet
        d = logit(mid(e)) - logit(e["mid6"]); q = sig(logit(mid(e)) + s * .8 * d)
        ev_, side, p = max((w - p - FEE * p * (1 - p), s_, p) for s_, p, w in ((1, e["ask"], q), (-1, 1 - e["bid"], 1 - q)))
        n = int(min(b * bite, 50) / p)
        if ev_ > 0 and n: b += n * unit(e, bool(e["yes"]), side); h.append(unit(e, bool(e["yes"]), side))
    return b, st.mean(h) if h else 0
for k in ("stable", "reversing", "moving"):
    for lag in (0, 50, 100, 200):
        R = [oracle(k, s, lag) for s in range(200)]; B = sorted(r[0] for r in R)
        print(f"{k:10s} lag {lag:3d} of 250: median ${B[100]:.0f} from $20, ended above $20: {sum(b>20 for b in B)/2:.0f}%  profit/contract {st.mean(r[1] for r in R):+.3f}")
# how many outcomes to tell the edge from its reverse, using each event's likelihood
import math
r = world("stable", 40000, 1); I = []
for e in r:
    if e["niche"] == 0:
        d = .8 * (logit(mid(e)) - logit(e["mid6"])); a, b = sig(logit(mid(e)) + d), sig(logit(mid(e)) - d)
        I.append(a * math.log(a / b) + (1 - a) * math.log((1 - a) / (1 - b)))
print("outcomes to reach 95% confidence in direction, ideal observer, roughly", round(math.log(19) / st.mean(I)))
