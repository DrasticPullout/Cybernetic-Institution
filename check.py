"""Is the data honest? Price should predict outcome; big gaps suggest a leak."""
import json,sys,statistics as st
ev=[json.loads(l) for l in open(sys.argv[1])]
def row(nm,g):
    if len(g)<30: return
    ci=lambda z:f"{st.mean(z):+.4f} +/- {1.96*st.stdev(z)/len(z)**.5:.4f}"
    print(f"{nm:28s} n={len(g):5d} yes-minus-price {ci([e['yes']-(e['bid']+e['ask'])/2 for e in g])}  buy YES net {ci([e['yes']-e['ask']-.07*e['ask']*(1-e['ask']) for e in g])}  buy NO net {ci([e['bid']-e['yes']-.07*e['bid']*(1-e['bid']) for e in g])}")
row("all",ev); d=lambda e:(e["settle"]-e["t"])/3600-12
row("settled >1h before schedule",[e for e in ev if d(e)<-1]); row("settled within 1h",[e for e in ev if abs(d(e))<=1]); row("settled >1h after",[e for e in ev if d(e)>1])
for a,b in((0,.2),(.2,.4),(.4,.6),(.6,.8),(.8,1)): row(f"price {a}-{b}",[e for e in ev if a<=(e['bid']+e['ask'])/2<b])
