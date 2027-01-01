"""Honest data: record quotes now, outcomes later. The choice of market cannot depend on a result nobody knows yet.
python3 live.py snap [seconds]   record one random market per event closing within 72h
python3 live.py settle           fill in results, write live_events.jsonl for eco.py
python3 live.py status"""
import json, os, random, sys, time
from data import get, ts
D = os.path.dirname(os.path.abspath(__file__)); SN, EV = os.path.join(D, "snaps.jsonl"), os.path.join(D, "live_events.jsonl")
rd = lambda p: [json.loads(l) for l in open(p)] if os.path.exists(p) else []
num = lambda m, k: float(m.get(k) or 0)
def snap(budget):
    t0, now, seen, cur, pages, pool = time.time(), int(time.time()), {s["event"] for s in rd(SN)}, "", 0, {}
    while time.time() - t0 < budget:
        q = dict(limit=1000, status="open", mve_filter="exclude", min_close_ts=now + 3600, max_close_ts=now + 72 * 3600)
        if cur: q["cursor"] = cur
        d = get("markets", **q); pages += 1; at = int(time.time())
        for m in d["markets"]:
            b, a = num(m, "yes_bid_dollars"), num(m, "yes_ask_dollars")
            if m["event_ticker"] in seen or num(m, "volume_fp") <= 0 or not (0 < b < a < 1) or a - b > .10: continue
            pb, pa = num(m, "previous_yes_bid_dollars"), num(m, "previous_yes_ask_dollars")
            pool.setdefault(m["event_ticker"], []).append(dict(t=at, event=m["event_ticker"], ticker=m["ticker"], series=m["event_ticker"].split("-")[0], bid=b, ask=a,
                mid6=(pb + pa) / 2 if 0 < pb < pa < 1 else (a + b) / 2, vol=num(m, "volume_24h_fp"), due=ts(m["close_time"])))   # mid6 here is the previous-day quote
        cur = d.get("cursor")
        if not cur: break
    with open(SN, "a") as f:
        for v in pool.values(): f.write(json.dumps(random.choice(v)) + "\n")
    print("recorded", len(pool), "pages", pages, "full sweep", not cur)
def settle():
    done = {e["ticker"] for e in rd(EV)}; todo = [s for s in rd(SN) if s["ticker"] not in done and s["due"] < time.time() - 86400]; n = 0   # wait a day past due, so early winners are not scored first
    for i in range(0, len(todo), 50):
        by = {m["ticker"]: m for m in get("markets", limit=1000, tickers=",".join(s["ticker"] for s in todo[i:i + 50]))["markets"]}
        with open(EV, "a") as f:
            for s in todo[i:i + 50]:
                m = by.get(s["ticker"])
                if m and m.get("result") in ("yes", "no") and m.get("settlement_ts"):
                    f.write(json.dumps({**s, "settle": ts(m["settlement_ts"]), "yes": int(m["result"] == "yes")}) + "\n"); n += 1
    print("settled", n, "due but unresolved", len(todo) - n)
if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else "status"
    if c == "snap": snap(float(sys.argv[2]) if len(sys.argv) > 2 else 60)
    elif c == "settle": settle()
    print("snapshots", len(rd(SN)), "settled", len(rd(EV)))
