"""BIASED, plumbing only: picks markets that already settled, which favors YES. Use live.py to look for edge.
Collect settled Kalshi markets with the bid/ask quoted before the outcome. Public data, no account.
usage: python3 data.py [seconds]   (resumable; appends to events.jsonl)"""
import json, os, random, sys, time, urllib.error, urllib.parse, urllib.request
from datetime import datetime
B = "https://api.elections.kalshi.com/trade-api/v2/"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "events.jsonl")
LEAD = 12 * 3600          # decide 12h before the scheduled end
ts = lambda s: int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())

def get(path, **q):
    for i in range(6):
        try:
            r = json.load(urllib.request.urlopen(B + path + "?" + urllib.parse.urlencode(q), timeout=30))
            time.sleep(1.0); return r
        except urllib.error.HTTPError as e:
            if e.code != 429: raise
            time.sleep(4 * (i + 1))
    raise RuntimeError("rate limited")

def quote(c):
    try: return float(c["yes_bid"]["close_dollars"]), float(c["yes_ask"]["close_dollars"])
    except (KeyError, TypeError, ValueError): return None

def main(budget):
    t0, now = time.time(), int(time.time())
    seen = set()
    if os.path.exists(OUT): seen = {json.loads(l)["event"] for l in open(OUT)}
    n = 0
    while time.time() - t0 < budget:
        a = now - random.randint(1, 30 * 24) * 3600
        ms = get("markets", limit=1000, status="settled", min_settled_ts=a, max_settled_ts=a + 3600, mve_filter="exclude")["markets"]
        random.shuffle(ms); pick = {}
        for m in ms:          # one market per event, so outcomes are closer to independent
            if m.get("result") in ("yes", "no") and m.get("expected_expiration_time"):   # never filter on final volume: it leaks the outcome
                t = ts(m["expected_expiration_time"]) - LEAD
                if m["event_ticker"] not in seen and ts(m["open_time"]) < t - 3600 and t < ts(m["close_time"]):
                    pick.setdefault(m["event_ticker"], [])
                    if len(pick[m["event_ticker"]]) < 5: pick[m["event_ticker"]].append((t, m))
        items = sorted((x for v in pick.values() for x in v), key=lambda x: x[0])
        for i in range(0, len(items), 50):
            ch = items[i:i + 50]
            cs = get("markets/candlesticks", market_tickers=",".join(m["ticker"] for _, m in ch),
                     start_ts=ch[0][0] - 86400, end_ts=ch[-1][0], period_interval=60)["markets"]
            by = {c.get("market_ticker"): c["candlesticks"] for c in cs}
            with open(OUT, "a") as f:
                for t, m in ch:
                    if m["event_ticker"] in seen: continue
                    past = [c for c in by.get(m["ticker"], []) if c["end_period_ts"] <= t and quote(c)]   # nothing after t
                    if not past: continue
                    bid, ask = quote(past[-1])
                    if not (0 < bid < ask < 1) or ask - bid > .10: continue
                    old = [c for c in past if c["end_period_ts"] <= t - 6 * 3600] or past[:1]
                    b0, a0 = quote(old[-1])
                    vol = sum(float(c.get("volume_fp") or 0) for c in past)
                    if vol <= 0: continue          # traded before the decision, which was knowable
                    f.write(json.dumps(dict(t=t, settle=ts(m["settlement_ts"]), event=m["event_ticker"], ticker=m["ticker"],
                        series=m["event_ticker"].split("-")[0], bid=bid, ask=ask, mid6=(b0 + a0) / 2, vol=vol, yes=int(m["result"] == "yes"),
                        close=ts(m["close_time"]), early=bool(m.get("can_close_early")))) + "\n")
                    seen.add(m["event_ticker"]); n += 1
    print("new", n, "total", len(seen))
if __name__ == "__main__": main(float(sys.argv[1]) if len(sys.argv) > 1 else 60)
