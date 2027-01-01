# The first real test
Written 2027-01-01, before any recorded outcome was known. Do not edit the rules after scoring starts; add a dated note instead.

**Question.** On live Kalshi markets, does the tiny-reach wiring (`tiny.py`) know anything the market price does not, and does it stay quiet when it doesn't?

**Data.** `snaps.jsonl`: one random market per event, prices recorded before the outcome. A market is scored only once it is a day past due. Nothing chosen after the fact.

**Inputs.** One per cell: price level, change since the previous day, spread, volume, time to close, track record of the same series (settled markets only).

**Measure.** Average log-score gain over the market price, before each outcome is learned.

**Control.** The same run with outcomes redrawn from the market's own price, 200 times. No edge can exist there.

**Rules**
1. *Fooled*: the gain on real outcomes is no better than 95% of control runs. Claim nothing.
2. *Promising*: better than 95% of control runs. Repeat on a new batch, unchanged, before believing it.
3. *Edge*: promising on two separate batches, and still positive after the spread and confirmed fees.

The first batch is too small to show a small edge. It tests the plumbing and whether the cells fool themselves.
Play money only. No order is ever placed by this code.

**First batch fingerprint.** 1111 markets, recorded 2027-01-01 before any was scored. SHA-256 of `snaps.jsonl`:
`5225932ec93aebc61419051bf2f4a4022b25e80e63af59771b8ff353150713df`
The file itself is not published here. The fingerprint shows it was not altered after this commit.
