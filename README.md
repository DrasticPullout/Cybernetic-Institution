# A self-regulating collective
Simple cells, each with narrow access to the same three inputs: environment, substrate (shared treasury and traces) and its own state.
No controller, no assigned jobs, no language models inside. Play money only; nothing here can place an order.

| File | What it is |
|---|---|
| `tiny.py` | Current design: one raw input, one neighbour, own memory |
| `alive.py` | Simulation with hunger, death and chosen attention. Results are in `SPEC.md` |
| `cell.py` | One cell as a small world model that learns from its own prediction error |
| `colony.py` | Many of them: energy from being used, sleep, division, winters |
| `divide.py` | Division as an action that has to earn itself |
| `three.py` | Three capable cells with jobs, against one cell and the tiny colony |
| `real.py` | The same wiring on recorded Kalshi prices: `power`, then `score` |
| `SPEC.md` | What the institution must always do, and what would prove each rule broken |
| `PLAN.md` | Rules for the first real test, fixed in advance |
| `live.py` | `snap` records live Kalshi prices, `settle` scores them a day past due |
| `evo.py` | Evolved response rules, with and without injuries |
| `eco*.py`, `body*.py`, `jobs*.py`, `adapt.py`, `reach.py` | Earlier experiments, kept as a record |
| `check.py` | Looks for leaks in a data file |
| `data.py` | Historical collector. Its data favours YES. Kept as a warning, not for use |

Market data files (`*.jsonl`) are not published. `live.py snap` records your own.

Known assumption: the 0.07 fee coefficient is unconfirmed.
Needs: numpy, numba, scipy (and torch for `adapt.py`).
