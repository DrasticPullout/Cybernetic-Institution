# Specification
**Open-ended learning, closed-loop feedback.** What the institution can learn has no fixed end. Everything it does comes back as a measured consequence.

## The loop
At step *t*, each cell:
1. **Senses** three inputs: *e* (environment), *s* (substrate: shared treasury and other cells' traces), *x* (its own state estimate).
2. **Predicts** the outcome, and records the prediction before the outcome exists.
3. **Acts**, or deliberately holds. Both leave a trace.
4. **Measures** the outcome. Error = outcome − prediction.
5. **Adapts** *x* from that error, every step, right or wrong.

One cell's trace is another cell's input, so the collective runs the same loop without a controller.

## Invariants
Each one comes with the observation that would prove it broken. *Status* describes the code on 2027-01-01.

| # | Invariant | Broken if | Status |
|---|---|---|---|
| 1 | **Three inputs, always.** Access can be narrow, never absent. | Any cell runs without *e*, *s* or *x*. | Holds |
| 2 | **Feedback contains the outcome.** A prediction is never evidence for itself. | Changing the outcome, with all else fixed, leaves a cell's update unchanged. | Holds |
| 3 | **Predict first.** | Any prediction uses information from after it was made. | Holds: whole days are predicted before learning |
| 4 | **Action closes the loop.** What it does changes what it senses next. | Replacing its actions with random ones leaves its later inputs unchanged. | **Weak.** Actions move only the treasury. Sensing the treasury had no measurable effect in `tiny.py` |
| 5 | **Learning is open-ended.** Cells can combine what other cells found, without a fixed limit. | The set of learnable patterns can be listed in advance. | **Broken.** See below |
| 6 | **Exploration never stops.** An untried action can always be tried. | Any available action has zero chance of being taken. | **Partial.** Links are retried, actions are not explored |
| 7 | **The treasury is survival.** One shared balance, a cost of living, and a real end. | The balance can hit zero and the run continues. | Holds in `tiny.py`. **Broken** in `real.py`: no upkeep is charged and there is no death |
| 8 | **No controller, no assigned jobs, no score to chase.** Selection does the work. | Removing one particular cell stops the whole, or a role is set by hand. | Holds by construction, removal untested |
| 9 | **Powers are fixed.** Learning never adds money, actions, or access to the stop. Nothing copies itself outside its container. | It does anything that is not on the written action list. | Holds: play money, no orders |
| 10 | **Findings are legible.** Each is a claim with its inputs, evidence, next prediction, and what would disprove it. | A finding cannot be scored by someone who did not build it. | Not built |

**Why 5 is broken.** Chains stop at three cells and the inputs are fixed. That gives 298 possible patterns in `tiny.py` and 41 in `real.py`, each in either direction. Good enough to test the wiring, but not open-ended.

5 and 9 belong together: **what it can learn is unlimited, what it can do is not.**

## When a surprise counts
It does not have to be predictable by the person who built it. It has to predict the world, in advance, better than a simple baseline. Otherwise it is noise.

## Order of work
1. Run the first test exactly as written in `PLAN.md`. This document changes nothing about it.
2. Invariant 7: give `real.py` upkeep and death.
3. Invariants 4 and 6: give cells actions that change what they sense next, such as choosing which market to look at.
4. Invariant 5: let chains grow, with each link paying for itself. Check false alarms again, because more patterns means more ways to be fooled.
5. Invariant 10: a weekly note of findings.

## Results from `alive.py` (added 2027-01-01)
Recorded prices, invented outcomes, play money. Six evolved lineages per variant, 400 unseen worlds each. `worth` is the average of log(1 + final treasury / start), so the dead count as 0.

| Variant | Worth | Alive at end | `full` better in |
|---|---|---|---|
| full | 0.782 | 77% | |
| numb: cannot feel the treasury | 0.802 | 80% | 2 of 6 |
| deaf: cannot read others' success or crowding | 0.782 | 73% | 2 of 6 |
| short: chains stop at 3 | 0.780 | 65% | 2 of 6 |
| stuck: cannot choose where to look, or rest | 0.262 | 17% | 6 of 6 |

- **Treasury sense: failed its rule.** It needed 5 of 6, fixed in advance. Communities that evolved with it do use it: cut it afterwards and 68% survive, not 77%. Communities that evolved without it did as well another way.
- **Choosing actions matters** (invariant 4). `stuck` loses two abilities at once, so this does not say which one matters more.
- **Open-ended learning is allowed but did not happen** (invariant 5). The longest believed chain averaged 1.3 cells. Edges needing 3 or 4 inputs were not found.
- **Death is real** (invariant 7): in this version the run ends below $1.
- **Few false beliefs:** with no edge to find, no community out of 2,400 doubled its money.

Not separated: every variant, `numb` included, still pays costs, can die, and cannot bet money it lacks. Only the *feeling* was removed, not the consequence.

## Results from `cell.py` and `colony.py` (added 2027-01-01)
Simulated worlds, play money, rules fixed before each first run. Each cell is a small state-space world model: sense, estimate, predict, act, update from prediction error.

**One cell: passed all three rules** (400 paired worlds each).
- It earned more than the old two-guess cell at every speed of world: +142, +113 and +51.
- With winters, learning what looking costs was worth +20.0 +/- 2.7.
- It learned faster change in faster worlds: 0.0017, 0.0027, 0.0042, all starting from 0.005.
- Acting only on its best guess, it rested all the time and learned nothing. Acting on imagined draws from its belief fixed that.
- Weakness: with nothing to find, it lost 110 where resting would have lost 6.

**The colony** (six batches of 50 paired worlds, with winters; an ability passes at 5 of 6 in both worlds). Started with $100.

| Version | Patterns return | Patterns never return | Verdict |
|---|---|---|---|
| full | $325, all alive | $279, all alive | |
| fixed 48 cells, no energy | $274, 71% alive, 6 of 6 | $229, 70% alive, 6 of 6 | energy and changing size pass, tested together |
| fixed 200 cells, no energy | all dead, 6 of 6 | all dead, 6 of 6 | same |
| wipes instead of sleeping | $305, 6 of 6 | $268, 3 of 6 | sleep fails the rule: it helped only where patterns return |
| never divides | $322, 5 of 6 | $283, 2 of 6 | division fails |
| no self: assumes looking costs | $318, 4 of 6 | $286, 2 of 6 | fails |

- **Winter:** awake cells fell from 28 to 11 with no signal telling them to. They fell just as far when cells could not learn the cost.
- **Nothing to find:** the full colony survived every world but shrank to $17.60. Both fixed versions always died.
- **Limits of this test:** patterns are drawn independently, so a good cell's neighbours are no better than chance. Division had nothing to inherit. The fixed versions lack both energy and changing size, so those two are not separated.

## Results from `divide.py` (added 2027-01-01)
Simulated, play money, rules fixed before the first run. Dividing is an action: a cell predicts what a daughter would add, and the daughter's real contribution corrects that prediction. Six batches of 50 paired worlds, started with $50. In brackets: batches where selection did better.

| Division | Work rises and falls | Work is scarce | Work is plentiful |
|---|---|---|---|
| by selection | $1,663 | $115 | $4,963 |
| written rule: fed, good, overloaded | $1,646 (4/6) | $123 (1/6) | $5,187 (1/6) |
| when rich (the old rule) | $1,424 (6/6) | $102 (5/6) | $3,874 (6/6) |
| never | $980 (6/6) | $123 (1/6) | $3,587 (6/6) |

1. **Passed:** with varying work, selection beat never dividing and dividing when rich in 6 of 6 batches each.
2. **Passed:** with scarce work it kept no more cells awake than never dividing (2.1 and 2.2).
3. **Failed:** it did not learn the three conditions by itself. With varying work, the weight on undone work was above zero in 51% of worlds, on being good in 48%, on being rich in 15%. The rule needed 80% each.

- The written rule reached about the same result with a third of the divisions (14, not 47). Selection pays for its mistakes.
- **Open problem:** the colony stays small, about 12 cells, and does 15% of the worthwhile work. It barely shrinks when work is quiet. Slower credit, bigger reserves and more chances to divide did not fix it (60 worlds each).

## Results from `three.py` (added 2027-01-01)
Simulated, play money, rules fixed before the first run. Half the patterns are products of two readings. 300 paired worlds, started with $50. A capable cell watches up to 8 markets a step and tests several ideas on each. `one` has the capacity of all three.

| Version | Ends with | Worthwhile work done | Plain / combined patterns known |
|---|---|---|---|
| one cell, all jobs | $9,230 | 65% | 75% / 75% of the time |
| three cells, jobs earned | $5,453 | 38% | 64% / 54% |
| three cells, one job each for life | $3,431 | 23% | 85% / 73% |
| colony of tiny cells | $256 | 2% | |

- Each row beat every row below it in 6 of 6 batches.
- Fixed jobs knew the plain patterns most often but had only one trader to use them. Earned jobs drifted to 1.8 traders, 0.6 explorers, 0.5 players.
- With one cell disabled halfway: earned jobs $4,662, fixed jobs $2,591 (6 of 6).
- **Limits:** `one` shares its capacity between jobs freely, pays to be awake once, and has no coordination to do, so it was favoured by construction. The tiny colony has far less capacity and tests one idea per cell. This shows that capability per cell and freely moving capacity matter. It does not show that one cell wins when the work exceeds what one can hold, or when one can fail.
