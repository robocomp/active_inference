# Learning objects that rest on other objects (monitor, cup, vase)

Status: approved by the owner 2026-12-29. The generator side is built; the ENGINE does not decide the support reliably, so `create_concept` refuses
these classes until the next engine version (`../results/2026-12-29-one-summary-for-all-supports.md`). Part A of the new-concepts work; amends `2026-12-27-new-concepts-design.md`, whose last
line still refuses these classes. Engine side: `2026-12-09-on-furniture-support-design.md` and `2026-12-10-of1-per-support-engines.md`, both merged.

## What exists and what is missing

The engine can hold a resting object: its base is the top of whatever it stands on (the floor, each known table, cabinet, nightstand or desk, or a
surface no agent models), one belief per possibility, and the evidence decides. Only a synthetic test cup has used it, never a real class, never live.
Three places stop a real one:

1. the generator refuses the support and writes no `[model.rests_on]` block;
2. the fit gate refuses it, because it stages nothing for the object to stand on;
3. the generated agent's settings lack `Model.SupportContactSigmaM`, which the engine requires for these classes.

No engine change is planned. If one turns out to be needed, the work stops and returns to the owner.

## Approaches

- **A. The card says what the class usually stands on, as probabilities (recommended).** It is what the engine already reads.
- B. Treat it as a floor object with a high base. No work in the engine, but the base would be a constant and would not follow the table.
- C. Wait for `semantic_agent` to hold "rests on" as a relation. Cleaner in the long run, but it blocks these classes until part B; the card's
  probabilities can become that relation's prior later.

## The card

- **Structure.** Support `rests_on` if and only if family `on_furniture`; no wall attachment. "Height" is the object's own size, base to top.
- **What it stands on.** `on` is the owner's list of 12-09: table, cabinet, nightstand, desk. The class question asks one thing more: of 100 such
  objects in homes, how many stand on the floor and how many on a surface outside that list. Flagged as model knowledge, like the wall share.
- **The unknown surface.** Height 0.80 ± 0.40 m for every class. This is the test class's value, taken as a flagged convention, not a measurement.
  Same for the contact spread (5 mm) and for the room area used only when the room has none (20 m2).
- **Angle.** Things on a table stand at any angle, so these cards declare no alignment with the room. Every other generated card has one.
- **Shape.** Boxes, as today. A cup is a small box without a front.

## The fit gate

The test object stands on a table whose top the agent knows with an error: the published top is one of its own standard deviations off. The other
possibilities (floor, unknown surface) are offered as in the live agent, through the engine's own functions, not a copy. The object is wrong in every
size as before. Points are as dense as a face looks, as for hanging objects.

Pass, in the rule of 12-28 (only what the card controls): one birth and one belief in every seed; own sizes closer than the prior. Two additions: the
table is the most probable support in every seed, and most looks are used. The test cup and a floor class are run too; floor and hanging classes must
give exactly the output they give today.

## Live, fixed now

No desk concept (owner, 12-29): a desk is a kind of table. The table agent already holds the simulated one; retina passes "desk" masks to it as "table".

1. **Monitor**, on the desk. One birth, no duplicate, and its base agrees with the desk's published top within the stated uncertainty.
2. **Cup.** There are several in the world, some on the same table. One belief per cup in view, no duplicates, still there after leaving and returning.
3. **Vase.** None in the simulated world: only its card and the gate.

One run per class, a report, closed. After that, the toilet paper holder (the owner saw "paper towel roll" detected by the toilet). It hangs on the
wall like the mirror and needs nothing from this design.

## Risks

- **A cup is small**: a few centimetres is a handful of depth points across the room, and small objects are known to keep the typical size. Expect the
  place to be right and the size to stay near the class's.
- **The monitor is thin**, like the mirror, and "tv" and "monitor" are both words of the detector.
- **The desk may already be taken** as a table by the table agent. Then the monitor rests on that; the base is still right.
- If the table's published top is wrong, the resting object's base is wrong with it, within the table's stated spread.
