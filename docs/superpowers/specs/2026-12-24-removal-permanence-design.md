# Removal and permanence: stop the remove → re-birth churn (design, 2026-12-24)

Status: draft for the owner. Worktree view-information. Evidence: `docs/superpowers/results/2026-12-24-tour-stability.md` (5b28bf1f).

## 1. Why

The owner's goal (12-24) is that the represented world stays still while the robot moves; accuracy is needed only when interacting.
The stability score of four live tours shows that the largest instability is identity churn:
- about 60 of the 75 node births per tour are a real object that was removed and then re-born a median 0.7–0.8 s later;
- a node lives a median of 5 s;
- the churn is the same with and without the camera face/complement terms.

Every consumer — the controller, ltom, the language agent, the affordances — sees furniture vanish and reappear under new ids. Each
re-birth restarts the belief, so geometry learned from earlier views is lost.

## 2. What happens today (one traced case)

tourEQ, `toilet_14`, from `logs/toilet_concept.log`:

| time | event |
|---|---|
| 731.4 | born |
| 733.2 | removed at L = −0.04 (2 s old) |
| 733.9 | re-born by RESURRECT; L climbs to 4.70 (p = 0.986) |
| 736.8 – 799.8 | held for 60 s. Every logged look is a "miss" at P_D = 0.000: out of the camera's field, correctly HELD |
| 802.1 | the tracker has 0 detections of the class. The robot faces the toilet, and the detector drops it |
| 802.8 | miss at P_D = 0.851 (table 0.961, unoccluded 0.99): L = 1.93 |
| 803.2 | removed at L = −0.10 |
| 804.0 | one detection at the same spot, 9 cm away: re-born at once by RESURRECT (p = 0.924) |

A detector dropout of under a second, seen from one standpoint, took the object from p = 0.986 to deletion in about 0.4 s
(~4 looks at 10 Hz). Each look counted for roughly 1.2–2 nats. The engine has three defences against exactly this, and they did not
stop it:
- a time autocorrelation ρ(dt) of mask outcomes: the toilet uses the POOLED curve because its own is unmeasurable, r(0.1 s) = 0.75;
- a run state (`next_run`) in the look likelihood;
- view-cell P_D tables.

Two removal paths exist, and both appear in the tours:
- **occupancy:** `[existence] removing <cls> id=… P(occupied) × in-room < ½`, in `countable_existence.cpp` / `countable_existence_step.h`;
- **class factor:** `[<cls>-class] removing id=… P(exists) (occupancy × class) × in-room < ½`, in `apply_class_factor`,
  `specificworker_lifecycle.cpp:833`.

The sofa and chair agents remove mostly through the class path.

## 3. Goal, non-goals, anti-goals

- **Goal:** a static real object that the detector reports most of the time is never removed by a short dropout from one standpoint.
  Its node, id and belief persist across the whole tour.
- **Must still hold:**
  - a phantom (a birth with no real object behind it) is still removed;
  - an object that is really gone (moved away), and is looked at from where it should be visible, is still removed: the 12-20 owner
    ruling, *absence removes, occlusion holds*;
  - removal stays on occupancy, as ruled on 12-20.
- **Non-goals:**
  - the armchair born as "sofa" (a class problem: an armchair card, or retina top-3);
  - pose drift while moving (a separate design, after this one).
- **Anti-goals:**
  - no timers, no "keep for N seconds", no minimum age, and no cap or floor on L;
  - no rule like "ignore misses while turning";
  - no fitted bounds.

Stability has to come from counting the evidence correctly, not from switching the evidence off.

## 4. Step 1: census and decomposition (diagnosis before any change)

The tours recorded tracker tapes with existence FrameRecords (`<run>/replay/<agent>/tracker_<class>_*.bin`), and the tape replay runs
the same `ex::step`. A new read-only tool, `tools/existence/census.py` (with a replay hook if one is missing), does the following for
EN, EO, EP and EQ:

1. **List every removal** with its path (occupancy or class), class, age and the L at removal.
2. **Mark a removal "false"** when the same real object is re-born within 5 s, mapped by the stability scorer's node → GT rule. That rule
   is a scorer convention, fixed here before the data.
3. **For each false occupancy removal, decompose the fall of L.** From the last local maximum to the removal, look by look:
   - the outcome (hit or miss), P_D (table and cell), ρ(dt), the run state and the absent-chain q;
   - the contribution of each to ΔL;
   - the robot's displacement and rotation between the looks;
   - the number of looks in the fall, and their time span.
4. **For each false class removal:** the class log-odds, Λ, the singleton term and the occupancy log-odds at removal.
5. **For each removal of a phantom** (a birth with no GT): the same table. These are the removals that must keep happening.

The output is a table, and a short results note that answers:

- **Q1.** What fraction of the false removals take the occupancy path, and what fraction the class path?
- **Q2.** In false occupancy removals, how many looks cause the fall, over what robot motion? Is the fall carried by misses from
  essentially one standpoint?
- **Q3.** For those looks, the ρ actually applied, against the persistence of misses measured *at a fixed standpoint*. The census
  measures that persistence from the tapes: the probability that a miss follows a miss when the robot has moved less than the class's
  view-cell size, for objects that are present (GT).
- **Q4.** How the phantom removals' falls differ in looks, standpoints and P_D. Whatever fix is chosen must keep these.

## 5. Step 2: the fix, decided in advance by what step 1 shows

- **(a) Occupancy falls carried by repeated misses from one standpoint (Q2), with the applied ρ well below the measured
  fixed-standpoint persistence (Q3).**
  Make the correlation of two looks depend on what changed between them, not on time alone: ρ = ρ(dt, Δstandpoint). The measured
  fixed-standpoint persistence applies when the robot has not moved; it relaxes to today's ρ(dt) as the standpoint changes by a view
  cell.
  - A detector dropout from one place then counts about as one look.
  - Fresh misses from new standpoints still count in full, so absence and phantom removal keep working.
  - This is the codebase's own pattern: the common-mode term instead of independent evidence, with a physical covariate.
- **(b) The class path dominates (Q1).** A separate design, because the class factor already "has its own removal on its own
  evidence" and the fix there is about what moves Λ.
  - The census will show whether it is the shape (Λ swinging on a few frames) or the singleton term (two nodes inhibiting each other).
  - Report and stop; the owner decides.
- **(c) Neither (a) nor (b) explains the false removals.** Report and stop.

### Common to every branch: re-birth restores, it does not restart

When a birth is a RESURRECT of an object removed seconds earlier at the same spot, the new node gets the removed node's belief back:
geometry, covariance, and class and occupancy log-odds re-initialised from the resurrect p, not from zero. The node id is new, because the
graph node is gone, but the name, the belief and the history are the old ones.

This does not reduce churn. It reduces what each churn costs, and stays correct whatever step 1 finds. It is implemented after the
step-2 branch, and only if the owner approves it separately.

## 6. Pass rules (fixed before any run)

Replay of the four tours' existence tapes, with the fix:

1. **False removals of real objects fall by at least 80 %** against the replay without the fix, which must reproduce the live removal
   list. Replay fidelity is checked first: the replay without the fix must reproduce at least 95 % of the live removals (time ±0.2 s).
   - Why 80 %: the churn is the largest stability term by a factor of about 5 over the next one. Removing 4/5 of it makes it smaller than
     the armchair births, which are out of scope here.
2. **Every phantom removed today is still removed,** within 2× its current time to removal.
3. **The existing absence and occlusion tests pass unchanged:** the ctest existence suite (the 6 pre-existing failures stay the only
   failures), plus any test that removes a really-gone object.
4. **Then, once, live:** a tour on the same route with the fix, scored by `tour_stability_score.py`. Report births per real object, the
   removal → re-birth count and the median node life against EO/EQ. Its result is reported, not gated, because one live run is evidence,
   not proof.

## 7. Open question for the owner (not assumed)

The deletion rule is "delete when p < ½" (ruled 12-19/12-20). For a robot that acts, deleting a real object usually costs more than
keeping a phantom for a while, and consumers already read p. A cost-based rule would delete when p < c_keep / (c_keep + c_delete).
This design does NOT change the rule. If the owner wants that reopened, it is a separate decision.

## 8. Left to the builder

- How the census reads the tapes: through the existing tracker replay, or a dedicated reader.
- The exact functional form of ρ(dt, Δstandpoint) in branch (a). It must:
  - equal the measured fixed-standpoint persistence at Δ = 0;
  - equal today's ρ(dt) at Δ ≥ one view cell;
  - be monotone between the two.
