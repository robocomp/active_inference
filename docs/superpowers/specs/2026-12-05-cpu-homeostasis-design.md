# CPU load as a homeostatic variable: concept agents choose their own rate (design, rev 2)

Status: design rev 2, 2026-12-05. Written by the chat session with the owner, revised after a Fable review on the owner's
word ("work on fixing the plan with Fable's suggestions"). **Not started.** It lives inside the shared object engine
(feat/shared-engine, owned by the objects session) and is handed over **after** that work lands (stop date 2026-12-21).
**Prerequisite:** the engine's elapsed-time fix, ET1 (below), which the objects session has scheduled as its next task.

## Why

More concept agents are coming and the cores are fixed. Today every agent runs at a fixed rate, so each new agent takes CPU
from the others, and room_concept, the controller and retina lose their rate (the 11-01 lesson "rates before features").
The development machine and the robot's computer are similar, so what works here carries over.

Owner's idea: CPU load is a variable the robot keeps low, the way a body keeps its temperature in range. When load rises,
agents run less often. Battery energy is the next homeostatic variable and must fit the same frame. The owner's 11-02 note
("every agent's operating frequency is a proprioceptive signal the robot knows") is the wider version of this.

## Measured load today (cpushare1, 2026-12-05; the owner: "use these data for now")

A 3-minute warm_start_tour (three_rooms_door0, all 4 legs OK) with main's 8 concept agents (no cabinet, no ltom), sampled
every 2 s by `scripts/cpu_share.py`. Over the 104 s with every agent up, the machine was busy on ≈ 15 of 32 cores:

| group | cores | share of busy |
|---|---|---|
| fleet: retina 1.24, door_concept 0.65, residual 0.57, room_concept 0.39, controller 0.24 | 3.6 | 24 % |
| **concept agents (8)** | **1.7** | **11 %** (≈ 0.1–0.2 cores each) |
| simulator (Webots + bridge) | 1.4 | 10 % |
| other (another session's compile ≈ 2.4 cores) | 4.6 | 31 % |

Limits: short window; a compile diluted the shares; chair and table ran the legacy binaries, not the new engine; the GPU
(retina's detector) is not measured. Reading: the concept agents are a modest load today, about one simulator, and the
design matters because the number of agents grows (ten more ≈ +2 cores). A clean rerun on the new engine (no build, with
look time per room) is the baseline for the success test.

## Owner decisions

1. **The action is the agent's own execution rate.** An agent slows down; it never switches off.
2. **Decentralised.** No supervisor. Each agent reads **its own CPU use** (`/proc/self/stat`) and **the machine load**
   (`/proc/stat`) directly. No shared "self" node for now.
3. **The signal is the agent's free energy over its objects**, in the engine. Rev 2 makes this precise (next section): the
   part of free energy that depends on how often the agent looks is the **information it loses by not looking**, in nats.
4. **Rate is something the agent tests:** it slows when slowing costs nothing and speeds up when it costs. Rev 2 does this by
   prediction, and keeps the owner's test as a check (next section).
5. **CPU has two honest costs:** "reducing core usage reduces battery consumption, so both are honest targets" — energy
   (always) and crowding (when cores fill up).
6. **Scope: only the concept agents on the new engine.** room_concept, controller, retina, door_concept and residual keep
   fixed rates for now.
7. **Time, not cycles, throughout the engine** ("a real bug and future source of problems"): fixed everywhere, independently
   of this design (ET1).
8. Go ahead even if the concept agents' share is small today: more agents are coming.

## What rev 2 changed, and why (Fable review 12-05, code claims verified by chat)

- **The signal.** The engine's `fe` is the mean per-point fit error (`ai::update`: "mean per-point data energy (NLL
  proxy)"); it has no prior term, swings with the viewpoint, and is held unchanged on stale cycles. A still chair seen from
  a moving robot would look like change; a probe at a slower rate would read the held value and conclude "free". It is also
  not in the same units as the load cost. **Replaced by information in nats** (below).
- **Probing → prediction.** With the information signal, the loss from waiting T is computable from the model, so the agent
  does not have to experiment with its own rate (an experiment needs a schedule, a step size and a memory: three hidden
  constants, and it confounds the scene with the rate). The owner's "slow down and check" survives as the model check:
  predicted loss vs delivered information, logged every update.
- **Elapsed time (ET1).** Measured updates predict one fixed step (`predict(m, 1.0f)`), `jump_prob()` uses the config
  period, and birth, removal, aging, cooldown and volatility count cycles. At a slower rate the belief stiffens and births
  take longer in seconds. Owner ruling 7 makes this a prerequisite fixed in the engine for its own sake.
- **No hidden knee.** The crowding cost comes from a queueing model with the core count as its only number, not from a
  hand-placed "steep near saturation" curve.
- **No herding by construction**, as far as possible (below), plus a test for it.
- **Frames are not queued.** Mask packets are latest-only, so a slowed agent skips frames. That is information lost, not
  a corrupted belief (after ET1), and it is exactly the loss the decision prices.

## The active-inference frame

1. **A homeostatic variable is an interoceptive observation with a prior preference.** The robot expects to observe its load
   inside a preferred distribution `p(load)`; the cost of a load is its surprise, `−log p(load)`, in nats. Battery: same
   form, with a precision that rises as the charge falls.
2. **The period T is an action chosen by expected free energy.** For each candidate T an agent adds:
   - **epistemic loss:** the information it expects to lose on its objects by waiting T between updates;
   - **interoceptive cost:** the expected surprise its own CPU use at period T adds to the load.
   It takes the T with the lower sum. Both terms are in nats, so no exchange rate is needed.
3. **Each agent pays the marginal cost of its own share**, not the total: the slope of `−log p(load)` at the current load
   times the CPU its own updates take.

## How it works

**Epistemic loss (per agent, summed over its instances).** For an instance with posterior Σ, waiting T lets the process
model grow its uncertainty: the expected loss is `½ logdet Σ(t+T) − ½ logdet Σ(t)`, with Σ(t+T) from the engine's own
`predict` over elapsed T (after ET1 this is exact for the model). The engine already tracks the information an update
delivers (`last_delivered_nats_ = H_before − ½ logdet Σθ`, persistent_engine.h); the predicted loss and the delivered
information are the same quantity seen before and after, and their agreement is the model check that replaces probing.
- Robot moving or turning: the views change faster and the pose of the instance relative to the robot loses precision
  faster, so the loss grows and the agent speeds up.
- Robot parked, objects still: the loss is near zero and T grows.
- **No instances:** the loss is the **existence** term: the chance that an object of this class has appeared in view since
  the last update, which grows with elapsed time and with the new space the robot's motion brings into view. It needs a
  generic per-class appearance prior (per the 12-03 ruling: priors are generic, not measured on graded objects). This term
  bounds T without a cap. A retina detection of the class and an ltom memory of the class in the current room raise it at
  once; they shorten the wait but are not required for the design to be correct.

**Interoceptive cost.**
- **Energy (always):** each core-second costs `w_E × (watts per core) × seconds`. Watts per core is measured on the hardware
  (RAPL or the robot's power rail). `w_E` (nats per joule) is the battery preference's precision: **the one model constant
  this design cannot derive yet**, flagged per CLAUDE.md, until the battery variable exists and supplies it.
- **Crowding (near saturation):** with c cores at utilisation ρ (from `/proc/stat`), the queueing model (Erlang C) gives the
  probability that a runnable thread waits and its expected wait. Those waits delay the fixed-rate agents' updates; the cost
  is the information they lose to the delay, priced with the same epistemic-loss rule. Only c is a number, and it is read
  from the machine.

**Choosing T without herding.** Every agent reads the same machine load, so they could react together.
- The load observation is filtered as a belief with its own measured variance, not read raw.
- Each agent decides only at its own update instants, which spread out as their periods differ.
- The step in log T is a Newton step on the EFE (its own curvature sets the size), so no gain constant is added.
- A test runs N simulated agents on one shared load and requires that they settle without a limit cycle. If they do not,
  the residual coupling is shown to the owner, not patched with a damping constant.

**Whose load counts (proposal, owner open).** The crowding cost is real whoever causes it, because it hurts the fixed-rate
agents anyway; the energy cost counts only the agent's own share. So agents do yield to a build or to retina when the cores
are full, which protects the fixed-rate agents, and they do not pay energy for load that is not theirs.

**What is logged and published.** Each update logs T, own CPU, the machine load belief, the predicted loss and the delivered
information. Graph attributes (period, CPU) wait for type-attributed `REGISTER_TYPE` lines and a cortex reinstall by the
owner.

**Timing in the loop.** The agent's GRAFCET compute period (`Period.Compute`) stays as generated; the agent skips the belief
update until T has elapsed. The Qt event loop, heartbeat and presence monitor keep their own timing.

## Prerequisite ET1 (objects session, scheduled 12-05)

On feat/shared-engine, before its first live baseline: `jump_prob` on elapsed dt; `predict(m, dt/dt_nominal)` for measured
updates and `predict_size_likelihood`; every frame-counted quantity (birth frames, removal frames, detection-alive, aging,
epistemic cooldown, frames_since_detection, volatility forgetting) on elapsed time or evidence; a synthetic test that the
belief is invariant to the cycle rate.

## Tasks (after the engine lands and ET1 is in)

1. **Epistemic loss.** `expected_loss_nats(T)` per instance from the engine's predict over elapsed T, plus the existence term
   for an agent with no instances. Unit tests: still scene → loss ≈ 0; moving robot → loss grows with T; no instance →
   loss grows with elapsed time and motion; predicted ≈ delivered on a replay.
2. **Interoceptive cost.** Load belief from `/proc/stat` and `/proc/self/stat`; energy and Erlang-C crowding terms. Unit
   tests: flat cost on an idle machine except energy; cost rises as ρ → 1; only c read from the machine.
3. **Choice of T.** Newton step on log T at each update instant; the skip in the compute loop. Tests: still → T grows; move →
   T shrinks; N-agent shared-load simulation settles.
4. **Logging, then a live run** on this machine: the same tour as cpushare1 with the new engine, no build, look time per room.

## Non-goals

- Slowing room_concept, controller, retina, door_concept, residual (later, same idea).
- Stopping or starting agents; a central scheduler; per-agent rate lists in config.

## Anti-goals

- A load threshold or a hand-set minimum rate per class.
- A belief that changes with the cycle rate (ET1 must hold).
- An object born more than one second later than today because its agent was asleep (owner bound, 12-05).
- Agents oscillating together.

## Success (live, this machine, all concept agents on the new engine)

- Agents with no instance in the current room, and with no instance at all, run slowest.
- An agent tracking only still objects slows while the robot is parked, and speeds up when the robot moves or an object
  changes.
- Predicted loss ≈ delivered information in the logs (the model check).
- The concept agents' summed CPU falls against the cpushare1-style baseline, and room_concept, controller and retina keep
  their nominal rates.
- Birth latency stays within one second of today's when the robot walks into a room (owner, 12-05).

## Owner answers (12-05)

1. **Birth latency: less than one second** later than today when the robot walks into a room. So the existence term must
   keep an agent's period under a second whenever the robot is bringing new space into view, and a retina detection of the
   class must reach the agent within the same second.
2. **Whose load counts: agreed.** Crowding counts every process's load; energy counts only the agent's own CPU.
3. **`w_E`: a constant for now**, flagged per CLAUDE.md, until the battery variable supplies it.
