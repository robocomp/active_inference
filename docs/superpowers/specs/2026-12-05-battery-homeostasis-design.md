# Battery as a homeostatic variable: the energy urge in the affordance dynamics (design)

Status: design, 2026-12-05. Written by the chat session with the owner. **Not started; waits for the shared-engine work (owner, 12-05).** Sibling of
`2026-12-05-cpu-homeostasis-design.md`, which is the first instance of the same pattern; this one generalises it.

## Why

The robot runs on a battery. Every metre driven and every core-second computed drains it, and a robot that strands itself
far from its charger has failed. The owner wants that need inside the active-inference dynamics as an internal urge, not
as a rule ("if battery < 20 % go home"). It also supplies the energy weight `w_E` that the CPU design holds as a constant
for now.

## What the owner decided (12-05)

1. **robot_concept simulates the battery** in Webots (real robot out of scope this phase), as a `battery` node hanging from `body`.
2. **The urge enters the affordance dynamics**: actions pay for energy in the same currency (nats) in which they gain
   information, and recharging is an affordance that competes with the others.
3. **The stranding risk is included**: an action is scored also by the probability that, after it, the robot can no longer
   reach the charger with the charge it has left.
4. **A charger at a fixed, known position** is added to the world; the robot knows where it is (not found by perception).

## The frame (same as the CPU design)

- **The state of charge (soc) is an interoceptive observation with a prior preference `p(soc)`**: the robot expects to be
  well charged. The cost of a charge level is its surprise `−log p(soc)` in nats. Its slope grows as the charge falls, so a
  joule costs more on a low battery: this is the urge.
- **Price of energy** = `d(−log p(soc))/d(soc)` at the current belief, in nats per joule. It replaces:
  - the affordance manager's hand-set `select_lambda_cost_ = 0.2` nats/m (`G = λ_cost·nav_dist − epistemic_gain`,
    common/affordance_manager/affordance_manager.h): `λ_cost` becomes (expected joules per metre) × (price of energy);
  - the CPU design's `w_E`: a core-second costs (joules per core-second) × (price of energy).

## The parts

**1. Battery belief (robot_concept).**
- Webots: a simulated battery integrating a drain model (below) from the robot's own commanded and measured motion, plus
  charging while docked.
- **The battery is its own node, `battery` type, hanging from the robot's `body` node** (owner, 12-05) with an RT edge at
  its mount, like the sensors (ROBOT_GEOMETRY.md). robot_concept creates and owns it.
  - cortex already registers the node type (`REGISTER_NODE_TYPE(battery)`) and the attributes `battery_load`,
    `battery_V`, `battery_A`, `battery_P`, `battery_CE`, `battery_TTG` (dsr_attr_name.h). Reuse them where they fit
    (`battery_load` = soc, `battery_P` = drain power, `battery_TTG` = time to go at the current drain).
  - New `REGISTER_TYPE` lines only for what is missing: soc σ, the drain-belief coefficients and their σ, a charging flag,
    the preference parameters and the price of energy (the owner reinstalls cortex).
- The preference `p(soc)` is held on the battery node too, so every consumer prices energy the same way.

**2. Drain model, with its uncertainty.**
- Driving: joules per metre and per radian (depends on speed), plus a baseline (idle electronics), plus compute (watts per
  busy core × the machine's busy cores).
- The coefficients are a belief, not constants: learned online from the battery's own measured drain against motion and
  load (slow variables with hyperpriors, as the objects engine does for its noise). Their σ is what makes the stranding risk
  honest.
- In Webots the simulated battery's true coefficients are fixed and known to the simulator only; robot_concept still learns
  them, so the learning is tested.

**3. Energy price in every affordance (affordance manager, shared).**
- Each candidate affordance's G adds the expected energy cost of doing it, in nats: (expected joules to reach and execute it)
  × (price of energy). With a full battery this is small and today's behaviour is kept; on a low battery far targets lose.

**4. Stranding risk in every affordance.**
- For each candidate: the predicted soc after doing it, minus the energy to go from its target to the charger, as a
  distribution (drain σ × path length). The risk is the probability that this falls below empty.
- It enters G as an expected surprise: `P(strand) × (surprise of an empty battery under p(soc))`. A large surprise, so even a
  small probability weighs heavily, without a cut-off.
- Effect: on a low battery, a look 2 m from the charger is still fine; the same look across the flat is not, though both
  are the same distance from the robot now.
- The path length to the charger comes from the room and door graph (ltsm topology), not straight-line distance.

**5. Recharge as an affordance.**
- A "go charge" affordance at the known charger pose. Its value is the expected reduction in soc surprise from charging,
  minus the cost of getting there. Near zero on a full battery; it rises smoothly as charge falls and, at some point, beats
  every epistemic offer. It also absorbs the stranding risk: going to charge is the action with the lowest risk.
- Who offers it: robot_concept (it owns the battery belief) creates the affordance node under the charger.

**6. The charger in the world.**
- A charger object at a fixed pose in threerooms-piso.wbt (DEF CHARGER_0); the same pose is given to the robot as known (a
  config entry or an ltsm fixture node), not perceived.
- Docking: the controller drives to the charger pose; in Webots, charging begins when the robot is on the charger's contact
  pad (a simulator fact, not a threshold in the robot's model).

**7. Explanations.** The language agent reads the battery belief and the energy and stranding terms of the affordances, so it
can say "I'm not going to the bedroom; I'd come back too low to reach the charger."

## Goals

- One price of energy, derived from `p(soc)`, used by navigation, the affordance manager and the concept agents' rates.
- Recharging emerges from the competition of affordances, never from a level rule.
- The robot never strands itself in simulation runs that start with a low battery.

## Non-goals

- The real robot (battery readout, docking): a later phase.
- Finding or recognising chargers by perception.
- Several chargers.

## Anti-goals

- A battery threshold or a "return home at X %" rule anywhere.
- A fixed `λ_cost` surviving next to the derived one (two prices of distance).
- Stranding risk computed from straight-line distance through walls.
- A drain model with no uncertainty (it makes the stranding risk falsely confident).

## Left to the builder

- The shape of `p(soc)` (the CPU design's `w_E` is its slope at the nominal charge), with a written argument.
- How the drain belief is parameterised and learned.
- How the energy for one affordance is estimated (path length from the planner or the topology).
- Where the stranding term lives in code (affordance manager vs each producer).

## Success (Webots)

- Starting full: behaviour matches today's (same affordances chosen in the same order on a replayed tour).
- Starting low: the robot does near offers first, goes to charge before any far one, and never strands; over a series of
  runs from random starts and charges, zero strandings.
- After charging, it resumes the epistemic offers.
- The drain coefficients learned online match the simulator's within their σ.
- `select_lambda_cost_` and the CPU design's `w_E` are gone from config.

## Calls made by the chat session after the builder check (owner to confirm)

- **Transport through the graph.** robot_concept writes the battery belief, the drain belief (mean and σ), the preference
  parameters and the derived price of energy as attributes of the `battery` node under `body`. The affordance manager (shared `common/`)
  reads them there and applies the energy and stranding terms to every producer's affordances, so producers do not change.
  Agents talk only through the graph (house rule).
- **Path length to the charger** comes from a query on the room and door graph (`common/ltsm_topology`). If that query does
  not exist yet, adding it is part of task 1; straight-line distance is not acceptable (anti-goal).
- **The charger is an ltsm node**, created from the fixture with its room, so room membership and the door topology are
  reused; docking is a pose goal to the controller at the charger's approach pose.
- **Simulated battery lives in robot_concept** (owner decision 1). "On the contact pad" is a simulator fact reported by the
  Webots bridge from the ground-truth pose. The simulator's drain coefficients and charge rate are world constants chosen
  from the robot's nominal battery and motors, written down, and hidden from the robot's learner.
- **`p(soc)` has finite density at empty** (e.g. a Gaussian over [0, 1] with its mean near full), so the surprise of an empty
  battery is finite and the stranding term is well defined; "empty" means soc = 0, no reserve level (a reserve would be a
  threshold).
- **Baseline for "starting full matches today":** a replay of a recorded tour's affordance offers; the same affordances are
  chosen, and order may change only between offers whose G differed by less than the energy term.

## Scope (owner, 12-05)

**Webots only.** No real-robot soc reading or docking in this phase; robot_concept's simulated battery is the only source.

## Order (owner, 12-05)

**Wait.** Built after the shared-engine work lands (stop date 2026-12-21), like the CPU design; not in parallel.
