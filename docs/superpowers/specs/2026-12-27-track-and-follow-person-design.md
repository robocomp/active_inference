# Track and follow a person: two lasting affordances

Status: APPROVED by the owner 2026-12-27, with the three proposals at the end. Owner, 2026-12-27: tracking and following "should be an affordance hanging from the
person"; "I would not let controller activate following by itself since it can be invasive on humans".

## Intent

The robot keeps a person in view, by turning only (track) or by turning and moving (follow). The reason comes from the
first avatar trial: with the robot parked, the person left the view for 4.6 s, the person node was deleted, and
one visit became two encounters in the long-term memory of people.

Goals
- One visit stays one encounter while the person moves about a room the robot is in.
- Any person can end it at once.
- The controller learns nothing about people: it executes a contract, as it does for doors.

Not goals: recognising who the person is, guiding a person, opening doors in order to follow, starting by itself.

What would make it a failure even if it works: the robot following somebody who did not ask for it.

## Rule: following is never the robot's own choice

`aff_<person>_follow` starts only from an order given by a person, by chat or in a mission that a person gave.
- It is a pragmatic affordance (`aff_kind`), which AffordanceManager already leaves out of the open contest: it is
  eligible only when a mission names it. No configuration key can change this.
- Its gain is published as 0 and is never offered to the explorer or to curiosity.
- A test puts it in an open contest with nothing else on offer, and requires that the robot stays still.
- A model may not add it to a mission by itself: the chat accepts it only when the person's own sentence asks for it.
- After a restart of any agent it is over. It is never resumed.

Track moves nothing but the robot's heading. It also starts on request only for now. Letting the robot choose it is a
later decision of the owner; the design leaves room for it and does not do it.

## Approaches

A. Two affordances under the person, lasting contract, the moving goal read from the person (chosen).
B. One affordance with a distance to keep, where track is "any distance". Fewer nodes, but one request would then
   cover both the harmless and the invasive behaviour, and the rule above could not be attached to a node.
C. The person agent writes a new target many times a second into the present kind of affordance. No contract change,
   but each new target counts as a new proposal (its epoch grows), which the claim protocol treats as another request.

## The two affordances

    person_0
      aff_person_0           look from the hidden side      epistemic, exists today
      aff_person_0_track     keep facing the person         pragmatic, policy Orient, lasting
      aff_person_0_follow    keep facing and keep near      pragmatic, policy Reach, lasting

human_concept offers both while it believes the person is there. It uses rc::pragmatic, as door_concept does.

**The lasting contract.** One field is added to the shared contract: `lasting`. A lasting affordance has no completion
and no timeout. Reaching the heading or the distance does not finish it. It ends in one of these ways, each with its
own outcome: released (stop, or the end of the mission step), preempted (another order), lost (below), or blocked
(follow only: no route for a whole step timeout). The contract check, which warns about a contract that can never
complete, accepts it only when `lasting` is set.

**The moving goal.** The affordance node does not change while it is executed. The controller reads the person's
position from the graph every cycle: it is the affordance's parent, the "feedback node" the contract already has. For
this human_concept adds the horizontal velocity and the position's covariance, which it does not publish today
(it publishes the speed only).

**Track.** Heading goal = direction to the person, predicted ahead by the known delay from image to wheels. The existing
heading goal of the motion policy executes it, with its safety checks. The turning speed has the controller's
limit; the contract may lower it, not raise it.

**Follow.** Place goal at a distance d from the person, on the robot's own side, facing them. d comes from the same
stand-off model as the look (`rc::nbv::standoff_band`): the whole body in the image. The planner drives, so furniture
and people are avoided as always. It never goes nearer than d to keep up, never reverses to keep d if the person
approaches (it stays and turns), and never opens a door. An open door is crossed with the normal crossing.

Shadow drives at 0.6 m/s at most and the simulated person walks at 0.8 m/s. The robot will fall behind and catch up
when the person stops. This is accepted: a robot hurrying after somebody is what the owner wants to avoid.

## Losing the person

human_concept deletes a person after 60 cycles unseen, about 3 s. While a track or follow is being executed it keeps
the person instead, and predicts: the position goes on with the last velocity, and its covariance grows. The robot
turns to the predicted direction. As the covariance grows the expected view of the person falls; when looking there is
no longer expected to show them (the probability of a detection, integrated over the predicted position, is no better
than that of any other heading), the affordance ends as lost. This is a comparison inside the model, not a time limit.

The memory agent must never store a predicted position as an observation. It already requires a person detected in the
present frame, so nothing changes there; a test pins it.

If the person comes back as a new track, the affordance is not transferred. The robot says it lost them.
Follow after a loss requires a new order: the robot might otherwise follow somebody else.

## Asking for it, and stopping it

Two mission operations: `track <person>` and `follow <person>`, both with an optional duration. Chat: "watch her",
"keep looking at me", "follow me", "sígueme". With more than one person in view and no way to tell which, the robot
asks.

Stopping: "stop", "leave me alone", "deja de seguirme", the Stop button, or any other order. When it starts to follow,
the robot says so and says how to stop it. "Stop" is handled without the language model.

## Order of work

1. Lasting contract, velocity and covariance, `track`; mission operation and chat.
2. Experiment: the first-run mission three times with track, against the three parked trials (same scorer).
   Expected: no gap from leaving the view, one encounter instead of two for that part, and position error no worse
   than parked. Robot parked and person still is A2's control: the pelvis must not move when the robot turns.
3. `follow` inside one room. Expected: distance never under d minus the position's 2 sigma, 0 contacts, stops within
   1 s of "stop".
4. `follow` through an open door, with one person and one encounter per room.

Each of 1 and 3 is tested offline first (contract, controller goal, person prediction) and then live.

## Known limits

- The 2 s detection loss in the kitchen of trial 1, with the person in view, is not solved by turning.
- Turning blurs the image and adds pose delay. If the position error grows with the turning speed, the person's
  covariance must grow with it, as for the other concepts.
- The robot cannot tell people apart yet, so "follow me" means the person it sees when the order is given.

## Decisions (approved 2026-12-27)

1. Rooms where it must not follow. it stops at the door of a bathroom or a bedroom and waits there, unless
   the order names that room.
2. Who may stop it. anybody, always.
3. Track on request only for now, as written above.
