# Relation factors: couplings between concepts as explicit, learnable, two-way factors (design note, post-freeze)

Status: NOTE, not a design for now. Owner 2026-12-06. Work starts after the engine freeze; the only thing done now is that WF1
writes the wall-attachment term as a separable factor so it can move here later.

## Problem
The concept agents are a mean-field factorisation of the global free energy: each holds q(its object). Couplings between objects and
the scaffold (walls, floor, robot pose) or between objects (nightstand–bed, chair–table) are today written INSIDE each concept as a
prior conditioned on other agents' published posteriors: the wall-flush prior, foreign claims, neighbours-as-foreign-density. That is
a one-way message with these consequences:

1. No explaining-away across factors. When an object's evidence contradicts the wall, the object takes all the conflict. Live evidence:
   bedpilot2 P03 (task-RC1-report.md), chairs dragged 0.6–1.4 m onto a 0.6 m wall stub used as an infinite line, reborn in a loop;
   bed_18 (P04) moved 1.1 m by the staged wall on its first update and never re-associated.
2. Couplings are hand-set per class (WallFlushPrior bed 0.9, chair 0.5), not learned per world or house.
3. Double counting is possible when both endpoints include the same coupling; nothing enforces that each side excludes the other's
   contribution.
4. Shared latents split per object: the robot-pose error held once per object instead of once per capture (task PE1) cuts a
   physically shared correlation, so each object can explain its camera evidence away differently.

## Two kinds of coupling
- Scaffold: walls, floor, robot pose — latents every object depends on. Owner: the room / pose factor. Needs two-way messages
  (objects inform the wall, e.g. a long row of flush furniture is evidence for the wall line).
- Object–object relations: adjacency, support, typical gaps. Today only some cases are captured by metaconcepts. Generalise.

## Shape of the solution
- A concept stays generic: it publishes its posterior (mean + covariance; rt_covariance already exists) and accepts incoming relation
  messages as additional prior terms. It owns no relation's form.
- A relation factor f(x_i, x_j; φ) is an explicit graph entity with its own parameters φ (e.g. P(attached), gap distribution),
  owned by one agent (room for scaffold relations, a relation/metaconcept agent for object–object ones), learned hierarchically across
  instances (hyperprior per class pair, updated per world).
- Messages are cavity-corrected (EP-style): the message to x_i uses q(x_j) with x_i's own previous message to f removed, so no
  coupling is counted twice.
- Discovery: when the world model is built, co-occurrence and geometric regularities (a bed near a wall, a nightstand by a bed)
  propose relation factors; a factor is kept by model comparison (its evidence gain against its complexity), not by a threshold.

## Risks to design for
- Agents run at different rates and in different frames: two-way messages between them can oscillate. Damped updates, stamped
  messages (capture time, frame id), and convergence monitoring.
- Frame consistency: a message must carry the frame it was computed in (the stale-frame door claim in task-BD1-report.md is the
  failure mode).
- Cost: relation count grows with pairs; restrict candidates by proximity and class-pair hyperpriors.

## First steps (post-freeze)
1. Move WF1's attachment factor out of the countable engine into the room agent, and add the reverse message to the wall.
2. PE1 (one pose error per capture) recast as a shared pose factor with messages to each object.
3. One object–object relation (nightstand–bed adjacency) as a learned factor, with a synthetic test whose truth is not the factor's
   prior (rooms where the relation does not hold must not pull).
