# Live A/B tours: today's camera config vs faces off + complement off (12-23/24)

Owner 12-23: "Two tours: current, then new". Both tours ran in Webots, world threerooms-piso-living, start D04, the same scripted legs
(room_2, room_3, room_1), pass 1, and the same pinned binaries (live-bins/vi-6f07395c-mc; countable_concept = e7426605 sources).
- **A (tourEN):** today's config. The sofa runs on face terms; every other countable agent runs the point term plus the complement.
- **B (tourEO):** `FaceObservations = false` and `MaskComplement = false` in all 8 object agents. This is the only difference; see
  crossing/tourEN_EO_config.diff.

Scoring: crossing/tourEN_EO_score.sh, applied to the live track logs against Webots truth. The verbatim output is in `.score.txt`.

## Caveats (read first)
- **A completed 1 of 3 legs.** The controller reported `cross_unreachable` on the room_3 crossing (the known unreachable-target
  issue). B completed 3 of 3. Room_3 objects (toilet, round table) were therefore seen only in B. The paired table below covers the
  objects matched in both tours.
- **One run per arm.** Earlier tour pairs differed by 0.05–0.3 m per object between runs, so single paired deltas of a few cm are
  within noise. Only consistent signs and the large sofa change carry weight.
- **The sofa yaw is about π/2 off modulo π in both arms.** That is a convention or axis-swap question in the scorer (its yaw
  convention is unchecked), not an A/B effect.

## Sofa (SOFA_0), last measured row of the agent's main instance

| | position error | footprint dims error (small / large) |
|---|---|---|
| A sofa_3 (69 updates) | 13.6 cm | −21.6 / −18.7 cm |
| B sofa_5 (102 updates) | 3.5 cm | −9.0 / −3.7 cm |

The armchair is still seen as "sofa" and born several times in both arms. There is no armchair agent.

## Objects matched in both tours (B − A; negative = B better), final values

| object | position | depth | size |
|---|---|---|---|
| fridge | −6.8 cm | −7.7 cm | −4.3 cm |
| bed | +0.7 cm | −2.7 cm | −8.7 cm |
| chairs (4) | −5.2 cm mean | +1.0 cm | −5.7 cm |
| nightstands (2) | +0.9 cm | +0.4 cm | −1.0 cm |
| hood | +12.0 cm | +0.5 cm | −1.0 cm |

## Births
Phantom objects: A had 9 (3 nightstands, 5 tables, 1 hood); B had 4 (2 chairs, 2 tables).

## Reading
B is better or equal on almost every matched object. The clearest changes are the sofa (position 13.6 → 3.5 cm, dims −22/−19 →
−9/−4 cm), the fridge (−7 cm), fewer phantoms, and smaller size errors on the bed and chairs. Two things do not move: the hood's
final position is worse in B (+12 cm), and the nightstands are unchanged.

This agrees with the corrected replay (results/2026-12-23-complement-faces-off.md): the complement never helped, and the face term
pulls the sofa. It is one run per arm, with A cut short, so it is evidence, not proof. A repeat of each arm on the same route
would turn it into a measurement.
