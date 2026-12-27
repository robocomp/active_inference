# Why the class factor deleted good objects in one update

Data: the 122 chair, sofa, hood and table recordings of tours ER, ES, ET and EU (10,053 updates), replayed through the engine.
The unmodified replay equals the live run in all of them. "Class removal" here means a converged update with log 4 + Λ < 0, on the size
evidence alone (no cardinality or exclusion).

## Cause 1: a sensor offset took an extent through zero

Each channel measures the object's state plus that sensor's shared offset, θ + B b. The rule "extents > 0" was applied to θ only. In 5
recordings the LiDAR's offset took the depth or width it read below 0:

| recording | object extent | extent the LiDAR read | yaw gradient |
|---|---|---|---|
| ES chair_322 | 0.43 m | −0.20 m | 7e14 |
| ET table_66 | 0.57 m | −0.008 m | 2e14 |
| EU chair_320 | 0.49 m | −0.006 m | 4e13 |
| EU sofa_4 | 1.08 m | −0.077 m | 1e15 |
| EU sofa_6 | 0.79 m | −0.025 m | 3e14 |

The beam's gradient is undefined there. The move statistic read it as a jump of 1e8 to 1e11 m, the learned size volatility became
e^33 to e^42 m² per period, and the next predict put the size back at the class prior while the mean stayed.

Fix: a solver step is refused if any measuring channel's state leaves the support, as it already was for θ. No new constant.

## Cause 2: a capped update keeps the mean but not the information

When the solver stops at its iteration cap, the engine keeps the size it reached and reports the prior's spread. The size summary
divides the class prior out of the next posterior, so that move read as data of almost no precision.

Fix: the change a capped update makes is booked as not data. It changes the class evidence only; every size estimate is identical.

## Replay

| | merged | cause 1 fixed | both fixed |
|---|---|---|---|
| recordings with a volatility runaway | 5 | 0 | 0 |
| recordings with a class removal | 24 | 20 | 11 |
| lowest Λ | −138 | −2182 | −23 |

- Of tourEU's five false removals, four are gone (chair_320, chair_321, sofa_4, sofa_6). hood_29 stays (−5.5, its second update).
- One recording gains a removal: EU sofa_3, at its second update (−12.6).
- The phantom bed_30 is still removed at its first update. The other 31 bed, nightstand, refrigerator and toilet recordings keep
  their verdict; toilet_14 is negative before and after.

## Limits

- Replay feeds the frames that were recorded; which detections an object receives does not react to its new state.
- 46 of the 122 trajectories change with fix 1, because refusing such steps changes the path of the solve. Accuracy against ground
  truth was not scored.
- Which of the 11 remaining are real objects was not labelled. Most are in an object's first updates and imply an impossible size, the
  weakness of dividing Gaussians.
- Not run live.

## Tests

- `class_flip_replay_test` (two recorded runaways) fails on the merged engine and passes with both fixes.
- countable suite 109/114; the five failures are the ones already failing before (class_mixup_armchair, motion_weight_spin,
  motion_weight_rho0, pmb_calibration, instability_sigma_parked). ai_belief suite 18/18.
