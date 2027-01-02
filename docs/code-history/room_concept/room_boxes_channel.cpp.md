# Code comment history: `room_concept/src/room_boxes_channel.cpp`

Historical comments removed verbatim from `room_concept/src/room_boxes_channel.cpp` (base commit `b56383ace917`).

## `seed_offset_var`

Original line 16:

```cpp
    // ⚠ A ONE-SCAN HULL IS NOT KNOWN TO A CENTIMETRE. The seed used to claim sigma_flat (0.01 m)
    // for each of its four offsets, which is the precision of a wall that has been FITTED, not of a
    // box drawn round one scan of a room whose shape is still unknown. Everything that reads the
    // posterior then believed it: registration matched against the seed as if it were a measured
    // room and stamped 0.29-1.11 m of pose error in at frame 2. refit's own answer for an offset no
    // evidence has landed on is the room's own span, so that is what a seed offset gets until refit
    // replaces it. WS_REG_MAPVAR is what makes a consumer act on it.
```

## `Channel::observe`

Original line 79:

```cpp
        // ── A PROVISIONAL LAYOUT FROM THE VERY FIRST SCAN ───────────────────────────────────
        // ⚠ WITHOUT THIS THE OPENING OF EVERY RUN IS PURE DEAD RECKONING. Registration needs a
        // layout to register against, and the layout used to wait for the free-space cover — so
        // the first stretch was uncorrected odometry, and on a 36 m tour of a plain rectangle that
        // wrote the SAME TWO WALLS at several different places. Measured: the fused cloud spanned
        // 8.13 m in a 6.00 m room, with a ghost concentration of returns at x = -1.25 where no
        // wall exists and returns reaching x = +5.00 two metres past the right wall. Everything
        // downstream was then a faithful description of corrupted evidence — the layout fitted it
        // to 0.033 m, which is why no amount of re-projection or adoption judging could repair it.
        //
        // The seed does not need to be right, only PRESENT: it is the interval hull of one scan,
        // and the free-space cover replaces it through the same adoption judge as soon as there is
        // anything better (measured: hull costs 154053 nats, first real cover 10028 — adopted).
        // Its whole job is to give frame two something to register against.
```

## `Channel::reanchor`

Original line 198:

```cpp
        // ⚠ AND THE BOXES MOVE TOO. The layout frame shares the map frame's ORIGIN — fuse() only
        // rotates — so when the map origin moves, the layout origin moves with it. A corner at
        // layout coords p has map coords R(yaw)p, and after map' = R(-rot)(map - c) with
        // yaw' = yaw - rot:
        //     p' = R(-yaw')R(-rot)(R(yaw)p - c) = p - R(-yaw)c
        // a PURE TRANSLATION, which is what keeps the boxes axis-aligned through a gauge change.
        // The first version of this rotated yaw_ and moved the voxels but left the boxes behind by
        // |c| — and the cloud still held two offset copies of the room: 33.8% of cells outside,
        // 32.8% inside, against 32.28%/31.89% measured live. Moving three of the four things that
        // live in a frame is not a re-anchor.
```

## `Channel::grow_free_box`

Original line 225:

```cpp
// one sweep IS a measurement; requiring two deleted the evidence nearest the walls
```

## `Channel::refresh_free_keys`

Original line 320:

```cpp
        // ⚠ IN THE LAYOUT FRAME, like every other free set handed to rc::boxes. refit() tests these
        // cells against L.sdf(), and the layout lives rotated by yaw_ from the map; this set alone
        // was left in MAP cells, so the swept-space force (WS_FREEFORCE) pushed each face with cells
        // displaced by yaw_ x range — 0.2 m at 5 m on a 2.4 deg hall, and arbitrary on a rotated
        // random room. Every other site (fl, flc) already rotated; this one was missed.
```

## `Channel::plan_path`

Original line 412:

```cpp
        // ⚠ DENSE GRID FOR THE DURATION OF THE PLAN. The free map is a std::map, and the gain
        // term probes ~1600 neighbours per frontier cell: at O(log n) against 20000 cells that is
        // hundreds of millions of lookups per plan, and the planner did not finish inside a
        // 200-second run. The same data as a flat array of bytes makes every probe O(1); the map
        // stays the authority, this is a scratch copy.
```

Original line 427:

```cpp
        // ⚠ THREE STATES, NOT TWO. FREE (a beam went through), OCCUPIED (a return landed here)
        // and UNKNOWN (neither). Treating "not free" as "unknown" makes every WALL look like
        // unexplored space: the frontier gain then peaks against the walls, the planner sends the
        // robot at them, and — with no collision in the bench — it drives straight through and
        // explores the outdoors. Measured: at frame 700 the robot was at (3.49, 7.77) in a room
        // roughly 6 x 4 m about the origin, with the gain still climbing because outside the room
        // everything is 'unknown' for ever.
        // The occupied set is free: it is the returns this channel already fuses.
```

Original line 466:

```cpp
        // ── A CELL BEING EMPTY IS NOT THE SAME AS THE ROBOT FITTING IN IT ───────────────────
        // The planner used to route over bare free cells and hand the result to a pursuit
        // controller, so it would happily thread a body 0.46 m wide through a 0.12 m fin gap. The
        // bench has NO collision model, so nothing ever objected: measured on the apartamento hall,
        // the executed path crossed a wall on 19 of 217 legs. Plan in configuration space instead —
        // free space eroded by the robot's own radius — and a gap it cannot fit through simply
        // stops being a corridor.
        // Erosion is against KNOWN OCCUPANCY ONLY. Unknown space is not known to be an obstacle,
        // and a frontier cell is adjacent to unknown by definition, so eroding against unknown
        // would forbid approaching every frontier. This also RETIRES the ad-hoc "no occupied cell
        // within 2 cells" margin the frontier test used to carry: 2 cells was a stand-in for this.
```

Original line 508:

```cpp
        // ── THE BODY MUST ALSO FIT INSIDE THE BELIEVED ROOM (WS_PATCH / WS_MODEL_CSPACE) ──────
        // ⚠ Erosion against OCCUPIED cells alone leaks through a thin wall. The hall's fins are
        // 12 cm: grazing beams mark free cells inside them and leave gaps between their returns,
        // so the configuration space had holes, and once the robot was pressed against a fin the
        // stranded-start fallback planned over bare free space — straight up the fin. Measured:
        // every route from frame 792 ran along x ~ 0 from y 0.4 to 4.2 with its TARGET on the fin
        // line; the controller refused it (45 contacts, 58 blocked replans) and the robot stayed
        // against the fin, which kept the fallback armed. The layout already knows the fin is
        // there, so ask it too: a pose is traversable only if the body is inside the believed
        // room, sdf <= -body_radius. The escape fallback may cross the eroded margin but must
        // still stay inside the room (sdf < 0), never cross a wall.
```

Original line 545:

```cpp
        // ⚠ UNKNOWN SPACE OUTSIDE THE BELIEVED ROOM IS NOT AN EXPLORE TARGET. A 1-cell wall does
        // not seal the occupied grid: at grazing incidence 2 cm of range noise leaves gaps between
        // returns, and the free marking stops just short of the surface, so the 48 rays LEAK
        // THROUGH the walls and score the outdoors — which is unbounded. Measured on a plain
        // rectangle: gain RISING 930 -> 1212 -> 1304 over frames 500-800, so the frontier was
        // never exhausted, Explore never ended, and the refine phase, the frozen cover and the
        // Done rule have never run in any run of this planner.
        // ⚠ A HARD SIGN TEST HERE WAS MY OWN DEFECT, AND IT STOPPED THE ROBOT LOOKING.
        // The first version wrote "an unknown cell with sdf >= 0 is outside the room, so it is a
        // REFINE question, not an Explore one". That is wrong: OUTSIDE THE CURRENT BELIEF IS
        // EXACTLY WHERE A MISSING ROOM, ALCOVE OR RECESS IS. And the belief is a box COVER of swept
        // space, which EXTRAPOLATES — a box fitted to the part you saw predicts its own far corner
        // for free — so the gate declared whole unvisited regions "not room" and never sent the
        // robot to check. Measured on the apartamento hall: the robot never crossed the centreline
        // (trajectory x in [-3.24,+0.08] of a room spanning [-4.25,+4.25]), 16% of the true
        // boundary was never within line of sight of any pose, six walls were seen 0% of the time —
        // and the planner still reported the room explored, at IoU 0.977. The score was rewarding
        // EXTRAPOLATION, and the gate is what let it.
        //
        // So weight, do not gate. The probability that a cell beyond a face is still room is the
        // probability that the face is not really there — and the posterior already says how well
        // that face is known:
        //     p_room(cell) = Phi(-sdf / sigma_face),  sigma_face = sqrt(cov(k,k)) of active_face
        // A cover face with no returns carries its prior width (the room's own span), so cells
        // beyond it come out near 0.5 and stay worth visiting; a wall seen a hundred times has a
        // millimetric sigma and kills everything beyond it. Deep inside, p -> 1. No rule about
        // doors, no threshold, and the same quantity the estimator already maintains.
```

Original line 719:

```cpp
        // ⚠ THE ROBOT IS WHERE IT IS. Seed the start unconditionally — it may already be inside the
        // eroded margin (it was driven there before the erosion existed, or a wall was discovered
        // beside it), and refusing to plan from an illegal cell would simply freeze it there.
        // If the eroded grid strands it, fall back to bare free space for this one plan so it can
        // extract itself, and say so in the phase log rather than standing still silently.
```

Original line 770:

```cpp
        // A frontier is a reachable free cell with an unknown neighbour. Its gain is the unknown
        // area within the sensor horizon — what standing there would actually reveal.
        // ⚠ THE PLANNER'S HORIZON WAS 4 m IN ROOMS UP TO 9 m ACROSS, AND THE SENSOR HAS NO RANGE
        // CAP AT ALL (the bench ray-casts to the nearest wall, unlimited; the real LiDAR reaches
        // far past any room). So the gain evaluation could not see — could not even represent —
        // information more than 4 m away, while a single scan from where the robot stood already
        // measured the whole room. That is a planner that cannot value what its own sensor is
        // about to give it, and it is a candidate cause of coverage sitting at 86% of boundary
        // while IoU read 0.947.
        // WS_HORIZON overrides it so the effect can be measured rather than argued about.
```

Original line 791:

```cpp
        // ── CLUSTER THE FRONTIER FIRST ──────────────────────────────────────────────────────
        // Ray-casting the visible gain costs 48 bearings x 80 steps, and there are THOUSANDS of
        // frontier cells: evaluating each one took the run past 400 seconds without finishing.
        // Adjacent frontier cells are the same opening anyway — ranking them individually is both
        // wasteful and worse, because it picks an arbitrary cell of a large opening instead of its
        // middle. Group them into connected clusters and evaluate one representative each, which
        // is what frontier-based exploration has always done.
```

Original line 808:

```cpp
            // the body-radius erosion has replaced the old hand-picked "no occupied cell within
            // 2 cells" margin; a cell the robot fits in is a cell it may stand in
```

Original line 898:

```cpp
        // ⚠ THE POSE SIGMA OF A PREDICTED RETURN DEPENDS ON ITS RANGE, NOT ON THE SCAN'S WORST
        // POINT. Using `last_sigma_` (the scan-wide MAXIMUM) as the sigma the robot would capture
        // every predicted return at made the prediction DEGENERATE: a return only informs an offset
        // if its sigma beats the cell's stored `smin`, and a scan maximum almost never does, so the
        // predicted gain came out ZERO for most viewpoints (measured: median predicted dH = 0.0
        // over 118 replans) and G(v) collapsed to coverage-minus-distance.
        // The honest figure is the one observe() computes per point: translation plus the lever arm
        // of the heading error AT THAT RANGE. The heading the robot will arrive with is unknown, so
        // take the heading-independent part — |J_theta| = |q|, and the cross term averages out over
        // approach directions — which is exact for the trace and drops one small term.
```

Original line 920:

```cpp
            // ⚠ CREDIT WHAT A VIEWPOINT COULD RESOLVE, NOT WHAT IT CAN SEE. The first version
            // added a face's whole misfit if any ray reached it, so a wall visible across an open
            // hall paid the same from 8 m as from 1 m — the robot already collected every misfit
            // from where it stood, approaching bought nothing, and lambda*d made standing still
            // strictly better. That is why it never went to the high-residual walls.
            // A misfit is resolved by RETURNS, and the information a return carries about a face
            // offset is cos^2(incidence)/sigma_eff^2. Normalised against the best a sensor could
            // ever do on that face (square on, at zero range) it is a fraction in (0,1] — so a
            // viewpoint claims the share of the misfit it could actually clear up, and getting
            // closer and squarer is worth more. No new constant: both halves are the estimator's.
```

Original line 1007:

```cpp
            // What standing here would put a pair of eyes on, of the model's unexplained residual.
            // ⚠ WS_PATCH DROPS IT. Measured on the hall: from replan ~28 the argmax was the cell the
            // robot already stood in, on 300-1000 nats of misfit that never fell — the gauge
            // rotation's linear trend along the walls, which no viewpoint and no box edit can
            // explain. A term with no reachable zero PARKS the robot (54 of 106 replans chose a
            // viewpoint < 0.5 m away). Its successor is the value of grow()'s pending edits.
```

Original line 1024:

```cpp
        // ── ONE OBJECTIVE, ONE CANDIDATE SET, NO PHASES ─────────────────────────────────────
        // ⚠ THE SCORE HAD THE RIGHT TERMS AND THE WRONG GEOGRAPHY. G(v) was only ever evaluated at
        // FRONTIER cluster representatives, and once the frontier emptied, at cells 0.7-2.6 m from
        // the single WORST-VARIANCE face. So the residual term was in the score but never in the
        // CHOICE OF WHERE TO LOOK: a wall carrying 300 nats of unexplained residual was never
        // anchored on unless it also happened to have the widest posterior. Measured on the hall,
        // the misfit total sat at 1000-1800 nats across 30 faces while the robot stayed in one
        // quadrant and 14% of the boundary was never seen.
        // So offer the objective every place the robot could stand. The candidate set is the
        // reachable free cells on a coarse stride — 0.20 m, five times the grid, which is finer
        // than the body is wide, so no distinct standing place is skipped — and the argmax over
        // G(v) decides. Coverage, precision and residual then compete on geography as well as on
        // value, and Explore/Refine stop being separate machines: the phase label is only a
        // readout of which term won.
```

Original line 1055:

```cpp
            // ⚠ COUNT WHAT A SCAN WOULD ACTUALLY SEE, NOT WHAT IS NEARBY. Counting every unknown
            // cell in a disc includes the INSIDES OF WALLS — sealed behind occupied cells, never
            // observable from anywhere. That leaves a permanent floor of unreachable reward: the
            // gain plateaued at ~227 cells and never fell to zero, so the frontier was never
            // "exhausted", Explore never ended, and the refine and consolidation phases never ran
            // at all. The robot kept exploring for information it could not obtain.
            // A ray stops at the first occupied cell, exactly as a beam does.
            // Expected unknown ROOM cells revealed: each unknown cell counts its probability of
            // being room, so a cell just beyond a poorly-known face counts ~0.5 and one beyond a
            // wall seen a hundred times counts ~0.
```

Original line 1102:

```cpp
                // ── WS_PATCH: THE INFORMATION IS ONLY COLLECTED IF THE BODY GETS THERE ────────
                // ⚠ Measured on the hall: with the corridor finally attractive, the argmax was a
                // cell INSIDE the 0.45 m dent — nearest and squarest to its unseen walls — for a
                // 0.46 m robot, with the dent's walls known only from 6 m away and the frame still
                // ~2 deg off. The controller could not reach it, turned back, and spent the budget
                // on a second unreachable sliver in the bottom wall (25 contacts).
                // The expected gain of choosing v is P(the body fits at v) x I(v). Whether it fits
                // is a statement about the walls around v, and those are known to the nearest
                // patch's own sigma:  P_fit = Phi((-sdf(v) - r) / sigma_patch). Beside a measured
                // wall that is ~1; in a slot whose walls were seen from afar it is small, so a
                // viewpoint with margin that LOOKS INTO the slot wins instead of one inside it.
                // The price of driving is paid either way, so it is not discounted.
```

Original line 1152:

```cpp
            // ── THE WORST FACE IS THE ONE WITH THE WIDEST POSTERIOR, NOT THE LEAST FLOOR ───────
            // ⚠ This block used to sum cos^2(incidence)/range^2 over the free cells the robot
            // could STAND IN, and call that the face's information. That is the available VANTAGE,
            // a property of the floor plan: the "worst face" came out as the face with the least
            // open space in front of it, standing there could not change the number, and Refine
            // could therefore never converge — it re-elected the same face for ever.
            // refit() now KEEPS the posterior it always computed (the normal equations are
            // diagonal, so var(offset) = 1/H and it was being thrown away), so the estimand is
            // available directly: read it. The face to go and look at is the one whose OFFSET the
            // data constrains least, which is the definition of the quantity Refine drives down.
```

Original line 1178:

```cpp
            // ── THE CANDIDATES ARE THE OFFSETS THE EVIDENCE ACTUALLY LANDS ON ──────────────────
            // ⚠ A BOX FACE IS NOT A WALL, AND AN OFFSET IS NOT ALWAYS A PARAMETER.
            //   · Where two positive boxes abut, the shared face is an INTERNAL SEAM, strictly
            //     inside the union: no return can land on it.
            //   · Where two boxes share a wall, the two coincident offsets describe ONE surface;
            //     active_face() gives every return on it to one of them, so the other is redundant
            //     BY CONSTRUCTION.
            // Both cases leave H = 0, so refit honestly hands the offset its prior — sigma = the
            // room's own span — and a posterior-ranked Refine elects that phantom on every replan
            // and drives at a surface it can never improve. MEASURED before this: room idx 1 sat
            // in `refine` to the frame cap with wsig = 9.53 m (= span) on three of twelve offsets,
            // one of which was the coincident copy of the room's left wall — a wall known to 3 mm.
            // So do not enumerate box faces at all. Walk the region BOUNDARY, ask the estimator's
            // own attribution rule which offset each patch of it belongs to, and let the buckets
            // that come back be the candidates. A seam contributes no boundary samples and a
            // redundant offset is never attributed, so neither can be elected; every candidate is
            // a patch of real wall together with the parameter a look at it would sharpen.
```

Original line 1220:

```cpp
            // ── AN OFFSET WITH NO SENSITIVITY CANNOT BE LEARNT FROM ANYWHERE ───────────────────
            // ⚠ ATTRIBUTION IS NOT ENOUGH, AND THIS IS THE ONE THAT COST THE MOST TO FIND.
            // Room idx 1, offset 0 = box 0's lo.x = the room's LEFT WALL: 214 condensed cloud
            // points attributed to it by active_face(), and a posterior still sitting exactly at
            // refit's prior (sigma = 9.53 m = the room's span). refit and the planner disagreeing
            // about the same layout and the same cloud IS the evidence: when two positive boxes
            // share a wall, `Layout::sdf` takes a MIN over boxes, so perturbing one of the two
            // coincident offsets leaves the min — and every residual — untouched. Its Jacobian is
            // identically zero, refit's own `abs(jk) < 1e-4` test drops every one of those 214
            // points, and no viewpoint in the world can inform it. The posterior is not broken; it
            // is telling the truth about a DEGENERATE PARAMETERISATION.
            // So ask the estimator's question: does moving this offset move the boundary where its
            // own returns are? If not, the wall is being carried by the other copy and there is
            // nothing here to refine. (The underlying degeneracy — two free offsets for one
            // surface, where the design already has `attach` to tie them — is the estimator's to
            // fix; the planner must not chase it either way.)
```

Original line 1284:

```cpp
            // ── WHEN IS THERE NOTHING LEFT TO LEARN ABOUT SHAPE? ────────────────────────────
            // Split the uncertainty on a wall's offset into what looking can change and what it
            // cannot. refit's 1/H is the REDUCIBLE part: it shrinks with every fresh view. The
            // wall's own flatness, sigma_flat, is COMMON-MODE — every return on that surface
            // shares it (the same correlated-evidence argument the proposal likelihood already
            // marginalises by Woodbury), so no number of visits reduces it. Refine stops when the
            // part it can still buy has fallen below the part it can never buy: at
            // 1/H <= sigma_flat^2 the next drive moves the belief about that wall by less than
            // the wall's own scatter. A physical constant of the generative model compared
            // against the posterior — not a stopping bar invented here.
            // ⚠ 1/H IS OPTIMISTIC ON ITS OWN: refit's normal equations are diagonal and carry no
            // common mode, so a well-seen face reports 1.6-2.1 mm on room idx 0, far under the
            // 10 mm flatness. That is why the comparison must be this way round — it asks whether
            // the REDUCIBLE part has become negligible, and never claims the wall is known to
            // 2 mm.
            // ⚠ Before this, Refine had NO exit: the viewpoint search below almost always
            // succeeds, so `Done` was reachable only on an empty layout and every run of this
            // planner ended at the frame cap.
            // Under one objective the sigma bar is redundant AND wrong: evidence per face is
            // capped by the face's LENGTH in voxels, so `1/H <= sigma_flat^2` is unreachable on a
            // short face however long the robot looks at it — measured, the worst face plateaus at
            // 11-15 mm against a 10 mm bar and never crosses. G(v) <= 0 asks the question the bar
            // was trying to ask ("is there anything left worth driving to?") in a currency that
            // does not depend on which face happens to be shortest.
```

Original line 1310:

```cpp
            // Stand square to it, at about 1.3 m — the standoff the fixed tour happens to use, and
            // the range where cos^2/range^2 is large without the wall filling the scan.
            // ⚠ THE VIEWPOINT MUST BE INSIDE THE ROOM. This loop ranges over every reachable free
            // cell, and free space is not confined to the layout: a beam that slips between two
            // returns sweeps the outdoors, and standing out there is square to the wall's OUTER
            // face at a perfectly good range. Measured (room idx 0, 6.8 x 4.0 m): the robot walked
            // monotonically out to 11.5 m from its start and spent the whole run outside, in BOTH
            // the old vantage-based refine and the posterior-based one. The layout is the robot's
            // own statement of where the room is; a viewpoint it does not contain is not a
            // viewpoint. Same SDF sign test as the frontier gain, same justification.
```

Original line 1377:

```cpp
        // ── THIN THE PATH, BUT NEVER ACROSS SOMETHING THE PATH WENT AROUND ──────────────────
        // ⚠ THE OLD COMMENT HERE WAS FALSE. It claimed "the straight legs between waypoints stay
        // inside free space because the cells they join do" — true only for walls THICKER than the
        // stride. The BFS path is 4-connected over free cells, so it cannot cross a wall; decimating
        // it to a waypoint every 0.4 m then reconnects the survivors with chords that cut straight
        // through anything thinner. The apartamento hall has two 0.12 m fins and a 0.062 m edge:
        // measured, 19 of 217 executed legs crossed a wall, and the drawn trajectory ran through
        // both fins. It is not the controller and not the frame — it is this decimation.
        // So pull the string instead: extend a leg while every cell under it is FREE, and plant a
        // waypoint at the last cell for which that held. Legs come out longer than 0.4 m in open
        // space and as short as a cell around a fin, which is the right behaviour in both places,
        // and the constraint is a validity test rather than a tuned spacing.
```

## `Channel::reproject`

Original line 1468:

```cpp
                // ⚠ PER POINT, NOT PER SCAN. This used to weight every point of the keyframe by
                // kf.sigma — the scan's WORST point — and stamp that on `smin`, so the near returns
                // that carry the geometry were charged the far returns' lever arm. Same formula as
                // the live fold, same helper, so the rebuild cannot disagree with it.
```

## `Channel::snap_coplanar`

Original line 1500:

```cpp
        // ── TWO FACES CLOSER THAN THE MEASUREMENT PRECISION ARE THE SAME WALL ───────────────
        // A cover assembled from many rectangles leaves their shared faces differing by fractions
        // of a cell, and Layout::polygon() faithfully traces every one of those steps: the region
        // scored IoU 0.926 while the published outline carried 196 vertices against a true 32.
        // Those are not 196 walls, they are ~32 walls and a staircase of quantisation.
        // Clustering the offsets at the precision the data actually supports is the same operation
        // wall_map calls merge_indistinguishable, and the tolerance is MEASURED (the current wall
        // residual, floored at the sensor) rather than chosen.
```

Original line 1509:

```cpp
        // ⚠ THE TOLERANCE IS THE GRID, NOT THE RESIDUAL. The staircase being removed here is a
        // QUANTISATION artefact of the cover, so the scale that defines it is the cell. Reading
        // the measured residual instead looked more principled and was not: that residual was
        // 0.946 m on this run, so "faces closer than the data can distinguish" became "faces
        // within a metre", and a 60-box layout collapsed to 3 boxes and 8 vertices with IoU
        // 0.609 -> 0.485. ★ A self-referential tolerance is only ever as good as the statistic it
        // reads, and this one was reading a number that was itself the symptom.
```

## `Channel::rebuild_from_free`

Original line 1566:

```cpp
        // Recompute only when the free set has grown by more than a twentieth since last time, or
        // when there is no layout yet. Nothing is lost: an unchanged cover would be recomputed to
        // the same answer.
        // ⚠ THE COVER IS THE ONLY THING TRACKING EXPLORATION NOW, so it must follow it closely.
        // At a twentieth it lagged badly: the layout stayed at whatever the robot had seen early,
        // registration ran against a region much smaller than the room, and the pose drifted to
        // 1.93 m with the gauge 9.9 degrees out. A hundredth costs more rebuilds and keeps the
        // reference honest.
```

Original line 1577:

```cpp
        // ⚠ ONE SWEEP IS ALREADY A MEASUREMENT. Requiring two was my own invention, and in a
        // large apartment traversed once it removed most of the evidence near the walls: the cover
        // then sat ~1 m inside them (rms 1.157 m) and the room came out at IoU 0.224. A cell a
        // beam passed through is free; how many beams is a matter of confidence, not of fact, and
        // confidence belongs in the weighting, not in a count.
        // ⚠ THE COVER MUST BE BUILT IN THE LAYOUT FRAME (WS_COVER_LAYOUT). The rectangles below are
        // axis-aligned in whatever grid F is on. Built on the MAP grid and then rotated by yaw_ (by
        // taking the bounding box of the rotated corners), every box the cover proposes is aligned
        // with the MAP axes: at any yaw_ != 0 it staircases against the room, and the adoption judge
        // rewards yaw_ = 0, where it fits exactly. Registration and reproject() then drag the poses
        // onto it. Measured on the hall with the likelihood gauge: the frame settled at 0.000 +- 0.005
        // deg in two runs while the true walls are at +0.871 — an attractor at the grid, not an
        // estimate. So sample F on the LAYOUT grid: each layout cell asks the map whether its centre
        // was swept (pull, not push — pushing rotated cells onto a new grid leaves aliasing holes).
```

Original line 1625:

```cpp
        // ⚠ THE COVER'S RECTANGLE BUDGET IS WHY THE REGION SPLITS. 24 was enough for a simple room
        // and not for a 32-vertex apartment: measured on the hall, the loop hits the cap and leaves
        // 9% of free cells uncovered (3% in the run that works), and the uncovered strip is the one
        // that joins the two halves, which `polygon()` then publishes as one. It is a COMPUTE budget,
        // not a model statement — MDL already refuses a box that does not pay for itself, so the cap
        // only decides how many proposals the greedy loop may make before giving up.
```

Original line 1686:

```cpp
        // ── MERGE. A greedy cover is not a decomposition. ───────────────────────────────────
        // Picking maximal rectangles by area gain leaves the region correct but shredded: 45 boxes
        // and 196 published vertices for a 32-vertex hall. Two boxes may be replaced by their
        // bounding box IFF that bbox contains no non-free cell — the region is then IDENTICAL and
        // the description is shorter, so there is nothing to trade off and no constant to pick.
        // Run to a fixed point, then drop any box the others already cover.
```

Original line 1738:

```cpp
        // ── ONE WRITER. THE COVER PROPOSES; mdl_cost DECIDES. ───────────────────────────────
        // The cover appended with a zero-tolerance geometric rule while simplify() deleted with a
        // priced MDL rule, so the two disagreed about every fringe cell and oscillated for ever:
        // 199 boxes removed on one run while the count still climbed. Two writers, two objectives,
        // one state. Now the cover builds a COMPLETE candidate — the boxes it would make plus the
        // ones already believed — and the candidate is adopted only if it costs fewer nats than
        // the incumbent. That is the trial-adoption judge that worked in the previous
        // representation (b83b4f3), and it makes oscillation impossible: nothing is written unless
        // the total goes down.
```

Original line 1765:

```cpp
        // ⚠ A COMPLETE RIVAL DESCRIPTION, NOT AN ADDENDUM. Building the candidate as
        // `incumbent + new boxes` makes it strictly larger and therefore strictly more expensive,
        // so after the first adoption every later proposal is rejected for ever. Measured on a
        // plain rectangle: adopt 8 boxes, simplify to 3, then reject 11/11/14/18/17-box candidates
        // in turn — leaving a 3-box layout over part of the room, a registration with almost
        // nothing to register against, and a pose 1.915 m out.
        // A trial-adoption judge needs two COMPLETE descriptions of the same evidence.
```

Original line 1825:

```cpp
            // ── A ROOM IS ONE REGION, AND THE JUDGE NEVER SAID SO (WS_CONNECTED) ───────────────
            // ⚠ Measured on the hall from one start: the adopted cover was TWO components 0.07 m
            // apart at the fin passage, and `polygon()` walks ONE loop from the lowest-left inside
            // cell, so 27.92 of 56.98 m2 never reached the published outline — 31.83 m2 published
            // for a 60.41 m2 room, IoU 0.522, with the pose and the gauge both healthy. The layout
            // was right and the publication silently dropped half of it. The greedy cover is capped
            // at 24 rectangles and left 9% of free cells uncovered (3% in the run that works),
            // including the strip that joins the halves; the comment above claims boxes are
            // filtered to keep the region connected, and that filter does not exist.
            // The model already says a room is Manhattan, CLOSED and SIMPLY CONNECTED. mdl_cost
            // never encoded it, so a two-apartment description competed on likelihood alone and
            // won. Refusing it is not a threshold: it is the model's own statement.
            // ⚠ REFUSE THE SPLIT, NOT THE PROGRESS. Refusing every disconnected candidate also
            // refuses IMPROVEMENTS to a layout that is already split, and then the incumbent — the
            // worse description — survives: measured over 50 rooms, outright rejection costs the
            // mean 0.969 -> 0.956 and the worst room 0.901 -> 0.772 while the hall gains
            // (mean 0.887 -> 0.917, worst 0.473 -> 0.705). The invariant is that a room is ONE
            // region; a candidate may not make the layout MORE broken than it already is.
            // ── OR PRICE IT, IN THE CURRENCY EVERYTHING ELSE IS PRICED IN ──────────────────────
            // A flat refusal is the only decision in this estimator not made in nats, and it shows:
            // it wins the apartment and loses the simple rooms' tail. One extra region costs what a
            // region costs — 4*log(span/sigma), a box's own code length — so a split that explains
            // the returns better than one region plus that price is still allowed to win.
```

Original line 1885:

```cpp
        // ⚠ DISCARD THE GAUGE VOTES TAKEN AGAINST THE PROVISIONAL HULL. The seed exists so that
        // registration has SOMETHING from frame one, and it works — but it is one scan's interval
        // hull, so the poses it corrects are biased, and those poses feed the Manhattan vote
        // (seg_phi + pose.z()). Kept, they sit in the accumulator for ever: measured, the gauge
        // came out 2-3 degrees off across the featured rooms, which at 6 m misplaces the ends by
        // 0.3 m and costs ~0.03 of IoU while rms stays at 0.019 — a perfect fit in a tilted frame.
        // The first adopted cover is the first reference worth voting against, so the vote starts
        // there.
```

Original line 1936:

```cpp
        // ⚠ DO NOT RESET THE POSTERIOR HERE. refit() computes it (1/H per offset) and this line
        // used to throw it away on every rebuild, every simplify and every seed — five sites. An
        // estimator that resets its own covariance has no memory of what it knows.
```

## `Channel::polygon`

Original line 1989:

```cpp
        // ⚠ PUBLISHING LESS THAN THE LAYOUT MUST BE LOUD. Layout::polygon() traces ONE closed loop
        // from the lowest-left inside cell, so if the region ever falls into two components it
        // publishes one of them and says nothing: measured, 31.83 m2 of a 56.98 m2 layout, with no
        // consumer able to tell. Warn once per occurrence; the adoption judge (WS_CONNECTED) is what
        // prevents it, this is the check that it worked.
```

## `Channel::fit_gauge_ml`

Original line 2011:

```cpp
    // ── THE GAUGE IS A PARAMETER OF THE GENERATIVE MODEL, SO FIT IT BY ITS LIKELIHOOD ───────
    // ⚠ The vote (seg_phi + pose.z(), quadrupled, weighted by segment length, never forgotten) is
    // an ESTIMATE OF WALL DIRECTIONS, not of the frame that best explains the returns: short
    // oblique fragments at fin ends and door jambs vote with their length, and pose.z() is
    // registered against a layout already drawn at the current yaw — positive feedback. Measured on
    // the hall the frame lands 0.5-3.6 deg off from run to run while pose error stays 0.03-0.05 m:
    // the RETURNS are in the right place and the BOX FRAME is tilted against them, which is also
    // the linear misfit trend along every long wall.
    // So once a layout exists, ask the model: rotate the fused returns about their centroid by -d,
    // score them with the layout's own cost (code + negative marginal log-likelihood; the code is
    // constant in d, so this is maximum likelihood), and take the best d. Rotating the evidence by
    // -d is rotating the layout by +d about the same point; in the layout frame that is
    //     yaw' = yaw + d,   every box translated by  R(-yaw-d) c - R(-yaw) c
    // so the boxes stay axis-aligned and the room turns about c instead of about the map origin.
    // Golden section over one degree either side per call: a search bracket, not a gate — the next
    // structure step searches again from wherever this one landed.
```

Original line 2043:

```cpp
        // ⚠ DO NOT RE-VOXELISE ALREADY-VOXELISED EVIDENCE. These points are vmap_ centroids — one
        // per MAP cell, already condensed. mdl_cost() condenses again on a grid in the frame of the
        // points it is given, i.e. the LAYOUT grid: at yaw_ + d = 0 the two grids coincide and no
        // point merges, at any other angle some do, so fewer points are scored and the likelihood
        // falls. That put a spurious maximum exactly on the map axes — measured, the fit settled at
        // 0.000 +- 0.005 deg in every run while the true walls are at +0.871. A sub-millimetre cell
        // makes the second condense the identity; nothing else in the cost reads the cell.
```

## `Channel::open_csv`

Original line 2128:

```cpp
        // bw,bh are the FIRST BOX's own width and height, in the LAYOUT frame, where a box is
        // axis-aligned by construction and the two numbers therefore mean something. w,h are the
        // map-frame polygon's bounding box and are kept only for the viewer's sake.
        // ⚠ THESE DIFFER WHENEVER THE GAUGE IS NON-ZERO, and quoting the wrong pair is how a
        // 6.00 x 4.00 room tilted 17.56 deg got reported as 6.76 x 5.58 with an area of 37.71 m2.
        // A bounding box is not a measurement of the thing it bounds.
```

## `Channel::step`

Original line 2150:

```cpp
        // ── ADOPT THE VOTED GAUGE ────────────────────────────────────────────────────────────
        // Circular mean on the quadrupled angle, then back to a quarter-turn. The representative
        // is chosen NEAREST THE INCUMBENT among the four, which is not a tie-break rule but the
        // statement that the four are the same frame: picking the near one keeps the published
        // polygon continuous instead of letting it snap 90 degrees between frames.
        // WS_GAUGE_FREEZE: the vote accumulates seg_phi + pose.z() for ever, and pose.z() is
        // registered against a layout already drawn at the current yaw — positive feedback,
        // measured climbing monotonically (-0.51 -> +2.46 deg against a true +0.87). Once a cover
        // exists the frame IS the gauge, so stop re-voting it.
```

Original line 2170:

```cpp
        // CONSTRUCT from free space. Cheap, deterministic, and it replaces both the hull seed and
        // most of what grow() was being asked to repair.
        // ⚠ THE COVER IS THE CONSTRUCTION; grow() MUST NOT SECOND-GUESS IT.
        // rebuild_from_free() is throttled to fire only when the free set has grown materially, and
        // the first version let step() fall through to refit+grow on every other call. grow() then
        // re-fragmented exactly what the cover had just built: the cover produced ~18 boxes and
        // grow() admitted 27 more on top, for 45 boxes and 196 published vertices on a 32-vertex
        // hall. Incremental refinement is the COVER being rebuilt as free space grows — that is
        // what makes this incremental — not a second mechanism editing its output.
        // ⚠ CALL IT, THEN TEST. `have_cover_ or rebuild_from_free()` SHORT-CIRCUITS: once the
        // cover existed the rebuild was never invoked again, so the layout froze at whatever the
        // robot had seen in its first few metres and three successive fixes to the rebuild changed
        // nothing at all. Bit-identical output across substantive edits is not a null result — it
        // says the edited code is not on the path.
        // ⚠ COVERAGE AND CONSOLIDATION ARE DIFFERENT ACTIVITIES, AND INTERLEAVING THEM COSTS THE
        // MAP. While the robot is still discovering space the cover is extended again and again,
        // and refit/simplify never work a stable layout: under exploration the room went from
        // 6 boxes and 0.082 m of residual to 15 boxes and 0.364 m, while the pose stayed healthy
        // at 0.19 m — the map fell apart, not the localisation.
        // The fixed tour gets this for free: free space plateaus after one lap and the SECOND lap
        // is pure consolidation. So once the planner stops exploring, the region stops growing and
        // the remaining effort goes into fitting and simplifying what is already there.
```

Original line 2213:

```cpp
            // ⚠ REPAIR IS NOT CONDITIONAL ON ADOPTION. reproject() used to fire only when a new
            // cover was adopted — so the case that most needs repair could never reach it. A plain
            // rectangle drifts 2 m on odometry BEFORE any layout exists (registration needs a
            // layout to register against), so the first cover is adopted already 7.99 m wide in a
            // 6.00 m room, and from then on every fresh candidate is correctly rejected because
            // the incumbent fits the smeared evidence well. The map was wrong and self-consistent,
            // and nothing was allowed to touch it: y came out 4.01 against a true 4.00 while x came
            // out 7.99 against 6.00, which is the 1.99 m pose error written into the geometry.
            // Re-registering the keyframes against the layout and rebuilding the occupancy from
            // the corrected poses is what pulls the early, pre-layout frames back into agreement.
```

Original line 2302:

```cpp
        // OPTIMISE, THEN LOOK FOR WHAT IS LEFT. Structure is only ever asked to explain a residual
        // the continuous parameters have already been given every chance to remove. Reversing these
        // two is what produced four 0.12-m slivers lying along the walls of a room that had none.
        // The loop bound is the parameter budget, not a threshold.
```


---

# Contradicting comments corrected (from commit `7da09da1`)

Line 1107 (at `7da09da1`):

```cpp
            // Stand square to it, at about 1.3 m.
```

Line 1461 (at `7da09da1`):

```cpp
        // Into the layout frame, and keep only boxes that touch the growing union so the region
        // stays connected — a detached box would be a second apartment.
```

