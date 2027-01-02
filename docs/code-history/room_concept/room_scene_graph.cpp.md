# Code history: `room_concept/src/room_scene_graph.cpp`

Comments moved verbatim from `room_concept/src/room_scene_graph.cpp` (base `b56383ace917`).

## `kOwnIntentions`

<!-- original line 52 -->
> The intentions THIS agent produces (one node each). Every other node hung from a room by has_intention
> belongs to another producer and is never deleted here (trace S2).

## `node_is_object_class`

<!-- original line 56 -->
> A furniture concept node now lives as a generic type()=="object" node whose class is carried in the
> object_subtype string attribute; its NAME prefix (table_*, chair_*, …) is unchanged. Match either, so a
> producer that publishes only the name (or only the subtype) is still recognised as that class.

## `RoomSceneGraph::update`

<!-- original line 216 -->
> ── START-UP PROTO-ROOM: the room exists from the first second of an estimation run ─────────────
> Born here, on the localiser thread, the first time an estimating agent has no room — ALWAYS, even if
> the layout is already "publishable" (2026-10-09: it was, on the very first update of a run, and the
> ordinary path created a surveyed-looking room with no exploration at all). Promotion, not birth, waits
> for the layout: map_ready AND the explorer's `finished`.

<!-- original line 236 -->
> Estimate mode: the SDF stability constants were fitted to a GIVEN layout of THIS apartment;
> while walls are landmarks the scan also contains other rooms through the doorways, so the
> median |SDF| never passes them (measured live: 0.55 m vs a 0.076 gate ⇒ publication deadlock).
> The polygon's own publishability (every corner sharp) is the shape gate — map_ready carries
> it — leaving pose confidence as the stability question here.
> ── A FROZEN LAYOUT IS A GIVEN LAYOUT, AND IS TESTED AS ONE ──────────────────────────────────
> The estimate-mode branch below exists because while the walls are still landmarks the scan also
> contains other rooms through the doorways, so median |SDF| never passes a gate fitted to a
> GIVEN layout of this apartment. Once the layout is frozen that reason is gone: the shape has
> stopped changing, the scan is being compared against a fixed room, and the given-mode test is
> the applicable one. Using it here is a unification, not a new constant.
> It also fixes a real deadlock. Estimate mode tested pose confidence ALONE, against
> STABLE_COV_TT_MAX = 0.001 — a value calibrated in Given mode, where the config records it as
> "already passes 100%". Measured live on a correct, frozen 5.99 x 4.02 m room: cov_tt ran
> 0.0013 .. 0.0075, mean 0.0046, i.e. 4.6x over the gate on every frame. stable_frames_ therefore
> never left 0, the room node was never created, the UI never reported the room as stabilised and
> no consumer downstream of that node ever engaged — while the layout itself was correct to
> within 40 mm and had stopped moving entirely.
> ── A LAYOUT WE BUILT OURSELVES IS STABLE BY CONSTRUCTION ────────────────────────────────────
> The stability test exists to answer ONE question: is the robot's pose in this room trustworthy
> enough to publish the room and reparent the robot under it? For a layout loaded from FILE that
> is a real question — the robot may start anywhere in it, or lost — and the two bars below are
> how it is answered.
> For a layout this run ESTIMATED, the question has already been answered, twice and more
> strictly: the polygon closed, every corner passed publish_corner_sigma, and the frame was
> re-anchored onto that polygon. The map was BUILT FROM this pose trajectory, so the pose is in
> the frame by construction; there is no relocalisation to wait for.
> Asking the file-layout question of it deadlocks, measured on a correct frozen 5.99 x 4.02 m
> room: cov_tt ran 0.0016 against a 0.001 bar (0 of 300 frames) and median |SDF| 0.116 m against
> 0.076 (0 of 300). Both constants were fitted to a given SVG layout of the whole apartment, and
> tuning them to let one room through would be fitting a threshold to a symptom.
> ⚠ THE 0.116 m IS NOT EXPLAINED AND IS A SEPARATE OPEN QUESTION. This room has NO furniture, so
> it cannot be unexplained objects, and a 1.06 m doorway in a ~20 m perimeter is ~5% of bearings
> — far too few to move a MEDIAN. Meanwhile the same run recovers the room to 5.99 x 4.02 m
> against a true 6.000 x 4.000 and the per-association residuals sit at ±0.02 m, so the walls are
> right to about 2 cm. A median |SDF| of 11.6 cm is inconsistent with that, which means the SDF
> is not being scored against the same thing the wall map fitted: a different point set (the wall
> segmenter works on a height BAND, and the solver samples the whole cloud), a different polygon
> (raw vs Manhattan-projected), or a stale one. That discrepancy is worth one measurement and is
> NOT resolved by this change; it is only decoupled from it.
> So entering LOCALIZING by freezing a learnt layout IS the stability signal. A file-given layout
> keeps the old test unchanged.

<!-- original line 301 -->
> ★NOTHING IS PUBLISHED WHILE WAITING, AND THAT IS THE POINT. This used to call
> dsr_update_pose(res) here, writing the estimate onto root->robot every frame until the room
> node appeared. The value was a room<-robot pose stored on an edge whose endpoints say
> root<-robot: `root` is a dummy node that exists only because cortex looks up a node NAMED
> root, so it was silently standing in for a room frame that did not exist yet. Geometrically
> it worked — the room's origin IS the optimiser's frame — but the edge claimed a quantity it
> was not carrying, which is the same category error as stamping a fixed mount with a
> creation time, in a third guise.
> ★AND IT LEFT A RING BEHIND. The writes stopped the instant the room was created and never
> resumed, so root->robot kept an ageing timestamped history on an edge that sits in EVERY
> chain (all 50 nodes hang off the robot). Its value cancels in any composition under the
> robot; its CLAMP VERDICT does not, so one abandoned edge gave every timestamped query in the
> fleet a Stale verdict with a gap reaching 744 seconds.
> ★WHAT IS LOST: the robot's pose is not published at all until the room node exists. That is
> honest rather than degraded — the estimate is expressed in a frame that has no node yet, so
> there is nowhere truthful to put it. Consumers already handle its absence: the only reader
> in the fleet, retina place_stage.cpp:124, falls back to a conservative default covariance
> when the edge yields nothing.

<!-- original line 344 -->
> ★WHICH NODE, AND IN WHICH FRAME (2026-10-09). After a door crossing the polygon being learnt
> is the NEW space's; writing it onto this agent's old room overwrote that room's surveyed
> layout with another room's (the gap the start-up-proto survey found). It goes to the
> crossing proto instead, in ITS frozen frame, and only once it is publishable: the proto is
> born with NO polygon on purpose (the controller plans against whatever it is handed).
> The agent's own room gets it in the published frame (T_pub_int_: identity unless the room
> is a promoted start-up proto, whose frame is the robot's initial pose).

<!-- original line 397 -->
> ★ THE WIDTH TRAVELS WITH THE VALUE, so the ceiling is a BELIEF on the room node
>   and not just a number. It is what lets the height be RE-MEASURED rather than
>   only read: a camera's mount fit is a direct readout of the ceiling — solve the
>   mount from floor corners alone and from ceiling corners alone and the two
>   differ by exactly the ceiling's error, at a measured -0.81 mm/mm (ricoh) and
>   -0.99 (zed) — so a camera can refine this, and a refinement needs a prior with
>   a width. A value alone cannot say how far it may move.
> ⚠ It is the PLANE'S SPREAD, not a standard error. See
>   LidarIngestor::update_ceiling_cap: the histogram is leaky, so its count is the
>   same ceiling seen again each scan and n is a weight rather than a sample size.

<!-- original line 421 -->
> `is_lost` on the agent's room: the pose is undecided (P(rival) ≥ ½ or a held relocalisation episode). Written
> on change only — an attribute rewritten every frame grows the CRDT without bound. (Task R1b, reviewer I-3.)

## `RoomSceneGraph::write_robot_room_rt`

<!-- original line 528 -->
> ── SAFETY BARRIER: never publish a non-finite pose to the graph ─────────────────────────────
> This RT edge is what every other agent — including the controller that drives the wheels —
> reads as "where the robot is". A NaN/Inf here does not stay inside this process: it propagates
> into the RT tree, poisons every inner_eigen transform chained through it, and reaches motion
> control. On a real robot around people that is not an acceptable failure mode, so the write is
> refused outright and the last good edge is left in place (consumers then see it age, which the
> freshness-as-precision path already treats as growing uncertainty). Observed 2026-07-21: a
> singular Hessian (cond_num sentinel 1e8) produced a NaN pose that reached the graph and made
> the robot vanish from the canvas; downstream agents had no way to tell.
> ── AFTER A CROSSING THE PROTO-ROOM IS THE PRIMARY CHILD ─────────────────────────────────────
> `robot_pose` is a pose in the space being estimated now, not in the room this agent was given,
> so robot→room is no longer a fact about the world. Re-dispatch onto the proto-room and return;
> the room's own edge was stamped `valid=false` once, at the crossing, and is never touched again.

<!-- original line 567 -->
> ── THE START-UP PROTO'S FRAME IS FROZEN AT THE ROBOT'S INITIAL POSE ─────────────────────────────
> The estimator re-anchors its internal frame once, when the layout closes (92 deg + 0.74 m measured in
> one frame). Published raw, that is a teleport for every consumer holding the room frame. T_pub_int_
> absorbed it (absorb_reanchor), so the pose is mapped here, exactly like the crossing proto above:
> a constant rotation leaves theta's variance alone and rotates the xy block.

<!-- original line 633 -->
> robot->room, unconditionally. The pre-room alternative (root->robot) is gone — see the note at
> the caller. Guarded rather than assumed: reaching here without a room node is now a defect, not
> a mode, so it says so instead of silently writing to the dummy world frame.

<!-- original line 682 -->
> Always the robot->room form now: this function is only reached once the room node exists (the
> pre-room caller above is gone), so the ternaries that used to select the root<-robot quantity
> were dead and, worse, documented a mode this agent no longer has.

<!-- original line 705 -->
> ── SE(2) -> SE3 SLOTS, AND THE MAPPING IS THE WHOLE POINT ───────────────────────────────────
> rt_covariance is a 6x6 ROW-MAJOR **SE3** covariance ordered [x, y, z, rx, ry, rz]
> (RT_COVARIANCE_BLOCK_SIZE = 36 in cortex's dsr_rt_api.cpp). This used to write the SE(2) 3x3
> into the top-left 3x3, i.e. treat the block as a PADDED 3x3 — which puts the heading variance
> at (2,2), the slot that means var_Z, and leaves yaw at (5,5) permanently ZERO.
> 
> ★ MEASURED CONSEQUENCE, 2026-08-16. The controller reads yaw from (5,5) — its own comment
> records fixing that from (2,2) precisely because "the rotation throttle was being driven by the
> robot's HEIGHT uncertainty". So it now reads a slot this agent never wrote: over two complete
> tours, 20817 moving samples, `pose_theta_std_rad` in the controller's profile.csv is
> IDENTICALLY 0.0000 — median, p75, p90, p95 and max alike. Its rotation throttle has been inert,
> and anything else consuming yaw uncertainty from this edge has been reading a zero.
> ★ Note how it arose: the consumer was corrected to cortex's convention and the producer was not,
> so a one-sided fix turned an accidentally-consistent pair into a silently-broken one. Before it,
> both used (2,2) and the wrong slot cancelled out.
> 
> Index map: SE(2) (x, y, theta) -> SE3 (x, y, yaw) = rows/cols 0, 1, 5. Cross terms come along,
> so the xy<->theta correlation the preintegrated motion model produces survives the transport
> instead of being dropped on the floor.

<!-- original line 730 -->
> ── Body-frame twist, written BEFORE the RT block ───────────────────────
> Consumers read velocity DIRECTLY from here instead of differentiating the pose (which is what
> produced correction-induced velocity spikes). Layout: rt_translation_velocity = [adv, side, 0],
> rt_rotation_euler_xyz_velocity = [0,0,rot]; last_adv_/side_/rot_ are the measured odometry set
> in update(). Covariance is a config diagonal.
> 
> ★★ THAT IS ARRAY ORDER, NOT FRAME AXES. This comment used to read "[adv(fwd,+x), side(lat,+y)]"
> and the parentheticals were WRONG: the robot body frame these rates live in is **+Y FORWARD,
> +X lateral**. A consumer composing them into a transform must therefore put `adv` on the frame's
> y axis and `side` on its x. Getting that backwards rotates the predicted displacement by 90°, so
> it lands √2·|motion| from the truth — WORSE than assuming the robot never moved, which is how it
> was found (controller twist compensation, 2026-08-04). Measured on 421 logged forward-driving
> cycles, predicting the next pose from the true body twist: adv→x p50 25.86 mm, adv→y p50 0.07 mm.
> The same frame is stated by the controller's safety-gate integrator (`x += adv*sin(th);
> y += adv*cos(th)`) and by its carrot bearing being atan2(x, y) rather than atan2(y, x).
> 
> ★ ORDER IS LOAD-BEARING. This used to run AFTER insert_or_assign_edge_RT, as a get_edge →
> add attributes → insert_or_assign_edge(copy) write-back. That copy is a snapshot of the edge
> INCLUDING its rt_timestamps / rt_head_index ring buffer, so assigning it back re-publishes the
> ring state as of the fetch — the edge-level form of the write-back hazard already documented on
> nodes. The write site's own comment records that an earlier version of this froze the position
> outright and was patched by re-fetching; re-fetching narrows the window but does not close it.
> 
> Measured symptom: room_concept publishes at ~19.6 Hz (pose_trace inter-publish p50 51 ms, 3.3%
> over 100 ms, 0% over 200 ms) while the controller observes the RT stamp advancing at only 9.0 Hz
> (p50 100 ms, 47% over 100 ms, 10% over 200 ms) — a factor of 2.2, i.e. about every second update
> invisible. Writing the twist FIRST and letting the timestamped RT write land LAST means the
> ring-buffer advance is the final word on this edge for this frame and nothing can write over it.
> 6x6 row-major SE3 [x,y,z,rx,ry,rz]. Yaw-rate variance belongs at (5,5) = [35], not at [14] =
> var_Z; the old comment claimed it matched the pose covariance and it did — both were wrong in
> the same way, which is exactly what made the pair look self-consistent.
> ★NOW RING-PACKED BY THE RT WRITE BELOW, not written raw here. It used to be a FLAT 36 written
> through this same round trip, which meant it had no slot: RT_API::get_edge_RT_covariance fell
> back to block 0 for every timestamp, so the velocity covariance was the same number whatever
> instant you asked about. Passing it in the RTBlock lands it in the slot its twist belongs to.
> ★THE VARIANCES GO ON THE AXES THE TWIST USES, NOT IN THE ORDER THEY ARE NAMED. twist_linear
> below is written {last_side_, last_adv_, 0} -- AXIS order, because this body frame is +Y
> FORWARD -- so the ADVANCE variance belongs at (1,1) = [7] and the LATERAL one at (0,0) = [0].
> This block had them the other way round: array order in a covariance that sits beside an
> axis-order twist, the same 90-degree mismatch that cost three consumers a wrong prediction.
> ★IT WAS INVISIBLE, AND ONLY BY COINCIDENCE: ADV and SIDE are both 0.0025 in the defaults, and
> swapping two equal numbers changes nothing. The day either becomes speed-dependent -- which is
> the whole point of not publishing a constant process noise (CONCEPT_AGENT_LIFECYCLE.md 4.1),
> and a differential-drive base has far less lateral velocity uncertainty than forward -- the
> bug would have appeared as a mysterious rotation of the uncertainty ellipse. Fixed first, on
> purpose, so that change cannot be the thing that reveals it.

<!-- original line 784 -->
> ── THE TWIST BELONGS TO THE CHILD, AND ON THIS EDGE THE CHILD IS THE ROOM ──────────────────
> ★MEASURED DEFECT, 2026-09-10. This edge is anchored parent=ROBOT, child=ROOM (the room hangs
> off the robot because the robot is the RT root), so the stored matrix is T_robot<-room. The RT
> API's contract is that twist_linear/twist_angular describe the CHILD's motion in the CHILD's
> own axes, because TimeQuery::Extrapolated walks the stored matrix by RIGHT-composing them:
> T <- T * exp(xi*dt). We were writing the ROBOT's body twist -- the PARENT's -- so cortex
> right-composed the wrong quantity onto the wrong frame.
> ★IT WAS WORSE THAN NOT EXTRAPOLATING AT ALL, which is the same signature as the adv->x bug
> this ring was built to end. Driving a synthetic robot on a known arc (phi0 0.6 rad, omega
> 0.4 rad/s, V 0.5 m/s) through cortex's own code, position error against ground truth:
>        dt      as written      contract-correct      clamped (no walk)
>      20 ms      14.90 mm            0.00 mm             12.12 mm
>      60 ms      45.08 mm            0.00 mm             36.36 mm
>     100 ms      75.77 mm            0.00 mm             60.60 mm
> The control closing to 0.00 is what says cortex is right and the producer was wrong.
> ★THE CONVERSION IS THE SE(2) ADJOINT, and the lever-arm term is the half that is easy to miss:
> xi_child = -Ad_{T_room<-robot}(v_b, w), and Ad_(R,t)(v, w) = (R*v + w*(t_y, -t_x), w). The
> rotation alone is not enough -- a robot turning in place at a distance t from the room origin
> makes the room sweep an arc about it, and that is the w*(t_y,-t_x) term.
> ★★AND THE SAME ARM RETURNS IN THE SECOND MOMENT, which is worth knowing because meeting one
> makes the other obvious. Here it moves the MEAN: a yaw rate becomes a linear velocity on the
> child edge, measured at 2.27 m/s in the ring against 0.24 m/s of body speed. In
> get_edge_RT_covariance under TimeQuery::Extrapolated it moves the COVARIANCE by the identical
> geometry: yaw-rate UNCERTAINTY becomes position uncertainty at range, so the widening there is
> almost all in x and doubles with a doubling of range. See the measured table on that
> declaration in cortex's dsr_rt_api.h. Two moments, one arm -- which is the argument that the
> direction an RT edge is anchored is geometric and measurable, not bookkeeping.
> ★AND THE COVARIANCE TAKES THE SAME MAP, Ad * Sigma * Ad^T. The sign drops out (it is a
> quadratic form) but the rotation and lever arm do not, and the result is DENSE: on this edge
> the velocity uncertainty is no longer the body-fixed diagonal it is in the robot's own frame,
> because how fast the room appears to move depends on where the robot is standing in it. That
> is a true consequence of the room being the child, not an approximation.

<!-- original line 843 -->
> ── LEGACY TWIST ATTRIBUTES, FOR THE CONSUMERS THAT HAVE NOT MIGRATED ────────────────────
> ★DEPRECATED. rt_twist_linear / rt_twist_angular in the ring below supersede these; they are
> still written so the consumers that read the old pair keep working during the migration.
> ★MIGRATION STATUS (2026-09-10), because the original list here has gone stale twice:
>   done   common/media_transport/rt_extrapolate.h — deleted, its SE(2) step is now in cortex
>   done   viewer3d, retina — their copies are gone; retina's only mention is a comment
>   done   residual_concept — migrated to rc::rt::newest_twist (common/rt_twist/rt_twist.h). It
>          took MAGNITUDES ONLY (hypot of the first two components, |yaw rate|), which are
>          identical in array and axis order, so it never carried the 90-degree bug.
>   keep   controller controller_obstacle_tracker.cpp:1785 and common/rt_query_probe — these
>          read the legacy pair ON PURPOSE. They are the independent check on the ring path:
>          a second implementation off a second attribute cannot be fooled by the same bug
>          twice, which is what held twist_pred_err_m at 0.03 mm p50 through the whole change.
> ★SO THE ONLY READERS LEFT ARE THE TWO VERIFIERS, AND THIS BLOCK NOW OUTLIVES ITS MIGRATION ON
> PURPOSE. Deleting it is no longer a cleanup waiting on a consumer; it is the decision to stop
> cross-checking the ring against an independent implementation. Make that call deliberately, and
> delete the cortex attributes in the same change.
> ★THIS PAIR AND THE RING NO LONGER HOLD THE SAME QUANTITY, so do not "check" one against the
> other by comparing numbers. This pair is the ROBOT's body twist in ARRAY order [adv, side, _],
> which is what the controller's independent verifier right-composes onto room<-robot. The ring
> holds the CHILD's twist -- the ROOM's apparent motion -- in AXIS order, because that is what
> the RT API right-composes onto the stored robot<-room matrix. They differ by the SE(2) adjoint
> (see the note below), so only the YAW RATE still matches up to sign. Reading the robot's own
> motion out of the ring is rc::rt::newest_twist_of_parent, which inverts that adjoint using the
> edge's own pose.

<!-- original line 877 -->
> ── Timestamped RT write: pose AND twist into the SAME ring slot ────────────────────────
> Write via the RT_API RTBlock overload so the edge keeps a proper TIMESTAMPED HISTORY ring
> buffer (rt_timestamps / rt_head_index). The previous code overwrote a single untimestamped
> block, so consumers' InterpolatedRT could never interpolate to a requested time — it always
> returned the latest pose (RTdelta=0), freezing the controller's lidar overlay between the
> ~5 Hz pose publishes. res.timestamp_ms is the pose's validity time (the localization stamp).
> 
> ★THE TWIST NOW RIDES IN THE SAME BLOCK, and that is what makes it usable. Written as loose
> attributes (rt_translation_velocity, above) it had no slot and NO STAMP: a consumer could read
> a velocity but not learn which pose it belonged to, nor that it was stale. In the ring it
> inherits this block's timestamp, so RT_API can extrapolate a clamped query forward with it and
> a reader can tell a fresh twist from a dead producer's last one.
> ★AND IT IS WRITTEN IN AXIS ORDER AND IN THE CHILD'S FRAME, neither of which the old pair was.
> rt_twist_linear is [vx,vy,vz] in the CHILD frame's own axes. The deprecated
> rt_translation_velocity is ARRAY order ([adv, side, 0]) in the ROBOT's frame, and every
> consumer had to re-encode that convention by hand — three of them re-encoded it wrong, putting
> adv on x, which rotates the prediction 90 degrees and lands sqrt(2)*|motion| from the truth.
> Measured over 421 forward-driving cycles (2026-08-04): adv->x p50 25.86 mm, adv->y p50 0.07 mm.
> The frame half of the same class of error is the adjoint above, and it cost the same shape of
> failure: an extrapolation worse than not extrapolating.
> ★BOTH PAIRS ARE WRITTEN during the migration. The legacy attributes below still feed the four
> consumers that have not moved to the ring yet; they go once those do.
> ── THE NEWEST CORRECTION REWRITES THE RING FROM ITS EARLIEST BLOCK, IN ONE PUBLISH ──────────────────────────────
> A correction for t_c lands after t_c (~43 ms on Shadow, ~4 ms in Webots). RT_API::rewrite_edge_RT_since drops
> every block stamped >= the earliest it is given and writes {(t_c, correction)} + `tail`: the spread blocks in
> (t_k, t_c) moved by their share of the jump, and the blocks after t_c re-integrated from the correction up to the
> newest IMU sample (PosePublisher, pose_propagator.h). So a reader never sees a prediction made from the previous
> correction after t_c (measured 2026-10-26: 0.12 deg p90 of step while turning > 0.7 rad/s; see cortex
> dsr_rt_api.h), never a step at t_c, and never the ring half rewritten. Tail covariances are the correction's, NOT
> grown with t - t_c: cortex's Extrapolated read already grows a walked block's covariance by the stored twist
> covariance, and growing it here would need a noise density this writer does not own. Each tail block carries
> its own twist. On an edge with no ring yet the call degrades to insert_or_assign_edge_RT per block (cortex).
> An out-of-order correction, RtRewriteTail = false, or a predicted tick (RoomConcept.PredictedTicks) is the plain insert.

## `RoomSceneGraph::reap_archived_rooms`

<!-- original line 995 -->
> ★ LINK 5: THE OWNER DELETES ITS ROOM ONCE LTSM HAS ARCHIVED IT (exit_fact.h; user 2026-10-31). ltsm used to delete the
>   room left with its whole subtree — 133 nodes of three agents per pingpong8. Now it writes `exit` OLD_ROOM -> NEW_ROOM
>   once the room is in memory, and each owner lets its own nodes go. Ours are the room, its floor and its walls; the
>   other owners' nodes hang BELOW them (door <- wall <- floor <- room), so ours go only when none of theirs is left in
>   the subtree (they would lose the RT chain that tells them which room they were in). Deepest first, the room last;
>   the link-4 edge dies with it. Model: RoomTransitionExit.tla RC_Reap.

<!-- original line 1022 -->
> ★DIAGNOSTIC (11-15, ltom_recall p1: room_1 never reaped, so ltsm withheld recall_room_1): who holds the room; once per change

## `RoomSceneGraph::cross_executing`

<!-- original line 1046 -->
> Is a cross of one of THIS room's doors under way? The controller's link 0 (`interacting` robot -> door, exit_fact.h) from
> its passage's Cross step until it sees this agent's switch, or its link 1 on the door (Fable review 2026-10-31, B1). Was
> the controller's `executing` edge on door_concept's aff_<door>_cross, which died whenever door_concept withdrew the cross
> with the body in the doorway (crossing_window_mock.py: 1834/2000 seeds broke "odometry only in the doorway", this 0).

## `RoomSceneGraph::step_proto_room`

<!-- original line 1081 -->
> ★A room is crossed OUT of whether or not its survey has promoted it (user 2026-10-30; spec R2 "a provisional room
>  left before recognition decides is archived as a new room"). recog_proto11 leg 2: room_2, entered 30 s earlier and
>  still surveying, was left back through its entry door; with this step gated on promotion the crossing was never
>  seen, the robot stood in room_1 localised in room_2 for good, and the recall of room_1 behind that door went unused.
>  The entry door IS a door of the unpromoted room (door_concept's face of the crossed hole), and the outline the
>  crossing needs for the door's outward side is the confirmed free-space ring the survey publishes (below).
>  Safe because the switch keys on the controller's crossing fact (link 1), never on where the pose says the body is.

## `RoomSceneGraph::step_proto_room_impl`

<!-- original line 1100 -->
> ★ THE LOCALISER'S ESTIMATE, NOT THE PUBLISHED ONE (Task R1b). The publisher's clamp folds its backlog into the
>   published σ (rtD1g2: 0.03 → 1.9–4.3 m in 200 ms with the robot paused in the doorway), which drove p_past to
>   ½ and outside_prob 1 → 0.2: the crossing evidence destroyed by publication lag, not by pose uncertainty.

<!-- original line 1142 -->
> ★ ONLY THIS ROOM'S DOORS CAN TAKE THE ROBOT OUT OF IT (2026-10-12): a door belongs to the room its RT chain hangs
>   from (try19: room_2's door_33, re-read from room_1's frame, "crossed" again 100 ms after re-entry).

<!-- original line 1158 -->
> ★ IN THE DOORWAY, NOT ONLY PAST IT (2026-10-18). This tells the rival belief how far the room still owes the scan
>   an explanation: once the body's FRONT reaches the mouth the sensor already sees mostly the next room (try58 leg 3:
>   a rival hit P ½ in the doorway and the pose jumped the pose 4.32 m). Over EVERY aperture of this room.

<!-- original line 1164 -->
> ★ THE CROSSING IS A FACT, NOT A GUESS (spec 2026-10-29 Revision 3, link 2 of the `exit` chain, common/room_transition/
>   exit_fact.h). The controller drives the body through the hole in its own frame and writes `exit` ROBOT -> OLD_FACE
>   once the body is through (link 1). This agent switches rooms on that edge and nothing else: no passage
>   probability, no path memory, no birth threshold. Six 10-30 failures were all an agent re-deciding from room-frame
>   geometry what the robot had already done (pingpong2: the leaf re-judged mid-crossing).

<!-- original line 1225 -->
> ★ …AND ONE PAST EVERY room_<k> EVER ISSUED (2026-10-19, three-room world). A room left behind is moved out of the
>   live graph into ltsm's memory, which this agent cannot see; scanning the live graph alone named the room behind
>   door_1 `room_2` again while the L-shaped room_2 behind door_2 sat in memory, and ltsm — which identifies a
>   remembered room by its name — took the new room for the L room and drew it behind the wrong door. The mark is
>   persisted because ltsm's memory is: a script that wipes ltsm_memory.json removes etc/room_name_hwm.txt too.

<!-- original line 1233 -->
> ★ A REMEMBERED ROOM KEEPS ITS NAME (2026-10-12, return to room 1). ltsm_agent posts, under each door whose other
>   side it remembers, a recall of that room; crossing such a door re-creates THAT room (same name, same frame,
>   remembered outline) instead of surveying a new one. Only if the name is free in the live graph.
> The room behind the face is the one the controller PREDICTED when the cross started (link 1's room_id: the recall it
> resolved the leg with; 0 = a new room). The recall supplies that room's name, frame and outline.

<!-- original line 1271 -->
> ★ THE MOUTH POSE (Task M, 2026-10-23): this proto's frame IS the mouth of the opening it was born through, and
>   only this agent knows that pose exactly (and its covariance, from door_concept's aperture sigma). It is
>   published on the proto room node itself with the existing pose attributes -- translation [x y 0], rotation
>   [0 0 yaw], 6x6 covariance -- expressed in the OLD room's PUBLISHED frame (the room that owns the crossed aperture,
>   frozen from here on: `best` is INTERNAL, write_mouth composes it with T_pub_int_, still the old room's here, 2026-11-08). Not an RT edge: rooms hang off the robot, and a room-to-room RT edge would close a
>   loop in the tree every transform query walks. A node attribute survives promotion (which removes only the
>   proto self-edge), so ltsm still finds it at eviction and can set T(new<-old) = inverse(mouth) with no
>   door-recess nuisance. No covariance is written when door_concept stated no sigma.
> (node-level overload of the RT attribute names, sources of the covariance, frame room: see proto_mouth.h)

<!-- original line 1317 -->
> ★ A SECOND START-UP (2026-10-11, docs/superpowers/plans/2026-10-11-cross-door-into-adjacent-room.md, Phase 1).
>   Out of a room this agent surveyed itself, the new space is learnt by the SAME machinery that learnt the first
>   one — free-space accumulator, layout pool, explorer, MDL promotion, refiner — which all live on the start-up
>   path. The branch below this one only re-opened the wall map, which no longer produces the room (the map layout
>   does), and kept the old room's adopted layout in force, so the new room was never estimated.
>   The room left behind keeps its node, polygon and walls exactly as promoted: nothing edits it from here on.
>   Out of a GIVEN room (MapMode given/last) as well: the room left behind is the surveyed layout, the new one is
>   learnt the same way (2026-10-11). The branch below is kept only for a fleet without the start-up survey.

## `RoomSceneGraph::write_proto_row`

<!-- original line 1389 -->
> ── start-up proto (2026-10-09). gauge_* = T_pub_int_ (internal → published): it must
>    be EXACTLY constant except on a `reanchor` row, where it absorbs the move. fs_* =
>    the confirmed-free-space ring last published. plan_* = the layout explorer's last
>    decision, target in the PUBLISHED frame; plan_why is never empty once it has run.

## `RoomSceneGraph::mark_room_rt_not_current`

<!-- original line 1477 -->
> ── START-UP PROTO-ROOM + THE PUBLISHED GAUGE (2026-10-09) ───────────────────────────────────────────
> See the declarations in room_scene_graph.h and docs/superpowers/plans/2026-10-09-startup-proto-room-
> and-layout-explorer.md. Everything here runs on the LOCALISER thread (update() and its callees).

## `RoomSceneGraph::absorb_reanchor`

<!-- original line 1500 -->
> ★ WAS THE ROBOT RE-EXPRESSED WITH THE MAP? (2026-10-09) The absorb below assumes the re-anchor moved the
>   robot's internal pose by T_new_old. Live, an early re-anchor (one update after the start-up proto's
>   birth) rotated the MAP by 105 deg while the internal robot pose stayed at (0, 0, 0); absorbing it anyway
>   published the robot rotated 105 deg against reality, and the controller drove AWAY from every target
>   (0.5 -> 5.5 m) into a wall. The robot's own continuity decides: whichever hypothesis — re-expressed
>   (int_now ~ T_new_old * last) or untouched (int_now ~ last) — explains the current internal pose better
>   is the one the frames follow. Untouched => nothing the published frame derives from moved: absorb nothing.

## `RoomSceneGraph::sweep_foreign_rooms`

<!-- original line 1684 -->
> Only this agent's intentions (by name): another agent's under the leftover room is its owner's to
> remove (trace S2).

## `RoomSceneGraph::find_recall`

<!-- original line 1846 -->
> ★ THE DOORWAY IS THE ROOMS' ONE ATTACHING POINT (spec 2026-10-31-door-attachment-and-layout, D1/D2). A FACE is a
>   door node's pose in its own room, turned by π if needed so that +y points INTO that room — decided locally:
>   the point half the door's width along +y must lie inside that room's own outline. The two faces of one doorway
>   are then a half-turn apart, ALWAYS, and the recalled room is placed by the exact composition
>       T_int_recall = F_live · Rπ · F_mem⁻¹
>   No centroid test, no flip guessed from where the outline lands (pingpong16: room_2 drawn mirrored inside room_1;
>   pingpong19: the old flip fired on every recall because door frames follow their WALL's winding).

<!-- original line 1858 -->
> ★ THE LIVE FACE FROM THE ANCHOR WHEN THERE IS ONE (2026-11-01, user "Go"; pingpong36/37: placed via the door NODE the
>   recalled room landed 0.13-0.25 m off sideways and, in room_1's narrow corridor stub, that misfit took a rival to
>   P 0.5 in two frames and the relocaliser jumped). door_concept's interaction anchor `<door>@robot` is the same opening
>   measured in the ROBOT frame (wall, then hole: 1-2 cm, ~1 deg), and the graph composes it as room <- robot <- anchor,
>   so the robot's own pose estimate cancels out of the placement: the robot's pose in the recalled room is the
>   recalled face composed with the anchor's measured robot-to-door relation. Same axes as the node (x along the wall);
>   face() below turns it +y into this room. The node is the fallback.

<!-- original line 1896 -->
> ★ DIAGNOSTIC (pingpong16 leg 3: the recalled room_2 placed ~4.6 m into room_1): every factor of the placement.

## `RoomSceneGraph::rearm_after_crossing`

<!-- original line 1920 -->
> ROOMS DO NOT OVERLAP: the room left behind is known space, not the new room's. Its outline (internal frame, read
> before begin_room_estimation releases it) is excluded from the new room's free-space map (FreeSpacePolygon::
> set_exclusion) — what the LiDAR sees of it back through the open doorway is not floor to promote.
> FLAGGED (geometric contradiction, MAP of inside vs outside): an EARLIER left outline that holds most of the robot's
> position posterior is not a different room — rooms do not overlap, and the robot is standing in it. Excluded, it
> blinded the raster to the floor under the robot (a parked robot adds no free space => no polygon => 'NO WORLD'
> for ever; recog_try2, room_2 re-entered from its other side). THE ROOM JUST LEFT IS TESTED TOO (clean16, 2026-11-09): the
> robot 0.5 m inside the outline it "left" through a phantom door. Excluded by identity, it left the raster no floor to call
> its own, for ever. The same MAP test as above, no threshold: exclude_left_room pushes it first.

<!-- original line 1946 -->
> …and hang them from the new room NOW. The manager re-hangs only on a publish, and it never publishes while the
> node is claimed: a claim held across the crossing (its target in the left room's frame) left afford_room
> under no room at all, and nothing was offered in the room entered (live try24, re-entered room_1). The claim
> itself is on a pose of the room left behind, so it is released too — the consumer re-selects in this frame.

<!-- original line 1959 -->
> the first afford_room in a NEW room entered: its centre (dsr_update_entry_relocalisation). Not in a room ltsm RECALLED
> (user 2026-11-01: "if the room is known, recalled from ltsm, do not activate room affordances").

<!-- original line 1996 -->
> ── THE NEW ROOM CARRIES THE DOOR IT WAS ENTERED BY (spec 2026-10-31 room-crossing v4, amendment 1; user) ─────────
> The opening just crossed, as this agent measured it (internal frame, continuous through the doorway), is handed to
> the localiser for EVERY crossing — new room or recalled. rc::reloc::seated_doors adds it to the room's door list
> until door_concept's face of the doorway (same door id) replaces its geometry, so the returns looking back through
> it into the room left are "the next room" for the tracker's weights AND for the free-space map
> (filter_through_door) from the first frame after the switch. It was handed over for a RECALLED room only; a new
> room's door list stayed empty until door_concept wrote its face. After begin_room_estimation, which clears it.
> It also tempers the misfit while the body is in the passage and anchors the relocaliser's prior (Task R1b).

## `RoomSceneGraph::step_startup_proto`

<!-- original line 2135 -->
> ★ THE ROOM LEFT IS FROZEN WHILE ONE OF ITS DOORS IS CROSSED (spec 2026-10-31 room-crossing v4, step 4; user): no
>   scan, footprint, layout or promotion while the controller's link 0 is up (crossing(), the same signal that
>   puts the pose on odometry only). With the body in the doorway the scan is mostly the next room; the door filter
>   takes the rays through the opening, and this takes everything else the doorway view could add.

<!-- original line 2140 -->
> ★ PROMOTION = the layout is publishable AND the explorer has nothing left worth visiting (2026-10-09).
>   map_ready alone fired on the FIRST update of the first live run: one parked view made a 4-wall
>   rectangle "publishable" that was ~8 x 9 m and rotated against the real walls (localiser sdf_med 0.21 m);
>   every afford_room target then landed beyond the real walls, the controller repaired it 6 m and found no
>   path. The explorer's `finished` (closed polygon AND nothing left to learn) is the bench's own stopping
>   rule — the robot keeps working inside CONFIRMED free space until the layout has actually been surveyed.
> With plain SLAM the promoted room is the MAP LAYOUT (room_concept's derived polygon while it drives), and the
> pose stays plain SLAM's afterwards — so promotion needs that layout, not the wall map's map_ready.

<!-- original line 2150 -->
> ★ ...AND THE OUTLINE PROMOTION ADOPTS IS DRAWN FROM THE EVIDENCE THAT SAID "FINISHED" (2026-11-12, clean52). The
>   explorer judges `finished` on the raster as it stands at its plan (the newest scan); the pool's newest outline is
>   from the last publish, up to STARTUP_PROTO_PUBLISH_MS older. clean52: the scan that showed the dead-end arm to
>   DOOR_1 zeroed the gain, and promotion picked from outlines drawn before that scan — the arm was never in the
>   pool. One stamp comparison, no threshold: until an outline drawn at or after the verdict's scan exists, the
>   survey keeps accumulating and publishing (at most one publish period), then promotes on what it saw.

<!-- original line 2177 -->
> the robot's own footprint is confirmed free — see FreeSpacePolygon::add_footprint. Radius = circumscribed
> body radius PLUS the erosion the ring is cut back by: with the body alone (0.33 m) the eroded ring still
> left the robot outside (0.05 m beyond the edge, as live); with + erode it sits ~0.2 m inside (scratch test
> 2026-10-09). The extra band (~0.24 m round the body) is claimed free without being seen — accepted: the
> controller's own LiDAR obstacle layer still guards it, and without it the controller cannot start at all.

<!-- original line 2196 -->
> ── WHICH BOUNDARY THE CONTROLLER GETS (2026-10-09) ─────────────────────────────────────────────────
> The confirmed-free raster. ⚠ TRIED AND REVERTED the same evening: publishing the learnt LAYOUT once
> map_ready — live the layout collapsed to a small tilted 4-vertex box while the robot drove, and the
> controller planned inside it. The layout is not trustworthy as a boundary until promotion.

<!-- original line 2203 -->
> ── THE ROOM AS THE SLAM MAP SHOWS IT (2026-10-09) ─────────────────────────────────────────────────────────
> With plain SLAM owning the pose, the raster is a well-aligned occupancy map, and its Manhattan outline snapped
> onto the measured walls IS the layout (offline vs Webots truth: IoU 0.957 on two live recordings). It replaces
> the wall map's polygon, which on this apartment froze at its first-frame seed box. Fallback: the raw ring.

<!-- original line 2210 -->
> 18 cm: offline 26-28 verts, IoU .954-.966 (12 cm kept 30-42 verts of small steps)

<!-- original line 2218 -->
> ── the candidate pool promotion chooses from (2026-10-11, campaign run 3) ──────────────────────────
> The outline is redrawn from the raster every publish and, next to furniture standing off a wall
> (kitchen worktops + wall cabinets 30 cm out), it FLIPS between the wall and the furniture front every
> few seconds. Promotion used to freeze whichever was drawn last. Keep the distinct outlines; at
> promotion every one is scored on the evidence accumulated by then (promote_startup_proto).
> kLayoutPoolSize bounds memory/CPU (one minute of 1 Hz publishes), it is not a decision threshold.

<!-- original line 2285 -->
> ★REVIEW FOCUS 4: a held explorer target the new ring no longer contains is dropped NOW, before the
> controller can answer OutsideRoom to it.

## `RoomSceneGraph::adopt_most_probable_layout`

<!-- original line 2324 -->
> ── PROMOTION ADOPTS THE MOST PROBABLE OUTLINE, NOT THE LATEST (2026-10-11) ─────────────────────────────────────
> Every outline the map produced in the last minute is a hypothesis about the same room; the evidence accumulated
> by promotion (the refiner's surface/free cells) decides among them by description length — the criterion the
> refiner judges its own edits by. Campaign run 3: the latest outline had the west and south walls on the kitchen
> furniture fronts (IoU .871) while the outline of t=0 and of several later publishes had them on the walls.

<!-- original line 2341 -->
> ★ EDIT BY EDIT (layout_refiner.h adopt_from_pool, 2026-11-12): the whole-outline winner is only the start; every
>   region another outline drew differently is judged on its own description length.

## `RoomSceneGraph::promote_startup_proto`

<!-- original line 2427 -->
> an unfound doorway is a hypothesis, not an extension of the room (doorway_necks.h, clean26)

<!-- original line 2463 -->
> free_space_ is NOT reset (2026-10-10): it is the refiner's evidence accumulator from here on, fed at the shadow
> SLAM pose by step_layout_refiner — the same poses it was built at while plain SLAM drove.

<!-- original line 2468 -->
> HAND-BACK to the pose-information planner, seeded with the promoted polygon in the frame it plans in
> (internal). It was seeded only at room creation before, which the start-up path never reaches.

## `RoomSceneGraph::dsr_update_layout_affordance`

<!-- original line 2542 -->
> ★ RELEASE THE CLAIM FIRST (2026-10-09): the producer owns preemption. Re-planning alone published a
>   new epoch while the controller kept HOLDING the old, unreachable one it was executing ("offering
>   epoch 2 … HOLDING"), so the robot never moved. Same call as the pose planner's stall watchdog.

<!-- original line 2588 -->
> ★ NO-PROGRESS WATCHDOG (2026-10-09): the controller can CLAIM a standpoint it then cannot plan to
>   (its footprint margin is wider than the explorer's clearance, so narrow gaps the explorer threads are
>   closed to it) and it does not refuse it — live the robot sat 1.3 m from a claimed target for minutes
>   with has_plan = 0. Same rule and constants as the pose planner's stall watchdog: the approach must
>   improve by EXEC_STALL_PROGRESS_M within EXEC_STALL_TIMEOUT_S, else the target is set aside.

<!-- original line 2597 -->
> MOTION, not distance-to-target (2026-10-09): the explorer replans every ReplanS and each new target
> reset a distance clock, so it never fired while the controller sat 0.77 m from a stale standpoint.
> The clock restarts only when the ROBOT moves by EXEC_STALL_PROGRESS_M.

<!-- original line 2616 -->
> A VISITED standpoint is set aside like a refused one (2026-10-10): its gain is still scored on the
> wall map, which a visit does not change, so the explorer re-offered the spot the robot stood on —
> live: reach → dwell → complete → same target, for minutes. Under any information-gain model a spot
> just visited has nothing new; this stands in until the gain is scored on the SLAM map.

<!-- original line 2632 -->
> ── AFTER PROMOTION THE EXPLORER HAS ONE JOB: SHOW THE REFINER WHAT IT IS UNSURE OF (2026-10-10) ───────────────
> With nothing contested there is no question left a standpoint could answer: the coverage gain is spent (that is
> what promoted the room) and the legacy wall-map planner below has no input any more (the wall map is not observed
> after promotion). Building the clearance grid anyway cost ~1/3 of the localiser thread, measured with perf
> (a radius search per grid cell, every replan), for a plan that could only say "no gain".
> ...unless the CAMERAS have not been shown the boundary yet (camera phase, Task 12 — camera_coverage.h).

<!-- original line 2655 -->
> Standpoints come from CONFIRMED-FREE space (the raster), not from the published boundary: once that
> boundary is the layout it knows walls but not furniture, and live the explorer put a standpoint on an
> object the controller's LiDAR saw as occupied (2026-10-09). They must ALSO lie inside the published
> boundary (the raster can claim floor under a counter that the layout's walls rule out beyond).

<!-- original line 2663 -->
> ── TWO CLEARANCES, TWO QUESTIONS (2026-10-09) ──────────────────────────────────────────────────────────
> WHERE THE ROBOT MAY PASS needs only the body: circumscribed radius + the controller's footprint margin
> (0.05) + half a 5 cm raster cell. WHERE IT MAY STOP needs the controller's standpoint rule too (its arrival
> band): ExplorerClearance (0.625) — checked per candidate in `admissible` below. One clearance for both
> (0.625 everywhere) closed every passage out of the robot's area: live, 32 candidates, all "unreachable".

<!-- original line 2670 -->
> Furniture (low-obstacle matter) blocks ROUTES too, not only standpoints: the ring fills interior holes, so
> without this the explorer's A* walked across the dining table and called its far side reachable (live
> 2026-10-09: 0.75-nat targets refused by the stall watchdog every 25 s for 5 min). The robot's own disc is
> exempt — it is standing there, so whatever the raster holds round it does not trap it.

<!-- original line 2680 -->
> ...and the same disc is FEASIBLE whatever the outline clearance says. Live 2026-10-10 (campaign run 2, a
> cramped start 12-15 cm from furniture): the confirmed-free outline hugged the robot, the clearance dropped
> its own cell, nearest_free() handed the walk to an isolated 1-cell scrap and every target read "unreachable"
> for 9.5 min. The robot stands there; the floor under its body is not in question.

<!-- original line 2685 -->
> ★ An AREA, not a cell (2026-10-09): a refused standpoint's neighbours a few cm away are just as
>   unreachable; excluding only its own cell made the explorer re-offer the same spot 6 cm over.
>   kRefusedRadiusM is a liveness constant (~ the controller's clearance scale), flagged.

<!-- original line 2694 -->
> A standpoint inside the CONTROLLER'S ARRIVAL BAND (goal threshold 0.25 m + the body's circumscribed
> radius — its definition of "reached") is reached the moment it is offered and moves the robot nowhere:
> live 2026-10-10, offered at 0.37-0.42 m → reach → dwell → re-offer, for minutes. Not a tuned radius:
> it is what arrival means to the consumer.

<!-- original line 2713 -->
> Not on furniture: no low-obstacle matter within the body's clearance (the ring fills interior holes,
> so a table island is inside it — 2026-10-09 live: standpoints among the dining chairs, no route).

<!-- original line 2724 -->
> Task 12: promoted, uncontested, cameras owed

<!-- original line 2731 -->
> ★ CURIOSITY ABOUT WHAT THE MAP HAS SEEN, NOT ONLY WHAT THE OUTLINE KEPT (2026-10-11, U rooms 3/3 and the
>   furnished T): the Manhattan outline drawn from the first scan dropped the obliquely seen floor that led
>   into a hidden arm, the gain counted only inside that outline (or 0.4 m beyond its open edges), so every
>   standpoint read zero and the room "finished" from one scan — U room 1 promoted half the room (IoU .41)
>   while the free-space map plainly showed the way in. Unknown space bordering the CONFIRMED-FREE region
>   (the free ring, same raster, same frontier rule) counts too. Offline on the recorded runs: the half-T's
>   remaining gain 1.48 → 2.70 m², every completed room (9 apartment, 4 furnished, the full T) unchanged.

<!-- original line 2740 -->
> past a FRONTIER edge of the free ring the unknown counts out to the explorer's own visibility range (8 m,
> the same range visible_unknown_area casts): a 0.4 m band behind a sight-line corner is invisible from
> almost every standpoint (U room 1: 12 candidates, zero gain). WALL edges still count nothing beyond.

<!-- original line 2766 -->
> latched until the room is forgotten/reborn. "no_gain" with a publishable layout is the same verdict as
> "finished" from the robot's side: nothing reachable is left worth visiting (live: 358/400 plans no_gain,
> map_ready = 1, never promoted, robot parked).
> ⚠ REVERTED the same day: "no_gain + map_ready" fired on the FIRST plans of the next run (the layout is
>   publishable from one view; the explorer could not yet reach anything) and promoted at once. Only the
>   explorer's own `finished` promotes; stuck targets are handled by the no-progress watchdog and the
>   controller's Unreachable report instead.
> ...and "nothing REACHABLE is left" (no_gain / unreachable) once the robot has actually VISITED at least one
> standpoint: the earlier version fired on the first plans of a run (layout publishable from one view, nothing
> reachable yet). Live 2026-10-09: after 13 m and the west half explored, every plan for 70 s was
> "unreachable" (remaining gain only beyond furniture), map_ready, IoU 0.86 vs GT — and the proto never
> promoted. A visit is a logical precondition, not a tuned number.
> ── BOXED IN BY THE GRID, NOT BY THE WORLD (2026-10-11, campaign v3 runs 2 and 3) ────────────────────────────
> Two starts 0.6 m from furniture: the first standpoint was refused by the controller (occupied on the live
> LiDAR), then the furniture layer filled in and the robot's component shrank to its own disc plus a cell or
> two (7-9 of ~170 free cells). Every later plan read "unreachable", and with no standpoint visited nothing
> could ever promote — the robot sat still for 10 minutes. v2 drove out of the same spot: the grid is a coarse
> stand-in for the controller's planner. So BEFORE THE FIRST VISIT "unreachable" carries no information about
> the room — the robot has not yet shown where it can go — and the best candidate goes to the controller,
> which judges it with the real body (a refusal defers it as usual). After a visit, the 10-09 rule above holds:
> "unreachable" then means the remaining gain lies beyond furniture, and it promotes.

<!-- original line 2819 -->
> the camera phase: the heading of the BEST look from the standpoint (camera_coverage.h best_look), not the arrival
> heading (user 2026-11-01: that left the robot facing the end wall of the L's short leg). Published frame → internal.

<!-- original line 2848 -->
> 4. PUBLISH in the published frame. Never a standpoint outside the ring the controller holds — it would
>    answer OutsideRoom, and offer → refuse → offer is the loop review focus 4 names.

## `RoomSceneGraph::dsr_create_room_and_reparent`

<!-- original line 2919 -->
> ★ `room_1`, NOT plain "room". Rooms are a SEQUENCE now — the first room this agent localises in is
>   index 1, and every room discovered afterwards is `room_<k>` (step_proto_room, below). One name
>   shared by "the room" and "room number one" was only tenable while there could never be a second
>   room; the proto-room path made that false. `room_id` carries the index explicitly so nothing has
>   to parse the name for it — ltsm_agent's RoomEviction::room_index reads the attribute first and
>   falls back to the trailing digits only when it is absent. No collision with a proto: step_proto_room
>   takes one past the highest `room_<k>` in the graph, so the first proto born beside room_1 is room_2.
>   ⚠ NOTHING may go back to hard-coding this name anywhere. A room's FRAME is resolved from the graph
>   (rc::room::current_room_frame) exactly so a second room cannot silently break every consumer.

<!-- original line 2933 -->
> THE CEILING, MEASURED WHEN WE HAVE ONE. Six agents read this attribute and nothing wrote it
> but this line, from a hand-typed scenario constant. The LiDAR locates the ceiling plane at
> startup and while running (annulus vs wall-top likelihood, no threshold) and measured 3.01 m
> against a stated 3.00 on the apartamento; publishing it here is what makes that measurement
> reach the fleet instead of only capping our own wall band.

## `RoomSceneGraph::ensure_calib_node`

<!-- original line 3019 -->
> ★THE CONTRACT GOES IN BEFORE THE INSERT, not in a second update after it. Orient with NO
> completion predicate: "rotate in place to this bearing" is the whole affordance, and the
> executor completes it on reaching the bearing.
> ★★★THE TIMEOUT IS NOT DERIVED FROM THE TURN RATE, BECAUSE THIS SIDE DOES NOT KNOW IT. A first
> version computed 2 x (120 deg / 0.12 rad/s) = 35 s, taking 0.12 from the controller's code
> default — and the live config sets LockOnMaxYawRps = 0.06, at which one step takes 35 s exactly.
> Every step would have timed out at the instant it completed. A number derived from an assumption
> about the other agent is not derived, it is guessed with extra steps. So state the assumption
> instead, at the only level a producer can honestly make it: a base that cannot turn 120 degrees
> within two minutes is failing in a way worth reporting. Being generous costs nothing, because
> the sequence advances on MEASURED heading and a step that times out leaves it where it was.
> ★THE TIMEOUT CAN NOW BE DERIVED, BECAUSE THE RATE IS NO LONGER AN ASSUMPTION. The note that
> used to stand here said a number derived from a guess about the other agent "is not derived, it
> is guessed with extra steps" -- and it was right, while the producer had no way to state the
> rate. It states it now, through the contract, so the step time follows from a number both sides
> agree on. Four times the nominal step, floored at 30 s: generous, because a base has to
> accelerate into the turn and the sequence advances on MEASURED heading, so a step that times
> out simply leaves it where it was.

## `RoomSceneGraph::dsr_update_calibration`

<!-- original line 3066 -->
> ★THE ACTIVE HALF IS OFF UNLESS ASKED FOR, and even then it is not triggered by a threshold. The
> offer carries its expected information gain in nats and competes in the controller's EFE selection
> with every exploration cell; it wins only when knowing the motion model better is worth more than
> the next thing the robot could look at, and it extinguishes itself as the posterior sharpens
> because the quantity it advertises genuinely falls to zero. Measured in the unit test: 3.46 nats
> cold, 0.01 nats after 400 s of ordinary turning, 3.70 nats after 400 s of driving straight.

<!-- original line 3131 -->
> ── HAND THE CLOSURE TO THE ESTIMATOR THAT PRICES THE MANOEUVRE ──────────────────────────
> Only on the edge where a NEW block closed, so one closure is offered exactly once. This is
> the feedback that was missing: the offer is priced from the batch estimator's information
> on k_omega, the batch estimator learned only from episodes, and episodes need the optimizer
> to fire — which it did on 1 cycle in 599 during a pivot. So the manoeuvre could not lower
> its own price and re-offered for ever. Queued, not applied: the estimator belongs to the
> localiser thread.

<!-- original line 3164 -->
> ★★★AND ON DISK, BECAUSE THIS IS THE PRODUCT. Everything else in this file is a diagnostic;
> the closure is the MEASUREMENT the robot spent a two-minute detour to make, and it existed
> only as a terminal print — gone with the scrollback, unreadable by anyone not watching at
> the moment it happened, and impossible to compare across runs. Written whether or not it is
> `usable`, because "the pivot closed and resolved nothing" is a result about this robot too.
> Beside it goes the ONLINE estimator's own answer for the same quantity: the closure is
> map-free and survey-free, the estimator is neither, and the whole value of having both is
> the comparison. Reading one without the other was never the point.

<!-- original line 3234 -->
> ★FALL THROUGH AND RE-ARM IN THIS SAME CYCLE. Returning here left the node in
> JustCompleted for one cycle, and JustCompleted is not claimable -- so the selector fell
> straight to the next candidate and the controller claimed IT. That candidate is a
> standpoint several metres away, so a ONE-CYCLE GAP IN THE OFFER COSTS AN ENTIRE COMPETING
> TRAVERSAL. Observed live 2026-08-24:
>   afford_calib (JustCompleted) gain 0.949 score  1.434   <- higher score, not claimable
>   afford_room  (Offered)       gain 0.181 score -0.278   <- selected
> The robot then drove 8.1 m and turned 269 deg before the pivot could offer its next step.
> ★KEEP THE PRICE OF A STANDING OFFER CURRENT. The offer itself must not be republished while it
> stands -- one live offer at a time -- but its advertised gain is a valuation, and this producer
> recomputes it every cycle. Leaving the stale figure on the wire had afford_calib advertising
> 4.1745 nats while its true marginal value had fallen to 0.356, and the selector choosing on it.

<!-- original line 3249 -->
> ── WHY THERE IS (OR IS NOT) AN OFFER ─────────────────────────────────────────────────────────
> The consumer's transcript records what it was told; this records what this side DECIDED, which
> is the other half and the half that has been guessed at. Every early return below is a reason
> the pivot went quiet, and from outside they are indistinguishable -- the node simply sits there.
> Deduplicated on the text, so this is one line per change of reason, not per cycle.
> ★DEDUP ON A KEY, NOT ON THE TEXT, AND ONE KEY PER CHANNEL. Holding a single "last line" while
> TWO lines alternate defeats the dedup completely -- each one differs from the other, so both
> print every cycle. Measured: 18690 lines and 1.3 MB in eight minutes, 40 lines/s, for a trace
> whose whole purpose is to be one line per CHANGE. And the key must exclude quantities that
> merely drift: the state line carries the gain for reading, but a true gain moving in the third
> decimal is not a decision and must not re-print the line.

<!-- original line 3330 -->
> ★★★THE CONTRACT IS REWRITTEN BEFORE EVERY OFFER, BECAUSE THE RATE IS NOT CONSTANT ANY MORE.
> The manoeuvre runs its blocks at different angular rates on purpose — a closure at rate w
> measures k + b/w, so one rate cannot separate the scale from the bias — which means the rate
> the consumer is asked to turn at CHANGES partway through, and so does the patience that rate
> implies. Writing the contract once at node creation would have left every block after the
> first executing at the FIRST block's rate, silently collapsing the two closures into one and
> making the separation a subtraction of two identical numbers, while every log still read
> correctly.
> ★It is safe to rewrite now, and was not before: the consumer latches the contract per
> (node_id, PROPOSAL) since 71a8c10, so it re-reads on every new bearing. Under the old node-id
> latch this write would have been ignored for the whole sequence.

<!-- original line 3356 -->
> ★ (controller Task 8 ruling 2) the affordance target yaw is the FORWARD heading (+x at 0, CCW) for every writer —
>   the NBV reach poses (common/nbv/viewpoint_score.h) and door_concept's orient azimuth. calib_bearing_rad_ is a BODY
>   angle (theta from room<-robot R, whose forward is +y), so the published facing is bearing + pi/2.

<!-- original line 3372 -->
> Only NOW is an offer live on the wire — see CalibChannel::mark_offered. Latching inside
> offer() instead deadlocked the channel: the node's creation cycle deliberately skips the
> publish, so the latch was set on an offer that never reached the graph and nothing could
> ever clear it.

## `RoomSceneGraph::dsr_update_entry_relocalisation`

<!-- original line 3385 -->
> ★ ENTRY RELOCALISATION (user 2026-11-01: "localization close to the walls will always be worse; that is the reason to switch to
>   the room affordance just after crossing — bias it to the room centre, so we favour relocalization"). After a crossing the
>   robot stands at the doorway, the walls close, the localiser at its weakest (warm16/19/20: R1 after the swap, residual
>   0.07 m). The first afford_room in the room entered is the free standpoint nearest the room's centroid (area-weighted, the
>   published outline), where the walls are far and all in view; once the robot is there (within the body's own reach of it)
>   the normal planners take over. Returns true while it owns afford_room.

<!-- original line 3421 -->
> The consumer's answer ends it too (entry_reloc.h; explore_spike1: the centre was handed back and never reached). The
> completion event is one-shot and the layout explorer is locked out while this runs, so it is consumed here.

## `RoomSceneGraph::dsr_update_affordance`

<!-- original line 3451 -->
> While the start-up proto is still proto, the layout is what is unknown, not the pose against a known
> layout: the live LAYOUT explorer drives afford_room. The EpistemicPlanner takes over at promotion,
> seeded with the promoted polygon (promote_startup_proto).
> TESTING BEHAVIOUR (2026-10-10): after promotion, while the refiner holds CONTESTED cells (edits that nearly pay),
> the layout explorer runs again with "contested cells a standpoint would see" as the gain — a look that decides
> an edit. Empty contested set = nothing to test = the pose planner as before.
> (and a partly remembered room until the explorer is `finished` — room_explored.h; P(explored) from each plan)
> what the ZED is offered of the boundary this frame (camera_coverage.h, Task 12)
> just crossed: the room's centre first (user 2026-11-01)

<!-- original line 3527 -->
> ★ GUARD ON HAVING A TARGET, NOT ON pub_ok_. pub_ok_ answers "did the LAST publish call
> re-arm the node", and once the node IS armed every subsequent publish correctly declines as
> a no-op — so pub_ok_ reads false on ~97% of cycles, including the one where the refusal
> arrives. Guarding on it skipped the de-prioritisation exactly when it was needed: the
> planner kept re-choosing the refused cell, publish_target declined it as unchanged, nothing
> was ever Offered again, and the refusal protocol's second half — "so the producer sends a
> NEW one" — never happened. The condition that matters is simply that we know which cell was
> refused.
> ★KEYED ON THE ARMED CELL. pub_tx_/pub_ty_ move on every publish ATTEMPT, declined ones
> included, so by the time a refusal is consumed they may name a cell the consumer was never
> offered — de-prioritising the wrong one and leaving the refused cell at full score.
> (5535c6f's point survives: the guard is on KNOWING the cell, never on pub_ok_.)
> ★★★A FACT ABOUT THE APPROACH IS NOT A FACT ABOUT THE WORLD. Infeasible ("the body does not
> fit at that pose") and Unreachable ("no route from where I am") are the consumer's own
> measurements, added 2026-08-19 to replace the silent standpoint substitution that reported
> them as SATISFIED. They are handled exactly as a refusal here, and that is deliberate: the
> planner wants the same thing from all three — stop proposing this cell for a while — and
> NOTHING WAS OBSERVED in any of them, so `observed` stays false and refresh_belief() is not
> called. The cell keeps its neglect: it is still unexplored, because it still is.
> ★The de-prioritisation is note_attempt/attempt_suppressor — a decaying SCORE term, never a
> stamp in the visit grid and never a blacklist — so a cell that was unreachable only because
> a door was shut or the robot was parked badly returns on its own once the suppressor decays.
> ★A cost, not an information update: this is rule 5 of the protocol design. A reachability
> failure may change what is cheap to look at; it must never change what is believed to be seen.

<!-- original line 3587 -->
> Throttled progress report while the controller owns the claim. Counts THIS execution
> episode only (reset below when no claim is held) and reports the quantities the
> watchdog actually decides on — current distance, best approach so far, and seconds
> since that best improved. A previous version used a never-reset static cycle counter,
> which made a perfectly normal drive look identical to a deadlock.

<!-- original line 3635 -->
> ★★★RULE 3: EVERY CLAIM IS A LEASE, AND A LEASE DOES NOT ASK PERMISSION.
> `break_execution_stall` already watches a claimed affordance — but it needs the planner
> to hold a target and it measures approach PROGRESS, so it cannot fire when the consumer
> has dropped its target and plan while still holding the claim. That is the measured
> failure: 12% of live records read `Executing` with the consumer holding no target at
> all, and the producer had no escape whatsoever. TLA+ agrees — with a stuttering consumer
> `ProducerLive` is VIOLATED even with the unclaimed-offer timeout, because that only
> covers Offered-and-unclaimed. An independent review named it before seeing either.
> ★So: an unconditional cap on how long a claim may be held, on OUR clock, regardless of
> what the consumer's internal state is or whether we can see it. Generous — well above
> any real approach and above EXEC_STALL_TIMEOUT_S, so it is a backstop for the case the
> progress watchdog structurally cannot see, never a competitor to it.

<!-- original line 3665 -->
> ★UNCLAIMED-OFFER TIMEOUT. `a` is the consumer's claim; if the node is still merely pending
> after this long, nobody is coming. Retire it and let select_target choose elsewhere —
> otherwise room waits on a consumer that has already declined, for up to 100 s (measured).

<!-- original line 3688 -->
> ★A COMPLETION IS EVIDENCE ABOUT THE CELL THAT WAS ARMED. This branch exists to catch
> a completion whose edge the 200 ms poll missed, but it reads a LEVEL, and the level
> says only "not pending" — it stays true until something re-arms. Retiring whatever
> the planner happens to hold on that basis charged a completion to a cell that was
> never offered, once per cycle. Measured 2026-08-19: (-1.50,-3.38) retired at ~20 Hz
> with the robot 1.32 m away.
> ★⚠DO NOT ADD AN `else clear_target()` HERE. I tried exactly that and it re-selected
> every cycle from candidates separated by less than the noise, flipping the published
> cell ~10x/s — 373 distinct cells in 97 s, far worse than the loop it replaced.
> Holding the target is correct; the publish path re-arms it when it differs.

<!-- original line 3726 -->
> update_target() declined to produce one. Silent until now, which made this
> indistinguishable from "the publish path is not running at all". Two ways to get here:
> the planner is mid-dwell with a cleared target, or evaluate_targets bailed before the
> STARVED diagnostic (room bounds / robot state not yet set).

## `RoomSceneGraph::break_execution_stall`

<!-- original line 3887 -->
> ── INV-2: MEASURE PROGRESS AGAINST WHAT THE CONSUMER SAYS IT IS DRIVING TO ─────────────────
> ★★★THIS WATCHDOG WAS THE WRONG END OF A BROKEN PROTOCOL (2026-08-23). It measured
> distance-to-OUR-latest-publication, and we are free to republish whenever the next-best-view
> moves — which, for a viewpoint scored by information gain, is precisely when the robot arrives.
> So the sequence was: robot closes on proposal n; gain there collapses; we publish n+1 somewhere
> else; the consumer is mid-approach and holds n; the distance we are watching now GROWS; we call
> it "no approach progress" and abandon a target the robot was three millimetres from reaching.
> Measured that day, one 11.4 min run: 74 target moves, ALL with the robot inside 1 m, median
> 0.318 m; d_target bottomed at 0.253 m against the consumer's 0.25 m threshold; ZERO arrivals.
> ★The consumer now publishes the pose it is actually driving to — AFTER its own repairs, which we
> never used to see either — on an `executing` edge it owns. That is the only pose about which
> "is it making progress" is a meaningful question, so it is the one this clock watches.
> ★DEGRADATION: `claimed && !claim` means a consumer that has not been rebuilt against the new
> cortex header. It cannot tell us what it is doing, so we fall back to our own target exactly as
> before — worse, but honest, and it ends when that agent is rebuilt. Distinguishing this from
> "nobody is driving" is the whole reason read_executing reports the two separately.

<!-- original line 3907 -->
> ── INV-4: A STALE EPOCH IS A DISAGREEMENT, AND IT IS OURS TO SETTLE ────────────────────────
> The consumer is executing an older proposal than the one we are offering. That is NOT a fault on
> either side — a proposal it accepted was legitimately superseded — and it is exactly the state
> that used to be invisible. We own the decision. We WAIT, because a viewpoint the robot is about
> to reach is worth more than a marginally better one it would have to drive to; the clock below
> still runs, against the right pose, so a consumer that genuinely cannot get there is still
> released. To preempt instead, publish a withdrawal — do not simply keep republishing and hope.

<!-- original line 3938 -->
> (Re)arm on a fresh claim or on the WATCHED pose moving — which is now the consumer changing what
> it drives to, not us changing our mind. Re-arming on our own republish is what let this clock be
> reset by the very event it should have been immune to.

## `RoomSceneGraph::log_table_landmarks`

<!-- original line 4089 -->
> TYPE-ATTRIBUTED reads (CLAUDE.md): checked against the REGISTER_TYPE in dsr_attr_name.h at
> COMPILE time. The previous form looked the attribute up by string in the raw attrs() map and
> called Attribute::dec(), which consults the declared type not at all — so when the producer
> changed table_detection_alive from int to bool this threw "INT is not selected, selected is
> BOOL" at runtime instead of failing the build here.

## `RoomSceneGraph::wall_naming`

<!-- original line 4312 -->
> ── ONE FLOOR AND ONE WALL SET PER ROOM (2026-10-11, door crossing) ────────────────────────────────────
> The first room keeps the historical names (floor, wall_<i>, meshes/floor.obj); a room entered through a door
> prefixes its own name, so its walls neither collide with the first room's names nor are mistaken for them.

## `RoomSceneGraph::insert_wall_node`

<!-- original line 4369 -->
> The pose is unchanged by the re-parenting: floor->room is the identity, so (mid, yaw)
> still reads in ROOM coordinates, which is what every consumer of a wall quad assumes.
> A wall's pose is a PARAMETER re-estimated by the layout, not a time series: cortex's static writer (one block, no stamps,
> rt_static) answers every timestamped query Exactly. The timed writer gave it a ring stamped "now", so every query at a
> capture stamp through a wall reported a clamp it had not earned (cortex 3345b8b, dsr_rt_api.h insert_or_assign_edge_RT_static).

## `RoomSceneGraph::sync_walls_to_polygon`

<!-- original line 4407 -->
> A FOREIGN CHILD is any edge leaving the wall: room_concept hangs nothing from its walls, door_concept
> hangs its doors (RT wall->door). Its room-frame position (wall RT ∘ child RT; floor->room is the identity)
> is what matches the wall to an edge — the door is where it was seen, the wall may be stale (try32).

## `RoomSceneGraph::publish_wall_seen_prob`

<!-- original line 4473 -->
> ── P(THIS WALL IS REAL) → obj_exist_prob on the wall node (2026-11-12, for ltsm's per-edge extent) ───────────────────
> A wall of the outline is either a wall or an edge the outline closed across space that holds none (clean53: the phantom
> walls closing the DOOR_1 arm). Model: rc::walls::wall_real_prob (wall_support.h) — per one-cell stretch, where the run
> of free cells that reaches the wall ENDS, scored "wall here" against "closed across empty space" with the refiner's own
> fitted sigma / eps / ell and R_eff = A / P; never-observed stretches contribute nothing (occlusion is not absence) and an
> unobserved wall reads the prior 1/2. It replaced the mean "seen" fraction along the wall, which read 0.7-0.9 on real
> walls with furniture in front and ~0 on an edge only ever viewed edge-on (clean55/56 false recognitions).
> Not published before the refiner's first fit (no sigma / eps / ell yet): the attribute stays as it was.
> Skipped on a recalled visit — the raster restarts at the crossing, so most of a remembered room reads unobserved while
> the remembered value (carried by ltsm with the node) is the better one.

## `RoomSceneGraph::dsr_create_wall_nodes`

<!-- original line 4539 -->
> One floor and one wall set per room (wall_naming): the guard below used to treat ANY wall in the graph as
> this room's and re-hang it onto this floor.

<!-- original line 4599 -->
> A room node without a `level` cannot parent an RT edge (DSR throws). A room ltsm has just swapped in can be visible
> before its attributes land (recog_try24: room_concept aborted on exactly this, right after RoomSwap). Not yet a room
> to build on — retry next cycle.

## `RoomSceneGraph::cleanup_room_graph_nodes`

<!-- original line 4679 -->
> This agent's own intentions first, by name: other agents hang theirs from the room too (door_concept's
> aff_door_look_place_*), and only their producer may delete them (LIFECYCLE ownership; trace S2 — every
> S2 of 11-17/18 was this loop at teardown, room_concept stopping before door_concept). Deleting the room
> drops their has_intention edges; their owner removes the nodes on its own exit.

## `RoomSceneGraph::resolve_overlays_from_graph`

<!-- original line 4699 -->
> ── Overlays, resolved as soon as the graph can name the robot and the place ────────────────────
> ★ CALLED BEFORE THE LAYOUT IS LOADED, on purpose. It used to live at the end of
>   check_init_graph_is_valid(), which runs AFTER initialize_room_model_from_svg() — so the scenario
>   overlay set RoomLayoutSvg long after the SVG had been read, and the whole scenario axis was
>   inert while looking correct in the log. Idempotent, and still called from the old site, so
>   neither ordering can silently drop it.

<!-- original line 4754 -->
> ── The platform overlay, applied HERE because this is where the robot names itself ──────
> One config for every robot: the shared 95% is written once, and the handful of values that
> are PHYSICAL — measured on one machine and meaningless on another — come from a per-robot
> section. Keeping two whole files apart so those few could differ is what let the rest
> drift, and the drift is what cost the time: a producer fix that landed and was ignored
> because a flag was true in one file and false in the other.
> ★ ANNOUNCED, never silent. A machine quietly running another machine's constants is the
>   failure this exists to prevent, so it says what it changed — and says so too when a
>   robot has no section, because "nothing was overlaid" and "the overlay did not match"
>   look identical in the values afterwards.
> ── SCENARIO: where the robot is, which is not what it is ───────────────────────────────
> ★ REFUSES TO START if the attribute is absent. Falling back to whatever layout happens to
>   be in the file would localise the robot against the wrong floor plan — and it would look
>   like a localiser fault, not a configuration one, because every number downstream stays
>   self-consistent. There is no safe default for "which building am I in".
>   Absent means robot_concept did not publish it: either it predates scenario_name, or its
>   own `scenario` key is unset. Both are fixed in one line, and neither is worth guessing.

## `RoomSceneGraph::update_outline_information`

<!-- original line 4874 -->
> ═══════════════════════════════════════════════════════════════════════════════════════════════════════════
> LAYOUT REFINEMENT AFTER PROMOTION (2026-10-10, layout_refiner.h)
> ═══════════════════════════════════════════════════════════════════════════════════════════════════════════

## `RoomSceneGraph::step_layout_refiner`

<!-- original line 4905 -->
> the room left is frozen while one of its doors is crossed (v4, step 4)

<!-- original line 4925 -->
> ★ A RE-ENTERED ROOM IS NOT RE-REFINED FROM THE DOORWAY (2026-10-18). Its outline is the one refined during its
>   own survey; the free-space record restarts empty at the crossing, so five seconds later it holds only the
>   cone visible from the doorway, and every part of the outline outside that cone reads as claimed-but-unswept.
>   Live try54: 5 s after "room_1 RE-ENTERED", the refiner slid two edges ~0.3 m and cut a 4.1 m² notch, door_1
>   was then seated 2.1 m inside the room, the through-door returns became a 1.4 m misfit, and the localiser
>   searched itself 6 m away. Evidence still accumulates (it costs nothing and is the record a later survey
>   would start from); the remembered outline is just not edited on this visit.

<!-- original line 4936 -->
> ★ THE OUTLINE'S POSTERIOR IS UPDATED ON EVERY VISIT, EDITED OR NOT (2026-12-05, outline_information.h): what this
>   visit's evidence says about each edge is added to what memory restored. Only the EDIT is withheld on a recalled
>   visit (below); the information about where the remembered walls are is exactly what that evidence measures.

<!-- original line 4941 -->
> the refiner's EXACT inputs, so a refinement can be replayed offline without re-deriving the evidence
> (a replay rebuilt from the LiDAR recording did not reproduce the live edits on synthetic room 2)


## `RoomSceneGraph::dsr_update_affordance` (comment corrected 2027-01-02: it no longer described the code)

```cpp
        // ★ IT DOES NOT STEER THE ROBOT. Which cell comes next is the visit grid's job
        // (mark_target_finished → IoR), which de-prioritises the just-attempted cell on BOTH outcomes
        // by design — otherwise the planner re-proposes the cell the robot is standing on — and lets
```

## `RoomSceneGraph::dsr_update_affordance` (comment corrected 2027-01-02: it no longer described the code)

```cpp
        // merely clear the target, the same cell wins the next selection and the pair loops: offer,
        // instant refusal, offer. mark_target_finished() is the operator that exists for this: it
        // stamps the cell into the visit grid so its neglect drops to ~0 and recovers over
        // ior_decay_time, so the cell is de-prioritised for a while and then genuinely retried.
        // ★No blacklist and no threshold: a cell refused only because the robot happened to be parked
```

## `RoomSceneGraph::break_execution_stall` (comment corrected 2027-01-02: it no longer described the code)

```cpp
    // Give up on this target: release the controller's claim and fold the failure into the visit
    // grid, so the neglect drive that chose this cell reads ~0 there and the next selection goes
    // somewhere else. The cell is NOT blacklisted — its neglect recovers over IorDecayTime, so a
    // target that was only transiently blocked is retried later on its own.
```

## `RoomSceneGraph::sync_walls_to_polygon` (comment corrected 2027-01-02: it no longer described the code)

```cpp
        rt_api_->insert_or_assign_edge_RT_static(floor.value(), w.id(),   // a parameter, not a time series (see make_wall)
```

## `RoomSceneGraph::check_init_graph_is_valid` (comment corrected 2027-01-02: it no longer described the code)

```cpp
    // The RT edge is written parent=<robot node>→child=room, so the SDF must fit the lidar in THAT
    // node's frame; otherwise the published pose is off by the fixed <robot>→base offset (e.g. Shadow→
    // body ≈ 4.5 cm z here) — a z-only error today, but wrong to publish. Deriving the frame from the
    // robot node (instead of a hardcoded "body") locks the optimisation frame to the write target so
    // they can never drift. Empty LIDAR_ROBOT_FRAME = auto-derive; a non-empty config value overrides.
```
