// RoomSceneGraph affordances: room epistemic affordance, entry relocalisation, and stall breaking.
#include "room_scene_graph.h"
#include "entry_reloc.h"
#include "../../common/affordance_protocol/affordance_protocol.h"
#include "../../common/status_stream/status_sink.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <limits>
#include <QtCore/qdebug.h>

namespace rc
{
void RoomSceneGraph::monitor_affordance()
{
    if (G_)
        affordance_manager_.monitor_execution(G_);
}

void RoomSceneGraph::on_controller_lost()
{
    if (!G_)
        return;
    if (affordance_manager_.release_execution_claim(G_))
    {
        layout_target_.reset();   // the live layout explorer re-plans on its next cycle
        if (epistemic_)
            epistemic_->epistemic_planner().clear_target();
        qWarning() << "[Presence] released stale afford_room execution claim after controller loss";
    }
}

///////////////////////////////////////////////////////////////////////////////
// ★ SIGNAL AS THE WAKE-UP, LEVEL AS THE TRUTH. The graph tells us the instant epistemic_pending or
// aff_outcome changes on our own affordance node, so a consumer that claims and finishes inside one of
// its cycles can no longer slip between two of our polls. We still only LATCH here and let the compute
// loop consume it: DSR updates can coalesce under CRDT churn, so an edge-only design would be racy in
// the other direction — monitor_execution re-reads the node and decides from the level.
void RoomSceneGraph::on_affordance_attr_changed(std::uint64_t node_id)
{
    if (G_ == nullptr or node_id == 0) return;
    if (node_id == affordance_manager_.managed_node_id()) affordance_manager_.monitor_execution(G_);
    // ★THE SECOND NODE NEEDS THE SAME WAKE-UP. Without this the calibration channel would poll only,
    // and a consumer that claims and finishes inside one of our cycles slips between two polls —
    // which is the exact race that wedged the first pair.
    else if (node_id == calib_manager_.managed_node_id()) calib_manager_.monitor_execution(G_);
}

// Entry relocalisation: after crossing into a new room, direct the first afford_room to the free
// standpoint nearest the published outline's area-weighted centroid (away from doorway walls) until
// reached, completed, or pose precision matches the reference. Returns true while it owns afford_room.
bool RoomSceneGraph::dsr_update_entry_relocalisation(const rc::RoomConcept::UpdateResult& res)
{
    if (not entry_reloc_ or fs_published_.size() < 3) return false;
    const Eigen::Vector2f robot_pub = T_pub_int_ * res.robot_pose.translation();
    if (not entry_reloc_target_pub_.has_value())
    {
        // area-weighted centroid of the published outline (shoelace)
        double a2 = 0.0, cx = 0.0, cy = 0.0;
        for (std::size_t i = 0; i < fs_published_.size(); ++i)
        {
            const auto& p = fs_published_[i];
            const auto& q = fs_published_[(i + 1) % fs_published_.size()];
            const double cr = double(p.x()) * q.y() - double(q.x()) * p.y();
            a2 += cr; cx += (p.x() + q.x()) * cr; cy += (p.y() + q.y()) * cr;
        }
        if (std::abs(a2) < 1e-9) return false;
        const Eigen::Vector2f centroid(static_cast<float>(cx / (3.0 * a2)), static_cast<float>(cy / (3.0 * a2)));
        // the free standpoint nearest it: the body clear of the outline (an L's centroid can lie outside the room)
        rc::layout::ExplorerParams ep;
        const float body = 0.5f * std::hypot(params_->ROBOT_WIDTH, params_->ROBOT_LENGTH);
        rc::layout::FeasibleGrid grid(fs_published_, ep.cell, body + 0.15f);
        entry_reloc_target_pub_ = grid.nearest_free(centroid);
        rc::status::print("[entry-reloc] '{}': afford_room -> the room's centre ({:.2f},{:.2f}) (centroid ({:.2f},{:.2f})), "
                          "robot at ({:.2f},{:.2f}) — relocalise away from the walls before anything else\n", room_node_name(),
                          entry_reloc_target_pub_->x(), entry_reloc_target_pub_->y(), centroid.x(), centroid.y(),
                          robot_pub.x(), robot_pub.y());
    }
    const Eigen::Vector2f t = *entry_reloc_target_pub_;
    const float reach = 0.5f * std::hypot(params_->ROBOT_WIDTH, params_->ROBOT_LENGTH);
    const bool at_centre = (robot_pub - t).norm() <= reach;
    // Also end on any consumer completion event (entry_reloc.h); the event is one-shot and consumed here
    // while the layout explorer is locked out.
    const bool claim_completed = affordance_manager_.consume_completion_event();
    const float det = res.covariance.determinant();
    const float gain = entry_pose_ref_.gain(det > 0.f ? std::log(det) : std::numeric_limits<float>::quiet_NaN());
    if (not rc::entry::still_relocalising(at_centre, claim_completed, gain))
    {
        entry_reloc_ = false;
        entry_reloc_target_pub_.reset();
        if (not at_centre and not claim_completed)
            rc::status::print("[entry-reloc] '{}': the pose is already as good as this localiser typically gets in a room (ln det {:.2f} "
                              "vs median {:.2f}): nothing to relocalise — the room's planners take afford_room over\n", room_node_name(),
                              det > 0.f ? std::log(det) : 0.f, entry_pose_ref_.reference.value_or(0.f));
        else if (at_centre)
            rc::status::print("[entry-reloc] '{}': at the centre — the room's planners take afford_room over\n", room_node_name());
        else
            rc::status::print("[entry-reloc] '{}': the centre was completed by the consumer (outcome={}) {:.2f} m away — the room's "
                              "planners take afford_room over\n", room_node_name(),
                              rc::affordance::to_string(affordance_manager_.last_outcome()), (robot_pub - t).norm());
        return false;
    }
    const float yaw = std::atan2(t.y() - robot_pub.y(), t.x() - robot_pub.x());   // the arrival heading: LiDAR sees all round
    affordance_manager_.publish_target(G_, dsr_room_id_, t.x(), t.y(), yaw, /*gain=*/gain,
                                       [this]() { trigger_layout_(); }, [this]() { trigger_layout_(); });
    return true;
}

void RoomSceneGraph::dsr_update_affordance(const rc::RoomConcept::UpdateResult& res)
{
    if (!G_ || !room_node_created_) return;
    // Routing for afford_room:
    // - While proto, or after promotion while the refiner holds contested cells, or in a partially
    //   remembered room, or during open camera coverage: the layout explorer drives afford_room.
    // - Otherwise, the EpistemicPlanner drives afford_room (seeded at promotion).
    observe_camera_cover(res);   // update ZED boundary coverage this frame (camera_coverage.h)
    if (dsr_update_entry_relocalisation(res)) return;   // just crossed: target room centre first
    if (const float det = res.covariance.determinant(); det > 0.f) entry_pose_ref_.add(std::log(det));   // steady state only
    if (layout_explorer_owns_room()) { dsr_update_layout_affordance(res); publish_plan_explored(); return; }
    publish_explored(explored_.settled(room_node_name()));   // nothing left for the explorer: p = 1 (room_explored.h)
    if (!epistemic_) return;

    auto& planner = epistemic_->epistemic_planner();

    // Always update robot state so mark_and_refresh uses the correct position.
    epistemic_->set_robot_state(res.robot_pose, res.covariance);
    if (room_concept_ != nullptr)
        planner.set_pose_hypotheses(room_concept_->pose_hypotheses());

    // Mirror the exploration DRIVE into the localiser CSV every cycle, whether or not anything
    // completed. The drive is a continuous quantity (the scoring prior's precision decaying as
    // exp(-age/belief_forget_time)) and the completions are rare events punctuating it, so the only
    // way to see whether gating refresh_belief on Satisfied actually keeps the drive alive is to have
    // BOTH on the same time axis. Logging only at completion would sample the curve exactly where it
    // is discontinuous and nowhere else.
    if (room_concept_ != nullptr)
    {
        const auto tgt = planner.current_target();
        room_concept_->note_exploration_drive(planner.belief_age_s(), planner.belief_decay(),
                                              last_outcome_code_, aff_completions_,
                                              tgt ? tgt->position.x() : std::numeric_limits<float>::quiet_NaN(),
                                              tgt ? tgt->position.y() : std::numeric_limits<float>::quiet_NaN(),
                                              pub_tx_, pub_ty_, pub_ok_);
    }

    if (affordance_manager_.consume_completion_event())
    {
        // ★ COMPLETED IS NOT NEUTRAL. refresh_belief() resets ONE GLOBAL clock, and that clock feeds
        // exactly one thing: the exponential decay of the scoring prior's precision,
        // Y_info *= exp(-dt / belief_forget_time) (epistemic_planner.cpp). It is this agent asserting
        // "I have just explored, so my pose belief is sharp — stop inflating it". That is only true if
        // the look SUCCEEDED. A contract that ran to timeout arrives at the standpoint and completes
        // identically, and refreshing on it lets an attempt that observed NOTHING switch the
        // exploration drive back off.
        // ★ IT DOES NOT STEER THE ROBOT. Which cell comes next is the visit grid's job
        // (mark_target_finished → IoR), which de-prioritises the just-attempted cell on BOTH outcomes
        // by design — otherwise the planner re-proposes the cell the robot is standing on — and lets
        // it back in after ior_decay_time either way. Do not read this gate as "go back and retry
        // there"; it only keeps the drive alive instead of having it reset by a failure.
        // clear_target() runs either way — the affordance is over regardless of how it ended, and
        // holding a finished target would wedge the planner.
        const auto outcome = affordance_manager_.last_outcome();
        const bool observed = rc::affordance::observation_happened(outcome);
        using rc::affordance::Outcome;
        last_outcome_code_ = outcome == Outcome::Satisfied   ? 1
                           : outcome == Outcome::Timeout     ? 2
                           : outcome == Outcome::Refused     ? 3
                           : outcome == Outcome::Abandoned   ? 4
                           : outcome == Outcome::Infeasible  ? 5
                           : outcome == Outcome::Unreachable ? 6
                           : outcome == Outcome::OutsideRoom ? 7 : 0;
        ++aff_completions_;
        rc::status::print("[planner] completion consumed (outcome={}) -> target cleared, {}\n",
                   rc::affordance::to_string(outcome),
                   observed ? "belief refreshed" : "belief NOT refreshed (nothing was observed)");
        std::fflush(stdout);
        // ★ A REFUSAL MUST CHANGE THE NEXT CHOICE, or it is only a label. The consumer refuses when it
        // was ALREADY standing on the proposed standpoint — no approach, nothing observed — and if we
        // merely clear the target, the same cell wins the next selection and the pair loops: offer,
        // instant refusal, offer. mark_target_finished() is the operator that exists for this: it
        // stamps the cell into the visit grid so its neglect drops to ~0 and recovers over
        // ior_decay_time, so the cell is de-prioritised for a while and then genuinely retried.
        // ★No blacklist and no threshold: a cell refused only because the robot happened to be parked
        // on it comes back into play on its own once the robot has moved on.
        // Guard de-prioritisation on knowing armed_tx_/armed_ty_ (never on pub_ok_, which is false whenever
        // publish_target declines as an unchanged no-op, and not on pub_tx_/pub_ty_, which move on declined attempts).
        // Refused, Infeasible, Unreachable, and OutsideRoom are reachability failures with nothing observed:
        // keep `observed` false (do not refresh_belief) and de-prioritise the armed cell via the decaying
        // attempt suppressor without altering its neglect.
        const bool approach_failed = outcome == Outcome::Refused
                                  or outcome == Outcome::Infeasible
                                  or outcome == Outcome::Unreachable
                                  or outcome == Outcome::OutsideRoom;
        // ★OUTSIDE_ROOM IS OUR OWN BUG, AND IT SAYS SO. The consumer is reporting that this agent
        // proposed a standpoint that is not inside the room polygon this agent published. It is
        // handled like the others so the run continues, but it is worth its own line: no amount of
        // driving fixes a cell that does not exist in the layout.
        if (outcome == Outcome::OutsideRoom)
            rc::status::print("[planner] ★the consumer says ({:.2f},{:.2f}) is OUTSIDE the room layout — "
                       "that cell should never have been offered; check the exploration grid extent "
                       "against the room polygon\n", armed_tx_, armed_ty_);
        if (approach_failed and not std::isnan(armed_tx_) and not std::isnan(armed_ty_))
        {
            planner.mark_target_finished(Eigen::Vector2f(armed_tx_, armed_ty_));
            rc::status::print("[planner] {} at ({:.2f},{:.2f}) — nothing observed there; cell de-prioritised "
                       "(decaying attempt suppressor, neglect untouched), selecting elsewhere\n",
                       rc::affordance::to_string(outcome), armed_tx_, armed_ty_);
        }
        planner.clear_target();
        planner.mark_and_refresh();   // keep path trail live in viewer
        if (observed)
            planner.refresh_belief(); // just finished exploring → belief fresh (restart forget clock)
        return;
    }

    if (affordance_manager_.is_executing(G_))
    {
        planner.mark_and_refresh();   // stamp path + refresh IoR overlay during navigation
        planner.refresh_belief();     // actively exploring → hold belief fresh; forgetting only when idle

        // Liveness: the planner is idle for as long as the claim is held, so a controller that can
        // never reach this target would park the whole run here. Break the claim if the robot stops
        // closing on it. Falls through to a fresh selection on the same cycle.
        if (!break_execution_stall(planner.robot_pos()))
        {
            // Throttled progress report for this execution episode (counter resets when no claim is held).
            if (++exec_hold_cycles_ % 90 == 0)
            {
                const auto& t = planner.current_target();
                const float dist = t ? (t->position - planner.robot_pos()).norm() : -1.f;
                const float idle_s = stall_tracking_
                    ? std::chrono::duration<float>(
                          std::chrono::steady_clock::now() - stall_last_progress_).count()
                    : 0.f;
                rc::status::print("[planner] afford_room EXECUTING (controller-claimed) — target "
                           "({:.2f},{:.2f}) d={:.2f}m best={:.2f}m no_progress={:.1f}s/{:.0f}s "
                           "episode_cycles={}\n",
                           t ? t->position.x() : 0.f, t ? t->position.y() : 0.f,
                           dist, stall_best_dist_, idle_s, params_->EXEC_STALL_TIMEOUT_S,
                           exec_hold_cycles_);
                std::fflush(stdout);
            }
            return;
        }
        exec_hold_cycles_ = 0;
    }
    else
    {
        stall_tracking_   = false;   // no claim in flight → nothing to watch
        exec_hold_cycles_ = 0;       // per-episode counter, so a normal drive can't look like a stall

        // ---- LEVEL-TRIGGERED completion ------------------------------------------------------
        // consume_completion_event() above is EDGE-triggered off monitor_affordance(), which only
        // polls every 200 ms — miss the Executing→Completed transition once and the planner keeps
        // its target forever. That is not a benign miss: with the target still set, update_target()
        // never reaches select_target(), so the planner re-publishes the SAME target, and since the
        // executor's goal tolerance is looser than our arrival_distance the robot is already inside
        // it — the affordance is claimed and completed instantly, on the spot, over and over, and
        // the robot never moves again. (Symptom: zero [planner] selection lines and a stream of
        // "reached -> REACH (consume immediately)" from the consumer.)
        //
        // Reading the Completed state directly is immune to the poll race: the executor's
        // completion is authoritative about arrival, so retire the target on it and let the next
        // cycle select a genuinely new one. Do NOT gate this on our own arrival_distance — the
        // whole failure is that the two thresholds disagree.
        if (const auto n = G_->get_node("afford_room"); n.has_value() and planner.current_target())
        {
            const bool a = G_->get_attrib_by_name<active_att>(n.value()).value_or(false);
            const bool p = G_->get_attrib_by_name<epistemic_pending_att>(n.value()).value_or(true);
            // Rule 3: cap how long a claim may be held on our clock regardless of consumer state,
            // as a backstop above EXEC_STALL_TIMEOUT_S.
            constexpr std::uint64_t kExecutionLeaseMs = 45000;
            if (a and p and armed_at_ms_ != 0)
            {
                const auto now_ms = static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now().time_since_epoch()).count());
                if (now_ms - armed_at_ms_ > kExecutionLeaseMs)
                {
                    rc::status::print("[planner] afford_room claim held {:.1f}s without completing — LEASE "
                               "EXPIRED, reclaiming ({:.2f},{:.2f}) and selecting elsewhere\n",
                               (now_ms - armed_at_ms_) / 1000.f, armed_tx_, armed_ty_);
                    std::fflush(stdout);
                    armed_at_ms_ = 0;
                    if (planner.current_target())
                        planner.mark_target_finished(planner.current_target()->position);
                }
            }

            // Unclaimed-offer timeout: retire the offer if still pending and unclaimed after kOfferUnclaimedMs.
            constexpr std::uint64_t kOfferUnclaimedMs = 5000;
            if (p and not a and armed_at_ms_ != 0)
            {
                const auto now_ms = static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now().time_since_epoch()).count());
                if (now_ms - armed_at_ms_ > kOfferUnclaimedMs and planner.current_target())
                {
                    rc::status::print("[planner] afford_room OFFERED for {:.1f}s and never claimed — retiring "
                               "({:.2f},{:.2f}) and selecting elsewhere\n",
                               (now_ms - armed_at_ms_) / 1000.f, armed_tx_, armed_ty_);
                    std::fflush(stdout);
                    armed_at_ms_ = 0;
                    planner.mark_target_finished(planner.current_target()->position);
                }
            }
            if (a or p) armed_seen_live_ = true;   // the arming is real: a Completed reading now means it
            if (not a and not p and armed_seen_live_)   // Completed, and we saw it live first
            {
                const auto done = planner.current_target()->position;
                // Level-triggered completion only retires the currently armed target, at most once.
                // Hazard: do NOT add `else clear_target()` here; re-selecting every cycle causes rapid
                // target flipping across near-equal candidates. Holding the target lets publish re-arm it.
                const bool is_armed_target =
                    not std::isnan(armed_tx_) and not std::isnan(armed_ty_)
                    and (done - Eigen::Vector2f(armed_tx_, armed_ty_)).norm() < 0.05f;
                if (is_armed_target and not armed_retired_)
                {
                    armed_retired_ = true;
                    rc::status::print("[planner] afford_room COMPLETED (level-triggered) — retiring target "
                               "({:.2f},{:.2f}) at d={:.2f}m; re-selecting\n",
                               done.x(), done.y(), (done - planner.robot_pos()).norm());
                    std::fflush(stdout);
                    planner.mark_target_finished(done);
                    planner.refresh_belief();
                }
            }
        }
    }

    // Refresh obstacle exclusion zones from DSR graph before selecting the target.
    update_planner_obstacle_footprints();

    // Refresh the localizer's object anchors (validated objects → SE(2) pose landmarks).
    refresh_object_anchors();

    // Ask the planner for the current best target (handles dwell / arrival internally)
    const auto target_opt = planner.update_target();

    if (not target_opt.has_value())
    {
        // Log when update_target() returns nothing (mid-dwell or unset room/robot state).
        if (++no_target_dbg_ % 90 == 0)
            rc::status::print("[planner] update_target() returned NOTHING — no affordance published "
                       "(dwell or unset room/robot state); {} cycles\n", no_target_dbg_);
        std::fflush(stdout);
        return;
    }
    no_target_dbg_ = 0;

    const float tx   = target_opt->position.x();
    const float ty   = target_opt->position.y();
    // Advertise the GROUNDED epistemic value in nats, so afford_room's gain is in the same currency
    // as an object concept's ΔH and the controller can compare them as one EFE term. NOT
    // target.score, which additionally folds in the distance tie-break used only for the room's own
    // internal ranking.
    //
    // The published quantity is MARGINAL pose information (what this vantage adds over the one the
    // robot already occupies) + the destination's neglect information. Marginal rather than
    // absolute because the absolute ΔH reads ~4 nats from anywhere in a room whose layout is a
    // fixed prior — it never falls, so it would advertise "there is something to learn here"
    // forever and permanently out-bid every object affordance. Recomputed LIVE every publish cycle
    // rather than frozen at selection time, so it tracks the pose precision as the robot drives in.
    // The neglect part is unbounded in neglect age, so the gain can never collapse and exploration
    // cannot stall. rotate_in_place switches to the absolute reading — see live_total_epistemic_gain.
    const float gain = planner.live_total_epistemic_gain(target_opt->position,
                                                         target_opt->rotate_in_place);

    // Heading: face toward room centre so the robot maximises wall/corner visibility.
    const float cx  = (planner.room_min().x() + planner.room_max().x()) * 0.5f;
    const float cy  = (planner.room_min().y() + planner.room_max().y()) * 0.5f;
    float yaw = std::atan2(cy - ty, cx - tx);

    // ---- Rotate-in-place (heading recovery) needs a yaw the robot does NOT already hold ----
    // This target's POSITION is the robot's own, so the only executable part of it is the yaw: the
    // consumer's arrival rotation turns in place until the heading matches, then completes. Aiming
    // it at the room centre is therefore a no-op whenever the robot already happens to face that
    // way — the consumer reports "reached" instantly, no rotation occurs, no heading information is
    // gathered, and the next cycle re-proposes a byte-identical target (same position, same yaw,
    // same gain). That identical re-proposal is fatal, not merely wasteful: publish_target refuses
    // to re-arm a Completed affordance whose target is unchanged, so the affordance stays Completed
    // forever and the consumer sits at "no eligible affordance" — the exploration stops dead.
    //
    // Publishing a substantial turn relative to the CURRENT heading fixes both halves: the rotation
    // actually happens (which is the entire point of the recovery), and the commanded yaw advances
    // every cycle, so successive recoveries sweep the full circle instead of colliding as "the same
    // target". kRecoveryTurnRad is a fraction of a full turn, large enough to be unambiguously a
    // real motion and to clear the consumer's heading tolerance.
    if (target_opt->rotate_in_place)
    {
        constexpr float kRecoveryTurnRad = 2.0f;   // ~115°, so three legs cover a full sweep
        yaw = std::atan2(std::sin(planner.robot_theta() + kRecoveryTurnRad),
                         std::cos(planner.robot_theta() + kRecoveryTurnRad));
    }

    // The planner works in the estimator's INTERNAL frame; the node carries the PUBLISHED one (identity
    // unless this room is a promoted start-up proto — see internal_from_published). pub_tx_/armed_tx_ stay
    // internal: they are read back by the planner (mark_target_finished) and the localiser CSV.
    const Eigen::Vector2f t_pub = T_pub_int_ * Eigen::Vector2f(tx, ty);
    const float yaw_pub = yaw + std::atan2(T_pub_int_.linear()(1, 0), T_pub_int_.linear()(0, 0));
    const bool published = affordance_manager_.publish_target(
        G_,
        dsr_room_id_,
        t_pub.x(),
        t_pub.y(),
        std::atan2(std::sin(yaw_pub), std::cos(yaw_pub)),
        gain,
        [this]() { trigger_layout_(); },
        [this]() { trigger_layout_(); });

    pub_tx_ = tx; pub_ty_ = ty; pub_ok_ = published;
    // A new arming is a new affordance instance: latch what is really on the node and re-open the
    // right to retire it exactly once. `published` is the only signal a consumer will ever see it.
    if (published)
    {
        armed_tx_ = tx; armed_ty_ = ty; armed_retired_ = false; armed_seen_live_ = false;
        armed_at_ms_ = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    // ---- Publish trace: the ONLY place that shows why exploration stops ----------------------
    // Everything upstream of here can look healthy while the affordance never returns to Offered:
    // publish_target silently declines when the node is Completed and the proposed target is
    // unchanged, and the planner path that re-proposes an unchanged target prints nothing (it never
    // reaches select_target, because current_target_ is still set). So log the decision itself:
    // the proposed target, whether publish_target accepted it, and the resulting protocol state read
    // back from the graph. Throttled, plus an immediate line whenever the state is not Offered so a
    // stuck Completed/Invalid shows up at once instead of up to 90 cycles later.
    bool active = false, pending = true;
    if (const auto n = G_->get_node("afford_room"); n.has_value())
    {
        active  = G_->get_attrib_by_name<active_att>(n.value()).value_or(false);
        pending = G_->get_attrib_by_name<epistemic_pending_att>(n.value()).value_or(true);
    }
    const char* state = (not active and pending) ? "Offered"
                      : (    active and pending) ? "Executing"
                      : (not active and not pending) ? "COMPLETED(stuck?)" : "INVALID";
    const bool offered = (not active and pending);
    if (++publish_dbg_ % 90 == 0 or not offered)
        rc::status::print("[planner] publish target=({:.2f},{:.2f}) yaw={:.2f} gain={:.3f} rot_in_place={} "
                   "accepted={} -> afford_room state={}\n",
                   tx, ty, yaw, gain, target_opt->rotate_in_place, published, state);
    std::fflush(stdout);
}

///////////////////////////////////////////////////////////////////////////////
// break_execution_stall — see the header for why this watchdog is a threshold on purpose.
bool RoomSceneGraph::break_execution_stall(const Eigen::Vector2f& robot_pos)
{
    if (!epistemic_ || !params_ || params_->EXEC_STALL_TIMEOUT_S <= 0.f)
        return false;

    auto& planner = epistemic_->epistemic_planner();
    const auto  now = std::chrono::steady_clock::now();
    const auto& target_opt = planner.current_target();
    // The affordance we publish through. Resolved here rather than cached: the node can be recreated
    // (a producer restart, a stale-sweep), and a cached id that outlives its node is a lookup that
    // silently answers about nothing.
    const std::uint64_t aff_id = [&]() -> std::uint64_t {
        const auto n = G_ ? G_->get_node("afford_room") : std::nullopt;
        return n.has_value() ? n->id() : 0;
    }();

    // A claim held while the planner has NO target of its own is already inconsistent: nothing is
    // being driven toward, so no amount of waiting can produce a completion. This is reachable right
    // after a completion is consumed (which clears the target) if the claim is not fully torn down,
    // and it is the nastier deadlock of the two because the distance-progress test below has nothing
    // to measure. Time it out on the same clock and release.
    if (!target_opt.has_value())
    {
        if (not stall_tracking_)
        {
            stall_tracking_      = true;
            stall_target_        = Eigen::Vector2f::Zero();
            stall_best_dist_     = std::numeric_limits<float>::infinity();
            stall_last_progress_ = now;
            return false;
        }
        if (std::chrono::duration<float>(now - stall_last_progress_).count()
            < params_->EXEC_STALL_TIMEOUT_S)
            return false;

        const bool released = affordance_manager_.release_execution_claim(G_);
        qWarning() << "[planner] afford_room claimed for" << params_->EXEC_STALL_TIMEOUT_S
                   << "s with NO planner target — inconsistent claim"
                   << (released ? "— execution claim released" : "— no claim to release")
                   << "; re-selecting";
        stall_tracking_ = false;
        return true;
    }

    // A rotate-in-place recovery does not close any distance by construction — it would trip the
    // watchdog every time. It is also self-limiting (it ends when the heading covariance drops).
    if (target_opt->rotate_in_place)
    {
        stall_tracking_ = false;
        return false;
    }

    // INV-2: measure progress against the consumer's `executing` edge pose (including consumer repairs),
    // not our latest offer which may move as the robot arrives. Fall back to target_opt->position only
    // when a consumer claims the affordance without publishing an executing pose.
    bool someone_claims = false;
    const auto claim = rc::AffordanceManager::read_executing(G_, aff_id, &someone_claims);
    const Eigen::Vector2f watched = claim.has_value() ? Eigen::Vector2f(claim->x, claim->y)
                                                      : target_opt->position;
    // INV-4: if the consumer is executing an older epoch than our current offer, wait (the stall clock
    // still guards it against getting stuck). Preemption requires an explicit withdrawal.
    if (claim.has_value())
    {
        const int ours = rc::AffordanceManager::producer_epoch(G_, aff_id).value_or(claim->epoch);
        if (claim->epoch < ours and ++exec_stale_epoch_reports_ % 90 == 1)
        {
            rc::status::print("[planner] afford_room — the consumer is executing epoch {} at ({:.2f},{:.2f}) "
                       "while we are offering epoch {} at ({:.2f},{:.2f}). WAITING: it is closer to "
                       "finishing than to restarting, and the no-progress clock now watches ITS pose. "
                       "Withdraw explicitly if this proposal must be preempted.\n",
                       claim->epoch, claim->x, claim->y, ours,
                       target_opt->position.x(), target_opt->position.y());
            std::fflush(stdout);
        }
    }
    else if (someone_claims and ++exec_stale_epoch_reports_ % 900 == 1)
    {
        rc::status::print("[planner] afford_room is claimed by a consumer that publishes no executing pose "
                   "(pre-rollout). Falling back to measuring against our own target — rebuild it to "
                   "close this gap.\n");
        std::fflush(stdout);
    }

    const float dist = (watched - robot_pos).norm();

    // (Re)arm on a fresh claim or when the watched pose moves.
    if (!stall_tracking_ || (watched - stall_target_).squaredNorm() > 1e-6f)
    {
        stall_tracking_      = true;
        stall_target_        = watched;
        stall_best_dist_     = dist;
        stall_last_progress_ = now;
        return false;
    }

    // Progress = a new closest approach. Requires a real improvement so pose noise alone cannot
    // keep resetting the clock (which would make the watchdog never fire — the failure it exists
    // to catch is precisely one where the robot jitters in place).
    if (dist < stall_best_dist_ - params_->EXEC_STALL_PROGRESS_M)
    {
        stall_best_dist_     = dist;
        stall_last_progress_ = now;
        return false;
    }

    const float idle_s = std::chrono::duration<float>(now - stall_last_progress_).count();
    if (idle_s < params_->EXEC_STALL_TIMEOUT_S)
        return false;

    // Give up on this target: release the controller's claim and fold the failure into the visit
    // grid, so the neglect drive that chose this cell reads ~0 there and the next selection goes
    // somewhere else. The cell is NOT blacklisted — its neglect recovers over IorDecayTime, so a
    // target that was only transiently blocked is retried later on its own.
    const bool released = affordance_manager_.release_execution_claim(G_);
    qWarning() << "[planner] afford_room target (" << target_opt->position.x() << ","
               << target_opt->position.y() << ") abandoned: no approach progress for"
               << idle_s << "s (closest" << stall_best_dist_ << "m)"
               << (released ? "— execution claim released" : "— no claim to release")
               << "; marking visited and re-selecting";

    planner.mark_target_finished(stall_target_);
    stall_tracking_ = false;
    return true;
}
}  // namespace rc
