// RoomSceneGraph calibration and anchors: calibration affordance, obstacle footprints, table landmarks, and object anchors.
#include "room_scene_graph.h"
#include "../../common/affordance_protocol/affordance_protocol.h"
#include "../../common/graph_provenance/creation_stamp.h"
#include "../../common/status_stream/status_sink.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <format>
#include <limits>
#include <locale>
#include <numeric>
#include <ranges>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <vector>
#include <QDateTime>
#include <QtCore/qdebug.h>

namespace rc
{
namespace
{
// A furniture concept node has type()=="object" with its class in object_subtype and its name
// prefix (table_*, chair_*, …). Match either.
bool node_is_object_class(DSR::DSRGraph& G, const DSR::Node& n, std::string_view cls)
{
    if (std::string_view(n.name()).starts_with(cls))
        return true;
    if (const auto s = G.get_attrib_by_name<object_subtype_att>(n); s.has_value())
        return s.value() == cls;
    return false;
}
}  // namespace

///////////////////////////////////////////////////////////////////////////////
// Create afford_calib QUIESCENT, with its contract already on it. Returns true once the node exists
// and may be armed; false on the cycle that creates it, so the contract reaches the wire first.
bool RoomSceneGraph::ensure_calib_node()
{
    if (G_ == nullptr or dsr_room_id_ == 0) return false;
    if (G_->has_node("afford_calib")) return true;

    DSR::Node n = DSR::Node::create<affordance_node_type>("afford_calib");
    G_->add_or_modify_attrib_local<level_att>(n, 3);
    G_->add_or_modify_attrib_local<parent_att>(n, dsr_room_id_);
    G_->add_or_modify_attrib_local<pos_x_att>(n, 300.f);
    G_->add_or_modify_attrib_local<pos_y_att>(n, 260.f);
    G_->add_or_modify_attrib_local<active_att>(n, false);
    // ★NOT PENDING. "Not active and not pending" reads as Completed, which every selector rejects —
    // so the node is inert from the instant it appears until we arm it deliberately.
    G_->add_or_modify_attrib_local<epistemic_pending_att>(n, false);
    // Write the contract before inserting the node: orient with no completion predicate (reaching the bearing
    // completes it). Step patience is 4x the nominal step duration from the contract's yaw rate, floored at 30 s.
    const float step_s = static_cast<float>(calib_.pivot_step_rad() / calib_.pivot_rate_rps());
    const float kStepPatienceS = std::max(30.0f, 4.0f * step_s);
    rc::affordance::write_contract(*G_, n,
        rc::affordance::Contract::orient()
            .stable(2)
            .timeout_s(kStepPatienceS)
            .yaw_rate(static_cast<float>(calib_.pivot_rate_rps())));
    rc::provenance::stamp_creation(*G_, n);   // birth stamp: epoch ms + local ISO-8601

    const auto id = G_->insert_node(n);
    if (not id.has_value())
    { qWarning() << "[calib] failed to create afford_calib"; return false; }
    trigger_layout_();
    rc::status::print("[calib] afford_calib created QUIESCENT with its contract: orient, no predicate — the "
               "rotation IS the goal; {:.0f}s per step, which is patience rather than a prediction. "
               "It will be armed next cycle, so the contract can never be read late.\n", kStepPatienceS);
    std::fflush(stdout);
    return false;                              // arm on the NEXT cycle
}

///////////////////////////////////////////////////////////////////////////////
// afford_calib — the calibration pivot, offered as a sequence of ordinary Orient affordances.
//
// ★THE PASSIVE HALF RUNS UNCONDITIONALLY. Every tour the robot makes serving a standpoint turns, and
// the estimator does not care WHY the robot moved, so ordinary exploration is free calibration data.
// That half commands nothing; it exists so the agent can answer, at any moment, "how well does this
// robot currently know its own motion model" — and so the deliberate manoeuvre can be priced against
// the free data rather than offered blind.
//
// The active half is gated by CALIB_PIVOT_ENABLED and competes in the controller's EFE selection
// via its expected information gain in nats, extinguishing itself as the posterior sharpens.
void RoomSceneGraph::dsr_update_calibration(const rc::RoomConcept::UpdateResult& res)
{
    if (G_ == nullptr or not room_node_created_ or params_ == nullptr or room_concept_ == nullptr)
        return;

    // ── 1. WATCH THE MOTION THE ROBOT IS ALREADY MAKING ─────────────────────────────────────────
    const double t_s = static_cast<double>(res.timestamp_ms) * 1e-3;
    const auto &odo = room_concept_->last_measured_prior();
    const auto &R = res.robot_pose.linear();
    const double theta = std::atan2(static_cast<double>(R(1, 0)), static_cast<double>(R(0, 0)));
    // ── PRICE THE POSTERIOR THAT ACTUALLY STEERS ─────────────────────────────────────────────────
    // The channel's own ScaleEstimator observes and feeds nothing back; the parameters that correct
    // the prediction are room_concept's joint BatchEstimator. Pricing the manoeuvre against the
    // channel's posterior would let the robot decide a pivot is worthless about a quantity nothing
    // consumes, while the estimator steering it still has an uninformed parameter. Hand it the
    // authoritative information on the rotation scale, 1/sigma^2, and let it price what the manoeuvre
    // is really worth. A sigma of 0 means "not solved yet" and must not read as infinite confidence.
    calib_.set_authoritative_information(
        res.calib_sigma_k_w > 0.f
            ? 1.0 / (static_cast<double>(res.calib_sigma_k_w) * res.calib_sigma_k_w)
            : 0.0);

    calib_.note_motion(t_s, res.robot_pose.translation().x(), res.robot_pose.translation().y(),
                       theta, static_cast<double>(odo.delta_pose.z()),
                       odo.valid and odo.fresh and odo.is_measured);
    calib_.note_robot_pos(res.robot_pose.translation().x(), res.robot_pose.translation().y());
    calib_last_t_s_ = t_s;

    // A throttled readout of what the passive half believes, so a run that never offers the manoeuvre
    // still ends knowing whether it should have. This is the whole product of the passive half.
    if (++calib_dbg_ % 1200 == 0)
    {
        const auto post = calib_.posterior();
        rc::status::print("[calib] rotation scale {:+.5f} +/- {:.5f} ({} windows, {} discarded, density "
                   "{:.5f} rad/sqrt(s), {}) | diet {:.3f} rad/s | a pivot would be worth {:.3f} nats\n",
                   post.s, post.s_std, post.windows, calib_.poisoned_windows(), post.sigma,
                   post.identifiable() ? "MEASURED" : "still the prior",
                   calib_.passive_rate_rad_s(), calib_.true_marginal_gain_nats());
        // The true figure above is what the run is graded on; this is what the wire carries. They are
        // printed apart, on purpose, so no later reader can mistake one for the other.
        if (calib_.gain_is_forced())
            rc::status::print("[calib] ★TESTING: advertising {:.3f} nats instead of the {:.3f} it is worth\n",
                       calib_.marginal_gain_nats(), calib_.true_marginal_gain_nats());
        rc::status::print("[calib] pricing {} posterior (k_omega sigma {:.4f})\n",
                   calib_.authoritative_information() > 0.0 ? "the STEERING" : "its OWN passive",
                   calib_.authoritative_information() > 0.0
                       ? 1.0 / std::sqrt(calib_.authoritative_information()) : 0.0);
        std::fflush(stdout);
    }

    if (not params_->CALIB_PIVOT_ENABLED) return;

    // ── 2. DID THE CONSUMER ANSWER THE STANDING OFFER? ──────────────────────────────────────────
    calib_manager_.monitor_execution(G_);
    if (calib_manager_.consume_completion_event())
    {
        const auto outcome = calib_manager_.last_outcome();
        calib_.on_outcome(outcome, theta);
        const auto cl = calib_.closure();
        // Hand each newly closed block once to room_concept_'s batch estimator (queued for the localiser
        // thread) so the authoritative k_omega information updates and lowers the offer's price.
        if (const std::size_t nclosed = calib_.pivot().closures().size(); nclosed > closures_seen_)
        {
            for (std::size_t i = closures_seen_; i < nclosed; ++i)
            {
                const auto& c = calib_.pivot().closures()[i];
                if (c.usable and room_concept_ != nullptr)
                    room_concept_->push_calibration_closure(
                        {c.truth_rad, c.turned_rad, calib_.rate_for_block(static_cast<int>(i)),
                         c.resolution});
            }
            closures_seen_ = nclosed;
        }
        rc::status::print("[calib] pivot step -> {} | {} step(s), {:.1f} deg accumulated\n",
                   rc::affordance::to_string(outcome), calib_.pivot().steps_issued(),
                   calib_.pivot().accumulated_rad() * 180.0 / M_PI);
        if (cl.usable)
            rc::status::print("[calib] ★CLOSURE: odometry accumulated {:.1f} deg against {:.1f} deg of TRUTH "
                       "=> s_omega {:+.4f} ({:+.2f}%), resolved to {:.2f}%. No map, no survey, no "
                       "localiser in that number.\n",
                       cl.turned_rad * 180.0 / M_PI, cl.truth_rad * 180.0 / M_PI, cl.s_omega,
                       cl.s_omega * 100.0, cl.resolution * 100.0);
        else if (calib_.pivot().state() == rc::calib::PivotAffordance::State::Closed)
            rc::status::print("[calib] the pivot closed but the scale it measured ({:+.4f}) is finer than "
                       "the closure resolves ({:.2f}%) — not a measurement, and not quoted as one.\n",
                       cl.s_omega, cl.resolution * 100.0);

        // Append every closed pivot block (usable or not) alongside the online estimator's posterior to
        // tmp/calib_closures.csv so map-free closures and online estimates can be compared.
        if (calib_.pivot().state() == rc::calib::PivotAffordance::State::Closed)
        {
            if (not calib_csv_open_)
            {
                calib_csv_.open("tmp/calib_closures.csv", std::ios::out | std::ios::app);
                calib_csv_.imbue(std::locale::classic());   // decimal POINT under es_ES — see CLAUDE.md
                calib_csv_open_ = calib_csv_.is_open();
                if (calib_csv_open_ and calib_csv_.tellp() == 0)
                    calib_csv_ << "t_ms,block,rate_rps,steps,turned_deg,truth_deg,turns,s_omega,"
                                  "resolution,usable,sep_k,sep_k_sigma,sep_k_usable,sep_b,"
                                  "sep_b_sigma,sep_b_usable,est_s,est_s_std,est_windows,"
                                  "est_identifiable,auth_sigma\n";
            }
            if (calib_csv_open_)
            {
                const auto post = calib_.posterior();
                const double auth = calib_.authoritative_information();
                // ★ONE ROW PER BLOCK, plus the separation the blocks jointly support. Recording
                // only the combined answer would throw away the two closures it rests on, and those
                // are exactly what a reader needs to judge whether the separation is a solve or a
                // subtraction of two indistinguishable numbers. The sep_* columns repeat on each
                // block's row.
                const auto sep = calib_.separate_scale_and_bias();
                const auto &blocks = calib_.pivot().closures();
                for (std::size_t bi = 0; bi < blocks.size(); ++bi)
                {
                    const auto &b = blocks[bi];
                    calib_csv_ << std::format(
                        "{},{},{:.4f},{},{:.3f},{:.3f},{:.0f},{:.6f},{:.6f},{},"
                        "{:.6f},{:.6f},{},{:.6f},{:.6f},{},"
                        "{:.6f},{:.6f},{},{},{:.6f}\n",
                        static_cast<std::uint64_t>(res.timestamp_ms), bi,
                        calib_.rate_for_block(static_cast<int>(bi)),
                        calib_.pivot().steps_issued(),
                        b.turned_rad * 180.0 / M_PI, b.truth_rad * 180.0 / M_PI,
                        b.truth_rad / (2.0 * M_PI), b.s_omega, b.resolution, b.usable ? 1 : 0,
                        sep.k_omega, sep.sigma_k, sep.usable_k ? 1 : 0,
                        sep.b_omega, sep.sigma_b, sep.usable_b ? 1 : 0,
                        post.s, post.s_std, post.windows, post.identifiable() ? 1 : 0,
                        auth > 0.0 ? 1.0 / std::sqrt(auth) : 0.0);
                }
                calib_csv_.flush();
                if (sep.solved)
                {
                    rc::status::print("[calib] ★SEPARATED BY RATE: scale {:+.4f} +/- {:.4f}{} | bias "
                               "{:+.5f} +/- {:.5f} rad/s{}. Two closures at {:.2f} and {:.2f} rad/s "
                               "— neither alone can tell these apart.\n",
                               sep.k_omega, sep.sigma_k, sep.usable_k ? "" : " (below resolution)",
                               sep.b_omega, sep.sigma_b, sep.usable_b ? "" : " (below resolution)",
                               calib_.rate_for_block(0),
                               calib_.rate_for_block(static_cast<int>(blocks.size()) - 1));
                    std::fflush(stdout);
                }
            }
            // Recorded — so the channel may ask again when it is worth asking. See
            // CalibChannel::restart_after_closure: the marginal gain decides when, not a schedule.
            calib_.restart_after_closure();
            // The pivot clears its own closures() on restart, so the "already handed over" counter
            // must follow it or the next pivot's first block would be skipped as already seen.
            closures_seen_ = 0;
        }
        std::fflush(stdout);
        // Fall through and re-arm in this same cycle so the node does not sit in JustCompleted for one
        // cycle (unclaimable) and let the selector pick a distant competing standpoint.
    }
    // Keep the standing offer's advertised gain current each cycle without republishing the offer.
    calib_manager_.refresh_gain(G_, static_cast<float>(calib_.marginal_gain_nats()));

    // Log producer decisions deduplicated per channel by decision-state key (excluding drifting gains)
    // so alternating channels or minor gain changes do not spam the log.
    const auto say = [this](const std::string &channel, const std::string &key, std::string text)
    {
        auto &last = calib_last_reason_[channel];
        if (key == last) return;
        last = key;
        if (not calib_log_open_)
        {
            calib_log_.open("tmp/calib_producer.log", std::ios::out | std::ios::trunc);
            calib_log_.imbue(std::locale::classic());
            calib_log_open_ = calib_log_.is_open();
        }
        if (calib_log_open_)
        {
            calib_log_ << QDateTime::currentMSecsSinceEpoch() << ' ' << text << '\n';
            calib_log_.flush();
        }
    };
    // The KEY is the decision state; the gain rides along in the text for reading but never triggers
    // a line by itself.
    say("state",
        std::format("{}|{}|{}", rc::calib::PivotAffordance::to_string(calib_.pivot().state()),
                    calib_.offering() ? 1 : 0, calib_.refused_here() ? 1 : 0),
        std::format("state={} gain={:.3f}{} offer_open={} refused={}",
                    rc::calib::PivotAffordance::to_string(calib_.pivot().state()),
                    calib_.marginal_gain_nats(),
                    calib_.gain_is_forced()
                        ? std::format(" (FORCED, true {:.3f})", calib_.true_marginal_gain_nats()) : "",
                    calib_.offering() ? 1 : 0,
                    calib_.refused_here() ? 1 : 0));

    if (calib_manager_.is_executing(G_))
    {
        say("offer", "claimed", "no offer: the consumer holds the claim");
        return;                                    // the consumer owns it; do not rewrite the offer
    }

    // ── 3. IS THERE A STEP TO OFFER? ────────────────────────────────────────────────────────────
    const auto bearing = calib_.offer(theta);
    if (not bearing.has_value())
    {
        say("offer", "none", std::format("no offer: {}",
                        calib_.offering()            ? "one is already live"
                      : not calib_.enabled_public()         ? "the channel is disabled"
                      : calib_.pivot().state() == rc::calib::PivotAffordance::State::SpotRefused
                                                     ? "the consumer said the body cannot turn here, waiting to be carried elsewhere"
                      : calib_.pivot().state() == rc::calib::PivotAffordance::State::Closed
                                                     ? "the pivot has closed"
                      : "the marginal gain is not positive"));
        return;
    }
    // Keyed on the step number so each step announces itself exactly once, however many cycles the
    // offer stands for.
    say("offer", std::format("step{}", calib_.pivot().steps_issued() + 1),
        std::format("offering step {}, bearing {:.0f} deg, {:.3f} nats",
                    calib_.pivot().steps_issued() + 1, *bearing * 180.0 / M_PI,
                    calib_.marginal_gain_nats()));
    calib_bearing_rad_ = static_cast<float>(*bearing);

    // ★★★A NODE MUST CARRY ITS CONTRACT BEFORE IT CAN BE CLAIMED, and getting this wrong would have
    // been invisible. The consumer latches the contract ONCE PER node_id — resolve_target_contract
    // early-returns when the id is unchanged — and afford_calib is ONE node reused for all twelve
    // steps. So a first read that lands before the contract is on the wire leaves the consumer
    // believing this is a Reach FOR THE WHOLE SESSION: it would treat the robot's own pose as a
    // standpoint, arrive instantly, and report `satisfied` twelve times without turning at all.
    // ★Writing the contract straight after publish_target makes that window small. Creating the node
    // QUIESCENT removes it: born with `epistemic_pending = false`, which no selector will claim,
    // carrying its contract in the SAME insert, and armed by the next cycle's publish_target. The
    // offer is one cycle later; the contract can never be one cycle late.
    if (not ensure_calib_node()) return;

    // Rewrite the contract before every offer because blocks run at different angular rates (to separate
    // scale from bias) and step patience depends on that rate. The consumer re-reads the contract per
    // (node_id, proposal).
    if (const auto n = G_->get_node("afford_calib"); n.has_value())
    {
        auto node = n.value();
        const double rate   = calib_.pivot_rate_rps();
        const float  step_s = static_cast<float>(calib_.pivot_step_rad() / std::max(rate, 1e-3));
        rc::affordance::write_contract(*G_, node,
            rc::affordance::Contract::orient()
                .stable(2)
                .timeout_s(std::max(30.0f, 4.0f * step_s))
                .yaw_rate(static_cast<float>(rate)));
        G_->update_node(node);
    }

    // In the PUBLISHED room frame (identity unless this room is a promoted start-up proto).
    const Eigen::Vector2f calib_xy = T_pub_int_ * res.robot_pose.translation();
    // Affordance target yaw is the forward heading (+x at 0, CCW). calib_bearing_rad_ is the body angle
    // (theta from room<-robot R, whose forward axis is +y), so the published facing is bearing + pi/2 + gauge yaw.
    const float calib_yaw = calib_bearing_rad_ + static_cast<float>(M_PI_2)
                          + std::atan2(T_pub_int_.linear()(1, 0), T_pub_int_.linear()(0, 0));
    const bool published = calib_manager_.publish_target(
        G_, dsr_room_id_,
        calib_xy.x(),        // its own pose: an orient does not navigate, and
        calib_xy.y(),        // publishing somewhere else would be a claim we cannot make
        std::atan2(std::sin(calib_yaw), std::cos(calib_yaw)),
        static_cast<float>(calib_.marginal_gain_nats()),
        [this]() { trigger_layout_(); },
        [this]() { trigger_layout_(); });

    if (published)
    {
        // Mark offered only after publish_target succeeds; the creation cycle skips publishing.
        calib_.mark_offered();
        calib_armed_at_ms_ = static_cast<std::uint64_t>(res.timestamp_ms);
        rc::status::print("[calib] offering step {} of {}: turn to {:.0f} deg, worth {:.3f} nats\n",
                   calib_.pivot().steps_issued() + 1, 3 * 4 /* turns x steps-per-turn */,
                   calib_bearing_rad_ * 180.0 / M_PI, calib_.marginal_gain_nats());
        std::fflush(stdout);
    }
}

///////////////////////////////////////////////////////////////////////////////
void RoomSceneGraph::update_planner_obstacle_footprints()
{
    if (!G_ || !rt_api_ || !room_node_created_ || !epistemic_) return;

    std::vector<rc::EpistemicPlanner::ObstacleFootprint> footprints;
    const Eigen::Affine2f T_int_pub = T_pub_int_.inverse();
    const float th_int_pub = std::atan2(T_int_pub.linear()(1, 0), T_int_pub.linear()(0, 0));

    auto collect = [&](const std::string& node_type)
    {
        for (const auto& node : G_->get_nodes_by_type(node_type))
        {
            const auto w_opt = G_->get_attrib_by_name<width_m_att>(node);
            const auto d_opt = G_->get_attrib_by_name<depth_m_att>(node);
            if (!w_opt.has_value() || !d_opt.has_value()) continue;
            const float half_w = w_opt.value() * 0.5f;
            const float half_d = d_opt.value() * 0.5f;
            if (half_w <= 0.f || half_d <= 0.f) continue;

            const auto rt_opt = rt_api_->get_RT_pose_from_parent(node);
            if (!rt_opt.has_value()) continue;

            const Eigen::Vector3d t = rt_opt->translation();
            const float yaw = static_cast<float>(
                std::atan2(rt_opt->linear()(1, 0), rt_opt->linear()(0, 0)));

            // Graph (published) frame → the planner's internal frame (identity unless start-up proto).
            const Eigen::Vector2f c_int = T_int_pub * Eigen::Vector2f(static_cast<float>(t.x()), static_cast<float>(t.y()));
            footprints.push_back({
                .center = c_int,
                .half_w = half_w,
                .half_d = half_d,
                .yaw    = yaw + th_int_pub
            });
        }
    };

    collect("object");   // tables/chairs/bottles are now generic "object" nodes (class in object_subtype)
    collect("obstacle");

    epistemic_->epistemic_planner().set_obstacle_footprints(std::move(footprints));

}

///////////////////////////////////////////////////////////////////////////////
// Observe-only table-landmark logging (pure reads, no anchor/pin side effects). Tracks how the detected
// table coordinates evolve as the robot moves: the ROOM-frame pose (from the room→table RT) should stay
// STABLE if localization is consistent; the ROBOT-frame observation (obj_obs_robot, table_concept's raw
// per-frame detection) naturally moves with the robot. Robot pose logged for correlation.
void RoomSceneGraph::log_table_landmarks()
{
    // Robot pose in room frame (independent of the table) + localization timestamp.
    float rx = 0.f, ry = 0.f, rth = 0.f; std::uint64_t ts_ms = 0;
    if (const auto lr = room_concept_->get_last_result(); lr.has_value())
    {
        rx  = lr->robot_pose.translation().x();
        ry  = lr->robot_pose.translation().y();
        rth = std::atan2(lr->robot_pose.linear()(1, 0), lr->robot_pose.linear()(0, 0));
        ts_ms = static_cast<std::uint64_t>(lr->timestamp_ms);
    }

    const bool throttle_log = (table_landmark_log_k_++ % 10) == 0;   // stdout ~2/s; CSV gets every frame

    for (const auto& n : G_->get_nodes_by_type("object"))
    {
        if (not node_is_object_class(*G_, n, "table")) continue;   // furniture is now type "object"

        // ROBOT-frame detection (raw): obj_obs_robot = [x, y]. Absent ⇒ table not detected this frame.
        const auto obs = G_->get_attrib_by_name<obj_obs_robot_att>(n);
        const bool has_obs = obs.has_value() and obs->get().size() >= 2;
        const float ox = has_obs ? obs->get()[0] : std::numeric_limits<float>::quiet_NaN();
        const float oy = has_obs ? obs->get()[1] : std::numeric_limits<float>::quiet_NaN();

        // Anisotropic R_o published by the producer as obj_obs_robot_cov=[Rxx,Ryy,Rxy] (ray-loose): log its
        // anisotropy (σ_along²/σ_perp², large ⇒ working) and whether its loose axis aligns with the viewing
        // ray (|cos| between R_o's big eigenvector and obs_robot dir; ~1 ⇒ correct). See TABLE_TRIANGULATION.
        float cov_ratio = std::numeric_limits<float>::quiet_NaN();
        float ray_align = std::numeric_limits<float>::quiet_NaN();
        if (const auto cov = G_->get_attrib_by_name<obj_obs_robot_cov_att>(n);
            cov.has_value() and cov->get().size() >= 3 and has_obs)
        {
            const auto& c = cov->get();
            Eigen::Matrix2f R; R << c[0], c[2], c[2], c[1];
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix2f> es(R);
            const float lo = std::max(1e-9f, es.eigenvalues()(0)), hi = es.eigenvalues()(1);
            cov_ratio = hi / lo;
            const Eigen::Vector2f big = es.eigenvectors().col(1);
            const float on = std::hypot(ox, oy);
            if (on > 1e-6f)
                ray_align = std::abs((big.x() * ox + big.y() * oy) / on);
        }

        // ROOM-frame table pose from the RT edge (parent should be 'room'; log parent to catch frame bugs).
        float wx = std::numeric_limits<float>::quiet_NaN(), wy = wx, wyaw = wx;
        std::string parent_name = "?";
        if (const auto p = G_->get_attrib_by_name<parent_att>(n); p.has_value())
            if (const auto pn = G_->get_node_info(p.value()); pn.has_value())
                parent_name = pn->name();
        if (const auto rt = rt_api_->get_RT_pose_from_parent(n); rt.has_value())
        {
            const Eigen::Vector3d t = rt->translation();
            wx = static_cast<float>(t.x()); wy = static_cast<float>(t.y());
            wyaw = static_cast<float>(std::atan2(rt->linear()(1, 0), rt->linear()(0, 0)));
        }

        bool alive = true;
        int  age   = 0;   // table_frames_since_detection: 0 = fresh this cycle, grows while unseen
        {
            // Type-attributed reads (CLAUDE.md): compile-time checked against dsr_attr_name.h.
            if (const auto v = G_->get_attrib_by_name<table_detection_alive_att>(n); v.has_value())
                alive = v.value();
            if (const auto v = G_->get_attrib_by_name<table_frames_since_detection_att>(n); v.has_value())
                age = std::max(0, v.value());
        }
        // Freshness-as-precision weight actually applied to this obs by object_anchor_source:
        //   R_o ← R_o·(1+age/scale)²  ⇒  relative precision (weight) = 1/(1+age/scale)². 1=fresh, →0 stale.
        const float age_scale = std::max(1e-3f, params_->OBJECT_ANCHOR_FRESHNESS_AGE_SCALE);
        const float f = 1.0f + static_cast<float>(age) / age_scale;
        const float fresh_weight = 1.0f / (f * f);

        // "Detected" = has a live robot-frame observation. Skip nodes with no measurement this frame.
        if (not has_obs) continue;

        if (throttle_log)
            rc::status::print("[table-landmark] #{} room=({:.3f},{:.3f},{:.2f}) obs_robot=({:.3f},{:.3f}) "
                       "robot=({:.2f},{:.2f},{:.2f}) alive={} age={} fresh_w={:.3f} cov_ratio={:.1f} "
                       "ray_align={:.2f} parent='{}'\n",
                       n.id(), wx, wy, wyaw, ox, oy, rx, ry, rth, alive, age, fresh_weight,
                       cov_ratio, ray_align, parent_name);

        if (!table_landmark_csv_open_attempted_)
        {
            table_landmark_csv_open_attempted_ = true;
            ::mkdir("tmp", 0755);
            ::mkdir("tmp/sdf_localizer", 0755);
            const std::time_t tt = std::time(nullptr);
            std::tm tm_local{}; localtime_r(&tt, &tm_local);
            char ts_buf[32]; std::strftime(ts_buf, sizeof(ts_buf), "%Y-%m-%d_%H-%M-%S", &tm_local);
            table_landmark_csv_.open(std::string("tmp/sdf_localizer/table_landmark_") + ts_buf + ".csv",
                                     std::ios::out | std::ios::trunc);
            if (table_landmark_csv_.is_open())
                table_landmark_csv_ << "ts_ms,node_id,room_x,room_y,room_yaw,obs_robot_x,obs_robot_y,"
                                       "robot_x,robot_y,robot_th,alive,frames_since_detection,fresh_weight,"
                                       "cov_ratio,ray_align,parent\n";
        }
        if (table_landmark_csv_.is_open())
        {
            table_landmark_csv_ << ts_ms << ',' << n.id() << ','
                                << wx << ',' << wy << ',' << wyaw << ','
                                << ox << ',' << oy << ','
                                << rx << ',' << ry << ',' << rth << ','
                                << (alive ? 1 : 0) << ',' << age << ',' << fresh_weight << ','
                                << cov_ratio << ',' << ray_align << ',' << parent_name << '\n';
            table_landmark_csv_.flush();
        }
    }
}

// Gather validated modelled objects (tables, …) from the graph and hand them to the localizer
// as SE(2) pose landmarks. MAIN THREAD (get_RT_pose_from_parent uses the ts==0 InnerEigen cache).
void RoomSceneGraph::refresh_object_anchors()
{
    if (!G_ || !rt_api_ || !room_concept_ || !room_node_created_)
        return;

    // Observe-only table-landmark logging: pure graph reads, ZERO anchor/pin side effects, runs even when
    // the anchor FACTOR is disabled — so the detected table coordinates can be studied as the robot moves
    // (register-then-pull) before deciding to let the landmark pull the pose.
    log_table_landmarks();

    if (!params_->OBJECT_ANCHOR_ENABLE)
        return;

    if (!inner_gaussian_)                       // lazily create on the main thread (Qt event loop present)
        inner_gaussian_ = G_->get_inner_gaussian_api();

    rc::ObjectAnchorSource::Config cfg;
    cfg.enable             = params_->OBJECT_ANCHOR_ENABLE;
    cfg.subtypes           = params_->OBJECT_ANCHOR_SUBTYPES;
    cfg.optimize_landmark  = params_->OBJECT_ANCHOR_OPTIMIZE_LANDMARK;
    // A pin is FOREVER (for the life of the process): it snapshots the object's world pose and uses that
    // fixed value as p_o thereafter. Capturing one while the localizer is mid-flip or mid-delocalization
    // bakes the wrong place in, and the anchor then fights the correct pose for the rest of the run.
    // So new pins require the localizer to have been settled for STABLE_FRAMES_REQUIRED consecutive
    // frames. Existing pins are unaffected.
    cfg.allow_pin          = anchor_stable_frames_ >= params_->STABLE_FRAMES_REQUIRED;
    cfg.meas_sigma_xy      = params_->OBJECT_ANCHOR_MEAS_SIG_XY;
    cfg.meas_sigma_yaw     = params_->OBJECT_ANCHOR_MEAS_SIG_YAW;
    cfg.validate_sigma     = params_->OBJECT_ANCHOR_VALIDATE_SIGMA;
    cfg.freshness_enable   = params_->OBJECT_ANCHOR_FRESHNESS_ENABLE;
    cfg.freshness_age_scale= params_->OBJECT_ANCHOR_FRESHNESS_AGE_SCALE;

    auto anchors = object_anchor_source_.gather(*G_, *inner_gaussian_, cfg);
    // The anchors' map poses are read in the GRAPH's room frame; the localiser works in its internal one.
    // Identity unless this room is a promoted start-up proto (internal_from_published). obs_robot and the
    // robot-frame measurement information are frame-independent; the map pose and its covariance rotate.
    if (pub_gauge_frozen_)
    {
        const Eigen::Affine2f T_int_pub = T_pub_int_.inverse();
        const float th = std::atan2(T_int_pub.linear()(1, 0), T_int_pub.linear()(0, 0));
        Eigen::Matrix3f A = Eigen::Matrix3f::Identity();
        A.topLeftCorner<2, 2>() = T_int_pub.linear();
        for (auto& a : anchors)
        {
            const Eigen::Vector2f p = T_int_pub * a.pose_world.head<2>();
            a.pose_world = Eigen::Vector3f(p.x(), p.y(), std::atan2(std::sin(a.pose_world.z() + th),
                                                                     std::cos(a.pose_world.z() + th)));
            a.map_cov = A * a.map_cov * A.transpose();
        }
    }

    // Diagnostic (~1/s): pinpoint where the chain breaks —
    //   tables=0            → room doesn't see the table node
    //   with_obs=0          → table_concept isn't publishing obj_obs_robot (producer side)
    //   used<with_obs       → reader skipped (no RT pose / gaussian transform)
    //   used>0 but loss=0   → factor/slot-copy issue on the localizer side
    static std::uint64_t anchor_dbg_k = 0;
    if ((anchor_dbg_k++ % 30) == 0)
    {
        int n_nodes = 0, with_obs = 0;
        for (const auto& n : G_->get_nodes_by_type("object"))
        {
            const bool admitted = std::ranges::any_of(cfg.subtypes,
                [&](const std::string& c) { return node_is_object_class(*G_, n, c); });
            if (not admitted) continue;
            ++n_nodes;
            if (const auto o = G_->get_attrib_by_name<obj_obs_robot_att>(n);
                o.has_value() and o->get().size() >= 2)
                ++with_obs;
        }
        std::string cls_list;
        for (const auto& c : cfg.subtypes) { if (not cls_list.empty()) cls_list += ','; cls_list += c; }
        rc::status::print("[room][anchors] classes=[{}] nodes={} with_obj_obs_robot={} anchors_used={}\n",
                   cls_list, n_nodes, with_obs, anchors.size());
        if (not anchors.empty())
        {
            const auto& a = anchors.front();
            // Λdiag≈0 ⇒ map cov Σ_o came back huge (factor muted). p_o vs z_o wildly apart ⇒ frame bug;
            // near-equal (after the R(-θ) transform) ⇒ anchor satisfied (0 loss is then correct).
            rc::status::print("[room][anchors]   a0 type={} p_o=({:.2f},{:.2f},{:.2f}) z_o=({:.2f},{:.2f}) "
                       "Λdiag=({:.2f},{:.2f}) has_yaw={}\n",
                       a.type, a.pose_world.x(), a.pose_world.y(), a.pose_world.z(),
                       a.obs_robot.x(), a.obs_robot.y(), a.information(0, 0), a.information(1, 1),
                       a.has_orientation);
        }
        // Cross-check: the table's RAW room→table RT + its actual parent frame. If parent!='room' or the
        // raw translation differs from p_o above, the map pose is being read in the wrong frame.
        for (const auto& n : G_->get_nodes_by_type("object"))
        {
            if (not node_is_object_class(*G_, n, "table")) continue;
            std::string parent_name = "?";
            if (const auto p = G_->get_attrib_by_name<parent_att>(n); p.has_value())
                if (const auto pn = G_->get_node_info(p.value()); pn.has_value())
                    parent_name = pn->name();
            if (const auto rt = rt_api_->get_RT_pose_from_parent(n); rt.has_value())
                rc::status::print("[room][anchors]   RAW {} #{} parent='{}' t=({:.2f},{:.2f})\n",
                           n.name(), n.id(), parent_name,
                           rt->translation().x(), rt->translation().y());
            break;   // first table only
        }
    }

    // Cache the pinned landmark world positions (+ live "being measured" flag) for the viewer
    // (robot→landmark sight lines). "Measured" = the producer's per-frame detection flag; for tables
    // that is `table_detection_alive` (type-attributed read, compile-checked). Absent flag ⇒
    // default to measured, so an object type that doesn't publish it still shows its sight line.
    PinnedLandmarks pinned;
    pinned.positions.reserve(anchors.size());
    pinned.measured.reserve(anchors.size());
    for (const auto& a : anchors)
    {
        pinned.positions.emplace_back(a.pose_world.x(), a.pose_world.y());
        bool measured = true;
        if (const auto n = G_->get_node(a.node_id); n.has_value())
        {
            // Type-attributed read — compile-time checked against dsr_attr_name.h (see note above).
            if (const auto v = G_->get_attrib_by_name<table_detection_alive_att>(n.value()); v.has_value())
                measured = v.value();
        }
        pinned.measured.push_back(measured ? 1 : 0);
    }
    {
        std::scoped_lock lk(pinned_mutex_);
        latest_pinned_ = std::move(pinned);
    }

    room_concept_->set_object_anchors(std::move(anchors));
}
}  // namespace rc
