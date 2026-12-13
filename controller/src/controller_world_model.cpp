#include "mission_door_relation.h"
#include "controller_world_model.h"
#include "../../common/room_resolve/room_resolve.h"   // rc::room::current_room (proto-aware, deterministic)
#include "controller_stage_timer.h"
#include "rt_ring.h"
#include "../../common/preferences/preference_graph.h"   // the person's place preferences (ltom_pref_*)
#include "../../common/ltsm_topology/topology_decode.h"   // which room lies beyond a door (ltsm_topology)                                  // rc::rt::latest_slot_from_head (cortex head-index decode)

#include <algorithm>
#include <format>
#include <print>
#include <cmath>

namespace
{
bool finite_target_info(const ControllerTargetInfo &info)
{
    return std::isfinite(info.room_pos.x())
        && std::isfinite(info.room_pos.y())
        && std::isfinite(info.yaw_rad)
        && std::isfinite(info.epistemic_gain);
}
}

void ControllerWorldModel::set_params(const ControllerParams *params)
{
    params_ = params;
}

void ControllerWorldModel::set_affordance_manager(rc::AffordanceManager *affordance_manager)
{
    affordance_manager_ = affordance_manager;
}

void ControllerWorldModel::set_dependencies(std::shared_ptr<DSR::DSRGraph> graph, DSR::InnerEigenAPI *inner_eigen_api)
{
    graph_ = std::move(graph);
    inner_eigen_api_ = inner_eigen_api;
    rt_api_ = graph_ ? graph_->get_rt_api() : nullptr;   // for get_edge_RT_covariance()
}

bool ControllerWorldModel::refresh_graph_state()
{
    if (!graph_)
        return false;

    // ★ RE-RESOLVED EVERY CYCLE (2026-10-11, door crossing): the room was latched once and released only when its
    //   node vanished, so a robot that crossed a door kept planning in the room it had left, against that room's
    //   polygon, for as long as the node lived (for ever: room_concept keeps a room it left). The rule
    //   (room_resolve.h) moves with the robot; nullopt is "nobody has told me", never a release, so the cached room
    //   is kept through a moment of ambiguity.
    // every room's name -> id, so a mission naming a room that was renamed ELSEWHERE (not the current one) still resolves
    for (const auto &n : graph_->get_nodes_by_type("room")) graph_state_.room_aliases[n.name()] = n.id();
    // The robot's room is room_concept's (its live robot->room RT edge); ltsm's `current` only says how far it has archived
    // (spec Revision 3: a crossing closes when the two agree).
    graph_state_.archived_room_id = rc::room::current_edge_room(*graph_).value_or(0);
    const auto rt_room = rc::room::robot_rt_room(*graph_);
    if (const auto room = rt_room.has_value() ? graph_->get_node(*rt_room) : std::optional<DSR::Node>{}; room.has_value())
    {
        const std::string old_name = graph_state_.room_name;
        switch (rc::track_room(graph_state_.room_id, graph_state_.room_name, room->id(), room->name()))
        {
            case rc::RoomEvent::Changed:
                if (not old_name.empty())
                    qInfo().noquote() << QString("[controller] current room changed: %1 -> %2")
                                             .arg(QString::fromStdString(old_name)).arg(QString::fromStdString(room->name()));
                break;
            case rc::RoomEvent::Renamed:
                graph_state_.room_aliases[old_name] = graph_state_.room_id;   // missions that wrote the old name still mean this room
                qInfo().noquote() << QString("[controller] current room renamed: %1 -> %2")
                                         .arg(QString::fromStdString(old_name)).arg(QString::fromStdString(room->name()));
                break;
            case rc::RoomEvent::None: break;
        }
    }
    else if (not graph_state_.room_name.empty() and !graph_->get_node(graph_state_.room_id).has_value())
    {
        graph_state_.room_id = 0;
        graph_state_.room_name.clear();
    }

    if (graph_state_.robot_name.empty())
    {
        if (const auto robot_nodes = graph_->get_nodes_by_type("robot"); !robot_nodes.empty())
        {
            graph_state_.robot_id = robot_nodes.front().id();
            graph_state_.robot_name = robot_nodes.front().name();
        }
    }
    else if (!graph_->get_node(graph_state_.robot_id).has_value())
    {
        graph_state_.robot_id = 0;
        graph_state_.robot_name.clear();
    }

    return graph_state_.ready();
}

std::optional<std::vector<Eigen::Vector2f>> ControllerWorldModel::read_room_polygon() const
{
    if (!graph_ || graph_state_.room_id == 0)
        return std::nullopt;

    auto room_node = graph_->get_node(graph_state_.room_id);
    if (!room_node.has_value())
        return std::nullopt;

    auto polygon_x = graph_->get_attrib_by_name<delimiting_polygon_x_att>(room_node.value());
    auto polygon_y = graph_->get_attrib_by_name<delimiting_polygon_y_att>(room_node.value());
    if (!polygon_x.has_value() || !polygon_y.has_value())
        return std::nullopt;

    const auto &xs = polygon_x.value().get();
    const auto &ys = polygon_y.value().get();
    const std::size_t count = std::min(xs.size(), ys.size());
    if (count < 3)
        return std::nullopt;

    std::vector<Eigen::Vector2f> polygon;
    polygon.reserve(count);
    for (std::size_t index = 0; index < count; ++index)
        polygon.emplace_back(xs[index], ys[index]);

    return polygon;
}

std::optional<ControllerRobotPose> ControllerWorldModel::pose_from_rt(
    std::initializer_list<std::uint64_t> instants, bool walk_past_end) const
{
    if (!inner_eigen_api_ || !graph_state_.ready() || !params_)
        return std::nullopt;

    // walk_past_end: Extrapolated — inside the ring it interpolates exactly as Interpolated; PAST its newest block it walks
    // that block along its own stored twist (cortex, capped at the ring span) instead of returning it unchanged.
    const auto time_query = not params_->interpolate_rt ? DSR::RT_API::TimeQuery::Nearest
                          : walk_past_end              ? DSR::RT_API::TimeQuery::Extrapolated
                                                       : DSR::RT_API::TimeQuery::Interpolated;
    const int mode = static_cast<int>(time_query);
    for (const std::uint64_t ts : instants)
    {
        if (ts != 0)
        {
            std::lock_guard lock(pose_memo_mutex_);
            for (const auto &m : pose_memo_)
                if (m.ts == ts and m.mode == mode)
                    return m.pose;
        }
        const auto room_T_robot = inner_eigen_api_->get_transformation_matrix(graph_state_.room_name,
                                                                             graph_state_.robot_name,
                                                                             ts, "RT", time_query);
        if (!room_T_robot.has_value()) continue;
        const auto &matrix = room_T_robot->matrix();
        ControllerRobotPose pose;
        pose.pos = Eigen::Vector2f(static_cast<float>(matrix(0, 3)), static_cast<float>(matrix(1, 3)));
        pose.theta = std::atan2(static_cast<float>(matrix(1, 0)), static_cast<float>(matrix(0, 0)));
        if (ts != 0)
        {
            std::lock_guard lock(pose_memo_mutex_);
            pose_memo_[pose_memo_next_] = {ts, mode, pose};
            pose_memo_next_ = (pose_memo_next_ + 1) % pose_memo_.size();
        }
        return pose;
    }
    return std::nullopt;
}

// SCAN-ALIGNED — the pose contemporaneous with the observations the obstacle set was built from.
// Falls back to `now`, then to the untimestamped edge, exactly as before.
std::optional<ControllerRobotPose> ControllerWorldModel::read_robot_pose_in_room(
    std::uint64_t timestamp_ms,
    const std::optional<std::uint64_t> &last_lidar_timestamp_ms) const
{
    // ★ WALKED PAST THE RING'S END, like the cloud (2026-11-11). The scan's own correction lands in the ring ~4 ms after the
    //   scan, so a cycle that runs first reads PAST the newest block; Interpolated then returned the PREVIOUS correction
    //   unchanged — the same pose two cycles running in 15-16 % of moving cycles (Webots chain6/7), while the cloud (registered
    //   Extrapolated, controller_obstacle_tracker) was walked to the scan stamp: robot and obstacles ~v x 56 ms apart. Now both
    //   take the newest block along its measured twist. Inside the ring nothing changes (Extrapolated interpolates there).
    return pose_from_rt({last_lidar_timestamp_ms.value_or(timestamp_ms), timestamp_ms, 0}, /*walk_past_end=*/true);
}

// FRESHEST — see the header for why the control law wants this one and nothing else does. Asking for a
// future instant cannot invent a pose: cortex's bracketing_blocks CLAMPS past the newest block.
std::optional<ControllerRobotPose> ControllerWorldModel::read_robot_pose_latest(
    std::uint64_t timestamp_ms) const
{
    // ★ WALKED, as the scan-aligned read (owner 2026-11-11: room_concept writes the pose at ~20 Hz, corrections only — its
    //   IMU-rate predicted ticks are off). "Now" lies past the newest block by up to a correction period; Extrapolated walks
    //   that block along its own stored twist (what the tick used to write), Interpolated would return it 0-50 ms stale.
    return pose_from_rt({timestamp_ms, 0}, /*walk_past_end=*/true);
}

std::optional<Eigen::Vector2f> ControllerWorldModel::read_node_room_xy(std::uint64_t node_id,
                                                                      std::uint64_t timestamp_ms) const
{
    if (!graph_ || !inner_eigen_api_ || !graph_state_.ready() || !params_)
        return std::nullopt;
    const auto node = graph_->get_node(node_id);
    if (!node.has_value())
        return std::nullopt;

    const auto time_query = params_->interpolate_rt ? DSR::RT_API::TimeQuery::Interpolated
                                                    : DSR::RT_API::TimeQuery::Nearest;
    auto room_T_node = inner_eigen_api_->get_transformation_matrix(graph_state_.room_name, node->name(),
                                                                   timestamp_ms, "RT", time_query);
    if (!room_T_node.has_value())
        room_T_node = inner_eigen_api_->get_transformation_matrix(graph_state_.room_name, node->name(),
                                                                  0, "RT", time_query);
    if (!room_T_node.has_value())
        return std::nullopt;

    const auto &m = room_T_node->matrix();
    return Eigen::Vector2f(static_cast<float>(m(0, 3)), static_cast<float>(m(1, 3)));
}

std::optional<std::uint64_t> ControllerWorldModel::pose_stamp_age_ms(std::uint64_t now_ms) const
{
    if (!graph_ || !graph_state_.ready())
        return std::nullopt;
    auto rt_edge = graph_->get_edge(graph_state_.robot_id, graph_state_.room_id, "RT");
    if (!rt_edge.has_value())
        rt_edge = graph_->get_edge(graph_state_.room_id, graph_state_.robot_id, "RT");
    if (!rt_edge.has_value())
        return std::nullopt;
    // The edge keeps a RING BUFFER of stamps (rt_timestamps), so the freshest stamp is NOT simply the last element.
    // ★ rt_head_index is cortex's packed offset of the slot it writes NEXT, not an index into rt_timestamps:
    //   decode it as cortex does (rt_ring.h). Reading v[head] picked an OLD slot on 8 of every 25 writes and
    //   reported a pose up to 1.2 s stale; the policy projected the robot 0.3 m into DOOR_1's jamb (rtD1a, 10-21).
    //   Fall back to the maximum when the index is missing.
    const auto stamps = graph_->get_attrib_by_name<rt_timestamps_att>(rt_edge.value());
    if (!stamps.has_value()) return std::nullopt;
    const auto &v = stamps.value().get();
    if (v.empty()) return std::nullopt;
    std::uint64_t newest = 0;
    if (const auto head = graph_->get_attrib_by_name<rt_head_index_att>(rt_edge.value()); head.has_value() and head.value() >= 0)
        newest = v[rc::rt::latest_slot_from_head(static_cast<std::size_t>(head.value()), v.size())];
    else
        newest = *std::max_element(v.begin(), v.end());
    if (newest == 0 or now_ms < newest) return std::nullopt;   // unstamped, or clocks disagree
    return now_ms - newest;
}

std::optional<ControllerPoseUncertainty> ControllerWorldModel::read_pose_uncertainty(std::uint64_t timestamp_ms) const
{
    if (!graph_ || !graph_state_.ready())
        return std::nullopt;

    auto rt_edge = graph_->get_edge(graph_state_.robot_id, graph_state_.room_id, "RT");
    if (!rt_edge.has_value())
        rt_edge = graph_->get_edge(graph_state_.room_id, graph_state_.robot_id, "RT");
    if (!rt_edge.has_value())
        return std::nullopt;

    // ★READ IT THROUGH cortex's OWN ACCESSOR, not by hand-indexing the flat attribute.
    //
    // What this replaced was wrong twice over. rt_covariance is a 6x6 ROW-MAJOR SE3 covariance
    // [x,y,z,rx,ry,rz] (RT_COVARIANCE_BLOCK_SIZE = 36 in cortex's dsr_rt_api.cpp; the concept agents'
    // writers spell the same order out), so:
    //   · flat[0] and flat[7] ARE var_x and var_y — those two were right;
    //   · flat[14] = [2*6+2] is var_Z. Yaw is [5*6+5] = [35]. The rotation throttle was therefore being
    //     driven by the robot's HEIGHT uncertainty;
    //   · and the guard `size() < 15` waved through a 36-element block, and a whole RING of them, without
    //     noticing either. On edges cortex's RT api manages the attribute is a ring of blocks, so block 0
    //     is not necessarily the newest — the flat read could also be an arbitrarily stale covariance.
    //
    // RT_API::get_edge_RT_covariance() already handles all of that: ring vs single block, the head index,
    // and timestamp selection. Asking it is both correct and the only version that stays correct if the
    // packing changes.
    if (rt_api_ == nullptr)
        return std::nullopt;
    // ── THE UNCERTAINTY MUST DESCRIBE THE POSE BEING ACTED ON, NOT A DIFFERENT ONE ──────────────
    // This used to call with the defaults -- newest block, Nearest -- while the pose these numbers
    // throttle is read by read_robot_pose_latest(timestamp_ms), pinned to an instant and interpolated.
    // So a pose from one moment was being paired with a confidence from another. Nothing complains:
    // both are well-formed, and the mismatch shows up only as a speed limiter reacting to the wrong
    // uncertainty, which looks like tuning.
    // ★SAME INSTANT AND SAME MODE AS THE POSE READ. (Until 2026-11-11 that was Interpolated, and this said "NOT
    // Extrapolated, deliberately": the pose was interpolated inside a ring the IMU-rate ticks kept ahead of now. They are
    // off now, the pose IS walked, and the widened covariance is the honest one.)
    // ★ 2026-11-11: the pose these numbers throttle is now WALKED past the ring's end (read_robot_pose_latest, Extrapolated —
    //   the 20 Hz ring no longer holds IMU-rate predictions), so its covariance is the walked one: cortex grows it with the
    //   extrapolation interval. Same instant, same mode, as the rule above says.
    const auto time_query = (params_ != nullptr and params_->interpolate_rt)
                            ? DSR::RT_API::TimeQuery::Extrapolated
                            : DSR::RT_API::TimeQuery::Nearest;
    const auto cov = rt_api_->get_edge_RT_covariance(rt_edge.value(), timestamp_ms, time_query);
    if (not cov.has_value())
        return std::nullopt;

    // Full SE(2) block (x, y, yaw) + the two derived stds — yaw is (5,5), was (2,2) (controller_runtime_types.h).
    return pose_uncertainty_from_se3(*cov);
}

// ★PLACE PREFERENCES (2026-12-08, docs/superpowers/specs/2026-12-08-person-preferences-design.md): the person's
//   preferences LTOM publishes (ltom_pref_*) become ONE named cost term in the affordance contest — the nats of
//   ending where the person asked the robot not to be (room via its parent chain's room_id, doors on that chain).
//   Never a filter: a large enough gain still wins a "rather not". No preference ⇒ no term ⇒ scores unchanged.
// The object's footprint in the room frame: its RT pose (main-thread inner-eigen, optional checked) and width_m / depth_m.
std::optional<rc::policy::PrefFootprint> ControllerWorldModel::read_object_footprint(const std::string &name) const
{
    if (name.empty() or not graph_ or not inner_eigen_api_ or not graph_state_.ready()) return std::nullopt;
    const auto node = graph_->get_node(name);
    if (not node.has_value()) return std::nullopt;
    const auto T = inner_eigen_api_->get_transformation_matrix(graph_state_.room_name, name);
    if (not T.has_value()) return std::nullopt;
    const auto &m = T->matrix();
    rc::policy::PrefFootprint fp;
    fp.c = Eigen::Vector2f(static_cast<float>(m(0, 3)), static_cast<float>(m(1, 3)));
    fp.yaw = static_cast<float>(std::atan2(m(1, 0), m(0, 0)));
    const float w = graph_->get_attrib_by_name<width_m_att>(node.value()).value_or(0.f);
    const float d = graph_->get_attrib_by_name<depth_m_att>(node.value()).value_or(0.f);
    if (not (std::isfinite(fp.c.x()) and std::isfinite(fp.c.y()) and std::isfinite(fp.yaw))) return std::nullopt;
    fp.half = Eigen::Vector2f(std::isfinite(w) ? 0.5f * std::max(0.f, w) : 0.f, std::isfinite(d) ? 0.5f * std::max(0.f, d) : 0.f);
    return fp;
}

// ★ MOTION PREFERENCES, EVERY CYCLE, EVERY MODE (final review C1, 2026-12-12): called once per control cycle from
//   ControllerSession::sync_world_state, on the main thread, whatever the drive mode. It was folded into update_pref_term,
//   which runs only inside read_target_in_room — skipped in the mission, Target and Command-without-order modes — so a
//   preference said mid-mission never applied and "forget that" never restored the speed there.
void ControllerWorldModel::refresh_motion_prefs() const
{
    if (not graph_) return;
    const auto prefs = rc::pref::load_place_preferences(*graph_);
    // The motion kinds (speed, turn rate, clearance, slow_near) are not place costs: they go to the policy, the route and the
    // tracker through motion_prefs() and the resolved footprints, and are logged once per change.
    motion_prefs_ = rc::pref::motion_prefs(prefs);
    const auto lookup = [this](const std::string &n) { return read_object_footprint(n); };
    clear_fp_ = rc::policy::resolve_clearances(motion_prefs_.clear, lookup);
    slow_fp_ = rc::policy::resolve_slow_near(motion_prefs_.slow, lookup);
    {
        const auto &m = motion_prefs_;
        const std::string line = std::format("v* {} w* {} clearance {}/{} slow_near {}/{}",
            m.v_pref ? std::format("{:.2f}", rc::pref::preferred_speed(*m.v_pref, m.v_level, 1e9f)) : std::string("-"),
            m.w_pref ? std::format("{:.2f}", rc::pref::preferred_speed(*m.w_pref, m.w_level, 1e9f)) : std::string("-"),
            clear_fp_.size(), m.clear.size(), slow_fp_.size(), m.slow.size());
        if (line != motion_logged_)
        {
            motion_logged_ = line;
            std::println("[motion-pref] {}", line);
        }
    }
}

// The place half: the "pref" cost term in the affordance contest (read_target_in_room, only where the contest runs).
void ControllerWorldModel::update_pref_term() const
{
    auto prefs = rc::pref::load_place_preferences(*graph_);
    std::erase_if(prefs, [](const rc::pref::PlacePreference &p) { return rc::pref::is_motion_kind(p.kind); });
    if (prefs.empty())
    {
        affordance_manager_->clear_cost_term("pref");
        return;
    }
    // A door's offers (approach / open / cross) hang under the door, in the room the robot is in; crossing leads into
    // the room BEYOND it, which LTSM's remembered topology names (a passage's live door and its two rooms).
    std::vector<rc::topo::TopoPassageInfo> passages;
    if (const auto n = graph_->get_node("ltsm_topology"); n.has_value())
        if (const auto json = graph_->get_attrib_by_name<ltsm_topology_att>(n.value()); json.has_value())
            if (auto t = rc::topo::decode_topology(json.value()); t.has_value()) passages = std::move(t->passages);
    affordance_manager_->set_cost_term("pref",
        [prefs = std::move(prefs), passages = std::move(passages)](DSR::DSRGraph &G, const DSR::Node &a,
                                                                   const rc::AffordanceManager::Target &)
        {
            rc::pref::Place where{.room_key = rc::affordance::target_room_key(G, a), .doors = rc::affordance::target_doors(G, a)};
            if (not where.doors.empty()) where.beyond = rc::pref::far_room_keys(passages, where.doors, where.room_key);
            return rc::pref::place_cost_nats(prefs, where);
        });
}

std::optional<ControllerTargetInfo> ControllerWorldModel::read_target_in_room(std::uint64_t timestamp_ms) const
{
    if (!graph_ || !inner_eigen_api_ || !graph_state_.ready() || !params_)
        return std::nullopt;

    if (affordance_manager_)
    {
        // Robot room-frame position feeds the grounded EFE nav-cost term in select_target.
        // Leave it unset (nullopt) until a live pose is available so the nav-cost is ignored,
        // rather than scoring affordances by their distance from the room origin.
        std::optional<Eigen::Vector2f> robot_pos;
        if (const auto pose = read_robot_pose_in_room(timestamp_ms, std::nullopt); pose.has_value())
            robot_pos = pose->pos;
        update_pref_term();
        const auto affordance_target = [&]{ RC_STAGE("wm.select_target"); return affordance_manager_->select_target(graph_, robot_pos); }();
        for (const auto &c : affordance_manager_->last_candidates())
            for (const auto &[name, v] : c.terms)
                if (name == "pref")
                    if (const auto it = pref_logged_.find(c.node_name); it == pref_logged_.end() or it->second != v)
                    {
                        pref_logged_[c.node_name] = v;
                        if (v != 0.f or it != pref_logged_.end()) std::println("[aff-select] pref {} {:.1f} nats", c.node_name, v);
                    }
        if (affordance_target.has_value())
        {
            ControllerTargetInfo info;
            info.node_id = affordance_target->node_id;
            info.node_name = affordance_target->node_name;
            info.room_pos = affordance_target->room_pos;
            info.yaw_rad = affordance_target->yaw_rad;
            info.epistemic_gain = affordance_target->epistemic_gain;
            info.epistemic_pending = affordance_target->epistemic_pending;
            info.from_affordance = true;
            info.epoch = affordance_target->epoch;
            info.parent_node_id = affordance_target->parent_node_id;
            if (!finite_target_info(info))
                return std::nullopt;
            return info;
        }
    }

    const auto edges = graph_->get_edges_by_type(params_->target_edge_type);
    if (edges.empty())
        return std::nullopt;

    const auto time_query = params_->interpolate_rt ? DSR::RT_API::TimeQuery::Interpolated
                                                    : DSR::RT_API::TimeQuery::Nearest;
    for (const auto &edge : edges)
    {
        std::uint64_t target_id = edge.to();
        if (edge.to() == graph_state_.room_id || edge.to() == graph_state_.robot_id)
            target_id = edge.from();
        else if ((edge.from() == graph_state_.room_id || edge.from() == graph_state_.robot_id) && edge.to() != 0)
            target_id = edge.to();

        if (target_id == 0 || target_id == graph_state_.room_id || target_id == graph_state_.robot_id)
            continue;

        const auto target_name = graph_->get_name_from_id(target_id);
        if (!target_name.has_value())
            continue;

        const auto translation = inner_eigen_api_->transform(graph_state_.room_name,
                                                             *target_name,
                                                             timestamp_ms,
                                                             "RT",
                                                             time_query);
        if (!translation.has_value())
            continue;

        ControllerTargetInfo info;
        info.node_id = target_id;
        info.node_name = *target_name;
        info.room_pos = Eigen::Vector2f(static_cast<float>(translation->x()), static_cast<float>(translation->y()));
        info.from_affordance = false;
        if (!finite_target_info(info))
            continue;
        return info;
    }

    return std::nullopt;
}

// ★WHAT MAKES A TARGET THE SAME TARGET — AND WHY GAIN IS NOT PART OF IT.
// This predicate decides `target_changed`, and `target_changed` throws the plan away and replans. So
// every field named here is a licence to replan, and a field that varies for reasons unrelated to WHERE
// the robot must go is a licence to replan for no reason.
// `epistemic_gain` was in this list, compared to 1e-3. It is the producer's estimate of a viewpoint's
// VALUE, and room_concept confirmed (2026-08-19) that it rewrites the offered target every cycle, gain
// included, for the whole Offered-but-not-yet-claimed window — `AffordanceManager::publish_target`
// only refuses rewrites once the target is CLAIMED. So a live belief update read here as a brand-new
// target instance, on a target whose pose had not moved a millimetre.
// ★A GAIN IS A PRIORITY, NOT AN IDENTITY. A target is identified by WHERE IT IS. The producer's
// opinion of how much it is worth belongs to selection — it decides which target to pursue — and must
// not survive into "is this still the thing I am driving to". Room's own words, and they are right:
// damping the gain upstream would degrade a real signal to satisfy an identity test.
// ★THE SHARED LAYER ALREADY KNEW. `AffordanceManager`'s log dedup key carries the identical note —
// "identity only (name + parent type) ... must NOT embed gain/shape/pending — those wobble every cycle"
// (affordance_manager.cpp:27-28). The lesson was learned once, for a log line, and never reached the
// predicate that throws away plans. Gain remains where it belongs: the EFE selection at
// affordance_manager.cpp:490, G = lambda_cost*nav_dist - epistemic_gain, which is about WHICH target
// to pursue, not about whether the one in hand is still the same one.
// Everything left here is geometry or channel: which node, from which source, at what pose and facing.
bool ControllerWorldModel::same_target_instance(const ControllerTargetInfo &lhs, const ControllerTargetInfo &rhs)
{
    constexpr float pos_eps_m = 0.05f;
    constexpr float yaw_eps_rad = 0.05f;

    // ★★★IDENTITY IS WHERE THE TARGET IS, NOT WHAT THE PROTOCOL IS DOING ABOUT IT.
    // `epistemic_pending` used to be compared here, and it is a PROTOCOL STATE BIT: it flips from false
    // to true every time the producer re-arms the node. So re-offering the SAME standpoint read as a
    // different target instance, which set `target_is_new_`, which fed the rule "if the goal reads
    // reached on the first cycle after adopting it, no approach happened — refuse it". The robot was
    // standing on that standpoint because it had already driven there, so:
    //     re-arm -> looks new -> already reached -> REFUSED: already at this standpoint on the first cycle
    //     -> producer re-arms -> ... for ever, with the robot parked.
    // ★It is the same defect as `epistemic_gain`, removed from this comparison in 7fb6a62 for the same
    // reason: a value that changes for protocol reasons cannot be part of a target's identity. What
    // identifies a standpoint is the node it belongs to, where it is, and which way it faces.
    // ★Dropping it does not lose a replan that matters: a re-arm at an unchanged pose needs no new path,
    // and any real move of the standpoint is still caught by the pose and yaw tests below.
    return lhs.node_id == rhs.node_id
        && lhs.from_affordance == rhs.from_affordance
        && (lhs.room_pos - rhs.room_pos).cwiseAbs().maxCoeff() < pos_eps_m
        && std::abs(lhs.yaw_rad - rhs.yaw_rad) < yaw_eps_rad;
}