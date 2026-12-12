// door_core.cpp — see door_core.h. The tracker slice below was MOVED from specificworker.cpp (run_instance_tracker,
// merge_overlapping_instances) and door_fitter.cpp (frame_admissible, update_ego_motion, point_in_room) with its
// comments; what changed is only where each value comes from (the input / the TrackerWorld instead of the graph,
// the ingestors and the fitter) and where each decision goes (the sinks instead of std::print / log_tracker_event).
#include "door_core.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <format>
#include <limits>
#include <locale>
#include <numbers>
#include <set>
#include <sstream>
#include <unordered_set>
#include <utility>

#include "../door_standpoint.h"                          // polygon_contains: the doorway mask seen THROUGH (sightline_exit)
#include "../door_leaf_visibility.h"                     // leaf_closedness / ricoh_detect_scale (Task D2)
#include "../../../common/instance_tracker/birth_evidence.h"   // rc::birth::evidence (SHARED)
#include "../../../common/track/merge_sweep.h"                 // rc::track::merge_overlapping_sweep (SHARED, no Qt)
#include "../../../common/footprint/footprint.h"               // rc::geom::Footprint, overlap_ratio
#include "../../../common/nbv/identified_obstacle.h"           // rc::nbv::identified_obstacle (SHARED, pure)

namespace rc::door::core
{
namespace
{
// ★A DOORWAY'S MASK IS SEEN THROUGH IT (2026-11-11, clean51 door_3). The "door" mask labels the doorway; where the leaf is open
//  its depth points are whatever the camera sees THROUGH the opening — the next room's far wall, metres beyond the wall that
//  holds the door. The fit already reads the mask that way (associate_wall: the wall the sightline LEAVES the room through
//  holds the door), so door_3 was seated on room_2's wall (y ≈ 0.22) while its detections — the mask centroids — stayed
//  2.2 m beyond it, on the bathroom's far wall (y ≈ −2.0). The tracker gates on the centroid, so not one later mask of
//  door_3 associated with it: matched_frames stayed 1 (< kFitWithoutFreshDataFrames), the fit never ran again, the leaf
//  angle never left its prior, and neither `open` nor `cross` was offered for 28 min. (clean50 survived on 5 lucky frames.)
//  The detection model now says the same thing the fit says: a centroid BEYOND the room's walls was seen through the wall
//  its sightline leaves by, so the detection is placed where that sightline leaves the room. A centroid inside the room is
//  untouched; a proto room's outline is a frontier (no wall: nothing to have been seen through), so it is untouched too.
std::optional<Vec2f> sightline_exit(const Vec2f& cam, const Vec2f& p, const std::vector<Vec2f>& poly)
{
    if (poly.size() < 3 or not rc::door::polygon_contains(cam, poly) or rc::door::polygon_contains(p, poly))
        return std::nullopt;
    const auto cross = [](const Vec2f& a, const Vec2f& b) { return a.x() * b.y() - a.y() * b.x(); };
    const Vec2f d = p - cam;
    float best_t = std::numeric_limits<float>::max();
    for (std::size_t i = 0; i < poly.size(); ++i)
    {
        const Vec2f a = poly[i], ab = poly[(i + 1) % poly.size()] - a;
        const float rxs = cross(d, ab);
        if (std::abs(rxs) < 1e-12f) continue;   // parallel: never a crossing
        const float t = cross(a - cam, ab) / rxs, u = cross(a - cam, d) / rxs;
        if (t > 0.0f and t <= 1.0f and u >= 0.0f and u <= 1.0f) best_t = std::min(best_t, t);
    }
    if (best_t > 1.0f) return std::nullopt;
    return Vec2f(cam + best_t * d);
}

using K = rc::door::DoorDecisionKind;

// ─── Footprint geometry: the plane maths is SHARED (common/footprint) ────────────────────────────
// ★A DOOR'S FOOTPRINT IS ITS APERTURE, NOT ITS LEAF — (ap_cx, ap_cy, ap_yaw) with the panel width across
// and the panel THICKNESS as the second extent. Two doors are the same door when their apertures coincide;
// a swung leaf moves while the aperture does not, so merging on the leaf would split one door in two every
// time it opened.
rc::geom::Footprint footprint_of(const rc::DoorState& s)
{ return { s.ap_cx, s.ap_cy, s.w, s.thickness, s.ap_yaw }; }

float footprint_overlap_ratio(const rc::DoorState& a, const rc::DoorState& b)
{ return rc::geom::overlap_ratio(footprint_of(a), footprint_of(b)); }

// Point-in-convex-quad, by consistent sign of the cross product around the loop. The quads here come
// straight from door_geometry (leaf or aperture), so they are convex and correctly ordered by
// construction — no general polygon test is warranted.
bool point_in_quad(const std::array<Eigen::Vector2f, 4>& q, const Eigen::Vector2f& p)
{
    int pos = 0, neg = 0;
    for (int i = 0; i < 4; ++i)
    {
        const Eigen::Vector2f& a = q[static_cast<std::size_t>(i)];
        const Eigen::Vector2f& b = q[static_cast<std::size_t>((i + 1) % 4)];
        const float cr = (b.x() - a.x()) * (p.y() - a.y()) - (b.y() - a.y()) * (p.x() - a.x());
        if (cr > 0.f) ++pos; else if (cr < 0.f) ++neg;
    }
    return pos == 0 or neg == 0;
}

// The live instances keyed in the WORLD's iteration order, with the find()/iteration the shared merge sweep needs.
// ★Order is the agent's unordered_map order: the sweep's pair order and its ties depend on it.
struct DoorViews
{
    using value_type = std::pair<std::uint64_t, TrackedDoor>;
    std::vector<value_type> v;
    explicit DoorViews(const std::vector<TrackedDoor>& doors)
    { v.reserve(doors.size()); for (const auto& d : doors) v.emplace_back(d.id, d); }
    auto begin() { return v.begin(); }
    auto end()   { return v.end(); }
    [[nodiscard]] std::size_t size() const { return v.size(); }
    auto find(std::uint64_t id) { return std::ranges::find(v, id, &value_type::first); }
};

const TrackedDoor* find_door(const std::vector<TrackedDoor>& doors, std::uint64_t id)
{
    const auto it = std::ranges::find(doors, id, &TrackedDoor::id);
    return it == doors.end() ? nullptr : &*it;
}
}  // namespace

DoorCore::DoorCore(const DoorCoreConfig& cfg) : cfg_(cfg), places_(cfg.door.exist_geometry_may_refute, cfg.door.exist_lookalike_prob, cfg.door.exist_one_model,
          rc::door::crossing_logodds(cfg.door.exist_cross_passable_prior, cfg.door.exist_cross_leak), cfg.door.exist_view_rate_model)
{
    // The fit reads the core's views of the input: the mask packet, the low-LiDAR sweep, and the ONE claim set per cycle.
    fit_.set_sources(&masks_, &leaf_sweep_, &claims_);
}

void DoorCore::connect(TrackerWorld* world, DoorCoreSinks sinks)
{
    world_ = world;
    sinks_ = std::move(sinks);
    // The fit's stdout lines and CSV rows reach the adapter through the same diag sink (not into out.diag: the fit can
    // run outside step(), for a restored or carried door, where there is no cycle output to append to).
    if (sinks_.diag) fit_.set_diag([this](const DiagRow& r) { sinks_.diag(r); });
    else             fit_.set_diag({});
}

TrackedDoor tracked_view(std::uint64_t id, const rc::DoorFitState& inst)
{
    TrackedDoor d;
    d.id = id;
    d.name = inst.node_name;
    d.state = inst.model.state();
    d.aperture = inst.aperture;
    d.leaf_pose = inst.leaf_pose;
    d.phi_est = inst.phi_est;
    d.is_bearing_hypothesis = inst.is_bearing_hypothesis;
    d.ai2_initialized = inst.ai2_initialized;
    d.belief = inst.ai2_initialized ? &inst.ai2_belief : nullptr;
    d.chain_cov_xx = inst.chain_cov_xx;
    d.chain_cov_yy = inst.chain_cov_yy;
    d.roi_valid = inst.roi_valid;
    d.matched_frames = inst.matched_frames;
    d.assigned_mask_idx = inst.assigned_mask_idx;
    return d;
}

std::vector<TrackedDoor> TrackerWorld::doors() const
{
    std::vector<TrackedDoor> out;
    const auto states = fit_states();
    out.reserve(states.size());
    for (const auto& [id, inst] : states)   // ★the world's own order: association ties resolve by it
        out.push_back(tracked_view(id, *inst));
    return out;
}

void DoorCore::set_cycle_views(const DoorCycleInput& in)
{
    fit_.set_clock(in.t_steady_ns, in.t_wall_ms);
    fit_.set_camera(CameraModel::room_T_zed(in.robot), in.camera);
    fit_.set_lidar_model(detectors_.lidar.through_open, detectors_.lidar.through_wall);
}

void DoorCore::record(K k, std::uint64_t id, float x, float y, std::string note, std::string name, DoorCycleOutput& out)
{
    // The same record log_tracker_event wrote: a = x, b = y (the floats, widened), c = d = 0.
    rc::door::DoorDecision d{out.cycle, out.t_ms, static_cast<std::uint16_t>(k), id, std::move(name),
                             static_cast<double>(x), static_cast<double>(y), 0.0, 0.0, std::move(note)};
    if (sinks_.decision) sinks_.decision(d);
    out.decisions.push_back(std::move(d));
}

void DoorCore::diag(std::string stream, std::string line, DoorCycleOutput& out)
{
    DiagRow r{std::move(stream), std::move(line)};
    if (sinks_.diag) sinks_.diag(r);
    out.diag.push_back(std::move(r));
}

void DoorCore::observe_media(const DoorCycleInput& in)
{
    masks_.apply(in.masks);
    leaf_sweep_.apply(in.bpearl);
    images_.apply(in.rgb_gray, in.depth);   // a tape's recorded frames (live: nullopt here — the world stages them)
    set_cycle_views(in);
}

bool DoorCore::frame_admissible(const MaskSlice& sl, const EgoMotion& ego, const rc::DoorConfig& cfg)
{
    // One-model: truncation is a loss of information, not a reason to erase the frame as a trial (the existence cliff is gone; the
    // fit's own gate in door_fit.cpp still keeps a truncated frame from moving geometry, and the support row is weighted 1 - trunc).
    if (not cfg.exist_one_model and sl.trunc_frac > cfg.ai2_trunc_gate_frac)
        return false;
    // kept: the motion confirm-only part stays under the flag until ego-motion variance enters existence as a continuous term; listed as a remaining switch
    if (not cfg.ai2_motion_confirm_only)
        return true;
    const bool moving = ego.lin_mps   > cfg.ai2_still_lin_mps
                     or ego.ang_radps > cfg.ai2_still_ang_radps
                     or std::abs(sl.motion_dotd) > cfg.ai2_still_dotd;
    if (not moving)
        return true;
    return cfg.ai2_moving_update_center_radius >= 0.0f
       and sl.centroid_radius <= cfg.ai2_moving_update_center_radius;
}

std::vector<rc::exclusion::Claim> DoorCore::claims_from(const std::vector<ObjectInfo>& objects)
{
    // rc::exclusion::foreign_claims(G, inner, "door") = collect_graph_obstacles_identified over the object/box nodes
    // (skip the passage anchor; true extents only; the ts=0 room-frame pose) then drop our own prefix. The snapshot
    // recorded exactly those attributes and that pose for every foreign object/box node, in the same type order.
    std::vector<rc::nbv::IdentifiedObstacle> obs;
    for (const auto& o : objects)
    {
        if (o.is_anchor) continue;
        if (not rc::nbv::has_footprint(o.width_m, o.depth_m)) continue;
        if (not o.room_T_node.has_value()) continue;   // the transform did not resolve when it was recorded
        obs.push_back(rc::nbv::identified_obstacle(o.name, o.id, o.width_m.value(), o.depth_m.value(), o.height_m,
                                                   o.room_T_node.value()));
    }
    return rc::exclusion::foreign_claims_from(obs, "door");
}

DoorCycleOutput DoorCore::step(const DoorCycleInput& in)
{
    reg_cache_.clear();   // one LiDAR registration per aperture per cycle (registered())
    DoorCycleOutput out;
    out.cycle = in.cycle;
    out.t_ms = in.t_ms();
    if (world_ == nullptr)
        return out;
    using Clk = std::chrono::steady_clock;   // PF3 profile: diagnostic stamps only (StepProfile)
    ++prof_.steps;
    auto t0 = Clk::now();
    observe_media(in);
    prof_.add(StepProfile::Media, t0);
    t0 = Clk::now();
    out.room_id = world_->room_id();
    // robot/camera speed → "be-still-to-update" gate (once per cycle) — was fitter_->update_ego_motion()
    ego_.update(CameraModel::room_T_zed(in.robot), in.t_steady_ns);
    cam_xy_.reset();
    if (in.robot.room_T_body.has_value())
        cam_xy_ = Vec2f(static_cast<float>(in.robot.room_T_body->coeff(0, 3)), static_cast<float>(in.robot.room_T_body->coeff(1, 3)));
    // ONE ego-motion: the fit's confirm-only gate reads the value the birth gate uses (was fitter_->set_ego_motion).
    fit_.set_ego_motion(ego_.lin_mps, ego_.ang_radps);
    fit_.set_ricoh_origin(cam_xy_);
    // ★Task C: the body centre and its pose spread, for the body-in-aperture evidence about the leaf.
    {
        std::optional<Eigen::Matrix2f> cov;
        if (in.robot.rt_cov.has_value() and in.robot.rt_cov->allFinite())
            cov = Eigen::Matrix2f(in.robot.rt_cov->topLeftCorner<2, 2>().cast<float>());
        fit_.set_robot_body(cam_xy_, cov);
    }
    // ★ONE claim set per cycle for the SHARED mutual-exclusion rule: who else claims room space (was the graph walk at
    // the top of compute(); now the snapshot of the same nodes taken at the top of the cycle). The birth filter AND the
    // fit's point exclusion read it (Task 4b: the worker's own second walk, foreign_claims_, is gone).
    claims_ = claims_from(in.objects);
    // The containment prior's polygon, as the world holds it (live: the fit's own copy, set by refresh_room_geometry).
    fit_.set_room_polygon(world_->room_polygon());
    // …and what that polygon IS: a provisional room's is a free-space frontier, not walls (DoorFit::set_room_is_proto).
    // Read from the cycle's own snapshot of the rooms, so a replay of the tape decides it exactly as the live run did.
    fit_.set_room_is_proto(std::ranges::any_of(in.rooms.rooms, [&](const RoomInfo& r)
                                               { return r.id == world_->room_id() and r.is_proto; }));
    info_ = {};
    // ★Task 8: the place table's memory, once, from the identity table the adapter loaded at startup; the room's NAME keys
    //  its rows, and a change of room is a new VISIT (views of different visits are never one view).
    if (not places_loaded_ and in.identity_load.has_value())
    {
        places_loaded_ = true;
        if (in.identity_load->file_present)
        {
            std::istringstream is(in.identity_load->csv_text);
            places_.load(rc::door::parse_identity_table(is), cfg_.door.tracker_detection_noise_m);
            visit_ = std::max(visit_, places_.max_visit());   // session-scoped visits: this session's first visit follows the table's last
        }
    }
    room_name_.clear();
    for (const auto& r : in.rooms.rooms)
        if (r.id == world_->room_id()) room_name_ = r.name;
    if (world_->room_id() != visit_room_) { visit_room_ = world_->room_id(); ++visit_; }
    track_episodes(in, out);
    // ★ FACT_HOLD OF THE LEAF ONLY WHILE THE ROBOT IS STILL AT THE DOORWAY (2026-11-01, user approved). The hold exists because views from
    //   in or right beside the doorway re-judged a just-crossed leaf wrongly (pingpong2/13). It held FOR EVER: warm26's DOOR_0,
    //   crossed in leg 3, kept an unmeasured 69 deg through a hand open and close while the robot stood in front of it, wide
    //   open. Held while the robot's body is within the leaf's swept radius of the opening (the leaf's width plus the body's
    //   reach) — where those views come from; beyond it the crossing is the prior and the door is measured again.
    constexpr float kBodyReachM = 0.45f;   // Shadow's circumscribed radius hypot(0.284, 0.23) = 0.37 m, + its pose sigma
    for (const auto& [id, inst] : world_->fit_states())
    {
        const bool crossed = std::ranges::contains(in.backed_faces, id);
        bool at_doorway = false;
        if (crossed and cam_xy_.has_value())
            at_doorway = (*cam_xy_ - inst->aperture.centre_xy()).norm() < inst->aperture.w + kBodyReachM;
        inst->fact_backed = crossed;                       // EXISTENCE: a crossed door is not removed for being out of view
        if (crossed) inst->belief.note_crossing();         // ...pending until the room switch stands (place_belief.h)
        inst->fact_hold_leaf = crossed and at_doorway;     // LEAF + POSE frozen only while the robot is at the doorway
    }

    prof_.add(StepProfile::Setup, t0);
    t0 = Clk::now();
    merge(out);                 // enforce physical exclusion before associating/birthing this cycle
    prof_.add(StepProfile::Merge, t0);
    t0 = Clk::now();
    associate(in, out);
    prof_.add(StepProfile::Associate, t0);
    t0 = Clk::now();
    world_->after_association(info_);
    prof_.add(StepProfile::WorldAssoc, t0);
    t0 = Clk::now();
    // The existence update, where the old run_instance_tracker ran it (the tail of after_association): the semantic
    // field the worker refreshed there (recorded into the input by then), the frames it pumped there, then the update.
    semantic_.apply(in.semantic_state, in.semantic);
    world_->stage_images(images_);
    if (cfg_.door.exist_enabled)
        update_existence(in, out);
    prof_.add(StepProfile::Existence, t0);
    t0 = Clk::now();
    births(in, out);
    prof_.add(StepProfile::Births, t0);
    fit_doors(out);   // (its own stages: Observe / Infer / WorldFit)
    t0 = Clk::now();
    refresh_competition();
    prof_.add(StepProfile::Compete, t0);
    return out;
}

// The fit of every door the world offers — compute()'s door loop and process_door_node's fit, moved (Task 4b) — then
// the decision log's Phi row per door. In the old order: births first (a newborn's belief initialises on its birth
// slice this very cycle), each door published right after its own fit (after_fit), the Phi rows after the loop.
void DoorCore::fit_doors(DoorCycleOutput& out)
{
    if (cfg_.door.exist_one_model)
    {   // ★per-bin freedom for a LIVE door's LiDAR opening (final review 5): the OTHER live doors' spans on its wall hold their bins (last cycle's r), as for candidates
        const auto& polygon = fit_.room_polygon();
        const auto& groups = groups_cached();
        const auto states = world_->fit_states();
        std::vector<int> wall(states.size(), -1);
        for (std::size_t i = 0; i < states.size(); ++i)
            if (not states[i].second->is_bearing_hypothesis and last_p_door_.contains(states[i].first))
                wall[i] = wall_of(states[i].second->aperture.centre_xy(), polygon, groups);
        for (std::size_t i = 0; i < states.size(); ++i)
        {
            auto& mine = states[i].second->lidar_claims;
            mine.clear();
            if (wall[i] < 0) continue;
            for (std::size_t j = 0; j < states.size(); ++j)
                if (j != i and wall[j] == wall[i])
                    mine.push_back({states[j].second->aperture.centre_xy(), 0.5f * states[j].second->aperture.w, last_p_door_.at(states[j].first)});
        }
    }
    auto t_targets = std::chrono::steady_clock::now();
    const auto targets = world_->fit_targets();
    prof_.add(StepProfile::WorldFit, t_targets);
    for (const auto id : targets)
    {
        auto t0 = std::chrono::steady_clock::now();
        rc::DoorFitState* inst = world_->begin_fit(id);
        prof_.add(StepProfile::WorldFit, t0);
        if (inst == nullptr)
            continue;
        ++inst->processed_cycles;
        t0 = std::chrono::steady_clock::now();
        const auto observation = fit_.observe(*inst);
        prof_.add(StepProfile::Observe, t0);

        // Stale check: skip heavy update if data hasn't moved for too long
        // ONE-MODEL (S10): no frame-count gate. The fit with no fresh data is the belief's own ageing (Sigma grows on the agent clock) and the
        // LiDAR leaf channel, which no new ledger view announces: gating it on "a new view since the last fit" starved both (tape_dm: 12
        // removals/13 births against 2/4), so every fitted door is fitted every cycle.
        if (not cfg_.door.exist_one_model and not rc::door::fitted_this_cycle(observation.has_fresh_data, inst->matched_frames))
            continue;
        // ★ A FACE BACKED BY A CROSSING KEEPS ITS POSE AND ITS LEAF (FACT_HOLD; user 2026-10-31 "hold both"): the body went
        //   through it, where it is and that it is open are what the crossing measured. pingpong13 door_6 (the entry mirror)
        //   was refit from inside room_1 1 m along the wall and its leaf 85 -> 66.6 deg, then retracted. No refit while
        //   backed, except while our own command swings the leaf (close-behind).
        if (inst->fact_hold_leaf and not inst->phi_cmd_active)
            continue;

        t0 = std::chrono::steady_clock::now();
        const float free_energy = fit_.run_inference(*inst, observation);
        prof_.add(StepProfile::Infer, t0);
        t0 = std::chrono::steady_clock::now();
        world_->after_fit(id, observation, free_energy);
        prof_.add(StepProfile::WorldFit, t0);
    }

    // Decision log: each instance's leaf-angle posterior as it stands after this cycle's fitting.
    for (const auto& [id, inst] : world_->fit_states())
        if (not inst->is_bearing_hypothesis)
        {
            rc::door::DoorDecision d{out.cycle, out.t_ms, static_cast<std::uint16_t>(K::Phi), id, inst->node_name,
                                     inst->phi_est, inst->phi_sigma, inst->phi_measured ? 1.0 : 0.0, inst->phi_support, {}};
            if (sinks_.decision) sinks_.decision(d);
            out.decisions.push_back(std::move(d));
        }
}

// Collapse instances whose seat footprints overlap (same physical door fitted twice): keep the one with
// more integrated fresh evidence, retire the other (affordance + node). Runs before tracking so a
// duplicate is gone before it is fed a mask. Mirrors table_concept::merge_overlapping_instances.
void DoorCore::merge(DoorCycleOutput& out)
{
    if (cfg_.door.tracker_merge_overlap <= 0.0f)
        return;
    // One-model (S3): two labels at one hole COMPETE (responsibilities share the mask, the second-door cost is charged by distinctness);
    // there is no separate merge authority and no separation distance beside the tracker's own noise.
    if (cfg_.door.exist_one_model)
        return;

    // The sweep is SHARED (common/track); only the two per-object questions stay here.
    // ★A DOOR'S FOOTPRINT IS ITS APERTURE, NOT ITS LEAF — see footprint_of above: two doors are the same
    // door when their apertures coincide, and a swung leaf moves while the aperture does not.
    DoorViews views(world_->doors());
    info_.merges = rc::track::merge_overlapping_sweep(
        views,
        [&](const TrackedDoor& a, const TrackedDoor& b) -> std::optional<float>
        {
            const float ratio = footprint_overlap_ratio(a.state, b.state);
            return ratio >= cfg_.door.tracker_merge_overlap ? std::optional{ratio} : std::nullopt;
        },
        [](const TrackedDoor& in) { return in.matched_frames; },      // keep the more-observed instance
        [&](std::uint64_t keep, std::uint64_t drop, const TrackedDoor&, const TrackedDoor& dropped, float ratio)
        {
            diag("stdout", std::format("door_concept: [tracker] MERGE id={} into id={} (footprint overlap {:.2f})\n",
                                       drop, keep, ratio), out);
            record(K::Merge, drop, dropped.state.cx, dropped.state.cy,
                 std::format("into {} overlap {:.2f}", keep, ratio), dropped.name, out);
            out.deletes.push_back({drop, "merge"});
            world_->retire(drop);
        });
}

// Data-driven multi-instance lifecycle (mirrors table_concept). Doors are persistent furniture, so
// death is OFF by default (removed only by MERGE); birth_min_sep is wide. The only instance-lifecycle path.
void DoorCore::associate(const DoorCycleInput& in, DoorCycleOutput& out)
{
    const auto& cfg = cfg_.door;
    rc::TrackerParams tp;
    tp.gate_mahalanobis = cfg.tracker_gate_mahalanobis;
    tp.gate_fallback_m  = cfg.tracker_gate_fallback_m;
    tp.detection_noise_m = cfg.tracker_detection_noise_m;
    // ★Task 8 (ruling R2): THE TRACKER'S STREAK IS DEGENERATE ON PURPOSE. birth_frames = 1 and each detection's birth_evidence
    //  is 1 when the door model's verdict on its candidate place says the door exists (L > 0, not removed), else 0: the door
    //  model decides (spec §3.6, birth by comparison); the tracker only enforces separation and association.
    tp.birth_frames     = 1.0f;
    // ★Invariant 5: removal is a Bayesian decision on the existence log-odds, NEVER a miss counter. An
    //    armed death counter beside a live existence channel is a SECOND removal authority, and it is the
    //    one that carries no evidence and leaves no attributable record — a phantom analysis cannot tell a
    //    reasoned removal from a timeout. Tying it to the existence flag makes the two mutually exclusive
    //    by construction, and keeps them A/B-able: turn the channel off and the counter comes back exactly.
    //    door removes on the costed decision over its place belief (decide(belief.L(), role, costs), Task 8; Existence.Enabled).
    tp.death_frames     = std::numeric_limits<int>::max();   // never retire by occlusion:
                                                            // removal is the existence channel's
    // kept: the tracker still needs a separation to keep ONE track per detection (its own noise scale: two detections nearer than their
    // own measurement noise are one detection); no model term does this job, the model's duplicates compete by responsibility instead.
    tp.birth_min_sep_m  = cfg.exist_one_model ? cfg.tracker_detection_noise_m : cfg.tracker_birth_min_sep_m;
    tp.nll_cost         = cfg.tracker_nll_cost;
    tracker_.set_params(tp);

    // Tracks ← live instances: centre from the fit, XY cov from the belief's position covariance Σ.
    const std::vector<TrackedDoor> doors = world_->doors();
    std::vector<rc::TrackView> tracks;
    tracks.reserve(doors.size());
    for (const auto& inst : doors)
    {
        rc::TrackView t;
        t.id = inst.id;
        const auto& s = inst.state;
        // Task 11 fix round 1: associate on the APERTURE (what the "door" mask labels — the doorway frame, door_fitter.cpp),
        // not the leaf centre, which a hinge flip moves by up to a width.
        t.xy = {s.ap_cx, s.ap_cy};
        // Is this instance EXPECTED to be seen this cycle — its model projects into the camera FoV.
        // Read by the tracker's association bookkeeping; out-of-view is a HOLD, never negative evidence.
        // (It used to feed the miss-counter death path too; that path is gone — removal is the
        // existence channel's, which weights absence by p_detect rather than by a frame count.)
        // roi_valid is a cycle stale (set in run_inference) but that is fine for a frustum test.
        t.expected_visible = inst.roi_valid;
        if (inst.ai2_initialized and inst.belief != nullptr)
        {
            // Gate association on the belief's position cov (+ chain) → Mahalanobis S = P + R²I.
            const auto& S = inst.belief->covariance();
            t.cov = Eigen::Matrix2f::Zero();
            t.cov(0, 0) = S(0, 0) + inst.chain_cov_xx;
            t.cov(1, 1) = S(1, 1) + inst.chain_cov_yy;
            t.has_cov = true;
        }
        tracks.push_back(t);
        world_->set_assigned_mask(inst.id, -1);   // cleared; re-set below only if associated this cycle
        world_->set_mask_responsibility(inst.id, 1.0f);
    }

    // Detections ← this frame's "door" mask slices (carry the slice index for the assignment).
    dets_.clear();
    det_w_.clear();
    det_adm_.clear();
    det_rows_.clear();
    const auto& pkt = masks_.packet();

    // ★BIRTH EVIDENCE — the shared CREATE policy (common/instance_tracker/birth_evidence.h). This agent fed
    // the tracker `birth_evidence = 1.0` on EVERY compute cycle, so `birth_frames` counted cycles rather than
    // observations: at ~10 Hz compute against a ~9.5 Hz mask stream one mask frame was counted several times,
    // and "N frames" became well under a second of a single unchanging view — which is how a YOLO false
    // positive on a wall panel becomes furniture. Three rules, none of them a threshold: an OBSERVATION not a
    // cycle; birth admitted by the UPDATE rule (frame_admissible — a frame the fit would refuse may not create
    // an object); and an admissible observation still worth only its reliability (confidence x range).
    // ★A BACKWARD JUMP MEANS THE PRODUCER RESTARTED, NOT THAT THE FRAME IS STALE. mask_frame_id is a
    // PER-PROCESS publish counter: when retina restarts it resets to ~0 while this agent still holds the
    // pre-restart high-water mark, so a plain `>` is false on every subsequent frame — birth_evidence
    // becomes 0 for ever and NO DOOR CAN EVER BE BORN AGAIN in this process. Silently: the candidate
    // simply never matures, so none of the three birth-suppression logs fire and the detections keep
    // arriving normally. Observed live 2026-09-09: retina restarted 11:37:41, a door sat in plain view at
    // 4.97 m with conf 0.67 and 3094 support points, and door_concept produced no birth for minutes with
    // nothing in any log to say why. MaskIngestor::refresh already adopts the new stream on exactly this
    // condition (see its "producer restarted; adopting new stream" note) — this counter is a second,
    // private copy of the same state that was never given the same rule.
    const long pkt_frame = pkt.valid ? static_cast<long>(pkt.frame_id) : 0;
    const bool producer_restarted = pkt.valid and pkt_frame < last_birth_mask_frame_;
    if (producer_restarted)
        diag("stdout", std::format("door_concept: [birth] mask_frame_id {} < last-seen {} — producer restarted; "
                                   "adopting the new stream\n", pkt_frame, last_birth_mask_frame_), out);
    const bool birth_new_obs = pkt.valid and (pkt_frame > last_birth_mask_frame_ or producer_restarted);
    if (birth_new_obs)
        last_birth_mask_frame_ = pkt_frame;
    const rc::birth::Detectability birth_detect{cfg.ai2_periph_ref, 2.5f, 2.0f};

    if (pkt.valid)
        for (int i = 0; i < static_cast<int>(pkt.slices.size()); ++i)
        {
            const auto& sl = pkt.slices[i];
                // ★BOTH CAMERAS OBSERVE; EACH WITH ITS OWN VARIANCE. This used to drop every slice that was not
                // the front RGB-D camera (`may_fit_geometry`: source == 0), because a 360 detection from behind the
                // robot moved bottle_concept's object. The fix for that was too blunt: the ricoh could neither
                // birth, confirm nor refine a door, so a shut DOOR_0 the 360 YOLO saw plainly was never born (live
                // 2026-10-22: door_dets=0 for the whole run). The ricoh slice's LiDAR-reprojected depth carries its
                // variance (depth_var) and the fit already adds it to R, so it moves the belief exactly as much as
                // its information warrants; below, the same ratio weights its BIRTH evidence. What still excludes
                // a slice is having no 3-D support at all (bearing only, has_depth == 0): there is nothing to place.
            auto& ctr = counters_[sl.source != 0 ? 1 : 0];
            ++ctr.slices;
            if (sl.label != "door") continue;
            ++ctr.door;
            if (sl.support_end <= sl.support_begin) { ++ctr.no_support; continue; }
            if (not sl.has_depth) { ++ctr.bearing_only; continue; }

            // (No size test on the raw MASK height for BIRTH - neither a weight nor a gate: spec 3.2 scores size only on the FITTED width/height
            //  with their posterior sds, in the place prior. A short fragment or a counter is a candidate whose size term is large and
            //  negative; it is not born because its L stays below 0. 2026-12-12: the mask's IMAGE extent does weigh its ASSOCIATION to an
            //  existing place — existence_update.h mask_extent_match, against the extent that place predicts in this camera.)
            rc::DetectionView dv;
            dv.xy = Eigen::Vector2f(sl.centroid.x(), sl.centroid.y());
            dv.slice_index = i;
            // ★NO BOOLEAN, NO CUTOFF: a ricoh slice births through the SAME evidence as a ZED one, scaled by how
            // much of the fit's measurement noise it adds. The fit's R for a slice at this range is
            // R0 = sigma_base^2 + (lateral range noise x range)^2 (door_fit.cpp); a ricoh slice adds its depth_var, so
            // it is worth R0 / (R0 + depth_var) of a ZED observation — 1 for ZED (depth_var 0), small for a noisy
            // LiDAR-filled range. Its confidence and range already weigh in via birth::evidence below.
            // A ricoh slice's range is LiDAR reprojected onto the mask: it is scored against the room wall the
            // bearing meets (a door lies in a wall), fused with it, and its frames are pooled per viewpoint
            // (ricoh_door_birth.h). A ZED slice is untouched (weight 1, its own position).
            float ricoh_w = 1.0f;
            dv.sensor = sl.source;
            if (sl.source != 0)
            {
                if (not cam_xy_.has_value()) { ++ctr.no_cam; continue; }   // no camera pose ⇒ no ray ⇒ no placement
                const auto rr = ricoh_range(world_->room_polygon(), cam_xy_.value(), dv.xy, sl.depth_var,
                                            cfg.ai2_sigma_base_m, cfg.ai2_range_noise_lat_per_m,
                                            cfg.tracker_detection_noise_m * cfg.tracker_detection_noise_m,
                                            cfg.ricoh_plane_std_m * cfg.ricoh_plane_std_m, true,
                                            cfg.ricoh_birth_p_open, cfg.door_prior_w_m);   // Task D2: marginalised over a shut / open leaf
                dv.xy = rr.xy;
                dv.xy_var = rr.var;                                  // its OWN measurement covariance (gate + candidates)
                ricoh_w = rr.weight;
                if (rr.weight <= 0.0f) ++ctr.no_wall;
                ctr.w_wall += rr.weight;
                ctr.agree_shut += rr.agree_shut; ctr.agree_open += rr.agree_open;
            }
            else if (cam_xy_.has_value() and not fit_.room_is_proto())
                if (const auto q = sightline_exit(*cam_xy_, dv.xy, world_->room_polygon()); q.has_value())
                    dv.xy = *q;   // seen THROUGH the doorway: the door is where the sightline leaves the room (see sightline_exit)
            dv.birthable = true;
            // birth_evidence: set by prepare_candidates below from the door model's verdict on this detection's place (Task 8).
            // `ev` below (diagnostic counters only) is the old observation weight: confidence x range x admissible x ricoh weight.
            dv.birth_evidence = rc::birth::evidence({sl.confidence, sl.range}, birth_detect,
                                                    birth_new_obs, frame_admissible(sl, ego_, cfg)) * ricoh_w;

            // ★MUTUAL EXCLUSION — no two objects occupy the same space (SHARED, common/exclusion).
            // A continuous support multiplied into the birth evidence exactly like the others above, so a
            // candidate condensing onto ANOTHER CONCEPT's object never accrues enough to mature: it is not
            // vetoed, it is unsupported. Every agent already refused to fit two of its OWN instances to one
            // object; none ever asked what a different concept had claimed, which is how a refrigerator was
            // created on top of door_3 (16 cm apart, same width, same yaw) and then could not die.
            float unclaimed_w = 1.0f;
            if (not claims_.empty())
            {
                const rc::exclusion::Claim* who = nullptr;
                // A door leaf runs floor to lintel: band [0, prior height]. It is the tallest thing any of
                // these concepts publishes, so in practice it overlaps everything its footprint touches —
                // which is the honest answer, and the reason door_3 correctly claimed the phantom fridge.
                const float unclaimed = rc::exclusion::p_unclaimed(
                    {dv.xy.x(), dv.xy.y(), cfg.door_prior_w_m, 0.10f /*leaf thickness*/, 0.0f}, claims_, &who,
                    0.0f, cfg.door_prior_h_m);
                dv.birth_evidence *= unclaimed;
                unclaimed_w = unclaimed;
                if (unclaimed < 0.99f)
                    diag("stdout", std::format("[door] detection CLAIMED by '{}' ({:.0f}%): its hit weight x{:.2f}\n",
                                               who ? who->node : "?", 100.0f * (1.0f - unclaimed), unclaimed), out);
            }
            ++ctr.pushed;
            if (dv.birth_evidence > 0.0f) ++ctr.pos_ev;
            ctr.ev += dv.birth_evidence; ctr.ev_max = std::max<double>(ctr.ev_max, dv.birth_evidence);
            if (sl.source == 0) ctr.w_wall += 1.0;
            ctr.w_pool += ricoh_w;
            // Task 8: the detection's reliability as the door model's hit weight — confidence x the ricoh's wall/variance weight x
            // P(unclaimed by another concept's object) (fix round 1: the cross-concept exclusion reaches births again). A frame the
            // fit would refuse (frame_admissible) is not a trial for the place it lands on (FrameDetection::admissible).
            det_w_.push_back(confidence_reliability(sl.confidence, detectors_.confidence) * ricoh_w * unclaimed_w);   // P(genuine | score), not the raw score: a borderline mask is worth almost nothing (detector_llr.h)
            det_adm_.push_back(frame_admissible(sl, ego_, cfg));
            {   // the mask's image extent (mask_extent_match): ZED pixels only — a 360 slice's pixels are not in a projection the core models
                constexpr float nan = std::numeric_limits<float>::quiet_NaN();
                std::array<float, 3> ext{nan, nan, nan};
                const std::size_t pb = std::min<std::size_t>(sl.pixel_begin, pkt.mask_pixels.size());
                const std::size_t pe = std::min<std::size_t>(sl.pixel_end, pkt.mask_pixels.size());
                if (sl.source == 0 and pe > pb)
                {
                    float r0 = std::numeric_limits<float>::infinity(), r1 = -r0;
                    double cs = 0.0;
                    for (std::size_t k = pb; k < pe; ++k)
                    { r0 = std::min(r0, pkt.mask_pixels[k].y()); r1 = std::max(r1, pkt.mask_pixels[k].y()); cs += pkt.mask_pixels[k].x(); }
                    ext = {r0, r1, static_cast<float>(cs / static_cast<double>(pe - pb))};
                }
                det_rows_.push_back(ext);
            }
            dets_.push_back(dv);
        }
    // The remembered-door look reads this frame's detections as "seen there" (door_look.h, step_remembered_looks).
    info_.new_frame = birth_new_obs;
    info_.dets_xy.clear();
    for (const auto& d : dets_) info_.dets_xy.push_back(d.xy);

    // DIAGNOSTIC (merged-vs-single mask): one CSV row per "door" slice per cycle — count, size, centroid,
    // range. If a cluttered scene collapses to ONE big slice (npts ≫ a clean single door) the extra doors
    // never get born because no separate detection ever arrives — the failure is upstream, not in birth. The
    // adapter writes the rows to etc/door_dets_log.csv (header: cycle,n_door_slices,slice_idx,npts,conf,cx,cy,range,
    // trunc_frac,motion_var,mask_h,mask_z0,mask_z1,mask_row0,mask_row1 — the last two the ZED mask's top and bottom IMAGE row, nan for a 360
    // slice: the segmentation's extent error can only be measured from them, 2026-12-12). Formatted through the classic locale, as the old ofstream
    // (global C++ locale "C") did.
    {
        ++dets_csv_rows_;
        std::ostringstream row;
        row.imbue(std::locale::classic());
        if (dets_.empty())
            row << dets_csv_rows_ << ",0,-1,0,0,0,0,0,0,0,0,0,0,nan,nan\n";
        for (std::size_t di = 0; di < dets_.size(); ++di)
        {
            const auto& d = dets_[di];
            constexpr float nanf = std::numeric_limits<float>::quiet_NaN();
            const float r0 = di < det_rows_.size() ? det_rows_[di][0] : nanf, r1 = di < det_rows_.size() ? det_rows_[di][1] : nanf;
            const auto& sl = pkt.slices[d.slice_index];
            const std::size_t n = (sl.support_end > sl.support_begin) ? (sl.support_end - sl.support_begin) : 0;
            row << dets_csv_rows_ << ',' << dets_.size() << ',' << d.slice_index << ',' << n << ',' << sl.confidence
                << ',' << sl.centroid.x() << ',' << sl.centroid.y() << ',' << sl.range << ','
                << sl.trunc_frac << ',' << sl.motion_var << ','
                << (sl.bbox_max.z() - sl.bbox_min.z()) << ','
                << sl.bbox_min.z() << ',' << sl.bbox_max.z() << ',' << r0 << ',' << r1 << '\n';
        }
        diag("door_dets_log.csv", row.str(), out);
    }

    // ★Task 8: every detection's place is judged by the door model before the tracker sees it (birth_evidence = verdict).
    compute_mask_causes(in);   // one-model: every detection's four causes, before anything is gated by them
    prepare_candidates(in, tracks, out);
    res_ = tracker_.update(tracks, dets_);
    const int n_assigned = static_cast<int>(std::count_if(res_.assignment.begin(), res_.assignment.end(),
                                                          [](int a){ return a >= 0; }));

    // Evidence-pipeline counters (section 1 of the dashboard). Same fields every concept agent fills.
    info_.mask_frame_id  = pkt.valid ? pkt.frame_id : -1;
    info_.total_slices   = pkt.valid ? static_cast<int>(pkt.slices.size()) : 0;
    info_.class_dets     = static_cast<int>(dets_.size());
    info_.assigned       = n_assigned;
    info_.tracker_births = static_cast<int>(res_.births.size());
    info_.tracker_deaths = static_cast<int>(res_.deaths.size());
    if (dbg_cycles_ % 30 == 0)
        for (int k = 0; k < 2; ++k)
        {
            const auto& c = counters_[k];
            diag("stdout", std::format("[birth-src {}] slices={} door={} no_support={} bearing_only={} no_cam={} wall_w0={} pushed={} ev>0={} "
                                       "sum(wall_w)={:.2f} sum(w_after_pool)={:.2f} sum(ev)={:.3f} max(ev)={:.3f} "
                                       "sum(agree_shut)={:.2f} sum(agree_open)={:.2f}\n",
                                       k == 0 ? "ZED" : "RICOH", c.slices, c.door, c.no_support, c.bearing_only, c.no_cam, c.no_wall,
                                       c.pushed, c.pos_ev, c.w_wall, c.w_pool, c.ev, c.ev_max, c.agree_shut, c.agree_open), out);
        }
    if (++dbg_cycles_ % 30 == 0 or not res_.births.empty() or not res_.deaths.empty())
        diag("stdout", std::format("[tracker] instances={} door_dets={} assigned={} unassigned={} births={} deaths={}\n",
                                   tracks.size(), dets_.size(), n_assigned,
                                   static_cast<int>(dets_.size()) - n_assigned, res_.births.size(), res_.deaths.size()),
             out);

    // ASSOCIATE: route each detection's mask slice to its instance (read in observe()).
    {
        // §3.1 (Fable, PERCEPTION_ASSOCIATION_PLAN.md): associate by MODEL EVIDENCE, not centroid. The
        // teleport was: a merged mask's centroid lands MIDWAY between two doors → falls in the wrong
        // track's Mahalanobis gate → greedy flip. Instead score each (initialised instance × door slice)
        // by the instance's belief NLL on the slice's POINTS — a merged mask fits NO single-door model, and
        // each instance keeps the slice that best matches ITS geometry. Greedy lowest-nll, 1-to-1, no gate.
        // ★The evidence is `association_nll` = the mixture NLL, NOT `mean_energy`: mean_energy weights the SDF
        // by responsibility, so a FAR slice (all points → clutter) scored ~0 = a PERFECT match → a distant
        // instance mis-claimed the 3rd door's slice and SUPPRESSED its birth (door "never seen"). The
        // mixture NLL counts the clutter cost, so a far/clutter'd slice scores HIGH → unclaimed → it births.
        struct EvPair { float e; std::uint64_t id; int slice; };
        std::vector<EvPair> pairs;
        const float R = cfg.ai2_sigma_base_m * cfg.ai2_sigma_base_m;
        const float rn2 = cfg.tracker_detection_noise_m * cfg.tracker_detection_noise_m;
        const bool one_model = cfg.exist_one_model;
        const std::vector<TrackedDoor> no_doors;   // one-model: no greedy pairing, no gate — the responsibilities below assign
        for (const auto& inst : one_model ? no_doors : doors)
        {
            if (not inst.ai2_initialized or inst.belief == nullptr) continue;
            const Eigen::Vector2f bc = inst.belief->center_xy();   // room-frame panel centre
            const auto& BS = inst.belief->covariance();
            // Σ(0,0)=σ_s² is the along-wall position variance; use it isotropically for the position gate.
            const float pos_var = BS(0, 0);
            for (const auto& d : dets_)
            {
                // ★PER-SOURCE measurement covariance: S = P + chain + R_source. A ZED slice keeps the classic detection
                // noise; a ricoh one carries its own (bearing lever + fused range variance, ricoh_door_birth.h).
                const float rn_d = d.xy_var >= 0.0f ? d.xy_var : rn2;
                const float sxx = pos_var + inst.chain_cov_xx + rn_d;   // innovation cov diag S = P + R²I
                const float syy = pos_var + inst.chain_cov_yy + rn_d;
                // POSITION GATE (mirrors the tracker's S=P+R²I Mahalanobis): an instance may claim a slice
                // ONLY if the slice centroid is within its gate. Without it the evidence greedy assigns EVERY
                // instance some slice, so an instance whose own door is occluded this frame claims a FAR
                // door's slice (high nll, but the least-bad available) → suppresses THAT door's birth AND
                // teleports the instance (the "3rd door never seen" + wrong-pose bug). Gate by position,
                // rank by shape-evidence = the correct combination.
                const float ex = d.xy.x() - bc.x(), ey = d.xy.y() - bc.y();
                const float m2 = ex * ex / std::max(1e-9f, sxx) + ey * ey / std::max(1e-9f, syy);
                if (m2 > cfg.tracker_gate_mahalanobis) continue;   // outside the gate → not claimable
                const auto pts_span = masks_.support(pkt.slices[d.slice_index]);
                if (pts_span.empty()) continue;
                const std::vector<Eigen::Vector3f> pts(pts_span.begin(), pts_span.end());
                // the evidence pass's R is the same per-source story: the fit's R plus the slice's own depth variance
                pairs.push_back({inst.belief->association_nll(pts, R + std::max(0.0f, pkt.slices[d.slice_index].depth_var)),
                                 inst.id, d.slice_index});
            }
        }
        std::sort(pairs.begin(), pairs.end(), [](const EvPair& a, const EvPair& b) { return a.e < b.e; });
        std::unordered_set<std::uint64_t> used_inst; std::unordered_set<int> used_slice;
        for (const auto& p : pairs)
        {
            if (used_inst.count(p.id) or used_slice.count(p.slice)) continue;
            world_->set_assigned_mask(p.id, p.slice);
            used_inst.insert(p.id); used_slice.insert(p.slice);
        }
        // ONE-MODEL (spec §3.2): every initialised door takes the mask it is most responsible for — and not only one door per mask: a mask two
        // doors share goes to both, each weighted by its responsibility (the fit's support sample, DoorFitState::mask_rho). It takes it when
        // its cause is at least as good an explanation as "a new door" and as "clutter" (a comparison of the mask's causes, not a radius).
        if (one_model and info_.new_frame)
            for (const auto& inst : doors)
            {
                if (not inst.ai2_initialized or inst.belief == nullptr) continue;
                int best = -1; double best_rho = 0.0;
                for (std::size_t d = 0; d < dets_.size() and d < mask_causes_.size(); ++d)
                {
                    const auto& mc = mask_causes_[d];
                    const double r = mc.hit_door(inst.id);
                    if (r > best_rho and r >= mc.hit_new()) { best_rho = r; best = dets_[d].slice_index; }
                }
                if (best >= 0)
                {
                    world_->set_assigned_mask(inst.id, best);
                    world_->set_mask_responsibility(inst.id, static_cast<float>(best_rho));
                    used_inst.insert(inst.id); used_slice.insert(best);
                }
            }

        // Pass 2 — INITIALISATION: a freshly-born instance has no belief yet (Pass 1 skips it), so it has no
        // way to earn its first mask. Assign it the nearest UNUSED slice within the metric fallback gate of
        // its BIRTH position, so it initialises AT the door it was born from — NOT the nearest door (that
        // was the teleport: a far-born instance grabbed a near door's mask when its own was occluded, then
        // merged, so the far door never persisted). If no slice sits at its birth spot this frame it stays
        // unassigned (frozen) — no teleport.
        const float fb2 = cfg.tracker_gate_fallback_m * cfg.tracker_gate_fallback_m;
        for (const auto& inst : doors)
        {
            if (inst.ai2_initialized or used_inst.count(inst.id)) continue;
            const auto& ms = inst.state;
            // Nearest by variance-scaled distance: when a ZED and a ricoh slice both sit on the newborn's door, the
            // lower-variance (ZED) slice wins it; a ricoh slice is admissible inside the metric gate OR its own 3σ.
            int best = -1; float best_cost = std::numeric_limits<float>::max();
            for (const auto& d : dets_)
            {
                if (used_slice.count(d.slice_index)) continue;
                const float ex = d.xy.x() - ms.cx, ey = d.xy.y() - ms.cy, r2 = ex * ex + ey * ey;
                const float v = d.xy_var >= 0.0f ? d.xy_var : cfg.tracker_detection_noise_m * cfg.tracker_detection_noise_m;
                // one-model: no gate; the newborn takes the mask only when its own place explains it better than a new door elsewhere would
                // (exp(-m²/2) against the mask's new-door responsibility) — a comparison, the gate's job without its radius
                if (one_model)
                {
                    const std::size_t di = static_cast<std::size_t>(&d - dets_.data());
                    if (di >= mask_causes_.size() or mask_causes_[di].causes.empty()
                        or std::exp(-0.5 * r2 / std::max(v, 1e-9f)) < mask_causes_[di].hit_new()) continue;   // ruling G: the renormalised hit weight, as at every other site
                }
                else if (r2 >= fb2 and r2 > cfg.tracker_gate_mahalanobis * v) continue;
                if (const float cost = r2 / std::max(v, 1e-9f); cost < best_cost) { best_cost = cost; best = d.slice_index; }
            }
            if (best >= 0) { world_->set_assigned_mask(inst.id, best); used_slice.insert(best); used_inst.insert(inst.id); }
        }
    }
    // ★(The peripheral ricoh-360 confirmation block that followed here in run_instance_tracker was DEAD CODE: it set
    // expected_visible on the LOCAL `tracks` vector after its last use by tracker_.update, so nothing ever read it.
    // Dropped with the move; no decision depended on it.)
}

// BIRTH: spawn an instance from each promoted (persistently-unexplained) detection, seeding the
// fitter with the detection XY so the model starts AT the door (not the 0,0 RT-read default).
void DoorCore::births(const DoorCycleInput& in, DoorCycleOutput& out)
{
    const auto& cfg = cfg_.door;
    const auto& pkt = masks_.packet();
    for (const int d : res_.births)
    {
        const int slice = dets_[d].slice_index;
        // §3.1: under AI2 the assignment is by belief evidence, not the tracker's centroid — so a slice an
        // existing instance already claimed by mean_energy must NOT also spawn a phantom (the tracker's
        // centroid birth and the evidence assignment can disagree). Full birth-validity (P(v=clean) — don't
        // birth from a merged/contaminated mask at all) is §2, still to come.
        // seed at the detection's position (a ricoh slice: wall-fused; a ZED slice: its centroid, unchanged)
        // one-model: a side-on leaf bears its door in the FRAME WALL (spec §3.6): the newborn is placed at the winning hypothesis' aperture, not at the mask
        // ★A LEAF-BORN CANDIDATE IS BORN AS ITSELF (final review 12): its own theta (the frame-wall aperture and leaf pose of the hypothesis that bore it) seeds the door, not
        //  this birth frame's mode: the frame may read face-on (the aperture mode wins the mask) and the door would then be seeded at the mask and fit from the leaf plane.
        const int cand_idx = static_cast<std::size_t>(d) < det_candidate_.size() ? det_candidate_[static_cast<std::size_t>(d)] : -1;
        const Candidate* leaf_cand = cfg.exist_one_model and cand_idx >= 0 and static_cast<std::size_t>(cand_idx) < candidates_.size()
                                     and candidates_[static_cast<std::size_t>(cand_idx)].leaf_born ? &candidates_[static_cast<std::size_t>(cand_idx)] : nullptr;
        const Vec2f birth_xy = leaf_cand != nullptr ? Vec2f(leaf_cand->theta.aperture.centre_xy())
                             : cfg.exist_one_model ? place_xy(static_cast<std::size_t>(d)) : dets_[d].xy;
        const Eigen::Vector3f c(birth_xy.x(), birth_xy.y(), pkt.slices[slice].centroid.z());
        // ★Re-read every birth: an earlier birth this cycle is already an instance (a newborn's swept arc can explain
        // the next detection), and the existence update may have retired doors since the association.
        const std::vector<TrackedDoor> doors = world_->doors();

        // (No outside-the-room test here any more: the place prior scores an off-wall candidate — spec §3.2 — so a candidate
        //  outside the walls is simply never L > 0; the test only produced thousands of log-only SUPPRESS rows.)

        // ★AN OPEN LEAF EXPLAINS ITS OWN DETECTION. Once phi is estimated (M1) the model knows where the
        // panel physically is — swung out of the doorway, often near-perpendicular to the robot — and a
        // `door` mask landing there is the SAME door, seen in its new pose. Without this the leaf reads
        // as an unexplained detection half a width from the aperture, and a second door is born from the
        // first one obeying an order this agent itself gave. The aperture is tested too: a mask in the
        // now-empty doorway (the frame, validated by the RGB branch) is likewise already accounted for.
        //
        // ★THIS IS EXPLAINING-AWAY, NOT A VETO. It suppresses a BIRTH only where the existing belief
        // already predicts an object; it never suppresses evidence reaching an instance, and it cannot
        // hide a genuinely new door that is anywhere else. A phi estimate that is wrong stops explaining
        // and the birth goes ahead — which is the right failure, and is visible in the log line.
        // one-model: the swept-arc / aperture veto (S1) and the claimed-slice veto (S2) are gone — a mask a door's leaf or aperture
        // explains gives the candidate no hit (its responsibility is the door's), so the candidate is never born from it.
        if (not cfg_.door.exist_one_model)
        {
            const Eigen::Vector2f cxy(c.x(), c.y());
            std::uint64_t explainer = 0;
            const char* by = "";
            for (const auto& inst : doors)
            {
                if (inst.is_bearing_hypothesis) continue;
                // ★TEST THE SWEPT REGION, NOT THE CURRENT POSE. Testing only the leaf quad at the
                // CURRENT phi has a chicken-and-egg failure that was observed live: both doors are born
                // in the same cycle, so when the leaf detection arrives the first instance has not yet
                // estimated phi, its quad is still in the doorway, and the second door is created
                // anyway — after which the APERTURE instance is the one that dies and the spurious leaf
                // instance survives. Backwards.
                //
                // A hinged leaf of width w sweeps a disc of radius w about its hinge. Any `door` mask
                // inside that disc is a POSSIBLE POSE OF THIS DOOR at some angle — that is kinematics,
                // known from the model, independent of the current estimate and available from the
                // first cycle. Two distinct doors sharing a hinge within one leaf-width is not a real
                // configuration, so the cost of the wider test is negligible against what it prevents.
                // ★HINGE-AGNOSTIC, because M0 does not know the hinge. door_geometry.h pins HingeSide
                // to Near and leaves the real choice to M2, so a disc centred on the ASSUMED hinge is
                // centred on the wrong end of the door whenever that pin is wrong — and misses by up to
                // a full leaf width. Measured 2026-09-09: the spurious instance sat 1.306 m from the
                // aperture centre while the from-the-hinge radius was 0.865 m, so it was never tested.
                //
                // The leaf hinges on ONE of the two vertical edges, each half_w from the aperture
                // centre, and reaches w from its hinge. So the union of everything it can occupy under
                // either choice is a disc about the APERTURE CENTRE of radius half_w + w — exact, not a
                // margin, and it is what the model genuinely knows while the hinge is unresolved.
                const rc::door::LeafPose& L = inst.leaf_pose;
                const float leaf_w  = 2.0f * L.half_w;
                const float swept_r = L.half_w + leaf_w + L.half_t;
                if ((cxy - inst.aperture.centre_xy()).norm() <= swept_r)
                { explainer = inst.id; by = "leaf swept arc (hinge unresolved)"; break; }
                if (point_in_quad(rc::door::footprint(inst.aperture), cxy)) { explainer = inst.id; by = "aperture"; break; }
            }
            if (explainer != 0)
            {
                const TrackedDoor* it = find_door(doors, explainer);
                const float phi_deg = (it != nullptr) ? it->phi_est * 180.0f / std::numbers::pi_v<float> : 0.0f;
                diag("stdout", std::format("door_concept: [tracker] BIRTH SUPPRESSED slice={} at ({:.2f},{:.2f}) — "
                                           "explained by {}'s {} (phi {:.0f} deg)\n",
                                           slice, c.x(), c.y(), it != nullptr ? it->name : std::string{"?"},
                                           by, phi_deg), out);
                record(K::Suppress, explainer, c.x(), c.y(), std::format("{} phi {:.0f}deg", by, phi_deg),
                     it != nullptr ? it->name : std::string{}, out);
                continue;
            }
        }

        if (not cfg_.door.exist_one_model)
        {
            std::uint64_t claimer = 0;
            for (const auto& inst : doors)
                if (inst.assigned_mask_idx == slice) { claimer = inst.id; break; }
            if (claimer != 0)
            {
                // DIAGNOSTIC (missing-door): a persistently-detected cluster that never instantiates is
                // usually a birth SUPPRESSED here — a distant instance's belief mis-claimed this slice by
                // mean_energy, stealing it from birth (and likely teleporting toward it). Surface which
                // instance claimed it and how far it sits, so the failure is visible, not silent.
                float dist = -1.0f;
                const TrackedDoor* it = find_door(doors, claimer);
                if (it != nullptr)
                    dist = std::hypot(it->state.cx - c.x(), it->state.cy - c.y());
                diag("stdout", std::format("door_concept: [tracker] BIRTH SUPPRESSED slice={} at ({:.2f},{:.2f}) — claimed by "
                                           "id={} ({:.2f} m away)\n", slice, c.x(), c.y(), claimer, dist), out);
                record(K::Suppress, claimer, c.x(), c.y(), std::format("claimer {:.2f}m", dist),
                     it != nullptr ? it->name : std::string{}, out);
                continue;
            }
        }
        // A door we have met before keeps its NAME: the persistent identity table returns the name only (geometry and
        // existence are re-earned from evidence, or carried by the place row the candidate was seeded from — Task 9).
        // This is what stops door_1/door_2 from trading doors on restart.
        std::string preferred_name;
        if (const auto idn = world_->match_identity(Eigen::Vector2f(c.x(), c.y())); idn.has_value())
        {
            preferred_name = idn->name;
            diag("stdout", std::format("door_concept: [tracker] IDENTITY '{}' at ({:.2f},{:.2f}) — {:.2f} m from the aperture "
                                       "remembered in etc/door_identities.csv; same door, name restored (belief re-earned)\n",
                                       idn->name, c.x(), c.y(), (idn->xy - Eigen::Vector2f(c.x(), c.y())).norm()), out);
        }
        BirthRequest req;
        req.centroid = c;
        req.room_id = world_->room_id();
        req.preferred_name = preferred_name;
        req.slice = slice;
        const auto new_id = world_->create_door(req);
        if (new_id != 0)
        {
            // Room-frame XY the newborn's model was MEANT to cold-start at (consumed once by init_instance): the room→door
            // RT written at birth is not reliably composable the same cycle (was fitter_->note_birth inside create_door).
            // ⚠DEAD IN PRACTICE, KEPT (behaviour-preserving slice; found while replaying the fit, task-4b-report.md): live,
            // the node insert inside create_door fires modify_node_slot SYNCHRONOUSLY (same thread ⇒ a direct call), so
            // ensure_instance has already built the instance — before the RT edge and before this seed — with its
            // pre-belief box at (0, 0). This seed is never consumed; the birth cycle's first estimate_phi selects its
            // rays around (0, 0) (tourR1 door_1: 14686 rays against 114 around the seed). Parked for the defect phase.
            fit_.note_birth(new_id, Eigen::Vector2f(c.x(), c.y()));
            out.creates.push_back({++create_seq_, CreateKind::DoorFromDetection, req.room_id, {}, preferred_name,
                                   Mat4d::Identity(), cfg.door_prior_w_m, cfg.door_thickness_m, cfg.door_prior_h_m,
                                   std::nullopt, std::nullopt, 0, std::format("slice {}", slice)});
            out.creates.back().pose.block<3, 1>(0, 3) = c.cast<double>();
            // Materialise the DoorInstance NOW, at birth — do not wait for the freshly inserted DSR node
            // to surface in get_nodes_by_type (it is not reliably visible the same cycle). Birth was
            // decoupled across three async steps (create node → ensure_instance when the node appears →
            // belief init when a mask associates), so a born instance was never registered as a track:
            // the tracker kept seeing its detection unexplained and RE-BIRTHED it every cycle (the
            // 403-birth / 401-merge churn, duplicates collapsing at 0,0). Creating the instance here
            // registers it as a track immediately and hands it its birth slice so observe()/run_inference
            // initialise the belief AT the detection centroid this cycle — birth, track, and init are now atomic.
            const auto name = world_->adopt_birth(new_id, slice, c);
            if (leaf_cand != nullptr)
            {
                for (auto& [sid, st] : world_->fit_states())
                    if (sid == new_id) st->birth_aperture = std::pair{leaf_cand->theta.aperture, leaf_cand->theta.leaf};
            }
            else if (cfg.exist_one_model and static_cast<std::size_t>(d) < mask_leaf_.size() and mask_leaf_[static_cast<std::size_t>(d)].has_value())
                for (auto& [sid, st] : world_->fit_states())
                    if (sid == new_id) st->birth_aperture = std::pair{mask_leaf_[static_cast<std::size_t>(d)]->aperture, mask_leaf_[static_cast<std::size_t>(d)]->leaf};
            out.creates.back().name = name.value_or(std::string{});
            // ★Task 8: THE BELIEF IS BORN WITH THE DOOR. The candidate's place belief (prior, carried memory, views) becomes the
            //  newborn's; a candidate seeded from a REMOVED row is a deleted door found again — C_delete's sample (spec §8.2).
            door_seq_[new_id] = next_door_seq_++;
            observed_frame_[new_id] = masks_.packet().frame_id;   // its candidate already put this frame into the belief
            if (const int ci = det_candidate_.size() > static_cast<std::size_t>(d) ? det_candidate_[d] : -1; ci >= 0)
            {
                Candidate& cand = candidates_[static_cast<std::size_t>(ci)];
                for (auto& [sid, st] : world_->fit_states())
                    if (sid == new_id) { st->belief = cand.belief; st->place_visit = visit_; }
                // one-model: the candidate IS the door now; its last p moves to the door's id, or the door would count its own
                // former candidate as "another door on this wall" for one cycle (wall_base_rate)
                if (cfg_.door.exist_one_model)
                {
                    last_p_cand_.erase(cand.key);
                    last_p_door_[new_id] = cand.belief.p();
                    door_origin_[new_id] = cand.key;   // the question the candidate was keeps its identity as the door (hypothesis look, final review 8)
                }
                // THE REVISIT SAMPLE of the place this candidate was seeded from, once per place per visit, taken now that the candidate
                // is BORN (a single unconfirmed detection is no sample): a place remembered as a door that is a door again = unchanged
                // (found); a place remembered as "no door here" that is a door now = changed.
                if (not cand.seeded_name.empty())
                {
                    if (PlaceRow* row = places_.find(room_name_, cand.seeded_name); row != nullptr)
                        places_.sample_revisit(*row, visit_, not row->removed_wall_ms.has_value(), in.t_wall_ms);
                    for (auto& [sid, st] : world_->fit_states())
                        if (sid == new_id) st->place_row_name = cand.seeded_name;
                }
                // C_delete's sample ("a deleted door found again") is LOGGED, not learned: the costs are fixed within a session
                // (etc/door_costs.csv, written offline by tools/door_costs_from_logs.py from etc/door_cost_events.csv).
                if (cand.seeded_from_removed_ms.has_value())
                    diag("door_cost_events.csv", std::format("rebirth,{},{},{},{},{},{},{}\n", in.t_wall_ms, room_name_, cand.seeded_name,
                                                             cand.xy.x(), cand.xy.y(),
                                                             static_cast<double>(in.t_wall_ms - *cand.seeded_from_removed_ms) * 1e-3,
                                                             name.value_or(std::string{})), out);
                // the candidate is the door now: retire it (its index is stale for the rest of this cycle, so only mark it)
                cand.key = 0;
            }
            record(K::Birth, new_id, c.x(), c.y(), {}, name.value_or(std::string{}), out);
        }
    }
    std::erase_if(candidates_, [](const Candidate& c) { return c.key == 0; });   // the born ones (Task 8)
}

bool point_in_polygon(const std::vector<Vec2f>& poly, const Vec2f& q, float margin_m)
{
    const std::size_t n = poly.size();
    if (n < 3)
        return true;                       // no trusted polygon → unknown room → impose no prior

    // Ray-cast parity test (even-odd rule) for strict interior.
    bool inside = false;
    for (std::size_t i = 0, j = n - 1; i < n; j = i++)
    {
        const Eigen::Vector2f& a = poly[i];
        const Eigen::Vector2f& b = poly[j];
        if (((a.y() > q.y()) != (b.y() > q.y())) and
            (q.x() < (b.x() - a.x()) * (q.y() - a.y()) / (b.y() - a.y() + 1e-12f) + a.x()))
            inside = not inside;
    }
    if (inside)
        return true;
    if (margin_m <= 0.0f)
        return false;

    // Outside the polygon: accept only if within margin_m of the boundary (wall-hugging door, centroid noise).
    float best2 = std::numeric_limits<float>::max();
    for (std::size_t i = 0; i < n; ++i)
    {
        const Eigen::Vector2f& a = poly[i];
        const Eigen::Vector2f ab = poly[(i + 1) % n] - a;
        const float len2 = ab.squaredNorm();
        const float t = (len2 > 1e-8f) ? std::clamp((q - a).dot(ab) / len2, 0.0f, 1.0f) : 0.0f;   // clamp: the parameter of the closest point ON a segment (geometry), not a threshold
        best2 = std::min(best2, (q - (a + t * ab)).squaredNorm());
    }
    return best2 <= margin_m * margin_m;
}

}  // namespace rc::door::core
