/*
 *    Copyright (C) 2026 by RoboLab at the University of Extremadura
 *    This file is part of RoboComp — see room_scene_graph.h.
 */

#include <chrono>
#include "../../common/status_stream/status_sink.h"   // rc::status::print/println/cprintf (routed)
#include <thread>
#include <cstdlib>
#include <algorithm>
#include <ranges>
#include "entry_reloc.h"
#include "room_scene_graph.h"
#include <numeric>
#include "status_reporter.h"
#include "wall_support.h"                                    // rc::walls::wall_real_prob (obj_exist_prob of walls)
#include "wall_sync.h"                                       // rc::walls::plan_wall_sync (rule 1)
#include "door_crossing.h"                                   // rc::crossing (proto-room evidence)
#include "proto_mouth.h"                                      // rc::crossing::write_mouth (the proto birth)
#include "../../common/room_transition/door_face.h"           // rc::door_face: the doorway as the attaching point
#include "../../common/room_transition/exit_fact.h"           // rc::exit_fact: the crossing chain (links 1-2)
#include "../../common/room_resolve/room_resolve.h"          // rc::room::current_room / is_proto

#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <locale>          // std::locale::classic — CSV must not acquire a comma separator
#include <print>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <vector>

#include <QString>
#include <QDateTime>
#include <QtCore/qdebug.h>
#include "../../common/graph_provenance/creation_stamp.h"   // rc::provenance::stamp_creation
#include "../../common/rt_write/rt_write.h"   // rc::rt::discard — the shared, commented discard of a timed RT write's result
#include "../../common/affordance_protocol/affordance_protocol.h"   // write_contract, Contract::orient

namespace rc
{

namespace
{
// The intentions THIS agent produces (one node each). Every other node hung from a room by has_intention
// belongs to another producer and is never deleted here (trace S2).
constexpr std::array<const char*, 2> kOwnIntentions{"afford_room", "afford_calib"};

// A furniture concept node now lives as a generic type()=="object" node whose class is carried in the
// object_subtype string attribute; its NAME prefix (table_*, chair_*, …) is unchanged. Match either, so a
// producer that publishes only the name (or only the subtype) is still recognised as that class.
bool node_is_object_class(DSR::DSRGraph& G, const DSR::Node& n, std::string_view cls)
{
    if (std::string_view(n.name()).starts_with(cls))
        return true;
    if (const auto s = G.get_attrib_by_name<object_subtype_att>(n); s.has_value())
        return s.value() == cls;
    return false;
}

// ── Floor display mesh ────────────────────────────────────────────────────────────────────────
// The floor's shape IS the room layout, so unlike the wall panel it cannot be a fixed asset: it is
// generated from the live polygon and rewritten whenever that polygon is authored. Everything else
// about it follows the shared contract — a unit-box OBJ (x,y in [-0.5,0.5]) that a consumer rescales
// by width_m/depth_m.

// Ear clipping, because nominal_room_polygon() may return an arbitrary CONFIGURED polygon
// (room_concept.h: init_polygon_vertices_), not only the default rectangle — a centroid fan would
// emit triangles outside a non-convex room.
std::vector<std::array<int, 3>> triangulate_polygon(std::vector<Eigen::Vector2f> p)
{
    std::vector<std::array<int, 3>> tris;
    const int n = static_cast<int>(p.size());
    if (n < 3)
        return tris;

    std::vector<int> idx(n);
    for (int i = 0; i < n; ++i) idx[i] = i;

    // Work counter-clockwise so the "convex vertex" test has a fixed sense.
    float area2 = 0.f;
    for (int i = 0; i < n; ++i)
    {
        const auto& a = p[i]; const auto& b = p[(i + 1) % n];
        area2 += a.x() * b.y() - b.x() * a.y();
    }
    if (area2 < 0.f)
        std::reverse(idx.begin(), idx.end());

    const auto cross = [](const Eigen::Vector2f& o, const Eigen::Vector2f& a, const Eigen::Vector2f& b)
    { return (a.x() - o.x()) * (b.y() - o.y()) - (a.y() - o.y()) * (b.x() - o.x()); };

    int guard = 0;
    while (idx.size() > 3 && guard++ < 4 * n)
    {
        bool clipped = false;
        const int m = static_cast<int>(idx.size());
        for (int i = 0; i < m; ++i)
        {
            const int ia = idx[(i + m - 1) % m], ib = idx[i], ic = idx[(i + 1) % m];
            if (cross(p[ia], p[ib], p[ic]) <= 0.f)
                continue;   // reflex vertex — not an ear
            bool contains = false;
            for (const int j : idx)
            {
                if (j == ia || j == ib || j == ic)
                    continue;
                if (cross(p[ia], p[ib], p[j]) >= 0.f && cross(p[ib], p[ic], p[j]) >= 0.f
                    && cross(p[ic], p[ia], p[j]) >= 0.f)
                { contains = true; break; }
            }
            if (contains)
                continue;
            tris.push_back({ia, ib, ic});
            idx.erase(idx.begin() + i);
            clipped = true;
            break;
        }
        if (!clipped)
            break;   // degenerate/self-intersecting input — emit what we have rather than spin
    }
    if (idx.size() == 3)
        tris.push_back({idx[0], idx[1], idx[2]});
    return tris;
}

// Writes the floor OBJ and returns its bounding-box extents (metres) for width_m/depth_m.
// `out` is relative to the agent's run dir, matching how the published path resolves for consumers.
bool write_floor_obj(const std::vector<Eigen::Vector2f>& poly, const std::filesystem::path& out,
                     float& out_w, float& out_d)
{
    if (poly.size() < 3)
        return false;
    float minx = poly[0].x(), maxx = minx, miny = poly[0].y(), maxy = miny;
    for (const auto& v : poly)
    {
        minx = std::min(minx, v.x()); maxx = std::max(maxx, v.x());
        miny = std::min(miny, v.y()); maxy = std::max(maxy, v.y());
    }
    out_w = std::max(maxx - minx, 1e-3f);
    out_d = std::max(maxy - miny, 1e-3f);
    const float cx = 0.5f * (minx + maxx), cy = 0.5f * (miny + maxy);

    const auto tris = triangulate_polygon(poly);
    if (tris.empty())
        return false;

    std::error_code ec;
    std::filesystem::create_directories(out.parent_path(), ec);
    std::ofstream o(out);
    if (!o)
        return false;
    o << "# room_concept floor — GENERATED from the live room polygon; do not hand-edit.\n"
      << "# Rewritten whenever the layout is authored, which a fixed asset could never track.\n"
      << "# Unit-box convention: x,y in [-0.5,0.5] about the polygon's bbox centre, z = 0 (flat);\n"
      << "# true size comes from the floor node's width_m/depth_m.\n";
    for (const auto& v : poly)
        o << "v " << (v.x() - cx) / out_w << ' ' << (v.y() - cy) / out_d << " 0.000000\n";
    for (const auto& v : poly)
        o << "vt " << (v.x() - minx) / out_w << ' ' << (v.y() - miny) / out_d << '\n';
    for (const auto& t : tris)
        o << "f " << t[0] + 1 << '/' << t[0] + 1 << ' '
                  << t[1] + 1 << '/' << t[1] + 1 << ' '
                  << t[2] + 1 << '/' << t[2] + 1 << '\n';
    return static_cast<bool>(o);
}

constexpr std::string_view kFloorMeshRel = "room_concept/meshes/floor.obj";
constexpr std::string_view kFloorMeshOut = "meshes/floor.obj";   // relative to the run dir
}  // namespace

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
void RoomSceneGraph::update(const rc::RoomConcept::UpdateResult& res, float adv, float side, float rot,
                           bool write_rt, const std::vector<RtTail>* tail)
{
    last_pose_write_ = {};
    last_adv_  = adv;
    last_side_ = side;
    last_rot_  = rot;

    // The estimator's one-shot re-anchor, absorbed into every published frame BEFORE anything below
    // writes in one (see absorb_reanchor).
    absorb_reanchor(res.robot_pose);
    last_int_pose_ = res.robot_pose;
    last_int_cov_  = res.covariance;
    have_last_int_pose_ = true;

    if (step_proposal(res)) return;   // ltsm's recognition proposal: P adopted as K in place (room_scene_graph_late_recall.cpp)

    // ── START-UP PROTO-ROOM: the room exists from the first second of an estimation run ─────────────
    // Born here, on the localiser thread, the first time an estimating agent has no room — ALWAYS, even if
    // the layout is already "publishable" (2026-10-09: it was, on the very first update of a run, and the
    // ordinary path created a surveyed-looking room with no exploration at all). Promotion, not birth, waits
    // for the layout: map_ready AND the explorer's `finished`.
    if (not room_node_created_ and params_->STARTUP_PROTO_ENABLED and room_concept_->estimating())
    {
        std::string why;
        if (not birth_startup_proto(res, why))
        {
            // One row per update on EVERY path, including "not born yet" — see ProtoRow.
            ProtoRow row;
            row.reason = "not_born:" + why;
            write_proto_row(res, row);
        }
    }

    const float sdf_mse = res.sdf_mse;
    const float cov_tt  = (res.covariance.rows() > 2 && res.covariance.cols() > 2)
                          ? res.covariance(2, 2) : 1.f;
    // Estimate mode: the SDF stability constants were fitted to a GIVEN layout of THIS apartment;
    // while walls are landmarks the scan also contains other rooms through the doorways, so the
    // median |SDF| never passes them (measured live: 0.55 m vs a 0.076 gate ⇒ publication deadlock).
    // The polygon's own publishability (every corner sharp) is the shape gate — map_ready carries
    // it — leaving pose confidence as the stability question here.
    // ── A FROZEN LAYOUT IS A GIVEN LAYOUT, AND IS TESTED AS ONE ──────────────────────────────────
    // The estimate-mode branch below exists because while the walls are still landmarks the scan also
    // contains other rooms through the doorways, so median |SDF| never passes a gate fitted to a
    // GIVEN layout of this apartment. Once the layout is frozen that reason is gone: the shape has
    // stopped changing, the scan is being compared against a fixed room, and the given-mode test is
    // the applicable one. Using it here is a unification, not a new constant.
    // It also fixes a real deadlock. Estimate mode tested pose confidence ALONE, against
    // STABLE_COV_TT_MAX = 0.001 — a value calibrated in Given mode, where the config records it as
    // "already passes 100%". Measured live on a correct, frozen 5.99 x 4.02 m room: cov_tt ran
    // 0.0013 .. 0.0075, mean 0.0046, i.e. 4.6x over the gate on every frame. stable_frames_ therefore
    // never left 0, the room node was never created, the UI never reported the room as stabilised and
    // no consumer downstream of that node ever engaged — while the layout itself was correct to
    // within 40 mm and had stopped moving entirely.
    // ── A LAYOUT WE BUILT OURSELVES IS STABLE BY CONSTRUCTION ────────────────────────────────────
    // The stability test exists to answer ONE question: is the robot's pose in this room trustworthy
    // enough to publish the room and reparent the robot under it? For a layout loaded from FILE that
    // is a real question — the robot may start anywhere in it, or lost — and the two bars below are
    // how it is answered.
    // For a layout this run ESTIMATED, the question has already been answered, twice and more
    // strictly: the polygon closed, every corner passed publish_corner_sigma, and the frame was
    // re-anchored onto that polygon. The map was BUILT FROM this pose trajectory, so the pose is in
    // the frame by construction; there is no relocalisation to wait for.
    // Asking the file-layout question of it deadlocks, measured on a correct frozen 5.99 x 4.02 m
    // room: cov_tt ran 0.0016 against a 0.001 bar (0 of 300 frames) and median |SDF| 0.116 m against
    // 0.076 (0 of 300). Both constants were fitted to a given SVG layout of the whole apartment, and
    // tuning them to let one room through would be fitting a threshold to a symptom.
    // ⚠ THE 0.116 m IS NOT EXPLAINED AND IS A SEPARATE OPEN QUESTION. This room has NO furniture, so
    // it cannot be unexplained objects, and a 1.06 m doorway in a ~20 m perimeter is ~5% of bearings
    // — far too few to move a MEDIAN. Meanwhile the same run recovers the room to 5.99 x 4.02 m
    // against a true 6.000 x 4.000 and the per-association residuals sit at ±0.02 m, so the walls are
    // right to about 2 cm. A median |SDF| of 11.6 cm is inconsistent with that, which means the SDF
    // is not being scored against the same thing the wall map fitted: a different point set (the wall
    // segmenter works on a height BAND, and the solver samples the whole cloud), a different polygon
    // (raw vs Manhattan-projected), or a stale one. That discrepancy is worth one measurement and is
    // NOT resolved by this change; it is only decoupled from it.
    // So entering LOCALIZING by freezing a learnt layout IS the stability signal. A file-given layout
    // keeps the old test unchanged.
    const bool stable   = room_concept_->layout_frozen()
                          ? true
                          : (room_concept_->estimating()
                             ? (cov_tt < params_->STABLE_COV_TT_MAX)
                             : ((res.iterations_used == 0)
                                && sdf_mse < params_->STABLE_SDF_MSE_MAX
                                && cov_tt  < params_->STABLE_COV_TT_MAX));

    // Steady-state stability, for the object-anchor pin guard. Maintained on EVERY frame — unlike
    // stable_frames_ below, which stops being updated the moment the room node exists.
    anchor_stable_frames_ = stable ? anchor_stable_frames_ + 1 : 0;

    if (!room_node_created_)
    {
        stable_frames_ = stable ? stable_frames_ + 1 : 0;
        if (not stability_configured_) { stability_.configure(params_->STABLE_FRAMES_REQUIRED); stability_configured_ = true; }
        const bool stability_decisive = stability_.update(stable);
        // Estimate mode: also wait for the learnt polygon to close and be re-anchored (map_ready).
        // ...unless the start-up proto owns creation (estimating + StartupProto.Enabled): its birth may wait
        // one update after sweeping leftovers, and this path must not slip a surveyed-looking room in between.
        const bool proto_owns_creation = params_->STARTUP_PROTO_ENABLED and room_concept_->estimating();
        if (not proto_owns_creation and stability_decisive and room_concept_->map_ready())
            dsr_create_room_and_reparent(res);
        // ★NOTHING IS PUBLISHED WHILE WAITING, AND THAT IS THE POINT. This used to call
        // dsr_update_pose(res) here, writing the estimate onto root->robot every frame until the room
        // node appeared. The value was a room<-robot pose stored on an edge whose endpoints say
        // root<-robot: `root` is a dummy node that exists only because cortex looks up a node NAMED
        // root, so it was silently standing in for a room frame that did not exist yet. Geometrically
        // it worked — the room's origin IS the optimiser's frame — but the edge claimed a quantity it
        // was not carrying, which is the same category error as stamping a fixed mount with a
        // creation time, in a third guise.
        // ★AND IT LEFT A RING BEHIND. The writes stopped the instant the room was created and never
        // resumed, so root->robot kept an ageing timestamped history on an edge that sits in EVERY
        // chain (all 50 nodes hang off the robot). Its value cancels in any composition under the
        // robot; its CLAMP VERDICT does not, so one abandoned edge gave every timestamped query in the
        // fleet a Stale verdict with a gap reaching 744 seconds.
        // ★WHAT IS LOST: the robot's pose is not published at all until the room node exists. That is
        // honest rather than degraded — the estimate is expressed in a frame that has no node yet, so
        // there is nowhere truthful to put it. Consumers already handle its absence: the only reader
        // in the fleet, retina place_stage.cpp:124, falls back to a conservative default covariance
        // when the edge yields nothing.
    }
    else
    {
        // Estimate mode, after publication: a structure change (a wall born after closure) changes
        // the polygon's vertex count. Republish the contract attribute so consumers see the new
        // shape, and move the wall nodes onto it in place (rule 1, sync_walls_to_polygon).
        if (prop_judged_.has_value())
        {
            // A recognition proposal is being judged (step_proposal): the given layout is K's, placed in the internal
            // frame, and P's published state (polygon, walls, survey) must not move until the verdict — a reject has
            // to leave P exactly as it was. The robot's RT is still published below, in P's frame.
        }
        else if (startup_proto_ and not startup_promoted_)
        {
            // The start-up proto's polygon is CONFIRMED FREE SPACE, not the learnt layout — see
            // step_startup_proto, which also promotes it when the layout becomes publishable.
            step_startup_proto(res, startup_reason_);
        }
        else if (startup_promoted_ and room_concept_->map_layout_adopted())
        {
            // The promoted room is GIVEN; the shadow SLAM's map keeps judging it (layout_refiner.h).
            step_layout_refiner(res);
        }
        else if (room_concept_->estimating())
        {
            // ★WHICH NODE, AND IN WHICH FRAME (2026-10-09). After a door crossing the polygon being learnt
            // is the NEW space's; writing it onto this agent's old room overwrote that room's surveyed
            // layout with another room's (the gap the start-up-proto survey found). It goes to the
            // crossing proto instead, in ITS frozen frame, and only once it is publishable: the proto is
            // born with NO polygon on purpose (the controller plans against whatever it is handed).
            // The agent's own room gets it in the published frame (T_pub_int_: identity unless the room
            // is a promoted start-up proto, whose frame is the robot's initial pose).
            const bool to_proto = room_rt_retired_ and proto_room_id_ != 0;
            const auto poly_int = room_concept_->nominal_room_polygon();
            const Eigen::Affine2f T = to_proto ? T_room_proto_.inverse() : T_pub_int_;
            auto& last_verts = to_proto ? proto_polygon_verts_ : published_polygon_verts_;
            const std::uint64_t target = to_proto ? proto_room_id_ : dsr_room_id_;
            if (poly_int.size() >= 3 and poly_int.size() != last_verts
                and (not to_proto or room_concept_->map_ready()))
            {
                if (auto rn = G_->get_node(target); rn.has_value())
                {
                    std::vector<float> px, py;
                    std::vector<Eigen::Vector2f> written; written.reserve(poly_int.size());
                    for (const auto& v0 : poly_int) { const Eigen::Vector2f v = T * v0; written.push_back(v); px.push_back(v.x()); py.push_back(v.y()); }
                    rn->attrs()[delimiting_polygon_x_str.data()] = DSR::Attribute{px, 0, 0};
                    rn->attrs()[delimiting_polygon_y_str.data()] = DSR::Attribute{py, 0, 0};
                    G_->add_or_modify_attrib_local<delimiting_polygon_cov_att>(rn.value(), polygon_cov_attr(written, T));
                    G_->update_node(rn.value());
                    qInfo() << "[room][wall-slam] structure change: republished delimiting_polygon on"
                            << QString::fromStdString(rn->name()) << "with"
                            << static_cast<int>(poly_int.size()) << "vertices (was" << static_cast<int>(last_verts)
                            << ")";
                    last_verts = poly_int.size();
                    // The crossing proto has no walls of its own yet (its frame is frozen; its build is
                    // dsr_create_wall_nodes's); this agent's room does.
                    if (not to_proto)
                    {
                        std::vector<Eigen::Vector2f> poly_pub; poly_pub.reserve(px.size());
                        for (std::size_t i = 0; i < px.size(); ++i) poly_pub.emplace_back(px[i], py[i]);
                        sync_walls_to_polygon(poly_pub);
                    }
                }
            }
        }
        // The ceiling can only be measured once the robot has seen enough of it, which may be after
        // the room node was born. Republish when the measurement and the published value disagree by
        // more than 5 cm, and only after the disagreement has held for a while: an attribute rewritten
        // every frame is how a CRDT dot cloud grows without bound.
        if (const float mz = room_concept_->measured_ceiling(); mz > 1.5f)
        {
            if (std::abs(mz - published_room_height_) > 0.05f) ++ceiling_disagree_frames_;
            else ceiling_disagree_frames_ = 0;
            if (ceiling_disagree_frames_ >= 60)
            {
                if (auto rn = G_->get_node(dsr_room_id_); rn.has_value())
                {
                    G_->add_or_modify_attrib_local<room_height_att>(rn.value(), mz);
                    // ★ THE WIDTH TRAVELS WITH THE VALUE, so the ceiling is a BELIEF on the room node
                    //   and not just a number. It is what lets the height be RE-MEASURED rather than
                    //   only read: a camera's mount fit is a direct readout of the ceiling — solve the
                    //   mount from floor corners alone and from ceiling corners alone and the two
                    //   differ by exactly the ceiling's error, at a measured -0.81 mm/mm (ricoh) and
                    //   -0.99 (zed) — so a camera can refine this, and a refinement needs a prior with
                    //   a width. A value alone cannot say how far it may move.
                    // ⚠ It is the PLANE'S SPREAD, not a standard error. See
                    //   LidarIngestor::update_ceiling_cap: the histogram is leaky, so its count is the
                    //   same ceiling seen again each scan and n is a weight rather than a sample size.
                    G_->add_or_modify_attrib_local<room_height_sigma_att>(
                        rn.value(), room_concept_->measured_ceiling_sigma());
                    G_->update_node(rn.value());
                    qInfo() << "[room] room_height republished:" << published_room_height_ << "m ->" << mz
                            << "m +/-" << room_concept_->measured_ceiling_sigma()
                            << "m (the LiDAR's ceiling, value AND width; every agent reading the"
                            << "attributes follows)";
                    published_room_height_ = mz;
                }
                ceiling_disagree_frames_ = 0;
            }
        }
        if (params_->PROTO_ROOM_ENABLED or startup_proto_)
            step_proto_room(res);   // crossing evidence → recovery weighting, the crossing proto's birth, the CSV row
        // `is_lost` on the agent's room: the pose is undecided (P(rival) ≥ ½ or a held relocalisation episode). Written
        // on change only — an attribute rewritten every frame grows the CRDT without bound. (Task R1b, reviewer I-3.)
        if (const bool lost = room_concept_->pose_undecided(); published_is_lost_ != lost)
            if (auto rn = G_->get_node(dsr_room_id_); rn.has_value())
            {
                G_->add_or_modify_attrib_local<is_lost_att>(rn.value(), lost);
                if (G_->update_node(rn.value())) published_is_lost_ = lost;
            }
        if (write_rt)
            dsr_update_pose(res, tail);   // robot->room RT (skipped when the odometry publisher owns it)
        if (params_->PUBLISH_AFFORDANCE)
            dsr_update_affordance(res); // publish epistemic target affordance (off ⇒ room never competes)
        // ★NOT GATED ON PUBLISH_AFFORDANCE, and not gated on CalibPivotEnabled either. The PASSIVE
        // half of this — watching how well the odometry's rotation scale is known — commands nothing
        // and costs one window per second; free data is free whether or not anyone acts on it, and a
        // run that never offers the manoeuvre still ends knowing whether it should have.
        dsr_update_calibration(res);
    }
    // The learnt body is a property of the robot, not of the room: published whether or not a room is.
    dsr_publish_body_calibration(res);
}

void RoomSceneGraph::dsr_publish_body_calibration(const rc::RoomConcept::UpdateResult& res)
{
    if (G_ == nullptr or dsr_robot_id_ == 0) return;
    // The estimate only changes when an episode is offered and the window re-solves; the episode count
    // is that event. Re-writing an unchanged value every cycle would only churn the CRDT.
    if (res.calib_episodes == published_calib_episodes_) return;
    auto node = G_->get_node(dsr_robot_id_);
    if (not node.has_value()) return;
    std::string names;
    std::vector<float> values(rc::calib::P_COUNT), sigmas(rc::calib::P_COUNT);
    for (int i = 0; i < rc::calib::P_COUNT; ++i)
    {
        if (i > 0) names += ',';
        names += rc::calib::param_name(i);
        values[i] = res.calib_value[i];
        sigmas[i] = res.calib_sigma[i];
    }
    G_->add_or_modify_attrib_local<body_calib_names_att>(node.value(), names);
    G_->add_or_modify_attrib_local<body_calib_values_att>(node.value(), std::move(values));
    G_->add_or_modify_attrib_local<body_calib_sigmas_att>(node.value(), std::move(sigmas));
    G_->add_or_modify_attrib_local<body_calib_informed_att>(node.value(), res.calib_informed);
    G_->add_or_modify_attrib_local<body_calib_applied_att>(node.value(), res.calib_applied);
    G_->add_or_modify_attrib_local<body_calib_episodes_att>(node.value(), res.calib_episodes);
    G_->add_or_modify_attrib_local<body_calib_timestamp_att>(node.value(),
                                                             static_cast<std::uint64_t>(res.timestamp_ms));
    if (G_->update_node(node.value()))
        published_calib_episodes_ = res.calib_episodes;
}

///////////////////////////////////////////////////////////////////////////////

void RoomSceneGraph::dsr_update_pose(const rc::RoomConcept::UpdateResult& res, const std::vector<RtTail>* tail)
{
    // The NEWEST correction rewrites the ring from its earliest block — itself, the spread blocks before it and the
    // re-integrated tail after it, built by PosePublisher (pose_propagator.h plan_correction) — in ONE publish
    // (RT_API::rewrite_edge_RT_since), so a reader never sees a prediction made from the previous correction after t_c,
    // nor a correction half-written. ORDER GUARD: an out-of-order (older) correction is a plain insert, or it would drop
    // a newer correction from the ring; so is a correction without a tail (RoomConcept.RtRewriteTail = false).
    const auto t_c = static_cast<std::uint64_t>(res.timestamp_ms);
    const bool newest_correction = t_c > last_correction_ts_;
    last_correction_ts_ = std::max(last_correction_ts_, t_c);
    const std::vector<RtTail>* rewrite = newest_correction ? tail : nullptr;
    last_pose_write_.written = write_robot_room_rt(res.robot_pose, res.covariance, t_c, 0, rewrite, &last_room_pose_);
    last_pose_write_.rewrote = last_pose_write_.written and rewrite != nullptr;
}

// High-rate predicted pose (dead-reckoned between lidar corrections): same RT edge, same frame/cov
// conversion as a corrected pose — only the source, the validity stamp and the twist at that instant differ.
bool RoomSceneGraph::dsr_publish_predicted_pose(const Eigen::Affine2f& robot_pose,
                                                const Eigen::Matrix3f& covariance,
                                                std::uint64_t timestamp_ms, float adv, float side, float rot)
{
    last_adv_ = adv; last_side_ = side; last_rot_ = rot;
    return write_robot_room_rt(robot_pose, covariance, timestamp_ms);
}

// Shared writer for the robot↔room RT edge. `robot_pose`/`covariance` are the room←robot estimate
// (room frame); when the room is a child of the robot we invert to robot→room (pose AND cov Jacobian)
// before the timestamped ring-buffer write. Called by both the corrected and predicted paths.
bool RoomSceneGraph::write_robot_room_rt(const Eigen::Affine2f& robot_pose_int,
                                         const Eigen::Matrix3f& covariance_int,
                                         std::uint64_t timestamp_ms,
                                         std::uint64_t child_override,
                                         const std::vector<RtTail>* tail_int,
                                         RoomFramePose* written_pose)
{
    if (!G_ || !rt_api_) return false;
    // `robot_pose_int`/`covariance_int` are in the estimator's INTERNAL frame for child_override == 0, and
    // already in the child's frame otherwise. The two names below are what gets WRITTEN.
    Eigen::Affine2f robot_pose = robot_pose_int;
    Eigen::Matrix3f covariance = covariance_int;
    // The tail blocks (if any) are in the same frame as robot_pose and go through every map below with it. Both maps
    // are LEFT compositions and the propagation is a RIGHT one (a body increment), so mapping a propagated pose is the
    // same as propagating the mapped correction; the twist is body-frame and does not change.
    const auto map_tail = [](const std::vector<RtTail>& in, const Eigen::Affine2f& T, const Eigen::Matrix3f& A)
    {
        std::vector<RtTail> out;
        out.reserve(in.size());
        for (const auto& b : in)
            out.push_back({T * b.pose, A * b.covariance * A.transpose(), b.timestamp_ms, b.adv, b.side, b.rot});
        return out;
    };
    std::vector<RtTail> tail_mapped;
    const std::vector<RtTail>* tail = tail_int;

    // ── SAFETY BARRIER: never publish a non-finite pose to the graph ─────────────────────────────
    // This RT edge is what every other agent — including the controller that drives the wheels —
    // reads as "where the robot is". A NaN/Inf here does not stay inside this process: it propagates
    // into the RT tree, poisons every inner_eigen transform chained through it, and reaches motion
    // control. On a real robot around people that is not an acceptable failure mode, so the write is
    // refused outright and the last good edge is left in place (consumers then see it age, which the
    // freshness-as-precision path already treats as growing uncertainty). Observed 2026-07-21: a
    // singular Hessian (cond_num sentinel 1e8) produced a NaN pose that reached the graph and made
    // the robot vanish from the canvas; downstream agents had no way to tell.
    // ── AFTER A CROSSING THE PROTO-ROOM IS THE PRIMARY CHILD ─────────────────────────────────────
    // `robot_pose` is a pose in the space being estimated now, not in the room this agent was given,
    // so robot→room is no longer a fact about the world. Re-dispatch onto the proto-room and return;
    // the room's own edge was stamped `valid=false` once, at the crossing, and is never touched again.
    if (child_override == 0 and room_rt_retired_)
    {
        if (proto_room_id_ == 0 or not G_->get_node(proto_room_id_).has_value())
        {
            // Losing the proto-room after retiring the room leaves nowhere truthful to publish. Say so
            // loudly and write NOTHING: an aged edge is a condition consumers already handle, whereas a
            // fresh pose in the wrong frame is one they cannot detect.
            static std::int64_t last_ms = 0;
            const auto now = QDateTime::currentMSecsSinceEpoch();
            if (now - last_ms > 2000)
            {
                last_ms = now;
                qCritical() << "[room][proto] the room's RT is retired but the proto-room node is gone —"
                            << "publishing no pose at all rather than one in a frame nobody can name."
                            << "proto_id=" << proto_room_id_;
            }
            return false;
        }
        const Eigen::Affine2f T_proto_room = T_room_proto_.inverse();
        Eigen::Matrix3f A = Eigen::Matrix3f::Identity();
        A.topLeftCorner<2, 2>() = T_proto_room.linear();
        if (tail_int != nullptr) tail_mapped = map_tail(*tail_int, T_proto_room, A);
        return write_robot_room_rt(T_proto_room * robot_pose, A * covariance * A.transpose(), timestamp_ms,
                                   proto_room_id_, tail_int != nullptr ? &tail_mapped : nullptr, written_pose);
    }

    // ── THE START-UP PROTO'S FRAME IS FROZEN AT THE ROBOT'S INITIAL POSE ─────────────────────────────
    // The estimator re-anchors its internal frame once, when the layout closes (92 deg + 0.74 m measured in
    // one frame). Published raw, that is a teleport for every consumer holding the room frame. T_pub_int_
    // absorbed it (absorb_reanchor), so the pose is mapped here, exactly like the crossing proto above:
    // a constant rotation leaves theta's variance alone and rotates the xy block.
    if (child_override == 0 and pub_gauge_frozen_)
    {
        Eigen::Matrix3f A = Eigen::Matrix3f::Identity();
        A.topLeftCorner<2, 2>() = T_pub_int_.linear();
        robot_pose = T_pub_int_ * robot_pose_int;
        covariance = A * covariance_int * A.transpose();
        if (tail_int != nullptr) { tail_mapped = map_tail(*tail_int, T_pub_int_, A); tail = &tail_mapped; }
    }

    const bool pose_finite = robot_pose.matrix().allFinite() and covariance.allFinite();
    if (not pose_finite)
    {
        static std::uint64_t nan_rt_k = 0;
        if ((nan_rt_k++ % 20) == 0)
            qCritical() << "[SAFETY] refusing to publish NON-FINITE robot RT (pose_finite="
                        << robot_pose.matrix().allFinite() << "cov_finite=" << covariance.allFinite()
                        << ") — keeping the last good edge; localizer is diverged, count=" << nan_rt_k;
        return false;
    }

    const auto describe_node = [this](uint64_t id) -> QString
    {
        if (id == 0)
            return "0:<unset>";
        if (const auto node = G_->get_node(id); node.has_value())
            return QString::number(id) + ":" + QString::fromStdString(node->name());
        return QString::number(id) + ":<missing>";
    };

    const auto log_cached_ids = [this, &describe_node](const char *reason, uint64_t missing_child_id)
    {
        const char *missing_child_kind = "other";
        if (missing_child_id == dsr_room_id_)
            missing_child_kind = "room";
        else if (missing_child_id == dsr_robot_id_)
            missing_child_kind = "robot";
        else if (missing_child_id == dsr_world_id_)
            missing_child_kind = "world";

        qWarning() << "dsr_update_pose:" << reason
                   << "missing_child_kind=" << missing_child_kind
                   << "missing_child_id=" << missing_child_id
                   << "world=" << describe_node(dsr_world_id_)
                   << "robot=" << describe_node(dsr_robot_id_)
                   << "room=" << describe_node(dsr_room_id_);
    };

    if ((dsr_world_id_ == 0 || !G_->get_node(dsr_world_id_).has_value()) ||
        (dsr_robot_id_ == 0 || !G_->get_node(dsr_robot_id_).has_value()))
    {
        check_init_graph_is_valid();
    }

    if (child_override == 0 && room_node_created_ && !G_->get_node(dsr_room_id_).has_value())
    {
        qWarning() << "dsr_update_pose: cached room node missing, resetting room state"
                   << "room_id=" << dsr_room_id_;
        log_cached_ids("cached room node missing", dsr_room_id_);
        forget_room("cached room node missing");
    }

    // robot->room, unconditionally. The pre-room alternative (root->robot) is gone — see the note at
    // the caller. Guarded rather than assumed: reaching here without a room node is now a defect, not
    // a mode, so it says so instead of silently writing to the dummy world frame.
    if (!room_node_created_)
    {
        qWarning() << "dsr_update_pose called before the room node exists — this agent no longer has a"
                   << "pre-room publication mode; skipping rather than writing to root->robot.";
        return false;
    }
    const uint64_t parent_id = dsr_robot_id_;
    const uint64_t child_id  = child_override != 0 ? child_override : dsr_room_id_;

    auto parent_opt = G_->get_node(parent_id);
    if (!parent_opt.has_value()) return false;

    if (!G_->get_node(child_id).has_value())
    {
        qWarning() << "dsr_update_pose: destination node missing, skipping RT update"
                   << "parent_id=" << parent_id
                   << "child_id=" << child_id
                   << "room_node_created=" << room_node_created_;
        log_cached_ids("destination node missing", child_id);
        if (room_node_created_ && child_id == dsr_room_id_)
            forget_room("destination node missing");
        return false;
    }

    // What is being written, as the room's own frame sees it: the name of the node the edge hangs from and the pose
    // in that node's frame (robot_pose is room <- robot here, after every map above).
    if (written_pose != nullptr)
        *written_pose = rc::make_room_frame_pose(G_->get_node(child_id)->name(), robot_pose);

    // ── ONE RING BLOCK PER POSE ──────────────────────────────────────────────────────────────────
    // Everything below that depends on the pose — the robot->room inversion, the covariance Jacobian, the
    // twist adjoint (its lever arm is the pose's translation) — is one function of the pose, because a
    // CORRECTION writes several blocks: itself, the spread blocks before it and the re-integrated tail after it (the
    // rewrite below). All go through this same code. `pose`/`cov` are room<-robot in the WRITTEN frame; adv/side/rot
    // the body twist at that block's instant.
    const auto rt_block_of = [&](const Eigen::Affine2f& pose, const Eigen::Matrix3f& cov,
                                 float adv, float side, float rot) -> DSR::RT_API::RTBlock
    {
        const Eigen::Matrix2f R = pose.linear();
        const Eigen::Vector2f t = pose.translation();
        const float theta_room_to_robot = std::atan2(R(1, 0), R(0, 0));

        // Convert room->robot estimate into robot->room when the room is a child of the robot.
        const Eigen::Vector2f t_robot_to_room = -(R.transpose() * t);
        const float theta_robot_to_room = -theta_room_to_robot;

        // Always the robot->room form now: this function is only reached once the room node exists (the
        // pre-room caller above is gone), so the ternaries that used to select the root<-robot quantity
        // were dead and, worse, documented a mode this agent no longer has.
        const float x     = t_robot_to_room.x();
        const float y     = t_robot_to_room.y();
        const float theta = theta_robot_to_room;

        // ── Covariance (SE2 3×3 packed into 6×6 flat row-major) ───────────────
        Eigen::Matrix3f cov_se2 = Eigen::Matrix3f::Identity();
        if (cov.rows() >= 3 && cov.cols() >= 3)
            cov_se2 = cov.topLeftCorner<3, 3>();

        if (room_node_created_)
        {
            const float c = std::cos(theta_room_to_robot);
            const float s = std::sin(theta_room_to_robot);
            Eigen::Matrix3f J = Eigen::Matrix3f::Zero();
            J(0, 0) = -c;  J(0, 1) = -s;  J(0, 2) =  s * t.x() - c * t.y();
            J(1, 0) =  s;  J(1, 1) = -c;  J(1, 2) =  c * t.x() + s * t.y();
            J(2, 2) = -1.f;
            cov_se2 = J * cov_se2 * J.transpose();
        }

        // ── SE(2) -> SE3 SLOTS, AND THE MAPPING IS THE WHOLE POINT ───────────────────────────────────
        // rt_covariance is a 6x6 ROW-MAJOR **SE3** covariance ordered [x, y, z, rx, ry, rz]
        // (RT_COVARIANCE_BLOCK_SIZE = 36 in cortex's dsr_rt_api.cpp). This used to write the SE(2) 3x3
        // into the top-left 3x3, i.e. treat the block as a PADDED 3x3 — which puts the heading variance
        // at (2,2), the slot that means var_Z, and leaves yaw at (5,5) permanently ZERO.
        //
        // ★ MEASURED CONSEQUENCE, 2026-08-16. The controller reads yaw from (5,5) — its own comment
        // records fixing that from (2,2) precisely because "the rotation throttle was being driven by the
        // robot's HEIGHT uncertainty". So it now reads a slot this agent never wrote: over two complete
        // tours, 20817 moving samples, `pose_theta_std_rad` in the controller's profile.csv is
        // IDENTICALLY 0.0000 — median, p75, p90, p95 and max alike. Its rotation throttle has been inert,
        // and anything else consuming yaw uncertainty from this edge has been reading a zero.
        // ★ Note how it arose: the consumer was corrected to cortex's convention and the producer was not,
        // so a one-sided fix turned an accidentally-consistent pair into a silently-broken one. Before it,
        // both used (2,2) and the wrong slot cancelled out.
        //
        // Index map: SE(2) (x, y, theta) -> SE3 (x, y, yaw) = rows/cols 0, 1, 5. Cross terms come along,
        // so the xy<->theta correlation the preintegrated motion model produces survives the transport
        // instead of being dropped on the floor.
        static constexpr int se3_of_se2[3] = {0, 1, 5};
        std::vector<float> cov_flat(36, 0.f);
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                cov_flat[se3_of_se2[r] * 6 + se3_of_se2[c]] = cov_se2(r, c);

        // ── Body-frame twist, written BEFORE the RT block ───────────────────────
        // Consumers read velocity DIRECTLY from here instead of differentiating the pose (which is what
        // produced correction-induced velocity spikes). Layout: rt_translation_velocity = [adv, side, 0],
        // rt_rotation_euler_xyz_velocity = [0,0,rot]; last_adv_/side_/rot_ are the measured odometry set
        // in update(). Covariance is a config diagonal.
        //
        // ★★ THAT IS ARRAY ORDER, NOT FRAME AXES. This comment used to read "[adv(fwd,+x), side(lat,+y)]"
        // and the parentheticals were WRONG: the robot body frame these rates live in is **+Y FORWARD,
        // +X lateral**. A consumer composing them into a transform must therefore put `adv` on the frame's
        // y axis and `side` on its x. Getting that backwards rotates the predicted displacement by 90°, so
        // it lands √2·|motion| from the truth — WORSE than assuming the robot never moved, which is how it
        // was found (controller twist compensation, 2026-08-04). Measured on 421 logged forward-driving
        // cycles, predicting the next pose from the true body twist: adv→x p50 25.86 mm, adv→y p50 0.07 mm.
        // The same frame is stated by the controller's safety-gate integrator (`x += adv*sin(th);
        // y += adv*cos(th)`) and by its carrot bearing being atan2(x, y) rather than atan2(y, x).
        //
        // ★ ORDER IS LOAD-BEARING. This used to run AFTER insert_or_assign_edge_RT, as a get_edge →
        // add attributes → insert_or_assign_edge(copy) write-back. That copy is a snapshot of the edge
        // INCLUDING its rt_timestamps / rt_head_index ring buffer, so assigning it back re-publishes the
        // ring state as of the fetch — the edge-level form of the write-back hazard already documented on
        // nodes. The write site's own comment records that an earlier version of this froze the position
        // outright and was patched by re-fetching; re-fetching narrows the window but does not close it.
        //
        // Measured symptom: room_concept publishes at ~19.6 Hz (pose_trace inter-publish p50 51 ms, 3.3%
        // over 100 ms, 0% over 200 ms) while the controller observes the RT stamp advancing at only 9.0 Hz
        // (p50 100 ms, 47% over 100 ms, 10% over 200 ms) — a factor of 2.2, i.e. about every second update
        // invisible. Writing the twist FIRST and letting the timestamped RT write land LAST means the
        // ring-buffer advance is the final word on this edge for this frame and nothing can write over it.
        // 6x6 row-major SE3 [x,y,z,rx,ry,rz]. Yaw-rate variance belongs at (5,5) = [35], not at [14] =
        // var_Z; the old comment claimed it matched the pose covariance and it did — both were wrong in
        // the same way, which is exactly what made the pair look self-consistent.
        // ★NOW RING-PACKED BY THE RT WRITE BELOW, not written raw here. It used to be a FLAT 36 written
        // through this same round trip, which meant it had no slot: RT_API::get_edge_RT_covariance fell
        // back to block 0 for every timestamp, so the velocity covariance was the same number whatever
        // instant you asked about. Passing it in the RTBlock lands it in the slot its twist belongs to.
        // ★THE VARIANCES GO ON THE AXES THE TWIST USES, NOT IN THE ORDER THEY ARE NAMED. twist_linear
        // below is written {last_side_, last_adv_, 0} -- AXIS order, because this body frame is +Y
        // FORWARD -- so the ADVANCE variance belongs at (1,1) = [7] and the LATERAL one at (0,0) = [0].
        // This block had them the other way round: array order in a covariance that sits beside an
        // axis-order twist, the same 90-degree mismatch that cost three consumers a wrong prediction.
        // ★IT WAS INVISIBLE, AND ONLY BY COINCIDENCE: ADV and SIDE are both 0.0025 in the defaults, and
        // swapping two equal numbers changes nothing. The day either becomes speed-dependent -- which is
        // the whole point of not publishing a constant process noise (CONCEPT_AGENT_LIFECYCLE.md 4.1),
        // and a differential-drive base has far less lateral velocity uncertainty than forward -- the
        // bug would have appeared as a mysterious rotation of the uncertainty ellipse. Fixed first, on
        // purpose, so that change cannot be the thing that reveals it.
        Eigen::Matrix3f body_vel_cov = Eigen::Matrix3f::Zero();
        if (params_)
        {
            body_vel_cov(0, 0) = params_->ROBOT_VEL_COV_SIDE;   // var of the LATERAL rate
            body_vel_cov(1, 1) = params_->ROBOT_VEL_COV_ADV;    // var of the ADVANCE rate (+Y forward)
            body_vel_cov(2, 2) = params_->ROBOT_VEL_COV_ROT;    // var of the yaw rate
        }

        // ── THE TWIST BELONGS TO THE CHILD, AND ON THIS EDGE THE CHILD IS THE ROOM ──────────────────
        // ★MEASURED DEFECT, 2026-09-10. This edge is anchored parent=ROBOT, child=ROOM (the room hangs
        // off the robot because the robot is the RT root), so the stored matrix is T_robot<-room. The RT
        // API's contract is that twist_linear/twist_angular describe the CHILD's motion in the CHILD's
        // own axes, because TimeQuery::Extrapolated walks the stored matrix by RIGHT-composing them:
        // T <- T * exp(xi*dt). We were writing the ROBOT's body twist -- the PARENT's -- so cortex
        // right-composed the wrong quantity onto the wrong frame.
        // ★IT WAS WORSE THAN NOT EXTRAPOLATING AT ALL, which is the same signature as the adv->x bug
        // this ring was built to end. Driving a synthetic robot on a known arc (phi0 0.6 rad, omega
        // 0.4 rad/s, V 0.5 m/s) through cortex's own code, position error against ground truth:
        //        dt      as written      contract-correct      clamped (no walk)
        //      20 ms      14.90 mm            0.00 mm             12.12 mm
        //      60 ms      45.08 mm            0.00 mm             36.36 mm
        //     100 ms      75.77 mm            0.00 mm             60.60 mm
        // The control closing to 0.00 is what says cortex is right and the producer was wrong.
        // ★THE CONVERSION IS THE SE(2) ADJOINT, and the lever-arm term is the half that is easy to miss:
        // xi_child = -Ad_{T_room<-robot}(v_b, w), and Ad_(R,t)(v, w) = (R*v + w*(t_y, -t_x), w). The
        // rotation alone is not enough -- a robot turning in place at a distance t from the room origin
        // makes the room sweep an arc about it, and that is the w*(t_y,-t_x) term.
        // ★★AND THE SAME ARM RETURNS IN THE SECOND MOMENT, which is worth knowing because meeting one
        // makes the other obvious. Here it moves the MEAN: a yaw rate becomes a linear velocity on the
        // child edge, measured at 2.27 m/s in the ring against 0.24 m/s of body speed. In
        // get_edge_RT_covariance under TimeQuery::Extrapolated it moves the COVARIANCE by the identical
        // geometry: yaw-rate UNCERTAINTY becomes position uncertainty at range, so the widening there is
        // almost all in x and doubles with a doubling of range. See the measured table on that
        // declaration in cortex's dsr_rt_api.h. Two moments, one arm -- which is the argument that the
        // direction an RT edge is anchored is geometric and measurable, not bookkeeping.
        // ★AND THE COVARIANCE TAKES THE SAME MAP, Ad * Sigma * Ad^T. The sign drops out (it is a
        // quadratic form) but the rotation and lever arm do not, and the result is DENSE: on this edge
        // the velocity uncertainty is no longer the body-fixed diagonal it is in the robot's own frame,
        // because how fast the room appears to move depends on where the robot is standing in it. That
        // is a true consequence of the room being the child, not an approximation.
        const Eigen::Vector2f v_body{side, adv};          // axis order: x lateral, y forward
        Eigen::Matrix3f adjoint = Eigen::Matrix3f::Identity();
        adjoint.topLeftCorner<2, 2>() = R;
        adjoint(0, 2) =  t.y();
        adjoint(1, 2) = -t.x();
        const Eigen::Vector2f v_child = -(R * v_body + rot * Eigen::Vector2f{t.y(), -t.x()});
        const float           w_child = -rot;
        const Eigen::Matrix3f child_vel_cov = adjoint * body_vel_cov * adjoint.transpose();

        // Pack the SE(2) block into the 6x6 row-major SE(3) layout [x, y, z, rx, ry, rz]: rows/cols
        // 0, 1, 5. Cross terms come along -- the adjoint produced them and they are the whole point.
        static constexpr int se3_of_se2_vel[3] = {0, 1, 5};
        std::vector<float> vel_cov(36, 0.f);
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                vel_cov[se3_of_se2_vel[r] * 6 + se3_of_se2_vel[c]] = child_vel_cov(r, c);

        return DSR::RT_API::RTBlock{
            .translation     = {x, y, 0.f},
            .rotation_euler  = {0.f, 0.f, theta},
            .covariance      = cov_flat,
            // The CHILD's motion in CHILD axes -- the adjoint above, NOT the robot's body twist. See the note there.
            .twist_linear    = std::vector<float>{v_child.x(), v_child.y(), 0.f},
            .twist_angular   = std::vector<float>{0.f, 0.f, w_child},
            .twist_covariance = vel_cov};
    };

    // ── LEGACY TWIST ATTRIBUTES, FOR THE CONSUMERS THAT HAVE NOT MIGRATED ────────────────────
    // ★DEPRECATED. rt_twist_linear / rt_twist_angular in the ring below supersede these; they are
    // still written so the consumers that read the old pair keep working during the migration.
    // ★MIGRATION STATUS (2026-09-10), because the original list here has gone stale twice:
    //   done   common/media_transport/rt_extrapolate.h — deleted, its SE(2) step is now in cortex
    //   done   viewer3d, retina — their copies are gone; retina's only mention is a comment
    //   done   residual_concept — migrated to rc::rt::newest_twist (common/rt_twist/rt_twist.h). It
    //          took MAGNITUDES ONLY (hypot of the first two components, |yaw rate|), which are
    //          identical in array and axis order, so it never carried the 90-degree bug.
    //   keep   controller controller_obstacle_tracker.cpp:1785 and common/rt_query_probe — these
    //          read the legacy pair ON PURPOSE. They are the independent check on the ring path:
    //          a second implementation off a second attribute cannot be fooled by the same bug
    //          twice, which is what held twist_pred_err_m at 0.03 mm p50 through the whole change.
    // ★SO THE ONLY READERS LEFT ARE THE TWO VERIFIERS, AND THIS BLOCK NOW OUTLIVES ITS MIGRATION ON
    // PURPOSE. Deleting it is no longer a cleanup waiting on a consumer; it is the decision to stop
    // cross-checking the ring against an independent implementation. Make that call deliberately, and
    // delete the cortex attributes in the same change.
    // ★THIS PAIR AND THE RING NO LONGER HOLD THE SAME QUANTITY, so do not "check" one against the
    // other by comparing numbers. This pair is the ROBOT's body twist in ARRAY order [adv, side, _],
    // which is what the controller's independent verifier right-composes onto room<-robot. The ring
    // holds the CHILD's twist -- the ROOM's apparent motion -- in AXIS order, because that is what
    // the RT API right-composes onto the stored robot<-room matrix. They differ by the SE(2) adjoint
    // (see the note below), so only the YAW RATE still matches up to sign. Reading the robot's own
    // motion out of the ring is rc::rt::newest_twist_of_parent, which inverts that adjoint using the
    // edge's own pose.
    if (auto edge = G_->get_edge(parent_opt.value().id(), child_id, "RT"); edge.has_value())
    {
        G_->add_or_modify_attrib_local<rt_translation_velocity_att>(
            edge.value(), std::vector<float>{last_adv_, last_side_, 0.f});
        G_->add_or_modify_attrib_local<rt_rotation_euler_xyz_velocity_att>(
            edge.value(), std::vector<float>{0.f, 0.f, last_rot_});
        G_->insert_or_assign_edge(edge.value());
    }

    // ── Timestamped RT write: pose AND twist into the SAME ring slot ────────────────────────
    // Write via the RT_API RTBlock overload so the edge keeps a proper TIMESTAMPED HISTORY ring
    // buffer (rt_timestamps / rt_head_index). The previous code overwrote a single untimestamped
    // block, so consumers' InterpolatedRT could never interpolate to a requested time — it always
    // returned the latest pose (RTdelta=0), freezing the controller's lidar overlay between the
    // ~5 Hz pose publishes. res.timestamp_ms is the pose's validity time (the localization stamp).
    //
    // ★THE TWIST NOW RIDES IN THE SAME BLOCK, and that is what makes it usable. Written as loose
    // attributes (rt_translation_velocity, above) it had no slot and NO STAMP: a consumer could read
    // a velocity but not learn which pose it belonged to, nor that it was stale. In the ring it
    // inherits this block's timestamp, so RT_API can extrapolate a clamped query forward with it and
    // a reader can tell a fresh twist from a dead producer's last one.
    // ★AND IT IS WRITTEN IN AXIS ORDER AND IN THE CHILD'S FRAME, neither of which the old pair was.
    // rt_twist_linear is [vx,vy,vz] in the CHILD frame's own axes. The deprecated
    // rt_translation_velocity is ARRAY order ([adv, side, 0]) in the ROBOT's frame, and every
    // consumer had to re-encode that convention by hand — three of them re-encoded it wrong, putting
    // adv on x, which rotates the prediction 90 degrees and lands sqrt(2)*|motion| from the truth.
    // Measured over 421 forward-driving cycles (2026-08-04): adv->x p50 25.86 mm, adv->y p50 0.07 mm.
    // The frame half of the same class of error is the adjoint above, and it cost the same shape of
    // failure: an extrapolation worse than not extrapolating.
    // ★BOTH PAIRS ARE WRITTEN during the migration. The legacy attributes below still feed the four
    // consumers that have not moved to the ring yet; they go once those do.
    // ── THE NEWEST CORRECTION REWRITES THE RING FROM ITS EARLIEST BLOCK, IN ONE PUBLISH ──────────────────────────────
    // A correction for t_c lands after t_c (~43 ms on Shadow, ~4 ms in Webots). RT_API::rewrite_edge_RT_since drops
    // every block stamped >= the earliest it is given and writes {(t_c, correction)} + `tail`: the spread blocks in
    // (t_k, t_c) moved by their share of the jump, and the blocks after t_c re-integrated from the correction up to the
    // newest IMU sample (PosePublisher, pose_propagator.h). So a reader never sees a prediction made from the previous
    // correction after t_c (measured 2026-10-26: 0.12 deg p90 of step while turning > 0.7 rad/s; see cortex
    // dsr_rt_api.h), never a step at t_c, and never the ring half rewritten. Tail covariances are the correction's, NOT
    // grown with t - t_c: cortex's Extrapolated read already grows a walked block's covariance by the stored twist
    // covariance, and growing it here would need a noise density this writer does not own. Each tail block carries
    // its own twist. On an edge with no ring yet the call degrades to insert_or_assign_edge_RT per block (cortex).
    // An out-of-order correction, RtRewriteTail = false, or a predicted tick (RoomConcept.PredictedTicks) is the plain insert.
    try
    {
        // TooOld: every pose in the history is newer, so this one was NOT stored. Say so once per change and report
        // "not written". The newest correction rewrites the history and cannot be too old; only a late insert can.
        DSR::RT_API::WriteResult result = DSR::RT_API::WriteResult::Stored;
        if (tail == nullptr)
            result = rt_api_->insert_or_assign_edge_RT(parent_opt.value(), child_id,
                                                       rt_block_of(robot_pose, covariance, last_adv_, last_side_, last_rot_), timestamp_ms);
        else
        {
            std::vector<std::pair<std::uint64_t, DSR::RT_API::RTBlock>> blocks;
            blocks.reserve(1 + tail->size());
            blocks.emplace_back(timestamp_ms, rt_block_of(robot_pose, covariance, last_adv_, last_side_, last_rot_));
            for (const auto& b : *tail)
                blocks.emplace_back(b.timestamp_ms, rt_block_of(b.pose, b.covariance, b.adv, b.side, b.rot));
            result = rt_api_->rewrite_edge_RT_since(parent_opt.value(), child_id, std::move(blocks));
        }
        if (result == DSR::RT_API::WriteResult::TooOld)
        {
            if (rt_write_too_old_children_.insert(child_id).second)
            {
                qWarning() << "dsr_update_pose: RT write discarded as TooOld — the ring is full of newer poses, so the"
                           << "edge still holds the previous blocks and NOT this estimate"
                           << "child_id=" << child_id << " ts=" << timestamp_ms;
            }
            if (written_pose != nullptr)
                *written_pose = {};   // nothing was written: the last-pose record must not claim this estimate
            return false;
        }
        if (rt_write_too_old_children_.erase(child_id) > 0)
            qWarning() << "dsr_update_pose: RT writes stored again — TooOld cleared" << " child_id=" << child_id;
    }
    catch (const std::exception &error)
    {
        qWarning() << "dsr_update_pose: insert_or_assign_edge_RT failed:" << error.what();
        log_cached_ids("insert_or_assign_edge_RT failed", child_id);
        if (room_node_created_ && child_id == dsr_room_id_)
            forget_room("insert_or_assign_edge_RT failed");
        return false;
    }

    // ── THE PROTO-ROOM RIDES ON THE SAME POSE ─────────────────────────────────────────────────────
    // Its frame is a CONSTANT transform of this room's (T_room_proto_), so the robot's pose in it is that
    // constant composed with this very estimate, and its covariance is this one rotated into its axes
    // (theta is unchanged by a fixed rotation). Same timestamp, same writer: the two edges can never
    // disagree about when or where the robot was.
    if (child_override == 0 and proto_room_id_ != 0)
    {
        if (not G_->get_node(proto_room_id_).has_value())
        {
            qWarning() << "[room][proto] proto-room node" << proto_room_id_ << "vanished — forgetting it";
            proto_room_id_ = 0;
        }
        else
        {
            const Eigen::Affine2f T_proto_room = T_room_proto_.inverse();
            Eigen::Matrix3f A = Eigen::Matrix3f::Identity();
            A.topLeftCorner<2, 2>() = T_proto_room.linear();
            // From the INTERNAL pose: T_room_proto_ is the crossing proto in the internal frame. Same blocks, same publish shape.
            std::vector<RtTail> tail_proto;
            if (tail_int != nullptr) tail_proto = map_tail(*tail_int, T_proto_room, A);
            write_robot_room_rt(T_proto_room * robot_pose_int, A * covariance_int * A.transpose(), timestamp_ms,
                                proto_room_id_, tail_int != nullptr ? &tail_proto : nullptr);
        }
    }
    return true;
}

///////////////////////////////////////////////////////////////////////////////
// PROTO-ROOM — see the declaration in room_scene_graph.h and door_crossing.h for the model.
std::uint64_t RoomSceneGraph::room_of_node(std::uint64_t id) const
{
    for (int hop = 0; hop < 8 and id != 0; ++hop)
    {
        const auto n = G_->get_node(id);
        if (not n.has_value()) return 0;
        if (n->type() == "room") return id;
        std::uint64_t up = 0;
        for (const auto& e : G_->get_edges_to_id(id))
            if (e.type() == "RT") { up = e.from(); break; }
        id = up;
    }
    return 0;
}

// ★ LINK 5: THE OWNER DELETES ITS ROOM ONCE LTSM HAS ARCHIVED IT (exit_fact.h; user 2026-10-31). ltsm used to delete the
//   room left with its whole subtree — 133 nodes of three agents per pingpong8. Now it writes `exit` OLD_ROOM -> NEW_ROOM
//   once the room is in memory, and each owner lets its own nodes go. Ours are the room, its floor and its walls; the
//   other owners' nodes hang BELOW them (door <- wall <- floor <- room), so ours go only when none of theirs is left in
//   the subtree (they would lose the RT chain that tells them which room they were in). Deepest first, the room last;
//   the link-4 edge dies with it. Model: RoomTransitionExit.tla RC_Reap.
void RoomSceneGraph::reap_archived_rooms()
{
    for (const auto room : rc::exit_fact::archived_rooms(*G_))
    {
        if (room == dsr_room_id_) continue;   // never the room the robot is in
        std::vector<std::pair<std::uint64_t, int>> ours;   // id, depth
        bool foreign = false;
        std::vector<std::pair<std::uint64_t, int>> stack{{room, 0}};
        while (not stack.empty() and not foreign)
        {
            const auto [id, depth] = stack.back();
            stack.pop_back();
            const auto n = G_->get_node(id);
            if (not n.has_value()) continue;
            for (const auto& e : DSR::DSRGraph::get_node_edges_by_type(n.value(), "RT"))
            {
                const auto c = G_->get_node(e.to());
                if (not c.has_value() or c->type() == "robot" or c->type() == "root") continue;
                if (c->type() != "wall" and c->type() != "floor")
                {
                    foreign = true;
                    // ★DIAGNOSTIC (11-15, ltom_recall p1: room_1 never reaped, so ltsm withheld recall_room_1): who holds the room; once per change
                    static std::unordered_map<std::uint64_t, std::string> last_holder;
                    const std::string who = std::format("{} ({}) under {}", c->name(), c->type(), n->name());
                    if (auto [it, added] = last_holder.try_emplace(room, who); added or it->second != who)
                    {
                        it->second = who;
                        std::println("[room] archived room {} not reaped yet: a foreign node holds it: {}", room, who);
                    }
                    break;
                }
                ours.emplace_back(c->id(), depth + 1);
                stack.emplace_back(c->id(), depth + 1);
            }
        }
        if (foreign) continue;   // another owner has not let its nodes go yet: next update
        std::ranges::sort(ours, [](const auto& a, const auto& b) { return a.second > b.second; });
        for (const auto& [id, depth] : ours) G_->delete_node(id);
        const std::string name = G_->get_node(room).has_value() ? G_->get_node(room)->name() : std::string("<gone>");
        if (G_->delete_node(room))
            std::println("[room] {} deleted with its {} wall/floor node(s): archived by ltsm (link 4), nothing else under it",
                         name, ours.size());
    }
}

// Is a cross of one of THIS room's doors under way? The controller's link 0 (`interacting` robot -> door, exit_fact.h) from
// its passage's Cross step until it sees this agent's switch, or its link 1 on the door (Fable review 2026-10-31, B1). Was
// the controller's `executing` edge on door_concept's aff_<door>_cross, which died whenever door_concept withdrew the cross
// with the body in the doorway (crossing_window_mock.py: 1834/2000 seeds broke "odometry only in the doorway", this 0).
bool RoomSceneGraph::cross_executing() const
{
    if (dsr_robot_id_ == 0) return false;
    if (const auto d = rc::exit_fact::crossing_door(*G_, dsr_robot_id_); d.has_value() and room_of_node(*d) == dsr_room_id_)
        return true;
    std::vector<std::uint64_t> faces;
    for (const auto& ap : room_concept_->door_apertures())
        if (ap.id != 0 and room_of_node(ap.id) == dsr_room_id_) faces.push_back(ap.id);
    return rc::exit_fact::crossed_through(*G_, faces).has_value();
}

void RoomSceneGraph::step_proto_room(const rc::RoomConcept::UpdateResult& res)
{
    if (!G_ or !room_node_created_ or dsr_robot_id_ == 0)
    {
        room_concept_->set_crossing(false);
        room_concept_->set_transition_open(false);
        return;
    }
    const bool crossing = cross_executing();
    room_concept_->set_crossing(crossing);
    room_concept_->set_transition_open(crossing or rc::exit_fact::entered_through(*G_, dsr_room_id_).has_value());
    reap_archived_rooms();
    // ONE ROW PER UPDATE, WHATEVER PATH THE IMPL TAKES. The run is driven by hand and nobody is
    // reading the terminal, so a branch that returns early must still say so in the file — otherwise
    // "the agent stopped" and "the code returned somewhere I forgot to log" look the same afterwards.
    ProtoRow row;
    if (reanchor_this_update_)
        row.event = "reanchor";
    if (startup_proto_)
        row.reason = startup_reason_.empty() ? std::string("startup") : startup_reason_;
    // ★A room is crossed OUT of whether or not its survey has promoted it (user 2026-10-30; spec R2 "a provisional room
    //  left before recognition decides is archived as a new room"). recog_proto11 leg 2: room_2, entered 30 s earlier and
    //  still surveying, was left back through its entry door; with this step gated on promotion the crossing was never
    //  seen, the robot stood in room_1 localised in room_2 for good, and the recall of room_1 behind that door went unused.
    //  The entry door IS a door of the unpromoted room (door_concept's face of the crossed hole), and the outline the
    //  crossing needs for the door's outward side is the confirmed free-space ring the survey publishes (below).
    //  Safe because the switch keys on the controller's crossing fact (link 1), never on where the pose says the body is.
    if (params_->PROTO_ROOM_ENABLED)
        step_proto_room_impl(res, row);
    if (not startup_event_.empty())
        row.event = row.event.empty() ? startup_event_ : row.event + "+" + startup_event_;
    write_proto_row(res, row);
    startup_event_.clear();
    reanchor_this_update_ = false;
}

void RoomSceneGraph::step_proto_room_impl(const rc::RoomConcept::UpdateResult& res, ProtoRow& row)
{

    // ★ THE LOCALISER'S ESTIMATE, NOT THE PUBLISHED ONE (Task R1b). The publisher's clamp folds its backlog into the
    //   published σ (rtD1g2: 0.03 → 1.9–4.3 m in 200 ms with the robot paused in the doorway), which drove p_past to
    //   ½ and outside_prob 1 → 0.2: the crossing evidence destroyed by publication lag, not by pose uncertainty.
    const Eigen::Vector2f xy = res.estimate_valid ? Eigen::Vector2f(res.estimate_pose.translation())
                                                  : Eigen::Vector2f(res.robot_pose.translation());
    const Eigen::Matrix2f cov_xy = (res.estimate_valid ? res.estimate_covariance : res.covariance).topLeftCorner<2, 2>();
    // Half the larger body dimension: the doorway term (body front at the mouth) and the post-birth outside test.
    const float r_body = 0.5f * std::max(params_->ROBOT_WIDTH, params_->ROBOT_LENGTH);

    // ── After birth: how far outside are we? Only the crossed line matters now — the robot may walk
    //    anywhere in the new space, so the aperture-span term no longer applies.
    if (proto_room_id_ != 0)
    {
        // ★ ABSORB ANY GAUGE MOVE FIRST. When the new room's polygon closes the estimator re-anchors the
        //   internal frame once and rewrites every internal quantity into it. T_room_proto_ and the two
        //   aperture quantities below are expressed in that frame, so they must move with it — otherwise
        //   the published proto frame teleports (what this design exists to prevent) AND the crossing
        //   geometry silently starts measuring from the wrong place.
        // (Consumed once per update by absorb_reanchor, at the top of update(), which also moves the
        //  start-up proto's frame; the event column is set by step_proto_room.)
        const float sig_s = std::sqrt(proto_n_out_.dot(cov_xy * proto_n_out_) + 1e-8f);
        const float s = (xy - proto_centre_).dot(proto_n_out_);
        room_concept_->set_outside_prob(rc::crossing::phi((s - r_body) / sig_s));
        row.door  = proto_door_;
        row.s     = s;
        row.sig_s = sig_s;
        row.p_past = rc::crossing::phi((s - r_body) / sig_s);
        return;
    }

    // ── Before birth: the best crossing over this room's open apertures.
    const auto apertures = room_concept_->door_apertures();
    // The room's outline in the INTERNAL frame (the one xy and the apertures are in). A room still being surveyed has no
    // derived polygon until its walls close; its outline is then the free-space ring it publishes (published frame).
    auto polygon = room_concept_->nominal_room_polygon();
    if (polygon.size() < 3 and fs_published_.size() >= 3)
    {
        const Eigen::Affine2f T_int_pub = internal_from_published();
        polygon.clear();
        for (const auto& v : fs_published_) polygon.push_back(T_int_pub * v);
    }
    const auto room_of = [this](std::uint64_t id) { return room_of_node(id); };
    // ★ ONLY THIS ROOM'S DOORS CAN TAKE THE ROBOT OUT OF IT (2026-10-12): a door belongs to the room its RT chain hangs
    //   from (try19: room_2's door_33, re-read from room_1's frame, "crossed" again 100 ms after re-entry).
    const float sigma_wall = room_concept_->params.wall_map.publish_corner_sigma;
    std::vector<std::uint64_t> faces;
    float p_in_doorway = 0.f;   // max over this room's apertures — see the outside_prob note below
    for (const auto& ap : apertures)
    {
        if (room_of(ap.id) != dsr_room_id_) continue;
        faces.push_back(ap.id);
        if (const auto c = rc::crossing::evaluate(ap, polygon, xy, cov_xy, r_body, sigma_wall); c.valid)
        {
            const float p_open = ap.p_open < 0.f ? 0.5f : std::clamp(ap.p_open, 0.f, 1.f);
            p_in_doorway = std::max(p_in_doorway,
                                    p_open * c.p_span * rc::crossing::phi((c.s + r_body) / std::max(c.sig_s, 1e-4f)));
        }
    }
    // ★ IN THE DOORWAY, NOT ONLY PAST IT (2026-10-18). This tells the rival belief how far the room still owes the scan
    //   an explanation: once the body's FRONT reaches the mouth the sensor already sees mostly the next room (try58 leg 3:
    //   a rival hit P ½ in the doorway and the pose jumped the pose 4.32 m). Over EVERY aperture of this room.
    room_concept_->set_outside_prob(p_in_doorway);
    row.n_apert = static_cast<int>(apertures.size());

    // ★ THE CROSSING IS A FACT, NOT A GUESS (spec 2026-10-29 Revision 3, link 2 of the `exit` chain, common/room_transition/
    //   exit_fact.h). The controller drives the body through the hole in its own frame and writes `exit` ROBOT -> OLD_FACE
    //   once the body is through (link 1). This agent switches rooms on that edge and nothing else: no passage
    //   probability, no path memory, no birth threshold. Six 10-30 failures were all an agent re-deciding from room-frame
    //   geometry what the robot had already done (pingpong2: the leaf re-judged mid-crossing).
    const auto crossed = rc::exit_fact::crossed_through(*G_, faces);
    if (not crossed.has_value())
        return;
    const auto ap_it = std::ranges::find(apertures, crossed->face, &rc::DoorAperture::id);
    if (ap_it == apertures.end())
        return;   // the face is this room's but door_concept offers no aperture for it this frame: next frame
    const rc::DoorAperture* best_ap = &*ap_it;
    // The crossed opening's geometry, for the new room's frame and the passage hand-over. The outward side comes from this
    // room's outline (robust to the pose); with no outline yet, from the side the body is on — it is through.
    rc::crossing::Crossing best = rc::crossing::evaluate(*best_ap, polygon, xy, cov_xy, r_body, sigma_wall);
    if (not best.valid)
    {
        const Eigen::Vector2f ab = best_ap->b - best_ap->a;
        if (ab.squaredNorm() <= 0.f) return;
        best.tangent = ab.normalized();
        best.centre  = 0.5f * (best_ap->a + best_ap->b);
        const Eigen::Vector2f perp(-best.tangent.y(), best.tangent.x());
        best.n_out  = perp.dot(xy - best.centre) >= 0.f ? perp : Eigen::Vector2f(-perp);
        best.s      = (xy - best.centre).dot(best.n_out);
        best.u      = (xy - best.centre).dot(best.tangent);
        best.sig_s  = std::sqrt(std::max(0.f, best.n_out.dot(cov_xy * best.n_out)));
        best.sig_t  = std::sqrt(std::max(0.f, best.tangent.dot(cov_xy * best.tangent)));
        best.span_w = ab.norm();
        best.valid  = true;
    }
    row.door    = best_ap->name;
    row.p_open  = best_ap->p_open;
    row.p_past  = best.p_past;
    row.p_span  = best.p_span;
    row.p_geom  = best.p_geom;
    row.p_cross = 1.f;   // the fact
    row.s       = best.s;
    row.u       = best.u;
    row.sig_s   = best.sig_s;
    row.sig_t   = best.sig_t;
    row.span_w  = best.span_w;

    // ── Birth. Frame = the crossed aperture, frozen: x along a→b, +y outward.
    //    Right-handed: tangent × n_out must be +z, otherwise flip the tangent (the aperture's a/b order is
    //    whatever door_concept's yaw made it, and a left-handed frame would mirror everything in it).
    //    (y = n_out is exactly perpendicular to a→b — see crossing::outward_normal — so T is orthonormal.)
    const Eigen::Affine2f T = rc::crossing::proto_frame(best);

    // Name: room_<k>, one past the highest room_<k> in the graph. The first room is room_1 (see
    // dsr_create_room_and_reparent), so the first proto is room_2 and the sequence never collides —
    // including against a graph left over from before the rename, where the first room is plain "room":
    // it carries no digits, the scan skips it, and k lands on 2 all the same.
    std::uint64_t k = 1;
    for (const auto& r : G_->get_nodes_by_type("room"))
        if (const std::string_view nm = r.name(); nm.starts_with("room_"))
        {
            std::uint64_t v = 0;
            const auto digits = nm.substr(5);
            if (std::from_chars(digits.data(), digits.data() + digits.size(), v).ec == std::errc{})
                k = std::max(k, v);
        }
    // ★ …AND ONE PAST EVERY room_<k> EVER ISSUED (2026-10-19, three-room world). A room left behind is moved out of the
    //   live graph into ltsm's memory, which this agent cannot see; scanning the live graph alone named the room behind
    //   door_1 `room_2` again while the L-shaped room_2 behind door_2 sat in memory, and ltsm — which identifies a
    //   remembered room by its name — took the new room for the L room and drew it behind the wrong door. The mark is
    //   persisted because ltsm's memory is: a script that wipes ltsm_memory.json removes etc/room_name_hwm.txt too.
    k = std::max(k, room_name_hwm());
    ++k;
    std::string name = "room_" + std::to_string(k);
    // ★ A REMEMBERED ROOM KEEPS ITS NAME (2026-10-12, return to room 1). ltsm_agent posts, under each door whose other
    //   side it remembers, a recall of that room; crossing such a door re-creates THAT room (same name, same frame,
    //   remembered outline) instead of surveying a new one. Only if the name is free in the live graph.
    // The room behind the face is the one the controller PREDICTED when the cross started (link 1's room_id: the recall it
    // resolved the leg with; 0 = a new room). The recall supplies that room's name, frame and outline.
    std::optional<Recall> recall;
    if (crossed->predicted_room_id != 0)
    {
        recall = find_recall(*best_ap);
        if (not recall.has_value() or recall->room_index != crossed->predicted_room_id)
        {
            qWarning().noquote() << QString("[room][exit] %1 crossed toward remembered room id %2, but no recall of it hangs "
                                            "under the door now — entering a NEW room")
                                        .arg(QString::fromStdString(best_ap->name)).arg(crossed->predicted_room_id);
            recall.reset();
        }
    }
    if (recall.has_value())
    {
        bool taken = false;
        for (const auto& r : G_->get_nodes_by_type("room")) taken = taken or r.name() == recall->name;
        if (not taken and recall->room_index > 0) { name = recall->name; k = recall->room_index; }
    }

    DSR::Node proto = DSR::Node::create<room_node_type>(name);
    G_->add_or_modify_attrib_local<room_id_att>(proto, k);
    // No delimiting polygon: nothing is known about this room's extent yet, and an absent attribute says
    // so. (An empty or invented polygon would be read as a room — the controller plans against whatever
    // it is handed.)
    if (const auto rn = G_->get_node(dsr_room_id_); rn.has_value())
    {
        if (const auto h = G_->get_attrib_by_name<room_height_att>(rn.value()); h.has_value())
            G_->add_or_modify_attrib_local<room_height_att>(proto, h.value());
        if (const auto l = G_->get_attrib_by_name<level_att>(rn.value()); l.has_value())
            G_->add_or_modify_attrib_local<level_att>(proto, l.value());
        G_->add_or_modify_attrib_local<pos_x_att>(proto, G_->get_attrib_by_name<pos_x_att>(rn.value()).value_or(0.f) + 250.f);
        G_->add_or_modify_attrib_local<pos_y_att>(proto, G_->get_attrib_by_name<pos_y_att>(rn.value()).value_or(0.f));
    }
    // ★ THE MOUTH POSE (Task M, 2026-10-23): this proto's frame IS the mouth of the opening it was born through, and
    //   only this agent knows that pose exactly (and its covariance, from door_concept's aperture sigma). It is
    //   published on the proto room node itself with the existing pose attributes -- translation [x y 0], rotation
    //   [0 0 yaw], 6x6 covariance -- expressed in the OLD room's PUBLISHED frame (the room that owns the crossed aperture,
    //   frozen from here on: `best` is INTERNAL, write_mouth composes it with T_pub_int_, still the old room's here, 2026-11-08). Not an RT edge: rooms hang off the robot, and a room-to-room RT edge would close a
    //   loop in the tree every transform query walks. A node attribute survives promotion (which removes only the
    //   proto self-edge), so ltsm still finds it at eviction and can set T(new<-old) = inverse(mouth) with no
    //   door-recess nuisance. No covariance is written when door_concept stated no sigma.
    // (node-level overload of the RT attribute names, sources of the covariance, frame room: see proto_mouth.h)
    rc::crossing::write_mouth(*G_, proto, best, best_ap->sigma_along, room_concept_->params.wall_map.publish_corner_sigma,
                              static_cast<std::uint64_t>(dsr_room_id_), T_pub_int_);
    G_->add_or_modify_attrib_local<parent_att>(proto, dsr_robot_id_);
    rc::provenance::stamp_creation(*G_, proto);
    const auto id = G_->insert_node(proto);
    if (id.has_value())
        note_room_name_issued(k);
    if (not id.has_value())
    {
        qWarning() << "[room][proto] failed to insert proto-room node" << QString::fromStdString(name);
        return;
    }
    // The `proto` self-edge: identity unresolved. Promotion (ltsm_agent's decision) removes it, same id.
    if (not G_->insert_or_assign_edge(DSR::Edge::create<proto_edge_type>(id.value(), id.value())))
        qWarning() << "[room][proto] could not write the proto self-edge on" << QString::fromStdString(name);
    // Link 2: `exit` OLD_FACE -> NEW_ROOM. door_concept makes the new room's face of the hole on it (link 3).
    if (not rc::exit_fact::write_entered(*G_, best_ap->id, id.value()))
        qWarning() << "[room][exit] could not write link 2 (exit" << QString::fromStdString(best_ap->name) << "->"
                   << QString::fromStdString(name) << ")";

    proto_room_id_ = id.value();
    T_room_proto_  = T;
    proto_centre_  = best.centre;
    proto_n_out_   = best.n_out;
    proto_door_    = best_ap->name;
    row.event      = "born";
    // Terminal gets one line per one-shot transition and nothing else — the run is driven by hand and
    // the numbers are in tmp/proto_room.csv, which is the record meant to be read.
    qInfo().noquote() << QString("[room][proto] %1 BORN through %2 — see tmp/proto_room.csv")
                             .arg(QString::fromStdString(name)).arg(QString::fromStdString(best_ap->name));
    qInfo().noquote() << QString("[room][exit] link 1 on %1 (predicted room id %2) -> link 2 written: entered %3 (%4)")
                             .arg(QString::fromStdString(best_ap->name)).arg(crossed->predicted_room_id)
                             .arg(QString::fromStdString(name)).arg(recall.has_value() ? "remembered" : "new");
    // ── THE HAND-OVER, IN THIS ORDER ────────────────────────────────────────────────────────────────
    // 1. Stamp the room's RT edge while it still holds the last pose that was true of it. Do it BEFORE
    //    retiring, so the mark and the last honest pose belong to the same edge state.
    mark_room_rt_not_current();
    // ★ A SECOND START-UP (2026-10-11, docs/superpowers/plans/2026-10-11-cross-door-into-adjacent-room.md, Phase 1).
    //   Out of a room this agent surveyed itself, the new space is learnt by the SAME machinery that learnt the first
    //   one — free-space accumulator, layout pool, explorer, MDL promotion, refiner — which all live on the start-up
    //   path. The branch below this one only re-opened the wall map, which no longer produces the room (the map layout
    //   does), and kept the old room's adopted layout in force, so the new room was never estimated.
    //   The room left behind keeps its node, polygon and walls exactly as promoted: nothing edits it from here on.
    //   Out of a GIVEN room (MapMode given/last) as well: the room left behind is the surveyed layout, the new one is
    //   learnt the same way (2026-10-11). The branch below is kept only for a fleet without the start-up survey.
    last_crossing_ = best;
    last_crossing_p_open_ = best_ap->p_open;
    last_crossing_door_id_ = best_ap->id;
    last_crossing_heading_ = std::atan2((res.estimate_valid ? res.estimate_pose : res.robot_pose).linear()(1, 0),
                                        (res.estimate_valid ? res.estimate_pose : res.robot_pose).linear()(0, 0));
    last_crossing_sig_heading_ = std::sqrt(std::max(0.f, (res.estimate_valid ? res.estimate_covariance : res.covariance)(2, 2)));
    if (params_->STARTUP_PROTO_ENABLED)
    {
        rearm_after_crossing(id.value(), name, best_ap->name,
                             recall.has_value() and recall->name == name ? recall : std::nullopt);
        return;
    }
    // 2. From here the proto-room is the primary child (see write_robot_room_rt).
    room_rt_retired_ = true;
    // 3. And the agent goes back to estimating. This is the point of the whole path: crossing a doorway
    //    and losing the pose look identical from inside a room — SDF misfit up, pose degraded — so the
    //    agent must not try to relocalise its way out of a room it is no longer in. Entering SEARCHING
    //    turns the map-guided checks off because there is no map, not because a flag says so.
    room_concept_->begin_room_estimation("crossed " + best_ap->name + " (exit fact)");
    trigger_layout_();
    // The RT edge follows on this frame's pose write (write_robot_room_rt), which runs right after this.
}

///////////////////////////////////////////////////////////////////////////////
// tmp/proto_room.csv — see the ProtoRow comment in the header for the contract.
namespace
{
    /// The only free-text field in the row is a door name, which comes from another agent. One comma in
    /// it would shift every column after it silently — the reader would parse, and be wrong. Names have
    /// never contained one; this costs nothing and removes the possibility rather than relying on that.
    std::string csv_safe(const std::string& v)
    {
        if (v.find_first_of(",\"\n\r") == std::string::npos)
            return v;
        std::string out = v;
        std::ranges::replace_if(out, [](char c) { return c == ',' or c == '"' or c == '\n' or c == '\r'; }, '_');
        return out;
    }
}   // namespace

void RoomSceneGraph::write_proto_row(const rc::RoomConcept::UpdateResult& res, const ProtoRow& row)
{
    if (not proto_csv_.is_open())
    {
        ::mkdir("tmp", 0755);
        proto_csv_.open("tmp/proto_room.csv", std::ios::out | std::ios::trunc);
        if (not proto_csv_)
        {
            static bool said = false;
            if (not said) { said = true; qWarning() << "[room][proto] cannot open tmp/proto_room.csv —"
                                                    << "this run will leave no record."; }
            return;
        }
        // ⚠ LC_NUMERIC. Qt calls setlocale(LC_ALL, "") and these machines run es_ES.UTF-8, where the
        // decimal separator is a COMMA — which in a CSV is the field separator. The C++ stream locale
        // is independent of the C one and stays "C", but imbue it explicitly rather than rely on
        // nobody ever calling std::locale::global. See CLAUDE.md.
        proto_csv_.imbue(std::locale::classic());
        proto_csv_ << "ts_ms,wall_ms,event,x,y,theta,sig_x,sig_y,sig_theta,"
                      "n_apert,door,p_open,p_past,p_span,p_geom,p_cross,birth_prob,"
                      "s,u,sig_s,sig_t,span_w,outside_prob,"
                      "proto_id,retired,estimating,searching,map_ready,"
                      "sdf_mse,pred_sdf_median,misfit_raw,misfit_weighted,iters,cond,diverged,"
                      "proto_x,proto_y,proto_theta,"
                      // ── start-up proto (2026-10-09). gauge_* = T_pub_int_ (internal → published): it must
                      //    be EXACTLY constant except on a `reanchor` row, where it absorbs the move. fs_* =
                      //    the confirmed-free-space ring last published. plan_* = the layout explorer's last
                      //    decision, target in the PUBLISHED frame; plan_why is never empty once it has run.
                      "startup,promoted,reason,fs_verts,fs_area,fs_free_cells,gauge_x,gauge_y,gauge_theta,"
                      "plan_why,plan_tx,plan_ty,plan_gain,plan_cands,plan_with_gain,plan_unknowns\n";
    }

    const Eigen::Vector2f xy = res.robot_pose.translation();
    const Eigen::Matrix2f R  = res.robot_pose.linear();
    const float theta = std::atan2(R(1, 0), R(0, 0));
    const float op    = room_concept_->outside_prob();
    // ★ THE SAME EXPRESSION RECOVERY USES, not a re-derivation of it. This column exists to audit that
    //   branch, and a column that computes the quantity its own way cannot refute the code it audits.
    const float misfit_raw = std::max(res.sdf_mse, res.pred_sdf_median);

    const Eigen::Vector2f pt = T_room_proto_.translation();
    const float p_theta = std::atan2(T_room_proto_.linear()(1, 0), T_room_proto_.linear()(0, 0));

    proto_csv_ << res.timestamp_ms << ','
               << QDateTime::currentMSecsSinceEpoch() << ','
               << row.event << ','
               << xy.x() << ',' << xy.y() << ',' << theta << ','
               << std::sqrt(res.covariance(0, 0)) << ',' << std::sqrt(res.covariance(1, 1)) << ','
               << std::sqrt(res.covariance(2, 2)) << ','
               << row.n_apert << ',' << csv_safe(row.door) << ','
               << row.p_open << ',' << row.p_past << ',' << row.p_span << ','
               << row.p_geom << ',' << row.p_cross << ',' << params_->PROTO_ROOM_BIRTH_PROB << ','
               << row.s << ',' << row.u << ',' << row.sig_s << ',' << row.sig_t << ','
               << row.span_w << ',' << op << ','
               << proto_room_id_ << ',' << (room_rt_retired_ ? 1 : 0) << ','
               << (room_concept_->estimating() ? 1 : 0) << ',' << (room_concept_->searching() ? 1 : 0) << ','
               << (room_concept_->map_ready() ? 1 : 0) << ','
               << res.sdf_mse << ',' << res.pred_sdf_median << ','
               << misfit_raw << ',' << misfit_raw * (1.f - op) << ','
               << res.iterations_used << ',' << res.condition_number << ','
               << (res.diverged ? 1 : 0) << ','
               << pt.x() << ',' << pt.y() << ',' << p_theta << ',';
    {
        const Eigen::Vector2f gt = T_pub_int_.translation();
        const float g_theta = std::atan2(T_pub_int_.linear()(1, 0), T_pub_int_.linear()(0, 0));
        const float fs_area = fs_published_.size() >= 3 ? rc::freespace::signed_area(fs_published_) : ProtoRow::NA;
        const auto& pl = layout_last_plan_;
        const Eigen::Vector2f ptgt = T_pub_int_ * pl.target;
        proto_csv_ << (startup_proto_ ? 1 : 0) << ',' << (startup_promoted_ ? 1 : 0) << ','
                   << csv_safe(row.reason) << ',' << fs_published_.size() << ',' << fs_area << ','
                   << (free_space_ ? free_space_->free_cells() : 0L) << ','
                   << gt.x() << ',' << gt.y() << ',' << g_theta << ','
                   << csv_safe(pl.why) << ','
                   << (pl.ok ? ptgt.x() : ProtoRow::NA) << ',' << (pl.ok ? ptgt.y() : ProtoRow::NA) << ','
                   << (pl.ok ? pl.gain : ProtoRow::NA) << ',' << pl.candidates << ',' << pl.with_gain << ','
                   << pl.unknowns << '\n';
    }
    // Flushed every row on purpose: the interesting run is the one that ends in a crash or a kill, and
    // a buffered tail is exactly the part that would be missing. ~20 Hz of one short line is nothing.
    proto_csv_.flush();
}

///////////////////////////////////////////////////////////////////////////////
// Retire this agent's robot→room RT edge: `valid = false`, written exactly once.
// ⚠ THE WRITE-BACK HAZARD IS REAL HERE AND IS ACCEPTED ON PURPOSE. get_edge → add attribute →
// insert_or_assign_edge re-publishes the edge's rt_timestamps / rt_head_index ring as of the fetch,
// which is why the twist attributes above are written BEFORE the timestamped RT write and never after.
// This call is safe from that only because it is the LAST write this edge will ever receive: nothing
// re-publishes a ring state that no future write will correct. If a caller ever un-retires an edge,
// this stops being true — re-stamp `valid = true` through the same path and write the ring after it.
void RoomSceneGraph::mark_room_rt_not_current()
{
    if (!G_ or dsr_robot_id_ == 0 or dsr_room_id_ == 0)
        return;
    auto edge = G_->get_edge(dsr_robot_id_, dsr_room_id_, "RT");
    if (not edge.has_value())
    {
        qWarning() << "[room][proto] no robot->room RT edge to retire (robot=" << dsr_robot_id_
                   << "room=" << dsr_room_id_ << ") — consumers will see it age instead.";
        return;
    }
    G_->add_or_modify_attrib_local<valid_att>(edge.value(), false);
    if (not G_->insert_or_assign_edge(edge.value()))
    {
        qWarning() << "[room][proto] could not stamp valid=false on the robot->room RT edge;"
                   << "it will go stale unmarked.";
        return;
    }
    qInfo() << "[room][proto] robot->room RT RETIRED (valid=false).";
}

///////////////////////////////////////////////////////////////////////////////
// ── START-UP PROTO-ROOM + THE PUBLISHED GAUGE (2026-10-09) ───────────────────────────────────────────
// See the declarations in room_scene_graph.h and docs/superpowers/plans/2026-10-09-startup-proto-room-
// and-layout-explorer.md. Everything here runs on the LOCALISER thread (update() and its callees).
namespace
{
    std::int64_t steady_ms()
    {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    float angle_of(const Eigen::Affine2f& T) { return std::atan2(T.linear()(1, 0), T.linear()(0, 0)); }
    float wrap_pi(float a) { return std::atan2(std::sin(a), std::cos(a)); }
}   // namespace

void RoomSceneGraph::absorb_reanchor(const Eigen::Affine2f& int_now)
{
    // Nothing is published in a frame derived from the internal one: leave the hand-over pending (it is
    // a composition, so whoever needs it later still gets the whole move).
    if (not pub_gauge_frozen_ and proto_room_id_ == 0)
        return;
    Eigen::Affine2f T_new_old;
    if (not room_concept_->take_pending_reanchor(T_new_old))
        return;
    // ★ WAS THE ROBOT RE-EXPRESSED WITH THE MAP? (2026-10-09) The absorb below assumes the re-anchor moved the
    //   robot's internal pose by T_new_old. Live, an early re-anchor (one update after the start-up proto's
    //   birth) rotated the MAP by 105 deg while the internal robot pose stayed at (0, 0, 0); absorbing it anyway
    //   published the robot rotated 105 deg against reality, and the controller drove AWAY from every target
    //   (0.5 -> 5.5 m) into a wall. The robot's own continuity decides: whichever hypothesis — re-expressed
    //   (int_now ~ T_new_old * last) or untouched (int_now ~ last) — explains the current internal pose better
    //   is the one the frames follow. Untouched => nothing the published frame derives from moved: absorb nothing.
    if (have_last_int_pose_)
    {
        const auto mismatch = [](const Eigen::Affine2f& a, const Eigen::Affine2f& b)
        {
            const Eigen::Affine2f d = a.inverse() * b;
            return d.translation().norm() + 1.0f * std::abs(std::atan2(d.linear()(1, 0), d.linear()(0, 0)));   // m + 1 m/rad
        };
        const float e_moved = mismatch(int_now, T_new_old * last_int_pose_);
        const float e_kept  = mismatch(int_now, last_int_pose_);
        if (e_kept < e_moved)
        {
            qWarning().noquote() << QString("[room][gauge] estimator re-anchor NOT absorbed: the internal robot pose did "
                                            "not move with it (kept %1 vs moved %2); published frame unchanged.")
                                        .arg(e_kept, 0, 'f', 3).arg(e_moved, 0, 'f', 3);
            reanchor_this_update_ = true;
            return;
        }
    }
    // p_new = T_new_old · p_old. A frame published as T_pub_int (internal → published) must keep mapping
    // the SAME physical point to the same published coordinates: T_pub_int' = T_pub_int · T_new_old⁻¹.
    if (pub_gauge_frozen_)
    {
        std::scoped_lock lk(gauge_mutex_);
        T_pub_int_ = T_pub_int_ * T_new_old.inverse();
    }
    if (proto_room_id_ != 0)
    {
        T_room_proto_ = T_new_old * T_room_proto_;
        proto_centre_ = T_new_old * proto_centre_;
        proto_n_out_  = (T_new_old.linear() * proto_n_out_).normalized();
    }
    // Everything this class holds in the internal frame moves with it.
    if (layout_target_.has_value())
    {
        *layout_target_ = T_new_old * *layout_target_;
        layout_yaw_ = wrap_pi(layout_yaw_ + angle_of(T_new_old));
    }
    for (auto& [c, until] : layout_refused_)
        c = T_new_old * c;
    if (not std::isnan(armed_tx_))
    {
        const Eigen::Vector2f a = T_new_old * Eigen::Vector2f(armed_tx_, armed_ty_);
        armed_tx_ = a.x(); armed_ty_ = a.y();
    }
    reanchor_this_update_ = true;
    qInfo().noquote() << QString("[room][gauge] estimator re-anchor ABSORBED: internal frame moved by (%1, %2) m, %3 deg; "
                                 "the published room frame did not move (gauge_* columns in tmp/proto_room.csv).")
                             .arg(T_new_old.translation().x(), 0, 'f', 3).arg(T_new_old.translation().y(), 0, 'f', 3)
                             .arg(angle_of(T_new_old) * 180.f / static_cast<float>(M_PI), 0, 'f', 2);
}

std::vector<float> RoomSceneGraph::polygon_cov_attr(const std::vector<Eigen::Vector2f>& written, const Eigen::Affine2f& T) const
{
    const auto pc = room_concept_->nominal_room_polygon_with_cov();
    // Is `written` that polygon? Same vertex count, and each vertex where T puts it (1 mm: float round-off only).
    bool same = pc.verts.size() == written.size();
    for (std::size_t i = 0; same and i < written.size(); ++i)
        same = ((T * pc.verts[i]) - written[i]).norm() < 1e-3f;
    // (offset, angle) about the midpoint is invariant under the rigid T: no rotation to apply.
    auto C = same ? pc.edge_cov : rc::RoomConcept::edge_covariances(written, {}, pc.model_sigma);
    // After adoption the outline's statistical part is the refiner's per-edge information (prior from memory + this
    // visit's evidence), whole-room rotation projected out; the model term stays (outline_information.h).
    if (const auto I = outline_information(written, T); I.has_value())
    {
        C = rc::RoomConcept::edge_covariances(written, {}, pc.model_sigma);
        const auto S = rc::outline::covariance_without_rotation(written, *I);
        for (std::size_t i = 0; i < C.size() and i < S.size(); ++i)
            if (S[i].allFinite()) C[i] += S[i];
    }
    std::vector<float> out; out.reserve(3 * C.size());
    for (const auto& c : C) { out.push_back(c(0, 0)); out.push_back(0.5f * (c(0, 1) + c(1, 0))); out.push_back(c(1, 1)); }
    return out;
}

std::optional<std::vector<Eigen::Matrix2f>> RoomSceneGraph::outline_information(const std::vector<Eigen::Vector2f>& written,
                                                                                const Eigen::Affine2f& T) const
{
    const std::size_t n = outline_info_ring_.size();
    if (n < 3 or written.size() != n or outline_info_prior_.size() != n or outline_info_live_.size() != n) return std::nullopt;
    const Eigen::Affine2f T_w_pub = T * T_pub_int_.inverse();   // published → the written polygon's frame
    for (std::size_t i = 0; i < n; ++i)
        if (((T_w_pub * outline_info_ring_[i]) - written[i]).norm() >= 1e-3f) return std::nullopt;
    std::vector<Eigen::Matrix2f> I(n);
    for (std::size_t i = 0; i < n; ++i) I[i] = outline_info_prior_[i] + outline_info_live_[i];
    return I;
}

std::vector<float> RoomSceneGraph::polygon_info_attr(const std::vector<Eigen::Vector2f>& written, const Eigen::Affine2f& T) const
{
    const auto I = outline_information(written, T);
    return I.has_value() ? rc::outline::pack(*I) : std::vector<float>{};
}

void RoomSceneGraph::set_outline_prior(const std::vector<Eigen::Vector2f>& ring_mem, const std::vector<float>& packed_info)
{
    // The information is per edge and frame-invariant (offset, angle about the midpoint), so it attaches to the ring as
    // PUBLISHED (the frame may be the crossed aperture's, not memory's) — provided it is the same ring, edge for edge.
    const auto ring_pub = published_polygon();
    bool same = ring_pub.size() == ring_mem.size() and packed_info.size() == 3 * ring_mem.size();
    for (std::size_t i = 0; same and i < ring_mem.size(); ++i)
    {
        const std::size_t j = (i + 1) % ring_mem.size();
        same = std::abs((ring_pub[j] - ring_pub[i]).norm() - (ring_mem[j] - ring_mem[i]).norm()) < 1e-2f;
    }
    if (not same and not packed_info.empty())
        qWarning().noquote() << QString("[room][outline-info] the remembered information does not match the adopted ring "
                                        "(%1 vs %2 vertices, or edge lengths differ): dropped, model term until this visit's evidence")
                                    .arg(ring_mem.size()).arg(ring_pub.size());
    outline_info_ring_ = ring_pub;
    outline_info_prior_ = same ? rc::outline::unpack(packed_info)
                               : std::vector<Eigen::Matrix2f>(ring_pub.size(), Eigen::Matrix2f::Zero());
    outline_info_live_.assign(ring_pub.size(), Eigen::Matrix2f::Zero());
    std::size_t seen = 0;
    for (const auto& m : outline_info_prior_) seen += m(0, 0) > 0.f ? 1 : 0;
    qWarning().noquote() << QString("[room][outline-info] prior from memory: %1 of %2 edges carry information%3")   // visible: qInfo is suppressed
                             .arg(seen).arg(ring_pub.size())
                             .arg(packed_info.empty() ? " (memory stored none: model term until this visit's evidence)" : "");
}

std::vector<Eigen::Vector2f> RoomSceneGraph::published_polygon() const
{
    auto poly = room_concept_->nominal_room_polygon();
    for (auto& v : poly)
        v = T_pub_int_ * v;
    return poly;
}

void RoomSceneGraph::forget_room(const char* why)
{
    abandon_proposal_fit("the room node vanished");
    if (startup_proto_)
        qWarning() << "[room][startup-proto] room state reset (" << why << ") while"
                   << (startup_promoted_ ? "the promoted start-up room" : "the start-up proto-room")
                   << "was this agent's room; its frozen frame is released.";
    room_node_created_ = false;
    dsr_room_id_ = 0;
    publish_room_name();
    affordance_manager_.reset();
    stable_frames_ = 0; stability_.reset();
    published_polygon_verts_ = 0;
    startup_proto_ = startup_promoted_ = false;
    layout_pool_.clear();
    pool_regions_.clear();
    fs_scans_ = fs_outline_scans_ = layout_finished_scans_ = 0;
    unfound_openings_.clear();   // the hypotheses belong to the room they were cut in
    left_rooms_.clear();
    left_polys_int_.clear();
    layout_finished_ = false;
    cam_cover_.reset();
    camera_finished_ = layout_plan_camera_ = false;
    camera_visits0_ = -1;
    pub_gauge_frozen_ = false;
    {
        std::scoped_lock lk(gauge_mutex_);
        T_pub_int_ = Eigen::Affine2f::Identity();
    }
    free_space_.reset();
    fs_published_.clear();
    fs_free_ring_.clear();
    layout_visits_ = 0;
    layout_target_.reset();
    layout_refused_.clear();
}

bool RoomSceneGraph::sweep_foreign_rooms()
{
    if (params_->PRESERVE_BOOTSTRAP_ROOM or not G_)
        return false;
    bool any = false;
    for (const auto& r : G_->get_nodes_by_type("room"))
    {
        if (r.id() == dsr_room_id_ or r.id() == proto_room_id_ or std::ranges::contains(left_rooms_, r.id()))
            continue;
        // A room this agent did not make while its start-up proto is the room: a leftover of a crashed or
        // SIGKILLed run that synced in after the start-up sweep (CLAUDE.md "Stopping an agent"). Left in
        // place it would WIN rc::room::current_room (rule 2 beats rule 3) and every consumer would anchor
        // to a dead room. room_concept owns the room_* subtree, so reaping it is this agent's job.
        // Only this agent's intentions (by name): another agent's under the leftover room is its owner's to
        // remove (trace S2).
        for (const auto& e : G_->get_node_edges_by_type(r, "has_intention"))
            if (const auto c = G_->get_node(e.to()); c.has_value() and std::ranges::contains(kOwnIntentions, c->name()))
                G_->delete_node(e.to());
        qWarning() << "[room][startup-proto] deleting LEFTOVER room node" << QString::fromStdString(r.name())
                   << r.id() << "— it synced in after the start-up sweep and would out-rank the start-up proto";
        G_->delete_node(r);
        any = true;
    }
    return any;
}

void RoomSceneGraph::resolve_lidar_origin()
{
    if (lidar_origin_resolved_ or not G_ or not rt_api_ or dsr_robot_id_ == 0)
        return;
    // The beams start at the helios, not at the robot origin (ROBOT_GEOMETRY.md: 15.5 cm behind it). Walk
    // the RT chain helios → … → robot node and keep the translation. Read once; the mount does not move.
    auto node = G_->get_node(params_->LIDAR_HELIOS_NAME);
    Eigen::Affine3d T = Eigen::Affine3d::Identity();
    bool ok = node.has_value();
    for (int depth = 0; ok and depth < 8 and node->id() != dsr_robot_id_; ++depth)
    {
        const auto rt = rt_api_->get_RT_pose_from_parent(node.value());
        const auto parent = G_->get_attrib_by_name<parent_att>(node.value());
        if (not rt.has_value() or not parent.has_value()) { ok = false; break; }
        T = Eigen::Affine3d(rt->matrix()) * T;
        node = G_->get_node(parent.value());
        ok = node.has_value();
    }
    ok = ok and node->id() == dsr_robot_id_;
    if (ok)
    {
        lidar_origin_ = T.translation().head<2>().cast<float>();
        lidar_origin_resolved_ = true;
        qInfo() << "[room][startup-proto] free-space beams start at the helios: (" << lidar_origin_.x() << ","
                << lidar_origin_.y() << ") m in the robot frame";
    }
    else if (++lidar_origin_tries_ == 20)
    {
        lidar_origin_resolved_ = true;   // stop asking; the erosion margin absorbs the offset
        qWarning() << "[room][startup-proto] could not walk" << QString::fromStdString(params_->LIDAR_HELIOS_NAME)
                   << "-> robot in the RT tree; free-space beams start at the robot origin (the erosion"
                   << "margin absorbs a mount offset of a few cm)";
    }
}

bool RoomSceneGraph::birth_startup_proto(const rc::RoomConcept::UpdateResult& res, std::string& why)
{
    (void) res;
    if (not G_ or not rt_api_) { why = "no_graph"; return false; }
    if (dsr_robot_id_ == 0 or not G_->get_node(dsr_robot_id_).has_value())
        check_init_graph_is_valid();
    if (dsr_robot_id_ == 0) { why = "no_robot_node"; return false; }

    // ★THE START-UP SWEEP MUST PRECEDE THE BIRTH. A leftover room would out-rank the proto in
    // rc::room::current_room (rule 2 beats rule 3), so two rooms would be resolved at once — consumers on
    // the dead one, this agent on the proto. specificworker_startup already swept once; a leftover that
    // synced in later is swept here and the birth waits for the next update.
    if (const auto rooms = G_->get_nodes_by_type("room"); not rooms.empty())
    {
        if (params_->PRESERVE_BOOTSTRAP_ROOM)
        {
            why = "bootstrap_room_preserved";
            return false;
        }
        qWarning() << "[room][startup-proto]" << static_cast<int>(rooms.size())
                   << "room node(s) already in the graph at start-up — sweeping them before the proto is born";
        cleanup_room_graph_nodes();
        why = "swept_leftover_rooms";
        return false;
    }

    DSR::Node node = DSR::Node::create<room_node_type>("room_1");
    G_->add_or_modify_attrib_local<room_id_att>(node, static_cast<std::uint64_t>(1));
    const bool measured = room_concept_->measured_ceiling() > 1.5f;
    const float ceiling = measured ? room_concept_->measured_ceiling() : params_->room_height;
    G_->add_or_modify_attrib_local<room_height_att>(node, ceiling);
    G_->add_or_modify_attrib_local<room_height_sigma_att>(node, measured ? room_concept_->measured_ceiling_sigma() : 0.f);
    published_room_height_ = ceiling;
    // No delimiting polygon yet: an absent attribute says "nothing confirmed", and the controller waits
    // for it. The first ring of confirmed free space is written within PublishPeriodMs.
    rc::provenance::stamp_creation(*G_, node);
    const auto id = G_->insert_node(node);
    if (not id.has_value()) { why = "insert_failed"; return false; }
    if (not G_->insert_or_assign_edge(DSR::Edge::create<proto_edge_type>(id.value(), id.value())))
    {
        // Without the edge it would read as a SURVEYED room with no polygon — refuse rather than lie.
        G_->delete_node(id.value());
        why = "proto_edge_failed";
        return false;
    }
    arm_startup_proto(id.value(), Eigen::Affine2f::Identity());   // the frame = the internal frame NOW = the initial pose
    startup_event_  = "startup_born";
    trigger_layout_();
    qInfo().noquote() << QString("[room][startup-proto] room_1 BORN as a PROTO-ROOM (id %1): frame = the robot's "
                                 "initial pose, frozen; polygon = confirmed free space eroded by %2 m; afford_room "
                                 "driven by the layout explorer until the layout is publishable. See tmp/proto_room.csv.")
                             .arg(id.value()).arg(startup_erode_m(), 0, 'f', 2);
    return true;
}

// The highest room_<k> this agent has ever issued, read once from kRoomNameHwmFile (0 when absent or unreadable).
std::uint64_t RoomSceneGraph::room_name_hwm()
{
    if (not room_name_hwm_loaded_)
    {
        room_name_hwm_loaded_ = true;
        if (std::ifstream f(kRoomNameHwmFile); f)
        {
            std::string line;
            std::getline(f, line);
            std::uint64_t v = 0;
            if (std::from_chars(line.data(), line.data() + line.size(), v).ec == std::errc{})
                room_name_hwm_ = v;
        }
    }
    return room_name_hwm_;
}

void RoomSceneGraph::note_room_name_issued(std::uint64_t k)
{
    if (k <= room_name_hwm()) return;
    room_name_hwm_ = k;
    if (std::ofstream f(kRoomNameHwmFile, std::ios::trunc); f)
    {
        f.imbue(std::locale::classic());
        f << k << '\n';
    }
}

std::optional<RoomSceneGraph::Recall> RoomSceneGraph::find_recall(const rc::DoorAperture& ap) const
{
    if (ap.id == 0) return std::nullopt;
    for (const auto& n : G_->get_nodes_by_type("metaconcept"))
    {
        if (G_->get_attrib_by_name<object_subtype_att>(n).value_or(std::string{}) != "room_recall") continue;
        if (G_->get_attrib_by_name<parent_att>(n).value_or(0) != ap.id) continue;
        const auto e  = G_->get_edge(ap.id, n.id(), "RT");
        const auto px = G_->get_attrib_by_name<delimiting_polygon_x_att>(n);
        const auto py = G_->get_attrib_by_name<delimiting_polygon_y_att>(n);
        if (not e.has_value() or not px.has_value() or not py.has_value()) continue;
        const auto t = G_->get_attrib_by_name<rt_translation_att>(e.value());
        const auto r = G_->get_attrib_by_name<rt_rotation_euler_xyz_att>(e.value());
        if (not t.has_value() or not r.has_value() or t->get().size() < 2 or r->get().size() < 3) continue;
        const auto& xs = px->get(); const auto& ys = py->get();
        if (xs.size() < 3 or xs.size() != ys.size()) continue;
        Recall rc_;
        rc_.name = n.name().starts_with("recall_") ? n.name().substr(7) : n.name();
        rc_.room_index = static_cast<std::uint64_t>(G_->get_attrib_by_name<room_id_att>(n).value_or(0));
        if (const auto ep = G_->get_attrib_by_name<room_explored_p_att>(n); ep.has_value()) rc_.explored_p = ep.value();
        if (const auto pi = G_->get_attrib_by_name<delimiting_polygon_info_att>(n); pi.has_value()) rc_.info = pi->get();
        for (std::size_t i = 0; i < xs.size(); ++i) rc_.poly_pub.emplace_back(xs[i], ys[i]);
        // door <- recalled room, planar part of the RT edge (yaw from the rotated x axis, robust to Euler aliasing).
        const auto& rv = r->get();
        const Eigen::Matrix3f R = (Eigen::AngleAxisf(rv[2], Eigen::Vector3f::UnitZ()) *
                                   Eigen::AngleAxisf(rv[1], Eigen::Vector3f::UnitY()) *
                                   Eigen::AngleAxisf(rv[0], Eigen::Vector3f::UnitX())).toRotationMatrix();
        Eigen::Affine2f T_door_recall = Eigen::Affine2f::Identity();
        T_door_recall.linear() = Eigen::Rotation2Df(std::atan2(R(1, 0), R(0, 0))).toRotationMatrix();
        T_door_recall.translation() = Eigen::Vector2f(t->get()[0], t->get()[1]);
        // ★ THE DOORWAY IS THE ROOMS' ONE ATTACHING POINT (spec 2026-10-31-door-attachment-and-layout, D1/D2). A FACE is a
        //   door node's pose in its own room, turned by π if needed so that +y points INTO that room — decided locally:
        //   the point half the door's width along +y must lie inside that room's own outline. The two faces of one doorway
        //   are then a half-turn apart, ALWAYS, and the recalled room is placed by the exact composition
        //       T_int_recall = F_live · Rπ · F_mem⁻¹
        //   No centroid test, no flip guessed from where the outline lands (pingpong16: room_2 drawn mirrored inside room_1;
        //   pingpong19: the old flip fired on every recall because door frames follow their WALL's winding).
        const float half_w = 0.5f * (ap.b - ap.a).norm();
        // F_live: the live door node's pose in the current room (its RT chain), in the INTERNAL frame.
        const auto rn = G_->get_node(dsr_room_id_);
        if (not rn.has_value()) continue;
        auto ie = G_->get_inner_eigen_api();   // fresh instance: empty ts==0 cache, nothing to go stale
        // ★ THE LIVE FACE FROM THE ANCHOR WHEN THERE IS ONE (2026-11-01, user "Go"; pingpong36/37: placed via the door NODE the
        //   recalled room landed 0.13-0.25 m off sideways and, in room_1's narrow corridor stub, that misfit took a rival to
        //   P 0.5 in two frames and the relocaliser jumped). door_concept's interaction anchor `<door>@robot` is the same opening
        //   measured in the ROBOT frame (wall, then hole: 1-2 cm, ~1 deg), and the graph composes it as room <- robot <- anchor,
        //   so the robot's own pose estimate cancels out of the placement: the robot's pose in the recalled room is the
        //   recalled face composed with the anchor's measured robot-to-door relation. Same axes as the node (x along the wall);
        //   face() below turns it +y into this room. The node is the fallback.
        auto Tr = ie->get_transformation_matrix(rn->name(), ap.name + "@robot");   // T(room <- anchor) = room <- robot <- anchor
        const bool from_anchor = Tr.has_value();
        if (not from_anchor) Tr = ie->get_transformation_matrix(rn->name(), ap.name);   // T(room <- door), published frame
        if (not Tr.has_value()) continue;
        std::println("[room][recall] {} via {}: the live face from the {}", rc_.name, ap.name, from_anchor ? "ANCHOR (robot frame)" : "door node");
        Eigen::Affine2f T_pub_door = Eigen::Affine2f::Identity();
        T_pub_door.translation() = Eigen::Vector2f(static_cast<float>(Tr->translation().x()), static_cast<float>(Tr->translation().y()));
        T_pub_door.linear() = Eigen::Rotation2Df(static_cast<float>(std::atan2((*Tr)(1, 0), (*Tr)(0, 0)))).toRotationMatrix();
        auto here = room_concept_->nominal_room_polygon();   // internal frame
        if (here.size() < 3 and fs_published_.size() >= 3)
        {
            here.clear();
            for (const auto& v : fs_published_) here.push_back(internal_from_published() * v);
        }
        const Eigen::Affine2f T_int_door = rc::door_face::face(internal_from_published() * T_pub_door, here, half_w);
        // F_mem: the remembered room's own face of this doorway, in its frame (ltsm's recall RT is face <- room).
        const Eigen::Affine2f F_mem = rc::door_face::face(T_door_recall.inverse(), rc_.poly_pub, half_w);
        rc_.T_int_recall = rc::door_face::attach(T_int_door, F_mem);
        // A composition that lays the recalled outline over the current room is a wrong face pairing: refused, logged.
        {
            Eigen::Vector2f c_rec = Eigen::Vector2f::Zero();
            for (const auto& q : rc_.poly_pub) c_rec += q;
            c_rec = rc_.T_int_recall * Eigen::Vector2f(c_rec / static_cast<float>(std::max<std::size_t>(1, rc_.poly_pub.size())));
            if (here.size() >= 3 and rc::door_face::inside(here, c_rec))
            {
                std::println("[room][recall] {} via {}: the door composition lays its outline over THIS room (centroid "
                             "({:+.2f},{:+.2f}) inside) — a wrong face pairing; refused, entering as a new room", rc_.name, ap.name,
                             c_rec.x(), c_rec.y());
                continue;
            }
        }
        // ★ DIAGNOSTIC (pingpong16 leg 3: the recalled room_2 placed ~4.6 m into room_1): every factor of the placement.
        {
            const auto yaw = [](const Eigen::Affine2f& A) { return std::atan2(A.linear()(1, 0), A.linear()(0, 0)) * 57.29578f; };
            std::println("{}", std::format(
                "[room][recall] {} via {}: T_door_recall ({:+.3f},{:+.3f}) {:+.1f} deg | T_int_door ({:+.3f},{:+.3f}) {:+.1f} deg "
                "[a ({:+.3f},{:+.3f}) b ({:+.3f},{:+.3f})] | T_int_recall ({:+.3f},{:+.3f}) {:+.1f} deg",
                rc_.name, ap.name, T_door_recall.translation().x(), T_door_recall.translation().y(), yaw(T_door_recall),
                T_int_door.translation().x(), T_int_door.translation().y(), yaw(T_int_door), ap.a.x(), ap.a.y(), ap.b.x(), ap.b.y(),
                rc_.T_int_recall.translation().x(), rc_.T_int_recall.translation().y(), yaw(rc_.T_int_recall)));
        }
        return rc_;
    }
    return std::nullopt;
}

void RoomSceneGraph::rearm_after_crossing(std::uint64_t new_room_id, const std::string& new_name,
                                          const std::string& door, const std::optional<Recall>& recall)
{
    abandon_proposal_fit("the robot crossed out of P");   // before begin_room_estimation below re-arms the estimator
    remember_camera_cover();   // the room left keeps what its cameras saw: a re-entry resumes it (camera_coverage.h)
    // The proto frame (the crossed aperture: x along it, +y into the new room) becomes the new room's PUBLISHED frame,
    // exactly as the robot's initial pose was the first room's. T_room_proto_ is that frame in the internal one.
    const std::uint64_t left_id = dsr_room_id_;
    if (left_id != 0) left_rooms_.push_back(left_id);   // (0: the provisional room was already discarded) sweep_foreign_rooms must not reap it while the new room is surveyed
    // ROOMS DO NOT OVERLAP: the room left behind is known space, not the new room's. Its outline (internal frame, read
    // before begin_room_estimation releases it) is excluded from the new room's free-space map (FreeSpacePolygon::
    // set_exclusion) — what the LiDAR sees of it back through the open doorway is not floor to promote.
    // FLAGGED (geometric contradiction, MAP of inside vs outside): an EARLIER left outline that holds most of the robot's
    // position posterior is not a different room — rooms do not overlap, and the robot is standing in it. Excluded, it
    // blinded the raster to the floor under the robot (a parked robot adds no free space => no polygon => 'NO WORLD'
    // for ever; recog_try2, room_2 re-entered from its other side). THE ROOM JUST LEFT IS TESTED TOO (clean16, 2026-11-09): the
    // robot 0.5 m inside the outline it "left" through a phantom door. Excluded by identity, it left the raster no floor to call
    // its own, for ever. The same MAP test as above, no threshold: exclude_left_room pushes it first.
    if (auto poly = room_concept_->nominal_room_polygon(); have_last_int_pose_)
    {
        if (const auto n = rc::freespace::exclude_left_room(left_polys_int_, std::move(poly), last_int_pose_.translation(),
                                                            last_int_cov_.topLeftCorner<2, 2>()); n > 0)
            qWarning() << "[room][startup-proto] dropped" << n << "left-room outline(s) from the exclusion: most of the"
                       << "pose posterior at (" << last_int_pose_.translation().x() << "," << last_int_pose_.translation().y()
                       << ") lies inside them, so they are this room, not another";
    }
    else if (poly.size() >= 3)
        left_polys_int_.push_back(std::move(poly));
    // This agent's intentions (afford_room, afford_calib) are ONE node each and move with the agent's room: the
    // affordance manager re-hangs them from the new room on its next publish (parent + has_intention), but never
    // removes the old room's edge, which left afford_room with two parents — a link between the rooms that means
    // nothing. Cut them here; the left room offers nothing any more.
    if (const auto left = G_->get_node(left_id); left.has_value())
        for (const auto& e : G_->get_node_edges_by_type(left.value(), "has_intention"))
            G_->delete_edge(left_id, e.to(), "has_intention");
    // …and hang them from the new room NOW. The manager re-hangs only on a publish, and it never publishes while the
    // node is claimed: a claim held across the crossing (its target in the left room's frame) left afford_room
    // under no room at all, and nothing was offered in the room entered (live try24, re-entered room_1). The claim
    // itself is on a pose of the room left behind, so it is released too — the consumer re-selects in this frame.
    for (const char* intention : kOwnIntentions)
        if (auto n = G_->get_node(intention); n.has_value())
        {
            G_->add_or_modify_attrib_local<parent_att>(n.value(), new_room_id);
            G_->update_node(n.value());
            if (not G_->get_edge(new_room_id, n->id(), "has_intention").has_value())
                G_->insert_or_assign_edge(DSR::Edge::create<has_intention_edge_type>(new_room_id, n->id()));
        }
    affordance_manager_.release_execution_claim(G_);
    // the first afford_room in a NEW room entered: its centre (dsr_update_entry_relocalisation). Not in a room ltsm RECALLED
    // (user 2026-11-01: "if the room is known, recalled from ltsm, do not activate room affordances").
    entry_pose_ref_.close_room();   // the room left is the reference for "the pose is as good as typical"
    entry_reloc_ = not recall.has_value();
    entry_reloc_target_pub_.reset();
    // the relocalisation ends on ITS claim's answer (entry_reloc.h): drop any completion still pending from the room left behind
    if (entry_reloc_) (void)affordance_manager_.consume_completion_event();
    // A remembered room comes back in ITS OWN frame (the one memory holds), placed through the crossed door.
    const Eigen::Affine2f T_pub_int = recall.has_value() ? recall->T_int_recall.inverse() : T_room_proto_.inverse();
    std::vector<Eigen::Vector2f> recall_int;
    if (recall.has_value())
    {
        for (const auto& v : recall->poly_pub) recall_int.push_back(recall->T_int_recall * v);
        // Re-entering a room this agent left: its outline is NOT excluded space any more. A left outline whose
        // centroid lies inside the recalled one is this same room (geometric identity, not a tolerance).
        std::erase_if(left_polys_int_, [&](const std::vector<Eigen::Vector2f>& poly)
        {
            Eigen::Vector2f c = Eigen::Vector2f::Zero();
            for (const auto& v : poly) c += v;
            c /= static_cast<float>(std::max<std::size_t>(1, poly.size()));
            bool in = false;
            for (std::size_t i = 0, j = recall_int.size() - 1; i < recall_int.size(); j = i++)
                if (((recall_int[i].y() > c.y()) != (recall_int[j].y() > c.y())) and
                    (c.x() < (recall_int[j].x() - recall_int[i].x()) * (c.y() - recall_int[i].y()) /
                                 (recall_int[j].y() - recall_int[i].y()) + recall_int[i].x()))
                    in = not in;
            return in;
        });
    }
    proto_room_id_   = 0;          // not a crossing proto any more: the agent's own room, on the start-up path
    room_rt_retired_ = false;      // the RT goes to dsr_room_id_ (the new room) through the frozen-gauge branch
    // The estimator first: off the old room's given layout and back to plain SLAM on the SAME scan map (the pose stays
    // continuous through the doorway; the map simply grows into the new room).
    room_concept_->begin_room_estimation("crossed " + door + " (exit fact)");
    arm_startup_proto(new_room_id, T_pub_int);
    startup_event_ = "crossing_born";
    trigger_layout_();
    // ── THE NEW ROOM CARRIES THE DOOR IT WAS ENTERED BY (spec 2026-10-31 room-crossing v4, amendment 1; user) ─────────
    // The opening just crossed, as this agent measured it (internal frame, continuous through the doorway), is handed to
    // the localiser for EVERY crossing — new room or recalled. rc::reloc::seated_doors adds it to the room's door list
    // until door_concept's face of the doorway (same door id) replaces its geometry, so the returns looking back through
    // it into the room left are "the next room" for the tracker's weights AND for the free-space map
    // (filter_through_door) from the first frame after the switch. It was handed over for a RECALLED room only; a new
    // room's door list stayed empty until door_concept wrote its face. After begin_room_estimation, which clears it.
    // It also tempers the misfit while the body is in the passage and anchors the relocaliser's prior (Task R1b).
    {
        rc::passage::Passage pg;
        pg.centre = last_crossing_.centre;   pg.n_in  = last_crossing_.n_out;   pg.tangent = last_crossing_.tangent;
        pg.width  = last_crossing_.span_w;   pg.p_open = last_crossing_p_open_;
        pg.r_body = 0.5f * std::max(params_->ROBOT_WIDTH, params_->ROBOT_LENGTH);
        pg.body_w = params_->ROBOT_WIDTH;    pg.body_l = params_->ROBOT_LENGTH;
        pg.sig_s  = last_crossing_.sig_s;    pg.sig_t  = last_crossing_.sig_t;
        pg.s      = last_crossing_.s;        pg.u      = last_crossing_.u;
        pg.door_id = last_crossing_door_id_;
        pg.heading = last_crossing_heading_;  pg.sig_heading = last_crossing_sig_heading_;   // forward or backing through
        room_concept_->note_passage_handover(pg);
    }
    // A re-entry is not surveyed: the recall below adopts the remembered outline in this same call.
    if (not recall.has_value() or recall_int.size() < 3)
        qInfo().noquote() << QString("[room][startup-proto] %1 BORN through %2 as a PROTO-ROOM (id %3): frame = the crossed "
                                     "aperture, frozen; estimated by the start-up survey like the first room. Room %4 is left "
                                     "as promoted (RT retired, polygon and walls untouched).")
                                 .arg(QString::fromStdString(new_name)).arg(QString::fromStdString(door))
                                 .arg(new_room_id).arg(left_id);

    // ── RE-ENTRY: THE REMEMBERED OUTLINE IS THE HYPOTHESIS ─────────────────────────────────────────────────────────
    // Adopted as the GIVEN room at once (the same transition a promotion makes): the pose is solved against its SDF
    // from the next frame, which is what tests it — a wrong recall shows as a misfit the localiser cannot explain.
    // ⚠ v1: no automatic fall-back to a survey on a misfit yet.
    if (recall.has_value() and recall_int.size() >= 3)
    {
        room_concept_->set_map_layout(recall_int);
        room_concept_->adopt_map_layout_as_given();
        std::string reason;
        promote_startup_proto(reason, true);
        recalled_visit_ = true;   // the remembered outline is not re-refined on this visit: see step_layout_refiner
        set_outline_prior(recall->poly_pub, recall->info);   // its per-edge information from memory (outline_information.h)
        note_recall_memory(*recall);   // P(explored) starts from what memory restored (room_explored.h)
        startup_event_ = "recalled";
        qInfo().noquote() << QString("[room][recall] %1 RE-ENTERED through %2 (node id %3): remembered outline (%4 vertices) "
                                     "adopted in its own frame (promotion: %5) — localising against it, not surveying. "
                                     "Room %6 is left as promoted.")
                                 .arg(QString::fromStdString(new_name)).arg(QString::fromStdString(door))
                                 .arg(new_room_id).arg(recall->poly_pub.size()).arg(QString::fromStdString(reason))
                                 .arg(left_id);
    }
}

float RoomSceneGraph::startup_erode_m() const
{
    return params_->STARTUP_PROTO_ERODE_M >= 0.f ? params_->STARTUP_PROTO_ERODE_M
                                                 : 0.5f * std::max(params_->ROBOT_WIDTH, params_->ROBOT_LENGTH);
}

void RoomSceneGraph::reset_free_space(const Eigen::Affine2f& T_pub_int)
{
    // The free-space accumulator and everything read from it are in the PUBLISHED frame: a new published frame (a room
    // born, or a provisional room adopted as a remembered one) starts them again.
    rc::freespace::Params fp;
    fp.cell      = params_->STARTUP_PROTO_CELL;
    fp.half_span = params_->STARTUP_PROTO_HALF_SPAN;
    fp.erode_m   = startup_erode_m();
    fp.max_verts = params_->STARTUP_PROTO_MAX_VERTS;
    free_space_.emplace(fp);
    if (not left_polys_int_.empty())   // the rooms this agent has left, in this room's published frame
    {
        std::vector<std::vector<Eigen::Vector2f>> excl;
        for (const auto& poly : left_polys_int_)
        {
            auto& e = excl.emplace_back();
            for (const auto& v : poly) e.push_back(T_pub_int * v);
        }
        free_space_->set_exclusion(std::move(excl));
    }
    fs_published_.clear();
    fs_free_ring_.clear();
    pose_hist_.clear();
}

void RoomSceneGraph::arm_startup_proto(std::uint64_t room_id, const Eigen::Affine2f& T_pub_int)
{
    // Everything the start-up survey owns, set for a room that has just been born with no polygon: the agent's
    // room, the frozen published frame, a fresh free-space accumulator and an explorer with no history. Shared by
    // the first room (birth_startup_proto) and every room entered through a door after it (rearm_after_crossing).
    dsr_room_id_       = room_id;
    publish_room_name();
    published_is_lost_.reset();   // a new room node: `is_lost` is written on it afresh
    room_node_created_ = true;
    stable_frames_     = 0; stability_.reset();
    published_polygon_verts_ = 0;
    startup_proto_     = true;
    startup_promoted_  = false;
    recalled_visit_    = false;
    outline_info_ring_.clear(); outline_info_prior_.clear(); outline_info_live_.clear();
    explored_.reset();          // a re-entry restores its memory (note_recall_memory) after this
    layout_pool_.clear();
    pool_regions_.clear();
    fs_scans_ = fs_outline_scans_ = layout_finished_scans_ = 0;
    unfound_openings_.clear();   // the hypotheses belong to the room they were cut in
    layout_finished_   = false;
    cam_cover_.reset();          // a new room: its boundary has been shown to no camera yet (camera_coverage.h)
    camera_finished_    = false;
    camera_visits0_     = -1;
    camera_narrow_warned_ = false;
    layout_plan_camera_ = false;
    pub_gauge_frozen_  = true;
    {
        std::scoped_lock lk(gauge_mutex_);
        T_pub_int_ = T_pub_int;
    }
    {   // [dbg-newroom] the new published frame
        const auto& L = T_pub_int.linear();
        qWarning().noquote() << QString("[dbg-newroom] proto birth: T_pub_int t (%1,%2) yaw %3")
            .arg(T_pub_int.translation().x(), 0, 'f', 3).arg(T_pub_int.translation().y(), 0, 'f', 3)
            .arg(std::atan2(L(1, 0), L(0, 0)), 0, 'f', 3);
    }
    if (Eigen::Affine2f stale; room_concept_->take_pending_reanchor(stale))
        qWarning() << "[room][startup-proto] discarded a re-anchor pending from before the birth (it moved a"
                   << "frame nobody had published)";
    reset_free_space(T_pub_int);
    layout_visits_ = 0;
    fs_last_ms_ = 0;
    layout_target_.reset();
    layout_refused_.clear();
    layout_plan_ms_ = 0;
    layout_last_plan_ = {};
    refiner_ = rc::refine::LayoutRefiner{refiner_.params()};   // no edits carried over from another room
    refine_contested_.clear();
    refine_last_ms_ = 0;
    learnt_layout_path_.clear();                                // one learnt-layout file per room
    startup_reason_ = "born";
    room_concept_->set_freeze_internal_frame(true);   // no internal re-anchor while the proto owns the frame
}

void RoomSceneGraph::step_startup_proto(const rc::RoomConcept::UpdateResult& res, std::string& reason)
{
    // ★ THE ROOM LEFT IS FROZEN WHILE ONE OF ITS DOORS IS CROSSED (spec 2026-10-31 room-crossing v4, step 4; user): no
    //   scan, footprint, layout or promotion while the controller's link 0 is up (crossing(), the same signal that
    //   puts the pose on odometry only). With the body in the doorway the scan is mostly the next room; the door filter
    //   takes the rays through the opening, and this takes everything else the doorway view could add.
    if (room_concept_->crossing()) { reason = "frozen_crossing"; return; }
    // ★ PROMOTION = the layout is publishable AND the explorer has nothing left worth visiting (2026-10-09).
    //   map_ready alone fired on the FIRST update of the first live run: one parked view made a 4-wall
    //   rectangle "publishable" that was ~8 x 9 m and rotated against the real walls (localiser sdf_med 0.21 m);
    //   every afford_room target then landed beyond the real walls, the controller repaired it 6 m and found no
    //   path. The explorer's `finished` (closed polygon AND nothing left to learn) is the bench's own stopping
    //   rule — the robot keeps working inside CONFIRMED free space until the layout has actually been surveyed.
    // With plain SLAM the promoted room is the MAP LAYOUT (room_concept's derived polygon while it drives), and the
    // pose stays plain SLAM's afterwards — so promotion needs that layout, not the wall map's map_ready.
    const bool layout_ready = room_concept_->plain_slam_driving() ? room_concept_->has_map_layout()
                                                                   : room_concept_->map_ready();
    // ★ ...AND THE OUTLINE PROMOTION ADOPTS IS DRAWN FROM THE EVIDENCE THAT SAID "FINISHED" (2026-11-12, clean52). The
    //   explorer judges `finished` on the raster as it stands at its plan (the newest scan); the pool's newest outline is
    //   from the last publish, up to STARTUP_PROTO_PUBLISH_MS older. clean52: the scan that showed the dead-end arm to
    //   DOOR_1 zeroed the gain, and promotion picked from outlines drawn before that scan — the arm was never in the
    //   pool. One stamp comparison, no threshold: until an outline drawn at or after the verdict's scan exists, the
    //   survey keeps accumulating and publishing (at most one publish period), then promotes on what it saw.
    const bool outline_current = not room_concept_->plain_slam_driving() or fs_outline_scans_ >= layout_finished_scans_;
    if (layout_ready and layout_finished_ and outline_current)
    {
        promote_startup_proto(reason);
        return;
    }
    if (not free_space_.has_value()) { reason = "no_accumulator"; return; }
    resolve_lidar_origin();

    // ── accumulate, every update: the beams of this scan, in the PUBLISHED (frozen) frame ────────────
    // Through the door-aperture filter first: a return seen through an open doorway is the NEXT room, and
    // one open door would otherwise pour the free region through it.
    const auto pts = room_concept_->filter_through_door(res.lidar_scan);
    const Eigen::Affine2f pose_pub = T_pub_int_ * res.robot_pose;
    std::vector<Eigen::Vector2f> ends;
    ends.reserve(pts.size());
    for (const auto& p : pts)
        if (p.allFinite())
            ends.push_back(pose_pub * p.head<2>());
    free_space_->add_scan(pose_pub * lidar_origin_, ends);
    ++fs_scans_;
    // the robot's own footprint is confirmed free — see FreeSpacePolygon::add_footprint. Radius = circumscribed
    // body radius PLUS the erosion the ring is cut back by: with the body alone (0.33 m) the eroded ring still
    // left the robot outside (0.05 m beyond the edge, as live); with + erode it sits ~0.2 m inside (scratch test
    // 2026-10-09). The extra band (~0.24 m round the body) is claimed free without being seen — accepted: the
    // controller's own LiDAR obstacle layer still guards it, and without it the controller cannot start at all.
    pose_hist_.emplace_back(res.timestamp_ms, pose_pub);
    while (pose_hist_.size() > 2 and pose_hist_.back().first - pose_hist_.front().first > 10000) pose_hist_.pop_front();
    stamp_low_obstacles();
    free_space_->add_footprint(pose_pub.translation(),
                               0.5f * std::hypot(params_->ROBOT_WIDTH, params_->ROBOT_LENGTH)
                               + free_space_->params().erode_m);
    reason = "accumulating";

    // ── publish, throttled ──────────────────────────────────────────────────────────────────────────
    const std::int64_t now = steady_ms();
    if (now - fs_last_ms_ < params_->STARTUP_PROTO_PUBLISH_MS)
        return;
    fs_last_ms_ = now;
    const bool swept = sweep_foreign_rooms();
    // ── WHICH BOUNDARY THE CONTROLLER GETS (2026-10-09) ─────────────────────────────────────────────────
    // The confirmed-free raster. ⚠ TRIED AND REVERTED the same evening: publishing the learnt LAYOUT once
    // map_ready — live the layout collapsed to a small tilted 4-vertex box while the robot drove, and the
    // controller planned inside it. The layout is not trustworthy as a boundary until promotion.
    if (auto fr = free_space_->polygon(pose_pub.translation()); not fr.empty())
        fs_free_ring_ = std::move(fr);
    std::vector<Eigen::Vector2f> ring;
    // ── THE ROOM AS THE SLAM MAP SHOWS IT (2026-10-09) ─────────────────────────────────────────────────────────
    // With plain SLAM owning the pose, the raster is a well-aligned occupancy map, and its Manhattan outline snapped
    // onto the measured walls IS the layout (offline vs Webots truth: IoU 0.957 on two live recordings). It replaces
    // the wall map's polygon, which on this apartment froze at its first-frame seed box. Fallback: the raw ring.
    if (room_concept_->plain_slam_driving())
        fs_outline_scans_ = fs_scans_;   // the outline below is drawn from the raster as of this scan (drawn or not)
    if (room_concept_->plain_slam_driving())
        if (auto lay = free_space_->manhattan_layout(pose_pub.translation(), 0.18f);   // 18 cm: offline 26-28 verts, IoU .954-.966 (12 cm kept 30-42 verts of small steps)
            lay.size() >= 4 and rc::freespace::point_in_polygon(pose_pub.translation(), lay))
        {
            // hand it to room_concept too (INTERNAL frame): viewer, published polygon, promotion, wall nodes
            const Eigen::Affine2f T_int_pub = T_pub_int_.inverse();
            std::vector<Eigen::Vector2f> lay_int; lay_int.reserve(lay.size());
            for (const auto& v : lay) lay_int.push_back(T_int_pub * v);
            room_concept_->set_map_layout(std::move(lay_int));
            // ── the candidate pool promotion chooses from (2026-10-11, campaign run 3) ──────────────────────────
            // The outline is redrawn from the raster every publish and, next to furniture standing off a wall
            // (kitchen worktops + wall cabinets 30 cm out), it FLIPS between the wall and the furniture front every
            // few seconds. Promotion used to freeze whichever was drawn last. Keep the distinct outlines; at
            // promotion every one is scored on the evidence accumulated by then (promote_startup_proto).
            // kLayoutPoolSize bounds memory/CPU (one minute of 1 Hz publishes), it is not a decision threshold.
            constexpr std::size_t kLayoutPoolSize = 60;
            std::erase(layout_pool_, lay);   // a repeat moves to the back: back() is always the latest outline
            layout_pool_.push_back(lay);
            if (layout_pool_.size() > kLayoutPoolSize) layout_pool_.pop_front();
            ring = std::move(lay);
        }
    if (ring.empty())
        ring = fs_free_ring_;
    if (ring.empty()) { reason = swept ? "swept_foreign_room+no_ring" : "no_ring"; return; }
    if (ring == fs_published_) { reason = swept ? "swept_foreign_room+ring_unchanged" : "ring_unchanged"; return; }
    auto rn = G_->get_node(dsr_room_id_);
    if (not rn.has_value()) { reason = "room_missing"; return; }
    std::vector<float> px, py;
    for (const auto& v : ring) { px.push_back(v.x()); py.push_back(v.y()); }
    rn->attrs()[delimiting_polygon_x_str.data()] = DSR::Attribute{px, 0, 0};
    rn->attrs()[delimiting_polygon_y_str.data()] = DSR::Attribute{py, 0, 0};
    G_->add_or_modify_attrib_local<delimiting_polygon_cov_att>(rn.value(), polygon_cov_attr(ring, T_pub_int_));
    if (not G_->update_node(rn.value())) { reason = "update_node_failed"; return; }
    const bool first = fs_published_.empty();
    fs_published_ = std::move(ring);
    {   // ── READINESS: layout stability = IoU(outline now, outline ~10 s ago), sampled on a 10 cm lattice ──
        ring_hist_.emplace_back(res.timestamp_ms, fs_published_);
        while (ring_hist_.size() > 2 and res.timestamp_ms - ring_hist_[1].first >= 10000) ring_hist_.pop_front();
        const auto& old = ring_hist_.front().second;
        if (res.timestamp_ms - ring_hist_.front().first >= 5000 and old.size() >= 3)
        {
            Eigen::Vector2f lo = fs_published_.front(), hi = lo;
            for (const auto* P : std::array<const std::vector<Eigen::Vector2f>*, 2>{&fs_published_, &old}) for (const auto& v : *P) { lo = lo.cwiseMin(v); hi = hi.cwiseMax(v); }
            long inter = 0, uni = 0;
            for (float x = lo.x(); x <= hi.x(); x += 0.1f)
                for (float y = lo.y(); y <= hi.y(); y += 0.1f)
                {
                    const Eigen::Vector2f q(x, y);
                    const bool a = rc::freespace::point_in_polygon(q, fs_published_), b = rc::freespace::point_in_polygon(q, old);
                    inter += (a and b); uni += (a or b);
                }
            readiness_stable_.store(uni > 0 ? static_cast<float>(inter) / static_cast<float>(uni) : 0.f,
                                    std::memory_order_relaxed);
        }
    }
    {   // every published outline, for grading against ground truth (published frame; ';' rows, "x,y" pairs)
        static std::ofstream lay_csv;
        if (not lay_csv.is_open())
        {
            lay_csv.open("tmp/map_layout.csv", std::ios::out | std::ios::trunc);
            lay_csv.imbue(std::locale::classic());
            lay_csv << "# ts_ms;plain_slam;verts\n";
        }
        if (lay_csv.is_open())
        {
            lay_csv << res.timestamp_ms << ';' << (room_concept_->plain_slam_driving() ? 1 : 0) << ';';
            for (const auto& v : fs_published_) lay_csv << v.x() << ',' << v.y() << ' ';
            lay_csv << '\n';
            lay_csv.flush();
        }
    }
    reason = swept ? "swept_foreign_room+ring_published" : "ring_published";
    if (first)
        qInfo() << "[room][startup-proto] first confirmed-free-space polygon published:"
                << static_cast<int>(fs_published_.size()) << "vertices," << rc::freespace::signed_area(fs_published_)
                << "m2 — the controller can plan from here";
    // ★REVIEW FOCUS 4: a held explorer target the new ring no longer contains is dropped NOW, before the
    // controller can answer OutsideRoom to it.
    if (layout_target_.has_value()
        and not rc::freespace::point_in_polygon(T_pub_int_ * *layout_target_, fs_published_))
    {
        rc::status::print("[layout] held target ({:.2f},{:.2f}) is no longer inside the confirmed-free polygon — "
                          "dropped, re-planning\n", layout_target_->x(), layout_target_->y());
        layout_target_.reset();
    }
}

// Low obstacles (counters, tables, chairs — below helios's scan plane) become MATTER in the free-space raster, each
// batch placed with the pose INTERPOLATED to its own capture stamp (the sweeps and the localiser are not simultaneous).
// A batch newer than the last pose waits for the next update; one older than the history is dropped.
void RoomSceneGraph::stamp_low_obstacles()
{
    if (not free_space_) return;
    for (auto& b : room_concept_->take_low_obstacles()) low_obs_pending_.push_back(std::move(b));
    std::deque<RoomConcept::LowObstacles> keep;
    for (auto& b : low_obs_pending_)
    {
        if (pose_hist_.size() < 2 or b.stamp_ms > pose_hist_.back().first) { keep.push_back(std::move(b)); continue; }
        if (b.stamp_ms < pose_hist_.front().first) { ++low_batches_too_old_; continue; }
        ++low_batches_stamped_;
        const auto hi = std::ranges::lower_bound(pose_hist_, b.stamp_ms, {}, &std::pair<std::int64_t, Eigen::Affine2f>::first);
        const auto lo = hi == pose_hist_.begin() ? hi : std::prev(hi);
        const float span = static_cast<float>(hi->first - lo->first);
        const float a = span > 0.f ? static_cast<float>(b.stamp_ms - lo->first) / span : 0.f;
        const Eigen::Vector2f t = (1.f - a) * lo->second.translation() + a * hi->second.translation();
        const float th0 = angle_of(lo->second), th = th0 + a * wrap_pi(angle_of(hi->second) - th0);
        Eigen::Affine2f T = Eigen::Affine2f::Identity();
        T.translate(t).rotate(th);
        for (auto& p : b.xy) p = T * p;
        free_space_->add_matter(b.xy);
    }
    low_obs_pending_ = std::move(keep);
    while (low_obs_pending_.size() > 16) low_obs_pending_.pop_front();
}

// ── PROMOTION ADOPTS THE MOST PROBABLE OUTLINE, NOT THE LATEST (2026-10-11) ─────────────────────────────────────
// Every outline the map produced in the last minute is a hypothesis about the same room; the evidence accumulated
// by promotion (the refiner's surface/free cells) decides among them by description length — the criterion the
// refiner judges its own edits by. Campaign run 3: the latest outline had the west and south walls on the kitchen
// furniture fronts (IoU .871) while the outline of t=0 and of several later publishes had them on the walls.
void RoomSceneGraph::adopt_most_probable_layout()
{
    if (not free_space_.has_value() or layout_pool_.empty()) return;
    const auto latest = published_polygon();
    if (latest.size() < 4) return;
    std::vector<Eigen::Vector2f> surf, fr, fo; std::vector<float> cs, cf;
    free_space_->evidence_cells(surf, fr, &cs, &cf, &fo);
    const std::vector<std::vector<Eigen::Vector2f>> cands(layout_pool_.begin(), layout_pool_.end());
    // the room's doorways (published frame): an adopted region never grows through one, as in the refiner
    std::vector<rc::refine::Doorway> doorways;
    for (const auto& d : room_concept_->door_apertures())
        doorways.push_back({.a = T_pub_int_ * d.a, .b = T_pub_int_ * d.b, .depth = d.half_depth});
    // ★ EDIT BY EDIT (layout_refiner.h adopt_from_pool, 2026-11-12): the whole-outline winner is only the start; every
    //   region another outline drew differently is judged on its own description length.
    const auto dl = refiner_.description_lengths(cands, latest, surf, fr, cs, cf, fo);
    const auto R = refiner_.adopt_from_pool(cands, latest, surf, fr, cs, cf, fo, doorways);
    pool_regions_ = R.regions;
    const auto best = static_cast<std::size_t>(std::ranges::distance(dl.begin(), std::ranges::min_element(dl)));
    {
        std::ofstream f("tmp/promotion_select.csv", std::ios::out | std::ios::trunc);
        f.imbue(std::locale::classic());
        f << "# idx;description_length_nats;chosen;verts\n";
        for (std::size_t i = 0; i < cands.size(); ++i)
        {
            f << i << ';' << dl[i] << ';' << (i == best ? 1 : 0) << ';';
            for (const auto& v : cands[i]) f << v.x() << ',' << v.y() << ' ';
            f << '\n';
        }
        for (const auto& e : R.edits) f << "# edit;" << e.kind << ";area_m2=" << e.value << ";gain=" << e.gain << '\n';
        f << "# adopted;";
        for (const auto& v : R.polygon) f << v.x() << ',' << v.y() << ' ';
        f << '\n';
    }
    qInfo().noquote() << QString("[room][startup-proto] promotion: whole-outline winner %1 of %2 (%3 nats, %4 verts), then "
                                 "%5 pool region edit(s) -> %6 verts, %7 m2; %8 near-miss region(s) kept for the refiner")
                         .arg(best).arg(cands.size()).arg(dl[best], 0, 'f', 1).arg(cands[best].size()).arg(R.edits.size())
                         .arg(R.polygon.size()).arg(std::abs(rc::freespace::signed_area(R.polygon)), 0, 'f', 2).arg(R.regions.size());
    if (R.polygon.size() < 4 or R.polygon == latest) return;
    const Eigen::Affine2f T_int_pub = T_pub_int_.inverse();
    std::vector<Eigen::Vector2f> lay_int; lay_int.reserve(R.polygon.size());
    for (const auto& v : R.polygon) lay_int.push_back(T_int_pub * v);
    room_concept_->set_map_layout(std::move(lay_int));
}

void RoomSceneGraph::cut_unfound_doorways(std::vector<Eigen::Vector2f>& polygon_pub)
{
    if (not free_space_.has_value()) return;
    std::vector<Eigen::Vector2f> surf, fr, fo; std::vector<float> cs, cf;
    free_space_->evidence_cells(surf, fr, &cs, &cf, &fo);
    auto R = rc::refine::explain_openings(refiner_, polygon_pub, surf, fr, cs, cf, {}, fo);
    if (R.openings.empty()) return;
    for (const auto& o : R.openings)
    {
        qInfo().noquote() << QString::fromStdString(std::format("[room][doorway] {:.1f} m2 beyond the neck ({:.2f},{:.2f})-({:.2f},{:.2f}), {:.2f} m wide, "
                                                                "is explained by a door ({:+.1f} nats): the outline is cut there and the door hypothesised",
                                                                o.cut_area, o.a.x(), o.a.y(), o.b.x(), o.b.y(), (o.a - o.b).norm(), o.score));
        unfound_openings_.push_back({.a = o.a, .b = o.b, .depth = 3.f * refiner_.params().cell});
    }
    polygon_pub = std::move(R.polygon);
    publish_doorway_hypotheses();
}

// One node, `room_doorways` (metaconcept, subtype doorway_hypotheses): parent = the room, delimiting_polygon_x/y = the openings' end points
// a0 b0 a1 b1 ... in the room frame. door_concept owns whatever door is born from one.
void RoomSceneGraph::publish_doorway_hypotheses()
{
    if (dsr_room_id_ == 0) return;
    std::vector<float> xs, ys;
    for (const auto& o : unfound_openings_) { xs.push_back(o.a.x()); ys.push_back(o.a.y()); xs.push_back(o.b.x()); ys.push_back(o.b.y()); }
    auto node = G_->get_node("room_doorways");
    if (node.has_value())
    {
        G_->add_or_modify_attrib_local<parent_att>(node.value(), dsr_room_id_);
        G_->add_or_modify_attrib_local<delimiting_polygon_x_att>(node.value(), std::move(xs));
        G_->add_or_modify_attrib_local<delimiting_polygon_y_att>(node.value(), std::move(ys));
        G_->update_node(node.value());
        return;
    }
    DSR::Node n;
    n.type("metaconcept");
    n.name("room_doorways");
    G_->add_or_modify_attrib_local<object_subtype_att>(n, std::string("doorway_hypotheses"));
    G_->add_or_modify_attrib_local<parent_att>(n, dsr_room_id_);
    G_->add_or_modify_attrib_local<level_att>(n, 4);
    G_->add_or_modify_attrib_local<pos_x_att>(n, 420.f);
    G_->add_or_modify_attrib_local<pos_y_att>(n, 240.f);
    G_->add_or_modify_attrib_local<delimiting_polygon_x_att>(n, std::move(xs));
    G_->add_or_modify_attrib_local<delimiting_polygon_y_att>(n, std::move(ys));
    G_->insert_node(n);
}

void RoomSceneGraph::promote_startup_proto(std::string& reason, bool recalled)
{
    // The re-anchor that came with map_ready was absorbed at the top of this update, so the learnt polygon
    // maps into the frozen frame here without a jump.
    if (room_concept_->plain_slam_driving())
        adopt_most_probable_layout();
    if (room_concept_->plain_slam_driving() and not recalled)
    {   // an unfound doorway is a hypothesis, not an extension of the room (doorway_necks.h, clean26)
        auto cut = published_polygon();
        const auto before = cut.size();
        cut_unfound_doorways(cut);
        if (cut.size() != before)
        {
            const Eigen::Affine2f T_int_pub = T_pub_int_.inverse();
            std::vector<Eigen::Vector2f> lay_int; lay_int.reserve(cut.size());
            for (const auto& v : cut) lay_int.push_back(T_int_pub * v);
            room_concept_->set_map_layout(std::move(lay_int));
        }
    }
    const auto poly_pub = published_polygon();
    if (poly_pub.size() < 3) { reason = "map_ready_but_no_polygon"; return; }
    auto rn = G_->get_node(dsr_room_id_);
    if (not rn.has_value()) { reason = "room_missing"; return; }
    std::vector<float> px, py;
    for (const auto& v : poly_pub) { px.push_back(v.x()); py.push_back(v.y()); }
    rn->attrs()[delimiting_polygon_x_str.data()] = DSR::Attribute{px, 0, 0};
    rn->attrs()[delimiting_polygon_y_str.data()] = DSR::Attribute{py, 0, 0};
    G_->add_or_modify_attrib_local<delimiting_polygon_cov_att>(rn.value(), polygon_cov_attr(poly_pub, T_pub_int_));
    if (not G_->update_node(rn.value())) { reason = "promote_update_failed"; return; }
    // PROMOTION IN PLACE: same node id, same frame, the `proto` self-edge removed. No identity question at
    // start-up (it is the robot's first room); ltsm_agent's identity authority concerns crossings.
    if (G_->get_edge(dsr_room_id_, dsr_room_id_, "proto").has_value() and not G_->delete_edge(dsr_room_id_, dsr_room_id_, "proto"))
        qWarning() << "[room][startup-proto] could not delete the proto self-edge on room" << dsr_room_id_
                   << "— consumers will keep reading it as a proto";
    startup_promoted_ = true;
    // ESTIMATING → LOCALIZING: the promoted map layout becomes room_concept's GIVEN room (its pre-existing
    // localisation branch takes the pose from here; plain SLAM stops).
    if (room_concept_->plain_slam_driving())
        room_concept_->adopt_map_layout_as_given();
    readiness_stable_.store(1.f, std::memory_order_relaxed);
    readiness_explore_.store(1.f, std::memory_order_relaxed);
    published_polygon_verts_ = poly_pub.size();
    if (not recalled) save_learnt_layout(poly_pub, "promoted");   // a recalled outline is already on disk
    // free_space_ is NOT reset (2026-10-10): it is the refiner's evidence accumulator from here on, fed at the shadow
    // SLAM pose by step_layout_refiner — the same poses it was built at while plain SLAM drove.
    refine_last_ms_ = steady_ms();
    dsr_create_wall_nodes();   // in the PUBLISHED frame (published_polygon)
    publish_wall_seen_prob();
    // HAND-BACK to the pose-information planner, seeded with the promoted polygon in the frame it plans in
    // (internal). It was seeded only at room creation before, which the start-up path never reaches.
    if (epistemic_ != nullptr)
    {
        const auto poly_int = room_concept_->nominal_room_polygon();
        Eigen::Vector2f pmin = poly_int.front(), pmax = poly_int.front();
        for (const auto& v : poly_int) { pmin = pmin.cwiseMin(v); pmax = pmax.cwiseMax(v); }
        epistemic_->set_room_bounds(pmin, pmax);
        epistemic_->set_room_polygon(poly_int);
        epistemic_->epistemic_planner().clear_target();
    }
    layout_target_.reset();
    layout_refused_.clear();
    armed_tx_ = armed_ty_ = std::numeric_limits<float>::quiet_NaN();
    armed_retired_ = false;
    armed_seen_live_ = false;
    armed_at_ms_ = 0;
    startup_event_ = "promoted";
    reason = "promoted";
    trigger_layout_();
    if (recalled) return;   // the caller logs the re-entry; a recall is not a promotion of a surveyed layout
    const Eigen::Vector2f g = T_pub_int_.translation();
    qInfo().noquote() << QString("[room][startup-proto] %6 PROMOTED IN PLACE (id %1): learnt layout of %2 vertices "
                                 "published in the frozen start-up frame (gauge %3, %4 m, %5 deg); proto edge removed; "
                                 "afford_room handed to the epistemic planner.")
                             .arg(dsr_room_id_).arg(poly_pub.size()).arg(g.x(), 0, 'f', 3).arg(g.y(), 0, 'f', 3)
                             .arg(angle_of(T_pub_int_) * 180.f / static_cast<float>(M_PI), 0, 'f', 2)
                             .arg(QString::fromStdString(rn->name()));
}

void RoomSceneGraph::save_learnt_layout(const std::vector<Eigen::Vector2f>& poly, const char* what)
{
    // The accepted room, kept for RoomShape.MapMode = "last" (learnt_layout.h). One dated file per run, rewritten
    // on every accepted refinement so the newest file always holds this run's final layout.
    if (learnt_layout_path_.empty())
    {
        // A room entered through a door is saved under its own name in front ("room_2-<stem>_<date>.svg"): the
        // scenario's layout — what MapMode "last" reloads (rc::learnt::newest, files starting "<stem>_") — is the
        // start room's. Rooms beyond a door are kept, not reloaded, until rooms are identified (ltsm_agent).
        std::string stem = rc::learnt::scenario_stem(params_->ROOM_LAYOUT_SVG);
        if (const auto rn = G_ ? G_->get_node(dsr_room_id_) : std::nullopt;
            rn.has_value() and rn->name() != "room_1" and rn->name() != "room")
            stem = rn->name() + "-" + stem;
        learnt_layout_path_ = rc::learnt::new_path(params_->LAYOUT_DIR, stem);
    }
    const auto note = std::format("{} layout, {} vertices", what, poly.size());
    if (rc::learnt::save(learnt_layout_path_, poly, note))
        qInfo().noquote() << QString("[room][learnt] %1 layout saved (%2 vertices) -> %3")
                                 .arg(what).arg(poly.size()).arg(QString::fromStdString(learnt_layout_path_));
    else
        qWarning().noquote() << "[room][learnt] could not write" << QString::fromStdString(learnt_layout_path_);
}

void RoomSceneGraph::dsr_update_layout_affordance(const rc::RoomConcept::UpdateResult& res)
{
    // ★LIVENESS CONSTANTS, flagged per CLAUDE.md. Like kOfferUnclaimedMs / kExecutionLeaseMs in the planner
    // path they guard the offer/claim/complete HANDSHAKE, not a belief; nothing in the model says how long a
    // consumer that declined a standpoint should be spared it. kRefusedMs only removes a refused cell from the
    // candidate set for a while (the bench has no consumer that can refuse, so the port has no such memory).
    constexpr std::int64_t kOfferUnclaimedMs  = 5000;
    constexpr std::int64_t kExecutionLeaseMs  = 45000;
    constexpr std::int64_t kRefusedMs         = 30000;
    if (fs_published_.size() < 3)
    {
        layout_last_plan_ = {};
        layout_last_plan_.why = "no_polygon_yet";   // nothing the controller could plan in
        return;
    }
    const std::int64_t now = steady_ms();
    const Eigen::Vector2f robot = res.robot_pose.translation();   // internal frame
    std::erase_if(layout_refused_, [now](const auto& r) { return r.second <= now; });
    bool replan = not layout_target_.has_value();
    const auto refuse_held = [&](std::string_view what)
    {
        // ★ RELEASE THE CLAIM FIRST (2026-10-09): the producer owns preemption. Re-planning alone published a
        //   new epoch while the controller kept HOLDING the old, unreachable one it was executing ("offering
        //   epoch 2 … HOLDING"), so the robot never moved. Same call as the pose planner's stall watchdog.
        affordance_manager_.release_execution_claim(G_);
        if (layout_target_.has_value())
        {
            layout_refused_.emplace_back(*layout_target_, now + kRefusedMs);
            rc::status::print("[layout] {} at ({:.2f},{:.2f}) — standpoint set aside for {:.0f} s, re-planning\n",
                              what, layout_target_->x(), layout_target_->y(), kRefusedMs / 1000.0);
        }
        layout_target_.reset();
        layout_stall_ms_ = 0;   // a fresh window for whatever is claimed next
        replan = true;
    };

    // 1. EDGE: a completion the manager latched (same protocol as the planner path).
    if (affordance_manager_.consume_completion_event())
    {
        using rc::affordance::Outcome;
        const auto outcome = affordance_manager_.last_outcome();
        last_outcome_code_ = outcome == Outcome::Satisfied   ? 1
                           : outcome == Outcome::Timeout     ? 2
                           : outcome == Outcome::Refused     ? 3
                           : outcome == Outcome::Abandoned   ? 4
                           : outcome == Outcome::Infeasible  ? 5
                           : outcome == Outcome::Unreachable ? 6
                           : outcome == Outcome::OutsideRoom ? 7 : 0;
        ++aff_completions_;
        const bool approach_failed = outcome == Outcome::Refused or outcome == Outcome::Infeasible
                                  or outcome == Outcome::Unreachable or outcome == Outcome::OutsideRoom;
        if (approach_failed)
            refuse_held(rc::affordance::to_string(outcome));
        else
        {
            rc::status::print("[layout] completion consumed (outcome={}) — re-planning\n",
                              rc::affordance::to_string(outcome));
            layout_target_.reset();
            replan = true;
        }
    }
    // 2. LEVEL: the node's protocol state (a missed edge must not wedge the explorer).
    if (const auto n = G_->get_node("afford_room"); n.has_value() and layout_target_.has_value() and armed_at_ms_ != 0)
    {
        const bool a = G_->get_attrib_by_name<active_att>(n.value()).value_or(false);
        const bool p = G_->get_attrib_by_name<epistemic_pending_att>(n.value()).value_or(true);
        if (a or p) armed_seen_live_ = true;
        // ★ NO-PROGRESS WATCHDOG (2026-10-09): the controller can CLAIM a standpoint it then cannot plan to
        //   (its footprint margin is wider than the explorer's clearance, so narrow gaps the explorer threads are
        //   closed to it) and it does not refuse it — live the robot sat 1.3 m from a claimed target for minutes
        //   with has_plan = 0. Same rule and constants as the pose planner's stall watchdog: the approach must
        //   improve by EXEC_STALL_PROGRESS_M within EXEC_STALL_TIMEOUT_S, else the target is set aside.
        bool stalled = false;
        if (not (a and p)) layout_stall_ms_ = 0;   // nothing claimed: no clock to carry into the next claim
        if (a and p and params_->EXEC_STALL_TIMEOUT_S > 0.f)
        {
            // MOTION, not distance-to-target (2026-10-09): the explorer replans every ReplanS and each new target
            // reset a distance clock, so it never fired while the controller sat 0.77 m from a stale standpoint.
            // The clock restarts only when the ROBOT moves by EXEC_STALL_PROGRESS_M.
            if (layout_stall_ms_ == 0 or (robot - layout_stall_anchor_).norm() > params_->EXEC_STALL_PROGRESS_M)
            { layout_stall_anchor_ = robot; layout_stall_ms_ = now; }
            else if (now - layout_stall_ms_ > static_cast<std::int64_t>(1000.f * params_->EXEC_STALL_TIMEOUT_S))
                stalled = true;
        }
        if (stalled)
            refuse_held("no approach progress (controller cannot reach it)");
        else if (a and p and now - static_cast<std::int64_t>(armed_at_ms_) > kExecutionLeaseMs)
            refuse_held("claim held too long (lease expired)");
        else if (p and not a and now - static_cast<std::int64_t>(armed_at_ms_) > kOfferUnclaimedMs)
            refuse_held("offer never claimed");
        else if (not a and not p and armed_seen_live_)
        {
            rc::status::print("[layout] afford_room COMPLETED (level) at ({:.2f},{:.2f}) — re-planning\n",
                              layout_target_->x(), layout_target_->y());
            ++layout_visits_;
            // A VISITED standpoint is set aside like a refused one (2026-10-10): its gain is still scored on the
            // wall map, which a visit does not change, so the explorer re-offered the spot the robot stood on —
            // live: reach → dwell → complete → same target, for minutes. Under any information-gain model a spot
            // just visited has nothing new; this stands in until the gain is scored on the SLAM map.
            layout_refused_.emplace_back(*layout_target_, now + kRefusedMs);
            layout_target_.reset();
            replan = true;
        }
    }
    // 3. RE-EVALUATE periodically while not executing (the bench replans every 15 frames).
    const bool executing = affordance_manager_.is_executing(G_);
    if (not executing and now - layout_plan_ms_ > static_cast<std::int64_t>(1000.f * params_->STARTUP_PROTO_REPLAN_S))
        replan = true;
    if (executing and not replan)
        return;   // the controller owns the claim; the goal is not moved under it

    // ── AFTER PROMOTION THE EXPLORER HAS ONE JOB: SHOW THE REFINER WHAT IT IS UNSURE OF (2026-10-10) ───────────────
    // With nothing contested there is no question left a standpoint could answer: the coverage gain is spent (that is
    // what promoted the room) and the legacy wall-map planner below has no input any more (the wall map is not observed
    // after promotion). Building the clearance grid anyway cost ~1/3 of the localiser thread, measured with perf
    // (a radius search per grid cell, every replan), for a plan that could only say "no gain".
    // ...unless the CAMERAS have not been shown the boundary yet (camera phase, Task 12 — camera_coverage.h).
    if (replan and startup_promoted_ and refine_contested_.empty() and not recalled_partial() and not camera_cover_open())
    {
        layout_plan_ms_ = now;
        layout_last_plan_ = {};
        layout_last_plan_.finished = true;
        layout_last_plan_.why = "nothing_contested";
        layout_plan_camera_ = false;
        readiness_explore_.store(1.f, std::memory_order_relaxed);
        return;
    }
    if (replan)
    {
        rc::layout::ExplorerParams ep;
        ep.clearance = params_->STARTUP_PROTO_EXPLORER_CLEARANCE >= 0.f
                     ? params_->STARTUP_PROTO_EXPLORER_CLEARANCE
                     : 0.5f * std::hypot(params_->ROBOT_WIDTH, params_->ROBOT_LENGTH);
        const Eigen::Affine2f T_int_pub = T_pub_int_.inverse();
        // Standpoints come from CONFIRMED-FREE space (the raster), not from the published boundary: once that
        // boundary is the layout it knows walls but not furniture, and live the explorer put a standpoint on an
        // object the controller's LiDAR saw as occupied (2026-10-09). They must ALSO lie inside the published
        // boundary (the raster can claim floor under a counter that the layout's walls rule out beyond).
        const auto& feas_src = fs_free_ring_.size() >= 3 ? fs_free_ring_ : fs_published_;
        std::vector<Eigen::Vector2f> feasible;
        feasible.reserve(feas_src.size());
        for (const auto& v : feas_src) feasible.push_back(T_int_pub * v);
        // ── TWO CLEARANCES, TWO QUESTIONS (2026-10-09) ──────────────────────────────────────────────────────────
        // WHERE THE ROBOT MAY PASS needs only the body: circumscribed radius + the controller's footprint margin
        // (0.05) + half a 5 cm raster cell. WHERE IT MAY STOP needs the controller's standpoint rule too (its arrival
        // band): ExplorerClearance (0.625) — checked per candidate in `admissible` below. One clearance for both
        // (0.625 everywhere) closed every passage out of the robot's area: live, 32 candidates, all "unreachable".
        const float path_clear = 0.5f * std::hypot(params_->ROBOT_WIDTH, params_->ROBOT_LENGTH) + 0.05f + 0.025f;
        rc::layout::FeasibleGrid grid(feasible, ep.cell, std::min(path_clear, ep.clearance));
        // Furniture (low-obstacle matter) blocks ROUTES too, not only standpoints: the ring fills interior holes, so
        // without this the explorer's A* walked across the dining table and called its far side reachable (live
        // 2026-10-09: 0.75-nat targets refused by the stall watchdog every 25 s for 5 min). The robot's own disc is
        // exempt — it is standing there, so whatever the raster holds round it does not trap it.
        if (free_space_)
            grid.block_if([&](const Eigen::Vector2f& c)
            {
                const Eigen::Vector2f cp = T_pub_int_ * c;
                return (c - robot).norm() > path_clear and free_space_->matter_within(cp, path_clear);
            });
        // ...and the same disc is FEASIBLE whatever the outline clearance says. Live 2026-10-10 (campaign run 2, a
        // cramped start 12-15 cm from furniture): the confirmed-free outline hugged the robot, the clearance dropped
        // its own cell, nearest_free() handed the walk to an isolated 1-cell scrap and every target read "unreachable"
        // for 9.5 min. The robot stands there; the floor under its body is not in question.
        grid.free_if([&](const Eigen::Vector2f& c) { return (c - robot).norm() <= path_clear; });
        // ★ An AREA, not a cell (2026-10-09): a refused standpoint's neighbours a few cm away are just as
        //   unreachable; excluding only its own cell made the explorer re-offer the same spot 6 cm over.
        //   kRefusedRadiusM is a liveness constant (~ the controller's clearance scale), flagged.
        constexpr float kRefusedRadiusM = 0.75f;
        const auto refused_now = [this](const Eigen::Vector2f& v)
        { return std::ranges::any_of(layout_refused_, [&](const auto& r) { return (r.first - v).norm() < kRefusedRadiusM; }); };
        // where the robot may STAND (permanent rules) — a recent refusal is a separate, temporary question
        const auto standable = [this, &ep, &robot](const Eigen::Vector2f& v)
        {
            // A standpoint inside the CONTROLLER'S ARRIVAL BAND (goal threshold 0.25 m + the body's circumscribed
            // radius — its definition of "reached") is reached the moment it is offered and moves the robot nowhere:
            // live 2026-10-10, offered at 0.37-0.42 m → reach → dwell → re-offer, for minutes. Not a tuned radius:
            // it is what arrival means to the consumer.
            if ((v - robot).norm() < 0.25f + 0.5f * std::hypot(params_->ROBOT_WIDTH, params_->ROBOT_LENGTH))
            { ++rej_refused_; return false; }
            if (not rc::freespace::point_in_polygon(T_pub_int_ * v, fs_published_)) { ++rej_ring_; return false; }
            {   // a STANDPOINT keeps the full standpoint clearance from the outline (routes only need path_clear)
                const Eigen::Vector2f q = T_pub_int_ * v;
                float dmin = std::numeric_limits<float>::infinity();
                for (std::size_t i = 0; i < fs_published_.size(); ++i)
                {
                    const Eigen::Vector2f a = fs_published_[i], b = fs_published_[(i + 1) % fs_published_.size()];
                    const Eigen::Vector2f ab = b - a;
                    const float t = std::clamp((q - a).dot(ab) / std::max(ab.squaredNorm(), 1e-9f), 0.f, 1.f);
                    dmin = std::min(dmin, (q - (a + t * ab)).norm());
                }
                if (dmin < ep.clearance) { ++rej_ring_; return false; }
            }
            // Not on furniture: no low-obstacle matter within the body's clearance (the ring fills interior holes,
            // so a table island is inside it — 2026-10-09 live: standpoints among the dining chairs, no route).
            if (free_space_ and free_space_->matter_within(T_pub_int_ * v, ep.clearance)) { ++rej_furniture_; return false; }
            return true;
        };
        const auto deferred = [this, &refused_now](const Eigen::Vector2f& v)
        { if (refused_now(v)) { ++rej_refused_; return true; } return false; };
        const auto admissible = [&standable, &deferred](const Eigen::Vector2f& v) { return standable(v) and not deferred(v); };
        const auto& map = room_concept_->wall_map_localiser_only();
        const auto poly = room_concept_->explorer_polygon_localiser_only();
        rej_ring_ = rej_furniture_ = rej_refused_ = 0;
        layout_plan_camera_ = camera_phase_now() and not recalled_partial();   // Task 12: promoted, uncontested, cameras owed
        if (recalled_partial() and free_space_) layout_last_plan_ = plan_recalled_rest(grid, robot, ep, standable, deferred);
        else if (layout_plan_camera_) layout_last_plan_ = plan_camera_cover(grid, robot, ep, standable, deferred);
        else if (room_concept_->plain_slam_driving() and free_space_)
        {
            const float footprint = footprint_area();
            auto countable = free_space_->countable_mask(fs_published_, 0.40f);   // the outline snap's reach
            // ★ CURIOSITY ABOUT WHAT THE MAP HAS SEEN, NOT ONLY WHAT THE OUTLINE KEPT (2026-10-11, U rooms 3/3 and the
            //   furnished T): the Manhattan outline drawn from the first scan dropped the obliquely seen floor that led
            //   into a hidden arm, the gain counted only inside that outline (or 0.4 m beyond its open edges), so every
            //   standpoint read zero and the room "finished" from one scan — U room 1 promoted half the room (IoU .41)
            //   while the free-space map plainly showed the way in. Unknown space bordering the CONFIRMED-FREE region
            //   (the free ring, same raster, same frontier rule) counts too. Offline on the recorded runs: the half-T's
            //   remaining gain 1.48 → 2.70 m², every completed room (9 apartment, 4 furnished, the full T) unchanged.
            if (fs_free_ring_.size() >= 3)
            {
                // past a FRONTIER edge of the free ring the unknown counts out to the explorer's own visibility range (8 m,
                // the same range visible_unknown_area casts): a 0.4 m band behind a sight-line corner is invisible from
                // almost every standpoint (U room 1: 12 candidates, zero gain). WALL edges still count nothing beyond.
                const auto ring_mask = free_space_->countable_mask(fs_free_ring_, 0.40f, 8.f);
                for (std::size_t k = 0; k < countable.size() and k < ring_mask.size(); ++k)
                    countable[k] = countable[k] or ring_mask[k];
            }
            layout_last_plan_ = rc::layout::plan_coverage(grid, robot, ep, standable,
                [this, &countable](const Eigen::Vector2f& v)
                { return free_space_->visible_unknown_area(T_pub_int_ * v, 8.f, 180, &countable); },
                footprint, deferred);
        }
        else if (startup_promoted_ and free_space_ and not refine_contested_.empty())
        {
            // gain = contested area a scan from the standpoint would see; a standpoint must see at least the cells
            // whose terms can decide one edit: (kappa + ln n) nats at w nats per cell -> (kappa + ln n) / w cells.
            const auto mask = free_space_->cells_mask(refine_contested_);
            const auto& R = refiner_.last();
            const float cell2 = free_space_->params().cell * free_space_->params().cell;
            const float min_gain = (R.kappa + std::log(float(std::max<std::size_t>(4, fs_published_.size())))) / std::max(R.w, 1e-3f) * cell2;
            layout_last_plan_ = rc::layout::plan_coverage(grid, robot, ep, standable,
                [this, &mask](const Eigen::Vector2f& v) { return free_space_->visible_area(T_pub_int_ * v, 8.f, 180, mask); },
                min_gain, deferred);
        }
        else
            layout_last_plan_ = rc::layout::plan(map, poly, grid, robot, ep, admissible);
        // latched until the room is forgotten/reborn. "no_gain" with a publishable layout is the same verdict as
        // "finished" from the robot's side: nothing reachable is left worth visiting (live: 358/400 plans no_gain,
        // map_ready = 1, never promoted, robot parked).
        // ⚠ REVERTED the same day: "no_gain + map_ready" fired on the FIRST plans of the next run (the layout is
        //   publishable from one view; the explorer could not yet reach anything) and promoted at once. Only the
        //   explorer's own `finished` promotes; stuck targets are handled by the no-progress watchdog and the
        //   controller's Unreachable report instead.
        // ...and "nothing REACHABLE is left" (no_gain / unreachable) once the robot has actually VISITED at least one
        // standpoint: the earlier version fired on the first plans of a run (layout publishable from one view, nothing
        // reachable yet). Live 2026-10-09: after 13 m and the west half explored, every plan for 70 s was
        // "unreachable" (remaining gain only beyond furniture), map_ready, IoU 0.86 vs GT — and the proto never
        // promoted. A visit is a logical precondition, not a tuned number.
        // ── BOXED IN BY THE GRID, NOT BY THE WORLD (2026-10-11, campaign v3 runs 2 and 3) ────────────────────────────
        // Two starts 0.6 m from furniture: the first standpoint was refused by the controller (occupied on the live
        // LiDAR), then the furniture layer filled in and the robot's component shrank to its own disc plus a cell or
        // two (7-9 of ~170 free cells). Every later plan read "unreachable", and with no standpoint visited nothing
        // could ever promote — the robot sat still for 10 minutes. v2 drove out of the same spot: the grid is a coarse
        // stand-in for the controller's planner. So BEFORE THE FIRST VISIT "unreachable" carries no information about
        // the room — the robot has not yet shown where it can go — and the best candidate goes to the controller,
        // which judges it with the real body (a refusal defers it as usual). After a visit, the 10-09 rule above holds:
        // "unreachable" then means the remaining gain lies beyond furniture, and it promotes.
        rc::layout::boxed_in_handoff(layout_last_plan_, layout_visits_);
        readiness_explore_.store(layout_finished_ ? 1.f : 0.f, std::memory_order_relaxed);
        if (layout_plan_camera_) latch_camera_phase();   // its OWN verdict (room_scene_graph_explored.cpp)
        else if (layout_last_plan_.finished
            or (layout_visits_ > 0
                and (room_concept_->plain_slam_driving() ? room_concept_->has_map_layout() : room_concept_->map_ready())
                and (layout_last_plan_.why == "no_gain" or layout_last_plan_.why == "unreachable")))
        {
            if (not layout_finished_) layout_finished_scans_ = fs_scans_;   // the raster this verdict was judged on
            layout_finished_ = true;
        }
        layout_plan_ms_ = now;
        const auto prev = layout_target_;
        if (layout_last_plan_.ok)
        {
            const Eigen::Vector2f tgt = layout_last_plan_.target;
            // FACE WHAT IS LEAST KNOWN: the worst corner above the publish bar; else the frontier nearest the
            // standpoint; else the direction of travel. (The LiDAR is 360°; the cameras are not.)
            std::optional<Eigen::Vector2f> look;
            float worst = map.params.publish_corner_sigma;
            for (const auto& c : poly.corners)
                if (std::isfinite(c.sigma) and c.sigma > worst and (c.p - tgt).norm() > 1e-3f) { worst = c.sigma; look = c.p; }
            if (not look.has_value())
            {
                float best = std::numeric_limits<float>::infinity();
                for (const auto& f : map.frontiers())
                    if (const float d = (f - tgt).norm(); d > 0.3f and d < best) { best = d; look = f; }
            }
            const Eigen::Vector2f dir = look.has_value() ? Eigen::Vector2f(*look - tgt) : Eigen::Vector2f(tgt - robot);
            layout_target_ = tgt;
            layout_best_d_ = std::numeric_limits<float>::infinity();   // the motion clock is NOT reset by a replan
            layout_yaw_    = dir.squaredNorm() > 1e-9f ? std::atan2(dir.y(), dir.x()) : 0.f;
            // the camera phase: the heading of the BEST look from the standpoint (camera_coverage.h best_look), not the arrival
            // heading (user 2026-11-01: that left the robot facing the end wall of the L's short leg). Published frame → internal.
            if (layout_plan_camera_)
                layout_yaw_ = wrap_pi(cam_cover_.best_look(T_pub_int_ * tgt, cam_sensor_).second - angle_of(T_pub_int_));
            layout_gain_   = layout_last_plan_.gain;
        }
        else
            layout_target_.reset();
        if (not prev.has_value() or not layout_target_.has_value() or (*prev - *layout_target_).norm() > 1e-3f)
            rc::status::print("[layout] furniture layer: {} cells, {} batches stamped, {} too old | rejected this plan: "
                              "outside ring {}, near furniture {}, refused area {}\n",
                              free_space_ ? free_space_->low_cells() : -1L, low_batches_stamped_, low_batches_too_old_,
                              rej_ring_, rej_furniture_, rej_refused_);
            rc::status::print("[layout] plan: {} target={} gain={:.2f} nats ({:.3f}/m) candidates={} with_gain={} "
                              "unknowns={} refused_held={}\n",
                              layout_last_plan_.why,
                              layout_target_ ? std::format("({:.2f},{:.2f})", layout_target_->x(), layout_target_->y())
                                             : std::string("none"),
                              layout_last_plan_.gain, layout_last_plan_.score, layout_last_plan_.candidates,
                              layout_last_plan_.with_gain, layout_last_plan_.unknowns, layout_refused_.size());
            if (layout_last_plan_.reach_cells >= 0)   // set on "unreachable" only; kept through the boxed-in handoff, which rewrites `why`
                rc::status::print("[layout] unreachable: robot ({:.2f},{:.2f}) walks from ({:.2f},{:.2f}), its component "
                                  "holds {} of {} free grid cells\n",
                                  robot.x(), robot.y(), layout_last_plan_.start.x(), layout_last_plan_.start.y(),
                                  layout_last_plan_.reach_cells, layout_last_plan_.free_cells);
    }
    if (not layout_target_.has_value())
        return;

    // 4. PUBLISH in the published frame. Never a standpoint outside the ring the controller holds — it would
    //    answer OutsideRoom, and offer → refuse → offer is the loop review focus 4 names.
    const Eigen::Vector2f t_pub = T_pub_int_ * *layout_target_;
    if (not rc::freespace::point_in_polygon(t_pub, fs_published_))
    {
        refuse_held("planned standpoint outside the published ring");
        return;
    }
    const float yaw_pub = wrap_pi(layout_yaw_ + angle_of(T_pub_int_));
    const bool published = affordance_manager_.publish_target(
        G_, dsr_room_id_, t_pub.x(), t_pub.y(), yaw_pub, layout_gain_,
        [this]() { trigger_layout_(); },
        [this]() { trigger_layout_(); });
    pub_tx_ = layout_target_->x(); pub_ty_ = layout_target_->y(); pub_ok_ = published;
    if (published)
    {
        armed_tx_ = layout_target_->x(); armed_ty_ = layout_target_->y();
        armed_retired_ = false; armed_seen_live_ = false;
        armed_at_ms_ = static_cast<std::uint64_t>(now);
        rc::status::print("[layout] afford_room OFFERED ({:.2f},{:.2f}) yaw={:.2f} gain={:.2f} nats (published frame)\n",
                          t_pub.x(), t_pub.y(), yaw_pub, layout_gain_);
    }
}

///////////////////////////////////////////////////////////////////////////////
void RoomSceneGraph::dsr_create_room_and_reparent(const rc::RoomConcept::UpdateResult& res)
{
    if (!G_) return;

    const auto room_polygon = room_concept_->nominal_room_polygon();
    std::vector<float> polygon_x;
    std::vector<float> polygon_y;
    polygon_x.reserve(room_polygon.size());
    polygon_y.reserve(room_polygon.size());
    for (const auto& vertex : room_polygon)
    {
        polygon_x.push_back(vertex.x());
        polygon_y.push_back(vertex.y());
    }

    // ★Not room_nodes.front(): get_nodes_by_type is hash-ordered, and a proto-room must never be adopted
    //   as THE room (rc::room::current_room skips it).
    if (const auto adopted = rc::room::current_room(*G_); adopted.has_value())
    {
        dsr_room_id_ = adopted.value();
        publish_room_name();
        room_node_created_ = true;
        stable_frames_ = 0; stability_.reset();
        // Idempotent polygon write: a room node ADOPTED here (persisted from a prior session, or created bare by
        // another agent) may LACK the delimiting polygon — it is only set on the create path below. Every
        // consumer's room-containment prior (chair_concept, cabinet_concept) then silently goes inert. So if the
        // adopted node has no usable polygon, author it now from the nominal model. Mirrors the create-path write.
        if (auto adopted = G_->get_node(dsr_room_id_); adopted.has_value() and polygon_x.size() >= 3)
        {
            auto& rn = adopted.value();
            const auto px = G_->get_attrib_by_name<delimiting_polygon_x_att>(rn);
            const bool has_poly = px.has_value() and px->get().size() >= 3;
            if (not has_poly)
            {
                rn.attrs()[delimiting_polygon_x_str.data()] = DSR::Attribute{polygon_x, 0, 0};
                rn.attrs()[delimiting_polygon_y_str.data()] = DSR::Attribute{polygon_y, 0, 0};
                G_->add_or_modify_attrib_local<delimiting_polygon_cov_att>(rn, polygon_cov_attr(room_polygon, Eigen::Affine2f::Identity()));
                G_->update_node(rn);
                qWarning() << "RoomSceneGraph: authored missing delimiting_polygon on adopted room node"
                           << dsr_room_id_ << "(" << static_cast<int>(polygon_x.size()) << "verts)";
            }
        }
        dsr_update_pose(res);
        return;
    }

    // ★ `room_1`, NOT plain "room". Rooms are a SEQUENCE now — the first room this agent localises in is
    //   index 1, and every room discovered afterwards is `room_<k>` (step_proto_room, below). One name
    //   shared by "the room" and "room number one" was only tenable while there could never be a second
    //   room; the proto-room path made that false. `room_id` carries the index explicitly so nothing has
    //   to parse the name for it — ltsm_agent's RoomEviction::room_index reads the attribute first and
    //   falls back to the trailing digits only when it is absent. No collision with a proto: step_proto_room
    //   takes one past the highest `room_<k>` in the graph, so the first proto born beside room_1 is room_2.
    //   ⚠ NOTHING may go back to hard-coding this name anywhere. A room's FRAME is resolved from the graph
    //   (rc::room::current_room_frame) exactly so a second room cannot silently break every consumer.
    DSR::Node room_node = DSR::Node::create<room_node_type>("room_1");
    G_->add_or_modify_attrib_local<room_id_att>(room_node, static_cast<std::uint64_t>(1));
    room_node.attrs()[delimiting_polygon_x_str.data()] = DSR::Attribute{polygon_x, 0, 0};
    room_node.attrs()[delimiting_polygon_y_str.data()] = DSR::Attribute{polygon_y, 0, 0};
    G_->add_or_modify_attrib_local<delimiting_polygon_cov_att>(room_node, polygon_cov_attr(room_polygon, Eigen::Affine2f::Identity()));
    // THE CEILING, MEASURED WHEN WE HAVE ONE. Six agents read this attribute and nothing wrote it
    // but this line, from a hand-typed scenario constant. The LiDAR locates the ceiling plane at
    // startup and while running (annulus vs wall-top likelihood, no threshold) and measured 3.01 m
    // against a stated 3.00 on the apartamento; publishing it here is what makes that measurement
    // reach the fleet instead of only capping our own wall band.
    const float ceiling_at_birth = room_concept_->measured_ceiling() > 1.5f
                                 ? room_concept_->measured_ceiling() : params_->room_height;
    G_->add_or_modify_attrib_local<room_height_att>(room_node, ceiling_at_birth);
    // ★ AT BIRTH TOO, and a STATED ceiling is born with a width of 0 on purpose: 0 reads as "never
    //   measured", which is the honest description of a number typed into a scenario file. It is not
    //   the same as a measured ceiling that happens to be very well known, and a consumer that treats
    //   a missing width as "perfect" would tighten on a guess.
    G_->add_or_modify_attrib_local<room_height_sigma_att>(
        room_node, room_concept_->measured_ceiling() > 1.5f ? room_concept_->measured_ceiling_sigma() : 0.f);
    published_room_height_ = ceiling_at_birth;
    qInfo() << "[room] room node born with room_height" << ceiling_at_birth << "m +/-"
            << (room_concept_->measured_ceiling() > 1.5f ? room_concept_->measured_ceiling_sigma() : 0.f)
            << "m" << (room_concept_->measured_ceiling() > 1.5f ? "(measured by the LiDAR)"
                                                               : "(stated in the scenario; width 0 = never measured)");

    rc::provenance::stamp_creation(*G_, room_node);   // birth stamp: epoch ms + local ISO-8601
    const auto room_id_opt = G_->insert_node(room_node);
    if (!room_id_opt.has_value())
    {
        qWarning() << "DSR: failed to create room node";
        return;
    }

    dsr_room_id_ = room_id_opt.value();
    publish_room_name();
    room_node_created_ = true;
    stable_frames_ = 0; stability_.reset();
    published_polygon_verts_ = room_polygon.size();
    trigger_layout_();

    dsr_update_pose(res);
    dsr_create_wall_nodes();

    // Seed the epistemic planner with room geometry so it can generate candidates.
    if (!room_polygon.empty() && epistemic_)
    {
        Eigen::Vector2f pmin = room_polygon.front();
        Eigen::Vector2f pmax = room_polygon.front();
        for (const auto& v : room_polygon)
        {
            pmin = pmin.cwiseMin(v);
            pmax = pmax.cwiseMax(v);
        }
        epistemic_->set_room_bounds(pmin, pmax);
        epistemic_->set_room_polygon(room_polygon);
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

///////////////////////////////////////////////////////////////////////////////
// Create afford_calib QUIESCENT, with its contract already on it. Returns true once the node exists
// and may be armed; false on the cycle that creates it, so the contract reaches the wire first.
bool RoomSceneGraph::ensure_calib_node()
{
    if (G_ == nullptr or dsr_room_id_ == 0) return false;
    if (G_->get_node("afford_calib").has_value()) return true;

    DSR::Node n = DSR::Node::create<affordance_node_type>("afford_calib");
    G_->add_or_modify_attrib_local<level_att>(n, 3);
    G_->add_or_modify_attrib_local<parent_att>(n, dsr_room_id_);
    G_->add_or_modify_attrib_local<pos_x_att>(n, 300.f);
    G_->add_or_modify_attrib_local<pos_y_att>(n, 260.f);
    G_->add_or_modify_attrib_local<active_att>(n, false);
    // ★NOT PENDING. "Not active and not pending" reads as Completed, which every selector rejects —
    // so the node is inert from the instant it appears until we arm it deliberately.
    G_->add_or_modify_attrib_local<epistemic_pending_att>(n, false);
    // ★THE CONTRACT GOES IN BEFORE THE INSERT, not in a second update after it. Orient with NO
    // completion predicate: "rotate in place to this bearing" is the whole affordance, and the
    // executor completes it on reaching the bearing.
    // ★★★THE TIMEOUT IS NOT DERIVED FROM THE TURN RATE, BECAUSE THIS SIDE DOES NOT KNOW IT. A first
    // version computed 2 x (120 deg / 0.12 rad/s) = 35 s, taking 0.12 from the controller's code
    // default — and the live config sets LockOnMaxYawRps = 0.06, at which one step takes 35 s exactly.
    // Every step would have timed out at the instant it completed. A number derived from an assumption
    // about the other agent is not derived, it is guessed with extra steps. So state the assumption
    // instead, at the only level a producer can honestly make it: a base that cannot turn 120 degrees
    // within two minutes is failing in a way worth reporting. Being generous costs nothing, because
    // the sequence advances on MEASURED heading and a step that times out leaves it where it was.
    // ★THE TIMEOUT CAN NOW BE DERIVED, BECAUSE THE RATE IS NO LONGER AN ASSUMPTION. The note that
    // used to stand here said a number derived from a guess about the other agent "is not derived, it
    // is guessed with extra steps" -- and it was right, while the producer had no way to state the
    // rate. It states it now, through the contract, so the step time follows from a number both sides
    // agree on. Four times the nominal step, floored at 30 s: generous, because a base has to
    // accelerate into the turn and the sequence advances on MEASURED heading, so a step that times
    // out simply leaves it where it was.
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
// ★THE ACTIVE HALF IS OFF UNLESS ASKED FOR, and even then it is not triggered by a threshold. The
// offer carries its expected information gain in nats and competes in the controller's EFE selection
// with every exploration cell; it wins only when knowing the motion model better is worth more than
// the next thing the robot could look at, and it extinguishes itself as the posterior sharpens
// because the quantity it advertises genuinely falls to zero. Measured in the unit test: 3.46 nats
// cold, 0.01 nats after 400 s of ordinary turning, 3.70 nats after 400 s of driving straight.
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
        // ── HAND THE CLOSURE TO THE ESTIMATOR THAT PRICES THE MANOEUVRE ──────────────────────────
        // Only on the edge where a NEW block closed, so one closure is offered exactly once. This is
        // the feedback that was missing: the offer is priced from the batch estimator's information
        // on k_omega, the batch estimator learned only from episodes, and episodes need the optimizer
        // to fire — which it did on 1 cycle in 599 during a pivot. So the manoeuvre could not lower
        // its own price and re-offered for ever. Queued, not applied: the estimator belongs to the
        // localiser thread.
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

        // ★★★AND ON DISK, BECAUSE THIS IS THE PRODUCT. Everything else in this file is a diagnostic;
        // the closure is the MEASUREMENT the robot spent a two-minute detour to make, and it existed
        // only as a terminal print — gone with the scrollback, unreadable by anyone not watching at
        // the moment it happened, and impossible to compare across runs. Written whether or not it is
        // `usable`, because "the pivot closed and resolved nothing" is a result about this robot too.
        // Beside it goes the ONLINE estimator's own answer for the same quantity: the closure is
        // map-free and survey-free, the estimator is neither, and the whole value of having both is
        // the comparison. Reading one without the other was never the point.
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
        // ★FALL THROUGH AND RE-ARM IN THIS SAME CYCLE. Returning here left the node in
        // JustCompleted for one cycle, and JustCompleted is not claimable -- so the selector fell
        // straight to the next candidate and the controller claimed IT. That candidate is a
        // standpoint several metres away, so a ONE-CYCLE GAP IN THE OFFER COSTS AN ENTIRE COMPETING
        // TRAVERSAL. Observed live 2026-08-24:
        //   afford_calib (JustCompleted) gain 0.949 score  1.434   <- higher score, not claimable
        //   afford_room  (Offered)       gain 0.181 score -0.278   <- selected
        // The robot then drove 8.1 m and turned 269 deg before the pivot could offer its next step.
    }
    // ★KEEP THE PRICE OF A STANDING OFFER CURRENT. The offer itself must not be republished while it
    // stands -- one live offer at a time -- but its advertised gain is a valuation, and this producer
    // recomputes it every cycle. Leaving the stale figure on the wire had afford_calib advertising
    // 4.1745 nats while its true marginal value had fallen to 0.356, and the selector choosing on it.
    calib_manager_.refresh_gain(G_, static_cast<float>(calib_.marginal_gain_nats()));

    // ── WHY THERE IS (OR IS NOT) AN OFFER ─────────────────────────────────────────────────────────
    // The consumer's transcript records what it was told; this records what this side DECIDED, which
    // is the other half and the half that has been guessed at. Every early return below is a reason
    // the pivot went quiet, and from outside they are indistinguishable -- the node simply sits there.
    // Deduplicated on the text, so this is one line per change of reason, not per cycle.
    // ★DEDUP ON A KEY, NOT ON THE TEXT, AND ONE KEY PER CHANNEL. Holding a single "last line" while
    // TWO lines alternate defeats the dedup completely -- each one differs from the other, so both
    // print every cycle. Measured: 18690 lines and 1.3 MB in eight minutes, 40 lines/s, for a trace
    // whose whole purpose is to be one line per CHANGE. And the key must exclude quantities that
    // merely drift: the state line carries the gain for reading, but a true gain moving in the third
    // decimal is not a decision and must not re-print the line.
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

    // ★★★THE CONTRACT IS REWRITTEN BEFORE EVERY OFFER, BECAUSE THE RATE IS NOT CONSTANT ANY MORE.
    // The manoeuvre runs its blocks at different angular rates on purpose — a closure at rate w
    // measures k + b/w, so one rate cannot separate the scale from the bias — which means the rate
    // the consumer is asked to turn at CHANGES partway through, and so does the patience that rate
    // implies. Writing the contract once at node creation would have left every block after the
    // first executing at the FIRST block's rate, silently collapsing the two closures into one and
    // making the separation a subtraction of two identical numbers, while every log still read
    // correctly.
    // ★It is safe to rewrite now, and was not before: the consumer latches the contract per
    // (node_id, PROPOSAL) since 71a8c10, so it re-reads on every new bearing. Under the old node-id
    // latch this write would have been ignored for the whole sequence.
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
    // ★ (controller Task 8 ruling 2) the affordance target yaw is the FORWARD heading (+x at 0, CCW) for every writer —
    //   the NBV reach poses (common/nbv/viewpoint_score.h) and door_concept's orient azimuth. calib_bearing_rad_ is a BODY
    //   angle (theta from room<-robot R, whose forward is +y), so the published facing is bearing + pi/2.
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
        // Only NOW is an offer live on the wire — see CalibChannel::mark_offered. Latching inside
        // offer() instead deadlocked the channel: the node's creation cycle deliberately skips the
        // publish, so the latch was set on an offer that never reached the graph and nothing could
        // ever clear it.
        calib_.mark_offered();
        calib_armed_at_ms_ = static_cast<std::uint64_t>(res.timestamp_ms);
        rc::status::print("[calib] offering step {} of {}: turn to {:.0f} deg, worth {:.3f} nats\n",
                   calib_.pivot().steps_issued() + 1, 3 * 4 /* turns x steps-per-turn */,
                   calib_bearing_rad_ * 180.0 / M_PI, calib_.marginal_gain_nats());
        std::fflush(stdout);
    }
}

// ★ ENTRY RELOCALISATION (user 2026-11-01: "localization close to the walls will always be worse; that is the reason to switch to
//   the room affordance just after crossing — bias it to the room centre, so we favour relocalization"). After a crossing the
//   robot stands at the doorway, the walls close, the localiser at its weakest (warm16/19/20: R1 after the swap, residual
//   0.07 m). The first afford_room in the room entered is the free standpoint nearest the room's centroid (area-weighted, the
//   published outline), where the walls are far and all in view; once the robot is there (within the body's own reach of it)
//   the normal planners take over. Returns true while it owns afford_room.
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
    // The consumer's answer ends it too (entry_reloc.h; explore_spike1: the centre was handed back and never reached). The
    // completion event is one-shot and the layout explorer is locked out while this runs, so it is consumed here.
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
    // While the start-up proto is still proto, the layout is what is unknown, not the pose against a known
    // layout: the live LAYOUT explorer drives afford_room. The EpistemicPlanner takes over at promotion,
    // seeded with the promoted polygon (promote_startup_proto).
    // TESTING BEHAVIOUR (2026-10-10): after promotion, while the refiner holds CONTESTED cells (edits that nearly pay),
    // the layout explorer runs again with "contested cells a standpoint would see" as the gain — a look that decides
    // an edit. Empty contested set = nothing to test = the pose planner as before.
    // (and a partly remembered room until the explorer is `finished` — room_explored.h; P(explored) from each plan)
    observe_camera_cover(res);   // what the ZED is offered of the boundary this frame (camera_coverage.h, Task 12)
    if (dsr_update_entry_relocalisation(res)) return;   // just crossed: the room's centre first (user 2026-11-01)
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
        // ★ GUARD ON HAVING A TARGET, NOT ON pub_ok_. pub_ok_ answers "did the LAST publish call
        // re-arm the node", and once the node IS armed every subsequent publish correctly declines as
        // a no-op — so pub_ok_ reads false on ~97% of cycles, including the one where the refusal
        // arrives. Guarding on it skipped the de-prioritisation exactly when it was needed: the
        // planner kept re-choosing the refused cell, publish_target declined it as unchanged, nothing
        // was ever Offered again, and the refusal protocol's second half — "so the producer sends a
        // NEW one" — never happened. The condition that matters is simply that we know which cell was
        // refused.
        // ★KEYED ON THE ARMED CELL. pub_tx_/pub_ty_ move on every publish ATTEMPT, declined ones
        // included, so by the time a refusal is consumed they may name a cell the consumer was never
        // offered — de-prioritising the wrong one and leaving the refused cell at full score.
        // (5535c6f's point survives: the guard is on KNOWING the cell, never on pub_ok_.)
        // ★★★A FACT ABOUT THE APPROACH IS NOT A FACT ABOUT THE WORLD. Infeasible ("the body does not
        // fit at that pose") and Unreachable ("no route from where I am") are the consumer's own
        // measurements, added 2026-08-19 to replace the silent standpoint substitution that reported
        // them as SATISFIED. They are handled exactly as a refusal here, and that is deliberate: the
        // planner wants the same thing from all three — stop proposing this cell for a while — and
        // NOTHING WAS OBSERVED in any of them, so `observed` stays false and refresh_belief() is not
        // called. The cell keeps its neglect: it is still unexplored, because it still is.
        // ★The de-prioritisation is note_attempt/attempt_suppressor — a decaying SCORE term, never a
        // stamp in the visit grid and never a blacklist — so a cell that was unreachable only because
        // a door was shut or the robot was parked badly returns on its own once the suppressor decays.
        // ★A cost, not an information update: this is rule 5 of the protocol design. A reachability
        // failure may change what is cheap to look at; it must never change what is believed to be seen.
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
            // Throttled progress report while the controller owns the claim. Counts THIS execution
            // episode only (reset below when no claim is held) and reports the quantities the
            // watchdog actually decides on — current distance, best approach so far, and seconds
            // since that best improved. A previous version used a never-reset static cycle counter,
            // which made a perfectly normal drive look identical to a deadlock.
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
            // ★★★RULE 3: EVERY CLAIM IS A LEASE, AND A LEASE DOES NOT ASK PERMISSION.
            // `break_execution_stall` already watches a claimed affordance — but it needs the planner
            // to hold a target and it measures approach PROGRESS, so it cannot fire when the consumer
            // has dropped its target and plan while still holding the claim. That is the measured
            // failure: 12% of live records read `Executing` with the consumer holding no target at
            // all, and the producer had no escape whatsoever. TLA+ agrees — with a stuttering consumer
            // `ProducerLive` is VIOLATED even with the unclaimed-offer timeout, because that only
            // covers Offered-and-unclaimed. An independent review named it before seeing either.
            // ★So: an unconditional cap on how long a claim may be held, on OUR clock, regardless of
            // what the consumer's internal state is or whether we can see it. Generous — well above
            // any real approach and above EXEC_STALL_TIMEOUT_S, so it is a backstop for the case the
            // progress watchdog structurally cannot see, never a competitor to it.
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

            // ★UNCLAIMED-OFFER TIMEOUT. `a` is the consumer's claim; if the node is still merely pending
            // after this long, nobody is coming. Retire it and let select_target choose elsewhere —
            // otherwise room waits on a consumer that has already declined, for up to 100 s (measured).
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
                // ★A COMPLETION IS EVIDENCE ABOUT THE CELL THAT WAS ARMED. This branch exists to catch
                // a completion whose edge the 200 ms poll missed, but it reads a LEVEL, and the level
                // says only "not pending" — it stays true until something re-arms. Retiring whatever
                // the planner happens to hold on that basis charged a completion to a cell that was
                // never offered, once per cycle. Measured 2026-08-19: (-1.50,-3.38) retired at ~20 Hz
                // with the robot 1.32 m away.
                // ★⚠DO NOT ADD AN `else clear_target()` HERE. I tried exactly that and it re-selected
                // every cycle from candidates separated by less than the noise, flipping the published
                // cell ~10x/s — 373 distinct cells in 97 s, far worse than the loop it replaced.
                // Holding the target is correct; the publish path re-arms it when it differs.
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
        // update_target() declined to produce one. Silent until now, which made this
        // indistinguishable from "the publish path is not running at all". Two ways to get here:
        // the planner is mid-dwell with a cleared target, or evaluate_targets bailed before the
        // STARVED diagnostic (room bounds / robot state not yet set).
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

    // ── INV-2: MEASURE PROGRESS AGAINST WHAT THE CONSUMER SAYS IT IS DRIVING TO ─────────────────
    // ★★★THIS WATCHDOG WAS THE WRONG END OF A BROKEN PROTOCOL (2026-08-23). It measured
    // distance-to-OUR-latest-publication, and we are free to republish whenever the next-best-view
    // moves — which, for a viewpoint scored by information gain, is precisely when the robot arrives.
    // So the sequence was: robot closes on proposal n; gain there collapses; we publish n+1 somewhere
    // else; the consumer is mid-approach and holds n; the distance we are watching now GROWS; we call
    // it "no approach progress" and abandon a target the robot was three millimetres from reaching.
    // Measured that day, one 11.4 min run: 74 target moves, ALL with the robot inside 1 m, median
    // 0.318 m; d_target bottomed at 0.253 m against the consumer's 0.25 m threshold; ZERO arrivals.
    // ★The consumer now publishes the pose it is actually driving to — AFTER its own repairs, which we
    // never used to see either — on an `executing` edge it owns. That is the only pose about which
    // "is it making progress" is a meaningful question, so it is the one this clock watches.
    // ★DEGRADATION: `claimed && !claim` means a consumer that has not been rebuilt against the new
    // cortex header. It cannot tell us what it is doing, so we fall back to our own target exactly as
    // before — worse, but honest, and it ends when that agent is rebuilt. Distinguishing this from
    // "nobody is driving" is the whole reason read_executing reports the two separately.
    bool someone_claims = false;
    const auto claim = rc::AffordanceManager::read_executing(G_, aff_id, &someone_claims);
    const Eigen::Vector2f watched = claim.has_value() ? Eigen::Vector2f(claim->x, claim->y)
                                                      : target_opt->position;
    // ── INV-4: A STALE EPOCH IS A DISAGREEMENT, AND IT IS OURS TO SETTLE ────────────────────────
    // The consumer is executing an older proposal than the one we are offering. That is NOT a fault on
    // either side — a proposal it accepted was legitimately superseded — and it is exactly the state
    // that used to be invisible. We own the decision. We WAIT, because a viewpoint the robot is about
    // to reach is worth more than a marginally better one it would have to drive to; the clock below
    // still runs, against the right pose, so a consumer that genuinely cannot get there is still
    // released. To preempt instead, publish a withdrawal — do not simply keep republishing and hope.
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

    // (Re)arm on a fresh claim or on the WATCHED pose moving — which is now the consumer changing what
    // it drives to, not us changing our mind. Re-arming on our own republish is what let this clock be
    // reset by the very event it should have been immune to.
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
            if (const auto pn = G_->get_node(p.value()); pn.has_value())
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
            // TYPE-ATTRIBUTED reads (CLAUDE.md): checked against the REGISTER_TYPE in dsr_attr_name.h at
            // COMPILE time. The previous form looked the attribute up by string in the raw attrs() map and
            // called Attribute::dec(), which consults the declared type not at all — so when the producer
            // changed table_detection_alive from int to bool this threw "INT is not selected, selected is
            // BOOL" at runtime instead of failing the build here.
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
                if (const auto pn = G_->get_node(p.value()); pn.has_value())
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

///////////////////////////////////////////////////////////////////////////////
void RoomSceneGraph::load_robot_body_dimensions_from_graph()
{
    if (!G_)
        return;

    std::optional<DSR::Node> body_node = std::nullopt;

    const auto body_nodes = G_->get_nodes_by_type("body");
    if (!body_nodes.empty())
        body_node = body_nodes.front();
    else
        body_node = G_->get_node("body");

    if (!body_node.has_value())
    {
        qWarning() << "dsr_init_graph: no 'body' node found; keeping default robot dimensions"
                   << params_->ROBOT_WIDTH << params_->ROBOT_LENGTH << params_->ROBOT_HEIGHT;
        return;
    }

    dsr_body_id_ = body_node->id();

    if (const auto width_value = G_->get_attrib_by_name<width_m_att>(body_node.value()); width_value.has_value())
        params_->ROBOT_WIDTH = width_value.value();
    if (const auto depth_value = G_->get_attrib_by_name<depth_m_att>(body_node.value()); depth_value.has_value())
        params_->ROBOT_LENGTH = depth_value.value();
    if (const auto height_value = G_->get_attrib_by_name<height_m_att>(body_node.value()); height_value.has_value())
        params_->ROBOT_HEIGHT = height_value.value();

    if (epistemic_)
        epistemic_->set_robot_footprint(params_->ROBOT_WIDTH, params_->ROBOT_LENGTH);

    qInfo() << "Robot dimensions from body node: width depth height ="
            << params_->ROBOT_WIDTH << params_->ROBOT_LENGTH << params_->ROBOT_HEIGHT;
}

///////////////////////////////////////////////////////////////////////////////
// ── ONE FLOOR AND ONE WALL SET PER ROOM (2026-10-11, door crossing) ────────────────────────────────────
// The first room keeps the historical names (floor, wall_<i>, meshes/floor.obj); a room entered through a door
// prefixes its own name, so its walls neither collide with the first room's names nor are mistaken for them.
RoomSceneGraph::WallNaming RoomSceneGraph::wall_naming(const std::string& room_name)
{
    const bool first_room = room_name == "room_1" or room_name == "room";
    const std::string prefix = first_room ? std::string{} : room_name + "_";
    return {first_room, prefix, prefix + "floor"};
}

std::vector<DSR::Node> RoomSceneGraph::own_wall_nodes(const WallNaming& nm) const
{
    std::vector<DSR::Node> out;
    const auto own_floor = G_->get_node(nm.floor_name);
    for (auto& w : G_->get_nodes_by_type("wall"))
    {
        const auto par = G_->get_attrib_by_name<parent_att>(w);
        const bool mine = nm.first_room ? w.name().starts_with("wall_") : w.name().starts_with(nm.prefix);
        if (mine or (par.has_value() and (par.value() == dsr_room_id_
                                           or (own_floor.has_value() and par.value() == own_floor->id()))))
            out.push_back(std::move(w));
    }
    return out;
}

void RoomSceneGraph::note_wall_index(const std::string& prefix, const std::string& name)
{
    if (not name.starts_with(prefix + "wall_")) return;
    int& next = next_wall_index_[prefix];
    const auto* first = name.data() + prefix.size() + 5;
    if (int idx = -1; std::from_chars(first, name.data() + name.size(), idx).ec == std::errc{} and idx >= 0)
        next = std::max(next, idx + 1);
}

std::optional<std::uint64_t> RoomSceneGraph::insert_wall_node(DSR::Node& parent, const std::string& name,
                                                              const Eigen::Vector2f& mid, float yaw, float length,
                                                              int level)
{
    DSR::Node wall_node = DSR::Node::create<wall_node_type>(name);
    G_->add_or_modify_attrib_local<width_m_att>(wall_node, length);
    G_->add_or_modify_attrib_local<height_m_att>(wall_node, params_->room_height);
    // Display mesh, same contract the furniture concepts use: a 2-triangle panel authored to the
    // shared unit-box convention (local x ALONG the wall, z = height, y = the normal, no
    // thickness), which a viewer rescales by width_m/height_m. The agent owns its appearance.
    G_->add_or_modify_attrib_local<mesh_path_att>(wall_node, std::string("room_concept/meshes/wall.obj"));
    G_->add_or_modify_attrib_local<parent_att>(wall_node, parent.id());
    G_->add_or_modify_attrib_local<level_att>(wall_node, level);

    rc::provenance::stamp_creation(*G_, wall_node);   // birth stamp: epoch ms + local ISO-8601
    const auto wall_id = G_->insert_node(wall_node);
    // every wall name this process hands out advances its room's counter (wall_<k> is an identity: never reused)
    note_wall_index(name.substr(0, name.rfind("wall_")), name);
    if (not wall_id.has_value())
    {
        qWarning() << "dsr_create_wall_nodes: failed to insert" << QString::fromStdString(name);
        return std::nullopt;
    }
    // The pose is unchanged by the re-parenting: floor->room is the identity, so (mid, yaw)
    // still reads in ROOM coordinates, which is what every consumer of a wall quad assumes.
    // A wall's pose is a PARAMETER re-estimated by the layout, not a time series: cortex's static writer (one block, no stamps,
    // rt_static) answers every timestamped query Exactly. The timed writer gave it a ring stamped "now", so every query at a
    // capture stamp through a wall reported a clamp it had not earned (cortex 3345b8b, dsr_rt_api.h insert_or_assign_edge_RT_static).
    rt_api_->insert_or_assign_edge_RT_static(parent, wall_id.value(),
                                             {mid.x(), mid.y(), params_->room_height * 0.5f}, {0.f, 0.f, yaw});
    return wall_id;
}

///////////////////////////////////////////////////////////////////////////////
// RULE 1 — see wall_sync.h for the plan (pure, pinned by tools/wall_update_test.cpp). This is its graph half.
// It also re-hangs walls authored before the floor existed (they still hang from the room) onto the floor: the
// RT write moves parent/level and the stale room->wall RT edge is dropped, or the wall would show two parents.
void RoomSceneGraph::sync_walls_to_polygon(const std::vector<Eigen::Vector2f>& poly)
{
    if (not G_ or not rt_api_ or poly.size() < 3) return;
    const auto room = G_->get_node(dsr_room_id_);
    if (not room.has_value()) return;
    const auto nm = wall_naming(room->name());
    auto floor = G_->get_node(nm.floor_name);
    if (not floor.has_value()) return;   // the first build is dsr_create_wall_nodes's
    const auto walls = own_wall_nodes(nm);

    std::vector<rc::walls::WallPose> poses;
    poses.reserve(walls.size());
    for (const auto& w : walls)
    {
        rc::walls::WallPose wp;
        const auto par = G_->get_attrib_by_name<parent_att>(w).value_or(dsr_room_id_);
        if (const auto e = G_->get_edge(par, w.id(), "RT"); e.has_value())
        {
            const auto tr  = G_->get_attrib_by_name<rt_translation_att>(e.value());
            const auto rot = G_->get_attrib_by_name<rt_rotation_euler_xyz_att>(e.value());
            if (tr.has_value() and tr->get().size() >= 2) wp.mid = {tr->get()[0], tr->get()[1]};
            if (rot.has_value() and rot->get().size() >= 3) wp.yaw = rot->get()[2];
        }
        wp.length = G_->get_attrib_by_name<width_m_att>(w).value_or(0.f);
        // A FOREIGN CHILD is any edge leaving the wall: room_concept hangs nothing from its walls, door_concept
        // hangs its doors (RT wall->door). Its room-frame position (wall RT ∘ child RT; floor->room is the identity)
        // is what matches the wall to an edge — the door is where it was seen, the wall may be stale (try32).
        const Eigen::Vector2f u(std::cos(wp.yaw), std::sin(wp.yaw)), v(-u.y(), u.x());
        for (const auto& [key, edge] : w.fano())
        {
            if (key.first == w.id()) continue;
            wp.has_children = true;
            if (key.second != "RT") continue;
            if (const auto ct = G_->get_attrib_by_name<rt_translation_att>(edge); ct.has_value() and ct->get().size() >= 2)
                wp.children_xy.push_back(wp.mid + ct->get()[0] * u + ct->get()[1] * v);
        }
        poses.push_back(wp);
    }
    // Names are IDENTITIES (ltsm stores and compares walls by name), so an index is never handed out twice in this
    // process: the per-room counter only grows, seeded past every wall name seen.
    // ⚠ It does not survive a restart; a restart rebuilds the room's walls from wall_0 (cleanup_room_graph_nodes).
    int& next_index = next_wall_index_[nm.prefix];
    for (const auto& w : walls) note_wall_index(nm.prefix, w.name());

    const auto plan = rc::walls::plan_wall_sync(poses, poly);
    int moved = 0, deleted = 0, created = 0, kept_for_children = 0;
    for (std::size_t i = 0; i < walls.size(); ++i)
    {
        const auto& w = walls[i];
        if (plan.target_edge[i] < 0)
        {
            // ⚠ May race a child edge another agent has written but that has not synced here yet (the wall then
            //   reads childless); the door's own re-seat (door_concept write_rt_pose) re-hangs it on its nearest wall.
            G_->delete_node(w.id());
            ++deleted;
            continue;
        }
        const auto e = rc::walls::edge_pose(poly, plan.target_edge[i]);
        const auto par = G_->get_attrib_by_name<parent_att>(w).value_or(dsr_room_id_);
        const bool same = par == floor->id() and poses[i].mid == e.mid and poses[i].yaw == e.yaw
                          and poses[i].length == e.length;
        if (same) continue;
        if (auto wn = G_->get_node(w.id()); wn.has_value() and poses[i].length != e.length)
        {
            G_->add_or_modify_attrib_local<width_m_att>(wn.value(), e.length);
            G_->update_node(wn.value());
        }
        rt_api_->insert_or_assign_edge_RT_static(floor.value(), w.id(),   // a parameter, not a time series (see make_wall)
                                                 {e.mid.x(), e.mid.y(), params_->room_height * 0.5f}, {0.f, 0.f, e.yaw});
        if (par != floor->id())
            G_->delete_edge(par, w.id(), "RT");
        ++moved;
        kept_for_children += poses[i].has_children;
    }
    const int wall_level = G_->get_node_level(floor.value()).value_or(3) + 1;
    for (const int k : plan.new_edges)
    {
        const auto e = rc::walls::edge_pose(poly, k);
        if (insert_wall_node(floor.value(), nm.prefix + "wall_" + std::to_string(next_index++), e.mid, e.yaw, e.length,
                             wall_level).has_value())
            ++created;
    }
    if (moved + deleted + created == 0) return;
    qInfo().noquote() << QString("[room][walls] synced %1 to a %2-edge polygon: moved %3 in place (%4 carrying other "
                                 "agents' nodes), deleted %5 childless, created %6")
                         .arg(QString::fromStdString(room->name())).arg(poly.size()).arg(moved)
                         .arg(kept_for_children).arg(deleted).arg(created);
    trigger_layout_();
}

// ── P(THIS WALL IS REAL) → obj_exist_prob on the wall node (2026-11-12, for ltsm's per-edge extent) ───────────────────
// A wall of the outline is either a wall or an edge the outline closed across space that holds none (clean53: the phantom
// walls closing the DOOR_1 arm). Model: rc::walls::wall_real_prob (wall_support.h) — per one-cell stretch, where the run
// of free cells that reaches the wall ENDS, scored "wall here" against "closed across empty space" with the refiner's own
// fitted sigma / eps / ell and R_eff = A / P; never-observed stretches contribute nothing (occlusion is not absence) and an
// unobserved wall reads the prior 1/2. It replaced the mean "seen" fraction along the wall, which read 0.7-0.9 on real
// walls with furniture in front and ~0 on an edge only ever viewed edge-on (clean55/56 false recognitions).
// Not published before the refiner's first fit (no sigma / eps / ell yet): the attribute stays as it was.
// Skipped on a recalled visit — the raster restarts at the crossing, so most of a remembered room reads unobserved while
// the remembered value (carried by ltsm with the node) is the better one.
void RoomSceneGraph::publish_wall_seen_prob()
{
    if (not G_ or not free_space_.has_value() or recalled_visit_ or dsr_room_id_ == 0) return;
    const auto room = G_->get_node(dsr_room_id_);
    if (not room.has_value()) return;
    const auto& fit = refiner_.last();
    if (not (fit.sigma > 0.f) or not (fit.eps > 0.f) or not (fit.ell > 0.f)) return;
    const auto poly = published_polygon();
    if (poly.size() < 3) return;
    float a2 = 0.f, perim = 0.f;
    for (std::size_t i = 0; i < poly.size(); ++i)
    {
        const auto& p = poly[i]; const auto& q = poly[(i + 1) % poly.size()];
        a2 += p.x() * q.y() - q.x() * p.y();
        perim += (q - p).norm();
    }
    if (not (perim > 0.f)) return;
    // the walls follow the outline's edge order (rc::walls::edge_pose: yaw = direction p_i -> p_i+1), so the outward
    // normal is the right of the wall's direction on a CCW outline, the left on a CW one
    const float orient = a2 >= 0.f ? 1.f : -1.f;
    std::vector<Eigen::Vector2f> surf, fr; std::vector<float> cs, cf;
    free_space_->evidence_cells(surf, fr, &cs, &cf);
    const rc::walls::EvidenceRaster raster(surf, cs, fr, cf, free_space_->params().cell);
    rc::walls::SupportParams P;
    P.cell = free_space_->params().cell; P.sigma = fit.sigma; P.eps = fit.eps; P.ell = fit.ell;
    P.r_eff = 0.5f * std::abs(a2) / perim;
    for (auto w : own_wall_nodes(wall_naming(room->name())))
    {
        const auto par = G_->get_attrib_by_name<parent_att>(w).value_or(dsr_room_id_);
        const auto e = G_->get_edge(par, w.id(), "RT");
        if (not e.has_value()) continue;
        const auto tr  = G_->get_attrib_by_name<rt_translation_att>(e.value());
        const auto rot = G_->get_attrib_by_name<rt_rotation_euler_xyz_att>(e.value());
        const float len = G_->get_attrib_by_name<width_m_att>(w).value_or(0.f);
        if (not tr.has_value() or tr->get().size() < 2 or not rot.has_value() or rot->get().size() < 3 or len <= 0.f) continue;
        const Eigen::Vector2f mid(tr->get()[0], tr->get()[1]), u(std::cos(rot->get()[2]), std::sin(rot->get()[2]));
        const Eigen::Vector2f out = orient * Eigen::Vector2f(u.y(), -u.x());
        const float p = rc::walls::wall_real_prob(mid - 0.5f * len * u, mid + 0.5f * len * u, out, raster, P);
        if (const auto old = G_->get_attrib_by_name<obj_exist_prob_att>(w); old.has_value() and old.value() == p) continue;
        G_->add_or_modify_attrib_local<obj_exist_prob_att>(w, p);
        G_->update_node(w);
    }
}

///////////////////////////////////////////////////////////////////////////////
void RoomSceneGraph::dsr_create_wall_nodes()
{
    if (!G_ || !rt_api_) return;

    auto room_node_opt = G_->get_node(dsr_room_id_);
    if (!room_node_opt.has_value()) { qWarning() << "dsr_create_wall_nodes: room node missing"; return; }

    const auto polygon = published_polygon();   // the room's PUBLISHED frame (see internal_from_published)
    const int n = static_cast<int>(polygon.size());
    if (n < 3) { qWarning() << "dsr_create_wall_nodes: polygon has fewer than 3 vertices"; return; }

    // One floor and one wall set per room (wall_naming): the guard below used to treat ANY wall in the graph as
    // this room's and re-hang it onto this floor.
    const auto nm = wall_naming(room_node_opt->name());
    const bool first_room = nm.first_room;
    const std::string& prefix = nm.prefix;
    const std::string& floor_name = nm.floor_name;
    const std::string floor_rel = first_room ? std::string(kFloorMeshRel) : "room_concept/meshes/" + prefix + "floor.obj";
    const std::string floor_out = first_room ? std::string(kFloorMeshOut) : "meshes/" + prefix + "floor.obj";

    // Guard — idempotent: if wall nodes already exist under this room, they are SYNCED, not rebuilt.
    std::vector<DSR::Node> existing = own_wall_nodes(nm);
    if (!existing.empty())
    {
        // ...but walls and the floor persist in the shared graph, so ones created before the display
        // meshes existed would never acquire them and every viewer would silently keep falling back
        // to a generic box. Backfill here, exactly as the adopted room node's delimiting_polygon is
        // backfilled above.
        for (auto wall : existing)
            if (const auto mp = G_->get_attrib_by_name<mesh_path_att>(wall);
                !mp.has_value() || mp.value().empty())
            {
                G_->add_or_modify_attrib_local<mesh_path_att>(wall, std::string("room_concept/meshes/wall.obj"));
                G_->update_node(wall);
                qInfo() << "dsr_create_wall_nodes: backfilled mesh_path on existing"
                        << QString::fromStdString(wall.name());
            }
        // The floor mesh is REGENERATED unconditionally: it encodes the layout, so an adopted floor
        // may be carrying a mesh built from a different polygon than the one in force now.
        if (auto f = G_->get_node(floor_name); f.has_value())
        {
            bool floor_changed = false;
            if (float fw = 0.f, fd = 0.f;
                write_floor_obj(polygon, std::filesystem::path(floor_out), fw, fd))
            {
                G_->add_or_modify_attrib_local<mesh_path_att>(f.value(), floor_rel);
                G_->add_or_modify_attrib_local<width_m_att>(f.value(), fw);
                G_->add_or_modify_attrib_local<depth_m_att>(f.value(), fd);
                floor_changed = true;
                qInfo() << "dsr_create_wall_nodes: regenerated floor display mesh"
                        << fw << "x" << fd << "m";
            }
            // Only SEEDED, never re-asserted: `collapsed` is a default the viewer honours once, and
            // rewriting it on every adoption would fight a user who opened the fan on purpose.
            if (not G_->get_attrib_by_name<collapsed_att>(f.value()).has_value())
            {
                G_->add_or_modify_attrib_local<collapsed_att>(f.value(), true);
                floor_changed = true;
            }
            if (floor_changed)
                G_->update_node(f.value());

            // RULE 1: the walls follow the polygon in force now — the same source the floor mesh above is
            // regenerated from, so the two cannot disagree — moved IN PLACE so the doors on them move too. This also
            // re-hangs walls authored before the floor became their parent (they still hang from the room).
            sync_walls_to_polygon(polygon);
        }
        return;
    }


    // A room node without a `level` cannot parent an RT edge (DSR throws). A room ltsm has just swapped in can be visible
    // before its attributes land (recog_try24: room_concept aborted on exactly this, right after RoomSwap). Not yet a room
    // to build on — retry next cycle.
    if (not G_->get_node_level(room_node_opt.value()).has_value())
    {
        qWarning() << "dsr_create_wall_nodes: room node" << room_node_opt->name().c_str() << "has no level yet — floor/walls deferred";
        return;
    }

    // ── Floor ─────────────────────────────────────────────────────────────────
    // Created FIRST, because it is the parent the walls hang from: a purely semantic frame for
    // everything that stands on the floor of this room. It sits at the room origin, so its RT edge
    // is the identity and no wall's world pose changes by hanging from it instead of from the room.
    // It also carries `collapsed`, which folds the whole wall fan behind one "+" badge in the graph
    // viewer — n walls under the room would otherwise bury every other node in the scene.
    DSR::Node floor_node = DSR::Node::create<floor_node_type>(floor_name);
    G_->add_or_modify_attrib_local<parent_att>(floor_node, dsr_room_id_);
    if (const auto room_level = G_->get_node_level(room_node_opt.value()); room_level.has_value())
        G_->add_or_modify_attrib_local<level_att>(floor_node, room_level.value() + 1);
    G_->add_or_modify_attrib_local<collapsed_att>(floor_node, true);
    // Display mesh generated from THIS polygon, so a viewer draws the actual layout instead of a
    // stand-in rectangle. width_m/depth_m carry the bbox so the unit-box OBJ can be rescaled.
    if (float fw = 0.f, fd = 0.f; write_floor_obj(polygon, std::filesystem::path(floor_out), fw, fd))
    {
        G_->add_or_modify_attrib_local<mesh_path_att>(floor_node, floor_rel);
        G_->add_or_modify_attrib_local<width_m_att>(floor_node, fw);
        G_->add_or_modify_attrib_local<depth_m_att>(floor_node, fd);
    }
    else
        qWarning() << "dsr_create_wall_nodes: could not write the floor display mesh";

    rc::provenance::stamp_creation(*G_, floor_node);   // birth stamp: epoch ms + local ISO-8601
    const auto floor_id = G_->insert_node(floor_node);
    if (floor_id.has_value())
    {
        // Fresh edge, no timestamp: the ring is empty (all stamps 0), so a now-stamped identity block can
        // never be TooOld, and a just-created edge is not rt_static — the result cannot matter (rc::rt::discard).
        try { rc::rt::discard(rt_api_->insert_or_assign_edge_RT_identity(room_node_opt.value(), floor_id.value())); }
        catch (const std::exception &e)
        {
            qWarning() << "dsr_create_wall_nodes: room->floor RT failed:" << e.what() << "— floor removed, retry next cycle";
            G_->delete_node(floor_id.value());
            return;
        }
    }
    else
        qWarning() << "dsr_create_wall_nodes: failed to insert floor node";

    // Walls hang from the floor when there is one; if the floor could not be created they fall back
    // to the room, so a failed floor costs the fold, never the walls.
    std::optional<DSR::Node> wall_parent_opt;
    if (floor_id.has_value())
        wall_parent_opt = G_->get_node(floor_id.value());
    if (not wall_parent_opt.has_value())
        wall_parent_opt = room_node_opt;
    auto& wall_parent = wall_parent_opt.value();
    const int wall_level = G_->get_node_level(wall_parent).value_or(3) + 1;

    // ── Walls ────────────────────────────────────────────────────────────────
    for (int i = 0; i < n; ++i)
    {
        const auto e = rc::walls::edge_pose(polygon, i);
        if (e.length < rc::walls::kMinWallLength)
        {
            qWarning() << "dsr_create_wall_nodes: skipping degenerate wall" << i << "(length" << e.length << "m)";
            continue;
        }
        // wall_<k> from the room's never-decreasing counter: 0..n-1 on a fresh process, as before; past every name
        // already handed out if this room's walls were built once in this process (a name is never reused).
        insert_wall_node(wall_parent, prefix + "wall_" + std::to_string(next_wall_index_[prefix]), e.mid, e.yaw,
                         e.length, wall_level);
    }

    trigger_layout_();
}

///////////////////////////////////////////////////////////////////////////////
void RoomSceneGraph::cleanup_room_graph_nodes()
{
    if (!G_) return;
    // This agent's own intentions first, by name: other agents hang theirs from the room too (door_concept's
    // aff_door_look_place_*), and only their producer may delete them (LIFECYCLE ownership; trace S2 — every
    // S2 of 11-17/18 was this loop at teardown, room_concept stopping before door_concept). Deleting the room
    // drops their has_intention edges; their owner removes the nodes on its own exit.
    for (const char* name : kOwnIntentions)
        if (auto n = G_->get_node(name); n.has_value())
            G_->delete_node(n.value());
    for (const auto& room_node : G_->get_nodes_by_type("room"))
        G_->delete_node(room_node);
    // Delete wall and floor nodes owned by this agent.
    for (const auto& n : G_->get_nodes_by_type("wall"))
        G_->delete_node(n);
    for (const auto& n : G_->get_nodes_by_type("floor"))   // "floor" and every "room_<k>_floor" (dsr_create_wall_nodes)
        G_->delete_node(n);
    forget_room("cleanup_room_graph_nodes");
    calib_manager_.reset();
    calib_contract_written_ = false;
}

///////////////////////////////////////////////////////////////////////////////
// ── Overlays, resolved as soon as the graph can name the robot and the place ────────────────────
// ★ CALLED BEFORE THE LAYOUT IS LOADED, on purpose. It used to live at the end of
//   check_init_graph_is_valid(), which runs AFTER initialize_room_model_from_svg() — so the scenario
//   overlay set RoomLayoutSvg long after the SVG had been read, and the whole scenario axis was
//   inert while looking correct in the log. Idempotent, and still called from the old site, so
//   neither ordering can silently drop it.
void RoomSceneGraph::resolve_overlays_from_graph()
{
    if (overlays_resolved_) return;
    if (!G_ or params_ == nullptr) return;

    // ── WAIT, then refuse. "Not yet" is not "never" ────────────────────────────────────────────
    // The robot node arrives over DDS and robot_concept writes `scenario_name` onto it on its first
    // cycle, so a room_concept that starts a second earlier sees a graph that is merely INCOMPLETE.
    // Refusing on that is a startup-order race dressed up as a configuration error, and it sends the
    // reader to edit a config file that was already correct. So poll for a bounded time first; only
    // a timeout is evidence that the attribute is genuinely absent.
    // Blocking here is safe and needs no Qt event loop: the CRDT store is written by the FastDDS
    // reader threads themselves, and the graph API serialises reads with its own shared_mutex. It is
    // the queued SIGNALS that need the loop, and we are not waiting on one.
    constexpr int  kPollMs    = 100;
    constexpr auto kWaitMs    = 5000;
    const bool     need_scen  = not params_->scenario_overlays.empty();
    std::vector<DSR::Node> robot_nodes;
    bool announced = false;
    for (int waited = 0; ; waited += kPollMs)
    {
        robot_nodes = G_->get_nodes_by_type("robot");
        const bool have_node = not robot_nodes.empty();
        const bool have_scen = have_node and not need_scen ? true
                             : have_node and G_->get_attrib_by_name<scenario_name_att>(robot_nodes.front())
                                   .transform([](const auto& s) { return not s.get().empty(); })
                                   .value_or(false);
        if (have_node and have_scen) break;
        if (waited >= kWaitMs)
        {
            if (not have_node)
                qWarning() << "[room] no type-\"robot\" node after" << kWaitMs
                           << "ms: platform/scenario overlays not applied. The agent would run the"
                              " shared values, which is wrong for anything physical.";
            break;   // the scenario case is reported by the refusal below, which names the node
        }
        if (not announced)
        {
            announced = true;
            qInfo() << "[room] waiting up to" << kWaitMs << "ms for"
                    << (robot_nodes.empty() ? "the robot node" : "`scenario_name` on the robot node")
                    << "— start robot_concept first if this times out";
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(kPollMs));
    }
    if (robot_nodes.empty()) return;
    overlays_resolved_ = true;
    const std::string robot_name = robot_nodes.front().name();
    overlay_robot_name_ = robot_name;
        // ── The platform overlay, applied HERE because this is where the robot names itself ──────
        // One config for every robot: the shared 95% is written once, and the handful of values that
        // are PHYSICAL — measured on one machine and meaningless on another — come from a per-robot
        // section. Keeping two whole files apart so those few could differ is what let the rest
        // drift, and the drift is what cost the time: a producer fix that landed and was ignored
        // because a flag was true in one file and false in the other.
        // ★ ANNOUNCED, never silent. A machine quietly running another machine's constants is the
        //   failure this exists to prevent, so it says what it changed — and says so too when a
        //   robot has no section, because "nothing was overlaid" and "the overlay did not match"
        //   look identical in the values afterwards.
        // ── SCENARIO: where the robot is, which is not what it is ───────────────────────────────
        // ★ REFUSES TO START if the attribute is absent. Falling back to whatever layout happens to
        //   be in the file would localise the robot against the wrong floor plan — and it would look
        //   like a localiser fault, not a configuration one, because every number downstream stays
        //   self-consistent. There is no safe default for "which building am I in".
        //   Absent means robot_concept did not publish it: either it predates scenario_name, or its
        //   own `scenario` key is unset. Both are fixed in one line, and neither is worth guessing.
        if (not params_->scenario_overlays.empty())
        {
            const auto sc = G_->get_attrib_by_name<scenario_name_att>(robot_nodes.front());
            if (not sc.has_value() or sc.value().get().empty())
            {
                qCritical() << "[room] REFUSING TO START: robot node"
                            << QString::fromStdString(robot_name) << "carries no `scenario_name`"
                            << "after waiting" << kWaitMs << "ms,"
                            << "and this config defines scenario overlays. room_concept AUTHORS the"
                            << "room polygon that every other agent reads, so guessing the layout"
                            << "would put the whole fleet in the wrong building. Set `scenario` in"
                            << "the robot_concept config THAT IS ACTUALLY RUNNING — check its command"
                            << "line, not the config you expect it to use — and restart it.";
                rc::StatusReporter::fatal("REFUSING TO START: robot node " + robot_name + " carries no "
                                          "`scenario_name` and this config defines scenario overlays. Set "
                                          "`scenario` in the robot_concept config that is actually running.");
                std::exit(EXIT_FAILURE);
            }
            const std::string scen = sc.value().get();
            overlay_scenario_name_ = scen;
            if (not params_->scenario_overlays.contains(scen))
            {
                qCritical() << "[room] REFUSING TO START: scenario" << QString::fromStdString(scen)
                            << "has no section in this config. Add [Scenario."
                            << QString::fromStdString(scen) << "] naming its RoomLayoutSvg, or the"
                            << "agent would load some other building's floor plan.";
                rc::StatusReporter::fatal("REFUSING TO START: scenario " + scen + " has no [Scenario."
                                          + scen + "] section in this config.");
                std::exit(EXIT_FAILURE);
            }
            const auto changed = params_->apply_scenario(scen);
            QStringList l;
            for (const auto& c : changed) l << QString::fromStdString(c);
            qInfo() << "[room] scenario" << QString::fromStdString(scen)
                    << (changed.empty() ? "matched; its section equals the shared values"
                                        : QString("applied: %1").arg(l.join(", ")).toUtf8().constData());
        }

        if (not params_->platform_overlays.empty())
        {
            const auto changed = params_->apply_platform(robot_name);
            if (changed.empty())
            {
                const bool have = params_->platform_overlays.contains(robot_name);
                qInfo() << "[room] platform overlay:" << QString::fromStdString(robot_name)
                        << (have ? "matched, nothing to change (its section equals the shared values)"
                                 : "has NO section — running the shared defaults, which is correct only"
                                   " if none of the physical constants differ on this machine");
            }
            else
            {
                QStringList l;
                for (const auto& c : changed) l << QString::fromStdString(c);
                qInfo() << "[room] platform overlay for" << QString::fromStdString(robot_name)
                        << "applied:" << l.join(", ");
            }
        }
}

void RoomSceneGraph::check_init_graph_is_valid()
{
    if (!G_) { qWarning() << "dsr_init_graph: DSR graph not available"; return; }

    // Resolve the root/world node by type (name may vary, e.g. "root", "world")
    const auto root_nodes = G_->get_nodes_by_type("root");
    if (!root_nodes.empty())
        dsr_world_id_ = root_nodes.front().id();
    else { qWarning() << "dsr_init_graph: no 'root' type node found in graph"; return; }

    // Resolve the robot node by type
    const auto robot_nodes = G_->get_nodes_by_type("robot");
    if (!robot_nodes.empty())
        dsr_robot_id_ = robot_nodes.front().id();
    else { qWarning() << "dsr_init_graph: no 'robot' type node found in graph"; return; }

    // Optimise in the SAME frame we publish the robot↔room RT onto — the type-"robot" node itself.
    // The RT edge is written parent=<robot node>→child=room, so the SDF must fit the lidar in THAT
    // node's frame; otherwise the published pose is off by the fixed <robot>→base offset (e.g. Shadow→
    // body ≈ 4.5 cm z here) — a z-only error today, but wrong to publish. Deriving the frame from the
    // robot node (instead of a hardcoded "body") locks the optimisation frame to the write target so
    // they can never drift. Empty LIDAR_ROBOT_FRAME = auto-derive; a non-empty config value overrides.
    if (params_ != nullptr)
    {
        const std::string robot_name = robot_nodes.front().name();
        if (params_->LIDAR_ROBOT_FRAME.empty())
        {
            params_->LIDAR_ROBOT_FRAME = robot_name;
            qInfo() << "[room] optimisation/lidar frame derived from robot node ="
                    << QString::fromStdString(robot_name)
                    << "(robot↔room RT now published in this frame — no base offset)";
        }
        else if (params_->LIDAR_ROBOT_FRAME != robot_name)
            qWarning() << "[room] LIDAR_ROBOT_FRAME =" << QString::fromStdString(params_->LIDAR_ROBOT_FRAME)
                       << "differs from the robot node" << QString::fromStdString(robot_name)
                       << "— the published robot↔room RT will carry that frame's offset. Set it empty to auto-derive.";

        resolve_overlays_from_graph();   // idempotent: normally already done before the SVG load
    }

    load_robot_body_dimensions_from_graph();
}


// ═══════════════════════════════════════════════════════════════════════════════════════════════════════════
// LAYOUT REFINEMENT AFTER PROMOTION (2026-10-10, layout_refiner.h)
// ═══════════════════════════════════════════════════════════════════════════════════════════════════════════
void RoomSceneGraph::update_outline_information(const std::vector<Eigen::Vector2f>& ring_pub, const std::vector<Eigen::Vector2f>& surf,
                                                const std::vector<float>& cs, bool publish)
{
    if (ring_pub.size() < 4) return;
    if (staged_outline_prior_.has_value() and outline_info_ring_.empty())   // the warm start's room: see stage_outline_prior
    {
        const auto staged = std::exchange(staged_outline_prior_, std::nullopt);
        set_outline_prior(staged->first, staged->second);
    }
    bool same = ring_pub.size() == outline_info_ring_.size();
    for (std::size_t i = 0; same and i < ring_pub.size(); ++i) same = (ring_pub[i] - outline_info_ring_[i]).norm() < 1e-3f;
    if (not same)   // a surveyed room's first period (no prior), or an edit: unmoved edges keep their prior
    {
        outline_info_prior_ = rc::outline::carry_through_edit(outline_info_ring_, outline_info_prior_, ring_pub);
        outline_info_ring_ = ring_pub;
    }
    outline_info_live_ = refiner_.edge_information(ring_pub, surf, cs);
    if (not publish) return;
    auto rn = G_->get_node(dsr_room_id_);
    if (not rn.has_value()) return;
    G_->add_or_modify_attrib_local<delimiting_polygon_cov_att>(rn.value(), polygon_cov_attr(ring_pub, T_pub_int_));
    if (const auto info = polygon_info_attr(ring_pub, T_pub_int_); not info.empty())
        G_->add_or_modify_attrib_local<delimiting_polygon_info_att>(rn.value(), info);
    G_->update_node(rn.value());
}

void RoomSceneGraph::step_layout_refiner(const rc::RoomConcept::UpdateResult& res)
{
    if (room_concept_->crossing()) return;   // the room left is frozen while one of its doors is crossed (v4, step 4)
    if (not free_space_.has_value() or not res.slam_pose_valid) return;
    resolve_lidar_origin();
    // ── accumulate at the SHADOW SLAM pose, never the SDF pose: the evidence must not depend on the model it judges ──
    Eigen::Affine2f slam = Eigen::Affine2f::Identity();
    slam.translation() = res.slam_pose.head<2>();
    slam.linear() = Eigen::Rotation2Df(res.slam_pose.z()).toRotationMatrix();
    const Eigen::Affine2f pose_pub = T_pub_int_ * slam;
    const auto pts = room_concept_->filter_through_door(res.lidar_scan);
    std::vector<Eigen::Vector2f> ends; ends.reserve(pts.size());
    for (const auto& p : pts) if (p.allFinite()) ends.push_back(pose_pub * p.head<2>());
    free_space_->add_scan(pose_pub * lidar_origin_, ends);

    // ── evaluate, throttled ─────────────────────────────────────────────────────────────────────────────────
    // ★kRefinePeriodMs is a CPU budget (one proposal ~ tens of ms on a 5 cm raster), not a model constant: the
    // criterion is the same at any period; only how soon an edit that pays is noticed changes.
    constexpr std::int64_t kRefinePeriodMs = 5000;
    const std::int64_t now = steady_ms();
    if (now - refine_last_ms_ < kRefinePeriodMs) return;
    refine_last_ms_ = now;
    // ★ A RE-ENTERED ROOM IS NOT RE-REFINED FROM THE DOORWAY (2026-10-18). Its outline is the one refined during its
    //   own survey; the free-space record restarts empty at the crossing, so five seconds later it holds only the
    //   cone visible from the doorway, and every part of the outline outside that cone reads as claimed-but-unswept.
    //   Live try54: 5 s after "room_1 RE-ENTERED", the refiner slid two edges ~0.3 m and cut a 4.1 m² notch, door_1
    //   was then seated 2.1 m inside the room, the through-door returns became a 1.4 m misfit, and the localiser
    //   searched itself 6 m away. Evidence still accumulates (it costs nothing and is the record a later survey
    //   would start from); the remembered outline is just not edited on this visit.
    std::vector<Eigen::Vector2f> surf, fr, fo; std::vector<float> cs, cf;
    free_space_->evidence_cells(surf, fr, &cs, &cf, &fo);
    const auto poly_pub = published_polygon();
    if (poly_pub.size() < 4) return;
    // ★ THE OUTLINE'S POSTERIOR IS UPDATED ON EVERY VISIT, EDITED OR NOT (2026-12-05, outline_information.h): what this
    //   visit's evidence says about each edge is added to what memory restored. Only the EDIT is withheld on a recalled
    //   visit (below); the information about where the remembered walls are is exactly what that evidence measures.
    update_outline_information(poly_pub, surf, cs, true);
    if (recalled_visit_) return;
    {   // the refiner's EXACT inputs, so a refinement can be replayed offline without re-deriving the evidence
        // (a replay rebuilt from the LiDAR recording did not reproduce the live edits on synthetic room 2)
        if (not refine_in_bin_.is_open()) refine_in_bin_.open("tmp/refine_input.bin", std::ios::binary | std::ios::trunc);
        const auto put = [&](const auto& v) { refine_in_bin_.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
        const auto put_pts = [&](const std::vector<Eigen::Vector2f>& P, const std::vector<float>* c)
        {
            put(static_cast<std::uint32_t>(P.size()));
            for (std::size_t i = 0; i < P.size(); ++i)
            { put(P[i].x()); put(P[i].y()); if (c) put(i < c->size() ? (*c)[i] : 1.f); }
        };
        put(static_cast<std::int64_t>(res.timestamp_ms));
        put_pts(poly_pub, nullptr); put_pts(surf, &cs); put_pts(fr, &cf);
        refine_in_bin_.flush();
        // the free cells' mean beam origins, aligned with `fr`, in a SIDE tape (the main tape's readers stay valid)
        if (not refine_origin_bin_.is_open()) refine_origin_bin_.open("tmp/refine_free_origin.bin", std::ios::binary | std::ios::trunc);
        const auto put_o = [&](const auto& v) { refine_origin_bin_.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
        put_o(static_cast<std::int64_t>(res.timestamp_ms)); put_o(static_cast<std::uint32_t>(fo.size()));
        for (const auto& o : fo) { put_o(o.x()); put_o(o.y()); }
        refine_origin_bin_.flush();
    }
    // the room's doorways (published frame): an outline never grows through one (layout_refiner.h, grows_through_doorway)
    std::vector<rc::refine::Doorway> doorways;
    for (const auto& d : room_concept_->door_apertures())
        doorways.push_back({.a = T_pub_int_ * d.a, .b = T_pub_int_ * d.b, .depth = d.half_depth});
    doorways.insert(doorways.end(), unfound_openings_.begin(), unfound_openings_.end());   // a hypothesised doorway is where the room ends too
    auto R = refiner_.propose(poly_pub, surf, fr, cs, cf, doorways, fo, pool_regions_);
    refine_contested_ = R.contested;
    if (not refine_csv_.is_open())
    {
        refine_csv_.open("tmp/layout_refine.csv", std::ios::out | std::ios::trunc);
        refine_csv_.imbue(std::locale::classic());
        refine_csv_ << "ts_ms,surface_cells,free_cells,sigma_m,eps,ell_m,kappa,nll_before,nll_after,edits,verts,contested_cells,slam_vs_sdf_m\n";
    }
    refine_csv_ << res.timestamp_ms << ',' << surf.size() << ',' << fr.size() << ',' << R.sigma << ',' << R.eps << ',' << R.ell
                << ',' << R.kappa << ',' << R.nll_before << ',' << R.nll_after << ',' << R.edits.size() << ',' << R.polygon.size()
                << ',' << R.contested.size() << ',' << room_concept_->slam_disagreement() << '\n';
    refine_csv_.flush();   // one row per evaluation (every few seconds): flush so the file is readable live
    if (R.edits.empty()) { publish_wall_seen_prob(); return; }   // the evidence grew: P(seen) of the walls with it
    for (const auto& e : R.edits)
    {   // extend/notch carry a CELL COUNT (a rectangle, no edge); the others an offset in metres along edge `e.edge`
        const bool area = (e.kind == "extend" or e.kind == "notch");
        const float cell = refiner_.params().cell;   // the refiner's evidence raster
        if (area)
            qInfo().noquote() << QString("[room][refine] %1 rectangle %2 m2: gain %3 nats").arg(QString::fromStdString(e.kind)).arg(e.value * cell * cell, 0, 'f', 3).arg(e.gain, 0, 'f', 1);
        else
            qInfo().noquote() << QString("[room][refine] %1 edge %2 by %3 m: gain %4 nats").arg(QString::fromStdString(e.kind)).arg(e.edge).arg(e.value, 0, 'f', 3).arg(e.gain, 0, 'f', 1);
    }
    // ── upload: the given room (internal frame) and the published polygon, same frame, no re-anchor ─────────
    const Eigen::Affine2f T_int_pub = T_pub_int_.inverse();
    std::vector<Eigen::Vector2f> L; L.reserve(R.polygon.size());
    for (const auto& v : R.polygon) L.push_back(T_int_pub * v);
    room_concept_->refine_given_layout(L);
    auto rn = G_->get_node(dsr_room_id_);
    if (not rn.has_value()) return;
    std::vector<float> px, py;
    for (const auto& v : R.polygon) { px.push_back(v.x()); py.push_back(v.y()); }
    rn->attrs()[delimiting_polygon_x_str.data()] = DSR::Attribute{px, 0, 0};
    rn->attrs()[delimiting_polygon_y_str.data()] = DSR::Attribute{py, 0, 0};
    update_outline_information(R.polygon, surf, cs, false);   // edited edges lose their prior (outline_information.h)
    G_->add_or_modify_attrib_local<delimiting_polygon_cov_att>(rn.value(), polygon_cov_attr(R.polygon, T_pub_int_));
    if (const auto info = polygon_info_attr(R.polygon, T_pub_int_); not info.empty())
        G_->add_or_modify_attrib_local<delimiting_polygon_info_att>(rn.value(), info);
    if (G_->update_node(rn.value()))
    {
        fs_published_ = R.polygon; published_polygon_verts_ = R.polygon.size();
        save_learnt_layout(R.polygon, "refined");
        sync_walls_to_polygon(R.polygon);   // rule 1: the walls (and the doors on them) follow the refined outline
        publish_wall_seen_prob();
    }
}

}  // namespace rc
