/*
 * common/nbv/graph_obstacles.h  —  the DSR-side companion to viewpoint_score.h: read the other objects in the
 * graph as viewpoint obstacles. Header-only.
 *
 * Split from viewpoint_score.h on purpose: that header is pure geometry (Eigen only) and stays testable in a
 * standalone harness with no graph, no Qt and no DDS. This one is the thin adapter that knows where the
 * footprints live. Include it only from an agent.
 *
 * Every concept agent needs the identical query — "which other objects could I stand inside, or have to look
 * through?" — and each had (or was about to grow) its own copy. Two mistakes were already live in the two
 * copies that existed, and both were SILENT:
 *
 *   1. They read the DEPRECATED int attributes obj_width / obj_depth. Nothing in this tree writes those; the
 *      agents publish width_m / depth_m (float, metres). Guarded by has_value(), the loop skipped every node
 *      and the function always returned an EMPTY list — the obstacle and line-of-sight logic never ran at all.
 *   2. They pre-inflated each footprint by the robot radius before returning it. That is right for "can I
 *      stand here" and wrong for "can I see through there": a box inflated by 0.6 m casts a shadow 0.6 m
 *      wider than the object does, marking clear sightlines blocked. rc::nbv inflates internally, for the
 *      stand-inside test only, from the robot_radius_m argument — so TRUE extents belong here.
 */

#pragma once

#include <cstdint>
#include <string>
#include <cstdio>
#include <vector>

#include <dsr/api/dsr_api.h>
#include <dsr/api/dsr_inner_eigen_api.h>

#include "viewpoint_score.h"
#include "identified_obstacle.h"   // IdentifiedObstacle + identified_obstacle(): the pure footprint arithmetic
#include "../rt_covariance/rt_covariance_block.h"   // CS1: rc::rtcov::position_cov_xy — the footprint's position covariance
#include "../room_resolve/room_resolve.h"   // rc::room::current_room_frame — the room is room_1/room_2/…, never the literal "room"
#include "../interaction_anchor/interaction_anchor.h"   // rc::interaction::is_anchor — a robot-relative copy is not an obstacle

namespace rc::nbv
{

// Every fitted object in the graph except `self_id`, as TRUE oriented footprints in the room frame.
//
// Nodes without a fitted footprint yet (no width_m/depth_m, or zero extent) are skipped: an object we cannot
// size is one we cannot reason about geometrically, and inventing a size for it would fabricate occlusion.
// ts==0 on get_transformation_matrix ⇒ MAIN-THREAD ONLY (the InnerEigenAPI ts==0 cache is unlocked; see
// CLAUDE.md). Every current caller is on the compute/main thread.
// The same footprints WITH the identity of the node they came from. Obstacle stays pure geometry (it is the
// input to the standalone-testable viewpoint scorer), so identity rides alongside rather than inside it.
// rc::exclusion needs it: "somebody else already claims this space" is not a useful thing to log without
// saying WHO, and a claim has to be recognisable across cycles.
//
// ★AND THE VERTICAL BAND, added 2026-08-16 — the z was always in the RT matrix and was being thrown away.
// A footprint alone cannot answer "is this space already taken": a kitchen has a hood over a worktop, a wall
// unit over a base unit and a bottle on a table, and in plan view each of those pairs reads as one object
// fully inside another. Measured on the live run: hood_1 (z 1.99..2.28) sits 100.0% inside the footprint of
// cabinet_w13_base (z 0.02..0.76), so the explained-away rule was discarding ~0.97 m of the very wall run
// the cabinet was fitting, as "already explained" by something 1.2 m above it.
//
// The convention is uniform and deliberate across the fleet (see the identical comment in every
// <concept>_scene_graph.cpp): NODE ORIGIN = BASE, top = origin.z + height_m. So the band is
// [M(2,3), M(2,3) + height_m] and needs no per-concept adapter.
//
// z1 <= z0 means UNKNOWN vertical extent (no height_m published). Callers must read that as "spans every
// height" so an unsized node keeps its old, purely-2-D behaviour rather than silently ceasing to claim.
// IdentifiedObstacle and its footprint arithmetic live in identified_obstacle.h (pure: door_concept's DoorCore
// rebuilds the same obstacles from a recorded snapshot).

// How many `object` / `box` nodes the walk SAW (before any footprint filter) — a free by-product of the walk, for an agent's
// per-cycle cost line (door_concept/src/cycle_cost.h): what scales with the shared graph is exactly this.
struct NodeCounts { std::size_t objects = 0, boxes = 0; };

inline std::vector<IdentifiedObstacle> collect_graph_obstacles_identified(DSR::DSRGraph& G,
                                                                          DSR::InnerEigenAPI* inner_eigen,
                                                                          std::uint64_t self_id,
                                                                          NodeCounts* counts = nullptr,
                                                                          bool with_existence = false)
{
    std::vector<IdentifiedObstacle> obs;
    if (inner_eigen == nullptr)
        return obs;
    // Resolved ONCE: the room cannot change mid-loop, and current_room_frame walks the graph.
    const std::string room_frame = rc::room::current_room_frame(G);
    // CS1 (opt-in, like with_height: lands inert). The producer's belief rides on the footprint: p_exists from obj_exist_prob and the
    // footprint's room-frame position covariance from the RT edge's rt_covariance, so a planner prices a phantom as a phantom and an
    // uncertain object as a smear — the same two facts the controller's tracker reads. A node that states no belief stays the hard
    // footprint (p_exists = 1), OX1's no-belief rule. The covariance is the room-frame one only when the room IS the node's parent.
    std::uint64_t room_id = 0;
    if (with_existence)
        if (const auto rn = G.get_node_info(room_frame); rn.has_value()) room_id = rn->id();
    for (const char* type : {"object", "box"})
        for (const auto& n : G.get_nodes_by_type(type))
        {
            if (counts != nullptr)
                ++(type[0] == 'o' ? counts->objects : counts->boxes);
            if (n.id() == self_id)
                continue;
            // An interaction anchor (`<object>@robot`) is a robot-relative COPY of an object hung from the robot
            // during an execution: it carries the original's size, so read here it is a second, door-sized
            // obstacle at the robot's own pose. The original is already in this list.
            if (rc::interaction::is_anchor(G, n))
                continue;
            const std::optional<float> w = G.get_attrib_by_name<width_m_att>(n);
            const std::optional<float> d = G.get_attrib_by_name<depth_m_att>(n);
            if (not has_footprint(w, d))
                continue;
            const auto tr = inner_eigen->get_transformation_matrix(room_frame, n.name(), 0);
            if (not tr.has_value())   // ALWAYS check: a missing node/edge in the RT chain returns nullopt
                continue;
            const std::optional<float> hm = G.get_attrib_by_name<height_m_att>(n);
            obs.push_back(identified_obstacle(n.name(), n.id(), w.value(), d.value(), hm, tr.value().matrix()));
            if (with_existence)
                if (const auto pe = G.get_attrib_by_name<obj_exist_prob_att>(n); pe.has_value() and std::isfinite(pe.value())
                                                                                  and pe.value() >= 0.0f and pe.value() < 1.0f)
                {
                    auto& fp = obs.back().fp;
                    fp.p_exists = pe.value();
                    const auto parent = G.get_attrib_by_name<parent_att>(n);
                    if (room_id != 0 and parent.has_value() and parent.value() == room_id)
                        if (const auto e = G.get_edge(room_id, n.id(), "RT"); e.has_value())
                            if (const auto rc_att = G.get_attrib_by_name<rt_covariance_att>(e.value()); rc_att.has_value())
                                if (const auto c = rc::rtcov::position_cov_xy(rc_att.value().get()); c.has_value())
                                { fp.cov_xx = (*c)(0, 0); fp.cov_xy = (*c)(0, 1); fp.cov_yy = (*c)(1, 1); }
                }
        }
    return obs;
}

// The geometry-only view every existing caller uses. ONE walk of the graph, two projections of it — adding a
// second loop here is exactly the duplication this file was written to end.
//
// ★`with_height` DEFAULTS OFF, AND THAT DEFAULT IS THE WHOLE POINT. Leaving the band unset makes every
// obstacle infinitely tall, which is what the sight test did before it could reason about z. That
// over-occludes ⇒ visible_fraction too low ⇒ p_detect too low ⇒ absence charged too weakly ⇒ objects are
// HELD. Held is the recoverable error; the honest 3-D answer raises p_detect and therefore REMOVES more,
// and it would do so on top of a detector envelope that is still flagged UNCALIBRATED. So the geometry
// lands correct and inert: pass true only where the result is being measured against detect_probe.
//
// ★ONE WALK PER CYCLE, FILTERED PER CALLER. The self-exclusion is a pure filter on the node id, so a caller that
// needs the set "without door X" for several X in one cycle walks the graph ONCE (collect_graph_obstacles_identified
// with self_id = 0) and calls obstacles_excluding() per X. The result is identical to collect_graph_obstacles(G, ie, X)
// by construction — that function is now this same pair. (PF2: the walk is get_nodes_by_type copies + an RT walk per
// node, and was repeated per door per cycle.)
inline std::vector<Obstacle> obstacles_excluding(const std::vector<IdentifiedObstacle>& all, std::uint64_t self_id,
                                                 bool with_height = false)
{
    std::vector<Obstacle> obs;
    obs.reserve(all.size());
    for (const auto& o : all)
    {
        if (o.id == self_id)
            continue;
        obs.push_back(o.fp);
        if (with_height) { obs.back().z0 = o.z0; obs.back().z1 = o.z1; }
    }
    return obs;
}

inline std::vector<Obstacle> collect_graph_obstacles(DSR::DSRGraph& G, DSR::InnerEigenAPI* inner_eigen,
                                                    std::uint64_t self_id, bool with_height = false, bool with_existence = false)
{
    return obstacles_excluding(collect_graph_obstacles_identified(G, inner_eigen, 0, nullptr, with_existence), self_id, with_height);
}

// ─── the camera model, read from the graph ────────────────────────────────────────────────────────────────
//
// ★MUST BE CALLED PER CYCLE, NOT ONCE AT STARTUP. The zed node's intrinsics are published by robot_concept
// when RGB frames start arriving (cam_rgb_focalx/focaly/width/height), so an agent that reads them in
// initialize() is racing the producer. Losing that race is SILENT and its failure mode is specific and bad:
// fy/H unavailable ⇒ vfov stays 0 ⇒ has_vertical() false ⇒ the fill model collapses to HORIZONTAL-ONLY, which
// is precisely the bug rc::nbv exists to fix. Measured on the live 0.64 x 0.64 x 1.92 m refrigerator belief:
// fully bound → 3.43 m stand-off from the face; vfov missing → 0.64 m. Same code, same object, one missing
// attribute, and the second one drives the robot nose-to-nose with the box.
//
// So: call this every cycle and pass the result in. It is two graph reads and one inner_eigen lookup — far
// cheaper than being wrong, and it self-heals the moment the producer comes up. `env` is the agent's detector
// envelope (config-driven); the returned Sensor carries it so the caller has one complete object.
//
// A missing zed node / camera API / room→zed transform leaves the corresponding field at its DEFAULT, which
// for vfov means "no vertical channel". Callers that want to notice should check has_vertical().
inline Sensor sensor_from_graph(DSR::DSRGraph& G, DSR::InnerEigenAPI* inner_eigen,
                                const rc::detect::DetectorEnvelope& env = {})
{
    Sensor s;
    s.env = env;
    const auto zed = G.get_node("zed");
    if (not zed.has_value())
        return s;
    if (auto cam = G.get_camera_api(zed.value()); cam)
    {
        const float fx = cam->get_focal_x(), fy = cam->get_focal_y();
        const float W  = static_cast<float>(cam->get_width()), H = static_cast<float>(cam->get_height());
        if (fx > 0.0f and W > 0.0f) s.hfov_rad = 2.0f * std::atan(0.5f * W / fx);
        if (fy > 0.0f and H > 0.0f) s.vfov_rad = 2.0f * std::atan(0.5f * H / fy);
    }
    // Mount height in ROOM frame — NOT the proto's body-relative z: the room floor datum is offset from the
    // body origin (~3 cm) and the object z-spans are room-frame, so mixing them biases the binding axis.
    // ts==0 ⇒ MAIN THREAD ONLY (the InnerEigenAPI ts==0 cache is unlocked; CLAUDE.md).
    if (inner_eigen != nullptr)
        if (const auto rtz = inner_eigen->get_transformation_matrix(rc::room::current_room_frame(G), "zed", 0); rtz.has_value())
            s.height_m = static_cast<float>(rtz.value()(2, 3));

    // Say ONCE what is missing. Silence is what made this class of failure expensive: an incomplete model
    // still produces a confident answer, so the only visible symptom was a robot parked against a box. The
    // height_m case is the long one — room->zed needs the ROOM node, so it can stay 0 for many seconds after
    // the intrinsics have arrived. Callers refuse via Sensor::complete(); this just makes the wait legible.
    static bool announced = false;
    if (not announced and not s.complete())
    {
        announced = true;
        std::fprintf(stderr, "[nbv] camera model INCOMPLETE — no viewpoint will be proposed until it fills in "
                             "(hfov=%.1f deg vfov=%.1f deg height=%.2f m).%s%s\n",
                     s.hfov_rad * 57.29578f, s.vfov_rad * 57.29578f, s.height_m,
                     s.has_vertical() ? "" : "  MISSING: vfov (zed cam_rgb_focaly/height).",
                     s.height_m > 1e-3f ? "" : "  MISSING: mount height (room->zed; needs the ROOM node).");
    }
    return s;
}

}  // namespace rc::nbv
