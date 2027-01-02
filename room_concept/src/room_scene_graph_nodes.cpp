// RoomSceneGraph nodes: room creation, wall node CRUD/sync, floor OBJ mesh generation, and node cleanup.
#include "room_scene_graph.h"
#include "room_scene_graph_internal.h"
#include "wall_support.h"
#include "wall_sync.h"
#include "../../common/room_resolve/room_resolve.h"
#include "../../common/graph_provenance/creation_stamp.h"
#include "../../common/rt_write/rt_write.h"
#include "../../common/status_stream/status_sink.h"
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <filesystem>
#include <fstream>
#include <locale>
#include <string>
#include <string_view>
#include <vector>
#include <QString>
#include <QtCore/qdebug.h>

namespace rc
{
using namespace room_sg_detail;

namespace
{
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

    // First room is named `room_1` with explicit `room_id = 1`; later rooms are `room_<k>` (step_proto_room).
    // Never hard-code the room name elsewhere; consumers resolve the active room frame via rc::room::current_room_frame.
    DSR::Node room_node = DSR::Node::create<room_node_type>("room_1");
    G_->add_or_modify_attrib_local<room_id_att>(room_node, static_cast<std::uint64_t>(1));
    room_node.attrs()[delimiting_polygon_x_str.data()] = DSR::Attribute{polygon_x, 0, 0};
    room_node.attrs()[delimiting_polygon_y_str.data()] = DSR::Attribute{polygon_y, 0, 0};
    G_->add_or_modify_attrib_local<delimiting_polygon_cov_att>(room_node, polygon_cov_attr(room_polygon, Eigen::Affine2f::Identity()));
    // Publish the LiDAR-measured ceiling height when available; otherwise fall back to params_->room_height.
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
// One floor and one wall set per room: room_1 uses unprefixed floor/wall_<i>/meshes/floor.obj;
// other rooms prefix `<room_name>_` so walls and floors never collide across rooms.
RoomSceneGraph::WallNaming RoomSceneGraph::wall_naming(const std::string& room_name)
{
    const bool first_room = room_name == "room_1" or room_name == "room";
    const std::string prefix = first_room ? std::string{} : room_name + "_";
    return {first_room, prefix, prefix + "floor"};
}

std::vector<DSR::Node> RoomSceneGraph::own_wall_nodes(const WallNaming& nm) const
{
    std::vector<DSR::Node> out;
    const auto own_floor = G_->get_node_info(nm.floor_name);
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
    // Floor->room is identity, so (mid, yaw) is in room coordinates. Use the static RT writer because a
    // wall pose is a re-estimated parameter rather than a time series, so timestamped queries never clamp.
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
        // Any outgoing edge from a wall is a foreign child (e.g. door_concept's RT wall->door); compute its
        // room-frame position (wall RT o child RT; floor->room is identity) to match the wall to its new edge.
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
        rt_api_->insert_or_assign_edge_RT_static(floor.value(), w.id(),   // a parameter, not a time series (see insert_wall_node)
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

// Publish P(wall is real) as obj_exist_prob on each wall node (rc::walls::wall_real_prob, wall_support.h),
// using the refiner's fitted sigma/eps/ell and R_eff = A/P; never-observed stretches contribute nothing
// (unobserved walls read prior 0.5). Not published before the refiner's first fit, and skipped on a recalled
// visit so the fresh doorway raster does not overwrite the remembered probabilities.
void RoomSceneGraph::publish_wall_seen_prob()
{
    if (not G_ or not free_space_.has_value() or recalled_visit_ or dsr_room_id_ == 0) return;
    const auto room = G_->get_node_info(dsr_room_id_);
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

    // Scope floor and wall lookup to this room only (wall_naming).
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


    // A room node without a `level` cannot parent an RT edge (DSR throws). Defer floor/wall creation if a
    // newly synced room node has not received its attributes yet.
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
    // Delete only this agent's own intentions by name; other agents own their own has_intention nodes
    // (LIFECYCLE ownership) and remove them on their own exit. Deleting the room drops their edges.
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
}  // namespace rc
