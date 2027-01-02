/*
 * bottle_scene_graph.cpp — DSR node/RT I/O for bottle_concept.
 */

#include "bottle_scene_graph.h"

#include "../../common/rt_covariance/rt_covariance.h"   // rc::rtcov::publish (SHARED)
#include "../../common/rt_write/rt_write.h"   // rc::rt::discard — the shared, commented discard of a timed RT write's result

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <print>
#include <utility>

#include <QDebug>
#include "../../common/graph_provenance/creation_stamp.h"   // rc::provenance::stamp_creation
#include "../../common/room_resolve/room_resolve.h"   // rc::room::current_room_frame — the room is room_1/room_2/…, never the literal "room"

namespace rc {

BottleSceneGraph::BottleSceneGraph(std::shared_ptr<DSR::DSRGraph> graph,
                                   DSR::RT_API* rt_api,
                                   DSR::InnerEigenAPI* inner_eigen,
                                   BottleConfig& cfg,
                                   std::function<void()> relayout)
    : G_(std::move(graph)), rt_api_(rt_api), inner_eigen_(inner_eigen), cfg_(cfg),
      relayout_(std::move(relayout))
{}

void BottleSceneGraph::set_chain_cov_source(DSR::InnerGaussianAPI* gaussian, std::string source_frame, bool enabled)
{
    gaussian_          = gaussian;
    chain_src_frame_   = std::move(source_frame);
    chain_cov_enabled_ = enabled and (gaussian_ != nullptr) and not chain_src_frame_.empty();
}

// ★THE ONE BOTTLE-SPECIFIC FACT: what a bottle may stand on. A microwave would pass {"cabinet", "table"};
// the mechanism does not change. Names, not types — every fitted object is node type "object" with its class
// in the name (see the object-type migration).
static constexpr std::string_view kSupportPrefixesArr[] = {"table"};
static constexpr std::span<const std::string_view> kSupportPrefixes{kSupportPrefixesArr};

std::optional<DSR::Node> BottleSceneGraph::find_table_node(float bx, float by) const
{
    if (not inner_eigen_)
        return std::nullopt;
    const auto t = G_->get_node("table");           // bootstrap/room-created static surface
    if (not t.has_value())
        return std::nullopt;
    const float w = G_->get_attrib_by_name<width_m_att> (t.value()).value_or(0.0f);
    const float d = G_->get_attrib_by_name<depth_m_att> (t.value()).value_or(0.0f);
    const float h = G_->get_attrib_by_name<height_m_att>(t.value()).value_or(0.0f);
    if (h <= 0.0f)
        return std::nullopt;
    // Table origin (its base) expressed in the room frame — a Vector3d, so no Transform-block hazard.
    const auto org = inner_eigen_->transform(rc::room::current_room_frame(*G_), Mat::Vector3d(0.0, 0.0, 0.0), "table", 0);
    if (not org.has_value())
        return std::nullopt;
    // Footprint gate (loose, yaw-agnostic): the bottle centre must lie over the table.
    const float half = 0.5f * std::max(w, d) + 0.10f;
    if (std::hypot(bx - static_cast<float>(org->x()), by - static_cast<float>(org->y())) > half)
        return std::nullopt;
    return t;
}

std::optional<float> BottleSceneGraph::find_table_top(float bx, float by) const
{
    const auto t = find_table_node(bx, by);
    if (not t.has_value())
        return std::nullopt;
    const float h = G_->get_attrib_by_name<height_m_att>(t.value()).value_or(0.0f);
    const auto org = inner_eigen_->transform(rc::room::current_room_frame(*G_), Mat::Vector3d(0.0, 0.0, 0.0), "table", 0);
    if (not org.has_value())
        return std::nullopt;
    return static_cast<float>(org->z()) + h;       // table top = base origin z + height
}

float BottleSceneGraph::table_top_of(std::uint64_t table_id) const
{
    return rc::support::support_top_z(*G_, inner_eigen_, table_id, kSupportPrefixes);
}

BottleSceneGraph::SupportDecision
BottleSceneGraph::decide_support_surface(float cx, float cy, float base_z,
                                        std::uint64_t room_node_id) const
{
    // The whole rule — floor-vs-supports likelihood comparison, oriented footprint in the support's own
    // frame, σ_z inflated by the support's published z-variance, decision margin — is shared. The only
    // bottle-specific input is which names may support a bottle, and the four config knobs.
    return rc::support::decide(*G_, inner_eigen_, room_node_id, cx, cy, base_z, kSupportPrefixes,
                               {.sigma_z_m          = cfg_.support_sigma_z,
                                .footprint_margin_m = cfg_.support_footprint_margin,
                                .lambda_xy          = cfg_.support_lambda_xy,
                                .decision_margin    = cfg_.support_decision_margin});
}

int BottleSceneGraph::identity_last()
{
    if (not identity_)
        identity_.emplace(rc::identity::InstanceCounter::open("etc/instance_identity.csv",
                                                              static_cast<std::uint32_t>(G_->get_agent_id())));
    return identity_->last();
}

std::uint64_t BottleSceneGraph::create_instance_from_detection(const Eigen::Vector3f& centroid_room,
                                                               std::uint64_t room_node_id,
                                                               std::optional<Resurrect> r)
{
    auto room_opt = G_->get_node(room_node_id);
    if (not room_opt.has_value() or not inner_eigen_)
        return 0;

    // Auto-name: one past the highest existing "bottle_<N>" (bottles migrated to generic type "object").
        // ★NAMES ARE NEVER RECYCLED. Taking the max over LIVE nodes means a removal LOWERS the ceiling and
    // the next birth is handed the dead object's number — so one name denotes two different objects
    // within a single run, and any history keyed on the name (phantom logs, existence traces, dashboard
    // series, a level-2 rig's membership) silently splices them together. It reads as a TELEPORT rather
    // than an identity swap, which is what makes it expensive to notice. Same defect and fix as
    // chair_concept 9aef57a / table_concept; door_concept solves it with a persistent registry instead.
    // Across restarts too, since 2026-11-01: common/instance_identity persists the counter in
    // etc/instance_identity.csv and issues max(persisted, highest live bottle_<N>) + 1, written to disk before use.
    // DSR node type is the generic "object"; the class is the name prefix "bottle_".
    std::vector<std::string> live_names;
    for (const auto& n : G_->get_nodes_info_by_type("object"))
        if (n.name().starts_with("bottle_"))
            live_names.push_back(n.name());
    if (not identity_)
        identity_.emplace(rc::identity::InstanceCounter::open("etc/instance_identity.csv",
                                                              static_cast<std::uint32_t>(G_->get_agent_id())));
    // Resurrection: the number was issued in the past (<= the persisted `last`), so the counter never issues it again.
    if (r and r->n > identity_->last())
        std::print(stderr, "bottle_concept: [recall] ⚠ resurrected bottle_{} is above the persisted counter ({})\n", r->n, identity_->last());
    const int n_issued = r ? r->n : identity_->issue(rc::identity::max_suffix(live_names, "bottle_"));
    const std::string name = "bottle_" + std::to_string(n_issued);

    DSR::Node bottle_node = DSR::Node::create<object_node_type>(name);
    G_->add_or_modify_attrib_local<width_m_att> (bottle_node, 2.0f * cfg_.prior_radius);
    G_->add_or_modify_attrib_local<depth_m_att> (bottle_node, 2.0f * cfg_.prior_radius);
    G_->add_or_modify_attrib_local<height_m_att>(bottle_node, cfg_.prior_height);
    G_->add_or_modify_attrib_local<object_subtype_att>(bottle_node, std::string("bottle"));  // type-agnostic consumers
    // Display mesh (loaded by the retina viewer, scaled to the fitted box; asset supplied later). Path is
    // relative to the components dir, `<concept>/meshes/<name>` — same convention as chair/table/cabinet/fridge
    // (a missing asset falls back to the fitted box). Was a bare "bottle.obj" that could never resolve.
    G_->add_or_modify_attrib_local<mesh_path_att>        (bottle_node, std::string("bottle_concept/meshes/bottle.obj"));
    G_->add_or_modify_attrib_local<mesh_texture_path_att>(bottle_node, std::string("bottle_concept/meshes/bottle_basecolor.png"));

    const float cz = centroid_room.z() > 1e-3f ? centroid_room.z() : cfg_.prior_height * 0.5f;
    const auto dec = decide_support_surface(centroid_room.x(), centroid_room.y(),
                                            cz - 0.5f * cfg_.prior_height, room_node_id);
    DSR::Node parent_node = G_->get_node(dec.parent_id).value_or(room_opt.value());
    {
        const float rpx = G_->get_attrib_by_name<pos_x_att>(room_opt.value()).value_or(200.f);
        const float rpy = G_->get_attrib_by_name<pos_y_att>(room_opt.value()).value_or(200.f);
        G_->add_or_modify_attrib_local<pos_x_att>(bottle_node, rpx + 180.f);
        G_->add_or_modify_attrib_local<pos_y_att>(bottle_node, rpy +  80.f);
    }

    rc::provenance::stamp_creation(*G_, bottle_node);   // birth stamp: epoch ms + local ISO-8601
    // Persistent identity (common/instance_identity): written once at birth, never changed, key for ltom/atlas/EM.
    G_->add_or_modify_attrib_local<object_uid_att>(bottle_node, rc::identity::make_uid(static_cast<std::uint32_t>(G_->get_agent_id()), n_issued));
    if (r and rc::identity::make_uid(static_cast<std::uint32_t>(G_->get_agent_id()), n_issued) != r->uid)
        std::print(stderr, "bottle_concept: [recall] ⚠ uid of resurrected bottle_{} does not match the recalled uid\n", n_issued);
    const auto id_opt = G_->insert_node(bottle_node);
    if (not id_opt.has_value())
        return 0;

    Mat::Vector3d c_parent(centroid_room.x(), centroid_room.y(), cz);
    if (const auto cp = inner_eigen_->transform(parent_node.name(), c_parent, rc::room::current_room_frame(*G_), 0); cp.has_value())
        c_parent = cp.value();
    rc::rt::discard(rt_api_->insert_or_assign_edge_RT(parent_node, id_opt.value(),   // fresh edge, no timestamp: TooOld/StoredAsFixed impossible
                                      {static_cast<float>(c_parent.x()), static_cast<float>(c_parent.y()),
                                       static_cast<float>(c_parent.z())}, {0.0f, 0.0f, 0.0f}));

    std::print("bottle_concept: [tracker] BIRTH '{}' id={} parent='{}' at room ({:.2f},{:.2f},{:.2f})\n",
               name, id_opt.value(), parent_node.name(), centroid_room.x(), centroid_room.y(), cz);
    if (relayout_)
        relayout_();
    return id_opt.value();
}

void BottleSceneGraph::step_write_model(BottleInstance& inst, DSR::Node& node, float free_energy)
{
    const auto& s = inst.model.state();

    // Publish to the graph only when the model meaningfully changed. Once the fit is stable this
    // stops the per-cycle rewrite of the node (incl. the large mesh + the ever-incrementing
    // model_generation) and the RT edge — sparing the DSR network and every agent's graph viewer.
    // FE jitter is deliberately NOT a trigger (it never fully settles), only pose/size do.
    // Active-perception detection signal (read by the controller's servo-lock-on goal). Decoupled from
    // the geometry dead-band so a settled bottle still refreshes "is YOLO firing here", but itself
    // dead-banded (state flip or a >0.02 confidence move) so it doesn't rewrite the node every cycle.
    constexpr int   kDetectionAliveMaxFrames = 40;
    inst.detection_alive = inst.frames_since_detection < kDetectionAliveMaxFrames;
    const bool detection_changed =
        inst.detection_alive != inst.last_pub_detection_alive or
        std::abs(inst.last_mask_confidence - inst.last_pub_detection_conf) > 0.02f;
    if (detection_changed)
    {
        inst.last_pub_detection_alive = inst.detection_alive;
        inst.last_pub_detection_conf  = inst.last_mask_confidence;
        G_->add_or_modify_attrib_local<bottle_detection_alive_att>(node, inst.detection_alive);
        G_->add_or_modify_attrib_local<bottle_detection_confidence_att>(node, inst.last_mask_confidence);
    }

    constexpr float kPosEps  = 0.005f;   // 5 mm
    constexpr float kSizeEps = 0.002f;   // 2 mm
    const bool changed =
        std::abs(s.radius - inst.last_pub_radius) > kSizeEps or
        std::abs(s.height - inst.last_pub_height) > kSizeEps or
        std::abs(s.cx     - inst.last_pub_cx)     > kPosEps  or
        std::abs(s.cy     - inst.last_pub_cy)     > kPosEps  or
        std::abs(s.cz     - inst.last_pub_cz)     > kPosEps;
    if (not changed)
    {
        // Geometry settled, but a detection-signal change still needs to reach the graph.
        if (detection_changed)
            G_->update_node(node);
        return;
    }

    inst.last_pub_radius = s.radius;
    inst.last_pub_height = s.height;
    inst.last_pub_cx     = s.cx;
    inst.last_pub_cy     = s.cy;
    inst.last_pub_cz     = s.cz;

    G_->add_or_modify_attrib_local<width_m_att> (node, 2.0f * s.radius);
    G_->add_or_modify_attrib_local<depth_m_att> (node, 2.0f * s.radius);
    G_->add_or_modify_attrib_local<height_m_att>(node, s.height);
    G_->add_or_modify_attrib_local<free_energy_att>(node, free_energy);
    G_->add_or_modify_attrib_local<model_generation_att>(node, ++inst.model_generation);
    G_->add_or_modify_attrib_local<mesh_vertices_att>(node, make_cylinder_mesh(s));

    // The accumulated support bank is NOT published — see the sibling agents. Bottle's write went into
    // rfe_pts_att (registration since removed from cortex) and was NOT EVEN GATED: up to 4000 points x 3 floats every publish, into a CRDT graph,
    // for an attribute with no reader anywhere in the tree. The 2026-08-14 gate reached five agents and
    // missed this one because it was spelled with a different attribute name.


    G_->update_node(node);

    write_rt_pose(inst);
}

Eigen::Matrix2f BottleSceneGraph::read_robot_covariance(std::uint64_t room_node_id) const
{
    const auto robots = G_->get_nodes_by_type("robot");
    if (not robots.empty() and room_node_id != 0)
    {
        const auto edge = G_->get_edge(room_node_id, robots.front().id(), "RT");
        if (edge.has_value())
        {
            const auto cov_opt = G_->get_attrib_by_name<rt_covariance_att>(edge.value());
            if (cov_opt.has_value())
            {
                const auto& c = cov_opt.value().get();
                // rt_covariance is the 6×6 SE3 covariance (row-major); the XY
                // block sits at indices (0,0),(0,1),(1,0),(1,1) with stride 6.
                if (c.size() >= 8)
                {
                    Eigen::Matrix2f m;
                    m << c[0], c[1], c[6], c[7];
                    return m;
                }
            }
        }
    }
    return Eigen::Matrix2f::Identity() * 0.01f;
}

void BottleSceneGraph::write_rt_pose(BottleInstance& inst)
{
    if (inst.parent_id == 0 or not rt_api_ or not inner_eigen_)
        return;

    const auto& s = inst.model.state();

    // A pending re-parent writes through the dead-band and first DETACHES the old RT parent edge, so
    // the bottle keeps exactly one parent in the RT tree (insert_or_assign_edge_RT below sets the new
    // parent + level authoritatively).
    if (inst.support_reparent_pending)
    {
        if (const auto n = G_->get_node(inst.node_id); n.has_value())
        {
            const auto old_parent = G_->get_attrib_by_name<parent_att>(n.value()).value_or(0);
            if (old_parent != 0 and old_parent != inst.parent_id)
                G_->delete_edge(old_parent, inst.node_id, "RT");
        }
        inst.support_reparent_pending = false;
        std::print("bottle_concept: [{}] RT re-parented under '{}'\n", inst.node_name, inst.parent_name);
    }
    else
    {
        // Dead-band: suppress RT updates below ~1 cm to avoid pos churn from jitter (room-frame state).
        constexpr float kMinWriteDistSq = 0.01f * 0.01f;
        const float dx = s.cx - inst.last_written_cx;
        const float dy = s.cy - inst.last_written_cy;
        if (dx*dx + dy*dy < kMinWriteDistSq)
            return;
    }

    auto parent_opt = G_->get_node(inst.parent_id);
    if (not parent_opt.has_value())
        return;

    // Express the room-frame fit in the PARENT frame for the RT edge (identity if parent==room;
    // table→bottle when hung from the table). The table is a pure translation from room, so the
    // pose_covariance (room frame) carries unchanged to the table-frame edge below.
    Mat::Vector3d p_parent(s.cx, s.cy, s.cz);
    if (const auto pp = inner_eigen_->transform(inst.parent_name, p_parent, rc::room::current_room_frame(*G_), 0); pp.has_value())
        p_parent = pp.value();
    // Untimestamped (wall clock), but room→bottle may also be written by controller_obstacle_tracker
    // or experience a clock step, so TooOld must skip covariance update and not advance last_written_*.
    const auto write_result = rt_api_->insert_or_assign_edge_RT(parent_opt.value(), inst.node_id,
                                                                 {static_cast<float>(p_parent.x()), static_cast<float>(p_parent.y()),
                                                                  static_cast<float>(p_parent.z())},
                                                                 {0.0f, 0.0f, 0.0f});
    if (write_result == DSR::RT_API::WriteResult::TooOld)
    {
        if (rt_write_too_old_nodes_.insert(inst.node_id).second)
            std::print(stderr, "bottle_concept: [RT] '{}' id={} pose NOT stored (TooOld: ring full of newer blocks)\n",
                       inst.node_name, inst.node_id);
        return;
    }
    if (rt_write_too_old_nodes_.erase(inst.node_id) > 0)
        std::print(stderr, "bottle_concept: [RT] '{}' id={} poses stored again (TooOld cleared)\n",
                   inst.node_name, inst.node_id);

    // Attach P_bottle (Laplace covariance) on the RT edge as the 6×6 SE3
    // covariance (rt_covariance_att, row-major [x,y,z,rx,ry,rz]). The 3×3
    // translation block comes from the model; orientation is unobservable for a
    // symmetric upright cylinder, so its diagonal is large. The controller reads
    // this to set its closed→open-loop look-up rate.
    if (auto edge = G_->get_edge(inst.parent_id, inst.node_id, "RT"); edge.has_value())
    {
        // P_bottle = the belief's position covariance Σ[cx,cy,cz] (calibrated, common-mode-saturated),
        // room frame, written on the RT edge (the controller reads it for its look-up rate).
        Eigen::Matrix3f cov = inst.ai2_initialized
                                  ? Eigen::Matrix3f(inst.ai2_belief.covariance().block<3, 3>(0, 0))
                                  : Eigen::Matrix3f(Eigen::Matrix3f::Identity() * 0.01f);

        // Part B: add the localization/chain covariance J·Σ_chain·Jᵀ — the uncertainty the bottle's
        // room-frame position inherits from the robot localisation chain (the Laplace cov is conditional
        // on the robot pose). Compute it by transforming the centre (expressed in the measurement frame)
        // back to the fit frame with ZERO input cov: InnerGaussianAPI then returns exactly J·Σ_chain·Jᵀ
        // (Σ_chain accumulated from each RT edge's rt_covariance), pinned to the mask capture stamp.
        inst.dbg_chain_cov_xx = 0.0f;
        inst.dbg_chain_cov_yy = 0.0f;
        if (chain_cov_enabled_ and gaussian_ and inner_eigen_)
        {
            const std::uint64_t ts = inst.last_mask_timestamp_ms;
            const Mat::Vector3d centre_fit(s.cx, s.cy, s.cz);
            if (const auto c_src = inner_eigen_->transform(chain_src_frame_, centre_fit, rc::room::resolve_frame(*G_, cfg_.masks_target_frame), ts);
                c_src.has_value())
            {
                DSR::GaussianPoint3D gp;
                gp.mean = c_src.value();
                gp.covariance = DSR::Cov3d::Zero();
                if (const auto g_fit = gaussian_->transform_point(rc::room::resolve_frame(*G_, cfg_.masks_target_frame), gp, chain_src_frame_, ts);
                    g_fit.has_value())
                {
                    const auto& C = g_fit.value().covariance;
                    inst.dbg_chain_cov_xx = static_cast<float>(C(0, 0));   // localization term (diag), room frame
                    inst.dbg_chain_cov_yy = static_cast<float>(C(1, 1));
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c < 3; ++c)
                            cov(r, c) += static_cast<float>(C(r, c));
                }
            }
        }
        inst.dbg_rtcov_xx = cov(0, 0);   // TOTAL published xx,yy = fit (Laplace) + chain
        inst.dbg_rtcov_yy = cov(1, 1);

        // Shared publisher (common/rt_covariance). Three things change by adopting it, and each was a
        // real divergence rather than a stylistic one:
        //
        //  1. ROLL/PITCH become the floor prior instead of cfg_.yaw_variance (≈π²). A bottle STANDS on a
        //     table: it is not free to tip. The old code used one "unobservable" number for all three
        //     rotational DOF, which is true of YAW — a symmetric cylinder genuinely has no measurable
        //     heading — but false of roll and pitch, and it told the controller the bottle might be lying
        //     on its side. Yaw keeps cfg_.yaw_variance, because there the claim is correct.
        //  2. THE WRITE IS NOW SELF-GATED. bottle rewrote this edge every single cycle; an RT edge write
        //     is a CRDT delta every peer must merge, and unbounded delta churn is exactly the pathology
        //     that once left an agent unkillable at 100% CPU compacting its own dot cloud.
        //  3. The cross-terms SURVIVE. bottle was the only agent publishing the full 3×3, so the shared
        //     struct carries an optional block rather than forcing everyone down to a diagonal — the
        //     off-diagonal is what tells a planner the uncertainty is a long ellipse down the sightline
        //     rather than a circle, and that is bottle's capability to donate, not to lose.
        const auto v = rc::rtcov::Se3Var::from_translation_block(cov, cfg_.yaw_variance);
        rc::rtcov::publish(*G_, inst.parent_id, inst.node_id, v, inst.last_pub_cov_trace,
                           /*force=*/false, inst.node_name);
    }

    inst.last_written_cx = s.cx;
    inst.last_written_cy = s.cy;
}

std::vector<float> BottleSceneGraph::make_cylinder_mesh(const BottleState& s, int segments)
{
    // Flat triangle list (room frame): side wall + top/bottom caps.
    std::vector<float> verts;
    const int n = std::max(6, segments);
    verts.reserve(static_cast<std::size_t>(n) * 4 * 9);

    const float r  = s.radius;
    const float zt = s.cz + s.height * 0.5f;
    const float zb = s.cz - s.height * 0.5f;
    const float two_pi = 2.0f * std::numbers::pi_v<float>;

    auto push = [&](float x, float y, float z) { verts.push_back(x); verts.push_back(y); verts.push_back(z); };

    for (int i = 0; i < n; ++i)
    {
        const float a0 = two_pi * static_cast<float>(i)     / static_cast<float>(n);
        const float a1 = two_pi * static_cast<float>(i + 1) / static_cast<float>(n);
        const float x0 = s.cx + r * std::cos(a0), y0 = s.cy + r * std::sin(a0);
        const float x1 = s.cx + r * std::cos(a1), y1 = s.cy + r * std::sin(a1);

        // Side wall (two triangles).
        push(x0, y0, zb); push(x1, y1, zb); push(x1, y1, zt);
        push(x0, y0, zb); push(x1, y1, zt); push(x0, y0, zt);
        // Top cap.
        push(s.cx, s.cy, zt); push(x0, y0, zt); push(x1, y1, zt);
        // Bottom cap.
        push(s.cx, s.cy, zb); push(x1, y1, zb); push(x0, y0, zb);
    }

    return verts;
}

}  // namespace rc
