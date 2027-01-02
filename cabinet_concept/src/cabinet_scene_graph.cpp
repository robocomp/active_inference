/*
 * cabinet_scene_graph.cpp — DSR node/RT I/O for cabinet_concept.
 *
 * Implements CabinetSceneGraph: births "cabinet_N" nodes from tracker detections and, each cycle, writes the
 * fitted model back to the graph — geometry attrs + mesh + residual/support-bank export + free energy, the
 * room→cabinet RT pose (dead-banded), and the 6×6 pose covariance mapped from the belief Σ (with a flat
 * roll/pitch prior). Writes self-gate on a meaningful geometry/uncertainty change to avoid per-cycle edge
 * churn. All graph access is on the main thread (SpecificWorker's compute path).
 */

#include "../../common/support_parent/support_top.h"   // rc::support::size_std_from_var
#include "cabinet_scene_graph.h"

#include "../../common/rt_covariance/rt_covariance.h"   // rc::rtcov::publish (SHARED)
#include "../../common/rt_write/rt_write.h"   // rc::rt::discard — the shared, commented discard of a timed RT write's result

#include <algorithm>
#include <cmath>
#include <limits>
#include <print>
#include <utility>

#include <QDebug>

#include "cabinet_model.h"   // rc::CabinetModel statics (TOP_THICKNESS, LEG_RADIUS)
#include "../../common/object_anchor/object_anchor_contract.h"
#include "../../common/graph_provenance/creation_stamp.h"   // rc::provenance::stamp_creation

namespace rc {

CabinetSceneGraph::CabinetSceneGraph(std::shared_ptr<DSR::DSRGraph> graph,
                                 DSR::RT_API* rt_api,
                                 const CabinetConfig& cfg,
                                 std::function<void()> relayout)
    : G_(std::move(graph)), rt_api_(rt_api), cfg_(cfg), relayout_(std::move(relayout))
{}

// ─── Node birth ──────────────────────────────────────────────────────────────────────────────────

int CabinetSceneGraph::identity_last()
{
    if (not identity_)
        identity_.emplace(rc::identity::InstanceCounter::open("etc/instance_identity.csv",
                                                              static_cast<std::uint32_t>(G_->get_agent_id())));
    return identity_->last();
}

std::uint64_t CabinetSceneGraph::create_instance_from_detection(const Eigen::Vector3f& centroid_room,
                                                              std::uint64_t room_node_id,
                                                              std::optional<Resurrect> r)
{
    auto room_opt = G_->get_node(room_node_id);
    if (not room_opt.has_value())
        return 0;

    // Auto-name: one past the highest existing "cabinet_<N>".
        // ★NAMES ARE NEVER RECYCLED. Taking the max over LIVE nodes means a removal LOWERS the ceiling and
    // the next birth is handed the dead object's number — so one name denotes two different objects
    // within a single run, and any history keyed on the name (phantom logs, existence traces, dashboard
    // series, a level-2 rig's membership) silently splices them together. It reads as a TELEPORT rather
    // than an identity swap, which is what makes it expensive to notice. Same defect and fix as
    // chair_concept 9aef57a / table_concept; door_concept solves it with a persistent registry instead.
    // Across restarts too, since 2026-11-01: common/instance_identity persists the counter in
    // etc/instance_identity.csv and issues max(persisted, highest live cabinet_<N>) + 1, written to disk before use.
    // DSR node type is the generic "object"; the class is the name prefix "cabinet_".
    std::vector<std::string> live_names;
    for (const auto& n : G_->get_nodes_info_by_type("object"))
        if (n.name().starts_with("cabinet_"))
            live_names.push_back(n.name());
    if (not identity_)
        identity_.emplace(rc::identity::InstanceCounter::open("etc/instance_identity.csv",
                                                              static_cast<std::uint32_t>(G_->get_agent_id())));
    // Resurrection: the number was issued in the past (<= the persisted `last`), so the counter never issues it again.
    if (r and r->n > identity_->last())
        std::print(stderr, "cabinet_concept: [recall] ⚠ resurrected cabinet_{} is above the persisted counter ({})\n", r->n, identity_->last());
    const int n_issued = r ? r->n : identity_->issue(rc::identity::max_suffix(live_names, "cabinet_"));
    const std::string name = "cabinet_" + std::to_string(n_issued);

    // Cortex registers no `cabinet` node type, so a run is a generic `object` node named "cabinet_*"
    // (class carried in the `object_subtype` string attr) — the same reuse-a-primitive-type + name-prefix
    // pattern the ecosystem uses. Every get_nodes_by_type("object") MUST therefore be paired with a
    // starts_with("cabinet") filter.
    DSR::Node cabinet_node = DSR::Node::create<object_node_type>(name);
    // Display asset for the retina 3D viewer (relative to its meshes/ root); the viewer loads & scales it
    // to the fitted run box (cortex mesh_path contract — the agent owns its appearance).
    G_->add_or_modify_attrib_local<mesh_path_att>(cabinet_node, std::string("cabinet_concept/meshes/cabinet.obj"));
    G_->add_or_modify_attrib_local<mesh_texture_path_att>(cabinet_node, std::string("cabinet_concept/meshes/cabinet_basecolor.jpg"));
    G_->add_or_modify_attrib_local<width_m_att> (cabinet_node, cfg_.tracker_birth_width_m);
    G_->add_or_modify_attrib_local<depth_m_att> (cabinet_node, cfg_.tracker_birth_depth_m);
    G_->add_or_modify_attrib_local<height_m_att>(cabinet_node, cfg_.tracker_birth_height_m);
    G_->add_or_modify_attrib_local<object_subtype_att>(cabinet_node, std::string("cabinet"));  // type-agnostic consumers
    G_->add_or_modify_attrib_local<level_att>   (cabinet_node, 3);
    G_->add_or_modify_attrib_local<parent_att>  (cabinet_node, room_node_id);
    {
        const float rpx = G_->get_attrib_by_name<pos_x_att>(room_opt.value()).value_or(200.f);
        const float rpy = G_->get_attrib_by_name<pos_y_att>(room_opt.value()).value_or(200.f);
        G_->add_or_modify_attrib_local<pos_x_att>(cabinet_node, rpx + 150.f);
        G_->add_or_modify_attrib_local<pos_y_att>(cabinet_node, rpy +  50.f);
    }

    rc::provenance::stamp_creation(*G_, cabinet_node);   // birth stamp: epoch ms + local ISO-8601
    // Persistent identity (common/instance_identity): written once at birth, never changed, key for ltom/atlas/EM.
    G_->add_or_modify_attrib_local<object_uid_att>(cabinet_node, rc::identity::make_uid(static_cast<std::uint32_t>(G_->get_agent_id()), n_issued));
    if (r and rc::identity::make_uid(static_cast<std::uint32_t>(G_->get_agent_id()), n_issued) != r->uid)
        std::print(stderr, "cabinet_concept: [recall] ⚠ uid of resurrected cabinet_{} does not match the recalled uid\n", n_issued);
    const auto id_opt = G_->insert_node(cabinet_node);
    if (not id_opt.has_value())
        return 0;

    // Birth the carcass BASE (RT origin = z0) UNDER the detection centroid, not at a fixed floor height.
    // A WALL-unit detection sits at z≈1.7, so a floor birth (z0≈0) makes the newborn's track-z base-like
    // → the z_gate then blocks the unit's OWN mask from associating (1.7 vs 0.37) so it never gets fit up
    // to the wall tier, and the collinear-merge z-guard (base_z1 vs newborn_z0) fuses it into the base run
    // right below it. Seeding z0 from the detection breaks that deadlock: the upper track is born high.
    const float z0_birth = std::max(0.0f, centroid_room.z() - 0.5f * cfg_.tracker_birth_height_m);
    rc::rt::discard(rt_api_->insert_or_assign_edge_RT(room_opt.value(), id_opt.value(),   // fresh edge, no timestamp: TooOld/StoredAsFixed impossible
                                      {centroid_room.x(), centroid_room.y(), z0_birth}, {0.0f, 0.0f, 0.0f}));

    if (relayout_)
        relayout_();

    std::print("cabinet_concept: [tracker] BIRTH '{}' id={} at room ({:.2f},{:.2f})\n",
               name, id_opt.value(), centroid_room.x(), centroid_room.y());
    return id_opt.value();
}

// ─── Model publish (geometry · mesh · residual/support export · RT · covariance) ───────────────────

// Resolve the cabinet node by id and write the fitted model to it (false if the node is gone).
bool CabinetSceneGraph::persist_cabinet_belief(CabinetInstance& inst, std::uint64_t node_id,
                                           std::uint64_t room_id, float free_energy)
{
    auto node_opt = G_->get_node(node_id);
    if (not node_opt.has_value())
        return false;

    step_write_model(inst, node_opt.value(), room_id, free_energy);
    return true;
}

// Write the full fitted model onto the node + RT edge: geometry attrs + mesh (gated on a real geometry move),
// free energy, support-bank + residual point exports, the active-perception ROI/detection channel, then the RT
// pose and pose covariance. The mesh gate freezes the retina render once settled to stop viewer jitter.
void CabinetSceneGraph::step_write_model(CabinetInstance& inst, DSR::Node& node,
                                       std::uint64_t room_id, float free_energy)
{
    const auto& s = inst.model.state();

    // Publish gate: only (re)write the geometry + mesh when the fitted dims/pose moved beyond a few
    // mm / mrad since the last publish. The retina renders the MESH attribute (not the coarsely
    // dead-banded RT pose), rebuilt here every cycle from the raw fit — so writing it from the
    // sub-cm oscillating state each frame makes the viewer cabinet JITTER even though room→cabinet is
    // static. Freezing the mesh once settled removes the jitter. Mirrors bottle_concept's pub gate.
    constexpr float kPosEps = 0.003f;   // 3 mm
    constexpr float kYawEps = 0.005f;   // ~0.3°
    const bool geometry_changed =
        std::abs(s.cx - inst.last_pub_cx) > kPosEps or
        std::abs(s.cy - inst.last_pub_cy) > kPosEps or
        std::abs(s.L  - inst.last_pub_w)  > kPosEps or
        std::abs(s.d  - inst.last_pub_h)  > kPosEps or
        std::abs(s.z1 - inst.last_pub_H)  > kPosEps or
        std::abs(static_cast<float>(std::remainder(s.yaw - inst.last_pub_yaw, 2.0 * M_PI))) > kYawEps;

    // Geometry attributes + mesh (gated to kill the viewer jitter once settled).
    if (geometry_changed)
    {
        // width/depth/height are what residual_concept's explaining-away registry and the controller
        // read. height is the CARCASS height (z1−z0), and the RT pose below puts the origin at z0, so
        // the consumer's "centre = RT.z + h/2" convention lands on the true box centre for a wall unit
        // just as it does for a base unit.
        G_->add_or_modify_attrib_local<width_m_att> (node, s.L);
        G_->add_or_modify_attrib_local<depth_m_att> (node, s.d);
        G_->add_or_modify_attrib_local<height_m_att>(node, s.height());
        if (inst.ai2_initialized)
        {
            // σ of the published extents, from the SAME reported Σ over [cx,cy,yaw,L,d,z0,z1]; height = z1 - z0 carries its cross-term.
            const Eigen::Matrix<float, 7, 7> S = inst.ai2_belief.covariance_reported();
            G_->add_or_modify_attrib_local<size_std_m_att>(node, rc::support::size_std_from_var(
                {S(3, 3), S(4, 4), S(5, 5) + S(6, 6) - 2.0f * S(5, 6)}));
        }
        G_->add_or_modify_attrib_local<model_generation_att>(node, ++inst.model_generation);
        write_cabinet_mesh(inst, node);   // mesh for the retina 3D viewer
        inst.last_pub_cx = s.cx; inst.last_pub_cy = s.cy;
        inst.last_pub_w  = s.L;  inst.last_pub_h  = s.d;
        inst.last_pub_H  = s.z1; inst.last_pub_yaw = s.yaw;
    }
    G_->add_or_modify_attrib_local<free_energy_att>(node, free_energy);

    // The accumulated support bank is NOT published. It never was voxels: the points are the 3-D support of
    // a segmentation mask, split by this model's own SDF into on- and off-surface. The graph export was up to
    // SupportBankMaxPoints (4000) points x 3 floats, per object, per publish, into a CRDT graph that nothing
    // read — the same shape as the unbounded dot cloud that pinned an agent at 100% CPU. Gated off 2026-08-14,
    // and the *_voxel_bank_pts attribute registrations were removed from cortex on 2026-08-14, so the gate,
    // the knob and the attribute are all gone rather than lying dormant.
    //
    // THE BANK ITSELF STAYS and is load-bearing: evaluate_shape() fits the round hypothesis to
    // inst.support_bank_pts for the round-vs-square model selection, and DumpCloudPath exports it for the
    // offline harness. Both are local reads. It was only ever the graph traffic that had no consumer.


    // Latest residual points (model-unexplained) for the retina's residual layer — it reads
    // residual_pts_att but nothing was writing it, so that layer was always empty.
    {
        std::vector<float> res_flat;
        res_flat.reserve(inst.last_residual_pts.size() * 3);
        for (const auto& p : inst.last_residual_pts) { res_flat.push_back(p.x()); res_flat.push_back(p.y()); res_flat.push_back(p.z()); }
        G_->add_or_modify_attrib_local<residual_pts_att>(node, res_flat);
    }

    // Active-perception channel for the controller's local lock-on search:
    //  - cabinet_roi_offset [ox, oy]: normalised image-centre offset of the projected model
    //    (drive →0 to centre the cabinet in the frame).
    //  - cabinet_roi_fill: projected extent fraction (drive toward a sweet-spot for stand-off/scale).
    //  - cabinet_roi_valid: model currently projects in front of the camera.
    //  - cabinet_detection_alive / _confidence / _frames_since: is YOLO firing here, and how strongly.
    G_->add_or_modify_attrib_local<cabinet_roi_offset_att>(node,
        std::vector<float>{inst.roi_offset_x, inst.roi_offset_y});
    G_->add_or_modify_attrib_local<cabinet_roi_fill_att>(node, inst.roi_fill);
    G_->add_or_modify_attrib_local<cabinet_roi_valid_att>(node, inst.roi_valid);
    G_->add_or_modify_attrib_local<cabinet_detection_alive_att>(node, inst.detection_alive);
    G_->add_or_modify_attrib_local<cabinet_detection_confidence_att>(node, inst.last_mask_confidence);
    G_->add_or_modify_attrib_local<cabinet_frames_since_detection_att>(node, inst.frames_since_detection);

    // Object-anchor observation z_o (raw camera-frame centroid → static body extrinsic) for the room
    // localizer's landmark factor. Position-only (single-view yaw is biased). Batched into this node
    // write; only present when the fitter has it enabled (OFF by default).
    if (inst.obs_robot_valid)
        rc::object_anchor::write_observation_aniso(
            *G_, node, inst.obs_robot.head<2>(), inst.obs_robot_cov);   // anisotropic R_o (ray-loose)

    G_->update_node(node);

    write_rt_pose(room_id, inst);
    // Upload the cabinet pose covariance after the pose write (so a rare >5 cm RT recreate doesn't
    // clobber it). `force` on a geometry republish; otherwise the write self-gates on a meaningful
    // uncertainty change, so a stationary-but-tightening cabinet stays current without edge churn.
    write_rt_covariance(room_id, inst, geometry_changed);
}

// Map the belief's 7×7 Σ [cx,cy,yaw,L,d,z0,z1] onto the room→cabinet RT edge covariance (+ chain term), with
// roll/pitch pinned small by the flat-on-the-floor prior and the tier (z0/z1) mode-entropy folded in via
// covariance_reported().
void CabinetSceneGraph::write_rt_covariance(std::uint64_t room_id, CabinetInstance& inst, bool force)
{
    if (room_id == 0)
        return;

    const float scale = std::max(1e-6f, cfg_.rt_cov_scale);
    // A cabinet rests FLAT on the floor: roll/pitch are pinned to ~0 by that physical prior — CONFIDENTLY known,
    // not unknown. The old 1e3 ("unobservable → huge variance") was backwards: it told the controller the cabinet
    // might be tilted AND it dominated the published-covariance plot scale so the real sub-1 DOF read as ~0.
    // Publish a small flat-cabinet variance instead (≈1.3° std), consistent with the geometry.

    if (not inst.ai2_initialized)
        return;   // belief not seeded yet — nothing calibrated to publish

    // The belief carries a full 7×7 Σ over [cx,cy,yaw,L,d,z0,z1] — publish the REPORTED covariance, which
    // additionally folds the discrete TIER-mode entropy into (d,z0,z1): an undecided base-vs-wall tier
    // advertises an honest wide σ_z spanning both carcasses (the point-Σ can't carry that bimodal doubt).
    // Σ already folds the per-frame common-mode floor (incl. chain), but across-frame accumulation can
    // tighten cx,cy below it, so we still ADD the localization/chain term below — the safe direction.
    const Eigen::Matrix<float, 7, 7> S = inst.ai2_belief.covariance_reported();
    float vx   = scale * S(0, 0);          // cx
    float vy   = scale * S(1, 1);          // cy
    // RT z is the carcass BASE z0 (write_rt_pose parks the origin there), so its variance is the base's: Σ(z0,z0), which the model
    // itself pins near 0 for a floor unit (tier prior) and spreads for a wall unit. The HEIGHT's variance rides size_std_m
    // (persist_cabinet_belief), so a reader forming the top adds var(z0) + var(H) once -- the old centre-z variance
    // (Σz0+Σz1)/4 already carried H and was counted twice.
    float vz   = scale * S(5, 5);
    // Yaw variance is the plain marginal Σ(2,2): a run has no discrete orientation ambiguity to fold in
    // (unlike the table's w<->h mode). Its only symmetry is the 180° C2v flip, which canonicalize()
    // resolves geometrically against the room interior rather than carrying as mode entropy.
    float vyaw = scale * S(2, 2);
    // Localization/chain covariance J·Σ_chain·Jᵀ (computed in the fitter) — the cabinet's room-frame
    // position is conditional on the robot pose, so its published uncertainty must include it.
    vx += inst.chain_cov_xx;
    vy += inst.chain_cov_yy;

    // Everything from here — the self-gate, the 6×6 block layout, the edge write, the trace bookkeeping
    // and the readout — is the SHARED publisher (common/rt_covariance/rt_covariance.h). What stays above is
    // the only part that is genuinely this object's: the mapping from its own DOF to the six variances.
    const rc::rtcov::Se3Var v{vx, vy, vz, rc::rtcov::kFlatRollPitchVar, rc::rtcov::kFlatRollPitchVar, vyaw};
    rc::rtcov::publish(*G_, room_id, inst.node_id, v, inst.last_pub_cov_trace, force, inst.node_name);
}

// ─── Mesh ────────────────────────────────────────────────────────────────────────────────────────

std::vector<float> CabinetSceneGraph::make_cabinet_mesh(const CabinetState& s)
{
    // Flat triangle list (room frame): 1 top slab + 4 square legs = 5 boxes × 12 tri.
    std::vector<float> verts;
    verts.reserve(5 * 108);

    const float cy = std::cos(s.yaw);
    const float sy = std::sin(s.yaw);

    auto push_box = [&](float bx, float by, float bz, float hw, float hd, float hh)
    {
        auto push = [&](float lx, float ly, float lz)
        {
            verts.push_back(bx + cy * lx - sy * ly);
            verts.push_back(by + sy * lx + cy * ly);
            verts.push_back(bz + lz);
        };
        push(-hw,-hd,-hh); push( hw,-hd,-hh); push( hw, hd,-hh);  // bottom
        push(-hw,-hd,-hh); push( hw, hd,-hh); push(-hw, hd,-hh);
        push(-hw,-hd, hh); push( hw, hd, hh); push( hw,-hd, hh);  // top
        push(-hw,-hd, hh); push(-hw, hd, hh); push( hw, hd, hh);
        push(-hw,-hd,-hh); push( hw,-hd,-hh); push( hw,-hd, hh);  // front -y
        push(-hw,-hd,-hh); push( hw,-hd, hh); push(-hw,-hd, hh);
        push( hw, hd,-hh); push(-hw, hd,-hh); push(-hw, hd, hh);  // back  +y
        push( hw, hd,-hh); push(-hw, hd, hh); push( hw, hd, hh);
        push(-hw,-hd,-hh); push(-hw,-hd, hh); push(-hw, hd, hh);  // left  -x
        push(-hw,-hd,-hh); push(-hw, hd, hh); push(-hw, hd,-hh);
        push( hw,-hd,-hh); push( hw, hd,-hh); push( hw, hd, hh);  // right +x
        push( hw,-hd,-hh); push( hw, hd, hh); push( hw,-hd, hh);
    };

    // ONE solid carcass box — a run has no legs and no separate slab (contrast the table's
    // top + 4 corner cylinders), so the mesh is a single extruded rectangle spanning [z0, z1].
    push_box(s.cx, s.cy, s.zc(), 0.5f * s.L, 0.5f * s.d, 0.5f * s.height());

    return verts;
}

void CabinetSceneGraph::write_cabinet_mesh(CabinetInstance& inst, DSR::Node& node)
{
    const std::vector<float> verts = make_cabinet_mesh(inst.model.state());
    G_->add_or_modify_attrib_local<mesh_vertices_att>(node, verts);
}

// ─── RT pose ─────────────────────────────────────────────────────────────────────────────────────

// Write the room→cabinet RT edge (origin = base on the floor, z=0; yaw only), dead-banded below ~5 cm.
void CabinetSceneGraph::write_rt_pose(std::uint64_t room_id, CabinetInstance& inst)
{
    if (room_id == 0 or not rt_api_)
        return;

    const auto& s = inst.model.state();

    // Dead-band: suppress RT edge updates below ~5 cm to avoid pos churn from gradient oscillations.
    // z0 is included because a TIER switch moves the run vertically by ~1.45 m without touching cx,cy —
    // dead-banding on the horizontal move alone would silently strand the RT edge at the old height.
    // Dead-band: suppress RT edge updates below ~5 cm of motion AT THE FOOTPRINT CORNER — one statement
    // covering translation AND rotation, so an object that turns in place republishes its yaw. The centre-only
    // form was blind to pure rotation: hood_concept sat 9° off its wall while its centre drifted 5 mm, and no
    // consumer ever saw the corrected heading. See rc::rtcov::rt_pose_moved.
    const float dx = s.cx - inst.last_written_cx;
    const float dy = s.cy - inst.last_written_cy;
    const float dz = s.z0 - inst.last_written_z0;
    // A RUN's lever arm is its far END, so a long run republishes on a small turn — which is right: 1° on a
    // 3 m run moves the end by 2.6 cm.
    if (not rc::rtcov::rt_pose_moved(std::hypot(dx, dz), dy, s.yaw - inst.last_written_yaw,
                                     0.5f * std::hypot(s.L, s.d)))
        return;

    auto room_opt = G_->get_node(room_id);
    if (not room_opt.has_value())
        return;

    // Node origin = the carcass BASE, i.e. z0 — NOT the floor and NOT the mid-height. Every consumer
    // assumes a base origin and reconstructs the box as z ∈ [origin.z, origin.z + height]
    // (residual_concept's explaining-away does exactly `centre.z = RT.z + h/2`, and the retina box
    // the same). For a BASE run z0 = 0 so this is the familiar floor origin; for a WALL run z0 ≈ 1.45,
    // and hardcoding 0 here — as the table does, correctly, since its legs reach the floor — would put
    // a 0.65 m phantom box on the floor under every wall unit and leave the real one unmodelled.
    rc::rt::discard(rt_api_->insert_or_assign_edge_RT(room_opt.value(), inst.node_id,   // untimestamped, sole writer: TooOld/StoredAsFixed impossible
                                      {s.cx, s.cy, s.z0},
                                      {0.0f, 0.0f, s.yaw}));
    inst.last_written_cx = s.cx;
    inst.last_written_cy = s.cy;
    inst.last_written_yaw = s.yaw;
    inst.last_written_z0 = s.z0;
}

// ─── Epistemic proposal ──────────────────────────────────────────────────────────────────────────

void CabinetSceneGraph::write_epistemic_proposal(DSR::Node& node, const EpistemicProposal& prop)
{
    G_->add_or_modify_attrib_local<epistemic_target_x_m_att>  (node, prop.epistemic_target_x_m);
    G_->add_or_modify_attrib_local<epistemic_target_y_m_att>  (node, prop.epistemic_target_y_m);
    G_->add_or_modify_attrib_local<epistemic_target_yaw_rad_att>(node, prop.epistemic_target_yaw_rad);
    G_->add_or_modify_attrib_local<epistemic_gain_att>        (node, prop.epistemic_gain);
    G_->add_or_modify_attrib_local<epistemic_pending_att>     (node, true);
    G_->update_node(node);
}

}  // namespace rc
