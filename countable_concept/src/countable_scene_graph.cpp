/*
 * countable_scene_graph.cpp — DSR node/RT I/O for countable_concept.
 *
 * Implements CountableSceneGraph: births "countable_N" nodes from tracker detections and, each cycle, writes the
 * fitted model back to the graph — geometry attrs + mesh + residual/support-bank export + free energy, the
 * room→bed RT pose (dead-banded), and the 6×6 pose covariance mapped from the belief Σ (with a flat
 * roll/pitch prior). Writes self-gate on a meaningful geometry/uncertainty change to avoid per-cycle edge
 * churn. All graph access is on the main thread (SpecificWorker's compute path).
 */

#include "countable_scene_graph.h"
#include "countable_data_solid.h"   // NI1 v3 R16
#include "countable_size_std.h"
#include "countable_pose_cov.h"

#include "../../common/rt_covariance/rt_covariance.h"   // rc::rtcov::publish (SHARED)
#include "../../common/rt_write/rt_write.h"   // rc::rt::discard — the shared, commented discard of a timed RT write's result

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <print>
#include <utility>

#include <QDebug>

#include "countable_model.h"   // rc::CountableModel statics (TOP_THICKNESS, LEG_RADIUS)
#include "../../common/appearance_belief/colour_name.h"   // rc::appearance::name_colour (K2b colour names)
#include "countable_assets.h"  // rc::countable_mesh_path / countable_texture_path (class-folder conventions)
#include "../../common/object_anchor/object_anchor_contract.h"
#include "../../common/graph_provenance/creation_stamp.h"   // rc::provenance::stamp_creation

namespace rc {

CountableSceneGraph::CountableSceneGraph(std::shared_ptr<DSR::DSRGraph> graph,
                                 DSR::RT_API* rt_api,
                                 const CountableConfig& cfg,
                                 std::function<void()> relayout)
    : G_(std::move(graph)), rt_api_(rt_api), cfg_(cfg), relayout_(std::move(relayout))
{}

// ─── Node birth ──────────────────────────────────────────────────────────────────────────────────

int CountableSceneGraph::identity_last()
{
    if (not identity_)
        identity_.emplace(rc::identity::InstanceCounter::open("etc/instance_identity.csv",
                                                              static_cast<std::uint32_t>(G_->get_agent_id())));
    return identity_->last();
}

std::uint64_t CountableSceneGraph::create_instance_from_detection(const Eigen::Vector3f& centroid_room,
                                                              std::uint64_t room_node_id,
                                                              std::optional<Resurrect> r, float p_exists, float rest_base_m)
{
    auto room_opt = G_->get_node(room_node_id);
    if (not room_opt.has_value())
        return 0;

    // Auto-name: one past the highest existing "countable_<N>".
        // ★NAMES ARE NEVER RECYCLED. Taking the max over LIVE nodes means a removal LOWERS the ceiling and
    // the next birth is handed the dead object's number — so one name denotes two different objects
    // within a single run, and any history keyed on the name (phantom logs, existence traces, dashboard
    // series, a level-2 rig's membership) silently splices them together. It reads as a TELEPORT rather
    // than an identity swap, which is what makes it expensive to notice. Same defect and fix as
    // chair_concept 9aef57a / table_concept; door_concept solves it with a persistent registry instead.
    // Across restarts too, since 2026-11-01: common/instance_identity persists the counter in
    // etc/instance_identity.csv and issues max(persisted, highest live countable_<N>) + 1, written to disk before use.
    // DSR node type is the generic "object"; the class is the name prefix "countable_".
    std::vector<std::string> live_names;
    for (const auto& n : G_->get_nodes_by_type("object"))
        if (n.name().starts_with(cfg_.concept_class + "_"))
            live_names.push_back(n.name());
    if (not identity_)
        identity_.emplace(rc::identity::InstanceCounter::open("etc/instance_identity.csv",
                                                              static_cast<std::uint32_t>(G_->get_agent_id())));
    // Resurrection: the number was issued in the past (<= the persisted `last`), so the counter never issues it again.
    if (r and r->n > identity_->last())
        std::print(stderr, "{}: [recall] ⚠ resurrected {}_{} is above the persisted counter ({})\n", cfg_.agent_name, cfg_.concept_class, r->n, identity_->last());
    const int n_issued = r ? r->n : identity_->issue(rc::identity::max_suffix(live_names, cfg_.concept_class + "_"));
    const std::string name = cfg_.concept_class + "_" + std::to_string(n_issued);

    DSR::Node countable_node = DSR::Node::create<object_node_type>(name);
    G_->add_or_modify_attrib_local<object_subtype_att>(countable_node, cfg_.concept_class);
    // Display asset for the retina 3D viewer (relative to its meshes/ root). The agent owns its
    // appearance; the viewer loads & scales this to the fitted box (see cortex mesh_path contract).
    G_->add_or_modify_attrib_local<mesh_path_att>(countable_node, cfg_.mesh_path.empty() ? rc::countable_mesh_path(cfg_.concept_class) : cfg_.mesh_path);
    // Texture by convention (countable_assets.h): published only when the class folder ships <cls>_basecolor.jpg
    // (nightstand); bed and toilet are coloured by their .mtl, so they publish none.
    if (const auto tex = rc::countable_texture_path(cfg_.concept_class))
        G_->add_or_modify_attrib_local<mesh_texture_path_att>(countable_node, *tex);
    G_->add_or_modify_attrib_local<width_m_att> (countable_node, cfg_.tracker_birth_width_m);
    G_->add_or_modify_attrib_local<depth_m_att> (countable_node, cfg_.tracker_birth_depth_m);
    // height_m is the BODY's vertical extent above the RT origin (the fleet convention: origin = base, top = z + height_m,
    // graph_obstacles.h). Floor-anchored: the birth height from the floor. Hanging: the class extent, its origin the underside.
    // The node is born before its instance: the class's birth span (CountableConfig::birth_span); a resting body starts at its
    // birth height above a base the RT origin carries.
    const auto span = cfg_.birth_span();
    G_->add_or_modify_attrib_local<height_m_att>(countable_node,
                                                 span.hangs() ? span.extent_m : cfg_.tracker_birth_height_m);
    G_->add_or_modify_attrib_local<level_att>   (countable_node, 3);
    G_->add_or_modify_attrib_local<parent_att>  (countable_node, room_node_id);
    {
        const float rpx = G_->get_attrib_by_name<pos_x_att>(room_opt.value()).value_or(200.f);
        const float rpy = G_->get_attrib_by_name<pos_y_att>(room_opt.value()).value_or(200.f);
        G_->add_or_modify_attrib_local<pos_x_att>(countable_node, rpx + 150.f);
        G_->add_or_modify_attrib_local<pos_y_att>(countable_node, rpy +  50.f);
    }

    // PMB1: published WITH its P(exists) (the promoted candidate's r × the class factor) — consumers can weigh it from the start.
    if (std::isfinite(p_exists))
        G_->add_or_modify_attrib_local<obj_exist_prob_att>(countable_node, p_exists);
    rc::provenance::stamp_creation(*G_, countable_node);   // birth stamp: epoch ms + local ISO-8601
    // Persistent identity (common/instance_identity): written once at birth, never changed, key for ltom/atlas/EM.
    G_->add_or_modify_attrib_local<object_uid_att>(countable_node, rc::identity::make_uid(static_cast<std::uint32_t>(G_->get_agent_id()), n_issued));
    if (r and rc::identity::make_uid(static_cast<std::uint32_t>(G_->get_agent_id()), n_issued) != r->uid)
        std::print(stderr, "{}: [recall] ⚠ uid of resurrected {}_{} does not match the recalled uid\n", cfg_.agent_name, cfg_.concept_class, n_issued);
    const auto id_opt = G_->insert_node(countable_node);
    if (not id_opt.has_value())
        return 0;

    // OF1 Task 8: a resting body's origin is its base — the caller's expected base at the detection (the support candidates' prior-
    // only readout there), which ensure_instance reads back as the instance's first base. Floor-anchored and hanging: as before.
    const float z = span.hangs() ? span.z0(cfg_.ai2_prior_height_m) : span.rests_on() ? rest_base_m : cfg_.tracker_birth_height_m * 0.5f;
    rc::rt::discard(rt_api_->insert_or_assign_edge_RT(room_opt.value(), id_opt.value(),   // fresh edge, no timestamp: TooOld/StoredAsFixed impossible
                                      {centroid_room.x(), centroid_room.y(), z}, {0.0f, 0.0f, 0.0f}));

    if (relayout_)
        relayout_();

    std::print("{}: [tracker] BIRTH '{}' id={} at room ({:.2f},{:.2f})\n", cfg_.agent_name,
               name, id_opt.value(), centroid_room.x(), centroid_room.y());
    return id_opt.value();
}

// ─── Model publish (geometry · mesh · residual/support export · RT · covariance) ───────────────────

// Resolve the bed node by id and write the fitted model to it (false if the node is gone).
bool CountableSceneGraph::persist_countable_belief(CountableInstance& inst, std::uint64_t node_id,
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
void CountableSceneGraph::step_write_model(CountableInstance& inst, DSR::Node& node,
                                       std::uint64_t room_id, float free_energy)
{
    const auto& s = rc::published_state(inst);   // NI1 v2: the projected state (R12), else the data-only one

    // NI1 v3, rulings R15 + R17 — the ATOMIC SOLID WRITE (countable_solid_write.h): the RT translation + yaw, width/depth/height and
    // the mesh are ONE solid, written together from the same published state: whenever a footprint point or an extent moved beyond the
    // resolution of what is published: (1 − ρ)·3 mm while the NI projection is active (R18), else the 3 mm
    // publish resolution — the gate that already froze the mesh once settled (the retina renders the MESH; rewriting it from the sub-cm
    // oscillating fit each frame made the viewer bed jitter). The old separate 5 cm RT corner band is retired here (countable objects
    // only): it let a neighbour read a stale centre with fresh extents. The write needs the room node (the RT edge's parent); without
    // it NOTHING of the solid is written this cycle and last_solid is kept, so the whole solid goes out together once it appears.
    const auto span = rc::published_span(inst);
    const bool base_moves = span.rests_on() or rc::countable::learns_own_height(span);   // the underside is not a function of H alone
    const bool room_ok = room_id != 0 and rt_api_ and G_->get_node(room_id).has_value();
    // Fable step 1, invariant I7: a node's geometry and σ are a POSTERIOR or nothing. Until the fit has absorbed one update (converged),
    // the mean is the seed and the covariance the prior's moment about it (sofa_11 published w 0.30 with σ_w 1.73): write neither.
    const bool absorbed = inst.ai2_initialized and inst.ai2_belief.absorbed_updates() > 0;
    const bool geometry_changed = absorbed and room_ok and rc::solid_changed(s, span.z0(s.countable_height), base_moves, inst.last_solid, inst.pub_eps);

    // Geometry attributes + mesh (+ the RT pose below, after the node update): all or nothing.
    if (geometry_changed)
    {
        G_->add_or_modify_attrib_local<width_m_att> (node, s.w);
        G_->add_or_modify_attrib_local<depth_m_att> (node, s.h);
        // the body's extent above its origin: H floor-anchored, the class extent e hanging (origin = the underside), H − b resting
        // on a support at b (origin = the support top) — the instance's span
        G_->add_or_modify_attrib_local<height_m_att>(node, span.height(s.countable_height));
        G_->add_or_modify_attrib_local<model_generation_att>(node, ++inst.model_generation);
        write_countable_mesh(inst, node);   // mesh for the retina 3D viewer
        inst.last_solid = rc::written_solid_of(s, span.z0(s.countable_height), inst.pub_eps);
    }
    // NI1 v3 R16: the DATA-ONLY solid, for the neighbours' recursions (countable_data_solid.h) — the belief's own state, not the
    // projection; written on the same resolution as the published solid, in the same node update. Without NI it equals the published.
    if (room_ok)
    {
        const auto& d = inst.model.state();
        const auto own = inst.ai2_belief.params().span();   // the belief's own, not the one given out
        if (rc::solid_changed(d, own.z0(d.countable_height), base_moves, inst.last_data_solid))
        {
            G_->add_or_modify_attrib_local<data_solid_att>(node, rc::pack_data_solid(d, own));
            inst.last_data_solid = rc::written_solid_of(d, own.z0(d.countable_height));
        }
    }
    G_->add_or_modify_attrib_local<free_energy_att>(node, free_energy);
    // Inferred shape subtype (round/square), chosen by free-energy model evidence in CountableFitter::evaluate_shape.
    // The retina reads this to render the matching mesh (disc vs box).
    G_->add_or_modify_attrib_local<object_subtype_att>(node, inst.subtype);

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


    // DIAGNOSTIC one-shot: dump this bed's accumulated support-bank cloud (room frame) to a file for the
    // offline square-vs-round model comparison (tests/compare_models). Gated on a config path + a populated
    // bank; fires exactly once per instance. No effect unless Concept.DumpCloudPath is set.
    if (not cfg_.dump_cloud_path.empty() and not inst.cloud_dumped and inst.support_bank_pts.size() > 200)
    {
        if (std::ofstream f{cfg_.dump_cloud_path}; f)
        {
            for (const auto& p : inst.support_bank_pts) f << p.x() << ' ' << p.y() << ' ' << p.z() << '\n';
            inst.cloud_dumped = true;
            std::print("[{}] dumped {} support-bank pts -> {}\n",
                       inst.node_name, inst.support_bank_pts.size(), cfg_.dump_cloud_path);
        }
    }

    // Latest residual points (model-unexplained) for the retina's residual layer — it reads
    // residual_pts_att but nothing was writing it, so that layer was always empty.
    {
        std::vector<float> res_flat;
        res_flat.reserve(inst.last_residual_pts.size() * 3);
        for (const auto& p : inst.last_residual_pts) { res_flat.push_back(p.x()); res_flat.push_back(p.y()); res_flat.push_back(p.z()); }
        G_->add_or_modify_attrib_local<residual_pts_att>(node, res_flat);
    }

    // Active-perception channel for the controller's local lock-on search:
    //  - table_roi_offset [ox, oy]: normalised image-centre offset of the projected model
    //    (drive →0 to centre the bed in the frame).
    //  - table_roi_fill: projected extent fraction (drive toward a sweet-spot for stand-off/scale).
    //  - table_roi_valid: model currently projects in front of the camera.
    //  - table_detection_alive / _confidence / _frames_since: is YOLO firing here, and how strongly.
    // K2b: the family is the class's (Concept.LookAttrs). The controller's chair contract waits on chair_front_seen +
    // chair_detection_confidence (affordance_protocol.h) and counts looks by chair_front_seen_frame (controller_session.cpp),
    // the attributes the legacy chair agent wrote; every other class keeps table_*.
    // FX2 (FX1 review M3): _detection_confidence is the confidence of a LIVE detection — the last mask's while detection_alive holds
    // (the same scene-time horizon), 0 after; _frames_since_detection is NOMINAL PERIODS since it on the scene clock
    // (rc::detection_age_at). Neither is a latched per-frame value any more.
    if (cfg_.look_attrs == "chair")
    {
        G_->add_or_modify_attrib_local<chair_roi_offset_att>(node, std::vector<float>{inst.roi_offset_x, inst.roi_offset_y});
        G_->add_or_modify_attrib_local<chair_roi_fill_att>(node, inst.roi_fill);
        G_->add_or_modify_attrib_local<chair_roi_valid_att>(node, inst.roi_valid);
        G_->add_or_modify_attrib_local<chair_detection_alive_att>(node, inst.detection_alive);
        G_->add_or_modify_attrib_local<chair_detection_confidence_att>(node, inst.detection_alive ? inst.last_mask_confidence : 0.0f);   // FX2
        G_->add_or_modify_attrib_local<chair_frames_since_detection_att>(node, inst.frames_since_detection);
        G_->add_or_modify_attrib_local<chair_front_seen_att>(node, inst.front_seen);
        G_->add_or_modify_attrib_local<chair_front_seen_frame_att>(node, inst.front_seen_frame);
    }
    else
    {
        G_->add_or_modify_attrib_local<table_roi_offset_att>(node,
            std::vector<float>{inst.roi_offset_x, inst.roi_offset_y});
        G_->add_or_modify_attrib_local<table_roi_fill_att>(node, inst.roi_fill);
        G_->add_or_modify_attrib_local<table_roi_valid_att>(node, inst.roi_valid);
        G_->add_or_modify_attrib_local<table_detection_alive_att>(node, inst.detection_alive);
        G_->add_or_modify_attrib_local<table_detection_confidence_att>(node, inst.detection_alive ? inst.last_mask_confidence : 0.0f);   // FX2
        G_->add_or_modify_attrib_local<table_frames_since_detection_att>(node, inst.frames_since_detection);
    }

    // Colour (K2b, Concept.AppearanceEnabled; from the legacy chair). The display tint as CHROMATICITY pre-scaled by the belief's
    // confidence toward neutral grey (it fades in as evidence accumulates), and the palette name with its probability (what the
    // chat says). Absent until something was measured. Reads the appearance belief only; nothing geometric depends on it.
    if (cfg_.appearance_enabled and inst.appearance.initialized())
    {
        const float           c       = inst.appearance.confidence();
        const Eigen::Vector3f neutral = Eigen::Vector3f::Constant(1.0f / 3.0f);
        const Eigen::Vector3f tint    = neutral + c * (inst.appearance.map() - neutral);
        G_->add_or_modify_attrib_local<mesh_color_rgb_att>(node, std::vector<float>{tint.x(), tint.y(), tint.z()});
    }
    if (cfg_.appearance_enabled)
        if (const auto cn = rc::appearance::name_colour(inst.appearance); not cn.name.empty())
        {
            G_->add_or_modify_attrib_local<color_name_att>(node, cn.name);
            G_->add_or_modify_attrib_local<color_prob_att>(node, cn.prob);
        }
    // P(this object is really there) = occupancy x class: ltom pools these values (RO3) as what the memory is worth, and a recalled
    // candidate's prior is this number (recall_match.h). XP1 (owner 2026-12-09): EVERY class states it, always — the switch
    // (Concept.PublishExistProb, default off) is retired, because an unstated belief was read downstream as a believed one
    // (tour1 bed_28: born and kept at P 0.02, remembered with no statement, offered back as a recall at full weight).
    if (inst.ai2_initialized)
        if (const float p = inst.p_exists(); std::isfinite(p))
        {
            G_->add_or_modify_attrib_local<obj_exist_prob_att>(node, p);
            inst.exist_pub_sum += p;   // RO5: the pool an in-room death is offered back with (own_deaths.h)
            ++inst.exist_pub_n;
        }
    // The identity link (changed object, K2b, Concept.ChangedObjectEnabled): the node's name never changes; ltom joins the
    // histories. Absent = no link.
    if (cfg_.changed_object_enabled)
    {
        if (inst.link_uid != 0)
        {
            G_->add_or_modify_attrib_local<same_as_uid_att>(node, inst.link_uid);
            G_->add_or_modify_attrib_local<same_as_prob_att>(node, inst.link_prob);
            G_->add_or_modify_attrib_local<left_spot_prob_att>(node, inst.link_left_spot_prob);
        }
        else
        {
            G_->remove_attrib_local<same_as_uid_att>(node);
            G_->remove_attrib_local<same_as_prob_att>(node);
            G_->remove_attrib_local<left_spot_prob_att>(node);
        }
    }

    // Object-anchor observation z_o (raw camera-frame centroid → static body extrinsic) for the room
    // localizer's landmark factor. Position-only (single-view yaw is biased). Batched into this node
    // write; only present when the fitter has it enabled (OFF by default).
    if (inst.obs_robot_valid)
        rc::object_anchor::write_observation_aniso(
            *G_, node, inst.obs_robot.head<2>(), inst.obs_robot_cov);   // anisotropic R_o (ray-loose)

    G_->update_node(node);

    if (geometry_changed) write_rt_pose(room_id, inst);   // R15: the same solid's pose, in the same cycle as its extents and mesh
    // Upload the bed pose covariance after the pose write (so an RT recreate doesn't clobber it). `force` on a solid
    // republish; otherwise the write self-gates on a meaningful uncertainty change, so a stationary-but-tightening bed
    // stays current without edge churn.
    if (absorbed) write_rt_covariance(room_id, inst, geometry_changed);   // I7
}

// Map the belief's 6×6 Σ [cx,cy,H,w,h,yaw] onto the room→bed RT edge covariance (+ chain term), with
// roll/pitch pinned small by the flat-on-the-floor prior and yaw as the marginal (mode-entropy) variance.
void CountableSceneGraph::write_rt_covariance(std::uint64_t room_id, CountableInstance& inst, bool force)
{
    if (room_id == 0)
        return;

    const float scale = std::max(1e-6f, cfg_.rt_cov_scale);
    // A bed rests FLAT on the floor: roll/pitch are pinned to ~0 by that physical prior — CONFIDENTLY known,
    // not unknown. The old 1e3 ("unobservable → huge variance") was backwards: it told the controller the bed
    // might be tilted AND it dominated the published-covariance plot scale so the real sub-1 DOF read as ~0.
    // Publish a small flat-bed variance instead (≈1.3° std), consistent with the geometry.

    if (not inst.ai2_initialized)
        return;   // belief not seeded yet — nothing calibrated to publish

    // CS1: the belief carries a full 6×6 Σ over [cx,cy,H,w,h,yaw] — publish IT, on ONE scale, off-diagonals included
    // (countable_pose_cov.h). Σ already folds the per-frame common-mode floor (incl. chain), but across-frame accumulation can
    // tighten cx,cy below it, so the localization/chain term is still ADDED below — the safe direction for the controller's governor.
    // The z the edge carries is the body's BASE (OF1): 0 floor-anchored ⇒ var_z = 0 (H's variance rides size_std_m); hanging the
    // underside z = H − e ⇒ var_z = var_H; resting the support top ⇒ var_z = σ_b². The same Σ·scale feeds size_std_m below, so the
    // two never disagree about a scale.
    const auto& S = inst.ai2_belief.covariance();
    const Eigen::Matrix<float, 6, 6> Ss = rc::scaled_covariance(S, scale);
    // OF1: the instance's span (a resting body's base is its own, the support mixture's moment-matched b̄, σ_b²); the RT z is its BASE
    // (countable_pose_cov.h: 0 floor-anchored, H − e hanging, b̄ resting with σ_b² added).
    const auto span = rc::published_span(inst);
    // MARGINAL yaw variance: within-mode Σ(5,5) + discrete-mode entropy p(1−p)(π/2)². A still-ambiguous near-square bed publishes an
    // honest ~45° (not the overconfident ~1° within-mode width) so the controller's uncertainty governor + epistemic planner know yaw
    // is unresolved. Collapses as evidence resolves the mode. See COUNTABLE.md.
    const float vyaw = scale * inst.ai2_belief.yaw_marginal_var();
    // Localization/chain covariance J·Σ_chain·Jᵀ (computed in the fitter) — the bed's room-frame position is conditional on the robot
    // pose, so its published uncertainty must include it. Flag on, Σ already does (the joint's θθ marginal integrates e), so the
    // belief adds nothing (published_chain_var).
    const Eigen::Vector2f chain_var = inst.ai2_belief.published_chain_var(inst.chain_cov_xx, inst.chain_cov_yy);

    // Everything from here — the self-gate, the edge write, the trace bookkeeping and the readout — is the SHARED publisher
    // (common/rt_covariance/rt_covariance.h). What stays above is the only part that is genuinely this object's: the mapping from
    // its own DOF to the pose block (countable_pose_cov.h, pure and tested).
    const rc::rtcov::Se3Var v = rc::published_pose_cov(Ss, vyaw, chain_var, span, scale);
    const bool cov_published = rc::rtcov::publish(*G_, room_id, inst.node_id, v, inst.last_pub_cov_trace, force, inst.node_name);

    // size_std_m rides the SAME gate (S1 fix round 1): the σ of the extents is the posterior at the LAST COVARIANCE PUBLISH, so it
    // is republished whenever rt_covariance is (the trace gate in rtcov::publish — no new threshold), and once on the first call
    // after the belief is seeded even when the geometry has settled. It is NOT tied to the extents' dead-band: Σ keeps shrinking
    // while the extents sit inside 3 mm, and a σ frozen at its last-geometry-change value would be the largest one it ever had.
    // OF1 Task 8: a resting body's height σ is its OWN height's (rc::own_height_var, from the own-height prior σ_h²); read only then.
    // CS1: on the same scaled Σ as the pose block (at the shipped RtCovScale = 1 that is the raw Σ; with a scale ≠ 1 the resting
    // body's own-height split reads the scaled H variance against the unscaled priors — stated, no class ships a scale ≠ 1).
    const float own_prior_var = inst.ai2_belief.params().prior_height_std * inst.ai2_belief.params().prior_height_std;
    if (const auto sd = rc::size_std_to_publish(cov_published, inst.size_std_published, Ss, span, own_prior_var); sd.has_value())
        if (auto node = G_->get_node(inst.node_id); node.has_value())
        {
            G_->add_or_modify_attrib_local<size_std_m_att>(node.value(), not inst.pub_kept ? *sd
                : rc::given_size_std(*sd, inst.model.state(), rc::published_state(inst), span));   // about the size given out
            G_->update_node(node.value());
        }
}

// ─── Mesh ────────────────────────────────────────────────────────────────────────────────────────

std::vector<float> CountableSceneGraph::make_countable_mesh(const CountableState& s, rc::countable::VerticalSpan span)
{
    // Flat triangle list (room frame): ONE solid floor-anchored box (12 tri). A bed is a single
    // cuboid — no top slab, no legs.
    std::vector<float> verts;
    verts.reserve(108);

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

    // Single solid box: centred at (cx, cy, zc), half extents (w/2, h/2, half) — floor→H, or [H − e, H] when it hangs.
    push_box(s.cx, s.cy, span.zc(s.countable_height), s.w * 0.5f, s.h * 0.5f, span.half(s.countable_height));

    return verts;
}

void CountableSceneGraph::write_countable_mesh(CountableInstance& inst, DSR::Node& node)
{
    const std::vector<float> verts = make_countable_mesh(rc::published_state(inst), rc::published_span(inst));
    G_->add_or_modify_attrib_local<mesh_vertices_att>(node, verts);
}

// ─── RT pose ─────────────────────────────────────────────────────────────────────────────────────

// Write the room→object RT edge (origin = the body's base; yaw only). NI1 v3 (R15): no dead-band of its own any more — step_write_model
// calls it exactly when the solid is (re)written, so the pose and the extents/mesh always come from the same published state. (The 5 cm
// corner band it had — rc::rtcov::rt_pose_moved — stays in the hood/table/cabinet agents.)
void CountableSceneGraph::write_rt_pose(std::uint64_t room_id, CountableInstance& inst)
{
    if (room_id == 0 or not rt_api_)
        return;

    const auto& s = rc::published_state(inst);   // NI1 v2: the projected pose (R12), else the data-only one
    // a RESTING body's origin z is its base b̄ (OF1), a hanging one's its underside, else the floor
    const auto span = rc::published_span(inst);
    const float z = span.z0(s.countable_height);

    auto room_opt = G_->get_node(room_id);
    if (not room_opt.has_value())
        return;

    // Countable node origin = BASE on the floor (z=0), NOT the mid-height. Every consumer assumes a
    // base origin: the retina box (z∈[origin, origin+height]), and bottle_concept's bed-top
    // lookup + support decision (top = origin.z + height). Publishing z=countable_height/2 put the
    // origin at mid-height → countable_top came out as 1.5·height → bottles failed the support test,
    // parented to the room and floated. Keep the base on the floor so top = 0 + height = height.
    // A hanging class's origin is its BODY's underside z = H − e (graph_obstacles.h: band [z, z + height_m]), not the floor; a
    // resting one's is the top of its support, the instance's base b (OF1).
    rc::rt::discard(rt_api_->insert_or_assign_edge_RT(room_opt.value(), inst.node_id,   // untimestamped, sole writer: TooOld/StoredAsFixed impossible
                                      {s.cx, s.cy, z},
                                      {0.0f, 0.0f, s.yaw}));
}

// ─── Epistemic proposal ──────────────────────────────────────────────────────────────────────────

void CountableSceneGraph::write_epistemic_proposal(DSR::Node& node, const EpistemicProposal& prop)
{
    G_->add_or_modify_attrib_local<epistemic_target_x_m_att>  (node, prop.epistemic_target_x_m);
    G_->add_or_modify_attrib_local<epistemic_target_y_m_att>  (node, prop.epistemic_target_y_m);
    G_->add_or_modify_attrib_local<epistemic_target_yaw_rad_att>(node, prop.epistemic_target_yaw_rad);
    G_->add_or_modify_attrib_local<epistemic_gain_att>        (node, prop.epistemic_gain);
    G_->add_or_modify_attrib_local<epistemic_pending_att>     (node, true);
    G_->update_node(node);
}

}  // namespace rc
