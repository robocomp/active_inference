// door_concept DoorCore adapter: CoreWorld callbacks, claim holds, convergence, epistemic NBV, and cycle publishing.
#include "specificworker.h"
#include "../../common/room_resolve/room_resolve.h"
#include "../../common/diag_log/rotating_csv.h"
#include "../../common/obj/convergence.h"
#include "../../common/dashboard/belief_series.h"
#include "../../common/exclusion/exclusion.h"
#include "../../common/nbv/graph_obstacles.h"
#include "../../common/graph_provenance/creation_stamp.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <fstream>
#include <limits>
#include <locale>
#include <print>
#include <ranges>
#include <vector>
#include <dsr/api/dsr_api.h>

namespace {
// Scalar model-uncertainty readout for model_uncertainty_att / the dashboard: the sum of the belief's
// per-DOF posterior stds from the AI2 covariance Σ over the wall-frame [s,w,h] (along-wall offset + panel
// width + height). Shrinks as the robot gathers viewpoints (mostly s, as the door is localised).
float belief_uncertainty(const rc::DoorInstance& inst)
{
    if (not inst.ai2_initialized)
        return 0.0f;
    const auto& S = inst.ai2_belief.covariance();
    const auto sd = [&](int i) { return std::sqrt(std::max(0.0f, S(i, i))); };
    return sd(0) + sd(1) + sd(2);
}
}  // namespace

const std::vector<rc::nbv::IdentifiedObstacle>& SpecificWorker::scene_obstacles()
{
    if (not scene_.obstacles_valid)
    {
        rc::door::CycleCost::Scope t(cost_, rc::door::CycleCost::Obstacles);
        rc::nbv::NodeCounts counts;
        scene_.obstacles = rc::nbv::collect_graph_obstacles_identified(*G, inner_eigen_.get(), 0, &counts);
        scene_.obstacles_valid = true;
        cost_.note_nodes(counts.objects, counts.boxes);
    }
    return scene_.obstacles;
}

const rc::nbv::Sensor& SpecificWorker::scene_sensor()
{
    if (not scene_.sensor_valid)
    {
        rc::door::CycleCost::Scope t(cost_, rc::door::CycleCost::Sensor);
        scene_.sensor = rc::nbv::sensor_from_graph(*G, inner_eigen_.get());
        scene_.sensor_valid = true;
    }
    return scene_.sensor;
}

// Retire one instance: drop its affordance node, forget it in the fitter, delete its graph node. The single
// teardown path shared by every lifecycle exit (merge / death), keeping the affordance+fitter+graph invariant.
// ★Named to match the other four agents, which already had it — this was the same three lines written inline.
std::vector<std::string> SpecificWorker::executing_target_names() const
{
    std::vector<std::string> names;
    for (const auto& e : G->get_edges_by_type("executing"))
        if (const auto n = G->get_node_info(e.to()); n.has_value()) names.push_back(n->name());
    return names;
}

// THE ONE CLAIM RULE (claim_hold.h): the `executing` edges' targets, and the affordance nodes a consumer claimed with no edge —
// active ∧ epistemic_pending on the node, PragmaticAffordance::poll's own reading of a pre-rollout consumer's claim (the controller
// claims door_concept's approach/open/cross/close that way).
rc::door::ClaimNames SpecificWorker::claim_names() const
{
    rc::door::ClaimNames c;
    c.executing = executing_target_names();
    for (const auto& a : G->get_nodes_by_type("affordance"))
        if (a.name().starts_with("aff_door_")
            and G->get_attrib_by_name<active_att>(a).value_or(false) and G->get_attrib_by_name<epistemic_pending_att>(a).value_or(false))
            c.edgeless.push_back(a.name());
    return c;
}

bool SpecificWorker::door_claimed(std::uint64_t door_id) const
{
    const auto door = G->get_node(door_id);
    if (not door.has_value()) return false;
    const auto claims = claim_names();
    return rc::door::door_is_claimed(door->name(), claims.view());
}

bool SpecificWorker::hold_for_claim(std::uint64_t id, bool delete_door, const char* why)
{
    const auto door = G->get_node(id);
    if (not door.has_value() or not door_claimed(id)) return false;
    std::uint64_t cross_aff = 0;
    std::vector<std::uint64_t> kept;
    if (auto it = fitter_->instances().find(id); it != fitter_->instances().end())
    {
        log_instance_teardown(it->second, "held for a claim");
        cross_aff = it->second.aff_cross.node_id();
        // every affordance no claim stands on goes now (an offer from a door that is no longer ours must not stand);
        // aff_<door>_cross stays so the consumer's `executing` edge keeps its target, and so does any other affordance a
        // consumer claimed (THE ONE CLAIM RULE: an edgeless `close`, say) — kept in the hold, deleted at its release
        const auto claims = claim_names();
        const auto claimed_by_name = [&](const std::string& n)
        { return std::ranges::contains(claims.executing, n) or std::ranges::contains(claims.edgeless, n); };
        it->second.affordance.remove();
        for (auto* a : {&it->second.aff_approach, &it->second.aff_open, &it->second.aff_close})
        {
            if (const auto an = G->get_node_info(a->node_id()); an.has_value() and claimed_by_name(an->name()))
                kept.push_back(a->node_id());
            else
                a->remove();
        }
        fitter_->forget_node(id);
    }
    if (cross_aff == 0)
        if (const auto a = G->get_node_info("aff_" + door->name() + "_cross"); a.has_value()) cross_aff = a->id();
    held_doors_.insert(id);   // not a door of this agent's world any more: never fitted, adopted or offered (fit_targets, add_or_assign_node_slot)
    const bool first = claim_holds_.hold(id, door->name(), cross_aff, delete_door);
    for (const auto k : kept) claim_holds_.keep(id, k);
    if (first)
        std::print("door_concept: [claim] {} ({}) HELD — a claim is executing on one of its affordances; {} is deferred until the "
                   "claim ends ({})\n", door->name(), id, delete_door ? "its deletion" : "the removal of its cross affordance", why);
    return true;
}

// The deferred half: on the first cycle the claim is gone, what was kept for it goes. Event-driven — the only condition is
// the graph's `executing` edges; a hold whose consumer never ends its claim stays, and says so once (above).
void SpecificWorker::step_claim_holds()
{
    if (claim_holds_.empty()) return;
    const auto claims = claim_names();
    for (const auto& f : claim_holds_.take_free(claims.view()))
    {
        if (f.hold.cross_aff_id != 0 and G->has_node(f.hold.cross_aff_id))
            G->delete_node(f.hold.cross_aff_id);
        for (const auto k : f.hold.kept_aff_ids)
            if (G->has_node(k)) G->delete_node(k);
        const bool door_alive = G->has_node(f.door_id);
        if (door_alive and f.hold.delete_door)
        {
            held_doors_.erase(f.door_id);          // a retire, as retire_instance would have done it: no late-carry bookkeeping
            memory_published_.erase(f.door_id);
            G->delete_node(f.door_id);
            std::print("door_concept: [claim] {} ({}) REAPED — the claim on it has ended (held since its retire)\n",
                       f.hold.door_name, f.door_id);
        }
        else
            std::print("door_concept: [claim] {} ({}) released from its claim hold — the kept cross affordance is removed; the door "
                       "{}\n", f.hold.door_name, f.door_id,
                       door_alive ? "stays HELD in the room left behind and goes with that room (reap_archived_rooms)"
                                  : "node is already gone");
    }
}

void SpecificWorker::retire_instance(std::uint64_t id)
{
    if (hold_for_claim(id, /*delete_door=*/true, "retire")) return;
    if (auto it = fitter_->instances().find(id); it != fitter_->instances().end())
    {
        log_instance_teardown(it->second, "retire");
        it->second.affordance.remove();
        // Remove all four pragmatic affordances as well: deleting the door node does not delete its
        // affordance children, so skipping any leaves an orphaned offer in the graph.
        it->second.aff_approach.remove();
        it->second.aff_open.remove();
        it->second.aff_cross.remove();
        it->second.aff_close.remove();
    }
    memory_published_.erase(id);
    fitter_->forget_node(id);
    G->delete_node(id);
}

// Run DoorCore (src/core/door_core.h) on this cycle's snapshot; graph side effects run via CoreWorld.
void SpecificWorker::run_tracker_slice()
{
    core_->step(input_snapshot_.current());
}

std::uint64_t SpecificWorker::CoreWorld::room_id() const { return w_.room_node_id_; }

std::vector<Eigen::Vector2f> SpecificWorker::CoreWorld::room_polygon() const
{ return w_.fitter_ ? w_.fitter_->room_polygon() : std::vector<Eigen::Vector2f>{}; }

std::vector<std::pair<std::uint64_t, rc::DoorFitState*>> SpecificWorker::CoreWorld::fit_states() const
{
    std::vector<std::pair<std::uint64_t, rc::DoorFitState*>> out;
    if (not w_.fitter_) return out;
    out.reserve(w_.fitter_->instances().size());
    for (auto& [id, inst] : w_.fitter_->instances())   // ★the map's own order: association ties and Phi rows follow it
        out.emplace_back(id, &inst);
    return out;
}

// compute()'s old door loop, its graph half: the doors to fit, in graph order. Doors are generic `object` nodes named
// "door_*" (schema migration); filter by name prefix.
std::vector<std::uint64_t> SpecificWorker::CoreWorld::fit_targets()
{
    fit_nodes_.clear();
    std::vector<std::uint64_t> ids;
    for (const auto& node : w_.G->get_nodes_by_type("object"))
        if (node.name().starts_with("door") and not rc::room::is_proto_mirror(*w_.G, node)   // a mirror is not a belief
            and not rc::interaction::is_anchor(*w_.G, node)    // nor is the passage door's robot-relative copy
            and not w_.held_doors_.contains(node.id()))        // nor a door HELD in the room left behind (release_room)
        {
            ids.push_back(node.id());
            fit_nodes_.insert_or_assign(node.id(), node);
        }
    return ids;
}

// process_door_node's graph half, before the fit: the instance (ensure_instance), the dashboard series and the canvas.
rc::DoorFitState* SpecificWorker::CoreWorld::begin_fit(std::uint64_t id)
{
    const auto nit = fit_nodes_.find(id);
    if (nit == fit_nodes_.end()) return nullptr;
    const DSR::Node& node = nit->second;
    const bool created = w_.fitter_->ensure_instance(node, w_.room_node_id_);
    auto& inst = w_.fitter_->instances().at(node.id());

    if (created)
    {
        // Register per-instance time-series (Qt dashboards stay in the worker).
        if (w_.ts_plot_)
        {
            w_.ts_plot_->add_series(inst.node_name + "_fe",  QColor(255, 170,   0), 1.1f);
            if (w_.ts_cov_plot_) w_.ts_cov_plot_->add_series(inst.node_name + "_cov", QColor(  0, 190, 255), 1.1f);
            if (w_.ts_res_plot_) w_.ts_res_plot_->add_series(inst.node_name + "_res", QColor(170,  80, 255), 1.1f);
        }
        w_.place_door_on_canvas(node, inst);
    }

    // The RT parent is resolved lazily — a door is born hanging from the room and moves under a wall_*
    // node as soon as one is near enough. Re-place it when that happens, or the canvas keeps drawing it
    // where its FIRST parent was.
    w_.place_door_on_canvas(node, inst);
    return &inst;
}

// process_door_node's graph half, after a fit that ran: persist the belief, convergence, the epistemic step.
void SpecificWorker::CoreWorld::after_fit(std::uint64_t id, const rc::door::core::DoorObservation& obs, float free_energy)
{
    const auto nit = fit_nodes_.find(id);
    auto it = w_.fitter_->instances().find(id);
    if (nit == fit_nodes_.end() or it == w_.fitter_->instances().end()) return;
    w_.publish_door_cycle(it->second, nit->second, obs, free_energy);
}

std::optional<rc::door::core::IdentityMatch> SpecificWorker::CoreWorld::match_identity(const Eigen::Vector2f& xy) const
{
    const DoorIdentity* i = w_.match_identity(xy);
    if (i == nullptr) return std::nullopt;
    return rc::door::core::IdentityMatch{i->name, i->xy};
}

void SpecificWorker::CoreWorld::retire(std::uint64_t id) { w_.retire_instance(id); }

void SpecificWorker::CoreWorld::set_assigned_mask(std::uint64_t id, int slice)
{
    if (auto it = w_.fitter_->instances().find(id); it != w_.fitter_->instances().end())
        it->second.assigned_mask_idx = slice;
}

void SpecificWorker::CoreWorld::set_mask_responsibility(std::uint64_t id, float rho)
{
    if (auto it = w_.fitter_->instances().find(id); it != w_.fitter_->instances().end())
        it->second.mask_rho = rho;
}

// What ran between the association and the births in the old run_instance_tracker — kept in place, in order.
void SpecificWorker::CoreWorld::after_association(const rc::door::core::TrackerCycleInfo& info)
{
    // Evidence-pipeline counters (section 1 of the dashboard). Same fields every concept agent fills.
    auto& ev = w_.ev_g_;
    ev.mask_frame_id = info.mask_frame_id;
    ev.total_slices  = info.total_slices;
    ev.class_dets    = info.class_dets;
    ev.assigned      = info.assigned;
    ev.discarded     = info.class_dets - info.assigned;
    ev.births       += info.tracker_births;
    ev.births_cum   += static_cast<long>(info.tracker_births);
    ev.removals     += info.tracker_deaths;
    ev.removals_cum += static_cast<long>(info.tracker_deaths);
    ev.merges       += info.merges;       // the merge sweep's counter (common/track/merge_instances.h's rule)
    ev.merges_cum   += info.merges;
    // The remembered-door look reads this frame's detections as "seen there" (door_look.h, step_remembered_looks).
    w_.look_new_frame_ = info.new_frame;
    w_.look_dets_xy_ = info.dets_xy;

    // Refresh the semantic field and camera frames once per cycle before DoorCore's existence update so all
    // doors are judged against the same frame. Log the detect probe BEFORE the existence update so each row
    // records the prior belief before integrating that cycle's outcome.
    const bool semantic_ok = w_.semantic_field_.refresh(w_.G.get(), rc::door_semantic_class_id());
    w_.input_snapshot_.capture_semantic(w_.semantic_field_, semantic_ok);
    // One RGB frame per cycle, deep-copied out of the loaned SHM view by the ingestor.
    if (w_.rgb_ingestor_)
        w_.rgb_ingestor_->pump();
    if (w_.depth_ingestor_)
        w_.depth_ingestor_->pump();
    w_.refresh_door_actuation_ui();

    w_.log_detect_probe();
    // (The existence update — Existence.Enabled — runs next, inside the DoorCore: it reads the semantic plane captured
    //  above from the input and the frames from stage_images below.)
}

// The frames the core's existence checks score, after the pump above: the ingestors' own (BGR, decoded depth).
void SpecificWorker::CoreWorld::stage_images(rc::door::core::ImageSource& images)
{
    static const cv::Mat empty;
    images.stage_live(w_.rgb_ingestor_ ? w_.rgb_ingestor_->frame() : empty,
                      w_.depth_ingestor_ ? w_.depth_ingestor_->frame() : empty,
                      w_.rgb_ingestor_ ? w_.rgb_ingestor_->stamp_ms() : 0);   // one geometry look per RGB frame
}

// An existence REMOVE, the graph half that ran BEFORE the old REMOVE row: keep the place as a REMOVED row of the identity table
// ("no door here", the prior of any candidate there) and log the affordance withdrawals.
void SpecificWorker::CoreWorld::before_remove(std::uint64_t id)
{
    if (const auto it = w_.fitter_->instances().find(id); it != w_.fitter_->instances().end())
    {
        w_.mark_identity_removed(it->second, std::chrono::duration_cast<std::chrono::milliseconds>(
                                     std::chrono::system_clock::now().time_since_epoch()).count());
        w_.log_instance_teardown(it->second, "existence remove");
    }
}

// …and AFTER it: the shadow-mode death record, the affordance nodes, the fit state, the node.
void SpecificWorker::CoreWorld::remove_door(std::uint64_t id, float L)
{
    if (const auto it = w_.fitter_->instances().find(id); it != w_.fitter_->instances().end())
    {
        // Shadow-mode death record (§4.2), taken BEFORE teardown while the state that justified
        // the kill is readable. Low p_detect here ⇒ our removal bug, not a classifier phantom.
        w_.log_phantom_event("DEATH", id, it->second.node_name,
                             it->second.model.state().cx, it->second.model.state().cy, &it->second,
                             std::format("L {:.2f}", L));
        // Reopen door_questions BEFORE deleting the door node so consumers never see a transient
        // doorless-and-settled room between deletion and wall-hypothesis re-seeding later this cycle.
        w_.publish_door_questions(true);
        if (w_.hold_for_claim(id, /*delete_door=*/true, "existence remove")) return;   // claim_hold.h: not under a claim
        it->second.affordance.remove();
        it->second.aff_approach.remove();   // and the three pragmatic siblings — see retire_instance
        it->second.aff_open.remove();
        it->second.aff_cross.remove();
        it->second.aff_close.remove();
    }
    w_.fitter_->forget_node(id);
    w_.G->delete_node(id);
}

std::uint64_t SpecificWorker::CoreWorld::create_door(const rc::door::core::BirthRequest& r)
{
    // no door is named before ltsm's counter is in (step_door_memory): 0 = not born this cycle, the evidence asks again next cycle
    if (not w_.door_names_ready()) return 0;
    const Eigen::Vector3f& c = r.centroid;
    const auto counter_before = w_.next_door_index_;
    const auto new_id = w_.scene_graph_->create_instance_from_detection(c, r.room_id, r.preferred_name, w_.next_door_index_);
    w_.persist_door_counter(counter_before);
    if (new_id != 0)
    {
        // Resolve mutual-exclusion seniority at birth (common/exclusion): create_instance_from_detection fires
        // modify_node_slot synchronously on this thread, so the instance already exists in fitter_ here.
        if (auto it = w_.fitter_->instances().find(new_id); it != w_.fitter_->instances().end())
            it->second.exclusion.resolve_at_birth({c.x(), c.y(), w_.cfg_.door_prior_w_m, 0.10f /*leaf thickness*/, 0.0f},
                                                  w_.core_->claims(), 0.0f, w_.cfg_.door_prior_h_m);
        // Shadow-mode birth record (CONCEPT_AGENT_LIFECYCLE.md §4.2): place + viewpoint that
        // produced it, so a phantom that dies young is attributable to both.
        w_.log_phantom_event("BIRTH", new_id, "", c.x(), c.y(), nullptr, "");
    }
    return new_id;
}

std::optional<std::string> SpecificWorker::CoreWorld::adopt_birth(std::uint64_t new_id, int slice,
                                                                  const Eigen::Vector3f& c)
{
    if (const auto nopt = w_.G->get_node(new_id); nopt.has_value())
    {
        w_.fitter_->ensure_instance(nopt.value(), w_.room_node_id_);
        if (auto it = w_.fitter_->instances().find(new_id); it != w_.fitter_->instances().end())
            it->second.assigned_mask_idx = slice;
        // Write the identity down NOW, at the birth place. Waiting for removal or shutdown loses it
        // to a SIGKILL — and the fleet gets SIGKILLed (see the attr-signal starvation note); the
        // aperture is refined by the later upserts anyway.
        w_.note_identity(nopt->name(), Eigen::Vector2f(c.x(), c.y()));
    }
    if (const auto it = w_.fitter_->instances().find(new_id); it != w_.fitter_->instances().end())
        return it->second.node_name;
    return std::nullopt;
}

// ─── NBV decision monitor (etc/door_nbv_log.csv) ────────────────────────────────────────────────
//
// "The robot is still being sent into the door" has THREE possible authors — the four-face plan, the pose we
// publish, or the controller's own standpoint repair downstream — and no artefact could tell them apart. This
// row is the producer's full confession: where the door is, where we told the robot to stand, how far apart
// those are, and the per-face evidence behind the choice. If `dist_m` here is healthy (~the stand-off) and the
// robot still ends up at the leaf, the defect is downstream of this agent and the CSV proves it.
//
// One row per PUBLISHED proposal (i.e. per affordance refresh), so it lines up 1:1 with what the controller
// can see. Written through the classic locale — see CLAUDE.md: these machines run es_ES, and an ofstream that
// picks up a comma separator would corrupt its own columns on read-back.
void SpecificWorker::log_nbv_decision(const rc::DoorInstance& inst, const rc::nbv::Plan& plan,
                                      const rc::EpistemicProposal& prop)
{
    static std::ofstream csv = []
    {
        std::ofstream f; rc::diag::open_rotating(f, "etc/door_nbv_log.csv");
        f.imbue(std::locale::classic());
        f << "cycle,node,valid,door_cx,door_cy,door_yaw,door_w,ap_cx,ap_cy,"
             "face,standoff_m,band_min_m,band_max_m,tgt_x,tgt_y,tgt_yaw,dist_to_door_m,tgt_in_room,gain,"
             "vis_px,vis_nx,vis_py,vis_ny,reach_px,reach_nx,reach_py,reach_ny,"
             "pdet_px,pdet_nx,pdet_py,pdet_ny,exp_px,exp_nx,exp_py,exp_ny,n_obstacles\n";
        return f;
    }();
    if (not csv)
        return;

    const auto& ms = inst.model.state();
    // THE number to read first: how far the published standpoint is from the door the robot must photograph.
    // A value near 0 means we are driving it into the leaf; it should sit inside [band_min, band_max].
    const float dist = std::hypot(prop.epistemic_target_x_m - ms.cx, prop.epistemic_target_y_m - ms.cy);
    const bool in_room = fitter_->has_room_polygon()
                       ? fitter_->point_in_room(Eigen::Vector2f(prop.epistemic_target_x_m,
                                                                prop.epistemic_target_y_m), 0.0f)
                       : true;
    static const char* fn[4] = {"+x", "-x", "+y", "-y"};
    csv << inst.processed_cycles << ',' << inst.node_name << ',' << (plan.valid ? 1 : 0) << ','
        << ms.cx << ',' << ms.cy << ',' << ms.yaw << ',' << ms.w << ',' << ms.ap_cx << ',' << ms.ap_cy << ','
        << (plan.valid ? fn[plan.best_face] : "-") << ',' << plan.best_standoff_m << ','
        << plan.standoff_min_m << ',' << plan.standoff_max_m << ','
        << prop.epistemic_target_x_m << ',' << prop.epistemic_target_y_m << ','
        << prop.epistemic_target_yaw_rad << ',' << dist << ',' << (in_room ? 1 : 0) << ','
        << prop.epistemic_gain;
    for (int i = 0; i < 4; ++i) csv << ',' << plan.face_visible[i];
    for (int i = 0; i < 4; ++i) csv << ',' << (plan.face_reachable[i] ? 1 : 0);
    for (int i = 0; i < 4; ++i) csv << ',' << plan.face_p_detect[i];
    for (int i = 0; i < 4; ++i) csv << ',' << plan.face_gains[i];
    csv << ',' << nbv_obstacle_count_ << '\n';
    csv.flush();

    // Loud, once, if we ever publish a standpoint ON the door: that is the user-visible "crash into it"
    // symptom, and it must never pass silently just because a CSV recorded it.
    if (plan.valid and dist < plan.standoff_min_m * 0.5f)
    {
        static int shouted = 0;
        if (shouted++ < 5)
            std::print("door_concept: [NBV] ★PUBLISHING A STANDPOINT ON THE DOOR — {} target=({:.2f},{:.2f}) is "
                       "{:.2f} m from the leaf, band=[{:.2f},{:.2f}] face={} in_room={}\n",
                       inst.node_name, prop.epistemic_target_x_m, prop.epistemic_target_y_m, dist,
                       plan.standoff_min_m, plan.standoff_max_m, fn[plan.best_face], in_room ? 1 : 0);
    }
}

void SpecificWorker::publish_door_cycle(rc::DoorInstance& inst,
                                         const DSR::Node& node,
                                         const DoorObservation& observation,
                                         float free_energy)
{
    const auto node_id = node.id();
    if (not scene_graph_->persist_door_belief(inst, node_id, room_node_id_, free_energy))
        return;
    if (not assess_door_state(inst, node_id, free_energy))
        return;
    publish_door_diagnostics(inst, observation, free_energy);
    publish_door_intentions(inst, node_id, observation, free_energy);
}

bool SpecificWorker::assess_door_state(rc::DoorInstance& inst, uint64_t node_id, float free_energy)
{
    auto node_opt = G->get_node(node_id);
    if (not node_opt.has_value())
        return false;

    step_convergence(inst, node_opt.value(), free_energy);
    return true;
}

void SpecificWorker::publish_door_diagnostics(const rc::DoorInstance& inst,
                                               const DoorObservation& observation,
                                               float free_energy)
{
    rc::dash::publish_belief_series({ts_plot_, ts_surprise_plot_, ts_cov_plot_, ts_res_plot_},
                                   {.node = inst.node_name,
                                     .free_energy  = free_energy,
                                     .fe_baseline  = inst.fe_baseline,
                                     .fe_surprise  = inst.fe_surprise,
                                     .uncertainty  = belief_uncertainty(inst),
                                     .residual_pts = static_cast<float>(inst.dbg_resid_pts)});

    if (fitter_->should_log(inst))
        std::print("[{}] series: FE={:.4f} U(Σ)={:.3f} res={}\n",
                   inst.node_name, free_energy, belief_uncertainty(inst), observation.residual_pts.size());
}

void SpecificWorker::publish_door_intentions(rc::DoorInstance& inst,
                                              uint64_t node_id,
                                              const DoorObservation& observation,
                                              float free_energy)
{
    // step_epistemic now owns the propose-vs-withdraw decision via the planner's ΔH (it withdraws
    // when the expected information gain falls below threshold), so it runs unconditionally rather
    // than being gated on the legacy coverage-deficit proxy.
    if (auto node_opt = G->get_node(node_id); node_opt.has_value())
    {
        step_epistemic(inst, node_opt.value());
        log_epistemic_transition(inst);
    }
}

void SpecificWorker::step_convergence(rc::DoorInstance& inst,
                                       DSR::Node& node,
                                       float free_energy)
{
    // Convergence on STATE stability, not |ΔFE|: the free energy keeps jittering with queue
    // churn / point-count even when the fitted geometry is settled, so it never latched. Track
    // how much the accepted state moved between cycles instead.
    const auto& s = inst.model.state();
    const auto& p = inst.prev_conv_state;
    // phi is in the sum so a door SWINGING cannot read as "converged" (its centre and yaw move together
    // in a way the other terms alone under-report). Contributes exactly 0 while phi is pinned.
    const float state_delta = inst.has_prev_conv_state
        ? (std::abs(s.cx - p.cx) + std::abs(s.cy - p.cy) + std::abs(s.w - p.w) +
           std::abs(s.h - p.h) + std::abs(s.yaw - p.yaw) + std::abs(s.phi - p.phi))
        : std::numeric_limits<float>::max();
    inst.prev_conv_state = s;
    inst.has_prev_conv_state = true;

    // The convergence RULE (counter, verdict, graph writes) is shared — common/obj/convergence.h. What stays
    // here is the one per-object part: which DOFs enter state_delta, above.
    const float model_uncertainty = belief_uncertainty(inst);
    const bool stable_edge = rc::converge::step(*G, node, state_delta, model_uncertainty,
                                                inst.frames_converged, inst.model_stable,
                                                {cfg_.state_eps, cfg_.K_stable});
    if (fitter_->should_log(inst))
    {
        const auto& cs = inst.model.state();
        std::print("[{}] convergence: pos=({:.2f},{:.2f}) yaw={:.2f} Δstate={:.4f} stable={}/{} U(Σ)={:.3f}m\n",
                   inst.node_name, cs.cx, cs.cy, cs.yaw, state_delta, inst.frames_converged, cfg_.K_stable,
                   model_uncertainty);
    }

    if (stable_edge and inst.model_stable)
        std::print("door_concept: node '{}' STABLE (F={:.4f})\n", inst.node_name, free_energy);
}

void SpecificWorker::step_epistemic(rc::DoorInstance& inst, DSR::Node& node)
{
    const rc::door::CycleCost::Scope epistemic_cost(cost_, rc::door::CycleCost::Epistemic);   // nested in `core` (the fit calls it)
    // Peripheral hypothesis (Part C-birth) — GLANCE or GO-AND-CHECK, decided by whether it has a RANGE.
    //
    //   · bearing only  → ORIENT: rotate in place down the ray. There is no trustworthy (x,y) to drive to,
    //                     so proposing one would be inventing a destination. The broad along-ray Σ already
    //                     makes the gain high, and one glance usually collapses it.
    //   · with a range  → the normal Servo path: the hypothesis has a real (x,y), so the planner's viewpoint
    //                     is meaningful and the affordance becomes "GO THERE and check". This is the rung the
    //                     range cascade unlocks (door_bearing_range.h).
    //
    // Note this reads `hypothesis_range_known`, not the σ, deliberately: how MUCH the range is trusted is
    // already carried by Σ into the planner's gain and stand-off, so a second σ test here would double-count.
    const bool orient = inst.is_bearing_hypothesis and not inst.hypothesis_range_known;

    // Shared epistemic step (common/epistemic_step): holds a standing offer on both uninitialized and
    // non-finite bail paths so a just-completed affordance cannot get stuck Completed.
    rc::epistemic::StepHooks<rc::EpistemicProposal> hooks;

    // Remember look sites handed back by the controller (Unreachable/Infeasible/OutsideRoom) as decaying
    // blocked evidence, since the controller's local occupancy is outside the NBV obstacle set.
    const auto look_now_ms = static_cast<std::int64_t>(rc::provenance::now_ms());
    const float look_memory_s = cfg_.pragmatic.approach_refusal_memory_s;
    inst.look_unplaceable = false;
    inst.look_memory.prune(look_now_ms, look_memory_s);
    if (const auto aid = inst.affordance.node_id(); aid != 0)
        if (const auto an = G->get_node(aid); an.has_value())
        {
            const bool active  = G->get_attrib_by_name<active_att>(an.value()).value_or(false);
            const bool pending = G->get_attrib_by_name<epistemic_pending_att>(an.value()).value_or(true);
            const auto outcome = rc::affordance::read_outcome(an.value());
            if (pending)
                inst.look_handback_taken = false;
            else if (not active and not inst.look_handback_taken and inst.look_offered_valid
                     and (outcome == rc::affordance::Outcome::Unreachable or outcome == rc::affordance::Outcome::Infeasible
                          or outcome == rc::affordance::Outcome::OutsideRoom))
            {
                const float side = (inst.look_offered_xy - inst.aperture.centre_xy()).dot(inst.aperture.across_u()) < 0.0f ? -1.0f : 1.0f;
                inst.look_memory.refuse(inst.aperture, side, G ? rc::room::current_room_frame(*G) : std::string{},
                                        inst.look_offered_xy, look_now_ms);
                inst.look_handback_taken = true;
                std::print("door_concept: [look] {} site ({:.2f},{:.2f}) handed back ({}) — remembered as blocked (decays on {:.0f} s); "
                           "the look is re-sited around it\n", inst.node_name, inst.look_offered_xy.x(), inst.look_offered_xy.y(),
                           rc::affordance::to_string(outcome), look_memory_s);
            }
        }

    hooks.compute = [&]() -> std::optional<rc::EpistemicProposal>
    {
        // Σ-based D-optimal NBV from the belief. Skip until the belief has seen its first frame (else Σ is
        // the broad prior and the proposal is moot).
        if (not inst.ai2_initialized)
            return std::nullopt;
        // Include room walls as obstacles alongside fitted objects so grazing edge-on viewpoints are naturally
        // occluded (visible_fraction collapses through wall geometry rather than an angular threshold).
        // Punch out every initialized door aperture (including this one) so head-on and through-door views stay clear.
        auto obstacles = rc::nbv::obstacles_excluding(scene_obstacles(), inst.node_id);   // the cycle's one walk, minus this door
        if (fitter_->has_room_polygon())
        {
            std::vector<rc::nbv::WallGap> gaps;
            gaps.reserve(fitter_->instances().size());
            for (const auto& [oid, other] : fitter_->instances())
            {
                if (other.is_bearing_hypothesis or not other.ai2_initialized)
                    continue;   // no trustworthy aperture yet — punching a hole here would invent a sightline
                const auto& os = other.model.state();
                gaps.push_back({Eigen::Vector2f(os.ap_cx, os.ap_cy), 0.5f * os.w});
            }
            // Wall depth = the depth of material this aperture is cut through, i.e. the leaf's own fitted
            // thickness. A derived physical quantity, not a new knob — and occlusion by a plane is insensitive
            // to it anyway (a ray either crosses the plane or runs along it).
            const auto walls = rc::nbv::wall_obstacles(fitter_->room_polygon(),
                                                       std::max(1e-3f, inst.model.state().thickness), gaps);
            obstacles.insert(obstacles.end(), walls.begin(), walls.end());
        }
        nbv_obstacle_count_ = static_cast<int>(obstacles.size());   // 0 walls ⇒ the room polygon never arrived

        rc::nbv::Plan nbv_plan;
        const std::string look_room = G ? rc::room::current_room_frame(*G) : std::string{};
        const std::function<float(const Eigen::Vector2f&)> site_refused = [&](const Eigen::Vector2f& q)
        {
            const float side = (q - inst.aperture.centre_xy()).dot(inst.aperture.across_u()) < 0.0f ? -1.0f : 1.0f;
            return inst.look_memory.p_refused(inst.aperture, side, look_room, q, look_now_ms, look_memory_s,
                                              0.5f * cfg_.pragmatic.robot_passage_width_m + cfg_.pragmatic.passage_margin_m);
        };
        // The existence question rides in the same gain (nats): high for a door only the 360 has reported, ~0 once the ZED settled it.
        const rc::ExistenceLook exist_look{inst.belief.p(), core_->detectors().zed.hit_rate, core_->detectors().zed.false_alarm};
        rc::EpistemicProposal prop =
            epistemic_planner_.compute(inst.ai2_belief, cfg_.ai2_range_noise_lat_per_m, cfg_.ai2_sigma_base_m,
                                       scene_sensor(), obstacles,
                                       fitter_->room_polygon(), &nbv_plan, &exist_look, &site_refused);
        log_nbv_decision(inst, nbv_plan, prop);   // logs REFUSED proposals too — keep it before the check
        // Hysteresis on remaining unrefused offer share (same Schmitt band as pragmatic affordances).
        if (prop.valid and prop.is_finite())
        {
            const auto& pg = cfg_.pragmatic;
            inst.look_offer_on = inst.look_offer_on ? prop.offer_share >= pg.withdraw_prob : prop.offer_share > pg.offer_prob;
            if (not inst.look_offer_on)
            {
                inst.look_unplaceable = true;
                return std::nullopt;
            }
        }
        // Degenerate (non-finite) fit — retry next cycle.
        if (not prop.valid or not prop.is_finite())
            return std::nullopt;
        if (orient)
            prop.epistemic_target_yaw_rad = inst.hypothesis_azimuth;
        return prop;
    };

    // Write attributes to the door node (read by legacy consumers)
    hooks.record = [&](const rc::EpistemicProposal& published, float /*raw_gain*/)
    {
        scene_graph_->write_epistemic_proposal(node, published);
        // ★D4: the site a hand-back refers to is the one the step PUBLISHES here, not every cycle's computed proposal.
        inst.look_offered_xy = {published.epistemic_target_x_m, published.epistemic_target_y_m};
        inst.look_offered_valid = true;
    };

    hooks.on_affordance_created = [this] { trigger_graph_layout_twopi(); };

    rc::epistemic::step(inst, *G,
                        {.cooldown_cycles = cfg_.epistemic_cooldown_cycles, .orient_mode = orient},
                        hooks);

    // A look that cannot be placed anywhere is WITHDRAWN, never left offered at a site already handed back (the executing claim,
    // if any, is the controller's to finish). It returns by itself as the remembered hand-backs decay.
    if (inst.look_unplaceable and inst.affordance.node_id() != 0
        and inst.affordance.state() != rc::ObjectAffordance::State::executing)
    {
        inst.affordance.remove();
        inst.look_offered_valid = false;
        std::print("door_concept: [look] {} WITHDRAWN — every viewpoint that sees the door is a remembered hand-back "
                   "(back as they decay on {:.0f} s)\n", inst.node_name, look_memory_s);
    }
}
