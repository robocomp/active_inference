// door_concept room transitions: room following, entry mirrors, face naming, adoption, and carried crossings.
#include "specificworker.h"
#include "specificworker_internal.h"
#include "door_leaf_visibility.h"
#include "../../common/room_transition/startup_recall.h"
#include "../../common/ltsm_topology/topology_decode.h"
#include "../../common/room_resolve/room_resolve.h"
#include "../../common/room_transition/exit_fact.h"
#include "../../common/graph_provenance/creation_stamp.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <format>
#include <print>
#include <ranges>
#include <unordered_set>
#include <vector>
#include <dsr/api/dsr_api.h>

using namespace rc::door_worker_detail;

std::string SpecificWorker::current_room_name() const
{
    if (room_node_id_ == 0) return {};
    if (const auto n = G->get_node_info(room_node_id_); n.has_value())
        room_name_cache_ = {room_node_id_, n->name()};
    // ltsm evicts the room left behind BEFORE release_room runs; its doors are still written under its name.
    return room_name_cache_.first == room_node_id_ ? room_name_cache_.second : std::string{};
}

std::optional<std::uint64_t> SpecificWorker::resolve_current_room() const
{
    if (not G) return std::nullopt;
    // `current` is ltsm_agent's ONE output into the live graph: robot --[current]--> room. Read it by
    // EDGE TYPE rather than by walking from a robot node we would have to identify by name — the robot
    // node is "Shadow" on one platform and something else on the next, and a name is a second source of
    // truth that drifts. The destination's TYPE is the check that matters.
    std::optional<std::uint64_t> found;
    int n_room_edges = 0;
    for (const auto& e : G->get_edges_by_type("current"))
    {
        const auto dst = G->get_node_info(e.to());
        if (not dst.has_value() or dst.value().type() != "room")
            continue;                       // a `current` edge to something that is not a room is not ours to read
        ++n_room_edges;
        found = e.to();
    }
    // ★TWO `current` EDGES IS AMBIGUOUS, AND GUESSING IS WORSE THAN WAITING. It would mean the owner is
    // mid-write or two writers exist; either way picking one at random could let go of a room we are
    // still in. Report nothing, which the caller treats as "no information", not as a release.
    if (n_room_edges > 1)
    {
        static int warned = 0;
        if (warned++ % 120 == 0)
            std::print("door_concept: [room] {} `current` edges point at rooms — ambiguous, not following "
                       "any of them until exactly one remains\n", n_room_edges);
        return std::nullopt;
    }
    return found;
}

void SpecificWorker::step_room_following()
{
    if (not G) return;
    latch_recall_names();   // BEFORE the switch below: ltsm may retire the recall the moment the room is live again
    const auto current = resolve_current_room();

    // ★ABSENCE OF A `current` EDGE IS NOT A RELEASE, and this is the whole backward-compatibility
    // contract. Nothing in today's fleet publishes that edge, so `current` is nullopt everywhere and this
    // function must behave exactly as the old latch did — otherwise shipping it would make every agent
    // let go of every room on the first cycle. "Nobody has told me where I am" and "I have been told I am
    // somewhere else" are different facts and only the second one releases anything.
    if (not current.has_value())
    {
        if (room_node_id_ == 0)                       // the legacy first-resolution path, unchanged
        {
            // ★Not rooms.front(): with a proto-room in the graph that is a coin toss (unordered_set).
            if (const auto room = rc::room::current_room(*G); room.has_value())
            {
                room_node_id_ = *room;
                decision_log_.record(rc::door::DoorDecisionKind::RoomSwitch, room_node_id_, {}, 0.0, 0.0, 0.0, 0.0, "first resolution");
                enter_room_memory(room_node_id_, true);
            }
        }
        return;
    }

    if (room_node_id_ == *current)
    {
        step_adoption();          // a rename of THIS room (same id) is followed here, never released
        step_crossing_proof();    // a crossing whose room has stood becomes proof (after the adoption: a withdrawal must be seen first)
        step_pending_restore();   // a recalled room's doors, once its polygon is loaded
        step_phantom_save();      // refuted places changed -> the private phantom file
        fitter_->seed_leaf_from_recalls();   // a recall_* child that appeared after the door was restored
        // The crossed door was HELD at the switch and has been deleted with its room since: carry it across now.
        if (carry_pending_room_ == room_node_id_ and not lost_doors_.empty())
        {
            carry_pending_room_ = 0;
            std::optional<EntryMirror> adopted_from;
            std::uint64_t adopt = 0;
            if (auto rec = recreate_lost_door(room_node_id_); rec.has_value())
            {
                adopt = rec->first;
                adopted_from = std::move(rec->second);
            }
            lost_doors_.clear();
            install_carried_door(room_node_id_, adopt, adopted_from);
        }
        return;                                        // already following it; the common case
    }

    if (room_node_id_ == 0)
    {
        room_node_id_ = *current;
        std::print("door_concept: [room] following `current` → room node {}\n", room_node_id_);
        decision_log_.record(rc::door::DoorDecisionKind::RoomSwitch, room_node_id_, {}, 0.0, 0.0, 0.0, 0.0, "follow current");
        enter_room_memory(room_node_id_, true);
        return;
    }

    // We are anchored to one room and told we are in another. LET GO.
    release_room(room_node_id_, *current);
}

void SpecificWorker::step_entry_mirrors()
{
    (void)current_room_name();   // keep the room-name cache warm: the room may be evicted before release_room
    if (not G or not fitter_ or not scene_graph_ or not inner_eigen_ or not door_names_ready())
        return;

    // 1. Retire mirrors whose proto-room, source instance or own node is gone. A proto-room that was
    //    PROMOTED (edge removed) also ends its mirror: promotion is when the door becomes a real instance there.
    for (auto it = entry_mirrors_.begin(); it != entry_mirrors_.end();)
    {
        const auto& [room_id, mir] = *it;
        // Keep the mirror alive as long as its target room exists (do not retire on `proto` edge removal,
        // which can precede ltsm moving `current`, or when the source node dies with the archived old room).
        const bool room_ok   = G->has_node(room_id);
        const bool source_ok = fitter_->instances().contains(mir.source_id) and G->has_node(mir.source_id);
        const bool mirror_ok = G->has_node(mir.node_id);
        const bool source_node_gone = not G->has_node(mir.source_id);
        if (room_ok and mirror_ok and (source_ok or source_node_gone))
        {
            ++it;
            continue;
        }
        if (mirror_ok)
            G->delete_node(mir.node_id);
        std::print("door_concept: [proto] entry mirror {} retired (proto-room {} {}, source {} {}, node {})\n",
                   mir.node_id, room_id, room_ok ? "ok" : "gone/promoted",
                   mir.source_id, source_ok ? "ok" : "gone", mirror_ok ? "deleted" : "already gone");
        it = entry_mirrors_.erase(it);
    }

    // 2. Birth: one mirror per proto-room, of the face room_concept says it was entered through (link 2), with link 3.
    for (const auto& room : G->get_nodes_by_type("room"))
    {
        if (entry_mirrors_.contains(room.id()))
            continue;
        // EVERY room entered by a crossing fact gets the mirror, new or remembered (spec Rev 3: the face exists on link 2). A
        // remembered room's restore then skips its remembered face of this hole by place (plan_restore PlaceLive: within
        // ReacquireRadius + the width), so the hole keeps ONE face — made before `current` moves, so ltsm's archive (which
        // waits for link 3) and this agent's follow never wait on each other.
        // The room this agent is IN needs no mirror: its doors are its own instances (release_room adopted the
        // entry mirror). Without this the adopted door — whose aperture holds the proto origin by construction —
        // would be mirrored into its own room. A proto stays proto until room_concept promotes its LAYOUT.
        if (room.id() == room_node_id_)
            continue;

        // Create the mirror for the exact face named by link 2 (`exit` OLD_FACE -> this room, exit_fact.h).
        const auto old_face = rc::exit_fact::entered_through(*G, room.id());
        if (not old_face.has_value() or not fitter_->instances().contains(*old_face))
            continue;
        const auto best = G->get_node(*old_face);
        if (not best.has_value())
            continue;
        // proto <- door, through the robot (both rooms hang from it): the old face carried into the new room's frame by the
        // pose chain room_concept kept continuous through the doorway (Lucas Bonilla's TFM: the exit door's pose carried by
        // odometry). ts==0 on the main-thread instance.
        const auto T_opt = inner_eigen_->get_transformation_matrix(room.name(), best->name(), 0);
        if (not T_opt.has_value() or not T_opt->matrix().allFinite())
            continue;   // the new room's RT is not written yet: next cycle
        const Mat::RTMat best_T = T_opt.value();
        const Eigen::Matrix3d R = best_T.rotation();
        // R = Rx(a)Ry(b)Rz(c) — cortex's rt_rotation_euler_xyz. Closed form, NOT Eigen::eulerAngles (see
        // room_concept/src/mount_calibrator.cpp for the decomposition it silently picks otherwise).
        const Eigen::Vector3f euler(static_cast<float>(std::atan2(-R(1, 2), R(2, 2))),
                                    static_cast<float>(std::asin(std::clamp(R(0, 2), -1.0, 1.0))),
                                    static_cast<float>(std::atan2(-R(0, 1), R(0, 0))));
        const Eigen::Vector3f t = best_T.translation().cast<float>();
        // Request memory's name for this room's face of the crossed passage (door_face_names.h); if a live
        // node still wears that name, start with a fresh name and rename in place once the holder is gone.
        const auto from_room = [&]() -> std::string
        {
            if (const auto r = rc::exit_fact::room_of(*G, best->id()); r != 0)
                if (const auto rn = G->get_node_info(r); rn.has_value()) return rn->name();
            return current_room_name();
        }();
        const auto topo = read_topology();
        const auto plan = rc::door::facename::mirror_name_plan(topo.has_value() ? &*topo : nullptr, room.name(), from_room,
                                                               best->name(), live_door_names());
        const auto counter_before = next_door_index_;
        const auto id = scene_graph_->create_entry_mirror(room, best.value(), t, euler, next_door_index_, plan.preferred);
        persist_door_counter(counter_before);
        if (id != 0)
            note_face_name(id, plan, room.name());
        if (id != 0)
        {
            EntryMirror em{id, best->id()};
            em.name = best->name();   // the source's name (information only: the mirror keeps its own)
            const auto room_now = G->get_node_info(room_node_id_);
            const auto src_it = fitter_->instances().find(best->id());
            if (room_now.has_value() and src_it != fitter_->instances().end() and src_it->second.ai2_initialized)
                if (const auto Ts = inner_eigen_->get_transformation_matrix(room_now->name(), best->name(), 0); Ts.has_value())
                {
                    // room <- door, as a 2-D rigid map; its inverse takes the source's room-frame leaf into the door frame.
                    const Eigen::Matrix2f R = Ts->rotation().topLeftCorner<2, 2>().cast<float>();
                    const Eigen::Vector2f o = Ts->translation().head<2>().cast<float>();
                    const auto& si = src_it->second;
                    em.has_leaf    = true;
                    em.hinge_local = R.transpose() * (si.leaf_pose.hinge_xy - o);
                    em.open_local  = R.transpose() * (si.leaf.swing * si.aperture.across_u());
                    em.swing_into_source = si.leaf.swing >= 0.f ? 1.f : -1.f;
                    em.phi_est     = si.phi_est;
                    em.phi_sigma   = si.phi_sigma;
                    em.hinge_llr   = si.hinge_llr;
                    em.swing_llr   = si.swing_llr;
                    em.phi_curve   = si.phi_curve;
                    em.matched_frames = si.matched_frames;
                }
            if (src_it != fitter_->instances().end())
            {
                em.existence_L = src_it->second.belief.L_evidence();   // evidence the face carries (no prior)
                em.existence_physical = float(src_it->second.belief.Sp());
            }
            entry_mirrors_[room.id()] = std::move(em);
            // Link 3: `exit` NEW_FACE -> OLD_FACE — the mirror is the far side of the face crossed. ltsm pairs the passage
            // from it and archives the room left only once it exists.
            if (rc::exit_fact::write_twin(*G, id, best->id()))
                std::print("door_concept: [exit] link 3: {} is the twin of {} (entered '{}')\n", id, best->name(), room.name());
            else
                std::print("door_concept: [exit] could not write link 3 ({} -> {})\n", id, best->name());
            // Drop any tracker instance created synchronously at insert before link 3 marked this node a mirror,
            // so the tracker does not merge the mirror into its source. release_room adopts it on switch.
            if (fitter_->instances().contains(id))
                fitter_->forget_node(id);
        }
    }

    // 3. Refresh the interaction channel and source existence evidence while the source still lives.
    //    Re-read the mirror node before update_node (whole-node replace).
    for (auto& [room_id, mir] : entry_mirrors_)
        if (const auto si = fitter_->instances().find(mir.source_id); si != fitter_->instances().end())
            { mir.existence_L = si->second.belief.L_evidence(); mir.existence_physical = float(si->second.belief.Sp()); }
    for (const auto& [room_id, mir] : entry_mirrors_)
    {
        const auto src = G->get_node(mir.source_id);
        auto dst = G->get_node(mir.node_id);
        if (not src.has_value() or not dst.has_value())
            continue;
        bool changed = false;
        if (const auto v = G->get_attrib_by_name<door_open_prob_att>(src.value()); v.has_value()
            and G->get_attrib_by_name<door_open_prob_att>(dst.value()) != v)
        {
            G->add_or_modify_attrib_local<door_open_prob_att>(dst.value(), v.value());
            changed = true;
        }
        if (const auto v = G->get_attrib_by_name<door_phi_rad_att>(src.value()); v.has_value()
            and G->get_attrib_by_name<door_phi_rad_att>(dst.value()) != v)
        {
            G->add_or_modify_attrib_local<door_phi_rad_att>(dst.value(), v.value());
            changed = true;
        }
        if (changed)
            G->update_node(dst.value());
    }
}

std::optional<rc::topo::Topology> SpecificWorker::read_topology() const
{
    if (not G) return std::nullopt;
    const auto t = G->get_node("ltsm_topology");
    if (not t.has_value()) return std::nullopt;
    const auto j = G->get_attrib_by_name<ltsm_topology_att>(t.value());
    if (not j.has_value()) return std::nullopt;
    auto dec = rc::topo::decode_topology(j.value());
    if (not dec.has_value()) return std::nullopt;
    return std::move(*dec);
}

std::vector<std::string> SpecificWorker::live_door_names() const
{
    std::vector<std::string> out;
    if (not G) return out;
    for (const auto& n : G->get_nodes_info_by_type("object"))
        if (n.name().starts_with("door_"))
            out.push_back(n.name());
    return out;
}

void SpecificWorker::note_face_name(std::uint64_t id, const rc::door::facename::NamePlan& plan, const std::string& room)
{
    if (not plan.rename_to.has_value() or not G) return;
    const auto n = G->get_node(id);
    if (not n.has_value() or n->name() == *plan.rename_to) return;
    pending_face_names_[id] = PendingFaceName{*plan.rename_to, room};
    std::print("door_concept: [names] '{}' in '{}' is the face memory names '{}', a name a live node still wears: it takes it when "
               "that node is gone\n", n->name(), room, *plan.rename_to);
}

void SpecificWorker::step_face_names()
{
    if (pending_face_names_.empty() or not G) return;
    const auto live = live_door_names();
    const auto claims = claim_names();
    const auto targets = claims.executing;
    for (auto it = pending_face_names_.begin(); it != pending_face_names_.end();)
    {
        const auto n = G->get_node(it->first);
        if (not n.has_value()) { it = pending_face_names_.erase(it); continue; }   // the face itself is gone: nothing to name
        if (n->name() == it->second.name) { it = pending_face_names_.erase(it); continue; }
        // The ownership contract decides when: the name is free (its holder was reaped with its archived room, or deleted), no claim
        // executes on this door (REAP_HOLD's rule: a consumer holds an affordance named after it), and no passage anchor names it.
        const bool held = std::ranges::contains(live, it->second.name);
        // a claim without an `executing` edge (the controller's pragmatic claims) is a claim too: the instance's own affordances say so
        std::array<bool, 5> own{};
        if (fitter_)
            if (const auto f = fitter_->instances().find(it->first); f != fitter_->instances().end())
            {
                const auto& i = f->second;
                own = {i.affordance.state() == rc::ObjectAffordance::State::executing, i.aff_approach.claimed(), i.aff_open.claimed(), i.aff_cross.claimed(), i.aff_close.claimed()};
            }
        const bool claimed = rc::door::door_is_claimed(n->name(), targets, own) or rc::door::door_is_claimed(n->name(), claims.view());
        const bool anchored = passage_anchor_.has_value() and (passage_anchor_->door_id == it->first or passage_anchor_->door_name == n->name());
        if (held or claimed or anchored) { ++it; continue; }
        const std::string old = n->name();
        if (rename_door(it->first, it->second.name))
            std::print("door_concept: [names] '{}' in '{}' RENAMED '{}' — memory's name for this face, free now\n", old, it->second.room,
                       it->second.name);
        else
            std::print("door_concept: [names] could not rename '{}' to '{}' (cortex refused the update)\n", old, it->second.name);
        it = pending_face_names_.erase(it);
    }
}

bool SpecificWorker::rename_door(std::uint64_t id, const std::string& name)
{
    auto n = G->get_node(id);
    if (not n.has_value()) return false;
    const std::string old = n->name();
    n->name(name);
    if (not G->update_node(n.value())) return false;
    // Everything this agent keeps by NAME follows the node. The affordances are named after the door (aff_<door>_<kind>): they are
    // withdrawn (no claim executes on them, checked by the caller) and re-offered under the new name by the next cycle.
    if (fitter_)
        if (auto f = fitter_->instances().find(id); f != fitter_->instances().end())
        {
            auto& inst = f->second;
            inst.affordance.remove();
            inst.aff_approach.remove();
            inst.aff_open.remove();
            inst.aff_cross.remove();
            inst.aff_close.remove();
            inst.pragmatic_inited = false;
            inst.node_name = name;
            inst.affordance.init(G, id, name, "door");
        }
    if (auto m = door_memo_.find(id); m != door_memo_.end()) m->second.name = name;
    for (auto& r : identities_)
        if (r.name == old and std::ranges::none_of(identities_, [&](const DoorIdentity& o) { return o.room == r.room and o.name == name; }))
            if (const auto rn = rc::exit_fact::room_of(*G, id); rn != 0)
                if (const auto room = G->get_node_info(rn); room.has_value() and room->name() == r.room)
                    r.name = name;
    return true;
}

// Link 5: delete this agent's door nodes under rooms archived by ltsm (`exit` OLD_ROOM -> NEW_ROOM,
// link 4, exit_fact.h). del_node_slot handles held-door bookkeeping (lost_doors_ -> late carry);
// links 1 and 2 die with OLD_FACE, and room_concept deletes the room once no foreign nodes remain.
void SpecificWorker::reap_archived_rooms()
{
    const auto archived = rc::exit_fact::archived_rooms(*G);
    if (archived.empty()) return;
    std::vector<std::uint64_t> gone;
    for (const auto& n : G->get_nodes_by_type("object"))
        if (rc::exit_fact::is_door(*G, n.id()) and not rc::interaction::is_anchor(*G, n))
            if (const auto r = rc::exit_fact::room_of(*G, n.id()); r != 0 and std::ranges::contains(archived, r))
                gone.push_back(n.id());
    const auto claims = claim_names();
    for (const auto id : gone)
    {
        // REAP_HOLD (RoomTransitionExit.tla): a door a claim is executing on is reaped only after the claim ends. This runs
        // every cycle, so a skipped door is simply tried again. THE ONE CLAIM RULE: an edgeless claim counts (claim_hold.h).
        if (const auto dn = G->get_node_info(id); dn.has_value() and rc::door::door_is_claimed(dn->name(), claims.view()))
        {
            hold_for_claim(id, /*delete_door=*/false, "its room was archived");
            continue;
        }
        if (G->delete_node(id))
            std::print("door_concept: [room] door {} deleted — its room was archived by ltsm (link 4)\n", id);
    }
}

void SpecificWorker::release_room(std::uint64_t old_room, std::uint64_t new_room)
{
    if (carried_crossing_ and carried_crossing_->room_id == old_room)
        confirm_carried_crossing();                // the robot left the room this crossing led into: by a crossing of its own, a withdrawal is a rename, not a release
    // `current` may move in the same cycle room_concept wrote link 2: make the entry face now, while room_node_id_ still
    // names the room left (step_entry_mirrors skips the followed room), so it is adopted below rather than guessed.
    step_entry_mirrors();
    decision_log_.record(rc::door::DoorDecisionKind::RoomSwitch, new_room, {}, double(old_room),
                       fitter_ ? double(fitter_->instances().size()) : 0.0);
    std::print("door_concept: [room] LET GO — `current` moved {} → {}. Releasing {} door(s) that belong "
               "to the room we have left; the new room's doors will be re-earned from scratch.\n",
               old_room, new_room, fitter_ ? fitter_->instances().size() : 0u);

    // If a crossing is active, keep the robot-frame passage anchor alive through the room switch
    // (crossing_through) and relink it to the carried door below so the controller finishes clearing the doorway.
    if (passage_anchor_.has_value() and passage_anchor_->cross_was_claimed)
    {
        passage_anchor_->crossing_through = true;
        std::print("door_concept: [anchor] {}@robot KEPT through the room switch — the cross goes on until the robot is through\n",
                   passage_anchor_->door_name);
    }
    const bool old_room_lives = G->has_node(old_room);
    // Adopt the entry mirror (and its leaf/existence snapshot captured in EntryMirror before the old room's
    // source node is deleted) as the new room's door instance so re-detections associate instead of duplicating.
    std::uint64_t adopt_mirror = 0;
    std::optional<EntryMirror> adopted_from;
    if (const auto it = entry_mirrors_.find(new_room); it != entry_mirrors_.end())
    {
        adopt_mirror = it->second.node_id;
        adopted_from = it->second;
        entry_mirrors_.erase(it);
    }
    // If no mirror existed (e.g. re-entered room with no proto), recreate the crossed door from lost_doors_.
    if (adopt_mirror == 0)
        if (auto rec = recreate_lost_door(new_room); rec.has_value())
        {
            adopt_mirror = rec->first;
            adopted_from = std::move(rec->second);
        }
    lost_doors_.clear();
    // If the old room is still live and no mirror was adopted yet, defer the carry to step_room_following
    // until the held crossed door is deleted with the old room.
    carry_pending_room_ = (adopt_mirror == 0 and old_room_lives) ? new_room : 0;
    decision_log_.record(rc::door::DoorDecisionKind::CarryPending, new_room, {}, double(carry_pending_room_ != 0),
                       old_room_lives ? 1.0 : 0.0, double(adopt_mirror));
    // Snapshot each held door's pose in new_room now while both rooms are live.
    if (carry_pending_room_ != 0 and inner_eigen_ and fitter_)
        if (const auto room_n = G->get_node_info(new_room); room_n.has_value())
            for (const auto& [id, inst] : fitter_->instances())
                if (const auto m = door_memo_.find(id); m != door_memo_.end())
                    if (const auto Tx = inner_eigen_->get_transformation_matrix(room_n->name(), m->second.name, 0);
                        Tx.has_value() and Tx->matrix().allFinite())
                        m->second.T_in_room[new_room] = Eigen::Affine3d(Tx->matrix());
    remember_live_identities();   // the room we are leaving, under ITS name: room_node_id_ has not moved yet
    const std::string left_room_name = current_room_name();   // cached: the left room may already be deleted
    entered_from_name_ = left_room_name;       // the carried door's source room, if a door is carried below
    if (fitter_)
    {
        std::vector<std::uint64_t> leaving;
        leaving.reserve(fitter_->instances().size());
        for (const auto& [id, inst] : fitter_->instances())
        {
            // Skip adopt_mirror: it already belongs to the new room (do not retire the node just recreated).
            if (id == adopt_mirror) continue;
            leaving.push_back(id);
            // Log as RELEASE (not REMOVE/DEATH) so phantom/death records are not polluted by room switches.
            log_tracker_event("RELEASE", id, inst.model.state().cx, inst.model.state().cy,
                              std::format("room {} -> {}", old_room, new_room), inst.node_name);
        }
        for (const auto id : leaving)
        {
            if (not old_room_lives) { retire_instance(id); continue; }   // (a claimed door is held there: hold_for_claim)
            // Keep any claimed door's cross affordance alive until the claim ends (step_claim_holds);
            // otherwise drop this agent's instance/affordances and leave the door node HELD under the live old room.
            if (hold_for_claim(id, /*delete_door=*/false, "release room")) continue;
            if (auto it = fitter_->instances().find(id); it != fitter_->instances().end())
            {
                log_instance_teardown(it->second, "release room");
                it->second.affordance.remove();
                it->second.aff_approach.remove();
                it->second.aff_open.remove();
                it->second.aff_cross.remove();
                it->second.aff_close.remove();
            }
            fitter_->forget_node(id);
            held_doors_.insert(id);
        }
        if (old_room_lives)
            std::print("door_concept: [room] the room left behind is still live — {} door node(s) HELD there, not "
                       "deleted\n", leaving.size());
    }

    // Identity rows are room-keyed; the left room's doors were saved above before room_node_id_ changes.

    room_node_id_ = new_room;
    // ★DROP THE OLD POLYGON BEFORE PICKING UP THE NEW ONE. The containment prior is the path that can
    // remove a door without any sensor evidence, so a single cycle evaluated against the walls of the
    // room we have just left is a cycle in which every door in the new room is "outside the room".
    // Emptying it first makes has_room_polygon() false, which disables the prior rather than running it
    // on the wrong walls — the fail-safe direction.
    fitter_->set_room_geometry(Eigen::Vector2f::Zero(), {});
    refresh_room_geometry();         // and pick the new one up in the same cycle
    install_carried_door(new_room, adopt_mirror, adopted_from);
    // AFTER the carry: the crossed door is live by now (or still HELD under its name for the late carry), so the
    // restore below cannot duplicate it.
    enter_room_memory(new_room, false, left_room_name);
    step_pending_restore();          // now, if the recalled outline is already loaded; else on a later cycle
}

bool SpecificWorker::recall_node_live(const std::string& room_name) const
{
    const auto n = G->get_node("recall_" + room_name);
    return n.has_value() and G->get_attrib_by_name<object_subtype_att>(n.value()).value_or(std::string{}) == "room_recall";
}

void SpecificWorker::latch_recall_names()
{
    // ltsm_agent's room_recall.h: `recall_<room>` metaconcept, object_subtype "room_recall", RT child of a live door.
    for (const auto& n : G->get_nodes_by_type("metaconcept"))
        if (n.name().starts_with("recall_")
            and G->get_attrib_by_name<object_subtype_att>(n).value_or(std::string{}) == "room_recall")
            if (const auto room = n.name().substr(7); not room.empty())
            {
                const bool late = G->get_attrib_by_name<recall_late_att>(n).value_or(false);
                if (late)
                    recall_late_names_.insert(room);
                // WARM START: hung from the robot, not late — ltsm's start-up recall of the room the robot starts in
                if (const auto par = G->get_attrib_by_name<parent_att>(n); par.has_value())
                    if (const auto pn = G->get_node_info(par.value()); pn.has_value()
                        and rc::room_transition::is_startup_recall(rc::room_transition::kRecallSubtype, pn->type(), late)
                        and recall_startup_names_.insert(room).second)
                        std::print("door_concept: [restore] ltsm's START-UP recall announces '{}' — the room the robot starts in "
                                   "is a remembered one; its doors will be restored\n", room);
                if (not recall_names_seen_.insert(room).second) continue;
                std::print("door_concept: [restore] ltsm announces remembered '{}' behind a door — its doors will be "
                           "restored if the robot enters it\n", room);
            }
}

void SpecificWorker::step_adoption()
{
    const auto room = G->get_node(room_node_id_);
    if (not room.has_value())
        return;
    const std::string name = room->name();
    // The robot's newest block in this room's frame, read EVERY cycle: the blocks read under P's name are what T(K<-P)
    // is paired from when the adoption lands (rc::door::AdoptionFramePairing).
    const auto fix = robot_fix_in_room(room_node_id_);
    adoption_pairing_.observe(room_node_id_, name, fix);
    room_names_.observe(room_node_id_, name);
    if (name != followed_name_.second and followed_name_.first == room_node_id_)
        std::print("door_concept: [restore] room node {} renamed '{}' -> '{}' (same room, nothing released)\n",
                   room_node_id_, followed_name_.second, name);
    followed_name_ = {room_node_id_, name};
    step_adoption_crosscheck(name, fix);
    if (adoption_handled_.contains({room_node_id_, name}))
        return;                                  // already acted on: stop scanning the graph
    std::vector<rc::door::ProposalView> props;
    for (const auto& n : G->get_nodes_by_type("metaconcept"))
        if (n.name().starts_with("proposal_")
            and G->get_attrib_by_name<object_subtype_att>(n).value_or(std::string{}) == "room_proposal")
            props.push_back({n.name(), G->get_attrib_by_name<parent_att>(n).value_or(0),
                             G->get_attrib_by_name<state_att>(n).value_or(std::string{})});
    const auto others = room_names_.others(room_node_id_, name);
    const auto plan = rc::door::plan_adoption(props, room_node_id_, name, others, false);
    if (not plan.restore)
        return;
    // Read the accepted T(P<-K) directly from the proposal node (written in the same update_node as "accepted");
    // the robot-paired T(K<-P) is logged only as a cross-check once K's first robot block arrives.
    std::optional<rc::door::Rigid2> K_from_P;
    if (plan.reseat)
    {
        K_from_P = rc::door::accepted_K_from_P("accepted", proposal_P_from_K(room_node_id_, props));
        if (K_from_P.has_value())
        {
            std::print("door_concept: [restore] accepted T(K<-P) = ({:.2f},{:.2f},{:.3f}) from the proposal node (room_concept's fit)\n",
                       K_from_P->tx, K_from_P->ty, K_from_P->yaw);
            if (adoption_pairing_.has_previous())
                adoption_crosscheck_ = AdoptionCrossCheck{room_node_id_, name, *K_from_P};
            else
                std::print("door_concept: [restore] no robot pose was read under the provisional name: no robot cross-check\n");
        }
        else
            std::print("door_concept: [restore] the accepted proposal carries no T(P<-K) on its node (malformed): doors keep their frame\n");
    }
    if (not adoption_crosscheck_.has_value())
        adoption_pairing_.rebase(name);
    adoption_handled_.insert({room_node_id_, name});
    recall_names_seen_.insert(name);          // the accepted proposal IS the announcement
    recall_late_names_.insert(name);          // and the provisional name is dead: drop its rows
    std::print("door_concept: [restore] ltsm proposal ACCEPTED for room node {} — '{}' is the remembered '{}'; restoring its "
               "doors and merging the live ones by place\n", room_node_id_, others.empty() ? name : others.front(), name);
    if (K_from_P.has_value())
        reseat_doors_after_adoption(room_node_id_, *K_from_P);   // BEFORE the restore: the merge by place reads re-seated positions
    if (carried_crossing_ and carried_crossing_->room_id == room_node_id_ and rc::door::crossing_withdrawn(name, carried_crossing_->source_room))
        withdraw_carried_crossing();                              // BEFORE the restore: the crossed door must not come back from its row
    for (const auto& old : others)               // the provisional names are dead: their rows are deleted, not stripped
    {
        for (const auto& nm : rc::door::drop_room(identities_, old))
            decision_log_.record(rc::door::DoorDecisionKind::IdentityDrop, 0, nm, 0, 0, 0, 0, old);
        save_identities();
    }
    enter_room_memory(room_node_id_, false, {});
}

// A crossing whose proof is open stands once its room does: the entered room is established (not proto) and is not being adopted back as the room left
// (the rename comes before the proto edge goes and before "accepted": without the name test a withdrawal in flight would latch the proof a cycle early).
void SpecificWorker::step_crossing_proof()
{
    if (not carried_crossing_ or carried_crossing_->room_id != room_node_id_) return;
    if (rc::room::is_proto(*G, room_node_id_)) return;
    const auto room = G->get_node_info(room_node_id_);
    if (not room.has_value() or rc::door::crossing_withdrawn(room->name(), carried_crossing_->source_room)) return;
    confirm_carried_crossing();
}

void SpecificWorker::confirm_carried_crossing()
{
    const auto c = *std::exchange(carried_crossing_, std::nullopt);
    if (const auto it = fitter_->instances().find(c.door_id); it != fitter_->instances().end())
        it->second.belief.confirm_crossing();
    // the proof also belongs to the face of the room left (the row of the door the robot actually came through)
    const auto row = std::ranges::find_if(identities_, [&](const DoorIdentity& i) { return i.room == c.source_room and i.name == c.source_name; });
    if (row != identities_.end()) { row->crossed = true; save_identities(); }
    if (core_)
        if (auto* p = core_->places().find(c.source_room, c.source_name); p != nullptr)
        {
            p->crossed = true;
            // A crossing refutes prior removals of this hole so neither restore nor phantom memory keeps them.
            // Under exist_one_model, lift removals covered by the crossed door's covariance rather than a fixed radius.
            const int lifted = cfg_.exist_one_model
                ? core_->places().lift_refutations_covered(c.source_room, p->xy, p->cov)
                : core_->places().lift_refutations(c.source_room, p->xy, rc::door::restore_same_hole_m(identity_radius_m(), p->width));
            if (lifted > 0)
                std::print("door_concept: [crossing] {} ('{}') crossed: {} earlier removal(s) of this place lifted\n", c.source_name, c.source_room, lifted);
        }
    std::print("door_concept: [crossing] the crossing of {} ('{}') stood: the proof is final\n", c.source_name, c.source_room);
}

void SpecificWorker::withdraw_carried_crossing()
{
    const auto c = *std::exchange(carried_crossing_, std::nullopt);
    const auto now = static_cast<std::int64_t>(rc::provenance::now_ms());
    std::print("door_concept: [crossing] WITHDRAWN: the crossing of {} ('{}') did not happen: the door is refuted and removed\n", c.source_name, c.source_room);
    if (const auto it = fitter_->instances().find(c.door_id); it != fitter_->instances().end())
    {
        it->second.belief.refute_crossing();
        const auto& b = it->second.belief;
        // the place the robot came through, in the room it never left: "no door here", and a look-alike cannot rebuild it (a candidate here starts from this row)
        if (const auto row = std::ranges::find_if(identities_, [&](const DoorIdentity& i) { return i.room == c.source_room and i.name == c.source_name; });
            row != identities_.end())
        {
            row->exist_logodds = b.L_evidence();
            row->exist_physical = float(b.Sp());
            row->crossed.reset();
            row->removed_ms = now;
            save_identities();
        }
        if (core_)
        {
            const auto& ms = it->second.model.state();
            rc::door::core::PlaceRow pr;
            pr.room = c.source_room; pr.name = c.source_name;
            pr.xy = Eigen::Vector2f(ms.ap_cx, ms.ap_cy);
            pr.cov = Eigen::Matrix2f::Identity() * cfg_.tracker_detection_noise_m * cfg_.tracker_detection_noise_m;
            pr.yaw = ms.ap_yaw; pr.width = ms.w; pr.height = ms.h; pr.depth = ms.thickness;
            pr.L_evidence = b.L_evidence();
            pr.physical = float(b.Sp());
            pr.crossed = false;
            pr.last_seen_wall_ms = now;
            pr.removed_wall_ms = now;
            core_->places().upsert(std::move(pr));
        }
    }
    decision_log_.record(rc::door::DoorDecisionKind::IdentityForget, 0, c.source_name, 0, 0, 0, 2.0, c.source_room);   // c=2: a withdrawn crossing
    retire_instance(c.door_id);                                  // the affordances, then the door node
}

// Log the robot-paired T(K<-P) against the proposal node's accepted T(K<-P) once K's first robot block arrives;
// nothing is moved. Dropped if the room changes before that block arrives.
void SpecificWorker::step_adoption_crosscheck(const std::string& name, const std::optional<rc::door::RobotFix>& fix)
{
    if (not adoption_crosscheck_.has_value()) return;
    const auto& cc = *adoption_crosscheck_;
    if (cc.room != room_node_id_ or cc.name != name)
    {
        adoption_crosscheck_.reset();
        adoption_pairing_.rebase(name);
        return;
    }
    const auto robot = adoption_pairing_.K_from_P(fix);
    if (not robot.has_value()) return;   // K's first robot block not read yet: the doors are already re-seated, nothing waits
    const auto d = rc::door::frame_discrepancy(cc.accepted, *robot);
    std::print("door_concept: [restore] cross-check: accepted T(K<-P) = ({:.2f},{:.2f},{:.3f}) USED; from the robot = "
               "({:.2f},{:.2f},{:.3f}) — {:.2f} m / {:.1f} deg apart at P's origin\n",
               cc.accepted.tx, cc.accepted.ty, cc.accepted.yaw, robot->tx, robot->ty, robot->yaw, d.d_xy, d.d_yaw_deg);
    adoption_crosscheck_.reset();
    adoption_pairing_.rebase(name);
}

// Read the accepted T(P<-K) from the proposal node's attributes (same update_node as state="accepted").
// Never fall back to the RT edge P -> proposal (separate unordered DDS topic).
std::optional<rc::door::Rigid2> SpecificWorker::proposal_P_from_K(std::uint64_t room_id, const std::vector<rc::door::ProposalView>& props) const
{
    std::optional<rc::door::Rigid2> P_from_K;
    for (const auto& pv : props)
    {
        if (pv.parent != room_id or pv.state != "accepted") continue;
        const auto pn = G->get_node(pv.name);
        if (not pn.has_value()) continue;
        const auto tr  = G->get_attrib_by_name<rt_translation_att>(pn.value());
        const auto rot = G->get_attrib_by_name<rt_rotation_euler_xyz_att>(pn.value());
        if (const auto T = rc::door::node_P_from_K(tr.has_value() ? &tr->get() : nullptr, rot.has_value() ? &rot->get() : nullptr);
            T.has_value())
            P_from_K = T;
        else
            std::print("door_concept: [restore] MALFORMED accepted proposal '{}': no accepted T(P<-K) on the node "
                       "(rt_translation/rt_rotation_euler_xyz) — nothing re-seated, the edge is never a fallback\n", pv.name);
    }
    return P_from_K;
}

// The robot's newest RT block between it and the room, as the robot's pose in the room's frame. This fleet's room_concept
// anchors the edge robot -> room (the room in the robot frame: inverted here); room -> robot is read as it is. The newest
// block is found by scanning the stamps (the ring is overwritten in place, rc::rt::newest_twist). No stamps ⇒ nullopt.
std::optional<rc::door::RobotFix> SpecificWorker::robot_fix_in_room(std::uint64_t room_id) const
{
    if (not G or not rt_api_) return std::nullopt;
    const std::string robot = robot_node_name();
    const auto robot_n = robot.empty() ? std::nullopt : G->get_node_info(robot);
    if (not robot_n.has_value()) return std::nullopt;
    const auto read = [&](std::uint64_t from, std::uint64_t to, bool invert) -> std::optional<rc::door::RobotFix>
    {
        const auto e = G->get_edge(from, to, "RT");
        if (not e.has_value()) return std::nullopt;
        const auto stamps = G->get_attrib_by_name<rt_timestamps_att>(e.value());
        if (not stamps.has_value()) return std::nullopt;
        std::uint64_t newest = 0;
        for (const auto st : stamps->get()) newest = std::max(newest, st);
        if (newest == 0) return std::nullopt;
        const auto T = rt_api_->get_edge_RT_as_rtmat(e.value(), newest);
        if (not T.has_value() or not T->matrix().allFinite()) return std::nullopt;
        const rc::door::Rigid2 p{static_cast<float>(T->translation().x()), static_cast<float>(T->translation().y()),
                                 static_cast<float>(std::atan2(T->linear()(1, 0), T->linear()(0, 0)))};
        return rc::door::RobotFix{invert ? rc::door::rigid_inverse(p) : p, newest};
    };
    if (auto f = read(room_id, robot_n->id(), false); f.has_value()) return f;
    return read(robot_n->id(), room_id, true);
}

// room_concept re-expressed ITS OWN children and switched the published frame to K; the doors hung from the room (or from a
// wall that moved with it) still hold P-frame numbers under K's name. Move each such door's belief by T(K<-P) and re-publish.
// Called once per adoption (adoption_handled_), on beliefs this agent holds in P's frame: nothing here reads a door's
// graph edge, so an edge already expressed in K by someone else is never moved a second time.
void SpecificWorker::reseat_doors_after_adoption(std::uint64_t room_id, const rc::door::Rigid2& K_from_P)
{
    if (not fitter_ or not scene_graph_)
        return;
    int n = 0;
    for (auto& [id, inst] : fitter_->instances())
    {
        const auto dn = G->get_node_info(id);
        if (not dn.has_value()) continue;
        const auto parent_of = [&](std::uint64_t x) -> std::uint64_t
        {
            const auto xn = G->get_node(x);
            return xn.has_value() ? G->get_attrib_by_name<parent_att>(xn.value()).value_or(0) : 0;
        };
        if (not rc::door::descends_from(id, room_id, parent_of)) continue;   // door -> wall -> floor -> room, or door -> room
        auto s = inst.model.state();
        const auto leaf = rc::door::rigid_apply(K_from_P, rc::door::PublishedPose{s.cx, s.cy, s.yaw});
        const auto ap   = rc::door::rigid_apply(K_from_P, rc::door::PublishedPose{s.ap_cx, s.ap_cy, s.ap_yaw});
        s.cx = leaf.cx; s.cy = leaf.cy; s.yaw = leaf.yaw;
        s.ap_cx = ap.cx; s.ap_cy = ap.cy; s.ap_yaw = ap.yaw;
        inst.model.set_state(s);
        const auto& bp = inst.ai2_belief.params();
        for (auto& q : inst.proto_evidence_pts) q = rc::door::rigid_apply(K_from_P, q);   // kept for re-association at promotion
        if (inst.proto_evidence_cam.has_value()) inst.proto_evidence_cam = rc::door::rigid_apply(K_from_P, *inst.proto_evidence_cam);
        inst.ai2_belief.set_wall(rc::door::rigid_apply(K_from_P, bp.wall_O),
                                 Eigen::Rotation2Df(K_from_P.yaw) * bp.wall_u, bp.wall_len);
        // The belief's covariance is over [s, w, h, d] (along/across the wall): wall-relative, so a rigid frame change does not
        // rotate it. looks_ is re-derived each cycle from the identity table and the live instances; lost_doors_ belong to the
        // room left behind. Only the last-written cache is room-frame.
        const auto lw = rc::door::rigid_apply(K_from_P, rc::door::PublishedPose{inst.last_written_cx, inst.last_written_cy, inst.last_written_yaw});
        if (std::isfinite(inst.last_written_cx) and std::isfinite(inst.last_written_cy) and std::isfinite(inst.last_written_yaw))
        { inst.last_written_cx = lw.cx; inst.last_written_cy = lw.cy; inst.last_written_yaw = lw.yaw; }
        scene_graph_->write_rt_pose(room_id, inst);
        ++n;
    }
    std::print("door_concept: [restore] adoption re-seated {} door(s) hung from the room into K's frame\n", n);
}

// The door carried across a room switch becomes the new room's door: its instance rebuilt against the room we are in,
// the leaf it remembers from the crossing, and the passage anchor relinked to it. Called by release_room, and LATE by
// step_room_following when the crossed door was still live in the room left behind at the switch (carry_pending_room_).
void SpecificWorker::install_carried_door(std::uint64_t new_room, std::uint64_t adopt_mirror,
                                          const std::optional<EntryMirror>& adopted_from)
{
    decision_log_.record(rc::door::DoorDecisionKind::CarryInstall, adopt_mirror,
                       adopted_from.has_value() ? adopted_from->name : std::string{}, double(new_room),
                       adopted_from.has_value() and adopted_from->has_leaf ? 1.0 : 0.0);
    // Rebuild any instance created synchronously before room_node_id_ updated so it reads the new room's RT
    // and receives the carried leaf memory below.
    if (adopt_mirror != 0 and fitter_->instances().contains(adopt_mirror))
        fitter_->forget_node(adopt_mirror);
    if (adopt_mirror != 0)
        if (const auto n = G->get_node(adopt_mirror); n.has_value() and fitter_->ensure_instance(n.value(), room_node_id_))
        {
            std::print("door_concept: [room] the entry mirror {} is now this room's door (the crossed door, seen from "
                       "inside)\n", n->name());
            const auto room_n = G->get_node_info(new_room);
            if (adopted_from.has_value() and adopted_from->has_leaf and room_n.has_value())
                if (auto it = fitter_->instances().find(adopt_mirror); it != fitter_->instances().end())
                    if (const auto Tm = inner_eigen_->get_transformation_matrix(room_n->name(), n->name(), 0); Tm.has_value())
                    {
                        auto& dst = it->second;
                        const auto& em = *adopted_from;
                        const Eigen::Matrix2f R = Tm->rotation().topLeftCorner<2, 2>().cast<float>();
                        const Eigen::Vector2f o = Tm->translation().head<2>().cast<float>();
                        dst.leaf_side_hint = std::make_pair(Eigen::Vector2f(R * em.hinge_local + o),
                                                            Eigen::Vector2f(R * em.open_local));
                        // the swing, frame-free: the room entered is on the other side of the same opening
                        if (em.swing_into_source != 0.f) dst.leaf_swing_hint = -em.swing_into_source;
                        dst.phi_est   = em.phi_est;
                        dst.phi_sigma = em.phi_sigma;
                        dst.hinge_llr = em.hinge_llr;   // the hinge hint is the source's MAP jamb; this is how sure it was
                        dst.swing_llr = em.swing_llr;   // swing hint is the source's MAP side; this is its confidence
                        dst.phi_curve = em.phi_curve;
                        dst.phi_last_t = std::chrono::steady_clock::now();
                        // The robot's body just went through the aperture: an observation that it was passable, not
                        // merely our own request.
                        dst.phi_from_command = false;
                        // ★ AND IT IS A CONFIRMED DOOR, so it is FITTED. process_door_node skips an instance with no
                        //   fresh detection and fewer than 5 matched frames — from this side an open door gives neither.
                        dst.matched_frames = em.matched_frames;
                        std::print("door_concept: [room] {} remembers its leaf from the crossing: phi={:.0f} deg "
                                   "sigma={:.0f} deg, curve {} pts\n", n->name(), dst.phi_est * 57.2958f,
                                   dst.phi_sigma * 57.2958f, dst.phi_curve.size());
                    }
            // Seed the carried door's belief from the source face's L_evidence plus the crossing log-odds
            // ln(CrossPassablePrior / CrossLeak) with an empty per-room view ledger (do not read door_open_prob,
            // which is circular), and upsert into the new room's place table.
            if (adopted_from.has_value())
                if (auto it = fitter_->instances().find(adopt_mirror); it != fitter_->instances().end())
                {
                    auto& dst = it->second;
                    const float dLx = rc::door::crossing_logodds(cfg_.exist_cross_passable_prior, cfg_.exist_cross_leak);
                    rc::door::core::PlaceRow src;
                    if (adopted_from->existence_L.has_value()) { src.L_evidence = *adopted_from->existence_L; src.physical = adopted_from->existence_physical; }
                    dst.belief = rc::door::core::carried_belief(adopted_from->existence_L.has_value() ? &src : nullptr, dLx, {}, cfg_.exist_lookalike_prob);
                    // DR1: the carried evidence and the crossing are evidence of NOW: they date the row the mirror's memory is written as
                    dst.last_evidence_wall_ms = static_cast<std::int64_t>(rc::provenance::now_ms());
                    carried_crossing_ = CarriedCrossing{.door_id = adopt_mirror, .room_id = new_room, .source_name = adopted_from->name, .source_room = entered_from_name_};
                    if (core_ and room_n.has_value())
                    {
                        const auto& ms = dst.model.state();
                        rc::door::core::PlaceRow row;
                        row.room = room_n->name(); row.name = n->name();
                        row.xy = Eigen::Vector2f(ms.ap_cx, ms.ap_cy);
                        row.cov = Eigen::Matrix2f::Identity() * cfg_.tracker_detection_noise_m * cfg_.tracker_detection_noise_m;
                        row.yaw = ms.ap_yaw; row.width = ms.w; row.height = ms.h; row.depth = ms.thickness;
                        row.L_evidence = dst.belief.memory_evidence();   // DR1: the crossing is the latch, not part of the memory
                        row.physical = dst.belief.memory_physical();
                        row.crossed = dst.belief.crossed;
                        row.last_seen_wall_ms = static_cast<std::int64_t>(rc::provenance::now_ms());
                        core_->places().upsert(std::move(row));
                    }
                    std::print("door_concept: [room] {} is born in this room carrying the crossed face's evidence: carried {:.2f}{} + crossing {:.2f} "
                               "(prior {:.2f}, leak {:.2f}) -> L {:.2f}\n", n->name(), dst.belief.L_evidence() - dst.belief.crossing,
                               adopted_from->existence_L.has_value() ? "" : " (face never known)", dLx, cfg_.exist_cross_passable_prior,
                               cfg_.exist_cross_leak, dst.belief.L());
                }
        }
    // The robot-frame passage anchor survives room switches; relink it to the carried door when matched by source id or name.
    if (passage_anchor_.has_value() and adopt_mirror != 0 and adopted_from.has_value()
        and (adopted_from->source_id == passage_anchor_->door_id or adopted_from->name == passage_anchor_->door_name))
        relink_passage_anchor(adopt_mirror, "room switch: the crossed door, re-identified in the new room");
}

// ─── Doors carried across a room change ─────────────────────────────────────────────────────────────────────
void SpecificWorker::remember_door(const rc::DoorInstance& inst)
{
    if (not G or not inner_eigen_ or not inst.ai2_initialized or inst.is_bearing_hypothesis) return;
    const auto node = G->get_node(inst.node_id);
    const auto room = G->get_node(room_node_id_);
    const auto roots = G->get_nodes_by_type("root");
    if (not node.has_value() or not room.has_value() or roots.empty()) return;
    const auto Tr = inner_eigen_->get_transformation_matrix(room->name(), node->name(), 0);
    const auto Tw = inner_eigen_->get_transformation_matrix(roots.front().name(), node->name(), 0);
    if (not Tr.has_value() or not Tw.has_value()) return;
    EntryMirror em;
    const Eigen::Matrix2f R = Tr->rotation().topLeftCorner<2, 2>().cast<float>();
    const Eigen::Vector2f o = Tr->translation().head<2>().cast<float>();
    em.has_leaf       = true;
    em.hinge_local    = R.transpose() * (inst.leaf_pose.hinge_xy - o);
    em.open_local     = R.transpose() * (inst.leaf.swing * inst.aperture.across_u());
    em.swing_into_source = inst.leaf.swing >= 0.f ? 1.f : -1.f;
    em.phi_est        = inst.phi_est;
    em.phi_sigma      = inst.phi_sigma;
    em.hinge_llr      = inst.hinge_llr;
    em.swing_llr      = inst.swing_llr;
    em.phi_curve      = inst.phi_curve;
    em.matched_frames = inst.matched_frames;
    em.existence_L = inst.belief.L_evidence();
    em.existence_physical = float(inst.belief.Sp());
    em.T_root_door    = Eigen::Affine3d(Tw->matrix());
    em.width  = G->get_attrib_by_name<width_m_att>(node.value()).value_or(cfg_.door_prior_w_m);
    em.depth  = G->get_attrib_by_name<depth_m_att>(node.value()).value_or(cfg_.door_thickness_m);
    em.height = G->get_attrib_by_name<height_m_att>(node.value()).value_or(cfg_.door_prior_h_m);
    if (const auto v = G->get_attrib_by_name<door_open_prob_att>(node.value()); v.has_value()) em.open_prob = v.value();
    if (const auto v = G->get_attrib_by_name<door_phi_rad_att>(node.value()); v.has_value())   em.phi_rad = v.value();
    em.name = node->name();
    em.room = current_room_name();   // DN1: the face's room, the key (with its name) of memory's passage
    for (const auto& r : G->get_nodes_info_by_type("room"))
        if (r.id() != room_node_id_)
            if (const auto Tx = inner_eigen_->get_transformation_matrix(r.name(), node->name(), 0);
                Tx.has_value() and Tx->matrix().allFinite())
                em.T_in_room[r.id()] = Eigen::Affine3d(Tx->matrix());
    door_memo_[inst.node_id] = std::move(em);
}

std::optional<std::pair<std::uint64_t, SpecificWorker::EntryMirror>> SpecificWorker::recreate_lost_door(std::uint64_t new_room)
{
    if (lost_doors_.empty() or not inner_eigen_ or not scene_graph_ or not door_names_ready()) return std::nullopt;
    const auto room = G->get_node(new_room);
    const auto roots = G->get_nodes_by_type("root");
    if (not room.has_value() or roots.empty()) return std::nullopt;
    const auto Trb = inner_eigen_->get_transformation_matrix(roots.front().name(), "body", 0);
    const auto Tnr = inner_eigen_->get_transformation_matrix(room->name(), roots.front().name(), 0);
    if (not Trb.has_value() or not Tnr.has_value()) return std::nullopt;
    const Eigen::Vector2d robot = Trb->translation().head<2>();
    const auto best = std::ranges::min_element(lost_doors_, {}, [&](const EntryMirror& m)
                                               { return (m.T_root_door.translation().head<2>() - robot).norm(); });
    // Prefer the pose measured directly in this room while the door still lived; the root route is stale by however
    // far the robot drove between the crossing and the eviction.
    const auto direct = best->T_in_room.find(new_room);
    const Eigen::Affine3d T = direct != best->T_in_room.end() ? direct->second
                                                              : Eigen::Affine3d(Tnr->matrix()) * best->T_root_door;
    std::print("door_concept: [room] recreating '{}' from its pose {} \n", best->name,
               direct != best->T_in_room.end() ? "measured in this room before it was deleted" : "via root (fallback)");
    // Refuse non-finite or wildly out-of-range transforms (e.g. a newly born room without a valid RT link yet).
    if (not T.matrix().allFinite() or T.translation().head<2>().norm() > 1.0e3)
    {
        std::print("door_concept: [room] NOT recreating '{}' in '{}': the room<-root transform is not valid yet "
                   "(|t| = {:.3g} m)\n", best->name, room->name(), T.translation().head<2>().norm());
        return std::nullopt;
    }
    const Eigen::Matrix3d R = T.rotation();
    const Eigen::Vector3f euler(static_cast<float>(std::atan2(-R(1, 2), R(2, 2))),
                                static_cast<float>(std::asin(std::clamp(R(0, 2), -1.0, 1.0))),
                                static_cast<float>(std::atan2(-R(0, 1), R(0, 0))));
    // DN1: the face of this room asks for memory's name of it, as an entry mirror does; with no passage in memory it asks for the
    // crossed face's own name (that face is gone, so the hole keeps one name, as before DN1).
    const auto topo = read_topology();
    const auto plan = rc::door::facename::mirror_name_plan(topo.has_value() ? &*topo : nullptr, room->name(), best->room, best->name,
                                                           live_door_names());
    const auto counter_before = next_door_index_;
    const auto id = scene_graph_->create_door_copy(room.value(), best->width, best->depth, best->height, best->open_prob,
                                                   best->phi_rad, T.translation().cast<float>(), euler, next_door_index_,
                                                   std::format("'{}' (deleted with the room left behind)", best->name),
                                                   plan.preferred);
    persist_door_counter(counter_before);
    if (id == 0) return std::nullopt;
    note_face_name(id, plan, room->name());
    std::print("door_concept: [room] recreated the door just crossed ('{}', {:.2f} m from the robot) in '{}'\n",
               best->name, (best->T_root_door.translation().head<2>() - robot).norm(), room->name());
    return std::make_pair(id, *best);
}
