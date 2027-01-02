// door_concept memory and discovery looks: identities, phantoms, note restoration, and remembered/candidate/hypothesis looks.
#include "specificworker.h"
#include "specificworker_internal.h"
#include "phantom_bridge.h"
#include "door_note_reader.h"
#include "core/room_door_count.h"
#include "door_leaf_visibility.h"
#include "../../common/room_transition/startup_recall.h"
#include "../../common/ltsm_topology/topology_decode.h"
#include "../../common/room_resolve/room_resolve.h"
#include "../../common/room_transition/exit_fact.h"
#include "../../common/peripheral_channel/peripheral_channel.h"
#include "../../common/graph_provenance/creation_stamp.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <print>
#include <ranges>
#include <vector>
#include <dsr/api/dsr_api.h>

using namespace rc::door_worker_detail;

void SpecificWorker::save_identities()
{
    // Push the name counter and change hazard to this agent's DSR node for ltsm (step_door_memory).
    if (door_memory_adopted_) step_door_memory();
}

// DOOR MEMORY THROUGH LTSM (common/ltsm_topology/door_memory.h). Once: adopt ltsm's counter and hazard from ltsm_topology (merged with
// this agent's own: both only grow), before any door is named — a counter started below a name ltsm remembers would hand that name
// out again. Then: write them on this agent's node whenever they change; ltsm keeps the merge in memory and saves it with the memory.
void SpecificWorker::step_door_memory()
{
    if (not G or not core_) return;
    if (not door_memory_adopted_)
    {
        const auto t = G->get_node("ltsm_topology");
        const auto j = t.has_value() ? G->get_attrib_by_name<ltsm_topology_att>(t.value()) : std::nullopt;
        const auto topo = j.has_value() ? rc::topo::decode_topology(j.value())
                                        : std::unexpected(std::string(t.has_value() ? "ltsm_topology has no topology attribute" : "no ltsm_topology yet"));
        if (not topo.has_value())
        {
            // Log lookup by name vs by type when the wait reason changes and every 10 s (log cadence, not a model constant).
            std::string by_type = "none";
            for (const auto& n : G->get_nodes_info_by_type("metaconcept"))
                if (n.name() == "ltsm_topology") by_type = std::to_string(n.id());
            const auto reason = std::format("{}; by name {}, by type {}", topo.error(),
                                            t.has_value() ? std::to_string(t->id()) : std::string("none"), by_type);
            const auto now = std::chrono::steady_clock::now();
            if (reason != door_memory_wait_reason_ or now - door_memory_wait_logged_at_ > std::chrono::seconds(10))
            {
                std::print("door_concept: [names] waiting for ltsm's door memory (ltsm_topology) before naming any door ({})\n", reason);
                door_memory_wait_reason_ = reason;
                door_memory_wait_logged_at_ = now;
            }
            return;
        }
        const auto m = topo->door_memory.value_or(rc::doormem::DoorMemory{});   // an older ltsm / a fresh memory: nothing kept yet
        next_door_index_ = std::max(next_door_index_, m.next_index);
        const auto own = core_->places().hazard_state();
        const auto h = rc::doormem::merged({0, own.changes, own.sum_elapsed_s}, m);
        core_->places().set_hazard({h.changes, h.exposure_s});
        door_memory_adopted_ = true;
        std::print("door_concept: [names] ltsm's door memory adopted: next fresh name door_{}, change hazard {:.3g} changes over {:.1f} s{}\n",
                   next_door_index_, h.changes, h.exposure_s, topo->door_memory.has_value() ? "" : " (ltsm kept none yet)");
    }
    const auto hz = core_->places().hazard_state();
    const rc::doormem::DoorMemory now{next_door_index_, hz.changes, hz.sum_elapsed_s};
    const auto t = std::chrono::steady_clock::now();
    // on change at once; otherwise every 2 s re-assert (the agent node is cortex's and may be re-created: an I/O period, not a model constant)
    if (door_memory_published_ == now and t - door_memory_checked_ < std::chrono::seconds(2)) return;
    door_memory_checked_ = t;
    // this agent's node, as cortex finds it: type "agent" with agent_id (not by its "<name> <id>" name)
    std::optional<DSR::Node> n;
    for (auto& a : G->get_nodes_by_type("agent"))
        if (G->get_attrib_by_name<agent_id_att>(a).value_or(0u) == static_cast<std::uint32_t>(agent_id)) { n = std::move(a); break; }
    if (not n.has_value()) return;
    const auto had_next = G->get_attrib_by_name<door_next_index_att>(n.value());
    const auto had_hz = G->get_attrib_by_name<door_change_hazard_att>(n.value());
    const std::vector<float> hv{static_cast<float>(now.changes), static_cast<float>(now.exposure_s)};
    if (had_next == now.next_index and had_hz.has_value() and had_hz->get() == hv) { door_memory_published_ = now; return; }
    G->add_or_modify_attrib_local<door_next_index_att>(n.value(), now.next_index);
    G->add_or_modify_attrib_local<door_change_hazard_att>(n.value(), hv);
    if (G->update_node(n.value())) door_memory_published_ = now;
}

// Upsert BY PLACE WITHIN THE CURRENT ROOM: one hole in this room's walls carries one name. The same name may hold a
// row in another room — that is the doorway's other face, not a conflict.
void SpecificWorker::note_identity(const std::string& name, const Eigen::Vector2f& ap, float width_m)
{
    DoorIdentity row;
    row.name = name;
    row.xy   = ap;
    // A birth writes the NAME and the PLACE only; the door's own belief writes its existence (at shutdown and on removal). The
    // writer is this hole's door with the probability the creation line (L > 0) puts on it - at least 1/2; 1/2 is the bound.
    upsert_identity(std::move(row), width_m, 0.5f);
}

float SpecificWorker::identity_weight(const rc::DoorInstance& inst) const
{
    return inst.belief.p();
}

void SpecificWorker::upsert_identity(DoorIdentity row, float width_m, float weight)
{
    const std::string room = current_room_name();
    // Same-hole matching: centres within reacquire radius + aperture width belong to the same doorway.
    // The oldest name wins and the place updates weighted by P(exists) (rc::door::upsert_row).
    // width_m = 0 (at birth, before width is fitted) uses the radius-only gate.
    const float same_hole = identity_radius_m() + std::max(0.0f, std::isfinite(width_m) ? width_m : 0.0f);
    const std::string dec_name = row.name;
    const Eigen::Vector2f dec_xy = row.xy;
    // The yaw reach of the same gate (door_identity_table.h): a jamb on its wall's line is placed to the outline's σ
    // (Existence.BoundarySigmaM), so an aperture of half-width w/2 is turned by at most σ/(w/2) rad — at the gate's χ² reach.
    const float half_w = 0.5f * (std::isfinite(width_m) and width_m > 0.0f ? width_m : cfg_.door_prior_w_m);
    const float same_hole_yaw = cfg_.exist_boundary_sigma_m / half_w * std::sqrt(2.0f * cfg_.tracker_gate_mahalanobis);
    if (rc::door::upsert_row(identities_, room, std::move(row), same_hole, weight, same_hole_yaw))
    {
        decision_log_.record(rc::door::DoorDecisionKind::IdentityUpsert, 0, dec_name, dec_xy.x(), dec_xy.y(), width_m, weight, room);
        save_identities();
    }
}

// What a FITTED door leaves behind to be restored from: its aperture pose and size (room frame), its existence belief,
// and its leaf memory — the same quantities the crossed door carries across (EntryMirror), here in the room frame.
SpecificWorker::DoorIdentity SpecificWorker::identity_of(const rc::DoorInstance& inst, bool with_ledger) const
{
    const auto& s = inst.model.state();
    DoorIdentity row;
    row.name = inst.node_name;
    row.xy   = Eigen::Vector2f(s.ap_cx, s.ap_cy);
    if (std::isfinite(s.ap_yaw) and s.w > 0.0f and s.h > 0.0f and s.thickness > 0.0f)
        row.pose = rc::door::RestorePose{s.ap_yaw, s.w, s.h, s.thickness};
    row.exist_logodds = rc::door::remembered_logodds(inst);   // evidence without the structural prior
    row.exist_physical = rc::door::remembered_physical(inst);
    if (inst.belief.crossed) row.crossed = true;
    if (with_ledger and not inst.belief.ledger.views().empty()) row.ledger = inst.belief.ledger.serialise();   // the views it came from
    row.visit = inst.place_visit;
    // Age of last evidence (a detection or the crossing a carried door was born with).
    row.seen_wall_ms = rc::door::remembered_seen_ms(inst.last_detection_wall_ms, inst.last_evidence_wall_ms);
    if (inst.last_detection_wall_ms > 0)
        row.sighted_ms = inst.last_detection_wall_ms;   // sighting stamp (commands move seen_wall_ms, never this)
    if (inst.ai2_initialized)
    {
        // Along-wall aperture centre uncertainty: Var(s + w/2).
        const auto S = inst.ai2_belief.covariance();
        const float v = S(0, 0) + S(0, 1) + 0.25f * S(1, 1);
        if (std::isfinite(v) and v > 0.0f) row.place_sd = std::sqrt(v);
    }
    const Eigen::Vector2f open = inst.leaf.swing * inst.aperture.across_u();
    if (inst.leaf_pose.hinge_xy.allFinite() and open.allFinite() and std::isfinite(inst.phi_est)
        and std::isfinite(inst.phi_sigma) and std::isfinite(inst.hinge_llr) and std::isfinite(inst.swing_llr))
        row.leaf = rc::door::LeafMemory{inst.leaf_pose.hinge_xy, open, inst.hinge_llr, inst.swing_llr,
                                        inst.phi_est, inst.phi_sigma};
    return row;
}

// A door removed for absence: its row stays (spec 3.7, rows are NEVER forgotten) and says "no door here" - removed_ms is
// set, and its evidence is the L the door was removed with. A restore skips it; a candidate at that place starts from it
// (the core's PlaceTable holds the same row). Written on the hole of the removed door, the oldest name first.
void SpecificWorker::mark_identity_removed(const rc::DoorInstance& inst, std::int64_t now_wall_ms)
{
    const std::string room = current_room_name();
    if (room.empty() or inst.is_bearing_hypothesis)
        return;
    const auto& s = inst.model.state();
    const Eigen::Vector2f ap(s.ap_cx, s.ap_cy);
    const float same_hole = identity_radius_m() + std::max(0.0f, std::isfinite(s.w) ? s.w : 0.0f);
    // The door's OWN row (exact name) first; failing that, the NEAREST row on the same hole - never merely the first in table order.
    auto it = std::ranges::find_if(identities_, [&](const DoorIdentity& i) { return i.room == room and i.name == inst.node_name; });
    if (it == identities_.end() and ap.allFinite())
    {
        float best = same_hole;
        for (auto j = identities_.begin(); j != identities_.end(); ++j)
            if (const float d = (j->xy - ap).norm(); j->room == room and d < best) { best = d; it = j; }
    }
    if (it == identities_.end())
        return;   // never written (a candidate that did not reach a fit): the core's table holds its removed row
    it->exist_logodds = rc::door::remembered_logodds(inst);
    it->exist_physical = rc::door::remembered_physical(inst);
    if (inst.belief.crossed) it->crossed = true;
    if (not inst.belief.ledger.views().empty()) it->ledger = inst.belief.ledger.serialise();
    it->removed_ms = now_wall_ms;
    std::print("door_concept: [identity] {} removed for absence - its row in {} is kept as a REMOVED place\n", inst.node_name, room);
    decision_log_.record(rc::door::DoorDecisionKind::IdentityForget, 0, inst.node_name, ap.x(), ap.y(), s.w, 1.0, room);
    save_identities();
}

const SpecificWorker::DoorIdentity* SpecificWorker::match_identity(const Eigen::Vector2f& xy) const
{
    const std::string room = current_room_name();
    if (room.empty())
        return nullptr;
    const DoorIdentity* best = nullptr;
    float best_d = identity_radius_m();
    for (const auto& i : identities_)
        if (i.room != room) continue;
        else if (const float d = (i.xy - xy).norm(); d < best_d) { best_d = d; best = &i; }
    return best;
}

// Shutdown: the doors still alive have never been remembered (a removal only marks its row), and
// they are about to be deleted from the graph. Write them down or the next run starts blind.
void SpecificWorker::remember_live_identities()
{
    if (not fitter_)
        return;
    for (const auto& [id, inst] : fitter_->instances())
    {
        if (not inst.ai2_initialized or inst.is_bearing_hypothesis)
            continue;
        upsert_identity(identity_of(inst), inst.model.state().w, identity_weight(inst));
    }
}

void SpecificWorker::enter_room_memory(std::uint64_t room_id, bool first_resolution, const std::string& left_room)
{
    const auto room = G->get_node(room_id);
    const auto plan = room.has_value()
        ? rc::door::plan_room_entry(first_resolution, recall_names_seen_.contains(room->name()),
                                    recall_late_names_.contains(room->name()), left_room, room->name(),
                                    recall_startup_names_.contains(room->name()))
        : rc::door::RoomEntryPlan{};
    const bool recalled = plan.recalled;
    recalled_room_id_ = recalled ? room_id : 0;   // remembered looks are offered only in the remembered room
    notes_topo_wait_room_ = 0;   // DR1: a new visit logs its own wait for ltsm_topology
    recall_names_seen_.clear();      // a recall is evidence about ONE crossing only
    recall_late_names_.clear();
    if (not room.has_value())
        return;
    if (plan.drop_left)
        drop_phantom_room(left_room);   // its frame dies with the provisional room
    enter_phantom_room(room_id, room->name());
    if (plan.drop_left)
    {
        // RECOGNITION SWAP: the provisional room is dead and its name is never reused: rows deleted, not stripped.
        for (const auto& nm : rc::door::drop_room(identities_, left_room))
            decision_log_.record(rc::door::DoorDecisionKind::IdentityDrop, 0, nm, 0, 0, 0, 0, left_room);
        save_identities();
        std::print("door_concept: [restore] provisional '{}' dropped — ltsm recognised the room as '{}' (late recall); its "
                   "identity rows are deleted\n", left_room, room->name());
    }
    if (recalled)
    {
        std::print("door_concept: [restore] '{}' recalled{} — its remembered doors are restored from ltsm's notes once its outline loads\n",
                   room->name(), plan.drop_left ? " (late)" : "");
        return;
    }
    // A FRESH entry restores nothing: the notes ltsm posts are read only in a recalled room (restore_gate_open).
    std::print("door_concept: [restore] '{}' entered FRESH ({}) — its doors are earned from evidence\n",
               room->name(), first_resolution ? "first room resolved" : "no ltsm recall announced it");
}

// ── private phantom memory (common/phantom_memory) ─────────────────────────────────────────────────
// Refuted places are facts about this agent's sensor: a private file keyed by LTSM room_id, in the room's own frame. The place table keys
// rows by room NAME, so on entry the room's room_id (room_concept sets it) is paired with its name and the file's rows are injected as
// removed rows; on save every entered room's removed rows are written under its room_id.
void SpecificWorker::load_phantoms()
{
    if (auto m = rc::phantom::Memory::load("etc/door_phantom_memory.csv"); m.has_value())
        phantom_file_ = std::move(*m);
    else
        std::print("door_concept: [phantom] etc/door_phantom_memory.csv unreadable - starting empty\n");
    std::print("door_concept: [phantom] {} refuted place(s) remembered\n", phantom_file_.rows.size());
}

void SpecificWorker::enter_phantom_room(std::uint64_t room_node, const std::string& room_name)
{
    if (not core_) return;
    const auto room = G->get_node(room_node);
    if (not room.has_value()) return;
    const auto rid = G->get_attrib_by_name<room_id_att>(room.value());
    if (not rid.has_value()) return;   // no LTSM identity yet: nothing to key by
    phantom_rooms_[room_name] = rid.value();
    if (const int n = rc::door::phantom_bridge::inject(core_->places(), phantom_file_, rid.value(), room_name, cfg_.tracker_detection_noise_m); n > 0)
        std::print("door_concept: [phantom] '{}' (room_id {}): {} refuted place(s) injected\n", room_name, rid.value(), n);
}

void SpecificWorker::drop_phantom_room(const std::string& room_name)
{
    const auto it = phantom_rooms_.find(room_name);
    if (it == phantom_rooms_.end()) return;
    phantom_file_.set_room(it->second, {});
    phantom_rooms_.erase(it);
    phantom_table_sig_.reset();
}

void SpecificWorker::step_phantom_save()
{
    if (not core_ or not G) return;
    // Cheap guards first: the table's removed set (a signature over its rows) and LTSM's topology string. Only a change in either parses
    // the JSON or builds the Memory.
    std::size_t tsig = phantom_rooms_.size();
    for (const auto& r : core_->places().rows())
        if (r.removed_wall_ms.has_value())
            tsig = tsig * 1000003u ^ (std::hash<std::int64_t>{}(*r.removed_wall_ms) + std::hash<float>{}(r.xy.x()) + std::hash<float>{}(r.xy.y())
                                      + std::hash<float>{}(r.L_evidence) + std::hash<std::string>{}(r.room));
    bool topo_changed = false;
    if (const auto t = G->get_node("ltsm_topology"); t.has_value())
        if (const auto j = G->get_attrib_by_name<ltsm_topology_att>(t.value()); j.has_value())
            if (const std::string& js = j.value(); js != phantom_topology_json_)
            {
                phantom_topology_json_ = js;
                if (const auto topo = rc::topo::decode_topology(js); topo.has_value() and topo->room_ids.has_value())
                    ltsm_room_ids_ = topo->room_ids;
                topo_changed = true;
            }
    if (not topo_changed and phantom_table_sig_ == tsig) return;
    phantom_table_sig_ = tsig;
    auto out = rc::door::phantom_bridge::merged(core_->places(), phantom_file_, phantom_rooms_);
    // LTSM's room list, once a topology was received: rows of a room it no longer remembers are forgotten (an empty list is "not loaded
    // yet", a room entered this run is live: see phantom_bridge::forget).
    int forgot = 0;
    if (ltsm_room_ids_.has_value()) forgot = rc::door::phantom_bridge::forget(out, *ltsm_room_ids_, phantom_rooms_);
    if (out.rows == phantom_file_.rows and not forgot) return;
    phantom_file_ = std::move(out);
    if (not phantom_file_.save("etc/door_phantom_memory.csv"))
        std::print("door_concept: [phantom] could not write etc/door_phantom_memory.csv\n");
    if (forgot > 0)
        std::print("door_concept: [phantom] {} row(s) of rooms LTSM no longer remembers forgotten\n", forgot);
}

void SpecificWorker::step_pending_restore()
{
    // a note whose name is not plain takes a fresh one: not before ltsm's counter is in (only the counter: births wait for THIS)
    if (not door_memory_adopted_) return;
    step_restore_from_notes();
}

// The notes ltsm posts for the CURRENT room (remembered_door, door_note_reader.h), every cycle once the outline is loaded: a late
// note restores the cycle it lands. A note restored, or skipped because a live door already holds its place, is marked adopted
// (ltsm deletes it); door_concept never deletes one. A note that could not be recreated stays unadopted and is tried again.
void SpecificWorker::step_restore_from_notes()
{
    if (not G or not fitter_ or room_node_id_ == 0)
        return;
    // Only in a room door_concept RECALLED (enter_room_memory): in a fresh / stub room the notes are not restored. Polled every cycle inside it, so a late note still lands.
    if (not rc::door::memnote::restore_gate_open(recalled_room_id_, room_node_id_))
        return;
    if (not fitter_->has_room_polygon())
    {
        refresh_room_geometry();
        if (not fitter_->has_room_polygon())
            return;   // the recalled outline has not reached us yet: wait (the door's belief must find its wall)
    }
    const auto notes = rc::door::memnote::read_notes(*G, room_node_id_);
    const auto room = G->get_node(room_node_id_);
    if (not room.has_value())
        return;
    if (notes.empty())
    {
        // ltsm posts a note for every remembered door of the room; none can come when its topology knows no passage of it.
        if (notes_read_room_ != room_node_id_ and not room_has_remembered_passage(room->name()))
        {
            notes_read_room_ = room_node_id_;
            std::print("door_concept: [names] recalled '{}' has no remembered passage: no notes are coming, births go ahead\n", room->name());
        }
        return;
    }
    auto all_rows = rc::door::memnote::rows_of_notes(notes, room->name());
    // Apply ltsm passage crossing proofs (door_passage_proof.h) before dropping refuted places, since a
    // crossing refutes a refutation. Wait for ltsm_topology rather than consuming notes unproved.
    std::optional<rc::topo::Topology> topo;
    std::string topo_missing;
    if (const auto t = G->get_node("ltsm_topology"); not t.has_value())
        topo_missing = "no ltsm_topology node";
    else if (const auto j = G->get_attrib_by_name<ltsm_topology_att>(t.value()); not j.has_value())
        topo_missing = "ltsm_topology has no topology attribute";
    else if (auto dec = rc::topo::decode_topology(j.value()); not dec.has_value())
        topo_missing = "ltsm_topology is malformed: " + dec.error();
    else
        topo = std::move(*dec);
    if (not topo.has_value())
    {
        if (notes_topo_wait_room_ != room_node_id_)
        {
            notes_topo_wait_room_ = room_node_id_;
            std::print("door_concept: [restore] '{}': {} note(s) held: {} — a crossed passage's proof cannot be applied yet, the restore waits\n",
                       room->name(), notes.size(), topo_missing);
        }
        return;
    }
    const auto proofs = rc::door::apply_passage_proofs(all_rows, &*topo, room->name());
    for (const auto& nm : proofs.proved)
        std::print("door_concept: [restore] '{}' in '{}': its passage was crossed (ltsm topology) — restored crossed, proof {:+.2f} unaged\n",
                   nm, room->name(), rc::door::crossing_logodds(cfg_.exist_cross_passable_prior, cfg_.exist_cross_leak));
    for (const auto& nm : proofs.unmatched)
        if (restore_unmatched_logged_.insert(room->name() + "/" + nm).second)
            std::print("door_concept: [restore] '{}': ltsm says its face '{}' of a crossed passage was crossed, but no note of this room "
                       "is named so — the proof has nowhere to land (name mismatch?)\n", room->name(), nm);
    // A refuted place (a removed PlaceRow of this room, phantom-file rows included) is never restored from memory: the note is dropped
    // here and reported handled, so it is adopted and ltsm retires it.
    std::vector<rc::door::RefutedPlace> refuted;
    for (const auto& pr : core_->places().rows())
        if (pr.room == room->name() and pr.removed_wall_ms.has_value())
            refuted.push_back({pr.xy, *pr.removed_wall_ms});
    auto split = rc::door::drop_refuted_places(all_rows, refuted, identity_radius_m());
    for (const auto& nm : split.dropped)
    {
        decision_log_.record(rc::door::DoorDecisionKind::RestoreSkip, 0, nm,
                             double(static_cast<int>(rc::door::SkipReason::Removed)), 0, 0, 0, room->name());
        std::print("door_concept: [restore] '{}' NOT restored: refuted place (phantom memory)\n", nm);
    }
    auto handled = restore_rows(room_node_id_, split.kept, &*topo);
    handled.insert(handled.end(), split.dropped.begin(), split.dropped.end());
    for (const auto& n : notes)
        if (std::ranges::find(handled, rc::door::memnote::face_live_name(n.name)) != handled.end())
            rc::door::memnote::mark_adopted(*G, n.id);
    if (notes_read_room_ != room_node_id_)
    {
        notes_read_room_ = room_node_id_;
        std::print("door_concept: [names] recalled '{}': its {} note(s) read, births go ahead\n", room->name(), notes.size());
    }
}

bool SpecificWorker::room_has_remembered_passage(const std::string& room) const
{
    const auto t = G->get_node("ltsm_topology");
    const auto j = t.has_value() ? G->get_attrib_by_name<ltsm_topology_att>(t.value()) : std::nullopt;
    if (not j.has_value()) return true;   // no topology yet: assume notes may come
    const auto topo = rc::topo::decode_topology(j.value());
    if (not topo.has_value()) return true;
    return std::ranges::any_of(topo->passages, [&](const auto& p) { return p.room_a == room or p.room_b == room; });
}

/// The restore loop over `rows` (the CSV's identities_ or the notes' rows). Returns the names of the rows handled: restored (its
/// node exists) or skipped because a live door holds the place.
std::vector<std::string> SpecificWorker::restore_rows(std::uint64_t new_room, std::span<const rc::door::IdentityRow> rows,
                                                     const rc::topo::Topology* topo)
{
    std::vector<std::string> handled;
    if (not G or not fitter_ or not scene_graph_)
        return handled;
    const auto room = G->get_node(new_room);
    if (not room.has_value())
        return handled;
    const bool recalled = true;   // only reached through enter_room_memory's recall branch

    // Gather live door facts in the entered room's frame (door_restore_facts.h; ts==0 on main thread, check
    // optionals). Only doors of this room and the entry face hold holes (hole_holders). Place our own doors
    // from their in-memory belief rather than the graph RT cache, because an adoption re-seat in this same
    // cycle has not yet run the queued cache-invalidation slot.
    const auto own_place = [&](std::uint64_t id) -> std::optional<std::optional<Eigen::Vector2f>>
    {
        const auto it = fitter_->instances().find(id);
        if (it == fitter_->instances().end()) return std::nullopt;
        const auto& s = it->second.model.state();
        if (const Eigen::Vector2f ap(s.ap_cx, s.ap_cy); ap.allFinite() and ap.norm() < rc::door::kIdentityMaxPlaceM)
            return std::optional<Eigen::Vector2f>(ap);
        return std::optional<Eigen::Vector2f>(std::nullopt);
    };
    const auto chain_place = [&](const std::string& name) -> std::optional<Eigen::Vector2f>
    {
        if (not inner_eigen_) return std::nullopt;
        if (const auto T = inner_eigen_->get_transformation_matrix(room->name(), name, 0);
            T.has_value() and T->matrix().allFinite() and T->translation().head<2>().norm() < rc::door::kIdentityMaxPlaceM)
            return T->translation().head<2>().cast<float>();
        return std::nullopt;
    };
    const auto facts = rc::door::live_door_facts(*G, new_room, own_place, chain_place);
    // Hold the entry hole by ltsm passage fact when available (independent of pose resolution); fall back to
    // entry-face place when memory names no twin note.
    std::optional<rc::door::EntryHole> entry_hole;
    if (const auto ef = std::ranges::find_if(facts, [](const rc::door::LiveDoorFact& f) { return f.entry_face; }); ef != facts.end())
    {
        if (topo != nullptr)
            if (const auto note = rc::door::entry_hole_note(*topo, room->name(), ef->room, ef->name); note.has_value())
                entry_hole = rc::door::EntryHole{*note, ef->name, ef->room};
        if (not entry_hole.has_value() and not ef->of_room and not ef->xy_in_room.has_value())
            std::print("door_concept: [restore] '{}': its entry face '{}' (in '{}') has no place in this room's frame and memory names no twin "
                       "note — the entry hole is unheld: at most one second face of it may be restored\n", room->name(), ef->name, ef->room);
    }
    // Expect link 2 (entry face) or link 3 (twin face) to exist before restore on a crossed room; warn if broken.
    if (((carried_crossing_.has_value() and carried_crossing_->room_id == new_room) or carry_pending_room_ == new_room) and not entry_hole.has_value()
        and std::ranges::none_of(facts, [&](const rc::door::LiveDoorFact& f)
            { return f.entry_face or (f.of_room and rc::exit_fact::twin_of(*G, f.id).has_value()); }))
        std::print("door_concept: [restore] ORDER BROKEN: '{}' was entered by a crossing but neither its entry face (link 2) nor a twin "
                   "face (link 3) is in the graph at its restore — the entry hole is unheld\n", room->name());
    const std::vector<rc::door::LiveDoor> live = rc::door::hole_holders(facts, entry_hole.has_value());
    // ONE-MODEL (S10): no same-hole radius. A note is restored as a labelled Bernoulli unless a live door already carries its
    // responsibility (its aperture takes the note place's likelihood against a new door there); that note is adopted into the live door.
    const float rn = cfg_.tracker_detection_noise_m;
    // the doors of THIS room: instances whose node descends from it (a door being crossed into it included), by node id
    std::vector<std::uint64_t> room_doors;
    for (const auto& f : facts)
        if (f.of_room and fitter_->instances().contains(f.id)) room_doors.push_back(f.id);
    const auto d = cfg_.exist_one_model and core_
        ? rc::door::plan_restore_by_responsibility(rows, room->name(), recalled, [&](const rc::door::IdentityRow& r)
          {
              // identity is memory, not evidence: a note named like a live OR held/carried door node (one the room just left still holds,
              // not a fitter instance) IS that door: adopted, as in the old path, before the responsibility test
              if (std::ranges::any_of(live, [&](const rc::door::LiveDoor& l) { return l.name == r.name; })) return true;
              if (entry_hole.has_value() and r.name == entry_hole->note) return true;   // DR3 F3: the entry hole, by fact
              const float sd = r.place_sd.value_or(rn);
              return core_->live_door_explains(fitter_->room_polygon(), fitter_->room_band(), rc::room::is_proto(*G, new_room), room_doors, r.xy, sd * sd);
          })
        : rc::door::plan_restore(rows, room->name(), recalled, live, identity_radius_m(), entry_hole);
    for (const auto& k : d.skipped)
        decision_log_.record(rc::door::DoorDecisionKind::RestoreSkip, 0, k.name, double(static_cast<int>(k.reason)), 0, 0, 0, room->name());
    for (const auto& k : d.skipped)
    {
        // DR3 F1: name what holds the hole, so a live run proves or refutes the blocker
        std::string by;
        if (k.by.has_value())
            by = k.by->by_fact ? std::format(" — held by FACT: the entry face '{}' (in '{}') is this note's twin in ltsm's passage", k.by->name, k.by->room)
                               : std::format(" — by '{}' (in '{}') at ({:.2f},{:.2f}) in this room's frame", k.by->name,
                                             k.by->room.empty() ? std::string("?") : k.by->room,
                                             k.by->xy.has_value() ? k.by->xy->x() : NAN, k.by->xy.has_value() ? k.by->xy->y() : NAN);
        std::print("door_concept: [restore] '{}' in '{}' NOT restored: {}{}\n", k.name, room->name(), rc::door::to_string(k.reason), by);
    }
    for (const auto& k : d.skipped)
        if (k.reason == rc::door::SkipReason::PlaceLive)
            handled.push_back(k.name);

    for (const auto& r : d.restore)
    {
        const auto counter_before = next_door_index_;
        // The note's revisit history (visit, sighted_ms) goes into the place table, so the first re-detection of this door after a
        // restart is a revisit sample with its real exposure. The restore itself takes no sample.
        core_->adopt_remembered_place(rc::door::core::PlaceTable::row_of(r, cfg_.tracker_detection_noise_m, cfg_.exist_geometry_may_refute, cfg_.exist_lookalike_prob, cfg_.exist_one_model));
        // Restore the belief's ledger and age its evidence by the learned change hazard (PlaceTable::restored_belief).
        const auto restored = core_->places().restored_belief(
            rc::door::core::PlaceTable::row_of(r, cfg_.tracker_detection_noise_m, cfg_.exist_geometry_may_refute, cfg_.exist_lookalike_prob, cfg_.exist_one_model),
            static_cast<std::int64_t>(rc::provenance::now_ms()));
        // Age the remembered leaf angle alongside existence (door_identity_table.h restore_leaf_phi).
        const auto aged_leaf = r.leaf.has_value()
            ? std::optional<std::pair<float, float>>(rc::door::restore_leaf_phi(r.leaf->phi, r.leaf->phi_sigma, r.seen_wall_ms,
                                                       static_cast<std::int64_t>(rc::provenance::now_ms()), cfg_.phi_max_rad))
            : std::nullopt;
        // Door node origin = aperture centre on the floor, yaw = the aperture's (write_rt_pose's room-frame form).
        // only a plain door_<N> name asks for itself back; a recycled `door_5_h1` / derived `door_X_entry` gets a fresh counter name
        const auto id = scene_graph_->create_door_copy(room.value(), r.pose->width, r.pose->depth, r.pose->height,
                                                       std::nullopt, aged_leaf.has_value() ? std::optional<float>(aged_leaf->first) : std::nullopt,
                                                       Eigen::Vector3f(r.xy.x(), r.xy.y(), 0.0f),
                                                       Eigen::Vector3f(0.0f, 0.0f, r.pose->yaw), next_door_index_,
                                                       std::format("'{}' remembered in {}", r.name, room->name()),
                                                       rc::door::memnote::is_plain_door_name(r.name) ? std::string_view(r.name) : std::string_view{});
        persist_door_counter(counter_before);
        if (id == 0)
        {
            if (restore_failed_logged_.insert(r.name).second)   // once per note: it is retried every cycle
                std::print("door_concept: [restore] '{}' could not be recreated in '{}' (insert failed)\n", r.name, room->name());
            continue;
        }
        restore_failed_logged_.erase(r.name);
        handled.push_back(r.name);
        // DN1: a plain remembered name a live node still wears (another room's face of the same name) is taken once that node is gone
        if (rc::door::memnote::is_plain_door_name(r.name))
            note_face_name(id, rc::door::facename::NamePlan{r.name, r.name}, room->name());
        const auto n = G->get_node(id);
        if (not n.has_value())
            continue;
        // Rebuild the instance after the RT edge exists: insert_node fires modify_node_slot synchronously before
        // the RT is written, which would otherwise leave the instance initialized at (0,0) and skip seeding.
        if (fitter_->instances().contains(id))
            fitter_->forget_node(id);
        fitter_->ensure_instance(n.value(), room_node_id_);
        const auto iit = fitter_->instances().find(id);
        if (iit == fitter_->instances().end())
            continue;
        auto& inst = iit->second;
        // Seed the instance with the stored ledger and hazard-aged evidence from memory.
        rc::door::seed_restored_instance(inst, r, restored, std::chrono::steady_clock::now());
        // the remembered leaf ANGLE (aged above) seeds the belief
        if (r.leaf.has_value() and aged_leaf.has_value())
        {
            const auto [phi0, sd0] = *aged_leaf;
            std::print("door_concept: [restore] '{}' leaf phi {:.0f} deg σ {:.0f} remembered -> {:.0f} deg σ {:.0f} now (aged)\n",
                       n->name(), r.leaf->phi * 57.2958f, r.leaf->phi_sigma * 57.2958f, phi0 * 57.2958f, sd0 * 57.2958f);
            inst.phi_est = phi0;
            inst.phi_sigma = sd0;
        }
        log_tracker_event("RESTORE", id, r.xy.x(), r.xy.y(), std::format("remembered in {}", room->name()), n->name());
        std::print("door_concept: [restore] '{}' RESTORED in remembered '{}' at ({:.2f},{:.2f}) yaw={:.2f} w={:.2f} h={:.2f} — "
                   "restored evidence {:.2f} (P={:.2f}, {}), leaf memory {}\n",
                   n->name(), room->name(), r.xy.x(), r.xy.y(), r.pose->yaw, r.pose->width, r.pose->height, restored.L_evidence(),
                   inst.belief.p(),
                   not r.exist_logodds.has_value() ? "no remembered L: ignorance"
                   : r.seen_wall_ms.has_value() ? std::format("remembered L={:.2f}, seen {:.0f} s ago, aged toward 0, {} view(s) kept",
                                                              *r.exist_logodds, 1e-3 * double(static_cast<std::int64_t>(rc::provenance::now_ms()) - *r.seen_wall_ms),
                                                              restored.ledger.views().size())
                                                : std::string("remembered with no age: ignorance"),
                   r.leaf.has_value() ? "yes" : "no");
        // (kept for log readers: the remembered name, or a fresh one when a live node held it — names are opaque)
        std::print("door_concept: [restore] RESTORED as '{}' (remembered '{}')\n", n->name(), r.name);
    }
    return handled;
}

void SpecificWorker::drop_looks(const char* why)
{
    for (auto& [nm, e] : looks_)
        if (e.aff.node_id() != 0)
        {
            e.aff.remove();
            decision_log_.record(rc::door::DoorDecisionKind::LookDrop, 0, nm, 0, 0, 0, 0, why);
            std::print("door_concept: [look] aff_door_look_{} withdrawn — {}\n", nm, why);
        }
    looks_.clear();
}

void SpecificWorker::step_remembered_looks()
{
    if (not G or not fitter_ or room_node_id_ == 0)
        return;
    if (cfg_.exist_one_model)   // producer (2) is replaced by the hypothesis look: a remembered door is a restored live door, a single-member question
    {
        if (not looks_.empty()) drop_looks("the hypothesis look replaces it");
        return;
    }
    const std::string room = current_room_name();
    if (room_node_id_ != looks_room_)
    {
        drop_looks("the robot is in another room now");
        looks_room_ = room_node_id_;
    }
    if (room.empty() or not fitter_->has_room_polygon())
    {
        for (auto& [nm, e] : looks_) e.aff.hold_offered();   // no polygon this cycle is not a withdrawal
        return;
    }
    const auto& poly = fitter_->room_polygon();

    // The doors that ARE instantiated (this room's instances), and the doorways their walls have open.
    std::vector<rc::door::LiveDoor> live;
    std::vector<rc::nbv::WallGap> gaps;
    for (const auto& [id, inst] : fitter_->instances())
    {
        const auto& s = inst.model.state();
        live.push_back({inst.node_name, Eigen::Vector2f(s.ap_cx, s.ap_cy)});
        if (inst.ai2_initialized and not inst.is_bearing_hypothesis)
            gaps.push_back({Eigen::Vector2f(s.ap_cx, s.ap_cy), 0.5f * s.w});
    }
    std::vector<std::string> ruled;
    for (const auto& [nm, e] : looks_) if (e.ruled_out) ruled.push_back(nm);
    const auto offer = rc::door::look::offer_rows(identities_, room, live, ruled, identity_radius_m(),
                                                       recalled_room_id_ == room_node_id_);

    // Withdraw what is no longer offered: re-born (the common, good ending). Ruled-out entries stay, inert, as the mark.
    for (auto it = looks_.begin(); it != looks_.end();)
    {
        if (it->second.ruled_out or std::ranges::any_of(offer, [&](const auto& r) { return r.name == it->first; }))
        { ++it; continue; }
        if (it->second.aff.node_id() != 0)
        {
            it->second.aff.remove();
            decision_log_.record(rc::door::DoorDecisionKind::LookDrop, 0, it->first, 0, 0, 0, 0, "re-born at its hole");
            std::print("door_concept: [look] aff_door_look_{} withdrawn — the door is live again (re-born at its hole)\n",
                       it->first);
        }
        it = looks_.erase(it);
    }
    if (offer.empty())
        return;

    const auto costs = core_->costs().costs(cfg_.exist_max_room_s);   // the same costed deletion line as a live door's
    const rc::door::look::Params prm{.robot_radius_m = 0.5f * cfg_.pragmatic.robot_passage_width_m,
                                     .clutter_prob   = core_->detectors().zed.false_alarm,
                                     .detection_prob = core_->detectors().zed.hit_rate,
                                     .prior_w_m      = cfg_.door_prior_w_m,
                                     .prior_h_m      = cfg_.door_prior_h_m,
                                     .thickness_m    = cfg_.door_thickness_m};
    const auto sensor    = scene_sensor();
    const auto furniture = rc::nbv::obstacles_excluding(scene_obstacles(), 0);
    const auto cam       = fitter_->camera_in_room();
    const auto room_node = G->get_node_info(room_node_id_);
    if (not room_node.has_value())
        return;

    for (const auto& r : offer)
    {
        auto it = looks_.find(r.name);
        if (it == looks_.end())
        {
            // The prior: what memory says and nothing else - the place belief's remembered evidence, aged by the place table's
            // learned hazard (an identity-only row remembers nothing: L = 0, ignorance).
            const auto remembered = core_->places().restored_belief(
                rc::door::core::PlaceTable::row_of(r, cfg_.tracker_detection_noise_m, cfg_.exist_geometry_may_refute, cfg_.exist_lookalike_prob, cfg_.exist_one_model),
                static_cast<std::int64_t>(rc::provenance::now_ms()));
            it = looks_.emplace(r.name, LookEntry{rc::door::look::Evidence(remembered.L_evidence(), float(remembered.Sp()), cfg_.exist_lookalike_prob, remembered.crossed), {}, false}).first;
            it->second.aff.init(G, room_node_id_, "door_look_" + r.name, "door");
            std::print("door_concept: [look] '{}' remembered in '{}' at ({:.2f},{:.2f}) is not in the graph — offering a "
                       "look (prior P(exists)={:.2f})\n", r.name, room, r.xy.x(), r.xy.y(), it->second.ev.p_exists());
        }
        auto& e = it->second;
        if (const auto aid = e.aff.node_id(); aid != 0)
            e.aff.on_node_modified(aid);   // the controller's protocol flags, polled (see rc::poll_protocol)

        // ── Absence / presence evidence from THIS mask frame's view of the place ──
        if (look_new_frame_ and cam.has_value())
        {
            const Eigen::Vector2f cxy(static_cast<float>(cam->coeff(0, 3)), static_cast<float>(cam->coeff(1, 3)));
            const float cyaw = static_cast<float>(std::atan2(cam->coeff(1, 1), cam->coeff(0, 1)));   // zed +y = forward
            const float pd = rc::door::look::p_detect_from(r, cxy, cyaw, poly, sensor, furniture, gaps, prm);
            const float same_hole = identity_radius_m() + (r.pose.has_value() ? r.pose->width : 0.0f);
            const bool seen = std::ranges::any_of(look_dets_xy_, [&](const Eigen::Vector2f& d) { return (d - r.xy).norm() < same_hole; });
            if (e.ev.observe(r, poly, cxy, pd, seen, core_->detectors().zed, costs, prm.prior_w_m, prm.prior_h_m))
            {
                e.ruled_out = true;
                e.aff.remove();
                decision_log_.record(rc::door::DoorDecisionKind::LookDrop, 0, r.name, e.ev.p_exists(), 0, 0, 0, "ruled out");
                std::print("door_concept: [look] '{}' RULED OUT this visit — absent where it should have been visible "
                           "(P(exists)={:.3f}); not offered again until the room is re-entered\n", r.name, e.ev.p_exists());
                continue;
            }
        }

        // ── The offer: the standpoint of highest expected information gain about this door's existence ──
        const auto plan = rc::door::look::plan(r, e.ev.p_exists(), poly, sensor, furniture, gaps, prm);
        if (not plan.valid)
        {
            e.aff.hold_offered();   // could not compute a look this cycle (camera model, polygon): not a withdrawal
            continue;
        }
        rc::AffordanceTarget tgt;
        tgt.x_m = plan.pos.x(); tgt.y_m = plan.pos.y(); tgt.yaw_rad = plan.yaw;
        tgt.gain = plan.eig;
        tgt.valid = true;
        tgt.standoff_min_m = plan.band_near_m;
        tgt.standoff_max_m = plan.band_far_m;
        tgt.framing_fill   = rc::nbv::framing_fill(sensor);
        const bool fresh = e.aff.node_id() == 0;
        e.aff.update(tgt);
        if (fresh and e.aff.node_id() != 0)
            decision_log_.record(rc::door::DoorDecisionKind::LookOffer, 0, r.name, plan.pos.x(), plan.pos.y(), plan.eig, plan.yaw);
        if (fresh and e.aff.node_id() != 0)
            std::print("door_concept: [look] aff_door_look_{} OFFERED at ({:.2f},{:.2f}) yaw={:.2f} — EIG {:.3f} nats "
                       "(p_detect {:.2f}, visible {:.2f})\n", r.name, plan.pos.x(), plan.pos.y(), plan.yaw, plan.eig,
                       plan.p_detect, plan.visible_frac);
    }
}

// ONE-MODEL: the per-wall rates and the room's door-count prior are learned from the rooms LTSM remembers (in the shared graph),
// the current room's own memory twin left out. On a room entry and then at most once a second (a slow read: it walks the graph's
// room/wall/object nodes). The current room is excluded by its room_id (the memory twin carries the live room's room_id); a fresh
// room LTSM has not recognised has no twin yet, so nothing is excluded.
void SpecificWorker::refresh_remembered_rooms()
{
    // Run on room entry only (walking room/wall/object nodes on the compute thread).
    if (room_node_id_ == remembered_for_room_) return;
    remembered_for_room_ = room_node_id_;
    remembered_tp_ = std::chrono::steady_clock::now();
    std::optional<std::uint64_t> mine;
    if (const auto room = G->get_node(room_node_id_); room.has_value())
        mine = G->get_attrib_by_name<room_id_att>(room.value());
    remembered_rooms_ = rc::door::memrooms::read_remembered_rooms(*G, mine);
    core_->set_wall_rates(rc::door::memrooms::rates_from_rooms(remembered_rooms_));
}

void SpecificWorker::step_candidate_looks()
{
    if (not G or not fitter_ or room_node_id_ == 0)
        return;
    if (cfg_.exist_one_model)
        refresh_remembered_rooms();
    const auto withdraw = [&](std::uint64_t key, CandidateLook& e, const char* why)
    {
        if (e.aff.node_id() != 0)
        {
            e.aff.remove();
            std::print("door_concept: [look] aff_door_look_place_{} withdrawn — {}\n", key, why);
        }
    };
    if (room_node_id_ != candidate_looks_room_)
    {
        for (auto& [key, e] : candidate_looks_) withdraw(key, e, "the robot is in another room now");
        candidate_looks_.clear();
        candidate_looks_room_ = room_node_id_;
    }
    const std::string room = current_room_name();
    // The core has not taken this room up yet: nothing is known about its candidates, so the question is open.
    if (room.empty() or core_->room_name() != room)
    {
        publish_door_questions(true);
        return;
    }
    const auto sensor = scene_sensor();
    const bool can_plan = fitter_->has_room_polygon() and sensor.complete() and not core_->room_is_proto();
    const rc::door::look::Params prm{.robot_radius_m = 0.5f * cfg_.pragmatic.robot_passage_width_m,
                                     .clutter_prob   = core_->detectors().zed.false_alarm,
                                     .detection_prob = core_->detectors().zed.hit_rate,
                                     .prior_w_m      = cfg_.door_prior_w_m,
                                     .prior_h_m      = cfg_.door_prior_h_m,
                                     .thickness_m    = cfg_.door_thickness_m};
    std::vector<rc::nbv::WallGap> gaps;
    for (const auto& [id, inst] : fitter_->instances())
        if (const auto& s = inst.model.state(); inst.ai2_initialized and not inst.is_bearing_hypothesis)
            gaps.push_back({Eigen::Vector2f(s.ap_cx, s.ap_cy), 0.5f * s.w});
    const auto furniture = can_plan ? rc::nbv::obstacles_excluding(scene_obstacles(), 0) : std::vector<rc::nbv::Obstacle>{};

    // ★A provisional room with no known door is open before its places exist: the drive reads the promotion and this statement separately.
    const bool no_door = std::ranges::none_of(fitter_->instances(), [](const auto& kv) { return not kv.second.is_bearing_hypothesis; });
    bool any_open = core_->room_is_proto() and no_door;

    // ── THE ROOM'S DOOR BELIEF (room-door-belief spec Part A, core/room_door_count.h) ─────────────────────────────────
    // Slots: the room's born doors and its candidates. A wall seed within half a door width of a born door or of another
    // candidate gives its slot to it — the same location, seen; half a door width is the slot's own size (the seeds are
    // one door width apart), not a tuning. Each slot's odds are its own evidence with the per-wall base rate taken out:
    // the room's door-count prior replaces it (spec §3.1).
    const float half_slot = 0.5f * cfg_.door_prior_w_m;
    std::vector<Eigen::Vector2f> door_xy;
    std::vector<rc::door::core::DoorCountPlace> door_slots;
    for (const auto& [id, inst] : fitter_->instances())
        if (not inst.is_bearing_hypothesis)
        {
            const auto& s = inst.model.state();
            door_xy.emplace_back(s.ap_cx, s.ap_cy);
            door_slots.push_back({inst.belief.L() - inst.belief.prior.base_rate, 1.0f});   // Part A: a born door is found, f = 1
        }
    const std::size_t n_doors = door_slots.size();
    const auto taken = [&](const rc::door::core::DoorCore::Candidate& c)
    {
        if (not c.wall_seed) return false;
        if (std::ranges::any_of(door_xy, [&](const Eigen::Vector2f& d) { return (c.xy - d).norm() < half_slot; })) return true;
        return std::ranges::any_of(core_->candidates(), [&](const auto& o)
                                   { return o.room == room and not o.wall_seed and (c.xy - o.xy).norm() < half_slot; });
    };
    std::map<std::uint64_t, std::size_t> slot_of;   // candidate key -> its slot
    for (const auto& c : core_->candidates())
    {
        if (c.room != room or taken(c)) continue;
        const double p = std::clamp(double(core_->candidate_question_p(c)), 0.0, 1.0);   // widest-blob question probability
        slot_of[c.key] = door_slots.size();
        door_slots.push_back({static_cast<float>(std::log(p) - std::log1p(-p)) - c.belief.prior.base_rate, 0.0f});
    }
    // ★FLAGGED (spec §6.3): the initial count prior, geometric on n >= 1 with mean 2, P(N = 0) = 0 (§6.1); the support is
    //  capped at 8 doors (a home's room), or the slot count if smaller. Replaced by memory's counts once ltsm publishes them.
    const int n_max = std::min<int>(8, static_cast<int>(door_slots.size()));
    // One-model: the prior is the remembered rooms' door counts (the geometric mean-2 prior stays as their pseudo-count of one room).
    const auto count_prior = cfg_.exist_one_model
        ? rc::door::core::count_prior_from_rooms(rc::door::memrooms::door_counts(remembered_rooms_), 2.0, std::max(1, n_max))
        : rc::door::core::geometric_count_prior(2.0, std::max(1, n_max));
    const auto post = rc::door::core::room_door_posterior(door_slots, count_prior);

    // THE PRICE OF A LOOK (spec §3.4): VOI = C_miss · P(this look finds a door the drive cannot act on yet), in seconds, against
    // its time: the straight line from the camera over the controller's nominal speed (a lower bound) plus its dwell.
    const double c_miss = cfg_.exist_max_room_s;
    const double hit = core_->detectors().zed.hit_rate;
    std::optional<Eigen::Vector2f> at;
    if (const auto cam = fitter_->camera_in_room(); cam.has_value())
        at = Eigen::Vector2f(static_cast<float>(cam->coeff(0, 3)), static_cast<float>(cam->coeff(1, 3)));
    struct Priced { std::uint64_t key; double voi, cost; bool wall; };
    std::vector<Priced> priced;
    std::set<std::uint64_t> asking;
    // ONE-MODEL: the entities the hypothesis look's questions are made of (a pending candidate, a live door)
    std::vector<rc::door::hlook::Member> hl_members;
    const auto candidate_member = [&](const rc::door::core::DoorCore::Candidate& c, double marg)
    {
        rc::door::hlook::Member m;
        m.name = std::format("place_{}", c.key);
        m.aperture = c.theta.aperture;
        m.leaf = c.theta.leaf;
        m.leaf_born = c.leaf_born;
        // Use the candidate's own belief log-odds (same currency as door members); room-count marginal `marg`
        // only prices looks elsewhere.
        (void) marg;
        const double pm = std::clamp(static_cast<double>(core_->candidate_question_p(c)), 1e-9, 1.0 - 1e-9);   // clamp: the domain of a logit
        m.L = std::log(pm) - std::log1p(-pm);
        if (c.leaf_born)
            m.alts = core_->leaf_alternatives(c);
        else   // a place with no leaf belief: the birth prior's open share (as candidate_lidar reads it)
            m.leaf.phi = std::acos(std::clamp(1.0f - std::clamp(cfg_.ricoh_birth_p_open, 0.0f, 1.0f), -1.0f, 1.0f));
        return m;
    };

    for (const auto& c : core_->candidates())
    {
        const auto si = slot_of.find(c.key);
        if (c.room != room or si == slot_of.end())
            continue;
        if (cfg_.exist_one_model)   // producer (3) is replaced by the hypothesis look: this candidate is a member of its questions
        {
            hl_members.push_back(candidate_member(c, post.marg[si->second]));
            continue;
        }
        if (not can_plan)     // a provisional room, or no camera model yet: the question stands, no look is offered
        {
            any_open = true;
            continue;
        }
        const auto [it, fresh] = candidate_looks_.try_emplace(c.key);
        auto& e = it->second;
        if (fresh)
            e.aff.init(G, room_node_id_, std::format("door_look_place_{}", c.key), "door");
        if (const auto aid = e.aff.node_id(); aid != 0)
            e.aff.on_node_modified(aid);
        using S = rc::ObjectAffordance::State;
        asking.insert(c.key);   // keeps its entry (the tried sites are remembered) whatever the price says
        if (e.aff.state() == S::executing)      // the controller holds it: the site stands until the claim ends
        {
            any_open = true;
            e.aff.hold_offered();
            continue;
        }
        if ((e.aff.state() == S::satisfied or e.aff.state() == S::aborted) and e.site.has_value())
        {   // arrived or handed back: this site is spent, whichever it was
            core_->mark_candidate_site_tried(c, e.tried, Eigen::Vector2f(e.site->x_m, e.site->y_m));
            e.site.reset();
        }
        const auto adds_a_view = [&](const Eigen::Vector2f& q) { return core_->candidate_view_is_new(c, q) and core_->candidate_site_untried(c, e.tried, q); };
        if (e.site.has_value() and not adds_a_view(Eigen::Vector2f(e.site->x_m, e.site->y_m)))
            e.site.reset();                     // it got the view on the way, or the ledger moved
        if (not e.site.has_value())
        {
            rc::door::IdentityRow r;
            r.room = room; r.name = std::format("place_{}", c.key); r.xy = c.xy;
            const std::function<bool(const Eigen::Vector2f&)> admissible = adds_a_view;
            // the standpoint: p_detect · EIG(p) is maximised by the same standpoint whatever p is (EIG(p) is one number per place)
            const auto plan = rc::door::look::plan(r, static_cast<float>(post.marg[si->second]), fitter_->room_polygon(), sensor, furniture, gaps, prm, &admissible);
            if (not plan.valid)                 // no standpoint adds a view: this candidate has told everything it can
            {
                if (e.aff.node_id() != 0) withdraw(c.key, e, "no standpoint adds a view");
                if (not std::exchange(e.exhausted, true))
                    std::print("door_concept: [look] place_{} at ({:.2f},{:.2f}) stays not born: {} view(s), L={:+.2f}, no standpoint adds a view\n",
                               c.key, c.xy.x(), c.xy.y(), c.belief.ledger.views().size(), c.belief.L());
                continue;
            }
            rc::AffordanceTarget tgt;
            tgt.x_m = plan.pos.x(); tgt.y_m = plan.pos.y(); tgt.yaw_rad = plan.yaw;
            tgt.gain = plan.eig; tgt.valid = true;
            tgt.standoff_min_m = plan.band_near_m; tgt.standoff_max_m = plan.band_far_m;
            tgt.framing_fill = rc::nbv::framing_fill(sensor);
            e.site = tgt;
            e.p_detect = plan.p_detect;
            e.exhausted = false;
        }
        const double voi = rc::door::core::look_value_s(c_miss, post.marg[si->second], door_slots[si->second].found, hit, e.p_detect);
        const double dist = at.has_value() ? double((Eigen::Vector2f(e.site->x_m, e.site->y_m) - *at).norm()) : 0.0;
        priced.push_back({c.key, voi, dist / std::max(1e-3, double(cfg_.exist_look_speed_mps)) + double(cfg_.exist_look_dwell_s), c.wall_seed});
    }

    if (cfg_.exist_one_model)
    {
        for (const auto& [id, inst] : fitter_->instances())
        {
            if (inst.is_bearing_hypothesis or not inst.ai2_initialized) continue;
            rc::door::hlook::Member m;
            m.name = inst.node_name; m.aperture = inst.aperture; m.leaf = inst.leaf; m.L = inst.belief.L();
            if (const auto origin = core_->door_origin(id); origin != 0) m.key_name = std::format("place_{}", origin);   // the question the candidate was carries on under its identity
            m.restored_unseen = rc::door::restored_unseen(inst);
            hl_members.push_back(std::move(m));
        }
        const std::set<std::string> open_cands = [&]
        {
            std::set<std::string> s;
            for (const auto& c : core_->candidates())
                if (c.room == room and core_->candidate_is_open(c)) s.insert(std::format("place_{}", c.key));
            return s;
        }();
        const std::function<bool(const rc::door::hlook::Member&)> undecided = [&](const rc::door::hlook::Member& m)
        { return m.name.starts_with("place_") ? open_cands.contains(m.name) : m.restored_unseen; };
        std::vector<std::pair<std::string, std::string>> competing;   // the core's competition graph, by member name
        {
            std::map<std::uint64_t, std::string> door_name;
            for (const auto& [id, inst] : fitter_->instances()) door_name[id] = inst.node_name;
            const auto name_of = [&](const rc::door::core::DoorCore::NodeRef& n) -> std::string
            {
                if (n.first == 'c') return std::format("place_{}", n.second);
                const auto it = door_name.find(n.second);
                return it != door_name.end() ? it->second : std::string{};
            };
            for (const auto& [a, b] : core_->competing())
                if (const auto na = name_of(a), nb = name_of(b); not na.empty() and not nb.empty()) competing.emplace_back(na, nb);
        }
        any_open = step_hypothesis_looks(hl_members, competing, undecided, sensor, furniture, can_plan) or any_open;
    }

    // A look is offered iff it pays (VOI > its time). Among the wall slots only the best-paying one holds a node: a room's walls are
    // many places, one affordance at a time keeps the graph quiet.
    std::optional<std::uint64_t> best_wall;
    double best_wall_margin = 0.0;
    for (const auto& q : priced)
        if (q.wall and q.voi - q.cost > best_wall_margin) { best_wall_margin = q.voi - q.cost; best_wall = q.key; }
    wall_look_key_ = best_wall.value_or(0);
    const Priced* best = nullptr;
    for (const auto& q : priced)
    {
        auto& e = candidate_looks_.at(q.key);
        const bool pays = q.voi > q.cost;
        if (pays and (best == nullptr or q.voi - q.cost > best->voi - best->cost)) best = &q;
        if (not pays or (q.wall and q.key != wall_look_key_))
        {
            if (e.aff.node_id() != 0) e.aff.remove();
            any_open = any_open or pays;
            continue;
        }
        if (e.aff.node_id() == 0)
            std::print("door_concept: [look] aff_door_look_place_{} OFFERED at ({:.2f},{:.2f}) yaw={:.2f} — P(door) {:.2f} in the room's belief, "
                       "worth {:.0f} s against {:.0f} s (p_detect {:.2f})\n", q.key, e.site->x_m, e.site->y_m, e.site->yaw_rad,
                       post.marg[slot_of.at(q.key)], q.voi, q.cost, e.p_detect);
        e.aff.update(*e.site);
        any_open = true;
    }
    for (auto it = candidate_looks_.begin(); it != candidate_looks_.end();)
    {
        if (asking.contains(it->first)) { ++it; continue; }
        withdraw(it->first, it->second, "the question is answered (born or refused)");
        it = candidate_looks_.erase(it);
    }
    if (std::abs(post.p_more - room_p_more_logged_) > 0.05 or any_open != room_open_logged_)   // ★log cadence only, decides nothing
    {
        room_p_more_logged_ = post.p_more;
        room_open_logged_ = any_open;
        std::print("door_concept: [room-doors] '{}': P(a door not found yet) {:.3f} over {} slot(s) ({} door(s) found); best look {} — questions {}\n",
                   room, post.p_more, door_slots.size(), n_doors,
                   best != nullptr ? std::format("place_{} worth {:.0f} s against {:.0f} s", best->key, best->voi, best->cost) : std::string("none pays"),
                   any_open ? "open" : "settled");
    }
    publish_door_questions(any_open);
}

// ─── THE HYPOTHESIS LOOK (one-model, spec §4; door_hypothesis_look.h) ────────────────────────────────────────────────────
// One affordance per open question, at the pose of largest expected information gain about WHICH hypothesis holds; the controller
// ranks them by gain minus travel (AffordanceManager), so a question the look cannot help (gain ~ 0) is outranked by itself.
// Run at the look step's own rate (every cycle): the room's poses are a 0.6 m grid with 8 headings (~350 for a 20 m2 room); the time is logged.
bool SpecificWorker::step_hypothesis_looks(std::span<const rc::door::hlook::Member> members,
                                           std::span<const std::pair<std::string, std::string>> competing,
                                           const std::function<bool(const rc::door::hlook::Member&)>& undecided,
                                           const rc::nbv::Sensor& sensor, std::span<const rc::nbv::Obstacle> furniture, bool can_plan)
{
    namespace hl = rc::door::hlook;
    if (room_node_id_ != hyp_looks_room_)
    {
        for (auto& [k, e] : hyp_looks_) if (e.aff.node_id() != 0) e.aff.remove();
        hyp_looks_.clear();
        hyp_looks_room_ = room_node_id_;
    }
    const auto questions = hl::questions_from(members, competing, undecided);
    std::set<std::string> asking;
    bool standing = false;
    const auto withdraw = [&](const std::string& key, HypLook& e, const char* why)
    {
        if (e.aff.node_id() != 0)
        {
            e.aff.remove();
            std::print("door_concept: [look] aff_door_look_q_{} withdrawn — {}\n", key, why);
        }
    };
    if (not can_plan)
    {
        for (const auto& q : questions) standing = standing or not hl::settled(q);
        for (auto& [k, e] : hyp_looks_) e.aff.hold_offered();   // no camera model / polygon this cycle is not a withdrawal
        return standing;
    }
    const auto& polygon = fitter_->room_polygon();
    const float radius = 0.5f * cfg_.pragmatic.robot_passage_width_m;
    const hl::Model model{sensor, polygon, furniture, core_->detectors().zed, core_->detectors().lidar, std::max(1e-3f, cfg_.door_thickness_m), radius};
    const auto poses = hl::room_poses(polygon, furniture, radius);
    // Match each question to its existing entry by key or by reference aperture slot so tried sites and the
    // affordance node survive key changes (candidate birth or pair changes).
    const auto reference_of = [](const hl::Question& q) -> std::optional<rc::door::Aperture>
    {
        const auto heaviest = std::ranges::max_element(q.hyps, {}, [](const hl::Hyp& h) { return h.apertures.empty() ? -1.0 : h.w; });
        if (heaviest != q.hyps.end() and not heaviest->apertures.empty()) return heaviest->apertures[0];
        return std::nullopt;
    };
    std::vector<std::pair<std::string, rc::door::Aperture>> existing, asked;
    std::vector<const hl::Question*> open_qs;
    for (const auto& [k, e] : hyp_looks_) existing.emplace_back(k, e.ref);
    for (const auto& q : questions)
    {
        if (hl::settled(q)) continue;
        open_qs.push_back(&q);
        asked.emplace_back(q.key, reference_of(q).value_or(rc::door::Aperture{}));
    }
    const std::vector<std::string> entry_key = hl::resolve_keys(existing, asked);
    double table_budget = hl::kTableBudgetCells;   // ONE budget for the cycle, shared by every question (a per-question one left the total uncapped)
    for (std::size_t qi = 0; qi < open_qs.size(); ++qi)
    {
        const auto& q = *open_qs[qi];
        standing = true;
        const auto [it, fresh] = hyp_looks_.try_emplace(entry_key[qi]);
        auto& e = it->second;
        if (fresh)
            e.aff.init(G, room_node_id_, "door_look_q_" + q.key, "door");
        if (const auto aid = e.aff.node_id(); aid != 0)
            e.aff.on_node_modified(aid);
        asking.insert(entry_key[qi]);
        using S = rc::ObjectAffordance::State;
        if (e.aff.state() == S::executing) { e.aff.hold_offered(); continue; }   // the controller holds it: the pose stands until the claim ends
        // the first aperture of the heaviest hypothesis is the ledger's reference for "is this a new view"
        if (const auto ref = reference_of(q); ref.has_value()) e.ref = *ref;
        const auto view_r = [&] { return 0.5f * std::hypot(e.ref.w, e.ref.h); };
        if ((e.aff.state() == S::satisfied or e.aff.state() == S::aborted) and e.site.has_value())
        {   // arrived or handed back: this site is spent, whichever it was
            e.tried.observe(Eigen::Vector2f(e.site->x_m, e.site->y_m), e.ref.centre_xy(), e.ref.across_u(), view_r(), 0.0f, 0);
            e.site.reset();
        }
        std::vector<hl::Pose> admissible;   // a pose that adds no view buys nothing: the ledger pools it with a view already taken
        admissible.reserve(poses.size());
        for (const auto& p : poses)
            if (e.tried.find_view(p.xy, e.ref.centre_xy(), e.ref.across_u(), view_r(), 0.0f, 0) == rc::door::core::ViewLedger::npos) admissible.push_back(p);
        const auto t0 = std::chrono::steady_clock::now();
        // the pose last published is HELD while it is among the admissible ones: it moves only to a pose with a larger EIG under the current weights
        const hl::Pose held{e.site.has_value() ? Eigen::Vector2f(e.site->x_m, e.site->y_m) : Eigen::Vector2f::Zero(), e.site.has_value() ? e.site->yaw_rad : 0.f};
        const hl::Best best = hl::best_look(q, admissible, model, &e.cache, e.site.has_value() ? &held : nullptr, &table_budget);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        hyp_look_ms_sum_ += ms; hyp_look_ms_max_ = std::max(hyp_look_ms_max_, ms); hyp_look_hits_ += e.cache.hit ? 1 : 0;
        if (++hyp_look_n_ % 100 == 0)   // ★log cadence only, decides nothing
        {
            std::print("door_concept: [look] best_look {:.2f} ms mean, {:.2f} ms max over {} evaluations ({} reused the outcome tables; {} poses)\n",
                       hyp_look_ms_sum_ / hyp_look_n_, hyp_look_ms_max_, hyp_look_n_, hyp_look_hits_, admissible.size());
        }
        if (not best.valid or not (best.eig_nats > 0.0))   // nothing any reachable pose could tell: no look to offer
        {
            withdraw(q.key, e, "no pose can tell the hypotheses apart");
            continue;
        }
        rc::AffordanceTarget tgt;
        tgt.x_m = best.pose.xy.x(); tgt.y_m = best.pose.xy.y(); tgt.yaw_rad = best.pose.yaw;
        tgt.gain = static_cast<float>(best.eig_nats); tgt.valid = true;
        tgt.framing_fill = rc::nbv::framing_fill(sensor);
        const bool was_offered = e.aff.node_id() != 0;
        e.site = tgt;
        e.aff.update(tgt);
        if (not was_offered and e.aff.node_id() != 0)
        {
            decision_log_.record(rc::door::DoorDecisionKind::LookOffer, 0, q.key, best.pose.xy.x(), best.pose.xy.y(), static_cast<float>(best.eig_nats), best.pose.yaw);
            std::print("door_concept: [look] aff_door_look_q_{} OFFERED at ({:.2f},{:.2f}) yaw={:.2f} — EIG {:.3f} nats over {} hypotheses\n",
                       q.key, best.pose.xy.x(), best.pose.xy.y(), best.pose.yaw, best.eig_nats, q.hyps.size());
        }
    }
    // Never remove an affordance node while the controller is executing it; hold unasked executing entries until completion.
    std::vector<std::string> all_keys, kept(asking.begin(), asking.end());
    for (const auto& [k, e] : hyp_looks_) all_keys.push_back(k);
    const std::function<bool(const std::string&)> is_executing = [&](const std::string& k) { return hyp_looks_.at(k).aff.state() == rc::ObjectAffordance::State::executing; };
    for (const auto& k : hl::to_withdraw(all_keys, kept, is_executing))
    {
        withdraw(k, hyp_looks_.at(k), "the question is settled");
        hyp_looks_.erase(k);
    }
    for (const auto& k : all_keys)
        if (not asking.contains(k) and hyp_looks_.contains(k)) hyp_looks_.at(k).aff.hold_offered();   // executing and unasked: held until the claim ends
    return standing;
}

// A promoted room with no known door is unfinished: the robot got here, and a room with no way out is very unlikely. Each wall is asked,
// a place per door width; the existing belief answers: a good mask makes the door, an empty view closes the place, MaxRoomS bounds it.
void SpecificWorker::step_wall_hypotheses()
{
    if (not G or not fitter_ or room_node_id_ == 0) return;
    const std::string room = current_room_name();
    if (room.empty() or core_->room_name() != room or core_->room_is_proto() or not fitter_->has_room_polygon()) return;
    // Seed wall slots once per promoted room and keep them while doors stand so the room-level door-count
    // posterior operates over one fixed slot set (found doors take their slot in step_candidate_looks).
    if (wall_seeded_room_ == room_node_id_) return;
    wall_seeded_room_ = room_node_id_;
    const auto& poly = fitter_->room_polygon();
    int seeded = 0;
    for (std::size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++)
    {
        const Eigen::Vector2f e = poly[i] - poly[j];
        const int n = static_cast<int>(e.norm() / cfg_.door_prior_w_m);
        for (int k = 0; k < n; ++k)
            seeded += core_->hypothesise_place(room, poly[j] + e * ((static_cast<float>(k) + 0.5f) / static_cast<float>(n)), true) ? 1 : 0;
    }
    std::print("door_concept: [look] '{}' is promoted: {} place(s) along its walls are its door slots\n", room, seeded);
}

void SpecificWorker::step_doorway_hypotheses()
{
    if (not G or room_node_id_ == 0) return;
    if (room_node_id_ != doorway_seeded_room_) { doorway_seeded_.clear(); doorway_seeded_room_ = room_node_id_; }
    const auto n = G->get_node("room_doorways");
    if (not n.has_value() or G->get_attrib_by_name<parent_att>(n.value()).value_or(0) != room_node_id_) return;
    const auto xs = G->get_attrib_by_name<delimiting_polygon_x_att>(n.value());
    const auto ys = G->get_attrib_by_name<delimiting_polygon_y_att>(n.value());
    if (not xs.has_value() or not ys.has_value() or xs->get().size() != ys->get().size()) return;
    const std::string room = current_room_name();
    for (std::size_t i = 0; i + 1 < xs->get().size(); i += 2)
    {
        const Eigen::Vector2f m(0.5f * (xs->get()[i] + xs->get()[i + 1]), 0.5f * (ys->get()[i] + ys->get()[i + 1]));
        const std::pair<int, int> key{static_cast<int>(std::lround(m.x() * 10.f)), static_cast<int>(std::lround(m.y() * 10.f))};
        if (not doorway_seeded_.contains(key) and core_->hypothesise_place(room, m))
        {
            doorway_seeded_.insert(key);
            std::print("door_concept: [look] the outline of '{}' hypothesises a door at ({:.2f},{:.2f})\n", room, m.x(), m.y());
        }
    }
}

void SpecificWorker::publish_door_questions(bool open)
{
    const std::string state = open ? "open" : "settled";
    if (door_questions_room_ == room_node_id_ and door_questions_state_ == state and G->has_node("door_questions"))
        return;
    auto node = G->get_node("door_questions");
    if (not node.has_value())
    {
        DSR::Node n;
        n.type("metaconcept");
        n.name("door_questions");
        G->add_or_modify_attrib_local<object_subtype_att>(n, std::string("door_questions"));
        G->add_or_modify_attrib_local<state_att>(n, state);
        G->add_or_modify_attrib_local<parent_att>(n, room_node_id_);
        G->add_or_modify_attrib_local<level_att>(n, 4);
        G->add_or_modify_attrib_local<pos_x_att>(n, 360.f);
        G->add_or_modify_attrib_local<pos_y_att>(n, 240.f);
        if (not G->insert_node(n).has_value())
            return;
    }
    else
    {
        G->add_or_modify_attrib_local<state_att>(node.value(), state);
        G->add_or_modify_attrib_local<parent_att>(node.value(), room_node_id_);
        if (not G->update_node(node.value()))
            return;
    }
    door_questions_room_ = room_node_id_;
    door_questions_state_ = state;
    std::print("door_concept: [look] door questions of room node {}: {}\n", room_node_id_, state);
}
