// RoomSceneGraph proto-room lifecycle: crossing detection, recall matching, rearming, and proto CSV logging.
#include "room_scene_graph.h"
#include "room_scene_graph_internal.h"
#include "door_crossing.h"
#include "entry_reloc.h"
#include "proto_mouth.h"
#include "../../common/room_transition/door_face.h"
#include "../../common/room_transition/exit_fact.h"
#include "../../common/graph_provenance/creation_stamp.h"
#include "../../common/status_stream/status_sink.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <format>
#include <fstream>
#include <locale>
#include <print>
#include <ranges>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <vector>
#include <QDateTime>
#include <QString>
#include <QtCore/qdebug.h>

namespace rc
{
using namespace room_sg_detail;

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
}  // namespace

///////////////////////////////////////////////////////////////////////////////
// PROTO-ROOM — see the declaration in room_scene_graph.h and door_crossing.h for the model.
std::uint64_t RoomSceneGraph::room_of_node(std::uint64_t id) const
{
    for (int hop = 0; hop < 8 and id != 0; ++hop)
    {
        const auto n = G_->get_node_info(id);
        if (not n.has_value()) return 0;
        if (n->type() == "room") return id;
        std::uint64_t up = 0;
        for (const auto& e : G_->get_edges_to_id(id))
            if (e.type() == "RT") { up = e.from(); break; }
        id = up;
    }
    return 0;
}

// Link 5: reap rooms archived by ltsm (`exit` OLD_ROOM -> NEW_ROOM, exit_fact.h). Delete this
// agent's wall, floor, and room nodes only once no foreign nodes remain in the RT subtree (foreign
// owners depend on the RT chain to identify their room). Delete deepest first, room last.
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
                const auto c = G_->get_node_info(e.to());
                if (not c.has_value() or c->type() == "robot" or c->type() == "root") continue;
                if (c->type() != "wall" and c->type() != "floor")
                {
                    foreign = true;
                    // Log once per change which foreign node prevents reaping this archived room.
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
        const std::string name = G_->has_node(room) ? G_->get_node(room)->name() : std::string("<gone>");
        if (G_->delete_node(room))
            std::println("[room] {} deleted with its {} wall/floor node(s): archived by ltsm (link 4), nothing else under it",
                         name, ours.size());
    }
}

// True while a crossing of one of this room's doors is under way: link 0 (`interacting` robot -> door)
// or link 1 (`exit` on the door), see exit_fact.h.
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
    // Crossings out of unpromoted rooms are still handled: the switch keys on link 1 (`exit`), not pose
    // geometry, and uses the published free-space ring as the room outline when no derived polygon exists.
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

    // Use the localiser's own estimate rather than the published pose, whose clamp inflates sigma with
    // publication backlog and would distort crossing probabilities.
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
    // Only doors whose RT chain hangs from this room can take the robot out of it.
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
    // Weight rival belief once the body's front reaches the doorway mouth, across all apertures of this room.
    room_concept_->set_outside_prob(p_in_doorway);
    row.n_apert = static_cast<int>(apertures.size());

    // Room switch triggers solely on link 1 (`exit` ROBOT -> OLD_FACE, exit_fact.h), not on room-frame
    // geometry or passage probability thresholds.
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
    for (const auto& r : G_->get_nodes_info_by_type("room"))
        if (const std::string_view nm = r.name(); nm.starts_with("room_"))
        {
            std::uint64_t v = 0;
            const auto digits = nm.substr(5);
            if (std::from_chars(digits.data(), digits.data() + digits.size(), v).ec == std::errc{})
                k = std::max(k, v);
        }
    // Also stay above the persisted high-water mark so new room names never collide with rooms archived in ltsm memory.
    k = std::max(k, room_name_hwm());
    ++k;
    std::string name = "room_" + std::to_string(k);
    // If the controller predicted a remembered room (link 1 room_id != 0), re-create it with its remembered
    // name, frame, and outline from the recall under the door, provided the name is free in the live graph.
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
        for (const auto& r : G_->get_nodes_info_by_type("room")) taken = taken or r.name() == recall->name;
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
    // Publish the doorway mouth pose on the proto node itself (translation, rotation, 6x6 covariance) in the
    // old room's published frame (write_mouth composes internal `best` with T_pub_int_). Stored as node
    // attributes rather than a room-to-room RT edge to avoid closing a loop in the RT tree; survives promotion
    // so ltsm can compute T(new<-old) = inverse(mouth). See proto_mouth.h.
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
    // When STARTUP_PROTO_ENABLED is set, re-arm the start-up survey for the new room while leaving the
    // previous room's node, polygon, and walls untouched. The fallback below is for runs without start-up proto.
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
                      // gauge_* = T_pub_int_ (internal -> published, constant except on `reanchor` rows);
                      // fs_* = last published confirmed-free-space ring; plan_* = explorer's last decision (published frame).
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
        // Doorway attachment: orient each door face so +y points into its own room (tested half_w along +y).
        // The two faces of one doorway are a half-turn apart, giving T_int_recall = F_live * R_pi * F_mem^-1.
        const float half_w = 0.5f * (ap.b - ap.a).norm();
        // F_live: the live door node's pose in the current room (its RT chain), in the INTERNAL frame.
        const auto rn = G_->get_node_info(dsr_room_id_);
        if (not rn.has_value()) continue;
        auto ie = G_->get_inner_eigen_api();   // fresh instance: empty ts==0 cache, nothing to go stale
        // Prefer door_concept's robot-frame anchor `<door>@robot` so the robot's pose estimate cancels out
        // of placement (room <- robot <- anchor); fall back to the door node when absent.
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
        // Log all placement factors for this recall.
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
    // Exclude left rooms from the new room's free-space map (internal frame, read before begin_room_estimation
    // clears it) so returns seen back through the doorway are not promoted as floor.
    // FLAGGED (geometric contradiction, MAP of inside vs outside): drop any left outline (including the one
    // just left) that contains most of the robot's position posterior, since rooms do not overlap and excluding
    // the floor under the robot would blind the raster.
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
    // Re-hang intentions on the new room and release any claim from the old room immediately: the manager
    // does not republish while claimed, and a held claim points into the left room's frame.
    for (const char* intention : kOwnIntentions)
        if (auto n = G_->get_node(intention); n.has_value())
        {
            G_->add_or_modify_attrib_local<parent_att>(n.value(), new_room_id);
            G_->update_node(n.value());
            if (not G_->get_edge(new_room_id, n->id(), "has_intention").has_value())
                G_->insert_or_assign_edge(DSR::Edge::create<has_intention_edge_type>(new_room_id, n->id()));
        }
    affordance_manager_.release_execution_claim(G_);
    // First afford_room in a new room targets its centre (dsr_update_entry_relocalisation); disabled on recalled rooms.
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
    // Hand the crossed opening (internal frame) to the localiser for every crossing (new or recalled),
    // after begin_room_estimation which clears it. Seeds rc::reloc::seated_doors until door_concept publishes
    // its face, filters through-door returns for tracking and free-space, and anchors the relocaliser prior.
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
}  // namespace rc
