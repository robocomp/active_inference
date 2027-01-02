#include "world_digest.h"

#include <chrono>
#include <cmath>
#include <ctime>
#include <format>
#include <numbers>
#include <ranges>

#include "../../common/interaction_anchor/interaction_anchor.h"
#include "../../common/room_resolve/room_resolve.h"
#include "../../common/world_query/door_query.h"
#include "approach.h"
#include "controller_facts.h"
#include "room_centre.h"

namespace rc::chat
{

namespace
{
constexpr double kRad2Deg = 180.0 / std::numbers::pi;

// door_concept's affordance protocol (affordance_manager.h decode_protocol_state): pending and not active = offered,
// both = executing, neither = completed. Mirrors the controller's DoorPassage::state_of.
std::string aff_state(DSR::DSRGraph& G, const std::string& name)
{
    const auto n = G.get_node(name);
    if (not n.has_value()) return "absent";
    const bool a = G.get_attrib_by_name<active_att>(n.value()).value_or(false);
    const bool p = G.get_attrib_by_name<epistemic_pending_att>(n.value()).value_or(false);
    if (p and not a) return "offered";
    if (p and a) return "executing";
    if (not p and not a) return "completed";
    return "active";
}

// bearing_words: object_facts.h (doors and objects say directions with the same words).

std::string clock_now()
{
    const auto t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm tmv{};
    localtime_r(&t, &tmv);
    return std::format("{:02}:{:02}:{:02}", tmv.tm_hour, tmv.tm_min, tmv.tm_sec);
}
}   // namespace

WorldDigest::WorldDigest(std::shared_ptr<DSR::DSRGraph> G, std::string robot_frame, int objects_nearest)
    : G_(std::move(G)), robot_frame_(std::move(robot_frame)), objects_nearest_(objects_nearest) {}

Digest WorldDigest::build(DSR::InnerEigenAPI& inner, bool controller_present, const IntentionStatus& intention,
                          const std::optional<std::string>& today, const HumanFacts& human) const
{
    Digest d;
    auto& G = *G_;
    d.facts.controller_present = controller_present;
    std::string s;
    s += std::format("time: {}\n", clock_now());
    // Worded as what it means for commands, not as an agent's status: "controller: running" read as the whole agents
    // answer and stopped agents() being called (check_llm_tools.py "which agent is degraded", 2026-10-18).
    s += std::format("can move: {}\n", controller_present ? "yes" : "NO (the motion controller is not running)");

    // ── rooms ──
    std::uint64_t room_id = 0;
    if (const auto r = rc::room::current_room(G); r.has_value()) room_id = *r;
    std::string room_name;
    if (room_id != 0)
        if (const auto rn = G.get_node_info(room_id); rn.has_value()) room_name = rn->name();
    d.facts.room = room_name;
    d.room_id = room_id;
    std::string others;
    for (const auto& r : G.get_nodes_info_by_type("room"))
    {
        if (r.id() == room_id) continue;
        others += (others.empty() ? "" : ", ") + r.name() + (rc::room::is_proto(G, r.id()) ? " (provisional)" : "");
    }
    s += std::format("current room: {}\n", room_name.empty() ? std::string("unknown") : room_name);
    s += std::format("other rooms in the live map: {}\n", others.empty() ? std::string("none") : others);
    // ── room centres (room_centre.h): "go to the centre of the room" is a go_to pose the model can copy ──
    for (const auto& r : G.get_nodes_by_type("room"))
    {
        const auto px = G.get_attrib_by_name<delimiting_polygon_x_att>(r);
        const auto py = G.get_attrib_by_name<delimiting_polygon_y_att>(r);
        if (not px.has_value() or not py.has_value()) continue;
        const auto& xs = px.value().get();
        const auto& ys = py.value().get();
        std::vector<rc::chat::P2> poly;
        for (std::size_t i = 0; i < std::min(xs.size(), ys.size()); ++i) poly.push_back({xs[i], ys[i]});
        if (const auto c = rc::chat::room_centre(poly); c.has_value()) s += rc::chat::room_centre_line(r.name(), *c) + "\n";
    }

    // ── robot pose in the room frame ──
    if (not room_name.empty())
    {
        if (const auto T = inner.get_transformation_matrix(room_name, robot_frame_); T.has_value())
        {
            const auto& M = T->matrix();
            const double yaw = std::atan2(M(1, 0), M(0, 0)) * kRad2Deg;
            s += std::format("robot pose in {}: x={:.2f} m, y={:.2f} m, yaw={:.0f} deg\n", room_name,
                             T->translation().x(), T->translation().y(), yaw);
            d.has_pose = true;
            d.pose_x = T->translation().x();
            d.pose_y = T->translation().y();
            d.pose_yaw_deg = yaw;
        }
        else s += "robot pose: unknown (no transform room -> robot)\n";
    }
    else s += "robot pose: unknown (no current room)\n";
    // ── the robot's measured motion (robot_concept: odometry on the robot node, Shadow) ──
    // The controller moves the robot on its own (exploring, a mission, a joystick), so "no command from this chat"
    // is not "standing still": without this the model said it was not moving while it was (live 2026-10-18).
    {
        const auto robots = G.get_nodes_by_type("robot");
        const auto adv = robots.empty() ? std::nullopt : G.get_attrib_by_name<robot_current_advance_speed_att>(robots.front());
        if (adv.has_value())
        {
            const auto& rn = robots.front();
            const std::uint64_t ts = G.get_attrib_by_name<robot_current_speed_timestamp_att>(rn).value_or(0);
            const auto now = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::system_clock::now().time_since_epoch()).count());
            s += motion_line(*adv, G.get_attrib_by_name<robot_current_side_speed_att>(rn).value_or(0.f),
                             G.get_attrib_by_name<robot_current_angular_speed_att>(rn).value_or(0.f),
                             ts != 0 and now > ts ? now - ts : 0) + "\n";
        }
        else s += "robot motion now: unknown (no odometry on the robot node)\n";
    }
    // ── what the controller is executing (controller_facts.h has the why) ──
    {
        std::optional<TargetFact> target;
        for (const auto& a : G.get_nodes_by_type("affordance"))
        {
            if (not G.get_attrib_by_name<active_att>(a).value_or(false) or
                not G.get_attrib_by_name<epistemic_pending_att>(a).value_or(false))
                continue;   // not Executing
            target = TargetFact{.affordance = a.name()};
            // The goal: the consumer's claim edge when it carries one, else the producer's proposal. Room frame.
            std::optional<float> gx, gy;
            for (const auto& e : G.get_edges_to_id(a.id()))
                if (e.type() == "executing")
                {
                    gx = G.get_attrib_by_name<executing_target_x_m_att>(e);
                    gy = G.get_attrib_by_name<executing_target_y_m_att>(e);
                }
            if (not gx.has_value() or not gy.has_value())
            {
                gx = G.get_attrib_by_name<epistemic_target_x_m_att>(a);
                gy = G.get_attrib_by_name<epistemic_target_y_m_att>(a);
            }
            if (gx.has_value() and gy.has_value() and not room_name.empty())
                if (const auto T = inner.get_transformation_matrix(robot_frame_, room_name); T.has_value())
                {
                    const Eigen::Vector3d p = *T * Eigen::Vector3d(*gx, *gy, 0.0);   // body frame: x right, y forward
                    target->dist_m = std::hypot(p.x(), p.y());
                    target->bearing_deg = std::atan2(-p.x(), p.y()) * kRad2Deg;
                }
            break;   // one consumer claims at most one affordance (affordance_manager.h INV-6)
        }
        s += target_line(target) + "\n";
    }

    // ── doors of the current room ──
    if (room_id != 0)
    {
        d.facts.doors = rc::world::doors_of_room(G, room_id);
        d.facts.nearest_door = rc::world::nearest_door(G, inner, room_name, robot_frame_);
    }
    // recall_<room> metaconcepts: parent = the door behind which that room is remembered.
    std::vector<std::pair<std::string, std::string>> recalls;   // (door, room)
    for (const auto& n : G.get_nodes_by_type("metaconcept"))
    {
        if (not n.name().starts_with("recall_")) continue;
        const auto parent = G.get_attrib_by_name<parent_att>(n);
        if (not parent.has_value()) continue;
        if (const auto door = G.get_node_info(parent.value()); door.has_value())
            recalls.emplace_back(door->name(), n.name().substr(7));
    }

    s += std::format("doors of the current room ({}):\n", d.facts.doors.size());
    if (d.facts.doors.empty()) s += "  none known\n";
    for (const auto& door : d.facts.doors)
    {
        std::string line = "  - " + door + ":";
        if (const auto T = inner.get_transformation_matrix(robot_frame_, door); T.has_value())
        {
            const double x = T->translation().x(), y = T->translation().y();
            const double dist = std::hypot(x, y);
            const double bearing = std::atan2(-x, y) * kRad2Deg;   // 0 = ahead (+y), + = left
            line += std::format(" {:.1f} m away, bearing {:+.0f} deg ({})", dist, bearing, bearing_words(bearing));
            // tape_e2e19: with door_24 at bearing +177 the chat said "I am already facing door_24", and the cross from
            // there stalled (the passage does not turn the robot to the door). The turn that faces it, always written,
            // so the planner can put it first and the chat can read whether the robot faces it.
            line += std::format(", to face it: move turn_deg={:+.0f}deg", bearing);
        }
        else line += " position unknown";
        if (const auto dn = G.get_node(door); dn.has_value())
        {
            if (const auto p = G.get_attrib_by_name<door_open_prob_att>(dn.value()); p.has_value())
                line += std::format(", P(open)={:.2f}", p.value());
            else line += ", P(open)=unknown";
        }
        const std::string a_app = aff_state(G, "aff_" + door + "_approach"), a_open = aff_state(G, "aff_" + door + "_open"),
                          a_cross = aff_state(G, "aff_" + door + "_cross");
        line += std::format(", affordances: approach={} open={} cross={}", a_app, a_open, a_cross);
        // chat_e2e19: a door restored from memory and not seen yet offers only its approach (door_concept keeps open and
        // cross × P(exists) until it is seen), and the planner read open=absent as "cannot pass" and went round through
        // another room. `cross` of it still works: the passage starts with the approach, which sees the door.
        if (a_app == "offered" and a_open == "absent" and a_cross == "absent")
            line += " (not seen yet: `cross` it anyway, it approaches first; open and cross are offered once it is seen)";
        for (const auto& [rd, rr] : recalls)
            if (rd == door) line += ", leads to: remembered " + rr;   // not "behind it": that word is the bearing's
        if (d.facts.nearest_door.has_value() and *d.facts.nearest_door == door) line += " [nearest]";
        s += line + "\n";
    }
    std::string rem;
    for (const auto& [rd, rr] : recalls) rem += (rem.empty() ? "" : "; ") + rr + " (behind " + rd + ")";
    s += std::format("remembered rooms (not in the live map, known from memory): {}\n", rem.empty() ? std::string("none") : rem);

    // ── objects (object_facts.h): every concept agent's beliefs; only the current room's reach the STATE ──
    const auto room_name_of = [&G](std::uint64_t rid) -> std::string
    {
        if (rid == 0) return {};
        const auto rn = G.get_node_info(rid);
        return rn.has_value() ? rn->name() : std::string{};
    };
    for (const char* type : {"object", "person"})
        for (const auto& n : G.get_nodes_by_type(type))
        {
            if (rc::interaction::is_anchor(G, n)) continue;   // an execution's robot-relative copy, not an object
            const std::string& name = n.name();
            if (name.starts_with("door") or name.starts_with("aff_")) continue;   // doors: own section
            ObjectFact o{.id = n.id(), .name = name};
            if (const auto st = G.get_attrib_by_name<object_subtype_att>(n); st.has_value() and not st->empty())
                o.subtype = st.value();
            else o.subtype = std::string(type) == "person" ? "person" : name.substr(0, name.find('_'));
            if (o.subtype == "door") continue;
            const std::uint64_t rid = rc::world::room_of(G, n.id());
            o.room = room_name_of(rid);
            o.in_current_room = room_id != 0 and rid == room_id;
            if (o.in_current_room)
                if (const auto T = inner.get_transformation_matrix(robot_frame_, name); T.has_value())
                {
                    const double x = T->translation().x(), y = T->translation().y();
                    o.dist_m = std::hypot(x, y);
                    o.bearing_deg = std::atan2(-x, y) * kRad2Deg;
                }
            if (const auto v = G.get_attrib_by_name<width_m_att>(n); v.has_value()) o.width_m = v.value();
            if (const auto v = G.get_attrib_by_name<depth_m_att>(n); v.has_value()) o.depth_m = v.value();
            if (const auto v = G.get_attrib_by_name<height_m_att>(n); v.has_value()) o.height_m = v.value();
            if (const auto c = G.get_attrib_by_name<color_name_att>(n); c.has_value())   // absent = not measured
            {
                o.color_name = c.value();
                o.color_prob = G.get_attrib_by_name<color_prob_att>(n).value_or(0.f);
            }
            o.uid = G.get_attrib_by_name<object_uid_att>(n).value_or(0);   // LTOM's stable id: what a person can own
            o.same_as_uid = G.get_attrib_by_name<same_as_uid_att>(n).value_or(0);    // changed object: believed to be, moved
            o.same_as_prob = G.get_attrib_by_name<same_as_prob_att>(n).value_or(0.f);
            // Its approach affordance's sides (approach.h), labelled as seen from the robot now — in the robot's frame,
            // where the robot is the origin: the room-frame standpoints are brought into it.
            if (o.in_current_room)
                if (const auto aff = G.get_node("aff_" + name + "_approach"); aff.has_value())
                {
                    const auto names = G.get_attrib_by_name<aff_option_names_att>(*aff);
                    const auto xs = G.get_attrib_by_name<aff_option_x_m_att>(*aff);
                    const auto ys = G.get_attrib_by_name<aff_option_y_m_att>(*aff);
                    const auto ws = G.get_attrib_by_name<aff_option_yaw_rad_att>(*aff);
                    const auto To = inner.get_transformation_matrix(robot_frame_, name);
                    const std::string room = room_name_of(room_id);
                    if (names.has_value() and xs.has_value() and ys.has_value() and ws.has_value() and To.has_value())
                        if (auto sides = parse_sides(*names, xs->get(), ys->get(), ws->get()); sides.has_value())
                        {
                            bool all = true;
                            for (auto& sd : *sides)
                                if (const auto p = inner.transform(robot_frame_, Eigen::Vector3d(sd.x, sd.y, 0.0), room);
                                    p.has_value())
                                {
                                    sd.x = p->x();
                                    sd.y = p->y();
                                }
                                else all = false;
                            if (all)
                            {
                                label_sides(*sides, {To->translation().x(), To->translation().y()}, {0.0, 0.0});
                                o.approach_sides = sides_line(*sides);
                            }
                        }
                }
            if (const auto v = G.get_attrib_by_name<obj_shape_att>(n); v.has_value()) o.shape = v.value();
            if (const auto v = G.get_attrib_by_name<obj_shape_prob_att>(n); v.has_value()) o.shape_prob = v.value();
            d.objects.push_back(std::move(o));
        }
    if (room_id != 0)
        for (const auto& n : G.get_nodes_info_by_type("obstacle"))
            if (rc::world::room_of(G, n.id()) == room_id) ++d.n_obstacles;
    mark_owned(d.objects, human);
    s += objects_section(d.objects, objects_nearest_, d.n_obstacles);

    // ── the chat's own command ──
    if (intention.command.empty()) s += "last command sent from this chat: none\n";
    else
    {
        // bt_state = "<step>|<last_event>|driving=on|off"
        std::vector<std::string> parts;
        for (auto&& p : intention.bt_state | std::views::split('|')) parts.emplace_back(p.begin(), p.end());
        s += std::format("last command sent from this chat: \"{}\", status: {}", display_command(intention.command),
                         intention.state.empty() ? std::string("not yet acknowledged") : intention.state);
        if (parts.size() >= 1 and not parts[0].empty() and parts[0] != "-") s += ", step: " + parts[0];
        if (parts.size() >= 2 and not parts[1].empty()) s += ", last event: " + parts[1];
        if (parts.size() >= 3 and parts[2] == "driving=off") s += ", NOTE: the base is not armed (Run not pressed)";
        // Against EVERY door in the graph, not this room's: a door just crossed belongs to the room left behind.
        if (const auto gone = command_target_gone(intention.command, rc::world::list_doors(G)); gone.has_value() and
            (intention.state == "in_progress" or intention.state.empty()))
            s += std::format(", WARNING: {0} is NO LONGER in the map (deleted), so this crossing cannot finish; "
                             "call cancel_passage() yourself to end it", *gone);
        s += "\n";
    }
    if (today) s += *today + "\n";
    d.text = std::move(s);
    return d;
}

}   // namespace rc::chat
