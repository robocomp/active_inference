// door_replay — run door_concept's DoorCore over a recorded input tape (DCIN, core/door_cycle_io.h) and diff the decisions
// it makes against the decision log the live run wrote (DDEC, decision_log.h). The seed of Task 8's replay tool.
//
// ★WHAT IT REPLAYS (Tasks 4 + 4b + 5). The core holds the TRACKER slice (birth / associate / merge), the FIT (observe /
// run_inference / the leaf angle — core/door_fit.h) and EXISTENCE (silhouette / image geometry / P(detect) / removal —
// core/door_existence.h): every door's belief, its existence and its removal are computed from the tape alone. Diffed:
//   · the tracker kinds BIRTH, SUPPRESS, MERGE, REACQUIRE — field for field and bit for bit (cycle, t_ms, kind, door id,
//     name, a, b, c, d, note);
//   · every PHI row (a = phi_est, b = phi_sigma, c = measured, d = phi_support) — bit for bit, and where a row differs
//     the largest absolute and relative difference per field is reported;
//   · every EXISTENCE row (a = L, b = p_exists, c,d = the fitted centre at the existence update) — bit for bit, with the
//     per-field max difference and the first divergence; and the REMOVE decisions (cycle, door, position, note);
//   · --csv DIR also writes the core's etc/door_existence_log.csv, to diff row by row against the live one.
// ★WHAT IT CANNOT REPLAY YET, AND WHAT STANDS IN FOR IT. The core reads state the later slices own (TrackerWorld in
// door_core.h). Those slices are still in SpecificWorker, so this tool rebuilds their state from the RECORDED decision
// log — the run's own record of what they decided — instead of re-deciding it:
//   · room (Task 6): IdentityLoad.initial_room, then each RoomSwitch row; the containment polygon latched from the
//     recorded rooms[] the way refresh_room_geometry latches it (replaced when ≥ 3 vertices, cleared on a switch);
//   · (removals are the CORE's since Task 5: the world only marks the stored identity row removed the way
//     mark_identity_removed does — before_remove — and drops the door — remove_door);
//   · identities (Task 6): the IdentityLoad csv parsed with the agent's parser, then every IdentityUpsert / Forget row
//     re-applied with the agent's own upsert_row / forget rule at the point of the cycle the old code made it;
//   · the affordance / anchor / actuation slices (Task 7): NOT rebuilt — a door's hinge_question_live, anchor φ curve
//     and commanded swing stay at rest, which is what they were on a run with no claim, no anchor and no actuator call
//     (the tool counts the recorded AffExecuting / AnchorHung / ActuatorRequest rows and says so).
// ★THE FIT'S CLOCK. The live agent (before Task 4b) read steady_clock mid-cycle for the leaf channel's dt; the core
// reads the cycle's t_steady_ns. A tape recorded by a pre-4b binary therefore cannot reproduce its Phi rows to the bit
// wherever dt enters — the report quantifies that, per field.
// Node ids: create_door answers with the id the recorded run got (the BIRTH row of the same cycle at the same
// position), so a reproduced birth diffs equal; an unmatched birth gets a synthetic id and shows up as a mismatch.
//
// Build + run (from door_concept/):
//   g++ -std=c++23 -O2 -I/usr/include/eigen3 -I/usr/include/opencv4 tools/door_replay.cpp src/core/door_core.cpp \
//       src/core/door_fit.cpp src/core/door_existence.cpp src/core/existence_update.cpp src/core/door_visibility.cpp src/core/door_cycle_io.cpp src/door_belief.cpp src/door_model.cpp src/epistemic_planner.cpp \
//       src/door_frame_evidence.cpp ../common/contour_edge/contour_edge_check.cpp \
//       ../common/contour_edge/contour_edge_project.cpp ../common/contour_edge/contour_depth_check.cpp \
//       -lzstd -lopencv_core -lopencv_imgproc -o /tmp/door_replay
//   /tmp/door_replay <door_inputs.bin> <door_decisions.bin> [--until CYCLE] [--verbose] [--csv DIR] [--clock-jitter-ms J]
//       [--look] [--ablate-hull-midpoint]   (Task E: per-cycle look-vs-approach prices on one scale; the Task-W term OFF)
//       [--trace NAME]   (one line per cycle for that door — '*' for every door: its fit, its detection state and every
//                         existence channel)
//       [--recess-prior-std S]   (a sensitivity probe: the leaf-plane depth's prior σ, overriding the recorded config)
//       [--mirror]   (on each recorded RoomSwitch, stand in for the live ENTRY MIRROR: the crossed door re-made at (0, 0.02)
//                     yaw π in the new room with its leaf side, φ memory and existence carried — see make_entry_mirror. The
//                     mirror keeps the SOURCE's name in the replay. Without it the old instance stays, in the wrong frame.)
//   ★The existence rows' c,d (and the live "[existence] … pos=" line) are the LEAF centre (DoorState::cx, cy), not the
//    aperture: an open leaf sits ~w/2 off the hole both along and across. The trace's "ap" is the published aperture.
// Exit: 0 = the tracker kinds, the Phi rows, the Existence rows and the REMOVEs are equal; 1 = mismatches (listed);
// 2 = usage / unreadable input.
#include <charconv>
#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <format>
#include <map>
#include <set>
#include <print>
#include <numbers>
#include <regex>
#include <sstream>
#include <iostream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "../src/core/door_core.h"
#include "../src/door_config_fields.h"
#include "../src/door_config_retired.h"   // the agent refuses these keys; the replay says so (see main)
#include "../src/door_permanence.h"       // DU1: the door permanence hyperprior, as the agent loads it
#include "../src/door_identity_table.h"
#include "../src/door_dof.h"            // the live consumers' DOF table (dashboard, NBV adequacy)
#include "../src/door_approach_pose.h"  // Task E: the approach offer's price (--look)
#include "../src/epistemic_planner.h"   // the live NBV (rc::EpistemicPlanner) — run here as a smoke on every door
#include "../src/door_hypothesis_look.h" // --hlook: the hypothesis look (spec §4) on the tape
#include "../src/door_leaf_visibility.h" // crossing_logodds (the --mirror stand-in carries existence as live does)

using namespace rc::door::core;
using K = rc::door::DoorDecisionKind;
using rc::door::DoorDecision;

namespace
{
// ─── the recorded effective config → DoorConfig (door_config_fields.h, the agent's own key table) ──────────────────
std::vector<std::string> split_csv(std::string_view line)
{
    std::vector<std::string> out;
    std::string cur;
    bool q = false;
    for (std::size_t i = 0; i < line.size(); ++i)
    {
        const char ch = line[i];
        if (q)
        {
            if (ch == '"' and i + 1 < line.size() and line[i + 1] == '"') { cur += '"'; ++i; }
            else if (ch == '"') q = false;
            else cur += ch;
        }
        else if (ch == '"') q = true;
        else if (ch == ',') { out.push_back(cur); cur.clear(); }
        else cur += ch;
    }
    out.push_back(cur);
    return out;
}

struct EffectiveConfig
{
    std::map<std::string, std::string, std::less<>> file_values;   // key → effective, for origin == file
    int n_file = 0, n_default = 0, n_other = 0;

    explicit EffectiveConfig(const std::string& text)
    {
        std::istringstream in(text);
        for (std::string line; std::getline(in, line);)
        {
            if (line.empty() or line[0] != '"') continue;   // comments, the column header
            const auto c = split_csv(line);
            if (c.size() < 7) continue;
            if (c[2] == "file") { file_values[c[0]] = c[6]; ++n_file; }
            else if (c[2] == "default") ++n_default;
            else ++n_other;
        }
    }
    const std::string* find(std::string_view k) const
    {
        const auto it = file_values.find(k);
        return it == file_values.end() ? nullptr : &it->second;
    }
};

rc::DoorConfig config_from(const EffectiveConfig& e, int& parse_errors)
{
    rc::DoorConfig out;
    // ★Locale-free number parsing (CLAUDE.md): from_chars. ConfigLoader stores TOML floats as double and the reader
    // narrows to float, so a float key is parsed as a double and narrowed the same way.
    auto getf = [&](std::string_view k, float def, std::string_view, auto&&...) -> float
    {
        const auto* v = e.find(k);
        if (v == nullptr) return def;
        double d = 0;
        if (const auto [p, ec] = std::from_chars(v->data(), v->data() + v->size(), d); ec != std::errc{}) { ++parse_errors; return def; }
        return static_cast<float>(d);
    };
    auto geti = [&](std::string_view k, int def, std::string_view, auto&&...) -> int
    {
        const auto* v = e.find(k);
        if (v == nullptr) return def;
        int d = 0;
        if (const auto [p, ec] = std::from_chars(v->data(), v->data() + v->size(), d); ec != std::errc{}) { ++parse_errors; return def; }
        return d;
    };
    auto gets = [&](std::string_view k, std::string def, std::string_view, auto&&...) -> std::string
    {
        const auto* v = e.find(k);
        return v == nullptr ? def : *v;
    };
    auto getb = [&](std::string_view k, bool def, std::string_view, auto&&...) -> bool
    {
        const auto* v = e.find(k);
        if (v == nullptr) return def;
        if (*v == "true") return true;
        if (*v == "false") return false;
        ++parse_errors;
        return def;
    };
    rc::read_door_config_fields(out, getf, geti, gets, getb);
    return out;
}

// ─── the recorded decision log, indexed by cycle ─────────────────────────────────────────────────────────────────
bool is_tracker_kind(std::uint16_t k)
{
    return k == static_cast<std::uint16_t>(K::Birth) or k == static_cast<std::uint16_t>(K::Suppress)
        or k == static_cast<std::uint16_t>(K::Merge) or k == static_cast<std::uint16_t>(K::Reacquire);
}
std::string_view kind_name(std::uint16_t k)
{
    switch (static_cast<K>(k))
    {
        case K::Birth: return "BIRTH"; case K::Suppress: return "SUPPRESS"; case K::Merge: return "MERGE";
        case K::Remove: return "REMOVE"; case K::Reacquire: return "REACQUIRE"; case K::Existence: return "EXISTENCE";
        case K::IdentityUpsert: return "ID_UPSERT"; case K::IdentityForget: return "ID_FORGET";
        case K::RoomSwitch: return "ROOM_SWITCH"; default: return "OTHER";
    }
}
std::string show(const DoorDecision& d)
{
    return std::format("cycle {} t {} {} id {} '{}' a={:.9g} b={:.9g} c={:.9g} d={:.9g} note='{}'", d.cycle, d.t_ms,
                       kind_name(d.kind), d.door_id, d.name, d.a, d.b, d.c, d.d, d.note);
}

// ─── the world of the slices still in SpecificWorker, rebuilt from the recorded decisions (see the header) ──────────
class ReplayWorld final : public TrackerWorld
{
public:
    ReplayWorld(const rc::DoorConfig& cfg, const std::map<std::uint64_t, std::vector<DoorDecision>>& by_cycle)
        : cfg_(cfg), log_(by_cycle) {}

    // ── per cycle, before the core's step: what the old code did before run_instance_tracker ──
    void begin_cycle(const DoorCycleInput& in)
    {
        in_ = &in;
        cycle_ = in.cycle;
        rows_ = nullptr;
        if (const auto it = log_.find(cycle_); it != log_.end()) rows_ = &it->second;
        if (in.identity_load.has_value()) load(in.identity_load.value());
        for_rows([&](const DoorDecision& d)
        {
            if (d.kind == static_cast<std::uint16_t>(K::RoomSwitch) and d.door_id != room_)
            {
                from_room_ = room_;
                room_ = d.door_id;
                polygon_.clear();   // release_room: fitter_->set_room_geometry({}, {})
                if (mirror_) make_entry_mirror();
            }
        });
        // --room-from-tape (PF3): a tape recorded WITHOUT the decision log has no RoomSwitch rows. Follow the room the way
        // step_room_following does from the recorded inputs: exactly one `current` edge to a room switches to it; with none,
        // the first resolution takes rc::room::current_room. A switch releases the old room's doors (their fit stops; live
        // they are HELD as graph nodes, not fitted) — the --mirror stand-in still applies.
        if (room_from_tape_)
        {
            std::optional<std::uint64_t> to;
            if (in.rooms.n_current_edges == 1 and in.rooms.current_edge_room.has_value()) to = in.rooms.current_edge_room;
            else if (in.rooms.n_current_edges == 0 and room_ == 0) to = in.rooms.graph_current_room;
            if (to.has_value() and *to != room_)
            {
                const bool had = room_ != 0;
                from_room_ = room_;
                room_ = *to;
                polygon_.clear();
                if (had)
                {
                    if (mirror_) make_entry_mirror();
                    else live_.clear();
                    ++room_switches_;
                }
            }
        }
        // refresh_room_geometry: the room's delimiting polygon, latched while it has ≥ 3 vertices.
        if (room_ != 0)
            for (const auto& r : in.rooms.rooms)
                if (r.id == room_)
                {
                    room_name_ = r.name;
                    if (r.polygon.size() >= 3) polygon_ = r.polygon;
                }
        apply_restores();
        if (in.robot.room_T_body.has_value())
        {
            const auto& B = *in.robot.room_T_body;
            Eigen::Matrix3f T = Eigen::Matrix3f::Identity();
            const float a = float(std::atan2(B(1, 0), B(0, 0)));
            T(0, 0) = std::cos(a); T(0, 1) = -std::sin(a); T(1, 0) = std::sin(a); T(1, 1) = std::cos(a);
            T(0, 2) = float(B(0, 3)); T(1, 2) = float(B(1, 3));
            prev_body_ = T;   // the robot in the room it was in at THIS cycle (the next switch's "before")
        }
    }
    std::optional<Eigen::Matrix3f> prev_body_;
    std::uint64_t from_room_ = 0;

    // ★--mirror: the live agent, on a room switch, releases the old room's doors and creates an ENTRY MIRROR of the crossed
    // door in the new room (create_entry_mirror: the same door, pose (0, 0.02) yaw π in the new room frame, the source's
    // size and leaf side) whose fit is lazy-initialised from the first mask frame that sees it. The recorded decisions do
    // not carry it, so by default the replay keeps the old instance — which never sees a mask again in the new room (a tape
    // with a collapse AFTER the crossing cannot reproduce it). The crossed door = the live door nearest the robot.
    bool mirror_ = false;
    void make_entry_mirror()
    {
        if (in_ == nullptr or live_.empty() or not in_->robot.room_T_body.has_value()) return;
        const Eigen::Vector2f rb((*in_->robot.room_T_body)(0, 3), (*in_->robot.room_T_body)(1, 3));
        std::uint64_t src = 0; float best = 1e9f;
        for (const auto& [id, d] : live_)
        {
            const auto& m = d.model.state();
            if (const float dd = (Eigen::Vector2f(m.cx, m.cy) - rb).norm(); dd < best) { best = dd; src = id; }
        }
        if (src == 0) return;
        const rc::DoorFitState old = live_.at(src);
        const auto m = old.model.state();
        live_.clear();
        rc::DoorState s;
        // DU1 round 3: THE LIVE PLACEMENT (step_entry_mirrors -> create_entry_mirror: get_transformation_matrix(new room, old face),
        // the old face carried into the new room's frame through the graph). T_new<-door = (root<-new)^-1 · root<-old · old<-door,
        // the door frame = the source's published aperture pose, the room frames = the tape's root_T_room. (Until DU1 round 3 every
        // mirror was put at (0, 0.02, π), right only for a room whose frame is born at the door it was entered through; a REVISITED
        // room got its mirror at its origin.)
        {
            const auto pose2 = [](float x, float y, float a) { Eigen::Matrix3f T = Eigen::Matrix3f::Identity();
                T(0, 0) = std::cos(a); T(0, 1) = -std::sin(a); T(1, 0) = std::sin(a); T(1, 1) = std::cos(a); T(0, 2) = x; T(1, 2) = y; return T; };
            const auto planar = [&](const auto& M) { return pose2(float(M(0, 3)), float(M(1, 3)), float(std::atan2(M(1, 0), M(0, 0)))); };
            std::optional<Eigen::Matrix3f> root_T_old, root_T_new;
            for (const auto& r : in_->rooms.rooms)
            {
                if (r.id == from_room_ and r.root_T_room.has_value()) root_T_old = planar(*r.root_T_room);
                if (r.id == room_ and r.root_T_room.has_value()) root_T_new = planar(*r.root_T_room);
            }
            if (std::getenv("MIRROR_DEBUG"))
                for (const auto& r : in_->rooms.rooms)
                    std::println("MIRROR-DEBUG cycle {} room {} '{}' from={} to={} root_T_room {}", cycle_, r.id, r.name, r.id == from_room_,
                                 r.id == room_, r.root_T_room.has_value() ? std::format("({:.2f},{:.2f},{:.1f})", (*r.root_T_room)(0, 3),
                                 (*r.root_T_room)(1, 3), std::atan2((*r.root_T_room)(1, 0), (*r.root_T_room)(0, 0)) * 57.3) : std::string("none"));
            if (std::getenv("MIRROR_DEBUG") and root_T_old and root_T_new)
            {
                const Eigen::Matrix3f D = pose2(m.ap_cx, m.ap_cy, m.ap_yaw);
                const Eigen::Matrix3f A1 = root_T_new->inverse() * *root_T_old * D, A2 = *root_T_new * root_T_old->inverse() * D;
                std::println("MIRROR-DEBUG door ap ({:.2f},{:.2f},{:.1f}) A1 ({:.2f},{:.2f},{:.1f}) A2 ({:.2f},{:.2f},{:.1f})", m.ap_cx, m.ap_cy, m.ap_yaw*57.3,
                             A1(0,2), A1(1,2), std::atan2(A1(1,0),A1(0,0))*57.3, A2(0,2), A2(1,2), std::atan2(A2(1,0),A2(0,0))*57.3);
            }
            // ⚑ DU1 round 3: OPT-IN (env DU1_MIRROR_COMPOSE) — on pf2diag_01 the composition does NOT reproduce (0, 0.02, π) at 586 /
            //   1009 (MIRROR-POSE line): the replay's source ("the live door nearest the robot") is not the crossed door there
            //   (at 586 it picks door_21 4.8 m away; DOOR_0 is not a live instance of the replay). Until the source is the crossed
            //   face, the composed pose is wrong and the old constant stays the default.
            if (std::getenv("DU1_MIRROR_COMPOSE") and root_T_old.has_value() and root_T_new.has_value())
            {
                const Eigen::Matrix3f T = root_T_new->inverse() * *root_T_old * pose2(m.ap_cx, m.ap_cy, m.ap_yaw);
                s.cx = T(0, 2); s.cy = T(1, 2); s.yaw = std::atan2(T(1, 0), T(0, 0));
            }
            else { s.cx = 0.0f; s.cy = 0.02f; s.yaw = -3.14159265f;
                   std::println("MIRROR-POSE cycle {}: a room frame is missing on the tape — the (0, 0.02, π) stand-in", cycle_); }
            // the check the stand-in must pass where the old constant was right (rooms born at the door entered through)
            const float dyaw = std::remainder(s.yaw - 3.14159265f, 2.0f * 3.14159265f);
            std::println("MIRROR-POSE cycle {} composed ({:.3f},{:.3f}, yaw {:.1f} deg); vs the born-at-door frame (0,0.02,180): "
                         "{:.3f} m, {:.1f} deg", cycle_, s.cx, s.cy, s.yaw * 57.2958f,
                         std::hypot(s.cx, s.cy - 0.02f), dyaw * 57.2958f);
        }
        s.w = m.w; s.thickness = m.thickness; s.h = m.h;
        rc::DoorFitState f;
        const std::uint64_t id = 0xFFE0'0000'0000'0000ull + (++synthetic_);
        fit_->init_instance(f, id, old.node_name, s);
        // install_carried_door, as LIVE does it (specificworker.cpp step_entry_mirrors → install_carried_door): the source's
        // hinge point and opening direction are taken into the source DOOR NODE's frame — its published APERTURE pose
        // (ap_cx, ap_cy, ap_yaw), never the leaf's (cx, cy, yaw), which an open leaf turns by φ — and mapped out of the
        // mirror's identical node frame by the mirror's RT (room_new ← door = (0, 0.02), yaw π). (Until 2026-10-30 this
        // used the LEAF yaw: with the source open 90° it put the mirror's leaf on the wrong side of the wall, so a replay
        // could not reproduce what the live mirror did.) Live hands a leaf over only from a fitted source (ai2_initialized).
        if (old.ai2_initialized)
        {
            const auto rot = [](float a) { Eigen::Matrix2f r; r << std::cos(a), -std::sin(a), std::sin(a), std::cos(a); return r; };
            const Eigen::Matrix2f Rs = rot(m.ap_yaw), Rn = rot(s.yaw);
            const Eigen::Vector2f os(m.ap_cx, m.ap_cy), on(s.cx, s.cy);
            const Eigen::Vector2f hinge_local = Rs.transpose() * (old.leaf_pose.hinge_xy - os);
            const Eigen::Vector2f open_local  = Rs.transpose() * (old.leaf.swing * old.aperture.across_u());
            f.leaf_side_hint = std::make_pair(Eigen::Vector2f(Rn * hinge_local + on), Eigen::Vector2f(Rn * open_local));
            // the swing, FRAME-FREE, as live since 11-01 (specificworker.cpp em.swing_into_source → leaf_swing_hint): the room
            // entered is on the other side of the same opening
            f.leaf_swing_hint = -(old.leaf.swing >= 0.0f ? 1.0f : -1.0f);
        }
        f.phi_est = old.phi_est; f.phi_sigma = old.phi_sigma; f.hinge_llr = old.hinge_llr; f.swing_llr = old.swing_llr;
        f.phi_curve = old.phi_curve; f.matched_frames = old.matched_frames; f.phi_from_command = false;
        f.phi_last_t = std::chrono::steady_clock::time_point(std::chrono::nanoseconds(in_->t_steady_ns));
        if (const char* e = std::getenv("MIRROR_PHI")) {
            {   // from_chars, not strtof: main() activates the machine's es_ES locale, where strtof("1.553") stops at the '.' and reads 1
                const std::string_view sv = e;
                float v = 0.0f;
                if (std::from_chars(sv.data(), sv.data() + sv.size(), v).ec == std::errc{}) f.phi_est = v;
            }
            f.phi_sigma = 0.035f;
            f.phi_curve.clear();
            for (int i = 0; i <= 24; ++i)   // the crossing's curve: a 25-point grid with the weight on the opened angle
            { const float ph = 0.0f + i * (2.0944f / 24.0f); f.phi_curve.emplace_back(ph, std::exp(-0.5f * std::pow((ph - f.phi_est) / 0.035f, 2.0f))); }
        }

        // Task 8: THE belief — the source face's evidence plus the crossing (Task 9 rebuilds this path)
        f.belief = {};
        f.belief.lookalike = old.belief.lookalike;
        f.belief.remember(old.belief.L_evidence(), float(old.belief.Sp()));
        f.belief.crossing = rc::door::crossing_logodds(cfg_.exist_cross_passable_prior, cfg_.exist_cross_leak);
        f.belief.crossed = f.belief.crossing > 0.f;   // as carried_belief does live: the crossing is proof
        live_.insert_or_assign(id, std::move(f));
        std::println("MIRROR cycle {} '{}' source w {:.3f} -> mirror at ({:.2f},{:.2f}) in the new room; robot {:.2f} {:.2f}", cycle_, old.node_name, m.w, s.cx, s.cy, rb.x(), rb.y());
    }

    // ── after the core's step: what the old code did after run_instance_tracker (remember_door's identity upserts) ──
    void end_cycle()
    {
        for_rows([&](const DoorDecision& d)
        {
            if (d.kind == static_cast<std::uint16_t>(K::IdentityUpsert) and not birth_named(d.name))
                upsert(d);
        });
        in_ = nullptr;
    }

    std::uint64_t room_id() const override { return room_; }
    [[nodiscard]] const std::string& room_name() const { return room_name_; }
    std::vector<Vec2f> room_polygon() const override { return polygon_; }
    std::vector<std::pair<std::uint64_t, rc::DoorFitState*>> fit_states() const override
    {
        std::vector<std::pair<std::uint64_t, rc::DoorFitState*>> v;
        for (auto& [id, d] : live_) v.emplace_back(id, &d);   // ★an unordered_map like fitter_->instances(): same order
        return v;
    }
    // the fit: every live door, each cycle (live: the graph's door nodes — the same set on a run with no mirror, no
    // anchor and no held door; the ORDER differs, which no fit result depends on: each door's fit reads only its own state)
    std::vector<std::uint64_t> fit_targets() override
    {
        std::vector<std::uint64_t> v;
        for (const auto& [id, d] : live_) v.push_back(id);
        return v;
    }
    rc::DoorFitState* begin_fit(std::uint64_t id) override
    { const auto it = live_.find(id); return it == live_.end() ? nullptr : &it->second; }
    std::optional<IdentityMatch> match_identity(const Vec2f& xy) const override
    {
        if (room_name_.empty()) return std::nullopt;
        const rc::door::IdentityRow* best = nullptr;
        float best_d = radius_m();
        for (const auto& i : identities_)
            if (i.room != room_name_) continue;
            else if (const float d = (i.xy - xy).norm(); d < best_d) { best_d = d; best = &i; }
        if (best == nullptr) return std::nullopt;
        return IdentityMatch{best->name, best->xy};
    }
    void retire(std::uint64_t id) override { live_.erase(id); }
    void set_assigned_mask(std::uint64_t id, int slice) override
    { if (auto it = live_.find(id); it != live_.end()) it->second.assigned_mask_idx = slice; }
    void set_mask_responsibility(std::uint64_t id, float rho) override
    { if (auto it = live_.find(id); it != live_.end()) it->second.mask_rho = rho; }

    void after_association(const TrackerCycleInfo&) override {}   // (live: the pumps; existence is the core's now)

    // ── the existence slice's removal, the world's half (SpecificWorker::CoreWorld::before_remove / remove_door) ──
    void before_remove(std::uint64_t id) override
    {
        if (const auto it = live_.find(id); it != live_.end())
            mark_removed(it->second);   // the row stays, marked removed (SpecificWorker::mark_identity_removed)
    }
    void remove_door(std::uint64_t id, float) override
    {
        if (live_.erase(id) > 0) ++removed_;
    }

    std::uint64_t create_door(const BirthRequest& r) override
    {
        // The id the recorded run got: its BIRTH row this cycle at this very position (bit-equal floats).
        for_rows([&](const DoorDecision& d)
        {
            if (pending_id_ == 0 and d.kind == static_cast<std::uint16_t>(K::Birth) and not used_births_.contains(&d)
                and d.a == static_cast<double>(r.centroid.x()) and d.b == static_cast<double>(r.centroid.y()))
            { pending_id_ = d.door_id; used_births_.insert(&d); }
        });
        std::uint64_t id = pending_id_;
        pending_id_ = 0;
        if (id == 0) { id = 0xFFF0'0000'0000'0000ull + (++synthetic_); ++unmatched_creates_; }
        // DoorSceneGraph::next_door_name over the names the graph would hold: our live doors + foreign door_* nodes.
        std::vector<std::string> graph_names;
        for (const auto& [lid, d] : live_) graph_names.push_back(d.node_name);
        if (in_ != nullptr)
            for (const auto& o : in_->objects)
                if (o.name.rfind("door_", 0) == 0) graph_names.push_back(o.name);
        pending_name_ = rc::door::allocate_door_name(r.preferred_name, graph_names, next_door_index_);
        // ★THE INSTANCE IS BORN INSIDE THE INSERT, NOT IN adopt_birth. Live, create_instance_from_detection's
        // insert_node emits update_node_signal on the MAIN thread, so modify_node_slot runs synchronously inside it
        // (AutoConnection, same thread ⇒ direct) and ensure_instance reads the node BEFORE its RT edge exists and
        // BEFORE the birth seed is noted: the newborn's pre-belief box sits at (0, 0), yaw 0, the prior size. The
        // replay must build it the same way — the first estimate_phi selects its rays around that box (tourR1:
        // 14686 rays on the birth cycle, against 114 around the seed). See task-4b-report.md (a pre-existing defect).
        rc::DoorState s;
        s.cx = 0.0f; s.cy = 0.0f; s.yaw = 0.0f;
        s.w = cfg_.door_prior_w_m; s.thickness = cfg_.door_thickness_m; s.h = cfg_.door_prior_h_m;
        rc::DoorFitState f;
        fit_->init_instance(f, id, pending_name_, s);
        live_.insert_or_assign(id, std::move(f));
        return id;
    }
    std::optional<std::string> adopt_birth(std::uint64_t id, int slice, const Vec3f&) override
    {
        // ensure_instance: the instance already exists (create_door above, as the synchronous slot made it live), so it
        // only takes its birth slice.
        const auto it = live_.find(id);
        if (it == live_.end()) return std::nullopt;
        it->second.assigned_mask_idx = slice;
        const std::string name = it->second.node_name;
        // note_identity(name, birth xy): the IdentityUpsert row the old code wrote right here, if it wrote one
        for_rows([&](const DoorDecision& r)
        {
            if (r.kind == static_cast<std::uint16_t>(K::IdentityUpsert) and r.name == name) upsert(r);
        });
        births_named_.push_back(name);
        return name;
    }

    void set_fit(DoorFit* f) { fit_ = f; }
    bool room_from_tape_ = false;
    // --restores LOG (PF3): the live run's restores from ltsm notes are not on the tape (graph attributes). Stand-in: each
    // "[restore] 'door_N' RESTORED in remembered 'room_R' at (x,y) yaw=.. w=.. h=.." line of the live log, in log order, is
    // re-made when the replay ENTERS room_R (its polygon latched): the same node pose and size, the remembered leaf angle
    // the next line reports; the fit is lazy-initialised from the first mask frame as a newborn's. For timing, not bit-equality.
    struct RestoreStandIn { std::string room, name; rc::DoorState s; std::optional<float> phi, phi_sd; bool used = false; };
    std::vector<RestoreStandIn> restores_;
    std::uint64_t restored_entry_room_ = 0;
    int restored_ = 0;
    void load_restores(const std::string& path)
    {
        std::ifstream f(path);
        // A logged number: sign, digits, point, and an exponent if std::format chose one.
        const std::string N = R"(([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?))";
        const std::regex re(R"(\[restore\] '([^']+)' RESTORED in remembered '([^']+)' at \()" + N + "," + N + R"(\) yaw=)" + N + " w=" + N + " h=" + N);
        const std::regex leaf(R"(\[restore\] '([^']+)' leaf phi .* -> )" + N + " deg σ " + N + " now");
        const auto num = [](const std::string& t)   // from_chars takes no leading '+'
        { const std::size_t b = (not t.empty() and t[0] == '+') ? 1 : 0; float v = 0; std::from_chars(t.data() + b, t.data() + t.size(), v); return v; };
        constexpr float kRadPerDeg = std::numbers::pi_v<float> / 180.0f;
        std::map<std::string, std::pair<float, float>> pending_leaf;
        for (std::string line; std::getline(f, line);)
        {
            std::smatch m;
            if (std::regex_search(line, m, leaf)) pending_leaf[m[1]] = {num(m[2]) * kRadPerDeg, num(m[3]) * kRadPerDeg};
            else if (std::regex_search(line, m, re))
            {
                RestoreStandIn r;
                r.name = m[1]; r.room = m[2];
                r.s.cx = r.s.ap_cx = num(m[3]); r.s.cy = r.s.ap_cy = num(m[4]); r.s.yaw = r.s.ap_yaw = num(m[5]);
                r.s.w = num(m[6]); r.s.h = num(m[7]); r.s.thickness = cfg_.door_thickness_m;
                if (const auto it = pending_leaf.find(r.name); it != pending_leaf.end())
                { r.phi = it->second.first; r.phi_sd = it->second.second; pending_leaf.erase(it); }
                restores_.push_back(std::move(r));
            }
        }
        std::println("restores: {} stand-in(s) from {}", restores_.size(), path);
    }
    void apply_restores()
    {
        if (restores_.empty() or room_ == 0 or room_ == restored_entry_room_ or room_name_.empty() or polygon_.size() < 3) return;
        restored_entry_room_ = room_;
        // the next contiguous run of not-yet-used lines for this room (a room entered twice restores twice)
        auto it = std::ranges::find_if(restores_, [&](const RestoreStandIn& r) { return not r.used and r.room == room_name_; });
        for (; it != restores_.end() and it->room == room_name_ and not it->used; ++it)
        {
            it->used = true;
            // DU1 round 3: plan_restore's PlaceLive, as live — a remembered door whose hole a live door already holds (here: the
            // entry mirror) is not restored a second time (same-hole distance = identity radius + its width, restore_same_hole_m)
            {
                const float same_hole = rc::door::restore_same_hole_m(radius_m(), it->s.w);
                bool held = false;
                for (const auto& [lid, d] : live_)
                    held = held or (Eigen::Vector2f(d.model.state().ap_cx, d.model.state().ap_cy) - Eigen::Vector2f(it->s.cx, it->s.cy)).norm() < same_hole;
                if (held)
                {
                    std::println("RESTORE-SKIP cycle {} '{}' in '{}' at ({:.2f},{:.2f}): a live door holds that hole (PlaceLive)",
                                 cycle_, it->name, room_name_, it->s.cx, it->s.cy);
                    continue;
                }
            }
            rc::DoorFitState f;
            const std::uint64_t id = 0xFFD0'0000'0000'0000ull + (++synthetic_);
            fit_->init_instance(f, id, it->name, it->s);
            if (it->phi.has_value()) { f.phi_est = *it->phi; f.phi_sigma = *it->phi_sd; f.phi_from_command = false;
                                       f.phi_last_t = std::chrono::steady_clock::time_point(std::chrono::nanoseconds(in_->t_steady_ns)); }
            live_.insert_or_assign(id, std::move(f));
            ++restored_;
            std::println("RESTORE cycle {} '{}' in '{}' at ({:.2f},{:.2f})", cycle_, it->name, room_name_, it->s.cx, it->s.cy);
        }
    }
    int room_switches_ = 0;
    [[nodiscard]] std::size_t n_live() const { return live_.size(); }
    int removed_ = 0, unmatched_creates_ = 0;
    [[nodiscard]] std::size_t n_identities() const { return identities_.size(); }

private:
    template <class F> void for_rows(F&& f) { if (rows_ != nullptr) for (const auto& d : *rows_) f(d); }
    bool birth_named(const std::string& name)
    {
        bool b = false;
        for_rows([&](const DoorDecision& d) { b |= d.kind == static_cast<std::uint16_t>(K::Birth) and d.name == name; });
        return b;
    }

    void load(const IdentityLoad& l)
    {
        if (l.initial_room.has_value()) { room_ = *l.initial_room; room_name_ = l.initial_room_name; }
        identities_.clear();
        next_door_index_ = 1;
        if (not l.file_present) return;
        std::istringstream in(l.csv_text);
        auto parsed = rc::door::parse_identity_table(in);
        if (parsed.unkeyed_format) return;
        next_door_index_ = rc::door::next_door_index_floor(parsed);   // SpecificWorker::load_identities
        identities_ = std::move(parsed.rows);
    }
    void upsert(const DoorDecision& d)
    {
        rc::door::IdentityRow row;
        row.name = d.name;
        row.xy = Vec2f(static_cast<float>(d.a), static_cast<float>(d.b));
        const float width_m = static_cast<float>(d.c);
        const float same_hole = radius_m() + std::max(0.0f, std::isfinite(width_m) ? width_m : 0.0f);
        (void) rc::door::upsert_row(identities_, d.note, std::move(row), same_hole, static_cast<float>(d.d));
    }
    // The same hole radius the worker uses (SpecificWorker::identity_radius_m): the tracker's own association gate, in metres.
    [[nodiscard]] float radius_m() const { return cfg_.tracker_detection_noise_m * std::sqrt(2.0f * cfg_.tracker_gate_mahalanobis); }
    void mark_removed(const rc::DoorFitState& d)
    {
        // SpecificWorker::mark_identity_removed — the row on the removed door's hole keeps its place and is marked removed
        if (room_name_.empty() or d.is_bearing_hypothesis) return;
        const Vec2f ap(d.model.state().ap_cx, d.model.state().ap_cy);
        const float width_m = d.model.state().w;
        const float same_hole = radius_m() + std::max(0.0f, std::isfinite(width_m) ? width_m : 0.0f);
        const auto it = std::ranges::find_if(identities_, [&](const rc::door::IdentityRow& i)
                        { return i.room == room_name_ and (i.name == d.node_name or (ap.allFinite() and (i.xy - ap).norm() < same_hole)); });
        if (it != identities_.end()) it->removed_ms = 1;
    }

    const rc::DoorConfig& cfg_;
    const std::map<std::uint64_t, std::vector<DoorDecision>>& log_;
    const std::vector<DoorDecision>* rows_ = nullptr;
    const DoorCycleInput* in_ = nullptr;
    std::uint64_t cycle_ = 0, room_ = 0;
    std::string room_name_;
    std::vector<Vec2f> polygon_;
    mutable std::unordered_map<std::uint64_t, rc::DoorFitState> live_;
    DoorFit* fit_ = nullptr;
    std::vector<rc::door::IdentityRow> identities_;
    std::set<const DoorDecision*> used_births_;
    std::vector<std::string> births_named_;
    std::uint64_t pending_id_ = 0, synthetic_ = 0;
    // The live agent's name counter. ⚠ It also advances for entry mirrors / restores / recreated doors, which this
    // replay does not make; allocate_door_name raises it past every door_* node the input snapshot shows, so those
    // still count once they are seen in the graph.
    std::uint64_t next_door_index_ = 1;
    std::string pending_name_;
};
}  // namespace

int main(int argc, char** argv)
{
    // ★The agents' locale (CLAUDE.md): parse and format exactly as under es_ES, where the live run made these decisions.
    if (std::setlocale(LC_ALL, "es_ES.UTF-8") == nullptr) std::setlocale(LC_ALL, "");
    if (argc < 3)
    {
        std::println("usage: door_replay <door_inputs.bin> <door_decisions.bin> [--until CYCLE] [--verbose] [--csv DIR] [--trace NAME] [--set KEY=VALUE]... [--detectors FILE]");
        return 2;
    }
    std::uint64_t until = ~0ull;
    bool verbose = false, mirror = false;
    std::string csv_dir;
    // --clock-jitter-ms J: add a deterministic pseudo-random delay in [0, J) ms to every record's clock (steady and wall).
    // A SENSITIVITY probe, not a replay: it shows how far the Phi rows move when only the time at which the cycle is
    // read moves — which is what separates a pre-4b tape (mid-cycle clocks) from this core (cycle-top clock). The decision
    // stamps move with it, so with J > 0 the Phi comparison ignores t_ms.
    double jitter_ms = 0.0;
    // --trace NAME: one line per stepped cycle for that door — its fit [s, w, h, d], the leaf angle, the detection state and
    // every existence channel the core computed this cycle (Task 5b: the silhouette's occupancy vs absence, P(detect), the
    // image-geometry delta). A diagnostic only: it reads the world's fit states after the step and changes nothing.
    std::string trace_door;
    rc::EpistemicPlanner nbv_smoke(1.8f);   // the live-only consumers' smoke (see the step loop)
    double belief_smoke_sum = 0.0;
    long belief_smoke_runs = 0;
    float recess_prior_std = -2.0f;   // < -1.5: keep the recorded config's value
    bool strip_oracle = false;   // --ricoh-strip-oracle: tapes older than v3 carry no ricoh windows; stand one in (see below)
    std::string costs_path = "etc/door_costs.csv";   // --costs FILE: C_keep / C_delete (fixed; missing => the compiled LOGGED estimate, loudly)
    bool phi_exhaustive = false;   // PF3: --phi-exhaustive scores the leaf field by the reference path (tools/pf3_replay_identity.sh)
    bool look_log = false, ablate_hull = false;   // Task E: --look prints the look-vs-approach prices; --ablate-hull-midpoint reproduces the collapse
    bool core_stdout = false;
    bool room_from_tape = false;   // PF3: no decision log on the tape run — follow `current` from the inputs
    std::string timing_path, restores_path, recess_path;
    bool seed_walls = true;   // --no-seeds: do not replay the agent's wall seeding (step_wall_hypotheses) under Existence.OneModel
    std::map<std::string, rc::door::hlook::LookCache> hl_caches;   // --hlook: per question, as the agent keeps them
    std::vector<double> hl_cold_ms, hl_warm_ms;                    // best_look time on a table miss / on a reuse
    std::uint64_t hl_from = 1, hl_to = 0;   // --hlook FROM TO: print the hypothesis look's questions and best poses on those cycles (hl_to < hl_from: off)
    std::vector<std::pair<std::string, std::string>> overrides;   // --set KEY=VALUE: a config key replacing the tape header's (or adding one), e.g. Existence.OneModel=true
    std::string detectors_path;   // --detectors FILE: the detector table; default = the compiled one, or etc/door_detectors_fitted.csv under Existence.OneModel (as the agent)
    for (int i = 3; i < argc; ++i)
    {
        const std::string_view a = argv[i];
        if (a == "--until" and i + 1 < argc) until = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--verbose") verbose = true;
        else if (a == "--mirror") mirror = true;
        else if (a == "--look") look_log = true;
        else if (a == "--hlook" and i + 2 < argc) { hl_from = std::strtoull(argv[++i], nullptr, 10); hl_to = std::strtoull(argv[++i], nullptr, 10); }
        else if (a == "--ricoh-strip-oracle") strip_oracle = true;
        else if (a == "--ablate-hull-midpoint") ablate_hull = true;
        else if (a == "--phi-exhaustive") phi_exhaustive = true;
        else if (a == "--csv" and i + 1 < argc) csv_dir = argv[++i];
        else if (a == "--clock-jitter-ms" and i + 1 < argc) { const std::string_view v = argv[++i]; std::from_chars(v.data(), v.data() + v.size(), jitter_ms); }   // from_chars: locale-independent (main activates the es_ES locale, where strtod stops at the point)
        else if (a == "--trace" and i + 1 < argc) trace_door = argv[++i];
        else if (a == "--costs" and i + 1 < argc) costs_path = argv[++i];
        else if (a == "--set" and i + 1 < argc)
        {
            const std::string_view kv = argv[++i];
            const auto eq = kv.find('=');
            if (eq == std::string_view::npos or eq == 0) { std::println("--set wants KEY=VALUE, got '{}'", kv); return 2; }
            overrides.emplace_back(std::string(kv.substr(0, eq)), std::string(kv.substr(eq + 1)));
        }
        else if (a == "--detectors" and i + 1 < argc) detectors_path = argv[++i];
        else if (a == "--no-seeds") seed_walls = false;
        else if (a == "--room-from-tape") room_from_tape = true;
        else if (a == "--restores" and i + 1 < argc) restores_path = argv[++i];
        else if (a == "--timing" and i + 1 < argc) timing_path = argv[++i];
        else if (a == "--recess" and i + 1 < argc) recess_path = argv[++i];   // DU1: cycle, door, recess_sd, std_s/w/h, field cells per live door   // PF3: cycle, step ms, live doors, candidates per stepped cycle
        else if (a == "--stdout") core_stdout = true;   // Task 8: echo the core's stdout lines (existence / candidate readouts)
        else if (a == "--recess-prior-std" and i + 1 < argc)
        {   // a SENSITIVITY probe (Task 5b): the leaf-plane depth's prior σ, overriding the recorded config
            const std::string_view v = argv[++i];
            std::from_chars(v.data(), v.data() + v.size(), recess_prior_std);
        }
    }

    // the recorded decisions (the reference) — every kind, indexed by cycle; the tracker kinds kept apart
    const auto ref_all = rc::door::DoorDecisionLog::read_all(argv[2]);
    if (not ref_all.has_value()) { std::println("cannot read the decision log {}", argv[2]); return 2; }
    std::map<std::uint64_t, std::vector<DoorDecision>> by_cycle;
    std::vector<DoorDecision> ref;
    for (const auto& d : *ref_all)
    {
        by_cycle[d.cycle].push_back(d);
        if (is_tracker_kind(d.kind) and d.cycle <= until) ref.push_back(d);
    }

    std::ifstream f(argv[1], std::ios::binary);
    std::uint32_t version = 0;
    const auto hdr = f ? read_header(f, RecordingKind::Input, &version) : std::nullopt;
    if (not hdr.has_value()) { std::println("cannot read the input tape {}", argv[1]); return 2; }
    EffectiveConfig eff(hdr->config_text);
    for (const auto& [k, v] : overrides) { eff.file_values[k] = v; std::println("probe: config {} = {}", k, v); }
    // The agent REFUSES a config that sets a retired key. A tape recorded BEFORE the existence model carries them in its header and
    // must still replay (the core ignores them), so here the same check is a loud warning, not a refusal.
    if (const auto stale = rc::retired_door_keys_present([&](const std::string& k) { return eff.find(k) != nullptr; }); not stale.empty())
        std::print(stderr, "WARNING (tape recorded under the old config; the agent would now refuse it, the replay ignores the keys): {}",
                   rc::retired_door_keys_message(stale));
    int cfg_errors = 0;
    DoorCoreConfig cfg{config_from(eff, cfg_errors)};
    try { rc::door::apply_door_permanence(cfg.door, "../common/concept_manifest/door.concept.toml"); }   // run from door_concept/
    catch (const std::exception& e) { std::println("door permanence: {}", e.what()); return 2; }
    if (recess_prior_std > -1.5f)
    {
        cfg.door.door_recess_prior_std = recess_prior_std;
        std::println("probe: Door.RecessPriorStd overridden to {}", recess_prior_std);
    }
    if (phi_exhaustive) { cfg.door.replay_phi_exhaustive = true; std::println("probe: the leaf field is scored by its reference path (exhaustive_leaf)"); }
    if (ablate_hull) { cfg.door.replay_ablate_hull_midpoint = true; std::println("probe: the Task-W hull-mismatch term of the sides midpoint is OFF"); }
    std::println("tape: {} (DCIN v{}, agent {} '{}'); config: {} keys from the file, {} at code default, {} parse errors",
                 argv[1], version, hdr->agent_id, hdr->agent_name, eff.n_file, eff.n_default, cfg_errors);

    nbv_smoke.set_detector_envelope(rc::detect::DetectorEnvelope{cfg.door.detect_min_fill, cfg.door.detect_max_fill, cfg.door.detect_soft});
    ReplayWorld world(cfg.door, by_cycle);
    world.mirror_ = mirror;
    world.room_from_tape_ = room_from_tape;
    DoorCore core(cfg);
    if (detectors_path.empty() and cfg.door.exist_one_model and std::filesystem::exists("etc/door_detectors_fitted.csv"))
        detectors_path = "etc/door_detectors_fitted.csv";   // the agent's own choice under the flag (specificworker.cpp)
    if (not detectors_path.empty())
    {
        core.set_detectors(rc::door::core::load_detectors(detectors_path));
        const auto& t = core.detectors();
        std::println("detectors: {} -> zed hit {:.3f} fa {:.3f}, ricoh hit {:.3f} fa {:.3f}, geometry mu1_sd {:.2f}", detectors_path,
                     t.zed.hit_rate, t.zed.false_alarm, t.ricoh.hit_rate, t.ricoh.false_alarm, t.geometry.mu1_sd);
    }
    core.set_costs(rc::door::core::CostEstimator::load_or_default(costs_path));
    { const auto c = core.costs().costs(cfg.door.exist_max_room_s);
      std::println("costs: {} -> C_keep {:.2f} s, C_delete(ordinary) {:.2f} s", costs_path, c.keep_s, c.delete_ordinary_s); }
    world.set_fit(&core.fit());
    if (not restores_path.empty()) world.load_restores(restores_path);
    // A sink that only counts: the fit formats its stdout lines and CSV rows exactly as live (so the timing includes
    // that cost), and the tool writes no file.
    long diag_rows = 0;
    // --csv DIR: the fit's two logs and the existence log, as the live agent writes them (diff them against its own)
    std::ofstream ai2_csv, phi_csv, ex_csv, views_csv, stdout_csv, swing_csv;
    std::uint64_t diag_cycle = 0;   // the cycle being stepped, to stamp the core's stdout lines in --csv's stdout_diag.csv
    if (not csv_dir.empty())
    {
        ai2_csv.open(csv_dir + "/ai2_log.csv");
        phi_csv.open(csv_dir + "/ai2_log_phi.csv");
        ex_csv.open(csv_dir + "/door_existence_log.csv");
        views_csv.open(csv_dir + "/door_views_log.csv");
        views_csv << kViewsCsvHeader;
        swing_csv.open(csv_dir + "/leaf_swing_views.csv");   // DS1: the per-view swing evidence
        swing_csv << kSwingViewsCsvHeader;
        stdout_csv.open(csv_dir + "/stdout_diag.log");   // cycle<TAB>line: where a candidate place stood (tools/label_door_views.py)
        ai2_csv << kAi2CsvHeader;
        phi_csv << kPhiCsvHeader;
        ex_csv << kExistenceCsvHeader;
    }
    core.connect(&world, {.decision = {}, .diag = [&](const DiagRow& r)
    {
        ++diag_rows;
        if (r.stream == "ai2_log.csv" and ai2_csv.is_open()) ai2_csv << r.line;
        else if (r.stream == "ai2_log_phi.csv" and phi_csv.is_open()) phi_csv << r.line;
        else if (r.stream == "door_existence_log.csv" and ex_csv.is_open()) ex_csv << r.line;
        else if (r.stream == "door_views_log.csv" and views_csv.is_open()) views_csv << r.line;
        else if (r.stream == "leaf_swing_views.csv" and swing_csv.is_open()) swing_csv << r.line;
        else if (r.stream == "stdout")
        {
            if (stdout_csv.is_open()) stdout_csv << diag_cycle << '\t' << r.line;
            if (core_stdout) std::cout << r.line;
        }
    }});

    // the slices the tool does not rebuild — counted, so a tape that exercised them says so
    int n_exec = 0, n_anchor = 0, n_act = 0;
    for (const auto& d : *ref_all)
    {
        n_exec   += d.kind == static_cast<std::uint16_t>(K::AffExecuting);
        n_anchor += d.kind == static_cast<std::uint16_t>(K::AnchorHung);
        n_act    += d.kind == static_cast<std::uint16_t>(K::ActuatorRequest);
    }

    std::vector<DoorDecision> got, got_phi, got_exist, got_remove;
    std::uint64_t n = 0, first = 0, last = 0;
    int stepped = 0, media_only = 0;
    std::uint64_t seeded_room = 0;   // the room whose walls were seeded last (SpecificWorker::wall_seeded_room_)
    int n_seeds = 0, n_seed_rooms = 0;
    double step_ms_sum = 0.0, step_ms_max = 0.0, copy_ms_sum = 0.0;
    std::vector<double> step_ms;
    std::ofstream timing_out;
    if (not timing_path.empty()) { timing_out.open(timing_path); timing_out.imbue(std::locale::classic()); }
    std::ofstream recess_out;
    if (not recess_path.empty())
    {
        recess_out.open(recess_path); recess_out.imbue(std::locale::classic());
        recess_out << "cycle,door,recess,recess_sd,std_s,std_w,std_h,field_cells,field_dn,field_leaf_sd,field_wall_sd,step_ms,p_moved,omega_s,omega_d\n";
    }
    while (true)
    {
        auto in = read_input(f, version);
        if (not in.has_value()) break;
        if (in->cycle > until) break;
        if (n++ == 0) first = in->cycle;
        last = in->cycle;
        diag_cycle = in->cycle;
        if (jitter_ms > 0.0)
        {
            static std::uint64_t lcg = 0x9E3779B97F4A7C15ull;
            lcg = lcg * 6364136223846793005ull + 1442695040888963407ull;
            const double u = static_cast<double>(lcg >> 11) / 9007199254740992.0;   // [0, 1)
            const auto j_ns = static_cast<std::int64_t>(u * jitter_ms * 1e6);
            in->t_steady_ns += j_ns;
            in->t_wall_ms += j_ns / 1'000'000;
        }
        {   // the live snapshot's copy cost, proxied: one deep copy of the cycle's input (the packet, the sweep, the graph rows)
            const auto t0 = std::chrono::steady_clock::now();
            const DoorCycleInput copy = *in;
            copy_ms_sum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (copy.cycle != in->cycle) return 2;
        }
        if (strip_oracle and in->masks.has_value() and in->masks->valid and in->masks->ricoh_windows.empty() and in->robot.room_T_body.has_value())
        {   // ★STAND-IN FOR THE PRODUCER'S FOOTPRINT (approximate, and circular for the hits): a 120-degree window centred on the circular mean bearing
            // of this frame's ricoh slices. A frame with no ricoh slice gets none (state c: nothing looked). Replays the pooled-evidence accrual
            // as if the detector's strip were known; it is NOT a measurement of the real windows.
            const Vec2f cam(static_cast<float>(in->robot.room_T_body->coeff(0, 3)), static_cast<float>(in->robot.room_T_body->coeff(1, 3)));
            double sx = 0, sy = 0; int n = 0;
            for (const auto& sl : in->masks->slices)
                if (sl.source != 0 and sl.has_depth) { const double a = std::atan2(sl.centroid.y() - cam.y(), sl.centroid.x() - cam.x()); sx += std::cos(a); sy += std::sin(a); ++n; }
            if (n > 0)
            {
                const float c = static_cast<float>(std::atan2(sy, sx)), half = 2.0f * 3.14159265f / 6.0f;
                in->masks->ricoh_windows.push_back(Vec2f(c - half, c + half));
            }
        }
        world.begin_cycle(*in);
        if (world.room_id() == 0)
        {
            core.observe_media(*in);   // the old compute() returned before the tracker
            ++media_only;
        }
        else
        {
            const auto t0 = std::chrono::steady_clock::now();
            const auto out = core.step(*in);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            step_ms_sum += ms; step_ms_max = std::max(step_ms_max, ms); step_ms.push_back(ms);
            if (timing_out.is_open())
            {   // cycle ms n_live n_cand room, then the StepProfile stages of THIS step (ms)
                timing_out << in->cycle << ' ' << ms << ' ' << world.n_live() << ' ' << core.candidates().size() << ' ' << world.room_id();
                for (const double v : core.profile().ms) timing_out << ' ' << v;
                timing_out << ' ' << (in->bpearl.has_value() ? static_cast<long>(in->bpearl->pts_room.size()) : -1L);
                timing_out << '\n';
            }
            if (recess_out.is_open())
                for (const auto& [id, st] : world.fit_states())
                {
                    if (st == nullptr or not st->ai2_initialized) continue;
                    const auto& S = st->ai2_belief.covariance_full();
                    const auto sd = [&](int i) { return std::sqrt(std::max(0.0f, S(i, i))); };
                    recess_out << in->cycle << ',' << st->node_name << ',' << st->ai2_belief.recess() << ',' << sd(3) << ','
                               << sd(0) << ',' << sd(1) << ',' << sd(2) << ',' << st->dbg_field_cells << ',' << st->dbg_field_dn << ','
                               << st->dbg_field_leaf_sd << ',' << st->dbg_field_wall_sd << ',' << ms << ','
                               << st->ai2_belief.last_jump_p() << ',' << st->ai2_belief.log_volatility()(0) << ','
                               << st->ai2_belief.log_volatility()(3) << '\n';
                }
            core.reset_profile();   // per step, as the agent does
            ++stepped;
            // ★THE AGENT-SIDE PRODUCER THE CORE REACTS TO: a promoted room's walls are its door slots (SpecificWorker::step_wall_hypotheses,
            // one place per door width along every wall, once per room entry, after the cycle's step). Not on the tape, so rebuilt from the
            // room-promotion input the tape does carry (the room's outline and its proto flag). Only under the one-model flag, as the agent.
            // NOT replayed: the outline doorways (`room_doorways` node, not on the tape) and the restore of door notes from LTSM (the notes
            // are graph attributes the tape does not hold; the identity rows it does hold are not the notes' ledgers).
            if (seed_walls and cfg.door.exist_one_model and world.room_id() != seeded_room and world.room_polygon().size() >= 3
                and not core.room_is_proto() and not world.room_name().empty() and core.room_name() == world.room_name())
            {
                seeded_room = world.room_id();
                ++n_seed_rooms;
                const auto& poly = world.room_polygon();
                for (std::size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++)
                {
                    const Eigen::Vector2f e = poly[i] - poly[j];
                    const int k_n = static_cast<int>(e.norm() / cfg.door.door_prior_w_m);
                    for (int k = 0; k < k_n; ++k)
                        n_seeds += core.hypothesise_place(world.room_name(), poly[j] + e * ((static_cast<float>(k) + 0.5f) / static_cast<float>(k_n)), true) ? 1 : 0;
                }
            }
            for (const auto& d : out.decisions)
            {
                if (is_tracker_kind(d.kind)) got.push_back(d);
                if (d.kind == static_cast<std::uint16_t>(K::Phi)) got_phi.push_back(d);
                if (d.kind == static_cast<std::uint16_t>(K::Existence)) got_exist.push_back(d);
                if (d.kind == static_cast<std::uint16_t>(K::Remove)) got_remove.push_back(d);
            }
            // ★THE LIVE-ONLY BELIEF CONSUMERS, AS A SMOKE (fix for the rtD1g crash). The agent reads every door's belief
            // each cycle in paths the core does not own yet — the epistemic NBV planner, the dashboard's DOF table and
            // certainty, the published covariance — and one of them (EpistemicPlanner::compute, a DOF table sized for a
            // 4-state belief against the 3×3 reported Σ) asserted live where no replay could see it. Run them here on
            // every fitted door, every cycle; built without -DNDEBUG, an index error aborts the replay as it aborted
            // the agent. The NBV's proposal is not compared with anything (it is not on the tape): this is coverage.
            for (const auto& [id, st] : world.fit_states())
            {
                if (st == nullptr or not st->ai2_initialized) continue;
                const auto& b = st->ai2_belief;
                std::vector<Eigen::Vector2f> poly;
                for (const auto& v : world.room_polygon()) poly.emplace_back(v.x(), v.y());
                rc::nbv::Sensor sensor;
                // the Shadow's ZED (2i, 2K): ~110 x 70 deg, optical centre ~1.0 m above the floor in the room frame (shadow.json 0.945 + body)
                sensor.hfov_rad = 1.92f; sensor.vfov_rad = 1.22f; sensor.height_m = 1.0f;
                const auto prop = nbv_smoke.compute(b, cfg.door.ai2_range_noise_lat_per_m, cfg.door.ai2_sigma_base_m, sensor, {}, poly);
                if (look_log and in->robot.room_T_body.has_value())
                {
                    // Task E: the two prices on ONE scale (nats), as SpecificWorker prices them: the look = the NBV gain on the
                    // belief's REPORTED Σ; the approach = ValueApproach x P(complete | the reported width sigma).
                    const auto& pg = cfg.door.pragmatic;
                    const rc::door::Aperture ap = b.aperture();
                    const Eigen::Vector2f robot((*in->robot.room_T_body)(0, 3), (*in->robot.room_T_body)(1, 3));
                    rc::door::ApproachProblem apb;
                    apb.side = rc::door::approach_side(ap, robot, ap.across_u().dot(robot - ap.centre_xy()), 1.7f, poly);
                    apb.d_min = ap.w + 0.5f * pg.robot_passage_width_m + pg.swing_clearance_m;
                    apb.d_max = std::max(pg.actuation_reach_m, apb.d_min + 0.30f);
                    apb.d_min = std::min(apb.d_min, apb.d_max - 0.30f);
                    apb.sigma = pg.pose_sigma_floor_m; apb.sigma_arrival = pg.pose_sigma_floor_m;
                    apb.needed_w = pg.robot_passage_width_m + pg.passage_margin_m;
                    apb.sigma_w = std::sqrt(std::max(0.0f, b.covariance_reported()(1, 1)));
                    apb.footprint_r = 0.5f * pg.robot_passage_width_m + pg.passage_margin_m;
                    const auto ch = rc::door::choose_approach_pose(ap, apb, rc::door::ApproachMemory{}, 0);
                    const float p_reach = rc::door::reach_prob_at(ap, apb, robot);
                    const float approach_value = pg.value_approach * ch.p_complete_live;
                    float standoff = 0.0f, off_deg = 0.0f;
                    if (prop.valid)
                    {
                        const Eigen::Vector2f d = Eigen::Vector2f(prop.epistemic_target_x_m, prop.epistemic_target_y_m) - ap.centre_xy();
                        standoff = d.norm();
                        off_deg = std::acos(std::clamp(std::abs(d.dot(ap.across_u())) / std::max(1e-6f, d.norm()), 0.f, 1.f)) * 57.2958f;
                    }
                    std::println("LOOK {} cycle {} w {:.3f} sd_w_post {:.3f} sd_w_rep {:.3f} | look {:.3f} nats at {:.2f} m {:.1f} deg off the normal (valid {}) | "
                                 "approach {:.3f} (P(complete) {:.3f}, P(reach) {:.2f}) | robot-to-door {:.2f} m | d_look {:.2f} d_appr {:.2f}",
                                 st->node_name, in->cycle, b.state().w, std::sqrt(std::max(0.0f, b.covariance()(1, 1))), apb.sigma_w,
                                 prop.valid ? prop.epistemic_gain : 0.0f, standoff, off_deg, prop.valid ? 1 : 0,
                                 approach_value, ch.p_complete_live, p_reach, (robot - ap.centre_xy()).norm(),
                                 prop.valid ? (robot - Eigen::Vector2f(prop.epistemic_target_x_m, prop.epistemic_target_y_m)).norm() : 0.0f,
                                 (robot - Eigen::Vector2f(ch.pose.x, ch.pose.y)).norm());
                }
                const auto S = b.covariance_reported();
                double acc = rc::any_sigma_star(rc::kDoorDofs) ? rc::adequacy_gap_nats(rc::kDoorDofs, [&](std::size_t j) { return S(j, j); }) : 0.0;
                for (std::size_t j = 0; j < rc::kDoorDofs.size(); ++j) acc += S(static_cast<int>(j), static_cast<int>(j));
                acc += b.covariance()(0, 0) + b.recess_sd();
                belief_smoke_sum += acc;
                ++belief_smoke_runs;
            }
            if (hl_from <= hl_to and in->cycle >= hl_from and in->cycle <= hl_to and cfg.door.exist_one_model)
            {   // the hypothesis look as the agent builds it (SpecificWorker::step_candidate_looks): members -> questions -> best pose. No furniture on a tape.
                namespace hl = rc::door::hlook;
                std::vector<Eigen::Vector2f> poly;
                for (const auto& v : world.room_polygon()) poly.emplace_back(v.x(), v.y());
                std::vector<hl::Member> members;
                std::set<std::string> open_names;
                for (const auto& c : core.candidates())
                {
                    hl::Member m;
                    m.name = std::format("place_{}", c.key);
                    m.aperture = c.theta.aperture; m.leaf = c.theta.leaf; m.leaf_born = c.leaf_born;
                    const double pm = std::clamp(double(c.belief.p()), 1e-9, 1.0 - 1e-9);
                    m.L = std::log(pm) - std::log1p(-pm);
                    if (c.leaf_born) m.alts = core.leaf_alternatives(c);
                    else m.leaf.phi = std::acos(std::clamp(1.0f - std::clamp(cfg.door.ricoh_birth_p_open, 0.0f, 1.0f), -1.0f, 1.0f));
                    if (core.candidate_is_open(c)) open_names.insert(m.name);
                    members.push_back(std::move(m));
                }
                for (const auto& [id, st] : world.fit_states())
                {
                    if (st == nullptr or st->is_bearing_hypothesis or not st->ai2_initialized) continue;
                    hl::Member m;
                    m.name = st->node_name; m.aperture = st->aperture; m.leaf = st->leaf; m.L = st->belief.L();
                    m.restored_unseen = rc::door::restored_unseen(*st);
                    members.push_back(std::move(m));
                }
                const auto undecided = [&](const hl::Member& m) { return m.name.starts_with("place_") ? open_names.contains(m.name) : m.restored_unseen; };
                const std::vector<rc::nbv::Obstacle> furniture;
                const float radius = 0.5f * cfg.door.pragmatic.robot_passage_width_m;
                hl::Model model;
                model.camera.hfov_rad = 1.92f; model.camera.vfov_rad = 1.22f; model.camera.height_m = 1.0f; model.camera.env = core.detectors().zed.env;
                model.zed = core.detectors().zed; model.lidar = core.detectors().lidar; model.polygon = poly; model.furniture = furniture;
                model.wall_thickness_m = std::max(1e-3f, cfg.door.door_thickness_m); model.robot_radius_m = radius;
                const auto poses = hl::room_poses(poly, furniture, radius);
                std::vector<std::pair<std::string, std::string>> competing;
                {
                    std::map<std::uint64_t, std::string> door_name;
                    for (const auto& [id, st] : world.fit_states()) if (st != nullptr) door_name[id] = st->node_name;
                    const auto name_of = [&](const DoorCore::NodeRef& n) -> std::string
                    {
                        if (n.first == 'c') return std::format("place_{}", n.second);
                        const auto it = door_name.find(n.second);
                        return it != door_name.end() ? it->second : std::string{};
                    };
                    for (const auto& [a, b] : core.competing())
                        if (const auto na = name_of(a), nb = name_of(b); not na.empty() and not nb.empty()) competing.emplace_back(na, nb);
                }
                if (in->robot.room_T_body.has_value())
                    std::println("HLOOK cycle {} robot ({:.2f},{:.2f})", in->cycle, (*in->robot.room_T_body)(0, 3), (*in->robot.room_T_body)(1, 3));
                if (in->cycle % 20 == 0) for (const auto& [a, b] : competing) std::println("HLOOK cycle {} competes {} -- {}", in->cycle, a, b);
                for (const auto& q : hl::questions_from(members, competing, undecided))
                {
                    const auto w = hl::weights_of(q);
                    const auto t0 = std::chrono::steady_clock::now();
                    hl::LookCache& cache = hl_caches[q.key];
                    const hl::Best b = hl::best_look(q, poses, model, &cache);
                    const double bms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    (cache.hit ? hl_warm_ms : hl_cold_ms).push_back(bms);
                    std::string hs;
                    const hl::Scene sc = hl::make_scene(q, model);
                    for (std::size_t h = 0; h < q.hyps.size(); ++h)
                    {
                        std::string los;
                        for (std::size_t sl = 0; sl < sc.holes.size(); ++sl)
                            los += std::format(" los[{}|{}]={:.2f}", sl, h, b.valid ? hl::lidar_los(b.pose.xy, sc.holes[sl], sc.occ[h][sl]) : 0.f);
                        std::string ap = q.hyps[h].apertures.empty() ? "none" : std::format("ap@({:.2f},{:.2f}) w{:.2f} phi{:.2f}", q.hyps[h].apertures[0].centre_xy().x(), q.hyps[h].apertures[0].centre_xy().y(), q.hyps[h].apertures[0].w, q.hyps[h].leaves[0].phi);
                        hs += std::format("\n      h{} w {:.3f} {}{}", h, w[h], ap, los);
                    }
                    std::println("HLOOK cycle {} {} settled {} | best ({:.2f},{:.2f}) yaw {:.2f} eig {:.4f} nats ({:.1f} ms, {} poses){}", in->cycle, q.key, hl::settled(q) ? 1 : 0,
                                 b.pose.xy.x(), b.pose.xy.y(), b.pose.yaw, b.eig_nats, bms, poses.size(), hs);
                }
            }
            if (not trace_door.empty())
                for (const auto& [id, st] : world.fit_states())
                    if (st != nullptr and (trace_door == "*" or st->node_name == trace_door))
                    {
                        const auto& b = st->ai2_belief.state();
                        std::size_t mask_px = 0;   // the pixels of the slice the tracker assigned this cycle (0: none)
                        if (in->masks and st->frames_since_detection == 0 and st->assigned_mask_idx >= 0
                            and static_cast<std::size_t>(st->assigned_mask_idx) < in->masks->slices.size())
                        {
                            const auto& sl = in->masks->slices[static_cast<std::size_t>(st->assigned_mask_idx)];
                            mask_px = sl.pixel_end - sl.pixel_begin;
                        }
                        std::println("TRACE {} cycle {} L {:+.2f} | s {:.3f} w {:.3f} h {:.3f} d {:+.3f}±{:.3f} phi {:.3f}±{:.3f} | "
                                     "since_det {} mask {} px {} | zed q {:.3f} dL {:+.2f} geo dL {:+.2f} | "
                                     "robot {:.3f} {:.3f} | kappa {:.3f} | leaf c {:+.3f} {:+.3f} "
                                     "| ap {:+.3f} {:+.3f} yaw {:+.3f}",
                                     st->node_name, in->cycle, st->belief.L(), b.s, b.w, b.h, b.d, st->ai2_belief.recess_sd(),
                                     st->phi_est, st->phi_sigma, st->frames_since_detection, st->assigned_mask_idx, mask_px,
                                     st->exist_trace.zed_q, st->exist_trace.zed_dl, st->exist_trace.geo_dl,
                                     in->robot.room_T_body ? (*in->robot.room_T_body)(0, 3) : 0.0, in->robot.room_T_body ? (*in->robot.room_T_body)(1, 3) : 0.0, st->exist_trace.kappa,
                                     st->model.state().cx, st->model.state().cy, st->model.state().ap_cx,
                                     st->model.state().ap_cy, st->model.state().ap_yaw);
                    }
        }
        world.end_cycle();
    }
    std::println("replayed {} records (cycles {}..{}): stepped {}, media-only {}", n, first, last, stepped, media_only);
    if (cfg.door.exist_one_model) std::println("wall seeds: {} place(s) seeded in {} room entr{} ({})", n_seeds, n_seed_rooms, n_seed_rooms == 1 ? "y" : "ies", seed_walls ? "as the agent's step_wall_hypotheses" : "OFF: --no-seeds");
    std::println("live-only belief consumers (NBV planner, DOF table, reported Σ) ran {} times, clean (checksum {:.4g})",
                 belief_smoke_runs, belief_smoke_sum);
    for (int k = 0; k < 2; ++k)
    {
        const auto& c = core.counters(k);
        std::println("[birth-src {}] slices={} door={} no_support={} bearing_only={} no_cam={} wall_w0={} pushed={} ev>0={} "
                     "sum(wall_w)={:.2f} sum(w_after_pool)={:.2f} sum(ev)={:.3f} max(ev)={:.3f}", k == 0 ? "ZED" : "RICOH",
                     c.slices, c.door, c.no_support, c.bearing_only, c.no_cam, c.no_wall, c.pushed, c.pos_ev, c.w_wall,
                     c.w_pool, c.ev, c.ev_max);
    }
    std::println("removals decided by the core: {}; births without a recorded id: {}; not rebuilt: {} AffExecuting, "
                 "{} AnchorHung, {} ActuatorRequest rows on this tape", world.removed_, world.unmatched_creates_,
                 n_exec, n_anchor, n_act);
    // ── the doors alive at the END, with their belief (fix round 5: the tape gate counts BELIEVED doors, L > 0, and reports those
    //    between the delete line and the creation line as unresolved). identity_radius_m is the agent's SpecificWorker::
    //    identity_radius_m() (the tracker's own association gate as a radius); two apertures are the same hole within it + width.
    {
        const auto& dc = cfg.door;
        std::println("FINAL identity_radius_m={:.4f}", dc.tracker_detection_noise_m * std::sqrt(2.0f * dc.tracker_gate_mahalanobis));
        const Costs fc = core.costs().costs(dc.exist_max_room_s);
        for (const auto& [id, st] : world.fit_states())
        {
            if (st->is_bearing_hypothesis) continue;   // no depth: no place, no belief (the existence slice skips it too)
            const Vec2f xy = st->aperture.centre_xy();
            const float L = st->belief.L();
            std::println("FINAL door '{}' x={:.4f} y={:.4f} w={:.4f} L={:.4f} delete_line={:.4f} Sc={:.3f} Sp={:.3f} term={:.3f} prior={:.3f}", st->node_name, xy.x(), xy.y(),
                         st->aperture.w, L, decide(L, st->role, fc).delete_line, st->belief.Sc(), st->belief.Sp(), st->belief.saturation_term(), st->belief.prior.total());
        }
    }
    if (not step_ms.empty())
    {
        std::ranges::sort(step_ms);
        std::println("cost: DoorCore::step {:.3f} ms/step mean, p50 {:.3f}, p99 {:.3f}, max {:.3f} ms ({} fit diag rows formatted); "
                     "input deep copy {:.3f} ms/record mean",
                     step_ms_sum / static_cast<double>(step_ms.size()), step_ms[step_ms.size() / 2],
                     step_ms[std::min(step_ms.size() - 1, step_ms.size() * 99 / 100)], step_ms_max, diag_rows,
                     copy_ms_sum / static_cast<double>(n));
    }
    if (not hl_cold_ms.empty() or not hl_warm_ms.empty())
    {
        const auto mean = [](const std::vector<double>& v) { double a = 0; for (double x : v) a += x; return v.empty() ? 0.0 : a / double(v.size()); };
        std::println("cost: hlook best_look cold (tables rebuilt) {} calls {:.2f} ms mean; warm (tables reused) {} calls {:.2f} ms mean", hl_cold_ms.size(), mean(hl_cold_ms), hl_warm_ms.size(), mean(hl_warm_ms));
    }
    // ── Phi rows: every one, in order ──
    std::vector<DoorDecision> ref_phi;
    for (const auto& d : *ref_all)
        if (d.kind == static_cast<std::uint16_t>(K::Phi) and d.cycle <= until) ref_phi.push_back(d);
    int phi_mismatch = 0;
    {
        struct FieldDiff { double max_abs = 0, max_rel = 0; long n = 0; std::string first; };
        FieldDiff fa, fb, fc, fd;
        long equal = 0, key_diff = 0;
        const std::size_t m = std::max(ref_phi.size(), got_phi.size());
        const auto note = [](FieldDiff& fd_, double r, double g, const DoorDecision& d, const char* name)
        {
            if (r == g) return;
            ++fd_.n;
            const double ad = std::abs(g - r);
            fd_.max_abs = std::max(fd_.max_abs, ad);
            fd_.max_rel = std::max(fd_.max_rel, ad / std::max(1e-12, std::abs(r)));
            if (fd_.first.empty()) fd_.first = std::format("cycle {} {} {}: ref {:.9g} replay {:.9g}", d.cycle, d.name, name, r, g);
        };
        for (std::size_t i = 0; i < m; ++i)
        {
            const DoorDecision* r = i < ref_phi.size() ? &ref_phi[i] : nullptr;
            const DoorDecision* g = i < got_phi.size() ? &got_phi[i] : nullptr;
            if (r and g and *r == *g) { ++equal; continue; }
            ++phi_mismatch;
            if (r and g and jitter_ms > 0.0 and r->t_ms != g->t_ms)   // the stamp moved with the probe: compare the rest
            {
                DoorDecision gg = *g;
                gg.t_ms = r->t_ms;
                if (*r == gg) { ++equal; --phi_mismatch; continue; }
            }
            if (not (r and g) or r->cycle != g->cycle or r->door_id != g->door_id or r->name != g->name
                or (r->t_ms != g->t_ms and jitter_ms <= 0.0))
            {
                if (++key_diff <= 3)
                    std::println("  PHI row #{} differs in its KEY: ref {} / replay {}", i, r ? show(*r) : std::string{"(none)"},
                                 g ? show(*g) : std::string{"(none)"});
                continue;
            }
            note(fa, r->a, g->a, *r, "phi_est"); note(fb, r->b, g->b, *r, "phi_sigma");
            note(fc, r->c, g->c, *r, "measured"); note(fd, r->d, g->d, *r, "phi_support");
        }
        std::println("\nPHI rows: reference {}, replay {}; {} bit-equal, {} differ ({} in cycle/door/name)",
                     ref_phi.size(), got_phi.size(), equal, phi_mismatch, key_diff);
        const auto line = [](const char* nm, const FieldDiff& x)
        {
            if (x.n == 0) std::println("  {:<11}: all equal", nm);
            else std::println("  {:<11}: {} rows differ, max |diff| {:.3g}, max rel {:.3g}; first {}", nm, x.n, x.max_abs, x.max_rel, x.first);
        };
        line("phi_est", fa); line("phi_sigma", fb); line("measured", fc); line("phi_support", fd);
    }

    // ── Existence rows: every one, in order (a = L, b = p_exists, c,d = the fitted centre) ──
    std::vector<DoorDecision> ref_exist, ref_remove;
    for (const auto& d : *ref_all)
    {
        if (d.cycle > until) continue;
        if (d.kind == static_cast<std::uint16_t>(K::Existence)) ref_exist.push_back(d);
        if (d.kind == static_cast<std::uint16_t>(K::Remove)) ref_remove.push_back(d);
    }
    int exist_mismatch = 0;
    {
        struct FieldDiff { double max_abs = 0; long n = 0; std::string first; };
        FieldDiff fa, fb, fc, fd;
        long equal = 0, key_diff = 0;
        std::string first_diff;
        // per door: the first cycle whose row differs, and how far L drifted at most
        std::map<std::string, std::pair<std::uint64_t, double>> per_door;
        const std::size_t m = std::max(ref_exist.size(), got_exist.size());
        const auto note = [](FieldDiff& x, double r, double g, const DoorDecision& d, const char* nm)
        {
            if (r == g) return;
            ++x.n;
            x.max_abs = std::max(x.max_abs, std::abs(g - r));
            if (x.first.empty()) x.first = std::format("cycle {} {} {}: ref {:.9g} replay {:.9g}", d.cycle, d.name, nm, r, g);
        };
        for (std::size_t i = 0; i < m; ++i)
        {
            const DoorDecision* r = i < ref_exist.size() ? &ref_exist[i] : nullptr;
            const DoorDecision* g = i < got_exist.size() ? &got_exist[i] : nullptr;
            if (r and g and *r == *g) { ++equal; continue; }
            ++exist_mismatch;
            if (first_diff.empty()) first_diff = std::format("ref {} / replay {}", r ? show(*r) : "(none)", g ? show(*g) : "(none)");
            if (not (r and g) or r->cycle != g->cycle or r->door_id != g->door_id or r->name != g->name or r->t_ms != g->t_ms)
            {
                if (++key_diff <= 3)
                    std::println("  EXISTENCE row #{} differs in its KEY: ref {} / replay {}", i, r ? show(*r) : std::string{"(none)"},
                                 g ? show(*g) : std::string{"(none)"});
                continue;
            }
            note(fa, r->a, g->a, *r, "L"); note(fb, r->b, g->b, *r, "p_exists");
            note(fc, r->c, g->c, *r, "x"); note(fd, r->d, g->d, *r, "y");
            auto& pd = per_door[r->name];
            if (pd.first == 0) pd.first = r->cycle;
            pd.second = std::max(pd.second, std::abs(g->a - r->a));
        }
        std::println("\nEXISTENCE rows: reference {}, replay {}; {} bit-equal, {} differ ({} in cycle/door/name/t)",
                     ref_exist.size(), got_exist.size(), equal, exist_mismatch, key_diff);
        const auto line = [](const char* nm, const FieldDiff& x)
        {
            if (x.n == 0) std::println("  {:<9}: all equal", nm);
            else std::println("  {:<9}: {} rows differ, max |diff| {:.3g}; first {}", nm, x.n, x.max_abs, x.first);
        };
        line("L", fa); line("p_exists", fb); line("x", fc); line("y", fd);
        for (const auto& [name, v] : per_door)
            std::println("  {}: first differing row at cycle {}, max |ΔL| {:.3g}", name, v.first, v.second);
        if (not first_diff.empty()) std::println("  first difference: {}", first_diff);
    }
    int remove_mismatch = 0;
    {
        std::println("\nREMOVE decisions: reference {}, replay {}", ref_remove.size(), got_remove.size());
        const std::size_t m = std::max(ref_remove.size(), got_remove.size());
        for (std::size_t i = 0; i < m; ++i)
        {
            const DoorDecision* r = i < ref_remove.size() ? &ref_remove[i] : nullptr;
            const DoorDecision* g = i < got_remove.size() ? &got_remove[i] : nullptr;
            if (r and g and *r == *g) { std::println("  EQUAL  {}", show(*r)); continue; }
            ++remove_mismatch;
            std::println("  DIFF #{}:\n     ref    {}\n     replay {}", i, r ? show(*r) : std::string{"(none)"},
                         g ? show(*g) : std::string{"(none)"});
        }
    }

    // the diff: the tracker kinds, in order, every field
    std::println("\nreference (live run) tracker decisions: {}   replay: {}", ref.size(), got.size());
    if (verbose)
    {
        for (const auto& d : ref) std::println("  ref    {}", show(d));
        for (const auto& d : got) std::println("  replay {}", show(d));
    }
    int mismatches = 0;
    const std::size_t m = std::max(ref.size(), got.size());
    for (std::size_t i = 0; i < m; ++i)
    {
        const DoorDecision* a = i < ref.size() ? &ref[i] : nullptr;
        const DoorDecision* b = i < got.size() ? &got[i] : nullptr;
        if (a != nullptr and b != nullptr and *a == *b)
        {
            std::println("  EQUAL  {}", show(*a));
            continue;
        }
        ++mismatches;
        std::println("  DIFF #{}:", i);
        std::println("     ref    {}", a ? show(*a) : std::string{"(none)"});
        std::println("     replay {}", b ? show(*b) : std::string{"(none)"});
        if (a and b)
        {
            std::string fields;
            if (a->cycle != b->cycle) fields += " cycle";
            if (a->t_ms != b->t_ms) fields += " t_ms";
            if (a->kind != b->kind) fields += " kind";
            if (a->door_id != b->door_id) fields += " door_id";
            if (a->name != b->name) fields += " name";
            if (a->a != b->a) fields += std::format(" a(Δ={:.3g})", b->a - a->a);
            if (a->b != b->b) fields += std::format(" b(Δ={:.3g})", b->b - a->b);
            if (a->c != b->c) fields += " c";
            if (a->d != b->d) fields += " d";
            if (a->note != b->note) fields += " note";
            std::println("     fields:{}", fields);
        }
    }
    std::println("\nTRACKER {}: {} decision(s) compared, {} mismatch(es)", mismatches == 0 ? "EQUAL" : "DIFFERENT", m, mismatches);
    std::println("PHI     {}: {} row(s) compared, {} mismatch(es)", phi_mismatch == 0 ? "EQUAL" : "DIFFERENT",
                 std::max(ref_phi.size(), got_phi.size()), phi_mismatch);
    std::println("EXIST   {}: {} row(s) compared, {} mismatch(es)", exist_mismatch == 0 ? "EQUAL" : "DIFFERENT",
                 std::max(ref_exist.size(), got_exist.size()), exist_mismatch);
    std::println("REMOVE  {}: {} decision(s) compared, {} mismatch(es)", remove_mismatch == 0 ? "EQUAL" : "DIFFERENT",
                 std::max(ref_remove.size(), got_remove.size()), remove_mismatch);
    return (mismatches == 0 and phi_mismatch == 0 and exist_mismatch == 0 and remove_mismatch == 0) ? 0 : 1;
}
