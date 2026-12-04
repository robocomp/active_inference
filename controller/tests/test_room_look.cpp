// test_room_look — the room look (controller/src/room_look.h): coverage of the room boundary by the ZED wedge over the stay's
// camera poses, and the in-place turn that covers what is left. Pure: no DSR.
// Build + run (from controller/):
//   g++ -std=c++23 -O1 -Wall -Wextra -Isrc tests/test_room_look.cpp -o /tmp/trl && /tmp/trl tests/data/room_look_bathroom_stays.txt
// The data file: the bathroom (room_2) polygon and toilet centre of the BASE world threerooms-piso.wbt, and the first-bathroom-stay
// ground-truth poses of g1x_tour S02, S05, S06 (the three stays whose toilet was never in the FoV — toilet-view-check.md).
#include <charconv>
#include <clocale>
#include <cmath>
#include <fstream>
#include <map>
#include <numbers>
#include <print>
#include <sstream>
#include <string>
#include <vector>

#include "../src/room_look.h"

namespace
{
using rc::look::CamPose;
using rc::look::Coverage;
using rc::look::P;
int fails = 0, checks = 0;
int aligner_ended_early = 0;   ///< looks the aligner ended before the coverage did (must stay 0)
void check(bool ok, const std::string &what) { ++checks; if (not ok) { ++fails; std::println("FAIL: {}", what); } }

constexpr double kHfov = 1.9198;         // the sim ZED: 2·atan(W/2fx) = 110 deg (FD1); live it is read from the zed node
constexpr double kBack = 0.075;          // ZED behind the base origin (ROBOT_GEOMETRY.md)
constexpr double kTurnStep = 0.1;        // rad per simulated cycle (1 rad/s at 10 Hz)
constexpr double kAlignTol = 0.06;       // the trajectory controller's align tolerance (align_yaw_tol_rad)

// Webots / controller convention: base yaw 0 faces +y, the optical axis is yaw + pi/2; the camera sits kBack behind the base.
CamPose cam_of(double x, double y, double yaw)
{
    const double h = yaw + std::numbers::pi / 2.0;
    return {{x - kBack * std::cos(h), y - kBack * std::sin(h)}, h};
}

bool seg_cross(P a, P b, P c, P d)
{
    const auto o = [](P p, P q, P r) { return rc::look::cross(q - p, r - p); };
    const double d1 = o(c, d, a), d2 = o(c, d, b), d3 = o(a, b, c), d4 = o(a, b, d);
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0));
}
/// target point in the camera wedge with a clear sight line (polygon walls only)
bool in_view(const CamPose &cp, P t, const std::vector<P> &poly)
{
    const P v = t - cp.c;
    if (std::abs(std::remainder(std::atan2(v.y, v.x) - cp.heading, 2.0 * std::numbers::pi)) > 0.5 * kHfov) return false;
    for (std::size_t i = 0; i < poly.size(); ++i)
        if (seg_cross(cp.c, t, poly[i], poly[(i + 1) % poly.size()])) return false;
    return true;
}

struct LookRun { bool done = false; int steps = 0; bool saw_target = false; double turned = 0.0; };
/// The in-place look as the controller runs it: each cycle add the pose, take the held gaze step (Gaze), turn toward it (at most
/// kTurnStep). The aligner's arrival (within kAlignTol of the facing it is handed) ends the step — as live, that is the end of the
/// look, so every look below must end with the coverage done, not by the aligner arriving early.
LookRun simulate_look(Coverage &cov, CamPose cp, std::optional<P> target = std::nullopt, const std::vector<P> *poly = nullptr,
                      int max_steps = 10000)
{
    LookRun r;
    rc::look::Gaze gaze;
    for (; r.steps < max_steps; ++r.steps)
    {
        cov.add(cp);
        if (target and poly and in_view(cp, *target, *poly)) r.saw_target = true;
        const auto aim = gaze.step(cov.look_heading(cp), cp.heading, kAlignTol);
        if (not aim) { r.done = true; return r; }
        const double err = std::remainder(*aim - cp.heading, 2.0 * std::numbers::pi);
        if (std::abs(err) <= kAlignTol) { r.done = true; ++aligner_ended_early; return r; }   // the aligner arrived first: an early end
        const double step = std::clamp(err, -kTurnStep, kTurnStep);
        cp.heading += step;
        r.turned += std::abs(step);
    }
    return r;
}

std::vector<P> rect(double x0, double y0, double x1, double y1) { return {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}}; }
std::vector<P> ell() { return {{0, 0}, {6, 0}, {6, 3}, {3, 3}, {3, 6}, {0, 6}}; }   // L-shaped, reflex vertex at (3,3)

std::optional<double> num(std::string_view s)
{
    double v = 0.0;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    if (r.ec != std::errc{}) return std::nullopt;
    return v;
}
struct Data { std::vector<P> poly; P target; std::map<std::string, std::vector<std::array<double, 3>>> runs; };
std::optional<Data> load(const char *path)
{
    std::ifstream f(path);
    if (not f) return std::nullopt;
    Data d;
    std::string line, run;
    while (std::getline(f, line))
    {
        if (line.empty() or line[0] == '#') continue;
        std::vector<std::string> tok;
        for (std::size_t i = 0; i < line.size();)
        {
            const auto j = line.find(' ', i);
            tok.push_back(line.substr(i, j == std::string::npos ? std::string::npos : j - i));
            if (j == std::string::npos) break;
            i = j + 1;
        }
        if (tok[0] == "poly") for (std::size_t i = 1; i + 1 < tok.size(); i += 2) d.poly.push_back({*num(tok[i]), *num(tok[i + 1])});
        else if (tok[0] == "target") d.target = {*num(tok[1]), *num(tok[2])};
        else if (tok[0] == "run") run = tok[1];
        else if (tok.size() == 4) d.runs[run].push_back({*num(tok[1]), *num(tok[2]), *num(tok[3])});
    }
    return d;
}
}  // namespace

int main(int argc, char **argv)
{
    std::setlocale(LC_ALL, "");   // CLAUDE.md: parse as the agent would (es_ES: comma decimals) — from_chars must not care

    {   // geometry: a full turn in a convex room sees the whole boundary; one wedge sees about hfov's share
        Coverage c; c.set_hfov(kHfov); c.set_polygon({{0, 0}, {4, 0}, {4, 4}, {0, 4}});
        c.add({{2, 2}, 0.0});
        const double perim = 16.0, left = c.uncovered_length();
        check(left > 0.6 * perim and left < 0.8 * perim, std::format("one wedge from the centre covers its share (left {:.2f} of 16)", left));
        for (int k = 0; k < 64; ++k) c.add({{2, 2}, k * 2.0 * std::numbers::pi / 64.0});
        check(c.uncovered_length() == 0.0, std::format("a full turn covers every wall (left {:.3g})", c.uncovered_length()));
        check(not c.look_heading({{2, 2}, 0.0}).has_value(), "nothing left: no look");
    }
    {   // occlusion: in the L, from the bottom arm's far end, the top arm's far walls are hidden behind the reflex corner
        Coverage c; c.set_hfov(kHfov); c.set_polygon(ell());
        for (int k = 0; k < 64; ++k) c.add({{5.5, 1.5}, k * 2.0 * std::numbers::pi / 64.0});
        check(c.uncovered_from({5.5, 1.5}).empty(), "L: a full turn covers all visible from there");
        check(c.uncovered_length() > 3.0, std::format("L: the hidden arm stays uncovered ({:.2f} m)", c.uncovered_length()));
        check(not c.uncovered_from({1.0, 5.0}).empty(), "L: from the other arm the hidden walls are visible and uncovered");
    }
    {   // acceptance 1 (synthetic): entry facing AWAY from a target 2 m behind; the look brings it into the wedge
        const auto room = rect(0, 0, 5, 4);
        for (const double away : {-std::numbers::pi / 2, 0.0, 2.5})   // several headings, target always straight behind
        {
            const P at{2.5, 1.0};
            const P target{at.x - 2.0 * std::cos(away), at.y - 2.0 * std::sin(away)};
            if (target.x <= 0 or target.x >= 5 or target.y <= 0 or target.y >= 4) continue;
            Coverage c; c.set_hfov(kHfov); c.set_polygon(room);
            const CamPose cp{at, away};
            check(not in_view(cp, target, room), "setup: the target starts out of view");
            const auto r = simulate_look(c, cp, target, &room);
            check(r.done, std::format("look ends (heading {:.2f}, {} steps)", away, r.steps));
            check(r.saw_target, std::format("the target behind came into view during the look (heading {:.2f})", away));
            check(r.turned <= 2.0 * std::numbers::pi, std::format("no endless spin: turned {:.2f} rad", r.turned));
        }
    }
    {   // the turn takes the cheaper way: uncovered just CW of the wedge -> turn CW
        Coverage c; c.set_hfov(kHfov); c.set_polygon(rect(0, 0, 10, 10));
        for (int k = 0; k <= 40; ++k) c.add({{5, 5}, 0.0 + k * (3.0 / 40.0)});   // swept CCW 0..3 rad already
        const auto aim = c.look_heading({{5, 5}, 0.0});
        check(aim.has_value() and *aim < 0.0, std::format("cheaper way is CW (aim {:.2f})", aim.value_or(99)));
    }
    {   // acceptance 2: termination in a convex room and an L, from many poses and headings; motion then look
        for (const auto &[name, poly] : {std::pair{"convex", rect(0, 0, 6, 4)}, std::pair{"L", ell()}})
        {
            int worst = 0;
            bool all_done = true;
            for (int i = 0; i < 5; ++i)
                for (int k = 0; k < 8; ++k)
                {
                    const P at = std::string(name) == "L" ? P{0.5 + i * 0.5, 0.6 + i * 0.4} : P{0.6 + i * 1.1, 0.5 + i * 0.7};
                    Coverage c; c.set_hfov(kHfov); c.set_polygon(poly);
                    const auto r = simulate_look(c, {at, k * std::numbers::pi / 4.0});
                    all_done = all_done and r.done and r.turned <= 2.0 * std::numbers::pi;
                    worst = std::max(worst, r.steps);
                    check(c.uncovered_from(at).empty() or r.done, "ended");
                }
            check(all_done, std::format("{}: every look ends within one turn (worst {} steps)", name, worst));
        }
        // motion: drive the L's bottom arm then up the other arm, heading along the path; then the look at the end
        Coverage c; c.set_hfov(kHfov); c.set_polygon(ell());
        for (int s = 0; s <= 40; ++s) c.add({{0.5 + s * 0.1, 1.5}, 0.0});          // east along the bottom arm
        const double before = c.uncovered_length();
        const auto r = simulate_look(c, {{4.5, 1.5}, 0.0});
        check(r.done and c.uncovered_from({4.5, 1.5}).empty(), "L after motion: the look at the place completes");
        check(c.uncovered_length() < before, "the look adds what motion did not cover");
    }
    {   // late polygon: poses before the polygon count once it arrives
        Coverage c; c.set_hfov(kHfov);
        for (int k = 0; k < 64; ++k) c.add({{2, 2}, k * 2.0 * std::numbers::pi / 64.0});
        check(not c.look_heading({{2, 2}, 0.0}).has_value(), "no polygon: no look (nothing to judge)");
        c.set_polygon(rect(0, 0, 4, 4));
        check(c.uncovered_length() == 0.0, "late polygon: the earlier full turn counts");
        check(c.kept_poses() < 64, std::format("and the poses are pruned to the ones that add coverage ({})", c.kept_poses()));
        // a changed polygon (the room grew an arm hidden from where the robot turned): the replayed poses do not cover it, the look
        // from there has nothing to add (ends at once), and a look from the new arm covers it and ends
        Coverage g; g.set_hfov(kHfov); g.set_polygon(rect(0, 0, 6, 3));
        for (int k = 0; k < 64; ++k) g.add({{5.5, 1.5}, k * 2.0 * std::numbers::pi / 64.0});
        check(g.uncovered_length() == 0.0, "the bottom arm alone: covered by the full turn");
        g.set_polygon(ell());
        check(g.uncovered_length() > 0.0, std::format("changed polygon: the new arm is uncovered ({:.2f} m)", g.uncovered_length()));
        check(not g.look_heading({{5.5, 1.5}, 0.0}).has_value(), "from the old spot nothing visible is left: no look");
        const auto r = simulate_look(g, {{1.5, 4.5}, 0.0});
        check(r.done and g.uncovered_from({1.5, 4.5}).empty(), std::format("from the new arm the look ends, all visible covered ({} steps)", r.steps));
        // a polygon changing EVERY cycle during the look (a refit jittering by a millimetre): it still ends
        Coverage j; j.set_hfov(kHfov);
        rc::look::Gaze gz;
        CamPose cp{{2, 2}, -1.0};
        int n = 0;
        bool ended = false;
        for (; n < 2000 and not ended; ++n)
        {
            const double e = 0.001 * (n % 3);
            j.set_polygon(rect(0, 0, 4 + e, 4 - e));
            j.add(cp);
            const auto aim = gz.step(j.look_heading(cp), cp.heading, kAlignTol);
            if (not aim or std::abs(std::remainder(*aim - cp.heading, 2 * std::numbers::pi)) <= kAlignTol) ended = true;
            else cp.heading += std::clamp(std::remainder(*aim - cp.heading, 2 * std::numbers::pi), -kTurnStep, kTurnStep);
        }
        check(ended, std::format("jittering polygon: the look still ends ({} steps)", n));
    }
    {   // acceptance 1: the three failing bathroom stays (base world polygon, gt poses)
        const auto d = load(argc > 1 ? argv[1] : "tests/data/room_look_bathroom_stays.txt");
        check(d.has_value() and d->poly.size() >= 3 and d->runs.size() == 3, "bathroom data loaded");
        if (d.has_value())
            for (const auto &[tag, poses] : d->runs)
            {
                bool motion_saw = false;
                for (const auto &[x, y, yaw] : poses) motion_saw = motion_saw or in_view(cam_of(x, y, yaw), d->target, d->poly);
                check(not motion_saw, std::format("{}: setup — the toilet was never in view during the real stay", tag));
                // (a) the entry pose: the look from where the robot came in
                {
                    Coverage c; c.set_hfov(kHfov); c.set_polygon(d->poly);
                    const auto &[x, y, yaw] = poses.front();
                    const auto r = simulate_look(c, cam_of(x, y, yaw), d->target, &d->poly);
                    check(r.done and r.saw_target, std::format("{}: look at the ENTRY pose ({:.2f},{:.2f}) brings the toilet into view "
                                                               "({} steps, {:.2f} rad)", tag, x, y, r.steps, r.turned));
                    std::println("  {} entry ({:.2f},{:.2f}) facing {:.0f} deg: look turned {:.2f} rad in {} steps, toilet seen {}", tag, x, y,
                                 (yaw + std::numbers::pi / 2) * 180 / std::numbers::pi, r.turned, r.steps, r.saw_target);
                }
                // (b) the real stay's motion credited, then the look at every pose the robot actually held with a sight line to the
                //     toilet (from the west arm the wall x=-1.61 hides it: no turn there can see it, nor should the test ask one to)
                {
                    Coverage c; c.set_hfov(kHfov); c.set_polygon(d->poly);
                    int saw = 0, los = 0;
                    for (const auto &[x, y, yaw] : poses)
                    {
                        const CamPose cp = cam_of(x, y, yaw);
                        c.add(cp);
                        if (not in_view({cp.c, std::atan2(d->target.y - cp.c.y, d->target.x - cp.c.x)}, d->target, d->poly)) continue;
                        ++los;
                        Coverage trial = c;
                        const auto r = simulate_look(trial, cp, d->target, &d->poly);
                        if (r.done and r.saw_target) ++saw;
                    }
                    check(los > 0 and saw == los, std::format("{}: after the stay's own motion, a look from ANY of its {} poses with a sight "
                                                              "line ({} of {}) sees the toilet ({} did)", tag, los, los, poses.size(), saw));
                    std::println("  {} after motion: {} of {} poses have a sight line; the look from each sees the toilet: {}/{}", tag, los,
                                 poses.size(), saw, los);
                }
            }
    }
    check(aligner_ended_early == 0, std::format("no look was ended by the aligner before the coverage ({} were)", aligner_ended_early));
    std::println("test_room_look: {}/{} checks passed", checks - fails, checks);
    return fails == 0 ? 0 : 1;
}
