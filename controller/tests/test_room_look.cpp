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
#include <functional>
#include <map>
#include <numbers>
#include <print>
#include <random>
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


// ── fix round 1: the LIVE loop — camera centre on the 7.5 cm mount, pose noise at the localiser's sigma, credit and plan from
//    (optionally) DIFFERENT noisy samples, the pivot stopping up to its tolerance short ─────────────────────────────────────────
constexpr double kRelTol = 0.035;                       // RelativeMotion::Params::yaw_tol_rad (its own pivot tolerance)
const rc::look::P kMount{0.0, -kBack};                  // zed in the robot frame (x right, y forward), ROBOT_GEOMETRY.md
// the localiser's relative pose sigma (config.toml [Policy] SigmaRelXyM 0.011 m / SigmaRelYawRad 0.013 rad) and the ZED's
// angular resolution 1/fx (shadow.json cam_rgb_focalx 448 px)
const rc::look::Sigma kSigma{.xy = 0.011, .yaw = 0.013, .pixel = 1.0 / 448.0};

struct EntryRun { bool ended = false; int orders = 0; double turned = 0.0; bool saw_target = false; std::string why;
                  std::optional<double> target_at;   ///< base turn accumulated when the target first entered the FoV
                  std::optional<double> first_order;  ///< the first order the executor ACCEPTED (signed rad)
                  int refused = 0, failed = 0; };
/// The turn executor's world: `clear(start_theta, turn)` = the largest clear prefix of a pivot from `start_theta` (the swept-footprint
/// test start() applies); `fails_after(turn)` = how far a started turn really gets before the executor gives up (the local policy's
/// "cannot continue"), nullopt = it completes.
struct Executor
{
    std::function<double(double, double)> clear = [](double, double turn) { return turn; };
    std::function<std::optional<double>(double, double)> fails_after = [](double, double) -> std::optional<double> { return std::nullopt; };
};
EntryRun simulate_entry(Coverage &cov, rc::look::Rig truth, const rc::look::Sigma &sg, double noise_scale, bool mismatch,
                        std::mt19937 &rng, std::optional<P> target = std::nullopt, const std::vector<P> *poly = nullptr,
                        const rc::look::Sigma &noise_sigma = kSigma, const Executor &ex = {})
{
    std::normal_distribution<double> n01(0.0, 1.0);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const auto noisy = [&](rc::look::Rig r)
    {
        r.base.x += noise_scale * noise_sigma.xy * n01(rng);
        r.base.y += noise_scale * noise_sigma.xy * n01(rng);
        r.theta += noise_scale * noise_sigma.yaw * n01(rng);
        return r;
    };
    EntryRun out;
    rc::look::EntryLook el;
    rc::look::TurnBudget budget;
    bool turning = false;
    const auto credit = [&]
    {
        const auto m = noisy(truth);                    // the pose the controller reads and credits this cycle
        cov.add(m.cam(m.theta), sg);
        if (turning) budget.observe(m.cam(m.theta).heading);   // m2: only while an order runs
        if (target and poly and not out.saw_target and in_view(truth.cam(truth.theta), *target, *poly))
        { out.saw_target = true; out.target_at = out.turned; }
        return m;
    };
    for (int guard = 0; guard < 200; ++guard)
    {
        const auto credited = credit();
        const auto planned_from = mismatch ? noisy(truth) : credited;
        const double th0 = truth.theta;
        const auto order = el.next(cov.options(planned_from, sg), cov.covered_length(), [&](double t) { return ex.clear(th0, t); }, kRelTol,
                                   budget, out.why);
        if (not order) { out.ended = true; out.orders = el.orders(); return out; }
        if (std::abs(ex.clear(th0, *order)) < std::abs(*order)) { ++out.refused; el.ended(*order, false); continue; }   // start() refuses
        if (not out.first_order) out.first_order = *order;
        // the pivot: kTurnStep per cycle, stopping up to its own tolerance short — or failing part way
        const auto fail = ex.fails_after(th0, *order);
        const double goal = fail ? std::copysign(*fail, *order) : *order - std::copysign(kRelTol * u01(rng), *order);
        double done = 0.0;
        turning = true;
        budget.last.reset();
        while (std::abs(goal - done) > 1e-9)
        {
            const double st = std::clamp(goal - done, -kTurnStep, kTurnStep);
            truth.theta += st;
            done += st;
            out.turned += std::abs(st);   // what the base really turned (the budget itself reads the noisy measured heading)
            credit();
        }
        turning = false;
        if (fail) ++out.failed;
        el.ended(*order, not fail.has_value());
    }
    out.orders = el.orders();
    return out;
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
    {   // fix round 1 (review I1): termination in the LIVE loop — mount 7.5 cm off the rotation centre, pose noise at the
        // localiser's sigma, credit and plan from different noisy samples, the pivot stopping short — in the L (non-convex) room,
        // the bathroom polygon, and a convex room; every look must end within the turn budget (2 pi + one pivot tolerance)
        std::mt19937 rng(7);
        const auto d = load(argc > 1 ? argv[1] : "tests/data/room_look_bathroom_stays.txt");
        std::vector<std::pair<std::string, std::vector<P>>> rooms{{"L", ell()}, {"convex", rect(0, 0, 6, 4)}};
        if (d.has_value()) rooms.emplace_back("bathroom", d->poly);
        std::map<std::string, int> why;
        int looks = 0, bad = 0, worst_orders = 0;
        double worst_turn = 0.0;
        for (const auto &[name, poly] : rooms)
        {
            // poses: a grid inside the room's bounding box, those inside the polygon (a ray-cast via in_view's wall test)
            double x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
            for (const auto &v : poly) { x0 = std::min(x0, v.x); y0 = std::min(y0, v.y); x1 = std::max(x1, v.x); y1 = std::max(y1, v.y); }
            for (int i = 1; i < 8; ++i)
                for (int j = 1; j < 8; ++j)
                {
                    const P at{x0 + (x1 - x0) * i / 8.0, y0 + (y1 - y0) * j / 8.0};
                    int crossings = 0;   // point in polygon: crossings of a ray to the right
                    for (std::size_t k = 0; k < poly.size(); ++k)
                    {
                        const P a = poly[k], b = poly[(k + 1) % poly.size()];
                        if ((a.y > at.y) != (b.y > at.y) and at.x < a.x + (at.y - a.y) * (b.x - a.x) / (b.y - a.y)) ++crossings;
                    }
                    if (crossings % 2 == 0) continue;
                    for (const bool mismatch : {false, true})
                        for (const double noise : {0.0, 1.0, 3.0})
                            for (const bool exact : {false, true})   // exact: judged with sigma 0 though the pose is noisy
                        {
                            Coverage c; c.set_hfov(kHfov); c.set_polygon(poly);
                            const rc::look::Rig rig{at, (i * 7 + j) * 0.7, kMount, 0.0};
                            const auto r = simulate_entry(c, rig, exact ? rc::look::Sigma{} : kSigma, noise, mismatch, rng);
                            ++looks;
                            ++why[r.why.substr(0, r.why.find(" ("))];
                            worst_orders = std::max(worst_orders, r.orders);
                            worst_turn = std::max(worst_turn, r.turned);
                            // the budget reads the MEASURED heading at each order's two ends: the true turn may pass 2 pi by that noise (test slack: 3 sigma
                            // per end per order, for the injected noise only)
                            if (not r.ended or r.turned > 2.0 * std::numbers::pi + kRelTol + 2.0 * r.orders * 3.0 * noise * kSigma.yaw) ++bad;
                        }
                }
        }
        check(bad == 0, std::format("live loop: every one of {} looks ended within the turn budget ({} did not)", looks, bad));
        std::println("  live loop: {} looks, worst {} orders, worst {:.2f} rad turned; ended by:", looks, worst_orders, worst_turn);
        for (const auto &[w, n] : why) std::println("    {:4d}  {}", n, w);
        check(worst_orders <= 6, std::format("a handful of orders per look at most (worst {})", worst_orders));

        // the bathroom: the entry look under the live loop (mount, sigma-scale noise, mismatched poses) still brings the toilet
        // into view from every S-run entry pose
        if (d.has_value())
            for (const auto &[tag, poses] : d->runs)
                for (const bool mismatch : {false, true})
                {
                    Coverage c; c.set_hfov(kHfov); c.set_polygon(d->poly);
                    const auto &[x, y, yaw] = poses.front();
                    const auto r = simulate_entry(c, {{x, y}, yaw, kMount, 0.0}, kSigma, 1.0, mismatch, rng, d->target, &d->poly);
                    check(r.ended and r.saw_target, std::format("{} live entry look{}: toilet seen ({} orders, {:.2f} rad, ended: {})", tag,
                                                                mismatch ? " (plan and credit from different samples)" : "", r.orders, r.turned, r.why));
                    if (not mismatch)
                        std::println("  {} live entry look: {} orders, {:.2f} rad, toilet seen {}, ended: {}", tag, r.orders, r.turned, r.saw_target, r.why);
                }
    }
    {   // the place look's aligner loop under the same live conditions: the held gaze step (step <= min(hfov,pi) - tol, M4) and
        // the turn budget end it
        std::mt19937 rng(11);
        std::normal_distribution<double> n01(0.0, 1.0);
        int bad = 0, looks = 0;
        for (const auto &poly : {ell(), rect(0, 0, 6, 4)})
            for (int k = 0; k < 16; ++k)
            {
                rc::look::Rig truth{{1.0 + 0.25 * k, 1.0 + 0.1 * k}, k * 0.9, kMount, 0.0};
                Coverage c; c.set_hfov(kHfov); c.set_polygon(poly);
                rc::look::Gaze gaze;
                rc::look::TurnBudget budget;
                bool ended = false;
                for (int step = 0; step < 2000 and not ended; ++step)
                {
                    auto m = truth;
                    m.base.x += kSigma.xy * n01(rng); m.base.y += kSigma.xy * n01(rng); m.theta += kSigma.yaw * n01(rng);
                    c.add(m.cam(m.theta), kSigma);
                    budget.observe(m.cam(m.theta).heading);
                    const double h = m.cam(m.theta).heading;
                    const auto aim = budget.spent() ? std::nullopt
                                                    : gaze.step(c.look_heading(m, kSigma, Coverage::aligner_step_max(kHfov, kAlignTol)), h, kAlignTol);
                    if (not aim) { ended = true; break; }
                    const double err = std::remainder(*aim - h, 2.0 * std::numbers::pi);
                    if (std::abs(err) <= kAlignTol) { ended = true; ++aligner_ended_early; break; }
                    truth.theta += std::clamp(err, -kTurnStep, kTurnStep);
                }
                ++looks;
                if (not ended or budget.turned > 2.0 * std::numbers::pi + kTurnStep + 4.0 * kSigma.yaw) ++bad;
            }
        check(bad == 0, std::format("place look, live loop: all {} looks ended within the budget ({} did not)", looks, bad));
    }
    {   // M7: before the polygon, a parked robot's jitter (inside its sigma) keeps ONE pose; a turning one keeps its headings
        Coverage c; c.set_hfov(kHfov);
        std::mt19937 rng(3);
        std::normal_distribution<double> n(0.0, 0.3);   // well inside one sigma
        for (int k = 0; k < 500; ++k) c.add({{2.0 + kSigma.xy * n(rng), 2.0 + kSigma.xy * n(rng)}, 0.0 + kSigma.yaw * n(rng)}, kSigma);
        check(c.kept_poses() < 50, std::format("parked, no polygon: 500 jittering poses keep {} (bounded by the pose sigma)", c.kept_poses()));
        for (int k = 0; k < 64; ++k) c.add({{2, 2}, k * 2.0 * std::numbers::pi / 64.0}, kSigma);
        c.set_polygon(rect(0, 0, 4, 4));
        check(c.uncovered_length() == 0.0, "and the kept turning poses still cover the room once it arrives");
    }
    {   // fix round 2: the BATHROOM ENTRY of diag_look2 S02/S05/S06 (graph room_3 = the world's bathroom). Drive-in and stop poses from
        // crossing/diag_look2_S0x/gt_pose.tsv (first bathroom stay, until the look); clips from logs/controller.log:
        //   S02: "turning -241 deg would bring the body into a wall or obstacle at about -8 deg"   (refused)
        //   S06: "turning -240 deg would bring the body into a wall or obstacle at about -26 deg"  (refused)
        //   S05: "turn -242 ... the local policy cannot continue ... (turned 117 of 242 deg)"       (failed part way)
        // The toilet is ~90 deg LEFT of the stop heading, 2.1-2.3 m away. It must come into the FoV in the first arc the executor
        // accepts (S02/S06: the refused right turn falls back to the left), or — S05, the right turn failing part way — in the
        // arc taken after the failure. And with nothing refused, within the first arc.
        const auto d = load(argc > 1 ? argv[1] : "tests/data/room_look_bathroom_stays.txt");
        struct Case { const char *tag; std::vector<std::array<double, 3>> drive; double clip_deg; std::optional<double> fail_deg; };
        const std::vector<Case> cases{
            {"S02", {{-1.27, 10.78, 5.1}, {-0.84, 10.81, 5.1}, {-0.41, 10.85, 5.1}, {-0.32, 10.86, 5.1}}, 8.0, std::nullopt},
            {"S05", {{-1.21, 10.68, -2.1}, {-0.67, 10.66, -2.1}, {-0.32, 10.64, -8.9}}, 360.0, 117.0},
            {"S06", {{-1.57, 10.83, 2.1}, {-1.06, 10.85, 2.1}, {-0.58, 10.87, 2.1}, {-0.31, 10.88, 2.1}}, 26.0, std::nullopt}};
        const double sweep = 0.15;   // RelativeMotion::Params::sweep_rad: the swept-footprint test's sampling
        std::mt19937 rng(5);
        if (d.has_value())
            for (const auto &c : cases)
                for (const bool obstacles : {true, false})
                {
                    Coverage cov; cov.set_hfov(kHfov); cov.set_polygon(d->poly);
                    const auto rig_of = [](double x, double y, double h_deg)
                    { return rc::look::Rig{{x, y}, h_deg * std::numbers::pi / 180.0 - std::numbers::pi / 2.0, kMount, 0.0}; };
                    // the drive in, credited at the control rate (gt samples ~1.17 s apart, ~15 Hz between them)
                    for (std::size_t i = 0; i + 1 < c.drive.size(); ++i)
                        for (int k = 0; k < 18; ++k)
                        {
                            const double t = k / 18.0;
                            const auto &a = c.drive[i], &b = c.drive[i + 1];
                            const auto r = rig_of(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2]));
                            cov.add(r.cam(r.theta), kSigma);
                        }
                    const auto &e = c.drive.back();
                    const auto stop = rig_of(e[0], e[1], e[2]);
                    const double th_stop = stop.theta;
                    Executor ex;
                    if (obstacles)
                    {
                        // the RIGHT side of the stop pose is blocked from clip_deg on (RelativeMotion's own sampling); left is clear
                        ex.clear = [&, th_stop](double th0, double turn)
                        {
                            const int n = std::max(1, static_cast<int>(std::ceil(std::abs(turn) / sweep)));
                            for (int k = 1; k <= n; ++k)
                            {
                                const double h = th0 + turn * k / n - th_stop;   // heading relative to the stop heading
                                if (std::remainder(h, 2 * std::numbers::pi) < -c.clip_deg * std::numbers::pi / 180.0 and turn < 0.0)
                                    return turn * (k - 1) / n;
                            }
                            return turn;
                        };
                        if (c.fail_deg)
                            ex.fails_after = [&](double, double turn) -> std::optional<double>
                            { return turn < 0.0 and std::abs(turn) > *c.fail_deg * std::numbers::pi / 180.0
                                         ? std::optional<double>(*c.fail_deg * std::numbers::pi / 180.0) : std::nullopt; };
                    }
                    const auto r = simulate_entry(cov, stop, kSigma, 1.0, false, rng, d->target, &d->poly, kSigma, ex);
                    const double first = r.first_order ? std::abs(*r.first_order) : 0.0;
                    std::println("  {} bathroom entry{}: first accepted turn {:.0f} deg, toilet in view after {:.0f} deg turned, {} refused, {} failed, "
                                 "{} orders — {}", c.tag, obstacles ? " (logged clips)" : " (no obstacle)",
                                 r.first_order.value_or(0) * 180 / std::numbers::pi, r.target_at.value_or(-1) * 180 / std::numbers::pi, r.refused,
                                 r.failed, r.orders, r.why);
                    check(r.ended and r.saw_target, std::format("{} bathroom entry{}: the toilet comes into view", c.tag, obstacles ? " (clips)" : ""));
                    if (not c.fail_deg or not obstacles)
                        check(r.target_at and *r.target_at <= first + 1e-9,
                              std::format("{}{}: within the first arc the executor accepted ({:.0f} of {:.0f} deg)", c.tag, obstacles ? " (refused right)" : "",
                                          r.target_at.value_or(-1) * 180 / std::numbers::pi, first * 180 / std::numbers::pi));
                    else
                        check(r.target_at and r.failed == 1 and *r.target_at <= *c.fail_deg * std::numbers::pi / 180.0 + first,
                              std::format("{} (right fails at {:.0f}): in the arc taken after the failure", c.tag, *c.fail_deg));
                }
    }
    check(aligner_ended_early == 0, std::format("no look was ended by the aligner before the coverage ({} were)", aligner_ended_early));
    std::println("test_room_look: {}/{} checks passed", checks - fails, checks);
    return fails == 0 ? 0 : 1;
}
