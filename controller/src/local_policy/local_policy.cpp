#include <cassert>
#include "local_policy.h"
#include "unseen_contact.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <cstdio>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

namespace rc::policy
{
namespace
{
constexpr float kPi = 3.14159265f;
constexpr float kInf = std::numeric_limits<float>::infinity();

float wrap(float a) { while (a > kPi) a -= 2.f * kPi; while (a <= -kPi) a += 2.f * kPi; return a; }

// n values evenly over [lo, hi] (one value -> the midpoint).
std::vector<float> linspace(float lo, float hi, int n)
{
    std::vector<float> out;
    if (n <= 1 or hi <= lo) { out.push_back(0.5f * (lo + hi)); return out; }
    for (int i = 0; i < n; ++i) out.push_back(lo + (hi - lo) * float(i) / float(n - 1));
    return out;
}

// ★ The base's deadband: a command it would not execute is not a candidate at all (|x| in (0, min_eff) dropped).
void keep_executable(std::vector<float>& xs, float min_eff)
{
    std::erase_if(xs, [&](float x) { return x != 0.f and std::abs(x) < min_eff; });
    std::ranges::sort(xs);
    const auto [b, e] = std::ranges::unique(xs, [](float a, float c) { return std::abs(a - c) < 1e-5f; });
    xs.erase(b, e);
}

// Heading the goal asks for at `at`: its yaw if set, else the bearing to p (Heading kind only).
std::optional<float> target_yaw(const Goal& g, const Pose2& at)
{
    if (g.yaw) return *g.yaw;
    if (g.kind != Goal::Kind::Heading) return std::nullopt;
    const Eigen::Vector2f d = g.p - at.p;
    if (d.squaredNorm() < 1e-12f) return std::nullopt;
    return std::atan2(d.y(), d.x());
}

// Progress (m) of moving from a to b.
// ★ Place/Doorway: decrease of the geodesic field. If the field is +inf at the START (goal walled off, nothing can
//   be measured) every motion makes zero progress — no direction is preferred and only release can act. If it is
//   finite at the start but +inf at the end, the motion leaves the reachable set: -inf.
// ★ Heading: reduction of |angle error| (rad) times the body's circumscribed radius — a radian of heading and a
//   metre of travel trade at the body's own lever arm (a radian of turn moves its outermost point that far) —
//   minus the distance travelled (controller ruling: a heading goal holds position).
//   Place with `yaw`: the same heading term weighted by w = tol_xy / max(tol_xy, d), d = distance of the START to
//   the goal — full weight inside the tolerance, fading as 1/d beyond it (no new constant: the goal's own
//   tolerance is the scale), so the heading emerges from the path far away and is held near the goal.
// ★ Live fix 3 ruling: progress is the decrease of the cheapest route's LENGTH in metres (CostToGo::at_length) — the price
//   (risk density, traps) chose that route, it does not measure how far along it the robot got (tourP3: +243 "m" of
//   progress across a priced band).
float progress(const PolicyInput& in, const Pose2& a, const Pose2& b)
{
    const Goal& g = *in.goal;
    const float lever = in.body->circumscribed_radius();
    float pr = 0.f, wt = 1.f;
    if (g.kind != Goal::Kind::Heading)
    {
        const float fa = in.field->at_length(a.p);
        if (not std::isfinite(fa)) return 0.f;
        const float fb = in.field->at_length(b.p);
        if (not std::isfinite(fb)) return -kInf;
        pr = fa - fb;
        // ★ ROUND 5 (field resolution): a decrease the field cannot resolve (CostToGo::resolution_m — octile metric +
        //   interpolation) is not progress; it counts as zero (release_side_on's 9 mm "two-step progress" was this).
        if (pr > 0.f and pr < in.field->resolution_m((b.p - a.p).norm())) pr = 0.f;
        if (not g.yaw) return pr;
        wt = g.tol_xy / std::max(g.tol_xy, (a.p - g.p).norm());
    }
    const auto ty = target_yaw(g, a);
    const float turn = ty ? (std::abs(wrap(*ty - a.yaw)) - std::abs(wrap(*ty - b.yaw))) * lever : 0.f;
    // ★ A heading goal HOLDS POSITION: travel is pure cost (metres), so a turn in place beats an arc that lands the
    //   same heading 0.6 m away (measured before this term: open space chose "back up arcing right v=-0.50 w=-1.20").
    if (g.kind == Goal::Kind::Heading) return turn - (b.p - a.p).norm();
    return pr + wt * turn;
}

// Inside the goal's own tolerances at `at` (they are the goal's, not the policy's).
bool arrived(const PolicyInput& in, const Pose2& at)
{
    const Goal& g = *in.goal;
    if (g.kind == Goal::Kind::Heading)
    {
        const auto ty = target_yaw(g, at);
        return not ty or std::abs(wrap(*ty - at.yaw)) <= g.tol_yaw;
    }
    const bool xy = g.kind == Goal::Kind::Doorway ? in.field->at_length(at.p) <= g.tol_xy : (at.p - g.p).norm() <= g.tol_xy;
    return xy and (not g.yaw or std::abs(wrap(*g.yaw - at.yaw)) <= g.tol_yaw);
}

// ★ FIX A (turn-arc, 2026-11-11, owner ruling): the probability that `at` IS the goal's preferred state — what the
//   continuability credits as "nothing left to continue". For Place/Doorway it is arrived() (0 or 1, unchanged: a Place
//   with a yaw already requires its position). A HEADING goal WITH a yaw prefers a POSE — the hold p at the yaw — so
//   besides the yaw band it carries the hold's own precision as a Gaussian preference over the position,
//     P_arr = 1[yaw in tol_yaw] * exp(-|at.p - p|^2 / (2 tol_xy^2)),   tol_xy = sigma_hold (the CALLER's, heading_goal)
//   (normalised to its mode: 1 at the hold, e^-1/2 one sigma off). Before it, arrived() read the yaw only, so ANY end pose
//   inside the yaw band got full credit wherever it was, and a forward arc whose differential brake tail rotates ~24 deg
//   further reached the band where a pure turn just short of it read as a trap (13 of 93 live-limit turn decisions
//   translated; live: a 126 deg turn drove 0.17 m into a chair). A Heading goal without a yaw reads p as the point to
//   FACE, not a hold: no position term. goal_reached() stays YAW-ONLY on purpose (a Release may push the robot off the
//   hold, and a Heading goal has no field to drive back with).
float p_arrived(const PolicyInput& in, const Pose2& at)
{
    if (not arrived(in, at)) return 0.f;
    const Goal& g = *in.goal;
    if (g.kind != Goal::Kind::Heading or not g.yaw) return 1.f;
    const float d2 = (at.p - g.p).squaredNorm(), s2 = g.tol_xy * g.tol_xy;
    if (d2 <= 0.f) return 1.f;
    return s2 > 0.f ? std::exp(-d2 / (2.f * s2)) : 0.f;   // a zero precision scale = the exact hold only
}

// prog = ONE-step progress (start -> end); prog2 = TWO-step progress (round-4 ruling): the best of the end itself and every
// ELIGIBLE coarse continuation from it, measured from the decision's start.
// rate = best progress RATE (m/s, round 5): max(prog / dur, max over eligible continuations of
// progress(start, cont end) / (dur + cont duration)); ub_rate: the same over ALL continuations (no contact sweep).
struct Cand { float v, w; float lps = 0.f, prog = 0.f, prog2 = 0.f, ub2 = 0.f, dur = 0.f, rate = 0.f, tau = 0.f, ub_rate = 0.f, lpc = 0.f; Pose2 end{}, plan_end{};
              bool has_cont = false; float cont_v = 0.f, cont_w = 0.f, cont_dur = 0.f;
              float lpu = 0.f, blind1 = 0.f, ded1 = 0.f, blind_plan = 0.f, cprog = 0.f, pref1 = 0.f; bool elig = false, lpc_done = false; int conts = -1, turn = -1;
              float hold = 0.f;     // how long the command is held (hold_to_goal), then the brake tail
              bool stop = false; };   // F2: the brake-to-rest command (0, 0) from a moving state — a release candidate only

// Contact log-probability of (v, w) started at `from` with velocity (v0, w0); `end` receives the rest pose.
// lps_floor: below it only a bound is needed (contact.h) — candidates need exact values only while releasable
// (P < release_risk_max), continuations only while eligible (lps >= log(1 - eps)).
// Duration (s) of a rollout: its poses are dt apart except the last step, which may be shorter — (n-1) dt is an upper
// bound by less than dt, the same for every candidate (it only rescales rates by at most dt / horizon).
float duration(const std::vector<Pose2>& sw, const PolicyParams& p) { return std::max(p.dt, float(sw.size() - 1) * p.dt); }

// ★ A TURN ENDS WHERE ITS GOAL IS (2026-12-27, live ctrlC1 / ctrlC2). A candidate was scored as if held for the whole horizon_s; with
//   rates a grid step apart no turn held for a second lands on a goal 8 deg away, so every direct turn was predicted to overshoot and
//   "past it and back" won, again and again (+-13 deg for 10 s, then the time-out). The hold of a turn in place is therefore the
//   shortest one whose brake tail comes to REST at the goal (passing it at speed is not arriving), at least one step dt. A turn that
//   cannot reach it is held for horizon_s, as before. The Navigator executes the same hold (Decision::plan_hold1).
float hold_to_goal(const PolicyInput& in, const PolicyParams& p, const Pose2& from, float v0, float w0, float v, float w)
{
    if (v != 0.f or w == 0.f or not target_yaw(*in.goal, from)) return p.horizon_s;
    for (int k = 1; float(k) * p.dt < p.horizon_s - 1e-4f; ++k)
        if (arrived(in, rollout(from, v0, w0, v, w, float(k) * p.dt, in.base, p.dt).back())) return float(k) * p.dt;
    return p.horizon_s;
}

float lp_safe(const PolicyInput& in, const PolicyParams& p, const Pose2& from, float v0, float w0, float v, float w, float hold, Pose2* end, float lps_floor,
              float* dur = nullptr)
{
    const auto sw = rollout(from, v0, w0, v, w, hold, in.base, p.dt);
    if (end) *end = sw.back();
    if (dur) *dur = duration(sw, p);
    return log_p_no_contact_cells(*in.body, sw, in.returns, in.sigma_rel_xy, in.sigma_rel_yaw, in.body_geometry_sigma_m, lps_floor);
}

// ★ TASK R — REVERSAL IS BLIND (the user's rule "only move backwards to unlock, unstall or in a tight manoeuvre", as model terms;
//   ONE score for every candidate, no branch on the sign of v).
//   The forward camera sees what lies ahead of the base; travel whose direction is outside its field of view sweeps space that
//   nothing but the LiDAR band covers (no leaf, jamb or low obstacle is seen) - UNLESS the camera has already looked at it (SeenMap:
//   the way the robot drove in along is seen; a room it has never faced is not). A path segment is blind to the extent
//     blind = len * u * (1 - seen),  u = P(|bearing of the displacement from the heading| > half_fov)
//   (normal CDF with the policy's relative yaw sigma, floored only against a zero sigma: continuous, no angle switch). Forward
//   travel has u ~ 0; a reversal over its own trail has seen = 1; a reversal into the unseen has both. Where nothing is blind the
//   score is EXACTLY the unmodified policy's (tested: scenarios with every cell marked seen reproduce the camera-off numbers).
//   The blind length enters through the same three places as everything else:
//   (1) the unseen-contact PRIOR as a contact probability, in the units of the seen cells' P(contact):
//         lps_u = lps + (blind / (v_max T)) * log(1 - kPriorBlocked),  kPriorBlocked = UnseenContact's stated 0.01 per
//       full-speed horizon of commanded motion - so it also gates eligibility against risk_eps like any other contact risk;
//   (2) PROGRESS is credited only over seen travel: credited = progress - kBlindPrice * blind, in the progress rate's own units;
//   (3) a plan's promise counts only if it is credited: a Drive plan must descend through its own progress or a CREDITED
//       continuation, so a turn whose whole promise is a blind continuation is not a Drive plan (it would out-rank the move that
//       really goes: the turn-forever dither measured in the stop_is_the_only_release pocket); and a continuation counts toward
//       continuability only if its credited progress is positive (above the field's resolution).
//   kBlindPrice: 1 would be the derived value ("blind progress is worth nothing"); the measured margin between a reversing arc and
//   the in-place turn that reaches the same heading is smaller than one count of the quantised continuability term (0.15-0.3 nats),
//   so 1 loses (a) to noise. FLAGGED CONSTANT 1.5: any value in [1.25, 2] gives identical unit-test and scenario results;
//   1.0 does not.
constexpr float kBlindPrice = 1.5f;
//   ★ P1 (coordinator ruling 3/5) - THE SITUATIONAL RULE AS A PREFERENCE. "Only move backwards to unlock, unstall or in a tight
//   manoeuvre" is not about what the camera has covered; in Active Inference it is a prior preference (the C term) over outcomes:
//   reversing is dispreferred. Every metre travelled against the heading costs kReversePrice metres of progress credit, i.e.
//   kReversePrice / progress_scale_m nats per reverse metre (-log p_pref), applied to EVERY candidate and every continuation with
//   no branch: credited = progress - kBlindPrice * blind - kReversePrice * reverse. At 1 a reversal's own descent is worth exactly
//   nothing (the rule's plain reading); a reversal still wins when nothing else descends (dead end, stall: the only Drive plan) or when
//   what else descends costs more. FLAGGED constant 1.1: the plain reading is 1.0, but then a reversing arc and the in-place turn that
//   reaches the same heading tie within one count of the quantised continuability term (test (i), everything seen, goal behind, open
//   space, fails at 1.0 and 1.05, passes from 1.1). The cost of the preference: dead_end_release reaches 97/100 (100/100 with no
//   dispreference) - see the round-3 report.
constexpr float kReversePrice = 1.1f;
float reverse_length(const std::vector<Pose2>& sw, const PolicyInput& in)
{
    if (not (in.camera_half_fov_rad >= 0.f)) return 0.f;
    float L = 0.f;
    for (std::size_t k = 1; k < sw.size(); ++k)
    {
        const Eigen::Vector2f d = sw[k].p - sw[k - 1].p;
        L += std::max(0.f, -(d.x() * std::cos(sw[k - 1].yaw) + d.y() * std::sin(sw[k - 1].yaw)));
    }
    return L;
}
float blind_length(const std::vector<Pose2>& sw, const PolicyInput& in)
{
    if (not (in.camera_half_fov_rad >= 0.f)) return 0.f;
    const float s = std::max(in.sigma_rel_yaw, 1e-3f);
    float L = 0.f;
    for (std::size_t k = 1; k < sw.size(); ++k)
    {
        const Eigen::Vector2f d = sw[k].p - sw[k - 1].p;
        const float len = d.norm();
        if (len < 1e-6f) continue;
        const float b = std::abs(wrap(std::atan2(d.y(), d.x()) - sw[k - 1].yaw));
        const float u = 0.5f * std::erfc((in.camera_half_fov_rad - b) / (s * 1.41421356f));
        const float seen = in.seen != nullptr and in.seen->seen(0.5f * (sw[k].p + sw[k - 1].p)) ? 1.f : 0.f;
        L += len * u * (1.f - seen);
    }
    return L;
}

// ★ TASK R — the affordance's own precondition. door_concept's cross needs P(facing the opening): the apparent span
//   w * max(0, cos beta) must admit the body (door_passability.h prob_facing_opening, P(needed <= apparent) under sigma).
//   beta = the heading's angle off the direction to a point one aperture-width THROUGH the gap (≈ toward the gap centre from
//   afar, ≈ the gap normal at it — smooth in between, no range switch); max(0, cos) because the sign matters here: a crossing
//   made in reverse has the opening BEHIND the camera (P ~ 0). The plan is scored by log P at its end pose, in nats, on the
//   same footing as log P(safe) and log P(continuable). sigma = the policy's relative position sigma (door_concept's floor 1e-3).
float log_p_facing(const PolicyInput& in, const Pose2& q)
{
    const Goal& g = *in.goal;
    if (not in.affordance_facing or g.kind != Goal::Kind::Doorway or not (g.width > 0.f) or in.body == nullptr) return 0.f;
    const Eigen::Vector2f n = g.normal.norm() > 1e-6f ? Eigen::Vector2f(g.normal.normalized()) : Eigen::Vector2f(1.f, 0.f);
    const Eigen::Vector2f to = g.p + g.width * n - q.p;
    if (to.norm() < 1e-4f) return 0.f;
    const float cb = std::cos(q.yaw) * to.x() / to.norm() + std::sin(q.yaw) * to.y() / to.norm();
    const float apparent = g.width * std::max(0.f, cb), needed = 2.f * (in.body->support_radius_yaw(q.yaw, Eigen::Vector2f(-std::sin(q.yaw), std::cos(q.yaw))) - in.body->safety_margin());   // the body's bare width across its heading
    const float s = std::max(in.sigma_rel_xy, 1e-3f);
    const float p = 0.5f * std::erfc(-(apparent - needed) / (s * 1.41421356f));
    // ★ R4: facing matters only where the affordance can complete - inside the door's reach. The nats are weighted by the
    //   probability the plan's END is within it: P(d <= R), d the end's distance to the gap centre known to +- the aperture
    //   width (the door's own scale: "at the door" is no sharper than the opening), R = the door model's actuation reach
    //   (door_concept ActuationReachM). A sideways approach arc 4 m out is not penalised; at 1 m facing counts in full.
    const float d = (g.p - q.p).norm(), sd = std::max(g.width, 1e-3f);
    const float w_near = 0.5f * std::erfc(-(in.affordance_reach_m - d) / (sd * 1.41421356f));
    // ... and only while the gap is ON THE ROUTE: the field is the planner's belief about the way through. Where the route detours
    //   (a trap laid on the gap, a closed leaf) facing the gap contradicts it, so the nats are weighted by exp(-detour / width),
    //   detour = route length from the end minus the straight line to the point through the gap (>= 0 geometrically).
    float w_route = 1.f;
    if (in.field != nullptr)
    {
        const float f = in.field->at_length(q.p);
        w_route = std::isfinite(f) ? std::exp(-std::max(0.f, f - to.norm()) / sd) : 0.f;
    }
    // the precondition is required with probability w (at the door, on the route) and holds with p there; elsewhere it is not asked:
    //   P(satisfied) = (1 - w) + w p  (a mixture, so the nats stay bounded by log(1 - w) where p is ~0 - a weighted LOG would not)
    // ... and only if the aperture admits the body at all: facing is the DIRECTION part of the precondition, relative to the best
    //   direction. p_best = P(aperture >= body) when facing it squarely; an aperture the body cannot pass (P ~ 0) is not made
    //   passable by facing it, and without this the term rewarded backing AWAY from such a door (the narrow-doorway dither).
    const float p_best = 0.5f * std::erfc(-(g.width - needed) / (s * 1.41421356f));
    const float w = w_near * w_route * p_best, p_rel = p_best > 0.f ? std::min(1.f, p / p_best) : 1.f;
    return std::log(std::max((1.f - w) + w * p_rel, std::numeric_limits<float>::min()));
}

bool eligible(float lps, const PolicyParams& p) { return 1.f - std::exp(lps) <= p.risk_eps; }

std::string words(float v, float w)
{
    if (v == 0.f and w == 0.f) return "stop (brake to rest)";
    const char* lin = v > 0.f ? "forward" : v < 0.f ? "back up" : "turn in place";
    const char* ang = w > 0.f ? "left" : w < 0.f ? "right" : (v == 0.f ? "" : "straight");
    char buf[128];
    if (v == 0.f) std::snprintf(buf, sizeof buf, "%s %s (w=%+.2f)", lin, ang, w);
    else if (w == 0.f) std::snprintf(buf, sizeof buf, "%s %s (v=%+.2f)", lin, ang, v);
    else std::snprintf(buf, sizeof buf, "%s arcing %s (v=%+.2f w=%+.2f)", lin, ang, v, w);
    return buf;
}

bool finite_input(const PolicyInput& in)
{
    auto ok = [](float x) { return std::isfinite(x); };
    if (not (ok(in.pose.p.x()) and ok(in.pose.p.y()) and ok(in.pose.yaw) and ok(in.v_now) and ok(in.w_now) and ok(in.sigma_rel_xy)
             and ok(in.sigma_rel_yaw) and ok(in.pose_drift_sigma_m) and ok(in.pose_drift_time_s) and ok(in.returns_age_s) and ok(in.latency_s) and ok(in.body_geometry_sigma_m))) return false;
    for (const Return& r : in.returns)
        if (not (ok(r.p.x()) and ok(r.p.y()) and ok(r.sigma) and ok(r.p_exist) and ok(r.sxx) and ok(r.sxy) and ok(r.syy))) return false;
    return true;
}
}  // namespace

const char* mode_name(Decision::Mode m)
{
    switch (m)
    {
        case Decision::Mode::Drive: return "Drive";
        case Decision::Mode::Release: return "Release";
        case Decision::Mode::Arrived: return "Arrived";
        case Decision::Mode::Stuck: return "Stuck";
        case Decision::Mode::Blind: return "Blind";
    }
    return "?";
}

float affordance_log_p_facing(const PolicyInput& in, const Pose2& q) { return log_p_facing(in, q); }
Pose2 policy_start(const PolicyInput& in) { return advance(in.pose, in.v_now, in.w_now, std::max(0.f, in.latency_s)); }
bool goal_reached(const PolicyInput& in)
{
    if (in.goal == nullptr or (in.goal->kind != Goal::Kind::Heading and in.field == nullptr)) return false;
    // ★ Task 8 ruling I3: a DOORWAY is never "arrived" here — whether a crossing is through is the protocol's one definition
    //   (rc::cross_progress_complete on the measured gap), decided by the caller; the goal line lies 2 tol_xy beyond it.
    if (in.goal->kind == Goal::Kind::Doorway) return false;
    return arrived(in, in.pose);
}

// ★ Continuability: from a pose AT REST (every candidate ends braked), the coarse set spans the dynamic window
//   from rest — v in n_cont_v values over [-min(v_max, a_lin*T), +...], w likewise with a_rot — minus the deadband
//   and minus (0,0) (standing still is always "safe" and is not a way to continue). k = members that are eligible
//   AND make progress >= 0; log P = log((k+1)/(N+2)) (Laplace: never 0 or 1 from a finite sample).
// ★ A pose inside the goal's tolerances has nothing left to continue: k = N. Without this, a pose 0.1 m from the
//   goal scores as a TRAP (every continuation overshoots, progress < 0) and the look-ahead steers away from arrival
//   (measured: side-on test, the best end pose 0.11 m from the goal read k = 4/14).
namespace
{
// ★ motion preferences: the speeds the preferences settle on — v_pref (1+tol), +-w_pref (1+tol), each slow_near's v (1+tol) — are put among the
//   candidate values (first leg AND continuations), clipped to the window [lo, hi] the other values live in, and values that coincide with a grid
//   point are not added twice. Without them the grid (n_v = 7) cannot land on the cost's minimiser and the chosen speed is a grid neighbour.
void add_pref_speeds(const PolicyInput& in, float vlo, float vhi, float wlo, float whi, std::vector<float>& vs, std::vector<float>& ws)
{
    const auto put = [](std::vector<float>& xs, float x, float lo, float hi)
    {
        if (not (x >= lo and x <= hi)) return;
        if (std::ranges::none_of(xs, [x](float y) { return std::abs(y - x) < 1e-4f; })) xs.push_back(x);
    };
    if (in.v_pref > 0.f) put(vs, rc::pref::preferred_speed(in.v_pref, in.v_level, vhi), vlo, vhi);
    if (in.w_pref > 0.f)
    {
        const float w_star = rc::pref::preferred_speed(in.w_pref, in.w_level, whi);
        put(ws, w_star, wlo, whi); put(ws, -w_star, wlo, whi);
    }
    for (const auto& sn : in.slow_near) put(vs, rc::pref::preferred_speed(sn.first.v, sn.first.level, vhi), vlo, vhi);
}
std::vector<std::pair<float, float>> coarse_set(const PolicyInput& in, const PolicyParams& p)
{
    const float vc = std::min(in.base.v_max, in.base.a_lin * p.horizon_s);
    const float wc = std::min(in.base.w_max, in.base.a_rot * p.horizon_s);
    auto vs = linspace(-vc, vc, p.n_cont_v), ws = linspace(-wc, wc, p.n_cont_w);
    add_pref_speeds(in, -vc, vc, -wc, wc, vs, ws);
    keep_executable(vs, in.base.v_min_eff);
    keep_executable(ws, in.base.w_min_eff);
    std::vector<std::pair<float, float>> out;
    for (float v : vs) for (float w : ws) if (v != 0.f or w != 0.f) out.emplace_back(v, w);
    return out;
}

// ★ MOTION PREFERENCES (2026-12-11): the nats a candidate PLAN pays for how it moves — speed over the stated one, turn rate over the
//   stated one, speed near a named object. Each leg (the candidate, then its continuation if the plan has one) is charged at its own
//   command and the legs are time-weighted, because the progress credit it competes with is a RATE over the whole plan. k_credit =
//   horizon_s / progress_scale_m is the credit's nats per (m/s): the preference is in the same units as the progress it trades against.
//   The cost enters the plan's RATE as rate_scale x its time-averaged nats (net_rate below), so a continuation is picked on the
//   preference-adjusted rate too and the decision score stays  lps + rate / rate_scale + lpc.  No preference stated => 0.
float leg_pref_nats(const PolicyInput& in, float k_credit, float v, float w, const std::vector<Pose2>* sw)
{
    float n = 0.f;
    if (in.v_pref > 0.f) n += rc::pref::speed_cost_nats(std::abs(v), in.v_pref, in.v_level, k_credit);
    if (in.w_pref > 0.f) n += rc::pref::turn_cost_nats(std::abs(w), in.w_pref, in.w_level, k_credit, in.body_radius_m);
    if (sw != nullptr)
        for (const auto& [s, fp] : in.slow_near)
        {
            float dmin = kInf;
            for (const Pose2& q : *sw) dmin = std::min(dmin, fp.distance_to(q.p));
            dmin = std::max(0.f, dmin - in.body_radius_m);   // from the body's outline, not its centre
            n += rc::pref::slow_near_cost_nats(std::abs(v), dmin, s, k_credit);
        }
    return n;
}
bool has_motion_prefs(const PolicyInput& in) { return in.v_pref > 0.f or in.w_pref > 0.f or not in.slow_near.empty(); }

// The preference-adjusted rate of a plan: its progress rate less rate_scale x the time-weighted nats of its legs.
float pref_rate_scale(const PolicyParams& p) { return p.progress_scale_m / std::max(p.horizon_s, 1e-3f); }
float pref_k_credit(const PolicyParams& p) { return p.horizon_s / std::max(p.progress_scale_m, 1e-6f); }

// The coarse continuation ROLLOUTS from a pose at rest, computed once per end pose and cached (round 4: they feed both
// the continuability count and the second step of the two-step progress, and the Drive bound below).
// p_arr (Fix A): P(from is the goal's preferred state) when it is strictly between 0 and 1 (a Heading pose in the yaw
// band but off its hold) — the continuations are rolled out then, and eval_conts credits the EXPECTED count.
struct Conts { std::vector<std::vector<Pose2>> sw; std::vector<std::pair<float, float>> cmd; bool arrived = false, done = false; int n = 0;
               float p_arr = 0.f; };
Conts make_conts(const PolicyInput& in, const PolicyParams& p, const Pose2& from)
{
    Conts c; c.done = true;
    const auto set = coarse_set(in, p);
    c.n = int(set.size());
    if (in.body == nullptr or in.goal == nullptr or (in.goal->kind != Goal::Kind::Heading and in.field == nullptr)) return c;
    c.p_arr = p_arrived(in, from);
    if (c.p_arr >= 1.f) { c.arrived = true; return c; }
    for (const auto& [v, w] : set) { c.sw.push_back(rollout(from, 0.f, 0.f, v, w, p.horizon_s, in.base, p.dt)); c.cmd.emplace_back(v, w); }
    return c;
}
// `in.returns` are surface cells already (decide() merges once per cycle).
// ref (optional): also return, over the ELIGIBLE continuations, the largest progress(ref, continuation end) (best_prog)
// and the largest RATE progress(ref, end) / (base_dur + continuation duration) (best_rate); -inf if none.
// ★ EXACT pruning: a continuation's contact sweep (its rollout is cached) is evaluated only if its answer can change
//   something — count it for continuability (progress from `from` >= 0), or raise best_prog / best_rate.
float eval_conts(const PolicyInput& in, const PolicyParams& p, const Pose2& from, const Conts& c,
                 const Pose2* ref = nullptr, float base_dur = 0.f, float* best_prog = nullptr, float* best_rate = nullptr,
                 float* best_rate_dur = nullptr, Pose2* best_rate_end = nullptr, std::pair<float, float>* best_rate_cmd = nullptr,
                 float blind_base = 0.f, float* best_prog_raw = nullptr, bool credited = false, float pref_base = 0.f)
{
    if (best_prog_raw) *best_prog_raw = -kInf;
    if (best_rate_dur) *best_rate_dur = 0.f;
    if (best_prog) *best_prog = -kInf;
    if (best_rate) *best_rate = -kInf;
    if (c.arrived) return std::log((float(c.n) + 1.f) / (float(c.n) + 2.f));   // nothing left to continue: k = N
    if (c.sw.empty()) return std::log(1.f / (float(c.n) + 2.f));
    struct Item { std::size_t i; float pf, pr, rt, dur, blind_len, ded; };
    std::vector<Item> items;
    std::vector<float> bl(c.sw.size(), 0.f);   // credited-progress deduction per continuation (Task R)
    auto blind_cred = [&](std::size_t i) { return bl[i]; };
    for (std::size_t i = 0; i < c.sw.size(); ++i)
    {
        const float pr = ref ? progress(in, *ref, c.sw[i].back()) : -kInf;
        const float dj = duration(c.sw[i], p);
        // ★ Task R: the rate is the CREDITED one — blind travel (the first leg's and this continuation's) earns nothing
        const bool cm = credited and in.camera_half_fov_rad >= 0.f;
        const float bl_i = cm ? blind_length(c.sw[i], in) : 0.f;
        const float bi = cm ? kBlindPrice * bl_i + kReversePrice * reverse_length(c.sw[i], in) : 0.f;   // deduction of this leg
        const float blind = ref ? (credited ? blind_base : 0.f) + bi : 0.f;                              // blind_base = the first leg's
        bl[i] = blind;
        float rt = ref ? (pr - blind) / (base_dur + dj) : -kInf;
        if (ref and has_motion_prefs(in))   // the plan's nats: the first leg's, then this continuation's, time-weighted (motion preferences)
            rt -= pref_rate_scale(p) * (pref_base * base_dur + leg_pref_nats(in, pref_k_credit(p), c.cmd[i].first, c.cmd[i].second, &c.sw[i]) * dj) / (base_dur + dj);
        items.push_back({i, progress(in, from, c.sw[i].back()) - bi, pr, rt, dj, bl_i, bi});
    }
    std::ranges::sort(items, std::greater{}, &Item::rt);
    // ★ Task R: a continuation counts toward continuability if it makes CREDITED progress (above the field's resolution when the camera
    //   model is on - a straight blind reverse is ~0 +- noise), i.e. P(continuable) = P(some seen-progress move is available)
    const bool credit = credited and in.camera_half_fov_rad >= 0.f;
    const float res_k = credit and in.field != nullptr ? in.field->resolution_m(0.f) : 0.f;
    int k = 0; float bp = -kInf, br = -kInf, bpr = -kInf;
    for (const Item& it : items)
    {
        const bool need_k = credit and it.ded > 0.f and in.field != nullptr ? it.pf > res_k : it.pf >= 0.f, need_b = ref != nullptr and (it.pr > bp or it.rt > br);
        if (not (need_k or need_b)) continue;
        const float lps = log_p_no_contact_cells(*in.body, c.sw[it.i], in.returns, in.sigma_rel_xy, in.sigma_rel_yaw, in.body_geometry_sigma_m,
                                                 std::log1p(-p.risk_eps))
                        + it.blind_len / std::max(in.base.v_max * p.horizon_s, 1e-3f) * std::log1p(-UnseenContact::kPriorBlocked);   // unseen prior
        if (not eligible(lps, p)) continue;
        if (need_k) ++k;
        if (ref) { bpr = std::max(bpr, it.pr); bp = std::max(bp, it.pr - blind_cred(it.i)); if (it.rt > br) { br = it.rt; if (best_rate_dur) *best_rate_dur = it.dur; if (best_rate_end) *best_rate_end = c.sw[it.i].back(); if (best_rate_cmd) *best_rate_cmd = c.cmd[it.i]; } }
    }
    if (best_prog) *best_prog = bp;
    if (best_prog_raw) *best_prog_raw = bpr;
    if (best_rate) *best_rate = br;
    // Fix A: the EXPECTED count over "arrived" (k = N, nothing left to continue) and "not arrived" (the counted k), then the
    // same Laplace estimate — p_arr = 0 is the count itself, p_arr -> 1 tends continuously to the arrived credit
    const float k_exp = c.p_arr * float(c.n) + (1.f - c.p_arr) * float(k);
    return std::log((k_exp + 1.f) / (float(c.n) + 2.f));
}
float log_p_continuable_cells(const PolicyInput& in, const PolicyParams& p, const Pose2& from)
{ return eval_conts(in, p, from, make_conts(in, p, from)); }

// ★ TURN ONTO THE ROUTE, THEN GO (2026-12-27, the owner's "no reversing except to manoeuvre"). The two steps a plan looks ahead last
//   2 horizon_s; the turn onto a route behind the robot lasts |psi| / w_max, which is longer (live w_max 1.0 rad/s: psi > ~130 deg).
//   That plan was therefore never SEEN: no turn descended within two steps, every turn was dropped, and backing up was the only Drive
//   plan whatever its price (acceptA1: 38 reversing plans, nearly all in open space). So the look-ahead of an in-place candidate runs
//   to the end of its own turn: the rest of the turn at w_max, in the candidate's sense, until the heading IS the route's, then the
//   ordinary coarse continuations from there. The whole turn is swept for contact; one that does not fit is not a plan, and the
//   robot backs out as before. Nothing is credited for turning as such (measured: a credit per radian is collected by swinging
//   +-20 deg in a pocket the full turn does not fit, for ever). No constant: the turn's length is the route's bearing.
// The route's direction at p: minus the central-difference gradient of its length.
std::optional<float> route_heading(const CostToGo& f, const Eigen::Vector2f& p)
{
    const float h = f.cell();
    const float fx1 = f.at_length(p + Eigen::Vector2f(h, 0.f)), fx0 = f.at_length(p - Eigen::Vector2f(h, 0.f));
    const float fy1 = f.at_length(p + Eigen::Vector2f(0.f, h)), fy0 = f.at_length(p - Eigen::Vector2f(0.f, h));
    if (not (std::isfinite(fx1) and std::isfinite(fx0) and std::isfinite(fy1) and std::isfinite(fy0))) return std::nullopt;
    const Eigen::Vector2f d(fx0 - fx1, fy0 - fy1);
    if (d.norm() < 1e-6f) return std::nullopt;   // flat: no direction to face
    return std::atan2(d.y(), d.x());
}
// The rest of the turn from `from` (at rest) onto `heading`, in the sense of `sign`, ramped and braked at the base's limits (the
// trapezoid's area w t + w^2 (1/d - 1/a) / 2; a triangle when it is too short to reach w_max). Never empty for a base that turns.
std::vector<Pose2> rest_of_turn(const PolicyInput& in, const PolicyParams& p, const Pose2& from, float heading, float sign)
{
    const float two_pi = 2.f * std::numbers::pi_v<float>, a = in.base.a_rot, d = in.base.d_rot;
    if (not (in.base.w_max > 0.f and a > 0.f and d > 0.f)) return {};
    float left = std::fmod(sign * (heading - from.yaw), two_pi);
    if (left < 0.f) left += two_pi;
    const float w = std::min(in.base.w_max, std::sqrt(2.f * left / (1.f / a + 1.f / d)));   // the peak rate this turn reaches
    if (not (w > 0.f)) return {from};
    return rollout(from, 0.f, 0.f, 0.f, sign * w, left / w - 0.5f * w * (1.f / d - 1.f / a), in.base, p.dt);
}
// The continuations from the route's heading: the coarse set, plus the straight drive that ENDS where the route does when that is
// nearer than a full-speed step (the coarse speeds all overshoot it, and overshooting is not progress).
Conts route_conts(const PolicyInput& in, const PolicyParams& p, const Pose2& from)
{
    Conts c = make_conts(in, p, from);
    const float L = in.field->at_length(from.p), T = p.horizon_s, a = in.base.a_lin, d = in.base.d_lin;
    if (c.arrived or not std::isfinite(L) or not (a > 0.f and d > 0.f)) return c;
    const float k = 0.5f * (1.f / d - 1.f / a);                       // L = v T + k v^2 (ramp up at a, hold, brake at d)
    const float v = std::abs(k) < 1e-6f ? L / T : (std::sqrt(std::max(0.f, T * T + 4.f * k * L)) - T) / (2.f * k);
    if (v < in.base.v_min_eff or v >= std::min(in.base.v_max, a * T)) return c;
    c.sw.push_back(rollout(from, 0.f, 0.f, v, 0.f, T, in.base, p.dt)); c.cmd.emplace_back(v, 0.f);
    return c;
}
}  // namespace

float log_p_continuable(const PolicyInput& in0, const PolicyParams& p, const Pose2& from)
{
    if (in0.body == nullptr) return log_p_continuable_cells(in0, p, from);   // (it answers the no-body case itself)
    const auto cells = in0.returns_denoised ? std::vector<Return>(in0.returns.begin(), in0.returns.end()) : denoise_returns(in0.returns);
    PolicyInput in = in0; in.returns = cells;
    return log_p_continuable_cells(in, p, from);
}

std::optional<float> sign_probe(const PolicyInput& in0, const PolicyParams& p)
{
    if (in0.body == nullptr or not (in0.base.w_min_eff > 0.f) or not finite_input(in0)) return std::nullopt;
    const auto cells = in0.returns_denoised ? std::vector<Return>(in0.returns.begin(), in0.returns.end()) : denoise_returns(in0.returns);
    PolicyInput in = in0; in.returns = cells;
    const Pose2 start = policy_start(in);
    const float w = in.base.w_min_eff;
    for (const float s : {w, -w})
    {
        const auto sw = rollout(start, in.v_now, in.w_now, 0.f, s, p.horizon_s, in.base, p.dt);
        if (not eligible(log_p_no_contact_cells(*in.body, sw, in.returns, in.sigma_rel_xy, in.sigma_rel_yaw, in.body_geometry_sigma_m), p))
            return std::nullopt;
    }
    return w;
}

Decision decide(const PolicyInput& in0, const PolicyParams& p, ProgressMonitor* mon)
{
    Decision d{.mode = Decision::Mode::Stuck, .why = {}};
    if (in0.body == nullptr or in0.goal == nullptr) { d.why = "no body or no goal"; return d; }
    // ---- a NaN/inf anywhere would silently poison every probability: no prediction, stop
    if (not finite_input(in0)) { d.mode = Decision::Mode::Blind; d.why = "non-finite input"; return d; }
    // ★ returns -> denoised obstacles ONCE per cycle (contact.h): every candidate and continuation sweeps the same set.
    const auto cells = in0.returns_denoised ? std::vector<Return>(in0.returns.begin(), in0.returns.end()) : denoise_returns(in0.returns);
    PolicyInput in = in0; in.returns = cells;
    const Goal& g = *in.goal;
    if (g.kind != Goal::Kind::Heading and in.field == nullptr) { d.why = "place/doorway goal without a field"; return d; }

    if (goal_reached(in)) { d.mode = Decision::Mode::Arrived; d.why = "inside the goal tolerances"; return d; }   // never a Doorway (I3)
    // ---- Blind: returns older than the window they describe — no contact prediction can be trusted
    if (in.returns_age_s > p.returns_max_age_s)
    {
        char buf[96]; std::snprintf(buf, sizeof buf, "returns %.2f s old (> %.2f s): stop", in.returns_age_s, p.returns_max_age_s);
        d.mode = Decision::Mode::Blind; d.why = buf; return d;
    }

    // ★ LATENCY (review ruling): the command decided now takes effect latency_s later (pose age + command latency);
    //   until then the base keeps (v_now, w_now). Every candidate is rolled out from THAT pose, starting at the
    //   current velocity — the coast of a moving base is part of every motion, including "stop and turn".
    const Pose2 start = policy_start(in);

    // ---- ROUND 6: judge the pending prediction (local_policy.h, ProgressMonitor) on what actually happened
    const bool monitored = mon != nullptr and g.kind != Goal::Kind::Heading;
    bool prediction_failed = false, drive_failed = false;   // drive_failed: the failed prediction was a Drive plan's
    char failed_why[160] = "";
    // (1 ms tolerance: the Navigator replans when its float clock reaches the plan's length; a stricter test here missed
    //  every judgement by microseconds — measured: a release loop never judged for 51 s)
    if (monitored and mon->pending and mon->release and in.now_s - mon->t0 >= double(mon->tau) - 1e-3)
    {
        // ★ round 4: a completed RELEASE is judged on the continuability it bought
        const float lpc_real = log_p_continuable_cells(in, p, start) - mon->lpc0;
        d.judged = mon->gain_pred <= 0.f or lpc_real <= 0.f ? -1 : +1;
        if (mon->gain_pred <= 0.f or lpc_real <= 0.f)
        {
            prediction_failed = true;
            std::snprintf(failed_why, sizeof failed_why, "release predicted a continuability gain of %.2f nats, realized %.2f", mon->gain_pred, lpc_real);
        }
        mon->reset();
    }
    else if (monitored and mon->pending and in.now_s - mon->t0 >= double(mon->tau) - 1e-3)
    {
        const CostToGo& pf = in.progress_field ? *in.progress_field : *in.field;   // round 8: trap-free
        const float f_now = pf.at_length(in.pose.p);
        const float realized = mon->f0 - f_now;
        // ★ ROUND 7: the instrument's full resolution — field interpolation and the pose noise seen through the slope
        const float slope = [&] {
            const float h = pf.cell();
            const float fx1 = pf.at_length(in.pose.p + Eigen::Vector2f(h, 0.f)), fx0 = pf.at_length(in.pose.p - Eigen::Vector2f(h, 0.f));
            const float fy1 = pf.at_length(in.pose.p + Eigen::Vector2f(0.f, h)), fy0 = pf.at_length(in.pose.p - Eigen::Vector2f(0.f, h));
            if (not (std::isfinite(fx1) and std::isfinite(fx0) and std::isfinite(fy1) and std::isfinite(fy0))) return 1.f;
            return 0.5f * std::hypot(fx1 - fx0, fy1 - fy0) / h; }();
        const float res_field = pf.resolution_m((in.pose.p - mon->p0.p).norm());
        // round 8: the CHANGE of the absolute pose error over the elapsed time (OU: sigma sqrt(2 (1 - e^{-tau/T})))
        const double el = in.now_s - mon->t0;
        const float sd = in.pose_drift_sigma_m > 0.f and in.pose_drift_time_s > 0.f
                       ? in.pose_drift_sigma_m * std::sqrt(2.f * (1.f - std::exp(-float(el) / in.pose_drift_time_s))) : 0.f;
        const float res = std::hypot(res_field, slope * sd);
        if (std::isfinite(realized) and realized > res) { d.judged = +1; mon->reset(); }   // the plan delivered: forget it
        else if (mon->dF_pred > res)
        {
            d.judged = -1;
            prediction_failed = drive_failed = true;
            std::snprintf(failed_why, sizeof failed_why, "predicted %.3f m in %.2f s, realized %.3f m (resolution %.3f)",
                          mon->dF_pred, mon->tau, std::isfinite(realized) ? realized : -1.f, res);
            mon->reset();
        }
        else mon->reset();                                                         // too small to judge
    }

    // ---- Candidates: n_v x n_w over the dynamic window, plus pure turns of both signs and a straight reverse
    const float T = p.horizon_s;
    const float vlo = std::max(-in.base.v_max, in.v_now - in.base.a_lin * T), vhi = std::min(in.base.v_max, in.v_now + in.base.a_lin * T);
    const float wlo = std::max(-in.base.w_max, in.w_now - in.base.a_rot * T), whi = std::min(in.base.w_max, in.w_now + in.base.a_rot * T);
    auto vs = linspace(vlo, vhi, p.n_v), ws = linspace(wlo, whi, p.n_w);
    // ★ always present: v = 0 (pure turns), w = 0 (straight lines), a reverse speed and turns of BOTH signs —
    //   whatever the current velocity, "stop and turn" and "back straight out" are always on the table (and are
    //   rolled out from the current velocity like every other candidate).
    const float vr = std::min(in.base.v_max, in.base.a_lin * T), wr = std::min(in.base.w_max, in.base.a_rot * T);
    vs.push_back(0.f); ws.push_back(0.f);
    add_pref_speeds(in, vlo, vhi, wlo, whi, vs, ws);
    if (vlo >= 0.f) vs.push_back(-vr);
    if (wlo >= 0.f) ws.push_back(-wr);
    if (whi <= 0.f) ws.push_back(wr);
    keep_executable(vs, in.base.v_min_eff);
    keep_executable(ws, in.base.w_min_eff);

    // ★ F2 (2026-10-21 doorway-release spec) — STOPPING IS A RELEASE CANDIDATE. From a MOVING state every candidate first
    //   carries the coast (latency + wheel braking, ~0.15 m from 0.35 m/s at WheelDecel 0.5): the brake-to-rest command
    //   (0, 0) is the one motion made of that coast and nothing else, so it is scored like any candidate — its sweep (the
    //   same latency + decel profile as every rollout, from policy_start) for P(contact), its rest pose for continuability —
    //   and it enters the RELEASE set only (it makes no progress; Drive never draws it). Stuck then means that not even
    //   stopping is releasable. At REST the stop is not a candidate: it would be the absence of a decision (no sweep, no
    //   change), and a Release that changes nothing would hide the one verdict the task layer needs — "nothing moves it
    //   safely from here". "At rest" is the base's own resolution of motion, its deadband (v_min_eff / w_min_eff, the
    //   same bound keep_executable() drops commands by and the odometry sign check reads w by): a measured speed the base
    //   would not execute as a command is not a motion with a coast to remove. No new constant.
    const bool moving = std::abs(in.v_now) >= in.base.v_min_eff or std::abs(in.w_now) >= in.base.w_min_eff;
    std::vector<Cand> cands;
    for (float v : vs)
        for (float w : ws)
        {
            const bool stop = v == 0.f and w == 0.f;
            if (stop and not moving) continue;       // at rest, standing still is the absence of a decision (above)
            Cand c{.v = v, .w = w, .stop = stop};
            c.hold = hold_to_goal(in, p, start, in.v_now, in.w_now, v, w);
            c.lps = lp_safe(in, p, start, in.v_now, in.w_now, v, w, c.hold, &c.end, std::log1p(-p.release_risk_max), &c.dur);
            // ★ Task R: the swept space the camera has not looked at carries the unseen-contact prior, in the same units as the
            //   seen cells' P(contact): lps_u = lps + (blind / (v_max T)) log(1 - kPriorBlocked); eligibility reads lps_u
            std::vector<Pose2> sw1;   // the first leg's rollout, made once for the camera model and the motion preferences
            if (not stop and in.camera_half_fov_rad >= 0.f)
            {
                sw1 = rollout(start, in.v_now, in.w_now, v, w, c.hold, in.base, p.dt);
                c.blind1 = blind_length(sw1, in);
                c.ded1 = kBlindPrice * c.blind1 + kReversePrice * reverse_length(sw1, in);
            }
            c.lpu = c.lps + c.blind1 / std::max(in.base.v_max * p.horizon_s, 1e-3f) * std::log1p(-UnseenContact::kPriorBlocked);
            c.elig = not stop and eligible(c.lpu, p);
            if (c.elig)
            {
                if (has_motion_prefs(in))   // the first leg's motion-preference nats (the plan's net rate is read from them)
                {
                    if (sw1.empty()) sw1 = rollout(start, in.v_now, in.w_now, v, w, c.hold, in.base, p.dt);
                    c.pref1 = leg_pref_nats(in, pref_k_credit(p), v, w, &sw1);
                }
                c.prog = progress(in, start, c.end); ++d.eligible;
                c.cprog = c.prog - c.ded1;   // credited: blind and reverse travel earn nothing
            }
            cands.push_back(c);
        }
    d.n_candidates = int(cands.size());   // F1: what this decision searched (every Drive / Release / Stuck below carries it)
    {
        // F1 fix round 1 (I2): distinct end poses at the place resolution — position in field cells, heading as the body's
        // farthest point's arc in the same cells (reachability_belief.h PLACE)
        const float c = in.field != nullptr ? in.field->cell() : 0.05f, r = in.body->circumscribed_radius();
        std::vector<std::array<int, 3>> keys;
        for (const Cand& k : cands)
            if (not k.stop)
                keys.push_back({int(std::floor(k.end.p.x() / c)), int(std::floor(k.end.p.y() / c)), int(std::floor(wrap(k.end.yaw) * r / c))});
        std::ranges::sort(keys);
        d.n_effective = int(std::ranges::distance(keys.begin(), std::ranges::unique(keys).begin()));
    }
    // ★ one continuation rollout set per candidate end pose, cached (make_conts); its sweeps yield BOTH the continuability
    //   and the second step of the two-step progress (ruling round 4) — no rollout is ever repeated.
    std::vector<Conts> conts;
    conts.reserve(cands.size());
    auto ensure_conts = [&](Cand& c) -> const Conts& { if (c.conts < 0) { c.conts = int(conts.size()); conts.push_back(make_conts(in, p, c.end)); } return conts[c.conts]; };
    // the look-ahead of an in-place candidate onto the route's heading (rest_of_turn), and the continuations from there
    const std::optional<float> route_yaw = g.kind == Goal::Kind::Heading or in.field == nullptr ? std::nullopt : route_heading(*in.field, start.p);
    struct RouteTurn { std::vector<Pose2> sw; Conts conts; int fits = -1; };
    std::vector<RouteTurn> turns;
    auto route_turn = [&](Cand& c) -> RouteTurn& {
        if (c.turn < 0)
        {
            c.turn = int(turns.size());
            turns.push_back({});
            if (route_yaw and c.v == 0.f and c.w != 0.f) turns.back().sw = rest_of_turn(in, p, c.end, *route_yaw, std::copysign(1.f, c.w));
            if (not turns.back().sw.empty()) turns.back().conts = route_conts(in, p, turns.back().sw.back());
        }
        return turns[c.turn]; };
    auto turn_of = [&](Cand& c) -> const std::vector<Pose2>& { return route_turn(c).sw; };
    auto turn_conts = [&](Cand& c) -> const Conts& { return route_turn(c).conts; };
    // the whole turn is free of contact (at the eligibility of any normal motion)
    auto turn_fits = [&](Cand& c) {
        RouteTurn& t = route_turn(c);
        if (t.fits < 0)
            t.fits = not t.sw.empty() and eligible(log_p_no_contact_cells(*in.body, t.sw, in.returns, in.sigma_rel_xy, in.sigma_rel_yaw, in.body_geometry_sigma_m,
                                                                          std::log1p(-p.risk_eps)), p);
        return t.fits == 1; };
    bool drive_mode = true;   // false from the Release section on: Release / the monitor keep the original (raw) continuability
    auto ensure_lpc = [&](Cand& c)
    {
        if (c.lpc_done) return;
        float second = -kInf, second_rate = -kInf, second_dur = 0.f;
        Pose2 second_end = c.end;
        std::pair<float, float> second_cmd{0.f, 0.f};
        float second_raw = -kInf;
        c.lpc = eval_conts(in, p, c.end, ensure_conts(c), &start, c.dur, &second, &second_rate, &second_dur, &second_end, &second_cmd, c.ded1, &second_raw, drive_mode, c.pref1);
        const bool credit = drive_mode and in.camera_half_fov_rad >= 0.f;
        if (drive_mode and turn_fits(c))
        {
            const auto& turn = turn_of(c);
            // the plan: this turn, the rest of it, then the best continuation from the route's heading (rate over all three)
            float prog3 = -kInf, rate3 = -kInf, dur3 = 0.f;
            Pose2 end3 = turn.back();
            const float dt = duration(turn, p);
            eval_conts(in, p, turn.back(), turn_conts(c), &start, c.dur + dt, &prog3, &rate3, &dur3, &end3, nullptr, c.ded1, nullptr, drive_mode, c.pref1);
            if (prog3 > 0.f and (rate3 > second_rate or second_cmd.first < 0.f))   // where it can turn and go, "turn, then back up" is no plan
            {
                second = std::max(second, prog3); second_rate = rate3; second_dur = dt + dur3; second_end = end3;
                second_cmd = {0.f, 0.f};   // ... but only its first phase is committed to: the next decision is made nearer the heading. (A
                                           // second phase is held for a whole horizon_s: it swung +-30 deg past a turn with less than that left.)
            }
        }
        // credited rates (blind_length): the candidate alone, or the candidate and its best continuation (already credited)
        const float rate1 = (credit ? c.cprog : c.prog) / c.dur - pref_rate_scale(p) * c.pref1;   // motion preferences: net of the first leg's nats
        const bool one_step = rate1 >= second_rate;
        c.rate = one_step ? rate1 : second_rate;
        // WHETHER a plan descends: the candidate's own raw progress, or the best CREDITED continuation (second): a turn whose only
        //   promise is a blind continuation promises nothing (its credited progress is negative) and must not pass as a Drive plan
        //   and out-rank the move that really goes (turn-forever dither). Where nothing is blind, credited == raw: unchanged.
        c.prog2 = std::max(c.prog, second);
        c.blind_plan = c.blind1;
        if (credit and not one_step)
            c.blind_plan += blind_length(rollout(c.end, 0.f, 0.f, second_cmd.first, second_cmd.second, p.horizon_s, in.base, p.dt), in);
        c.tau = one_step ? c.dur : c.dur + second_dur;          // the plan the rate belongs to
        c.plan_end = one_step ? c.end : second_end;
        c.has_cont = not one_step and (second_cmd.first != 0.f or second_cmd.second != 0.f); c.cont_v = second_cmd.first; c.cont_w = second_cmd.second; c.cont_dur = one_step ? 0.f : second_dur;
        c.lpc_done = true;
    };
    auto finish = [&](Decision::Mode m, const Cand& c, std::string why)
    {
        d.mode = m; d.v = c.v; d.w = c.w; d.log_p_safe = c.lps; d.log_p_cont = c.lpc; d.progress_m = c.prog2; d.why = std::move(why);
        // the PLAN (review fix round 3): the candidate, then — for a Drive whose rate came from it — the continuation
        d.plan_dur1 = c.dur; d.plan_hold1 = c.hold;
        d.plan_has_cont = m == Decision::Mode::Drive and c.has_cont;
        d.plan_v2 = d.plan_has_cont ? c.cont_v : 0.f; d.plan_w2 = d.plan_has_cont ? c.cont_w : 0.f; d.plan_dur2 = d.plan_has_cont ? c.cont_dur : 0.f;
        d.prediction_failed = m == Decision::Mode::Release and prediction_failed;
        // ★ M1 (review): ANY Release abandons the plan the pending prediction was about — clear it; "stuck" is the
        //   failure of an UNINTERRUPTED Drive plan.
        if (m == Decision::Mode::Release and mon != nullptr) mon->reset();
        return d;
    };

    // ---- Drive: best score among ELIGIBLE candidates whose TWO-STEP progress is > 0 (risk_eps gates normal motion).
    // ★ ROUND-4 RULING (the user's "evaluate its movements ahead"): a candidate's progress is
    //     prog2 = progress(start, end) max over its eligible coarse continuations c of progress(start, c.end)
    //   i.e. field(start) - min(field(end), min field(continuation ends)) for Place/Doorway, the same heading-agreement
    //   term for Heading goals. "Turn to line up, then go" is a Drive: the turn makes no field progress by itself, the
    //   continuation it enables does. Release (and the trap the driver lays on it) is left for the genuine wedge: NO
    //   eligible candidate gets anywhere even one step later. (Round 5: scored by RATE, below.)
    // ★ ROUND 5: PROGRESS IS A RATE. A candidate is scored by its best descent RATE (m/s): its own progress over its own
    //   duration (hold + brake), or its progress together with an eligible continuation's over both durations. Turning
    //   in place first and driving later takes the time of both, so it halves the rate of driving now: the borrowed
    //   progress of round 4 no longer wins the turn-forever dither, and no rule was added for it.
    //   Rate scale = progress_scale_m / horizon_s (0.10 m/s per nat with the defaults): the descent rate worth one nat,
    //   the same meaning as the old 0.10 m over one horizon. Drive iff some eligible candidate has prog2 > 0
    //   (two-step, at the field's resolution); among those, score = lps + rate / rate_scale + lpc.
    // ★ EXACT branch-and-bound (budget): rate <= ub_rate over ALL cached continuation ends (no contact sweep) and
    //   lpc <= lpc_top < 0; candidates are swept in decreasing bound until the bound cannot beat the best exact score.
    const float rate_scale = p.progress_scale_m / std::max(p.horizon_s, 1e-3f);
    const float lpc_top = [&] { const float n = float(coarse_set(in, p).size()); return std::log((n + 1.f) / (n + 2.f)); }();
    std::vector<Cand*> drive;
    for (auto& c : cands)
    {
        if (not c.elig) continue;
        const Conts& cc = ensure_conts(c);
        c.ub2 = c.prog; c.ub_rate = c.prog / c.dur;
        for (const auto& sw : cc.sw)
        {
            const float pr = progress(in, start, sw.back());
            c.ub2 = std::max(c.ub2, pr);
            c.ub_rate = std::max(c.ub_rate, pr / (c.dur + duration(sw, p)));
        }
        if (const auto& turn = turn_of(c); not turn.empty())
            for (const auto& sw : turn_conts(c).sw)
            {
                const float pr = progress(in, start, sw.back());
                c.ub2 = std::max(c.ub2, pr);
                c.ub_rate = std::max(c.ub_rate, pr / (c.dur + duration(turn, p) + duration(sw, p)));
            }
        if (c.ub2 > 0.f) drive.push_back(&c);
    }
    {
        // ★ F1 fix round 1 — the best shortening of the goal's REMAINING TIME (route / v_max + owed heading / w_max,
        //   reachability_belief.h) any eligible option offers, over the same TWO steps the policy's own progress term looks
        //   (round 4: an eligible candidate, then an eligible coarse continuation from its rest pose), along the sweeps — the
        //   goal is reached when T passes its tolerance during a motion (measured: rest poses counted a 0.075 rad final turn,
        //   0.14 s from a Place goal, as "no option shortens T"; one step only counted the jamb start's turn-then-go as "no
        //   option" three times in 0.6 s and handed it back). Exact: continuation sweeps are visited by their least T and only
        //   checked for contact until the first eligible one.
        auto remaining = [&](const Pose2& q) {
            float T = 0.f;
            if (g.kind != Goal::Kind::Heading) T += in.base.v_max > 0.f ? in.field->at_length(q.p) / in.base.v_max : kInf;
            if (const auto ty = target_yaw(g, q); ty and in.base.w_max > 0.f) T += std::abs(wrap(*ty - q.yaw)) / in.base.w_max;
            return T; };
        const float T_here = remaining(in.pose);
        if (std::isfinite(T_here))
        {
            float best_T = kInf;
            std::vector<std::pair<float, const std::vector<Pose2>*>> second;
            for (auto& c : cands)
            {
                if (not c.elig) continue;
                for (const Pose2& q : rollout(start, in.v_now, in.w_now, c.v, c.w, c.hold, in.base, p.dt)) best_T = std::min(best_T, remaining(q));
                for (const auto& sw : ensure_conts(c).sw)
                {
                    float m = kInf;
                    for (const Pose2& q : sw) m = std::min(m, remaining(q));
                    second.push_back({m, &sw});
                }
                if (turn_fits(c))      // turn onto the route, then go: an option like the others (rest_of_turn)
                    for (const auto& sw : turn_conts(c).sw)
                    {
                        float m = kInf;
                        for (const Pose2& q : sw) m = std::min(m, remaining(q));
                        second.push_back({m, &sw});
                    }
            }
            std::ranges::sort(second, {}, &std::pair<float, const std::vector<Pose2>*>::first);
            for (const auto& [m, sw] : second)
            {
                if (not (m < best_T)) break;
                if (eligible(log_p_no_contact_cells(*in.body, *sw, in.returns, in.sigma_rel_xy, in.sigma_rel_yaw, in.body_geometry_sigma_m,
                                                    std::log1p(-p.risk_eps)), p)) { best_T = m; break; }
            }
            if (std::isfinite(best_T)) d.best_shortening_s = T_here - best_T;
        }
    }
    // ★ WHEN IS REVERSING A MANOEUVRE (owner, 2026-12-27: "do not let the controller move the robot backwards except for manoeuvring").
    //   When the robot cannot turn onto its route and drive it. If some in-place candidate's turn-then-go plan is free of contact and
    //   descends FORWARD, there is nothing to manoeuvre around and no Drive plan reverses; a price could not say this (kReversePrice's
    //   nats are bounded, and a pose with few ways on - any pose near its goal - outweighs them: goals 0.3-0.7 m behind were backed
    //   into). Where the turn does not fit, reversing competes at its price as before.
    const bool can_turn_and_go = in.camera_half_fov_rad >= 0.f and std::ranges::any_of(drive, [&](Cand* c) {
        if (c->v != 0.f or c->w == 0.f or not turn_fits(*c)) return false;
        const Conts& cc = turn_conts(*c);
        for (std::size_t i = 0; i < cc.sw.size(); ++i)
            if (cc.cmd[i].first > 0.f and progress(in, start, cc.sw[i].back()) > 0.f
                and eligible(log_p_no_contact_cells(*in.body, cc.sw[i], in.returns, in.sigma_rel_xy, in.sigma_rel_yaw, in.body_geometry_sigma_m,
                                                    std::log1p(-p.risk_eps)), p)) return true;
        return false; });
    if (can_turn_and_go) std::erase_if(drive, [](const Cand* c) { return c->v < 0.f; });
    auto bound = [&](const Cand* c) { return c->lpu + c->ub_rate / rate_scale + lpc_top; };
    std::ranges::sort(drive, std::greater{}, bound);
    // ★ Task R: ONE score for every candidate: lps_u (seen contact + unseen-contact prior) + credited rate + continuability + the
    //   doorway facing term (0 for a non-Doorway goal; weighted by reach and route, local_policy.cpp log_p_facing).
    const float fov = in.camera_half_fov_rad;
    Cand* best_drive = nullptr; float best_s = -kInf;
    for (Cand* c : drive)
    {
        if (bound(c) <= best_s) break;
        ensure_lpc(*c);
        if (not (c->prog2 > 0.f) or (can_turn_and_go and c->has_cont and c->cont_v < 0.f)) continue;
        const float sc = c->lpu + c->rate / rate_scale + c->lpc + log_p_facing(in, c->plan_end);
        if (sc > best_s) { best_s = sc; best_drive = c; }
    }
    if (best_drive != nullptr and not prediction_failed)
    {
        // ★ round 4: the plan's predicted end states are where its HOLDS end AS EXECUTED — phase 1 from the current
        //   velocity, phase 2 entered while still moving (no brake between) — not the rest poses of the from-rest rollouts
        //   the rate was scored on (measured: a back-up-then-forward plan "realized -0.12 m" against a predicted +0.18 m
        //   to the rest pose, because the reversal had not happened by the end of the holds).
        auto at_hold = [&](const std::vector<Pose2>& sw, float hold, float* v, float* w) {
            const int i = std::min(std::max(1, int(std::lround(hold / p.dt))), int(sw.size()) - 1), j = std::max(0, i - 1);
            const Eigen::Vector2f fwd(std::cos(sw[j].yaw), std::sin(sw[j].yaw));
            if (v) *v = (sw[i].p - sw[j].p).dot(fwd) / p.dt;
            if (w) *w = (sw[i].yaw - sw[j].yaw) / p.dt;
            return sw[i]; };
        float v1e = 0.f, w1e = 0.f;
        const Pose2 hold_e1 = at_hold(rollout(start, in.v_now, in.w_now, best_drive->v, best_drive->w, best_drive->hold, in.base, p.dt), best_drive->hold, &v1e, &w1e);
        const Pose2 hold_end = best_drive->has_cont
            ? at_hold(rollout(hold_e1, v1e, w1e, best_drive->cont_v, best_drive->cont_w, p.horizon_s, in.base, p.dt), p.horizon_s, nullptr, nullptr) : hold_e1;
        const CostToGo* pfp = in.progress_field ? in.progress_field : in.field;   // null for a Heading goal
        if (monitored and pfp != nullptr)
        {
            const CostToGo& pf = *pfp;
            // the prediction this Drive commits to: its plan's descent, judged when its HOLDS complete
            mon->reset();
            mon->pending = true; mon->t0 = in.now_s; mon->tau = best_drive->hold + (best_drive->has_cont ? p.horizon_s : 0.f);
            mon->f0 = pf.at_length(in.pose.p); mon->dF_pred = mon->f0 - pf.at_length(hold_end.p); mon->p0 = in.pose;
            if (not std::isfinite(mon->dF_pred)) mon->reset();
            d.armed = mon->pending;
        }
        Decision dd = finish(Decision::Mode::Drive, *best_drive, "drive: " + words(best_drive->v, best_drive->w));
        // P4 (reporting): did a plan that does NOT reverse also descend? (a reversal with none is a dead end / stall / tight spot)
        if (best_drive->v < 0.f)
            for (Cand* c : drive)
                if (c->v >= 0.f) { ensure_lpc(*c); if (c->prog2 > 0.f) { dd.forward_alt = true; break; } }
        if (fov >= 0.f) dd.blind_frac = std::min(1.f, best_drive->blind_plan / std::max(in.base.v_max * p.horizon_s, 1e-3f));
        // ★ round 5: each phase's predicted END STATE (turn and descent), for the Navigator's early completion
        const float f0 = pfp ? pfp->at_length(in.pose.p) : NAN, f1 = pfp ? pfp->at_length(hold_e1.p) : NAN, f2 = pfp ? pfp->at_length(hold_end.p) : NAN;
        dd.plan_turn1 = wrap(hold_e1.yaw - in.pose.yaw);
        dd.plan_descent1 = std::isfinite(f0) and std::isfinite(f1) ? f0 - f1 : 0.f;
        dd.plan_turn2 = best_drive->has_cont ? wrap(hold_end.yaw - hold_e1.yaw) : 0.f;
        dd.plan_descent2 = best_drive->has_cont and std::isfinite(f1) and std::isfinite(f2) ? f1 - f2 : 0.f;
        return dd;
    }

    // ---- No eligible motion makes progress: the robot is in a wedge, and the only option is to move back and turn
    //      a bit (user's rule). First the impossible case: a return inside the BARE hull contradicts "not touching
    //      now" (the robot cannot overlap a wall) — a sensing/pose error, not a place a motion can be chosen from.
    //      Returns count by their existence (a ghost inside the body is not a contradiction).
    // ★ D1 (Task 6): judged on the SURFACE CELLS — each one the estimate of the nearest surface on its bearing — not on
    //   the raw hits: one noisy hit (sigma_r 0.02) beside a wall 2.5 cm away lands inside the hull ~10 % of the time
    //   (22 of them at tour3_1_leg3's start held the robot Stuck at t = 0 with nothing touching it).
    float inside = 0.f;
    // ★ ROUND 6 (B1): LiDAR-derived cells only (aggregate == true). An unseen-contact hypothesis inside the body is not
    //   a sensing contradiction — it is a hypothesis the body's presence refutes (UnseenContact does that).
    for (const Return& r : in.returns)
        if (r.aggregate and r.p_exist > 0.f and obstacle_hull_distance(*in.body, start, r) < 0.f) inside += r.p_exist;
    if (inside > 0.f)
    {
        char buf[96]; std::snprintf(buf, sizeof buf, "%.1f returns inside the body (sensing/pose error): hold", inside);
        d.why = buf; d.sensing_contradiction = true; return d;
    }

    // ---- NO ROUTE IS NOT STUCK (2026-12-27; live 12-20: 1.5 min of reverse arcs, apt_goal_near_wall: 19.75 m backwards). The field is
    //      infinite at the robot: the MAP offers no way to the goal, from here or from any pose connected to here, so a release - which
    //      buys continuability towards the goal - has nothing to buy. The only motion with a purpose is one that ends where a route
    //      exists; without one the robot holds, and the no-route clock reports the goal (policy_tick_gate.h).
    const bool no_route = g.kind != Goal::Kind::Heading and not std::isfinite(in.field->at_length(start.p));
    if (no_route and std::ranges::none_of(cands, [&](const Cand& c) { return c.v <= 0.f and std::isfinite(in.field->at_length(c.end.p)); }))
    { d.why = "no route to the goal on the map from here: hold"; return d; }

    // ---- Release (controller ruling, fix round 5): NOT held to risk_eps. Among the RELEASABLE candidates with v <= 0
    //      (reverse arcs and in-place turns, P(contact) < release_risk_max), lexicographically: (a) those that INCREASE
    //      continuability (log_p_cont(end) > log_p_cont(now)) if any exist, else all of them; then
    //        Place / Doorway goals: (b) the smallest P(contact); ties to the larger continuability gain, then to the larger
    //          reverse travel;
    //        Heading goals (Live fix 1): (b) the smallest displacement of the end pose from the hold position (goal.p when
    //          the goal has a yaw, else the current position — without a yaw goal.p is the point to face);
    //          ties (1 mm) to the smaller P(contact) — a turn-here goal holds its position in Release too.
    // ★ STUCK: no release candidate is more likely contact-free than not (P < release_risk_max, the policy's second
    //   stated risk level — local_policy.h). A release that will probably bump is not a release; the task layer is told.
    // ★ A candidate at P >= release_risk_max can never be released, whichever pass picks it (the pick would fall
    //   through to the next pass and finally to Stuck), so its continuations are never rolled out: the scans run
    //   over the RELEASABLE candidates only — the same decision as scanning all and falling through, at a fraction
    //   of the cost (the reviewer's wedge: 47 x 14 continuation sweeps -> 0).
    // ★ Exact scan: visiting in decreasing log_p_safe, the first candidate with a gain is the (a)-member with the
    //   smallest P; only its equal-lps ties can beat it (larger gain), and a tie reaching lpc_max ends the scan.
    //   Pass (b) reuses every continuation already rolled out.
    // ★ Release is the original policy: continuability and progress are the raw ones (no camera credit)
    drive_mode = false;
    for (auto& c : cands) c.lpc_done = false;
    const float lps_stuck = std::log1p(-p.release_risk_max);     // releasable <=> P(contact) < release_risk_max
    std::vector<Cand*> rel;
    bool any_reverse = false;
    for (auto& c : cands)
        if (c.v <= 0.f)
        {
            any_reverse = true;
            if (c.lps > lps_stuck and (not no_route or std::isfinite(in.field->at_length(c.end.p)))) rel.push_back(&c);
        }
    // ★ A FAILED DRIVE PREDICTION IS NOT A WEDGE (2026-12-27, the owner's rule). A plan that did not deliver says the way AHEAD is not what the
    //   policy believed (or that the pose was: measured, 0.65 m backed up in open space on a noisy pose with 76 free motions); the caller
    //   answers it with a trap ahead and a new route. If the body is free to turn in place - at the risk of any normal motion, against
    //   everything the LiDAR sees and every unseen contact hypothesised - it needs no room, and does not back up for it. Where no turn
    //   is free, it is against something, and backing off is the manoeuvre. A RELEASE that bought nothing is the opposite case: the
    //   manoeuvre is on and did not work, every way out stays open (measured: turns alone rocked +-10 deg at a blocked door for 200 s).
    if (drive_failed and std::ranges::any_of(cands, [](const Cand& c) { return c.elig and c.v == 0.f and c.w != 0.f; }))
        std::erase_if(rel, [](const Cand* c) { return c->v < 0.f; });
    if (not any_reverse) { d.why = "no progress, and no reverse or in-place motion to release with: hold"; return d; }
    if (rel.empty())
    {
        // ★ the candidates' lps are BOUNDS below the release bar (their sweeps stopped once provably above it), so the
        //   least likely contact is re-swept exactly here to name it — a terminal branch, worth the cost.
        const Cand* least = nullptr; float least_lps = -kInf;
        for (auto& c : cands)
            if (c.v <= 0.f)
            {
                const float lps = lp_safe(in, p, start, in.v_now, in.w_now, c.v, c.w, c.hold, nullptr, -kInf);
                if (lps > least_lps) { least_lps = lps; least = &c; }
            }
        char buf[160];
        // ★ ledgered MUST-FIX (reached in the Task-6 review-fix harness, OU variant): every reverse candidate can read
        //   log P = -inf (certain contact: "nothing touches now" leaves no offset in range), and then no least exists.
        if (least == nullptr) { d.why = "stuck: every release candidate certainly touches (P(contact) = 1): hold"; return d; }
        std::snprintf(buf, sizeof buf, "stuck: best release %s has P(contact)=%.3f >= release_risk_max %.2f: hold", words(least->v, least->w).c_str(), 1.f - std::exp(least_lps), p.release_risk_max);
        d.why = buf; return d;
    }
    const float lpc_now = eval_conts(in, p, start, make_conts(in, p, start));
    const float n_cont = float(coarse_set(in, p).size());
    const float lpc_max = std::log((n_cont + 1.f) / (n_cont + 2.f));
    std::ranges::sort(rel, std::greater{}, [](const Cand* x) { return std::pair{x->lps, -x->v}; });
    constexpr float kTie = 1e-6f;
    // ★ F2 fix round 1 (review): the stop has NO POSITIONAL ADVANTAGE. Its sweep is a prefix of every candidate's, so it is
    //   always the least likely contact: left in the passes below it would take pass (a) whenever its rest pose gains anything
    //   (it is visited first) and always take pass (b) — a continued reverse out of a wedge would become reverse/stop/reverse.
    //   The passes pick the best MOTION; the stop then competes with it on the spec's release order itself: continuability
    //   GAIN first, then (equal gain) the goal's own second key — least P, or for a Heading goal the smaller displacement.
    Cand* stop_c = nullptr;
    if (const auto it = std::ranges::find_if(rel, [](const Cand* c) { return c->stop; }); it != rel.end()) { stop_c = *it; rel.erase(it); }
    constexpr float kDispTie = 1e-3f;
    Cand* best = nullptr;
    // ★ Live fix 1 (controller ruling, tourP1 2026-10-20): a HEADING goal holds position — in Release too. Its order is
    //   (a) the continuability gain as for every goal (the members that INCREASE it, if any; else all releasable), then
    //   (b) the SMALLEST displacement of the end pose from the hold position (goal.p), ties to the smaller P(contact). Without
    //   it an orient goal released by "back up straight" at v_max (0.26 m live) and left door_2's 2.0 m reach band.
    //   Ties: displacements within kDispTie = 1 mm (below anything the pose resolves) are equal.
    const bool heading = in.goal != nullptr and in.goal->kind == Goal::Kind::Heading;
    // The hold position: a Heading goal WITH a yaw holds goal.p (goal_adapter.h heading_goal sets p = here, the robot's
    // position when the goal was made). Without a yaw, goal.p is the point to FACE (local_policy.h Goal) — then the hold
    // is where the robot stands now.
    const Eigen::Vector2f hold = heading and in.goal->yaw.has_value() ? in.goal->p : in.pose.p;
    if (heading and not rel.empty())
    {
        std::vector<Cand*> pool;
        if (lpc_now < lpc_max)
            for (Cand* c : rel) { ensure_lpc(*c); if (c->lpc > lpc_now) pool.push_back(c); }
        if (pool.empty()) pool = rel;
        assert(hold.allFinite());
        for (Cand* c : pool)
        {
            const float dd = (c->end.p - hold).norm();
            if (best == nullptr) { best = c; continue; }
            const float db = (best->end.p - hold).norm();
            if (dd < db - kDispTie or (std::abs(dd - db) <= kDispTie and c->lps > best->lps)) best = c;
        }
        ensure_lpc(*best);
    }
    if (best == nullptr and lpc_now < lpc_max)    // (a): a gain is possible at all
        for (Cand* c : rel)
        {
            if (best != nullptr and c->lps < best->lps - kTie) break;
            ensure_lpc(*c);
            if (c->lpc > lpc_now and (best == nullptr or c->lpc > best->lpc)) best = c;
            if (best != nullptr and best->lpc >= lpc_max) break;
        }
    if (best == nullptr)                          // (b): nobody gains — the least likely contact, ties to continuability
        for (Cand* c : rel)
        {
            if (best != nullptr and c->lps < best->lps - kTie) break;
            ensure_lpc(*c);
            if (best == nullptr or c->lpc > best->lpc) best = c;
            if (best->lpc >= lpc_max) break;
        }
    if (stop_c != nullptr)                        // the stop against the best motion: gain first, then the goal's second key
    {
        ensure_lpc(*stop_c);
        const auto second_key_wins = [&] {
            if (not heading) return stop_c->lps > best->lps + kTie;
            const float ds = (stop_c->end.p - hold).norm(), db = (best->end.p - hold).norm();
            return ds < db - kDispTie or (std::abs(ds - db) <= kDispTie and stop_c->lps > best->lps);
        };
        // (lpc values are the same log((k+1)/(N+2)) of integer counts, so equal gains compare exactly)
        if (best == nullptr or stop_c->lpc > best->lpc or (stop_c->lpc == best->lpc and second_key_wins())) best = stop_c;
    }
    char buf[400];
    std::snprintf(buf, sizeof buf, "release%s%s: %s; P(contact)=%.3f; continuability %.2f -> %.2f nats", prediction_failed ? " (prediction failed: " : "",
                  prediction_failed ? (std::string(failed_why) + ")").c_str() : "", words(best->v, best->w).c_str(),
                  1.f - std::exp(best->lps), lpc_now, best->lpc);
    Decision rd = finish(Decision::Mode::Release, *best, buf);
    rd.log_p_cont_now = lpc_now;          // F1: a gain (best->lpc > lpc_now) is an escape; none (pass (b), the stop) is not
    // ★ F2: a Release(stop) predicts REST at its end pose, which the brake profile guarantees; it promises no continuability
    //   gain (its point is that the next decision is made from rest, without the coast), so no release prediction is armed
    //   — judging it on a gain it never claimed would read every stop as a failed prediction and lay a trap on it.
    if (monitored and not best->stop)
    {
        // ★ round 4: the release's own prediction — the continuability it buys, judged when its hold completes
        mon->reset();
        mon->pending = true; mon->release = true; mon->t0 = in.now_s; mon->tau = best->hold;
        mon->lpc0 = lpc_now; mon->gain_pred = best->lpc - lpc_now; mon->p0 = in.pose;
        rd.armed = true;
    }
    return rd;
}
}  // namespace rc::policy
