// replay — re-run a countable agent's replay dump through the CURRENT engine (shared-engine plan revision 2, Task R1).
//
// The agent writes the dump with Model.ReplayDump = true (etc/replay/<node>_<run>_<serial>.bin, one per instance birth;
// format in src/countable_replay.h). This tool rebuilds the belief from the recorded seed (state + params), re-applies every
// recorded call (birth position covariance, room interior, updates, predicts, inflate_for_age, step-bound restores, front
// cues) and prints one CSV row per update. Columns use the ai2 log's names where the quantity is the same:
//   upd                 the update's index in the dump (0-based)
//   cycle,gated,npts    the ai2 log's cycle (processed_cycles), gated flag and camera point count of that update
//   lidar_only          the frame was LiDAR-only (a gated cycle's mask-attributed rays)
//   beam_staged         rays in the frame's beam set (the ai2 log's beam_staged)
//   cx..yaw             θ after the replayed update
//   std_cx..std_h       √ of the θθ diagonal; std_yaw = the marginal (door-mode) yaw std, std_yaw_within = √Σ(5,5)
//   gn_it,gn_conv,gn_lambda   the damped GN of the replayed update
//   omega_cx..omega_yaw the log-volatility ω (the ai2 log has omega_w and omega_yaw)
//   fe_upd              update()'s return value (NOT the ai2 log's `energy`, which is the mean mixture energy)
//   wall_in             1 when this update entered the wall latent's priors (a new wall edge for the instance, F1.4)
//   back_gap            the back face's gap to the frame's STAGED wall, (back_centre − wall.p)·n (< 0: through it; NaN: no wall)
//   gn_cap              1 when the update's GN ran into its iteration cap without converging
//   range_m             the camera's (else the robot's) distance to θ's centre at this update (for NEES by range bin)
//   jump_p              P(moved | data) of the update's volatility statistic (NaN: none computed)
//   q,std_q             the class proportion's posterior mean and σ after the update (K2a-L; NaN σ: the class declares none)
//   pstd_cx..pstd_yaw   √ of the PREDICTED θθ diagonal this update started from (Σ̄: the class prior on the first update)
//   dth_live            max |θ_replay − θ_live| (the live result the agent recorded; 0 ⇒ this engine reproduces the live run)
//   dP_live             max relative |diag P_replay − diag P_live| over the joint P (θ and every latent)
// Run: ./replay DUMP.bin [--from N] [--to N] [--allow-defaults] [--sig2-cam-measured] [--neighbour-size-std MANIFEST_DIR]
//              [--standoff MANIFEST_DIR] [--permanence MANIFEST_DIR] [--parts MANIFEST_DIR] [--size-mixture MANIFEST_DIR]
//   --lidar-sensor-model FILE gives the Helios SensorModel to frames whose dump predates it (their lidar_sensor is not ok). FILE
//   holds `key = value` lines (`#` comments): azimuth_step_deg, range_sigma_floor_m, range_k_rel, ring_elev_room_deg (comma-separated,
//   ROOM frame) — the line "[lidar-measures] sensor-model-file: …" the agent prints at start has exactly these.
//   (N = update index; rows outside are computed, not printed). --sig2-cam-measured re-stages every frame's camera latent
//   marginal with today's rule (rc::persistent_latent_inputs: the measured ZED boundary std, F1.6) from the frame's yaw entry,
//   so a dump recorded before that change replays with it; dth_live / dP_live then measure the change, not a stream defect.
//   --neighbour-size-std DIR does the same for the neighbours' size std (F1.7: Δ_w/√12, Δ_h/√12 of the neighbour class's
//   manifest in DIR), the class read from the recorded ForeignBox::cls (the neighbour's node name without its serial, F1 round
//   6.7). A dump recorded before cls existed carries none: those neighbours are left as recorded and counted (stderr).
//   --standoff DIR sets the seed's wall stand-off (F1.4) from the manifest of the dumped node's class in DIR
//   (rc::manifest::wall_standoff), as a dump recorded before the stand-off existed lacks it. --permanence DIR does the same for
//   the class permanence prior (F1 round 6; predict_period_s then keeps its default 0.1 s, the configs' AI2AgeNominalDtS).
//   --placement DIR sets the seed's placement prior P(against a wall) (CB1) from the manifest of the dumped node's class in DIR
//   ([prior.placement] p_against_wall; −1 when the class declares none), as a dump recorded before CB1 lacks it.
//   --rebirth FILE (CB1, COUNTERFACTUAL) replaces the recorded seed state of this dump with the one FILE gives for its stem (written
//   by tools/replay/birth_placement: the birth re-derived from the dump's first camera frame with the view-conditional placement),
//   and sets that birth's position covariance (the p_wall column, the birth's placement posterior, is informational: the mode prior
//   uses the class p_against_wall, --placement). One line per dump: stem changed p_wall cx cy H w h yaw c00 c01 c11 (decimal points, from_chars); the state and covariance are used
//   only when changed = 1 (a FREE -> WALL change: the recorded stream then holds no birth covariance to supersede). A dump not in
//   FILE is as recorded.
//   --parts DIR sets the seed's solid (K2a: params.shape_parts and params.solid_parts, common/ai_belief/parts_geometry.h) from the
//   manifest of the dumped node's class in DIR ([[shape.part]] and [shape] solid), as a dump recorded before K2a lacks it (and ran
//   the one-box solid). The dumped FRAMES are unchanged: what the live agent staged with its own θ trajectory (see the K2a report).
//   --size-mixture DIR (TB1) sets the class size prior from the manifest's [[prior.size_mixture]] (swap-expanded for a symmetric
//   class), the single-Gaussian prior keys (prior_height/footprint/depth m and std) to the mixture's MOMENTS (what the agent's loader
//   requires of countable.toml), and depth_unobs_precision = 0 (TB1's unpinned depth), as a dump recorded before TB1 lacks all three.
//   --seed-h-rule re-derives the seed's H with the birth rule (CountableBelief::seed_height, F1 round 6.2) from the dump's FIRST
//   camera frame (the birth cloud itself is not recorded), at the recorded born pose.
//   --f1-restage GAP re-stages every frame's rho_cam / rho_L with task-F1's rule (rc::ai::view: the viewpoints' SEPARATION from each
//   latent's anchor beyond its paid frontier, the kernels unchanged) for a dump recorded BEFORE F1, whose frames carry the old arc-length
//   rho and no viewpoints. It mirrors CountableFitter::stage_persistent / consume_paths from what the dump does record: the odometry
//   displacement since the last accepted update = the frame's chain_dr (an approximation: chain_dr also carries the pose increment over
//   a stretch the odometry could not integrate, which the agent's own F1 viewpoint skips); the camera position = camera_xy; the LiDAR
//   origin = the staged beam's origin (on a frame without beam rays, the last one shifted with the camera); GAP = the Helios max ring
//   gap the run logged ("[lidar-measures] Helios SensorModel: max ring gap"). A rejected update (RestoreEv) commits no anchor. The
//   result is a COUNTERFACTUAL replay — not the live run — so dth_live / dP_live then measure the change. Off: frames as recorded.
//   --outline FILE (WF1 round 1, COUNTERFACTUAL) stages the room outline in FILE ("x y" per line, the dump's room frame) on every
//   frame recorded without one, and implies --restage-wall (the staged wall's edge index must refer to that outline).
//   --restage-wall (WF1, COUNTERFACTUAL) re-stages every frame's wall by today's rule (CountableFitter::stage_room: the polygon edge
//   nearest the belief's back centre, the state's +Y face; normal by the polygon's orientation) from the frame's recorded outline.
//   The beam's foreign density stays as recorded. Off: the recorded wall (staged by the dump's rule).
//   --theta-cov appends, after dP_live, the 21 upper-triangle entries S_i_j (i <= j, i, j = 0..5 in the order cx cy H w h yaw) of the
//   FULL 6x6 theta covariance the update left (b.covariance(); the yaw entry is the within-mode Sigma(5,5)), %.9g. Off by default: the
//   default output is byte-identical to before. --wall-geom (CW1) appends, after dP_live and before the covariance, corner_gap = the
//   smallest gap of the footprint's four corners to the frame's STAGED wall line, min_k (p_k − wall.p)·n (< 0: a corner past it;
//   NaN: no wall staged), corner_gap_true = the same against the TRUE wall (the staged line moved by the wall latent's mean δ̂ along n,
//   where the engine evaluates the containment), and room_gap = the smallest signed distance of the corners to the frame's room polygon (< 0: a corner
//   outside the room; NaN: the frame carries no polygon, e.g. a dump recorded before CW1). corner_gap and corner_gap_true are against the
//   staged wall's LINE even when a polygon is present (room_gap is the polygon's). Off by default. The full block is NOT in the dump (the live result stores only diag P), so replaying
//   is the only way to recover it (first_visit_nees.py, AuRo test (a)).
// Exit status: 0 = the whole dump replayed; 1 = a stream error (truncated / malformed), or a field the code has was absent
// from the dump (missing) or unreadable (bad) — the replay then ran with that field's DEFAULT, which is not the live run, so
// it fails unless --allow-defaults says that is intended (e.g. a dump older than a new params member).
// The last lines (stderr) are always the summary: the final θ and σ, the max σ per DOF over every event after the first update (predicts
// included),
// the total GN steps, and the max dth_live and dP_live over the whole dump.
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iterator>
#include <memory>
#include <limits>
#include <optional>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <type_traits>
#include "countable_belief.h"
#include "cylinder_belief.h"
#include "countable_latent_inputs.h"
#include "countable_neighbour_size.h"
#include "../../../common/concept_manifest/layer_spread.h"
#include "../../common/concept_manifest/wall_standoff.h"
#include "../../common/concept_manifest/permanence.h"
#include "../../common/concept_manifest/shape_parts.h"
#include "../../common/concept_manifest/size_mixture.h"
#include "countable_replay.h"
#include "countable_lidar_sensor_file.h"
#include "countable_containment.h"
#include "countable_room_walls.h"
#include "countable_interpenetration.h"   // spec 2026-12-22-contact-constraints: NI1 solids and penetration depth

namespace
{
bool parse_int(std::string_view s, long& out)
{
    const auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), out);
    return ec == std::errc{} and p == s.data() + s.size();
}

void print_set(const char* what, const std::set<std::string>& s)
{
    if (s.empty()) return;
    std::fprintf(stderr, "replay: %s fields (%zu):", what, s.size());
    for (const auto& n : s) std::fprintf(stderr, " %s", n.c_str());
    std::fprintf(stderr, "\n");
}
}   // namespace

// ── the truth-stationary probe (spec 2026-12-21-truth-stationary) ──
using Vec6d = Eigen::Matrix<double, 6, 1>;
static rc::CountableBeliefState st6(const Vec6d& t) { return {float(t[0]), float(t[1]), float(t[2]), float(t[3]), float(t[4]), float(t[5])}; }
// The joint solve and the probe are written once over the belief type: the box (6 DOFs, θ = cx cy H w h yaw) and the cylinder (4, cx cy H r).
template <int N> using VecD = Eigen::Matrix<double, N, 1>;
template <class Bel> struct BelTraits;
template <> struct BelTraits<rc::CountableBelief>
{
    static constexpr int N = 6;
    static rc::CountableBeliefState st(const Vec6d& t) { return st6(t); }
    static std::array<float, 6> spread(const rc::CountableBelief& b) { return b.params().layer_spread_m; }
    static const std::array<float, 6>& sig2_cam(const rc::CountableFrame& f) { return f.sig2_cam; }
    static const std::array<float, 6>& sig2_L(const rc::CountableFrame& f) { return f.sig2_L; }
};
template <> struct BelTraits<rc::CylinderBelief>
{
    static constexpr int N = 4;
    static rc::CylinderState st(const VecD<4>& t) { return {float(t[0]), float(t[1]), float(t[2]), float(t[3])}; }
    static std::array<float, 4> spread(const rc::CylinderBelief& b) { const auto v = rc::CylinderEngineModel{const_cast<rc::CylinderBelief*>(&b)}.shape_spread(); return {v(0), v(1), v(2), v(3)}; }
    // the frame's 6-arrays onto (cx, cy, H, r): r takes the w entry's variance / 4 (w = 2r), as CylinderBelief::frame_latents
    static std::array<float, 4> sig2_cam(const rc::CountableFrame& f) { return {f.sig2_cam[0], f.sig2_cam[1], f.sig2_cam[2], 0.25f * f.sig2_cam[3]}; }
    static std::array<float, 4> sig2_L(const rc::CountableFrame& f) { return {f.sig2_L[0], f.sig2_L[1], f.sig2_L[2], 0.25f * f.sig2_L[3]}; }
};
template <int N> static VecD<N> nelder_mead(const std::function<double(const VecD<N>&)>& f, VecD<N> x0, const VecD<N>& step, int max_eval, double& fbest)
{
    using Vn = VecD<N>; constexpr std::size_t M = N + 1; std::array<Vn, M> P; std::array<double, M> F; P[0] = x0;
    for (int i = 0; i < N; ++i) { P[std::size_t(i + 1)] = x0; P[std::size_t(i + 1)][i] += step[i]; }
    int ev = 0; for (std::size_t i = 0; i < M; ++i) { F[i] = f(P[i]); ++ev; }
    while (ev < max_eval)
    {
        std::array<std::size_t, M> o; for (std::size_t i = 0; i < M; ++i) o[i] = i;
        std::ranges::sort(o, [&](std::size_t a, std::size_t b) { return F[a] < F[b]; });
        const std::size_t b = o[0], w = o[M - 1], sw = o[M - 2];
        double size = 0; for (std::size_t i = 1; i < M; ++i) size = std::max(size, ((P[o[i]] - P[b]).cwiseQuotient(step)).cwiseAbs().maxCoeff());
        if (size < 1e-3) break;   // simplex below a thousandth of the initial steps (20 µm, 0.002°)
        Vn c = Vn::Zero(); for (std::size_t i = 0; i < M - 1; ++i) c += P[o[i]]; c /= double(N);
        const Vn xr = c + (c - P[w]); const double fr = f(xr); ++ev;
        if (fr < F[b]) { const Vn xe = c + 2.0 * (c - P[w]); const double fe = f(xe); ++ev; if (fe < fr) { P[w] = xe; F[w] = fe; } else { P[w] = xr; F[w] = fr; } }
        else if (fr < F[sw]) { P[w] = xr; F[w] = fr; }
        else
        {
            const Vn xc = fr < F[w] ? Vn(c + 0.5 * (xr - c)) : Vn(c + 0.5 * (P[w] - c)); const double fc = f(xc); ++ev;
            if (fc < std::min(fr, F[w])) { P[w] = xc; F[w] = fc; }
            else for (std::size_t i = 1; i < M; ++i) { P[o[i]] = P[b] + 0.5 * (P[o[i]] - P[b]); F[o[i]] = f(P[o[i]]); ++ev; }
        }
    }
    std::size_t b = 0; for (std::size_t i = 1; i < M; ++i) if (F[i] < F[b]) b = i;
    fbest = F[b]; return P[b];
}

// ── follow-ups (spec 2026-12-21-truth-stationary, amendment 12-22) ──
// F2: drop every camera point and LiDAR ray whose endpoint is below zmin (room frame, floor = 0), keeping the per-ray arrays aligned.
static void cut_below(rc::CountableFrame& f, float zmin)
{
    std::vector<Eigen::Vector3f> P; std::vector<float> R, A;
    const bool hasR = f.R.size() == f.points.size(), hasA = f.point_azim.size() == f.points.size();
    for (std::size_t i = 0; i < f.points.size(); ++i)
        if (f.points[i].z() >= zmin) { P.push_back(f.points[i]); if (hasR) R.push_back(f.R[i]); if (hasA) A.push_back(f.point_azim[i]); }
    f.points = std::move(P); if (hasR) f.R = std::move(R); if (hasA) f.point_azim = std::move(A);
    auto& b = f.beam; const std::size_t n = b.endpoints.size();
    const bool hm = b.m.size() == n, hp = b.p_f.size() == n, hq = b.q.size() == n;
    std::vector<Eigen::Vector3d> E; std::vector<double> m, pf, q; double qs = 0.0;
    for (std::size_t i = 0; i < n; ++i)
    {
        if (b.endpoints[i].z() < zmin) continue;
        E.push_back(b.endpoints[i]); if (hm) m.push_back(b.m[i]); if (hp) pf.push_back(b.p_f[i]); if (hq) { q.push_back(b.q[i]); qs += b.q[i]; }
    }
    if (hq) b.q_sum = qs; else if (n > 0) b.q_sum *= double(E.size()) / double(n);   // no per-ray q recorded: Σq scaled by the share kept
    b.endpoints = std::move(E); if (hm) b.m = std::move(m); if (hp) b.p_f = std::move(pf); if (hq) b.q = std::move(q);
}
// F1: the joint minimum over θ and the shared latents (s_cam, s_L: ρ = 1, prior Δ²/12; b_cam, b_L per view: prior sig2 at the
// view's first frame), e and u held at 0; Levenberg–Marquardt on the channels' own GN blocks with energy acceptance.
struct LatentFrame { rc::CountableFrame f; int vc, vl; int look = 0; };
// one frame's data energy at (camera, LiDAR, θ-only) states, and its central-difference gradient in one of the three
template <class Bel> static double frame_E(const Bel& B, const rc::CountableFrame& f, const VecD<BelTraits<Bel>::N>& c, const VecD<BelTraits<Bel>::N>& l,
                          const VecD<BelTraits<Bel>::N>& t)
{ using Tr = BelTraits<Bel>; const double v = B.persistent_data_energy(Tr::st(c), Tr::st(l), Tr::st(t), f); return std::isfinite(v) ? v : 1e30; }
template <class Bel> static VecD<BelTraits<Bel>::N> frame_fd(const Bel& B, const rc::CountableFrame& f, const VecD<BelTraits<Bel>::N>& c,
                                                            const VecD<BelTraits<Bel>::N>& l, const VecD<BelTraits<Bel>::N>& t, int which)
{
    constexpr int N = BelTraits<Bel>::N; using Vn = VecD<N>;
    Vn g; const double h = 1e-5;
    for (int i = 0; i < N; ++i)
    {
        std::array<Vn, 3> p{c, l, t}, m{c, l, t}; p[std::size_t(which)][i] += h; m[std::size_t(which)][i] -= h;
        g[i] = (frame_E(B, f, p[0], p[1], p[2]) - frame_E(B, f, m[0], m[1], m[2])) / (2 * h);
    }
    return g;
}
// The GN pseudo-gradient −bd of each channel against the energy's own gradient, summed over the frames at one state s (all
// latents 0): relative error ‖g_GN − g_E‖/‖g_E‖ and cosine, per channel (camera, LiDAR, θ-only).
static void gn_vs_energy(const rc::CountableBelief& B, const std::vector<LatentFrame>& LF, const Vec6d& s, std::ofstream& o)
{
    std::array<Vec6d, 3> gn{Vec6d::Zero(), Vec6d::Zero(), Vec6d::Zero()}, ge = gn;
    for (const auto& x : LF)
    {
        Eigen::Matrix<float, 6, 6> Ic, Il, It; Eigen::Matrix<float, 6, 1> bc, bl, bt;
        B.accumulate_channels(st6(s), st6(s), st6(s), x.f, Ic, bc, Il, bl, It, bt);
        gn[0] -= bc.cast<double>(); gn[1] -= bl.cast<double>(); gn[2] -= bt.cast<double>();
        for (int w = 0; w < 3; ++w) ge[std::size_t(w)] += frame_fd(B, x.f, s, s, s, w);
    }
    for (int w = 0; w < 3; ++w)
    {
        const double n = ge[std::size_t(w)].norm(), d = (gn[std::size_t(w)] - ge[std::size_t(w)]).norm();
        const double cs = n > 0 and gn[std::size_t(w)].norm() > 0 ? gn[std::size_t(w)].dot(ge[std::size_t(w)]) / (n * gn[std::size_t(w)].norm()) : 1.0;
        o << ',' << n << ',' << (n > 0 ? d / n : 0.0) << ',' << cs;
    }
}
// F1: the joint minimum over θ and the shared latents (s_cam, s_L: ρ = 1, prior Δ²/12; b_cam, b_L per view: prior sig2 at the
// view's first frame), e and u held at 0. Levenberg–Marquardt with the ENERGY's gradient (central differences per frame and
// channel) and the channels' GN information as the metric, energy acceptance.
static void latent_probe(const rc::CountableBelief& belief, std::vector<LatentFrame> LF, const Vec6d& T, const Vec6d& est, const std::string& stem, std::ofstream& o)
{
    using MatX = Eigen::MatrixXd; using VecX = Eigen::VectorXd;
    for (auto& x : LF) { x.f.wall = rc::WallRef{}; x.f.room_axis_ok = false; x.f.room_polygon.clear(); }
    int Vc = 0, Vl = 0; for (const auto& x : LF) { Vc = std::max(Vc, x.vc + 1); Vl = std::max(Vl, x.vl + 1); }
    const int D = 18 + 6 * (Vc + Vl), oSc = 6, oSL = 12, oBc = 18, oBL = 18 + 6 * Vc;
    VecX pv = VecX::Zero(D);                                   // prior variance per latent coordinate (0 ⇒ held at 0)
    const auto& ls = belief.params().layer_spread_m;
    for (int i = 0; i < 6; ++i) { pv[oSc + i] = pv[oSL + i] = double(ls[std::size_t(i)]) * ls[std::size_t(i)] / 12.0; }
    std::vector<bool> seen_c(std::size_t(Vc), false), seen_l(std::size_t(Vl), false);
    for (const auto& x : LF)
    {
        if (not seen_c[std::size_t(x.vc)]) { seen_c[std::size_t(x.vc)] = true; for (int i = 0; i < 6; ++i) pv[oBc + 6 * x.vc + i] = x.f.sig2_cam[std::size_t(i)]; }
        if (not seen_l[std::size_t(x.vl)]) { seen_l[std::size_t(x.vl)] = true; for (int i = 0; i < 6; ++i) pv[oBL + 6 * x.vl + i] = x.f.sig2_L[std::size_t(i)]; }
    }
    const auto states = [&](const VecX& z, const LatentFrame& x, Vec6d& c, Vec6d& l)
    { const Vec6d th = z.head<6>(); c = th + z.segment<6>(oSc) + z.segment<6>(oBc + 6 * x.vc); l = th + z.segment<6>(oSL) + z.segment<6>(oBL + 6 * x.vl); };
    const auto J = [&](const VecX& z)
    {
        double e = 0.0;
        for (const auto& x : LF) { Vec6d c, l; states(z, x, c, l); e += frame_E(belief, x.f, c, l, z.head<6>()); }
        for (int k = 6; k < D; ++k) if (pv[k] > 0) e += 0.5 * z[k] * z[k] / pv[k];
        return e;
    };
    const auto build = [&](const VecX& z, MatX& H, VecX& g)
    {
        H = MatX::Zero(D, D); g = VecX::Zero(D);
        for (const auto& x : LF)
        {
            Vec6d c, l; states(z, x, c, l); const Vec6d th = z.head<6>();
            Eigen::Matrix<float, 6, 6> Ic, Il, It; Eigen::Matrix<float, 6, 1> bc, bl, bt;
            belief.accumulate_channels(st6(th), st6(c), st6(l), x.f, Ic, bc, Il, bl, It, bt);
            const Vec6d gc = frame_fd(belief, x.f, c, l, th, 0), gl = frame_fd(belief, x.f, c, l, th, 1), gt = frame_fd(belief, x.f, c, l, th, 2);
            const std::array<int, 3> ic{0, oSc, oBc + 6 * x.vc}, il{0, oSL, oBL + 6 * x.vl};
            for (int a : ic) { g.segment<6>(a) += gc; for (int b : ic) H.block<6, 6>(a, b) += Ic.cast<double>(); }
            for (int a : il) { g.segment<6>(a) += gl; for (int b : il) H.block<6, 6>(a, b) += Il.cast<double>(); }
            g.head<6>() += gt; H.block<6, 6>(0, 0) += It.cast<double>();
        }
        for (int k = 6; k < D; ++k) { if (pv[k] > 0) { H(k, k) += 1.0 / pv[k]; g[k] += z[k] / pv[k]; } else { H.row(k).setZero(); H.col(k).setZero(); H(k, k) = 1.0; g[k] = 0.0; } }
    };
    VecX z = VecX::Zero(D); z.head<6>() = T;
    const double J0 = J(z); double Jz = J0, lam = 1e-3; int acc = 0; MatX H; VecX g;
    for (int it = 0; it < 60; ++it)
    {
        build(z, H, g);
        bool moved = false, tiny = false;
        for (int tries = 0; tries < 16 and not moved; ++tries)
        {
            MatX Hd = H; Hd.diagonal() += lam * H.diagonal().cwiseAbs().cwiseMax(1e-9);
            const VecX dz = -Hd.ldlt().solve(g);
            const VecX zn = z + dz; const double Jn = J(zn);
            if (std::isfinite(Jn) and Jn < Jz) { tiny = dz.cwiseAbs().maxCoeff() < 1e-5 or Jz - Jn < 1e-6 * std::abs(Jz); z = zn; Jz = Jn; lam = std::max(lam / 4.0, 1e-9); moved = true; ++acc; }
            else lam *= 4.0;
        }
        if (not moved or tiny) break;
    }
    build(z, H, g);
    const auto put = [&](const Vec6d& v) { for (int i = 0; i < 6; ++i) o << ',' << v[i]; };
    o << stem << ',' << LF.size() << ',' << Vc << ',' << Vl << ',' << J0 << ',' << Jz << ',' << acc << ',' << g.norm();
    put(T); put(z.head<6>()); put(z.segment<6>(oSc)); put(z.segment<6>(oSL)); put(z.segment<6>(oBc)); put(z.segment<6>(oBL));
    for (int k = 6; k < 18; ++k) o << ',' << std::sqrt(pv[k]);
    for (int k = 0; k < 6; ++k) o << ',' << std::sqrt(pv[oBc + k]);
    for (int k = 0; k < 6; ++k) o << ',' << std::sqrt(pv[oBL + k]);
    gn_vs_energy(belief, LF, T, o); gn_vs_energy(belief, LF, est, o);
    o << '\n';
    std::fprintf(stderr, "replay: latent probe %s: %zu frames, %d+%d views, J %.1f → %.1f, %d accepted, |g| %.3g\n", stem.c_str(), LF.size(), Vc, Vl, J0, Jz, acc, g.norm());
}

// ── the joint-solve gate (spec 2026-12-22-joint-solve-gate) ──
// F1's energy J over θ and the shared latents, minimised from the engine's state after its FIRST update (both fronts), no truth used;
// σ from the Laplace Hessian of J (central differences of its gradient) at the minimum.
// ── contact constraints (spec 2026-12-22-contact-constraints-joint-solve + its amendment) ──
// Entered ONCE per solve, at θ (never per frame): E_attach (WF1 mixture, the engine's accumulate_wall_prior), E_contain (CW1, the
// engine's accumulate_containment, WallOffset{} = no wall latent: every edge at its staged line with the stand-in σ) on a copy of the
// look set's LAST frame (wall + outline kept), and E_nb (NI1 penetration ½p²/(σ_s² + outline vars) per part pair) against each
// neighbour θ_n = mean_n + z_n, z_n an unknown with prior N(0, diag sd_n²) (sd 0 ⇒ held fixed at mean_n).
struct NbSpec { rc::ai::beam::NeighbourSolid solid; Vec6d mean = Vec6d::Zero(), sd = Vec6d::Zero(); };
struct Constraints
{
    bool wall = false; rc::CountableFrame f; std::vector<NbSpec> nbs;
    static rc::ai::parts::Table table(const NbSpec& n)
    {
        rc::ai::parts::Table T{std::span<const rc::manifest::ShapePart>(n.solid.parts), n.solid.solid_is_parts, n.solid.panel_h_m, n.solid.panel_t_m};
        T.round_p = rc::manifest::round_share(n.solid.size_mixture, {n.mean[2], n.mean[3], n.mean[4]});
        return T;
    }
};
template <class Bel> struct JointProblem
{
    using Tr = BelTraits<Bel>; static constexpr int N = Tr::N; static constexpr bool kBox = std::is_same_v<Bel, rc::CountableBelief>;
    using Vn = VecD<N>;
    using MatX = Eigen::MatrixXd; using VecX = Eigen::VectorXd;
    const Bel& B; std::vector<LatentFrame> LF; int Vc = 0, Vl = 0, D = 0, oSc = N, oSL = 2 * N, oBc = 3 * N, oBL = 3 * N; VecX pv;
    long evals = 0;
    const Constraints* C = nullptr; int oN = 0;   // neighbour unknowns start at oN (6 each)
    std::vector<int> cidx;                        // the coordinates the constraint energy depends on: θ and the neighbour unknowns
    std::vector<int> fixed;                       // spec 2026-12-23-frontal-depth-diagnostic: coordinates held (g = 0, identity row in H)
    JointProblem(const Bel& b, std::vector<LatentFrame> lf, const Constraints* c = nullptr) : B(b), LF(std::move(lf)), C(c)
    {
        for (auto& x : LF) { x.f.wall = rc::WallRef{}; x.f.room_axis_ok = false; x.f.room_polygon.clear(); }
        std::map<int, int> rc_, rl_; for (auto& x : LF) { x.vc = rc_.try_emplace(x.vc, int(rc_.size())).first->second; x.vl = rl_.try_emplace(x.vl, int(rl_.size())).first->second; }
        Vc = int(rc_.size()); Vl = int(rl_.size()); D = 3 * N + N * (Vc + Vl); oBL = 3 * N + N * Vc; oN = D;
        if (C) D += 6 * int(C->nbs.size());
        pv = VecX::Zero(D);
        if (C)
        {
            for (std::size_t n = 0; n < C->nbs.size(); ++n) for (int i = 0; i < 6; ++i) pv[oN + 6 * int(n) + i] = C->nbs[n].sd[i] * C->nbs[n].sd[i];
            for (int i = 0; i < N; ++i) cidx.push_back(i);
            for (int k = oN; k < D; ++k) if (pv[k] > 0) cidx.push_back(k);
        }
        const auto ls = Tr::spread(B);
        for (int i = 0; i < N; ++i) pv[oSc + i] = pv[oSL + i] = double(ls[std::size_t(i)]) * ls[std::size_t(i)] / 12.0;
        std::vector<bool> sc(std::size_t(Vc), false), sl(std::size_t(Vl), false);
        for (const auto& x : LF)
        {
            if (not sc[std::size_t(x.vc)]) { sc[std::size_t(x.vc)] = true; for (int i = 0; i < N; ++i) pv[oBc + N * x.vc + i] = Tr::sig2_cam(x.f)[std::size_t(i)]; }
            if (not sl[std::size_t(x.vl)]) { sl[std::size_t(x.vl)] = true; for (int i = 0; i < N; ++i) pv[oBL + N * x.vl + i] = Tr::sig2_L(x.f)[std::size_t(i)]; }
        }
    }
    void states(const VecX& z, const LatentFrame& x, Vn& c, Vn& l) const
    { const Vn th = z.head<N>(); c = th + z.segment<N>(oSc) + z.segment<N>(oBc + N * x.vc); l = th + z.segment<N>(oSL) + z.segment<N>(oBL + N * x.vl); }
    double J(const VecX& z)
    {
        double e = 0.0;
        for (const auto& x : LF) { Vn c, l; states(z, x, c, l); e += frame_E(B, x.f, c, l, z.head<N>()); ++evals; }
        for (int k = N; k < D; ++k) if (pv[k] > 0) e += 0.5 * z[k] * z[k] / pv[k];
        return e + Ec(z);
    }
    // the constraint energy, its parts (attach, contain, nb) when asked
    double Ec(const VecX& z, std::array<double, 3>* parts = nullptr) const
    {
        if (not C) return 0.0;
        if constexpr (not kBox) return 0.0;   // constraints (wall, neighbours) are the box's
        else {
        std::array<double, 3> e{0, 0, 0};
        if (C->wall)
        {
            rc::CountableEngineModel m; m.b = const_cast<rc::CountableBelief*>(&B);
            rc::CountableEngineModel::Mat6 I = rc::CountableEngineModel::Mat6::Zero(); rc::CountableEngineModel::Vec6 bd = rc::CountableEngineModel::Vec6::Zero();
            const auto s = st6(z.head<6>());
            m.accumulate_wall_prior(s, C->f, I, bd, &e[0]);
            m.accumulate_containment(s, C->f, rc::ai::engine::WallOffset{}, I, bd, &e[1]);
        }
        std::vector<double> p, v; pen(z, p, v);
        for (std::size_t i = 0; i < p.size(); ++i) e[2] += 0.5 * p[i] * p[i] / v[i];
        if (parts) *parts = e;
        const double t = e[0] + e[1] + e[2];
        return std::isfinite(t) ? t : 1e30;
        }
    }
    // every (neighbour part, own part) pair's penetration depth and its variance σ_s² + both outline errors (NI1, Projector's form)
    void pen(const VecX& z, std::vector<double>& p, std::vector<double>& v) const
    {
        p.clear(); v.clear();
        if (not C or C->nbs.empty()) return;
        if constexpr (kBox) {
        const double s2 = double(B.params().model_sigma_m) * double(B.params().model_sigma_m);
        const auto A = rc::interp::solid_of(z.head<6>(), B.params().parts_table(), 0.0);
        for (std::size_t n = 0; n < C->nbs.size(); ++n)
        {
            const Vec6d th = C->nbs[n].mean + z.segment<6>(oN + 6 * int(n));
            const auto T = Constraints::table(C->nbs[n]);
            for (const auto& b : rc::interp::solid_of(th, T, 0.0))
                for (const auto& a : A) { p.push_back(rc::interp::penetration(a, b)); v.push_back(s2 + rc::interp::outline_var(a, b) + rc::interp::outline_var(b, a)); }
        }
        }
    }
    // gradient (central differences) and Gauss–Newton metric of the constraint energy over cidx: the wall terms' own GN block for θ
    // (accumulate_*'s Id), the NI pairs' JᵀJ/v with J the depth's central difference
    void build_c(const VecX& z, MatX& H, VecX& g) const
    {
        if (not C) return;
        if constexpr (kBox) {
        const double h = 1e-6;
        for (int k : cidx) { VecX a = z, b = z; a[k] += h; b[k] -= h; g[k] += (Ec(a) - Ec(b)) / (2 * h); }
        if (C->wall)
        {
            rc::CountableEngineModel m; m.b = const_cast<rc::CountableBelief*>(&B);
            rc::CountableEngineModel::Mat6 I = rc::CountableEngineModel::Mat6::Zero(); rc::CountableEngineModel::Vec6 bd = rc::CountableEngineModel::Vec6::Zero();
            const auto s = st6(z.head<6>());
            m.accumulate_wall_prior(s, C->f, I, bd, nullptr);
            m.accumulate_containment(s, C->f, rc::ai::engine::WallOffset{}, I, bd, nullptr);
            H.block<6, 6>(0, 0) += I.cast<double>();
        }
        std::vector<double> p0, v0; pen(z, p0, v0);
        if (p0.empty()) return;
        MatX Jp = MatX::Zero(Eigen::Index(p0.size()), Eigen::Index(cidx.size()));
        for (std::size_t c = 0; c < cidx.size(); ++c)
        {
            VecX a = z, b = z; a[cidx[c]] += h; b[cidx[c]] -= h; std::vector<double> pa, pb, va, vb; pen(a, pa, va); pen(b, pb, vb);
            for (std::size_t i = 0; i < p0.size(); ++i) Jp(Eigen::Index(i), Eigen::Index(c)) = (pa[i] - pb[i]) / (2 * h);
        }
        for (std::size_t r = 0; r < cidx.size(); ++r) for (std::size_t c = 0; c < cidx.size(); ++c)
        {
            double a = 0; for (std::size_t i = 0; i < p0.size(); ++i) a += Jp(Eigen::Index(i), Eigen::Index(r)) * Jp(Eigen::Index(i), Eigen::Index(c)) / v0[i];
            H(cidx[r], cidx[c]) += a;
        }
        }
    }
    // Laplace block of the constraint energy: second differences over cidx (h = 3 mm / 3 mrad, as the data blocks)
    void hess_c(const VecX& z, MatX& Hs) const
    {
        if (not C) return;
        if constexpr (kBox) {
        const double h = 3e-3, E0 = Ec(z);
        const auto E = [&](int i, double si, int j, double sj) { VecX a = z; a[i] += si * h; if (j >= 0) a[j] += sj * h; return Ec(a); };
        for (std::size_t r = 0; r < cidx.size(); ++r)
        {
            const int i = cidx[r];
            Hs(i, i) += (E(i, 1, -1, 0) - 2 * E0 + E(i, -1, -1, 0)) / (h * h);
            for (std::size_t c = 0; c < r; ++c)
            {
                const int j = cidx[c];
                const double x = (E(i, 1, j, 1) - E(i, 1, j, -1) - E(i, -1, j, 1) + E(i, -1, j, -1)) / (4 * h * h);
                Hs(i, j) += x; Hs(j, i) += x;
            }
        }
        }
    }
    void build(const VecX& z, MatX& H, VecX& g)
    {
        H = MatX::Zero(D, D); g = VecX::Zero(D);
        for (const auto& x : LF)
        {
            Vn c, l; states(z, x, c, l); const Vn th = z.head<N>();
            Eigen::Matrix<float, N, N> Ic, Il, It; Eigen::Matrix<float, N, 1> bc, bl, bt;
            B.accumulate_channels(Tr::st(th), Tr::st(c), Tr::st(l), x.f, Ic, bc, Il, bl, It, bt);
            const Vn gc = frame_fd(B, x.f, c, l, th, 0), gl = frame_fd(B, x.f, c, l, th, 1), gt = frame_fd(B, x.f, c, l, th, 2); evals += 12 * N;
            const std::array<int, 3> ic{0, oSc, oBc + N * x.vc}, il{0, oSL, oBL + N * x.vl};
            for (int a : ic) { g.segment<N>(a) += gc; for (int b : ic) H.block<N, N>(a, b) += Ic.template cast<double>(); }
            for (int a : il) { g.segment<N>(a) += gl; for (int b : il) H.block<N, N>(a, b) += Il.template cast<double>(); }
            g.head<N>() += gt; H.block<N, N>(0, 0) += It.template cast<double>();
        }
        build_c(z, H, g);
        for (int k = N; k < D; ++k) { if (pv[k] > 0) { H(k, k) += 1.0 / pv[k]; g[k] += z[k] / pv[k]; } else { H.row(k).setZero(); H.col(k).setZero(); H(k, k) = 1.0; g[k] = 0.0; } }
        for (int k : fixed) { H.row(k).setZero(); H.col(k).setZero(); H(k, k) = 1.0; g[k] = 0.0; }
    }
    // LM from z (F1's solver, cap `cap`): returns J at the end; it = iterations, hit = the cap was reached
    double lm(VecX& z, int cap, int& it, bool& hit)
    {
        double Jz = J(z), lam = 1e-3; MatX H; VecX g; hit = true;
        for (it = 0; it < cap; ++it)
        {
            build(z, H, g);
            bool moved = false, tiny = false;
            for (int tries = 0; tries < 16 and not moved; ++tries)
            {
                MatX Hd = H; Hd.diagonal() += lam * H.diagonal().cwiseAbs().cwiseMax(1e-9);
                const VecX zn = z - Hd.ldlt().solve(g); const double Jn = J(zn);
                if (std::isfinite(Jn) and Jn < Jz) { tiny = (zn - z).cwiseAbs().maxCoeff() < 1e-5 or Jz - Jn < 1e-6 * std::abs(Jz); z = zn; Jz = Jn; lam = std::max(lam / 4.0, 1e-9); moved = true; }
                else lam *= 4.0;
            }
            if (std::getenv("JOINT_TRACE")) std::fprintf(stderr, "  lm it %d J %.3f lam %.2g evals %ld\n", it, Jz, lam, evals);
            if (not moved or tiny) { hit = false; ++it; break; }
        }
        return Jz;
    }
    // Laplace: the Hessian of J, frame by frame. A frame's data energy is a SUM of three terms, each at its own state (camera at
    // c = θ + s_cam + b_cam^v, LiDAR at l = θ + s_L + b_L^v, θ-only at θ: persistent_data_energy), so its Hessian in (c, l, θ) is three
    // 6×6 blocks with zero cross blocks. Each block by second differences of the energy (h = 3 mm / 3 mrad: the curvature scan on the
    // development scene is flat from 1e-4 to 1e-2), mapped to z by the linear map, plus the priors.
    MatX hessian(const VecX& z)
    {
        MatX Hs = MatX::Zero(D, D); const double h = 3e-3;
        for (const auto& x : LF)
        {
            Vn c, l; states(z, x, c, l); const Vn th = z.head<N>();
            for (int w = 0; w < 3; ++w)
            {
                const auto E = [&](const Vn& d) { std::array<Vn, 3> s{c, l, th}; s[std::size_t(w)] += d; ++evals; return frame_E(B, x.f, s[0], s[1], s[2]); };
                const double E0 = E(Vn::Zero()); Eigen::Matrix<double, N, N> Hb;
                for (int i = 0; i < N; ++i)
                {
                    Vn ei = Vn::Zero(); ei[i] = h;
                    Hb(i, i) = (E(ei) - 2 * E0 + E(-ei)) / (h * h);
                    for (int j = 0; j < i; ++j)
                    {
                        Vn ej = Vn::Zero(); ej[j] = h;
                        Hb(i, j) = Hb(j, i) = (E(ei + ej) - E(ei - ej) - E(-ei + ej) + E(-ei - ej)) / (4 * h * h);
                    }
                }
                const std::array<int, 3> idx = w == 0 ? std::array<int, 3>{0, oSc, oBc + N * x.vc} : w == 1 ? std::array<int, 3>{0, oSL, oBL + N * x.vl} : std::array<int, 3>{0, -1, -1};
                for (int a : idx) for (int b : idx) if (a >= 0 and b >= 0) Hs.block<N, N>(a, b) += Hb;
            }
        }
        hess_c(z, Hs);
        for (int k = N; k < D; ++k) { if (pv[k] > 0) Hs(k, k) += 1.0 / pv[k]; else { Hs.row(k).setZero(); Hs.col(k).setZero(); Hs(k, k) = 1.0; } }
        return Hs;
    }
    // additivity check (JOINT_TRACE): the largest cross second difference between two channels' states at the first frame, against
    // the largest diagonal one
    void cross_check(const VecX& z)
    {
        const auto& x = LF.front(); Vn c, l; states(z, x, c, l); const Vn th = z.head<N>(); const double h = 3e-3; double cr = 0, dg = 0;
        for (int w1 = 0; w1 < 3; ++w1) for (int w2 = w1 + 1; w2 < 3; ++w2) for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j)
        {
            const auto E = [&](double si, double sj) { std::array<Vn, 3> s{c, l, th}; s[std::size_t(w1)][i] += si * h; s[std::size_t(w2)][j] += sj * h; return frame_E(B, x.f, s[0], s[1], s[2]); };
            cr = std::max(cr, std::abs((E(1, 1) - E(1, -1) - E(-1, 1) + E(-1, -1)) / (4 * h * h)));
        }
        for (int w = 0; w < 3; ++w) for (int i = 0; i < N; ++i)
        {
            std::array<Vn, 3> p{c, l, th}, m{c, l, th}; p[std::size_t(w)][i] += h; m[std::size_t(w)][i] -= h;
            dg = std::max(dg, std::abs((frame_E(B, x.f, p[0], p[1], p[2]) - 2 * frame_E(B, x.f, c, l, th) + frame_E(B, x.f, m[0], m[1], m[2])) / (h * h)));
        }
        std::fprintf(stderr, "  additivity: max |cross| %.3g vs max |diag| %.3g\n", cr, dg);
    }
    // the reference it replaces (a check only, JOINT_HCHECK): central differences of the full gradient
    MatX hessian_full(const VecX& z)
    {
        MatX Hs(D, D), Hg; VecX gp, gm; const double h = 1e-3;
        for (int j = 0; j < D; ++j) { VecX p = z, m = z; p[j] += h; m[j] -= h; build(p, Hg, gp); build(m, Hg, gm); Hs.col(j) = (gp - gm) / (2 * h); }
        Hs = 0.5 * (Hs + Hs.transpose());
        for (int k = N; k < D; ++k) if (pv[k] <= 0) { Hs.row(k).setZero(); Hs.col(k).setZero(); Hs(k, k) = 1.0; }
        return Hs;
    }
};
template <int N> static VecD<N> frame_cov(const Eigen::MatrixXd& C) { VecD<N> v; for (int i = 0; i < N; ++i) v[i] = C(i, i); return v; }
static Vec6d frame_cov6(const Eigen::MatrixXd& C) { return frame_cov<6>(C); }
// what a solve reports besides its CSV row: θ at the kept start, its Laplace variances (NaN unless the Hessian is positive definite), J
template <int N> struct SolveOut { VecD<N> theta = VecD<N>::Zero(), var = VecD<N>::Zero(); double J = 0.0; int best = 0; };
// one solve set (frames with look < nlook): both fronts from `birth`, the lower J kept, Laplace + GN σ at it; one CSV row
template <class Bel> static SolveOut<BelTraits<Bel>::N> joint_solve(const Bel& belief, const std::vector<LatentFrame>& all, int nlook, const VecD<BelTraits<Bel>::N>& birth,
                        const std::string& stem, const std::string& tag, std::ofstream& o, const Constraints* cons_in = nullptr)
{
    using MatX = Eigen::MatrixXd; using VecX = Eigen::VectorXd;
    constexpr int N = BelTraits<Bel>::N; constexpr bool kBox = std::is_same_v<Bel, rc::CountableBelief>; constexpr int kStarts = kBox ? 2 : 1;   // the box has a front/back yaw ambiguity, the cylinder none
    std::vector<LatentFrame> LF; for (const auto& x : all) if (x.look < nlook) LF.push_back(x);
    std::optional<Constraints> cons;
    if (cons_in)
    {   // the constraint frame: the look set's LAST frame, wall + outline as staged (the per-frame copies are cleared by JointProblem)
        cons = *cons_in; cons->f = LF.back().f;
        if (cons->wall and (not cons->f.wall.ok or cons->f.room_polygon.size() < 3))
            std::fprintf(stderr, "replay: constraints %s %s: last frame has wall.ok %d, outline %zu vertices (containment/attachment partly inert)\n",
                         stem.c_str(), tag.c_str(), int(cons->f.wall.ok), cons->f.room_polygon.size());
    }
    JointProblem<Bel> P(belief, LF, cons ? &*cons : nullptr);
    std::fprintf(stderr, "replay: joint solve %s: D %d (views cam %d, LiDAR %d)\n", tag.c_str(), P.D, P.Vc, P.Vl);
    const auto t0 = std::chrono::steady_clock::now();
    std::array<VecX, 2> z; std::array<double, 2> Jm{0.0, std::numeric_limits<double>::quiet_NaN()}; std::array<int, 2> it{}; std::array<bool, 2> hit{};
    for (int k = 0; k < kStarts; ++k)
    {
        z[std::size_t(k)] = VecX::Zero(P.D); z[std::size_t(k)].head<N>() = birth; if constexpr (kBox) z[std::size_t(k)][5] += k * M_PI;
        Jm[std::size_t(k)] = P.lm(z[std::size_t(k)], 200, it[std::size_t(k)], hit[std::size_t(k)]);
    }
    const int best = Jm[1] < Jm[0] ? 1 : 0; const VecX& zb = z[std::size_t(best)];
    const double ms_solve = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const long ev_solve = P.evals;
    const MatX Hl = P.hessian(zb); MatX Hg; VecX g; P.build(zb, Hg, g);
    if (std::getenv("JOINT_TRACE"))
    {   // where the exit gradient sits, and the Laplace Hessian's lowest eigen-directions (block of the largest component)
        const auto bn = [&](int o, int n) { return g.segment(o, n).norm(); };
        std::fprintf(stderr, "  exit |g| theta %.3g s_cam %.3g s_L %.3g b_cam %.3g b_L %.3g; theta g:", bn(0, N), bn(P.oSc, N), bn(P.oSL, N), bn(P.oBc, N * P.Vc), bn(P.oBL, N * P.Vl));
        for (int i = 0; i < N; ++i) std::fprintf(stderr, " %.3g", g[i]);
        std::fputc('\n', stderr);
        {   // step-size scan along θ: J's second difference and first difference
            VecX zz = zb; const double J0 = P.J(zz);
            for (int i = 0; i < N; ++i)
            {
                std::fprintf(stderr, "  theta[%d] d2J/h2:", i);
                for (double h : {1e-4, 1e-3, 3e-3, 1e-2, 3e-2}) { VecX p = zz, m = zz; p[i] += h; m[i] -= h; std::fprintf(stderr, " h%.0e %.4g", h, (P.J(p) - 2 * J0 + P.J(m)) / (h * h)); }
                std::fprintf(stderr, " | dJ/dh:");
                for (double h : {1e-5, 1e-4, 1e-3, 1e-2}) { VecX p = zz, m = zz; p[i] += h; m[i] -= h; std::fprintf(stderr, " %.4g", (P.J(p) - P.J(m)) / (2 * h)); }
                std::fputc('\n', stderr);
            }
        }
        P.cross_check(zb);
        Eigen::SelfAdjointEigenSolver<MatX> es(Hl);
        for (int k = 0; k < N; ++k)
        {
            Eigen::Index im; es.eigenvectors().col(k).cwiseAbs().maxCoeff(&im);
            const char* blk = im < N ? "theta" : im < P.oSL ? "s_cam" : im < P.oBc ? "s_L" : im < P.oBL ? "b_cam" : "b_L";
            std::fprintf(stderr, "  eig %d %.4g  main %s[%d] (%.2f)\n", k, es.eigenvalues()[k], blk, int(im < 3 * N ? im % N : (im - (im < P.oBL ? P.oBc : P.oBL)) % N), es.eigenvectors()(im, k));
        }
    }
    if (std::getenv("JOINT_HCHECK") and tag == "front")
    {
        const MatX Hf = P.hessian_full(zb);
        const MatX Cl = Hl.ldlt().solve(MatX::Identity(P.D, P.D)), Cf = Hf.ldlt().solve(MatX::Identity(P.D, P.D));
        std::fprintf(stderr, "replay: HCHECK max|dH|/max|H| %.3g; theta sd frame-wise vs full:", (Hl - Hf).cwiseAbs().maxCoeff() / Hf.cwiseAbs().maxCoeff());
        for (int i = 0; i < N; ++i) std::fprintf(stderr, " %.4g/%.4g", std::sqrt(Cl(i, i)), std::sqrt(Cf(i, i)));
        std::fputc('\n', stderr);
    }
    Eigen::LDLT<MatX> ld(Hl); const bool pd = ld.info() == Eigen::Success and ld.isPositive() and (ld.vectorD().array() > 0).all();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    MatX Cl = pd ? MatX(ld.solve(MatX::Identity(P.D, P.D))) : MatX::Constant(P.D, P.D, nan);
    const MatX Cg = Hg.ldlt().solve(MatX::Identity(P.D, P.D));
    const double ms_all = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const auto put = [&](const VecD<N>& v) { for (int i = 0; i < N; ++i) o << ',' << v[i]; };
    o << stem << ',' << tag << ',' << LF.size() << ',' << nlook << ',' << P.Vc << ',' << P.Vl << ',' << best << ',' << Jm[0] << ',' << Jm[1]
      << ',' << it[0] << ',' << it[1] << ',' << int(hit[0]) << ',' << int(hit[1]) << ',' << g.norm() << ',' << int(pd);
    put(birth); put(zb.head<N>()); put(frame_cov<N>(Cl)); o << ',' << Cl(0, 1); put(frame_cov<N>(Cg)); o << ',' << Cg(0, 1);
    o << ',' << ms_solve << ',' << ev_solve << ',' << ms_all << ',' << (ev_solve > 0 ? ms_solve / double(ev_solve) : nan);
    if constexpr (kBox) if (cons)
    {   // constraint diagnostics at the minimum: E_attach, E_contain, E_nb, the attachment responsibility r, wall staged, outline size,
        // neighbours, and each neighbour's offset z_n (its unknown, 6 each)
        std::array<double, 3> ep{}; P.Ec(zb, &ep);
        const double r = cons->wall and cons->f.wall.ok ? belief.attachment(st6(zb.head<6>()), cons->f).r : nan;
        o << ',' << ep[0] << ',' << ep[1] << ',' << ep[2] << ',' << r << ',' << int(cons->f.wall.ok) << ',' << cons->f.room_polygon.size() << ',' << cons->nbs.size();
        for (std::size_t n = 0; n < cons->nbs.size(); ++n) for (int i = 0; i < 6; ++i) o << ',' << zb[P.oN + 6 * int(n) + i];
    }
    o << '\n';
    std::fprintf(stderr, "replay: joint solve %s %s: %zu frames, %d looks, J %.1f / %.1f (front %d), it %d/%d%s, PD %d, %.0f ms (%.3f ms/eval)\n",
                 stem.c_str(), tag.c_str(), LF.size(), nlook, Jm[0], Jm[1], best, it[0], it[1], (hit[0] or hit[1]) ? " CAP" : "", int(pd), ms_all,
                 ev_solve > 0 ? ms_solve / double(ev_solve) : nan);
    SolveOut<N> out; out.theta = zb.head<N>(); out.var = frame_cov<N>(Cl); out.J = Jm[std::size_t(best)]; out.best = best;
    return out;
}

// one "STEM cx cy H w h yaw" line of a truth file (from_chars; the stem without directory or .bin)
static std::optional<Vec6d> read_truth(const std::string& file, std::string stem)
{
    if (const auto sl = stem.find_last_of('/'); sl != std::string::npos) stem = stem.substr(sl + 1);
    if (const auto dot = stem.rfind(".bin"); dot != std::string::npos) stem = stem.substr(0, dot);
    std::ifstream tf(file); std::string line; std::optional<Vec6d> truth;
    while (std::getline(tf, line))
    {
        std::vector<std::string_view> tok;
        for (std::size_t a = 0; a < line.size();) { const std::size_t b = line.find(' ', a), e = b == std::string::npos ? line.size() : b; if (e > a) tok.emplace_back(line.data() + a, e - a); a = e + 1; }
        if (tok.size() != 7 or tok[0] != stem) continue;
        Vec6d v; bool good = true;
        for (int j = 0; j < 6; ++j) { const auto t = tok[std::size_t(j + 1)]; const auto [q, ec] = std::from_chars(t.data(), t.data() + t.size(), v[j]); good = good and ec == std::errc{}; }
        if (good) truth = v;
    }
    return truth;
}

// spec 2026-12-23-frontal-depth-diagnostic: on the front set (look 0), the solve E, the truth T* (latents minimised), the
// front-preserving depth line through T*, and four solver starts; channel energies relative to R = (truth, zero latents).
static void front_diag(const rc::CountableBelief& belief, const std::vector<LatentFrame>& all, const Vec6d& birth, Vec6d T,
                       const std::string& stem, const std::string& out_file)
{
    using VecX = Eigen::VectorXd;
    std::vector<LatentFrame> LF; for (const auto& x : all) if (x.look < 1) LF.push_back(x);
    JointProblem<rc::CountableBelief> P(belief, LF, nullptr);
    // E: the front joint solve exactly as joint_solve (both fronts from birth, the lower J kept)
    std::array<VecX, 2> z; std::array<double, 2> Jm{}; std::array<int, 2> it{}; std::array<bool, 2> hit{};
    for (int k = 0; k < 2; ++k)
    {
        z[std::size_t(k)] = VecX::Zero(P.D); z[std::size_t(k)].head<6>() = birth; z[std::size_t(k)][5] += k * M_PI;
        Jm[std::size_t(k)] = P.lm(z[std::size_t(k)], 200, it[std::size_t(k)], hit[std::size_t(k)]);
    }
    const int best = Jm[1] < Jm[0] ? 1 : 0; const VecX zE = z[std::size_t(best)]; const double JE = Jm[std::size_t(best)];
    const Vec6d E6 = zE.head<6>();
    T[5] = E6[5] + std::remainder(T[5] - E6[5], 2 * M_PI);   // the estimate's branch, by 2π only (front and back stay distinct)
    // channel energies relative to R = (T, zero latents): exact, the three parts of a frame are additive by construction
    const auto chan = [&](const VecX& zz)
    {
        std::array<double, 4> e{0, 0, 0, 0};
        for (const auto& x : LF)
        {
            Vec6d c, l; P.states(zz, x, c, l); const Vec6d th = zz.head<6>();
            const double r = frame_E(belief, x.f, T, T, T);
            e[0] += frame_E(belief, x.f, c, T, T) - r; e[1] += frame_E(belief, x.f, T, l, T) - r; e[2] += frame_E(belief, x.f, T, T, th) - r;
        }
        for (int k = 6; k < P.D; ++k) if (P.pv[k] > 0) e[3] += 0.5 * zz[k] * zz[k] / P.pv[k];
        return e;
    };
    // θ held, latents minimised from zero
    const auto at = [&](const Vec6d& th, double& J)
    {
        P.fixed = {0, 1, 2, 3, 4, 5}; VecX zz = VecX::Zero(P.D); zz.head<6>() = th; int i = 0; bool h = false;
        J = P.lm(zz, 200, i, h); P.fixed.clear(); return zz;
    };
    // b̂: the local depth axis (yaw + π/2, the h direction) signed away from the look-0 camera
    const auto& f0 = LF.front().f;
    const Eigen::Vector3f cam = f0.view_cam ? *f0.view_cam
        : [&] { const Eigen::Vector2f c = f0.camera_xy.value_or(f0.robot_xy); return Eigen::Vector3f(c.x(), c.y(), 0.0f); }();
    Eigen::Vector2d bh(-std::sin(T[5]), std::cos(T[5]));
    if (bh.dot(Eigen::Vector2d(T[0] - cam.x(), T[1] - cam.y())) < 0) bh = -bh;
    const auto line = [&](double d) { Vec6d th = T; th[4] += d; th[0] += 0.5 * d * bh.x(); th[1] += 0.5 * d * bh.y(); return th; };
    std::ofstream o(out_file, std::ios::app); o.imbue(std::locale::classic());
    std::ofstream os(out_file + ".scan.csv", std::ios::app); os.imbue(std::locale::classic());
    const auto put6 = [](std::ostream& s, const Vec6d& v) { for (int i = 0; i < 6; ++i) s << ',' << v[i]; };
    const auto put4 = [](std::ostream& s, const std::array<double, 4>& v) { for (double x : v) s << ',' << x; };
    // E row as joint_solve prints θ (default precision), for the bit-identity check against the gate's front row
    o << stem << ",E," << best << ',' << JE; put6(o, E6); put4(o, chan(zE)); o << '\n';
    double JT = 0; const VecX zT = at(T, JT);
    o << stem << ",T," << 0 << ',' << JT; put6(o, T); put4(o, chan(zT)); o << '\n';
    // amendment 12-23 (report-only): the channel states at E and T*: s_cam, mean b_cam over views, s_L, mean b_L over views
    const auto lat = [&](const char* tag, const VecX& zz)
    {
        Vec6d bc = Vec6d::Zero(), bl = Vec6d::Zero();
        for (int v = 0; v < P.Vc; ++v) bc += zz.segment<6>(P.oBc + 6 * v) / double(P.Vc);
        for (int v = 0; v < P.Vl; ++v) bl += zz.segment<6>(P.oBL + 6 * v) / double(P.Vl);
        o << stem << ',' << tag << ',' << P.Vc << ',' << P.Vl; put6(o, zz.segment<6>(P.oSc)); put6(o, bc); put6(o, zz.segment<6>(P.oSL)); put6(o, bl); o << '\n';
    };
    lat("LE", zE); lat("LT", zT);
    if (std::getenv("FRONT_DIAG_LAT_ONLY")) { std::fprintf(stderr, "replay: front diag %s: latents only\n", stem.c_str()); return; }
    std::vector<double> ds; for (int k = -15; k <= 15; ++k) ds.push_back(0.02 * k); ds.push_back(E6[4] - T[4]);
    for (double d : ds)
    {
        double J = 0; const VecX zz = at(line(d), J);
        os << stem << ',' << d << ',' << J; put6(os, zz.head<6>()); put4(os, chan(zz)); os << '\n';
    }
    const std::array<double, 4> dy{0.0, 20.0 * M_PI / 180.0, -20.0 * M_PI / 180.0, M_PI};
    for (int s = 0; s < 4; ++s)
    {
        VecX zz = VecX::Zero(P.D); zz.head<6>() = T; zz[5] += dy[std::size_t(s)]; int i = 0; bool h = false;
        const double J = P.lm(zz, 200, i, h);
        o << stem << ",S" << s << ',' << i << ',' << J; put6(o, zz.head<6>()); put4(o, chan(zz)); o << '\n';
    }
    std::fprintf(stderr, "replay: front diag %s: J(E) %.2f J(T*) %.2f, %zu frames, %ld evals\n", stem.c_str(), JE, JT, LF.size(), P.evals);
}

// ── --cylinder (spec 2026-12-23-cylinder-primitive, Task 8) ──
// one "STEM cx cy H r z0" line of a cylinder truth file (from_chars; the stem without directory or .bin); z0 is not part of θ
static std::optional<VecD<4>> read_truth_cyl(const std::string& file, std::string stem)
{
    if (const auto sl = stem.find_last_of('/'); sl != std::string::npos) stem = stem.substr(sl + 1);
    if (const auto dot = stem.rfind(".bin"); dot != std::string::npos) stem = stem.substr(0, dot);
    std::ifstream tf(file); std::string line; std::optional<VecD<4>> truth;
    while (std::getline(tf, line))
    {
        std::vector<std::string_view> tok;
        for (std::size_t a = 0; a < line.size();) { const std::size_t b = line.find(' ', a), e = b == std::string::npos ? line.size() : b; if (e > a) tok.emplace_back(line.data() + a, e - a); a = e + 1; }
        if (tok.size() != 6 or tok[0] != stem) continue;
        VecD<4> v; bool good = true;
        for (int j = 0; j < 4; ++j) { const auto t = tok[std::size_t(j + 1)]; const auto [q, ec] = std::from_chars(t.data(), t.data() + t.size(), v[j]); good = good and ec == std::errc{}; }
        if (good) truth = v;
    }
    return truth;
}
// the card's [prior.radius] mean_m / std_m (the two params members the replay codec does not record; from_chars, no TOML library)
static std::optional<std::pair<float, float>> read_card_radius(const std::string& file)
{
    std::ifstream f(file); std::string line; bool in = false; std::optional<float> m, sd;
    const auto num = [](std::string_view v, std::optional<float>& out)
    {
        while (not v.empty() and (v.front() == ' ' or v.front() == '\t')) v.remove_prefix(1);
        float x = 0.0f; const auto [q, ec] = std::from_chars(v.data(), v.data() + v.size(), x);
        if (ec == std::errc{}) out = x;
    };
    while (std::getline(f, line))
    {
        std::string_view l = line; while (not l.empty() and (l.front() == ' ' or l.front() == '\t')) l.remove_prefix(1);
        if (l.starts_with('[')) { in = l.starts_with("[prior.radius]"); continue; }
        if (not in) continue;
        if (l.starts_with("mean_m")) { if (const auto eq = l.find('='); eq != std::string_view::npos) num(l.substr(eq + 1), m); }
        else if (l.starts_with("std_m")) { if (const auto eq = l.find('='); eq != std::string_view::npos) num(l.substr(eq + 1), sd); }
    }
    if (m and sd) return std::pair<float, float>{*m, *sd};
    return std::nullopt;
}
// The cylinder probe and joint solves on the kept frames. One CSV row: stem, truth4, probe4 (the minimum of Σ data_energy, Nelder-Mead
// started at the truth), front4 / all4 (joint solves from the birth state: look 0 / every look), front_sd4 / all_sd4 (Laplace σ),
// J_probe, J_front, J_all. The detail rows of the two solves go to OUT.joint.csv (joint_solve's own format).
static void cylinder_rows(const rc::CylinderBelief& belief, const std::vector<LatentFrame>& frames, int nlooks, const VecD<4>& birth, const VecD<4>& T,
                          const std::string& stem, std::ofstream& detail, std::ofstream& out)
{
    std::vector<rc::CountableFrame> sens;   // camera + LiDAR only, as the joint solve's own frames (JointProblem clears the same fields)
    for (const auto& x : frames) { sens.push_back(x.f); auto& f = sens.back(); f.wall = rc::WallRef{}; f.room_axis_ok = false; f.room_polygon.clear(); }
    const std::function<double(const VecD<4>&)> E = [&](const VecD<4>& t)
    {
        const auto s = BelTraits<rc::CylinderBelief>::st(t); double e = 0.0;
        for (const auto& f : sens) { const double x = belief.persistent_data_energy(s, s, s, f); e += std::isfinite(x) ? x : 1e30; }
        return e;
    };
    const VecD<4> step(0.02, 0.02, 0.02, 0.01);   // the simplex's initial edge per DOF (cx, cy, H, r): a search scale, not a gate
    double Jp = 0.0; const VecD<4> probe = nelder_mead<4>(E, T, step, 2000, Jp);
    const auto fr = joint_solve(belief, frames, 1, birth, stem, "front", detail);
    const auto al = joint_solve(belief, frames, nlooks, birth, stem, "all", detail);
    const auto put = [&](const VecD<4>& v) { for (int i = 0; i < 4; ++i) out << ',' << v[i]; };
    const auto sd = [](const VecD<4>& v) { VecD<4> r; for (int i = 0; i < 4; ++i) r[i] = std::sqrt(v[i]); return r; };
    out << stem; put(T); put(probe); put(fr.theta); put(al.theta); put(sd(fr.var)); put(sd(al.var)); out << ',' << Jp << ',' << fr.J << ',' << al.J << '\n';
    std::fprintf(stderr, "replay: cylinder %s: %zu kept frames, %d looks, J probe %.1f front %.1f all %.1f\n", stem.c_str(), frames.size(), nlooks, Jp, fr.J, al.J);
}

static void energy_probe(const rc::CountableBelief& belief, const std::vector<rc::CountableFrame>& frames, std::string stem,
                         const std::string& truth_file, const std::string& out_file)
{
    const std::optional<Vec6d> truth = read_truth(truth_file, stem);
    if (const auto sl = stem.find_last_of('/'); sl != std::string::npos) stem = stem.substr(sl + 1);
    if (const auto dot = stem.rfind(".bin"); dot != std::string::npos) stem = stem.substr(0, dot);
    if (not truth) { std::fprintf(stderr, "replay: --energy-probe: no truth line for %s\n", stem.c_str()); return; }
    std::vector<rc::CountableFrame> sens = frames;
    for (auto& f : sens) { f.wall = rc::WallRef{}; f.room_axis_ok = false; f.room_polygon.clear(); }   // camera + LiDAR only
    const auto energy = [&](const std::vector<rc::CountableFrame>& F) { return [&belief, &F](const Vec6d& t)
    {
        const auto s = st6(t); double e = 0.0;
        for (const auto& f : F) { const double x = belief.persistent_data_energy(s, s, s, f); e += std::isfinite(x) ? x : 1e30; }
        return e;
    }; };
    const auto Es = energy(sens), Ef = energy(frames);
    const auto& es = belief.state(); const Vec6d est(es.cx, es.cy, es.H, es.w, es.h, es.yaw);
    Vec6d T = *truth;
    // unwrap the truth's yaw to the estimate's branch (same angle, no flip: front and back differ)
    T[5] = est[5] + std::remainder(T[5] - est[5], 2 * M_PI);
    const Vec6d h(1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 0.1 * M_PI / 180.0), step(0.02, 0.02, 0.02, 0.05, 0.05, 2.0 * M_PI / 180.0);
    Vec6d g; for (int i = 0; i < 6; ++i) { Vec6d a = T, b = T; a[i] += h[i]; b[i] -= h[i]; g[i] = (Es(a) - Es(b)) / (2 * h[i]); }
    double fs = 0, ff = 0;
    // the frames carry no wall, room axis or outline: E_full IS E_sens, its minimum is the same (not searched twice)
    const bool same = std::ranges::none_of(frames, [](const rc::CountableFrame& f) { return f.wall.ok or f.room_axis_ok or not f.room_polygon.empty(); });
    const Vec6d ms = nelder_mead<6>(Es, T, step, 2000, fs); const Vec6d mf = same ? ms : nelder_mead<6>(Ef, T, step, 2000, ff); if (same) ff = fs;
    std::ofstream o(out_file, std::ios::app); o.imbue(std::locale::classic());
    const auto put = [&](const Vec6d& v) { for (int i = 0; i < 6; ++i) o << ',' << v[i]; };
    o << stem << ',' << frames.size() << ',' << Es(T) << ',' << Es(est) << ',' << Ef(T) << ',' << Ef(est) << ',' << fs << ',' << ff;
    put(T); put(est); put(g); put(ms); put(mf); o << '\n';
    std::fprintf(stderr, "replay: energy probe %s: %zu frames, E_sens truth %.1f est %.1f min %.1f | E_full truth %.1f est %.1f min %.1f\n",
                 stem.c_str(), frames.size(), Es(T), Es(est), fs, Ef(T), Ef(est), ff);
}

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: %s DUMP.bin [--from N] [--to N] [--allow-defaults] [--sig2-cam-measured] [--neighbour-size-std DIR] [--standoff DIR] [--placement DIR] [--rebirth FILE] [--permanence DIR] [--parts DIR] [--size-mixture DIR] [--seed-h-rule] [--theta-cov] [--wall-geom] [--f1-restage GAP] [--lidar-sensor-model FILE]\n", argv[0]);
        return 2;
    }
    long from = 0, to = std::numeric_limits<long>::max();
    bool allow_defaults = false, sig2_cam_measured = false;
    std::string neighbour_manifests, standoff_manifests, permanence_manifests, parts_manifests, placement_manifests, rebirth_file,
                size_mixture_manifests;
    bool seed_h_rule = false, theta_cov = false, wall_geom = false;
    // --energy-probe TRUTH OUT (spec 2026-12-21-truth-stationary): the data energy at the truth and at the final estimate, its
    // gradient at the truth, and its minimum started at the truth, on every 12th update frame; one CSV row appended to OUT.
    std::string cyl_truth_file, cyl_out_file, card_file; std::unique_ptr<rc::CylinderBelief> cylb; std::optional<VecD<4>> cyl_birth;   // --cylinder TRUTH OUT, --card FILE
    std::string fd_truth_file, fd_out_file;   // spec 2026-12-23-frontal-depth-diagnostic: --front-diag TRUTH OUT
    std::string probe_truth_file, probe_out_file; std::vector<rc::CountableFrame> probe_frames_v; long probe_k = 0;
    // amendment 12-22: --latent-probe TRUTH OUT (F1) and --probe-zmin Z (F2: points/rays below Z dropped from the probe frames)
    std::string latent_truth_file, latent_out_file; std::vector<LatentFrame> latent_frames_v; long latent_k = 0; int view_c = -1, view_l = -1;
    float probe_zmin = -1e9f;
    // spec 2026-12-22-joint-solve-gate: --joint-solve OUT NGOOD (looks < NGOOD are the good ones: solved alone too when more were found);
    // --diag-cam N (arms a/b: SolverConfig::diag_cam)
    // spec 2026-12-22-contact-constraints: --constraints wall|wall+nb, --neighbours FILE (lines: STEM MANIFEST θ6 sd6)
    std::string constraints_mode, neighbours_file;
    std::string joint_out_file; int joint_ngood = 0, diag_cam = 0; std::vector<LatentFrame> joint_frames_v; long joint_k = 0;
    int jview_c = -1, jview_l = -1, jlook = -1; Eigen::Vector3f jcam(NAN, NAN, NAN); std::optional<Vec6d> joint_birth;
    bool f1_restage = false;
    bool restage_wall = false;   // WF1: re-stage each frame's wall by today's rule (COUNTERFACTUAL)
    bool no_complement = false;
    bool face_occ = false;         // --face-occ (COUNTERFACTUAL): step 3 renderer with walls/neighbours as occluders
    std::string lidar_sensor_file;   // --lidar-sensor-model FILE: the Helios SensorModel for frames whose dump predates it
    bool face_resolved = false;    // --face-resolved (COUNTERFACTUAL): the renderer multiplies faces by P(>=1 sample)
    bool lidar_face_obs = false;   // --lidar-face-obs (COUNTERFACTUAL): the LiDAR as face observations (needs --lidar-sensor-model on an older dump)
    bool axis_quarter = false;     // --axis-quarter (COUNTERFACTUAL): Model.RoomAxisQuarter
    bool size_from_prior = false;  // --size-from-prior (COUNTERFACTUAL): (w, h) considered, not estimated (Model.SizeFromPrior)
    std::string layer_spread_manifest;   // --layer-spread FILE.toml (COUNTERFACTUAL): the shape latent's spread from that card
    bool face_obs = false;         // --face-obs (COUNTERFACTUAL): step 3b face observations instead of the camera point term
    float depth_unobs = -1.0f;     // --depth-unobs X (COUNTERFACTUAL): footprint unobserved-axis boost precision (0 = off)
    float top_precision = -1.0f;   // --top-precision X (COUNTERFACTUAL): the top anchor's precision (1/m²; 0 = off)
    long gn_iters = -1;            // --gn-iters N (COUNTERFACTUAL): the GN iteration cap
    bool to_given = false;   // --no-complement (COUNTERFACTUAL): drop the camera mask-complement term from every frame
    std::string frames_file;     // --frames FILE: per update, the frame weights the engine was given (diagnostic)
    std::string gn_trace_file;
    std::string lidar_face_diag_file;   // --lidar-face-diag FILE: the LiDAR face terms per update
    std::string face_diag_file;   // --face-diag FILE: the face terms per update (step 3b)   // --gn-trace FILE: one row per GN step of every update in [--from, --to] (Model.GnTrace = 2)
    std::string outline_file;    // WF1 round 1: a room outline for frames recorded without one (COUNTERFACTUAL)
    float f1_gap = 0.0f;
    long neighbours_without_class = 0;
    for (int i = 2; i < argc; ++i)
    {
        const std::string_view k = argv[i];
        if (k == "--allow-defaults") { allow_defaults = true; continue; }
        if (k == "--sig2-cam-measured") { sig2_cam_measured = true; continue; }
        if (k == "--neighbour-size-std" and i + 1 < argc) { neighbour_manifests = argv[++i]; continue; }
        if (k == "--standoff" and i + 1 < argc) { standoff_manifests = argv[++i]; continue; }
        if (k == "--placement" and i + 1 < argc) { placement_manifests = argv[++i]; continue; }
        if (k == "--rebirth" and i + 1 < argc) { rebirth_file = argv[++i]; continue; }
        if (k == "--front-diag" and i + 2 < argc) { fd_truth_file = argv[++i]; fd_out_file = argv[++i]; joint_out_file = fd_out_file + ".joint.csv"; continue; }
        if (k == "--cylinder" and i + 2 < argc) { cyl_truth_file = argv[++i]; cyl_out_file = argv[++i]; joint_out_file = cyl_out_file + ".joint.csv"; continue; }
        if (k == "--card" and i + 1 < argc) { card_file = argv[++i]; continue; }
        if (k == "--energy-probe" and i + 2 < argc) { probe_truth_file = argv[++i]; probe_out_file = argv[++i]; continue; }
        if (k == "--latent-probe" and i + 2 < argc) { latent_truth_file = argv[++i]; latent_out_file = argv[++i]; continue; }
        if (k == "--constraints" and i + 1 < argc) { constraints_mode = argv[++i]; continue; }
        if (k == "--neighbours" and i + 1 < argc) { neighbours_file = argv[++i]; continue; }
        if (k == "--joint-solve" and i + 2 < argc) { joint_out_file = argv[++i]; const std::string_view z = argv[++i]; std::from_chars(z.data(), z.data() + z.size(), joint_ngood); continue; }
        if (k == "--diag-cam" and i + 1 < argc) { const std::string_view z = argv[++i]; std::from_chars(z.data(), z.data() + z.size(), diag_cam); continue; }
        if (k == "--probe-zmin" and i + 1 < argc) { const std::string_view z = argv[++i]; std::from_chars(z.data(), z.data() + z.size(), probe_zmin); continue; }
        if (k == "--permanence" and i + 1 < argc) { permanence_manifests = argv[++i]; continue; }
        if (k == "--parts" and i + 1 < argc) { parts_manifests = argv[++i]; continue; }
        if (k == "--size-mixture" and i + 1 < argc) { size_mixture_manifests = argv[++i]; continue; }
        if (k == "--seed-h-rule") { seed_h_rule = true; continue; }
        if (k == "--no-complement") { no_complement = true; continue; }
        if (k == "--frames" and i + 1 < argc) { frames_file = argv[++i]; continue; }
        if (k == "--lidar-sensor-model" and i + 1 < argc) { lidar_sensor_file = argv[++i]; continue; }
        if (k == "--face-resolved") { face_resolved = true; continue; }
        if (k == "--face-obs") { face_obs = true; continue; }
        if (k == "--axis-quarter") { axis_quarter = true; continue; }
        if (k == "--size-from-prior") { size_from_prior = true; continue; }
        if (k == "--layer-spread" and i + 1 < argc) { layer_spread_manifest = argv[++i]; continue; }
        if (k == "--lidar-face-obs") { lidar_face_obs = true; continue; }
        if (k == "--lidar-face-diag" and i + 1 < argc) { lidar_face_diag_file = argv[++i]; continue; }
        if (k == "--face-occ") { face_occ = true; continue; }
        if (k == "--face-diag" and i + 1 < argc) { face_diag_file = argv[++i]; continue; }
        if (k == "--depth-unobs" and i + 1 < argc)
        {
            const std::string_view a = argv[++i];
            if (std::from_chars(a.data(), a.data() + a.size(), depth_unobs).ec != std::errc{}) { std::fprintf(stderr, "replay: bad --depth-unobs\n"); return 2; }
            continue;
        }
        if (k == "--top-precision" and i + 1 < argc)
        {
            const std::string_view a = argv[++i];
            if (std::from_chars(a.data(), a.data() + a.size(), top_precision).ec != std::errc{}) { std::fprintf(stderr, "replay: bad --top-precision\n"); return 2; }
            continue;
        }
        if (k == "--gn-iters" and i + 1 < argc and parse_int(argv[i + 1], gn_iters)) { ++i; continue; }
        if (k == "--gn-trace" and i + 1 < argc) { gn_trace_file = argv[++i]; continue; }
        if (k == "--theta-cov") { theta_cov = true; continue; }
        if (k == "--wall-geom") { wall_geom = true; continue; }
        if (k == "--restage-wall") { restage_wall = true; continue; }
        if (k == "--outline" and i + 1 < argc) { outline_file = argv[++i]; restage_wall = true; continue; }
        if (k == "--f1-restage" and i + 1 < argc)
        {
            const std::string_view a = argv[++i];
            const auto [p, ec] = std::from_chars(a.data(), a.data() + a.size(), f1_gap);
            if (ec != std::errc{} or p != a.data() + a.size() or not (f1_gap > 0.0f))
            {
                std::fprintf(stderr, "replay: bad --f1-restage %s (the Helios max ring gap, rad, > 0)\n", argv[i]);
                return 2;
            }
            f1_restage = true;
            continue;
        }
        if (k == "--to") to_given = true;
        long* dst = k == "--from" ? &from : k == "--to" ? &to : nullptr;
        if (dst == nullptr or i + 1 >= argc or not parse_int(argv[i + 1], *dst))
        {
            std::fprintf(stderr, "replay: bad argument %s\n", argv[i]);
            return 2;
        }
        ++i;
    }

    rc::replay::Reader reader;
    rc::LidarSensor lidar_sensor;   // from --lidar-sensor-model; not ok ⇒ frames keep what the dump carries
    long sensor_applied = 0;
    if (not lidar_sensor_file.empty())
    {
        std::ifstream sf(lidar_sensor_file, std::ios::binary);
        const std::string text((std::istreambuf_iterator<char>(sf)), std::istreambuf_iterator<char>());
        std::string err;
        if (not sf or not rc::replay::parse_lidar_sensor(text, lidar_sensor, err) or not lidar_sensor.ok())
        {
            std::fprintf(stderr, "replay: bad --lidar-sensor-model %s: %s\n", lidar_sensor_file.c_str(),
                         err.empty() ? "unreadable or not ok (>= 2 rings, azimuth step > 0, range sigma floor > 0)" : err.c_str());
            return 2;
        }
        std::fprintf(stderr, "replay: --lidar-sensor-model %s: %zu rings (applies to frames whose dump lacks the SensorModel)\n",
                     lidar_sensor_file.c_str(), lidar_sensor.ring_elev_rad.size());
    }
    std::vector<Eigen::Vector2f> outline;
    if (not outline_file.empty())
    {   // "x y" per line, decimal points, std::from_chars (locale-independent)
        std::ifstream of(outline_file);
        std::string line;
        while (std::getline(of, line))
        {
            const char* b = line.data(); const char* e = b + line.size();
            float x = 0.0f, y = 0.0f;
            auto r1 = std::from_chars(b, e, x);
            if (r1.ec != std::errc{}) continue;
            const char* q = r1.ptr; while (q < e and *q == ' ') ++q;
            auto r2 = std::from_chars(q, e, y);
            if (r2.ec != std::errc{}) continue;
            outline.emplace_back(x, y);
        }
        std::fprintf(stderr, "replay: outline %s: %zu vertices (COUNTERFACTUAL: staged on frames recorded without one; walls re-staged)\n",
                     outline_file.c_str(), outline.size());
        if (outline.size() < 3) { std::fprintf(stderr, "replay: bad --outline %s\n", outline_file.c_str()); return 2; }
    }
    std::FILE* frames_out = frames_file.empty() ? nullptr : std::fopen(frames_file.c_str(), "w");
    if (frames_out) std::fprintf(frames_out, "upd,cycle,npts,look_weight,lidar_look_weight,fresh_cam0,fresh_cam3,dt_s,rays,converged,gn_it\n");
    std::FILE* face_out = face_diag_file.empty() ? nullptr : std::fopen(face_diag_file.c_str(), "w");
    if (face_out) std::fprintf(face_out, "upd,cycle,n,cam_x,cam_y,cam_z,v_top,e_px,e_nx,e_py,e_ny,half_x,half_y,r_px,r_nx,r_py,r_ny,m_px,m_nx,m_py,m_ny,s_px,s_nx,s_py,s_ny\n");
    std::FILE* lface_out = lidar_face_diag_file.empty() ? nullptr : std::fopen(lidar_face_diag_file.c_str(), "w");
    if (lface_out) std::fprintf(lface_out, "t,upd,k,e,r,m,sigma,top_share,sum_q,n_rays,sum_w\n");
    std::uint64_t lface_seq = 0;
    std::FILE* gn_trace = gn_trace_file.empty() ? nullptr : std::fopen(gn_trace_file.c_str(), "w");
    if (gn_trace)
        std::fprintf(gn_trace, "upd,cycle,step,lambda,rho,pred,J_before,J_after,accepted,db_norm,"
                               "b_cam,b_camx,b_lidar,b_theta,b_prior,a_cam,a_camx,a_lidar,a_theta,a_prior,"
                               "d_cx,d_cy,d_H,d_w,d_h,d_yaw,d0s_cx,d0s_cy,d0s_H,d0s_w,d0s_h,d0s_yaw\n");
    if (not reader.open(argv[1]))
    {
        std::fprintf(stderr, "replay: %s\n", reader.error().c_str());
        return 1;
    }
    std::printf("upd,cycle,gated,npts,lidar_only,beam_staged,cx,cy,H,w,h,yaw,std_cx,std_cy,std_H,std_w,std_h,std_yaw,"
                "std_yaw_within,gn_it,gn_conv,gn_lambda,omega_cx,omega_cy,omega_H,omega_w,omega_h,omega_yaw,fe_upd,"
                "pstd_cx,pstd_cy,pstd_H,pstd_w,pstd_h,pstd_yaw,wall_in,back_gap,gn_cap,range_m,jump_p,q,std_q,dth_live,dP_live");
    if (wall_geom) std::printf(",corner_gap,corner_gap_true,room_gap");
    if (theta_cov)
        for (int i = 0; i < 6; ++i)
            for (int j = i; j < 6; ++j) std::printf(",S_%d_%d", i, j);
    std::printf("\n");

    std::string geom_tail; // --wall-geom: corner_gap, corner_gap_true, room_gap of the update (CW1)
    std::string cov_tail;  // --theta-cov: the update's 21 covariance entries, printed after the live comparison columns
    std::string pending;   // the row of the last update, printed once its live result (if any) is known
    const auto flush = [&](double dth, double dP)
    {
        if (pending.empty()) return;
        std::printf("%s,%.9g,%.9g%s%s\n", pending.c_str(), dth, dP, geom_tail.c_str(), cov_tail.c_str());
        pending.clear();
    };
    rc::CountableBelief belief;
    // --f1-restage: the fitter's F1 bookkeeping, carried across the dump (see the header note).
    struct F1Restage
    {
        rc::ai::view::ViewState v;                         // the viewpoints + anchors after the last ACCEPTED update
        rc::ai::view::ViewState staged;                    // the last replayed update's staged view
        bool pending = false, restored = false, camera = false, lidar = false;
        float rho_cam = 1.0f, rho_lat = 1.0f, rho_H = 1.0f;
        std::optional<Eigen::Vector3f> L;                  // the last LiDAR origin seen (room frame)
        std::optional<Eigen::Vector2f> L_minus_cam;        // its offset from the camera then
        long frames = 0, no_beam_origin = 0;
    } f1;
    const auto f1_frame = [&](rc::CountableFrame& f)
    {
        namespace vw = rc::ai::view;
        if (f1.pending and not f1.restored) f1.v = vw::view_commit(f1.staged, f1.camera, f1.lidar, f1.rho_cam, f1.rho_lat, f1.rho_H);
        f1.pending = false; f1.restored = false;
        ++f1.frames;
        if (not f.beam.endpoints.empty())
        {
            f1.L = f.beam.origin.template cast<float>();
            if (f.camera_xy.has_value()) f1.L_minus_cam = f1.L->head<2>() - *f.camera_xy;
        }
        else if (f1.L.has_value() and f1.L_minus_cam.has_value() and f.camera_xy.has_value())
        {
            f1.L->head<2>() = *f.camera_xy + *f1.L_minus_cam;
            ++f1.no_beam_origin;
        }
        const auto& s = belief.state();
        const Eigen::Vector2f c(s.cx, s.cy);
        const std::optional<Eigen::Vector2f> Lxy = f1.L.has_value() ? std::optional<Eigen::Vector2f>(f1.L->head<2>()) : std::nullopt;
        f.view = vw::view_stage(f1.v, f.camera_xy, Lxy, f.chain_dr, c);
        float rho_cam = 1.0f;   // as CountableFitter::stage_persistent
        if (f.camera_xy.has_value())
        {
            const Eigen::Vector2f r = *f.camera_xy - c;
            const float z = r.norm();
            if (z > 0.0f)
            {
                const Eigen::Vector2f t(-r.y() / z, r.x() / z);
                const Eigen::Vector2f ux(std::cos(s.yaw), std::sin(s.yaw)), uy(-std::sin(s.yaw), std::cos(s.yaw));
                const float w_perp = s.w * std::abs(ux.dot(t)) + s.h * std::abs(uy.dot(t));
                if (w_perp > 0.0f) rho_cam = vw::rho_camera(vw::anchor_separation(f.view.a_cam, f.view.cam), z, w_perp);
            }
        }
        float rho_lat = 1.0f, rho_H = 1.0f;
        if (f1.L.has_value())
        {
            const float zl = (f1.L->head<2>() - c).norm();
            rho_lat = vw::rho_lidar_lateral(vw::anchor_separation(f.view.a_lat, f.view.L), f1_gap);
            const auto span = belief.params().span();
            const float z_edge = span.hangs() ? span.z0(s.H) : s.H;
            if (zl > 0.0f)
                rho_H = vw::rho_lidar_height(vw::anchor_separation(f.view.a_H, f.view.L), zl, std::atan2(z_edge - f1.L->z(), zl), f1_gap);
        }
        f.rho_cam.fill(rho_cam);
        f.rho_L = {rho_lat, rho_lat, rho_H, rho_lat, rho_lat, rho_lat};
        f1.staged = f.view;
        f1.camera = not f.points.empty();
        f1.lidar = belief.lidar_measured(f);
        f1.rho_cam = rho_cam; f1.rho_lat = rho_lat; f1.rho_H = rho_H;
        f1.pending = true;
    };
    std::optional<std::array<float, 11>> rebirth;   // CB1: changed p_wall cx cy H w h yaw c00 c01 c11 for this dump's stem
    if (not rebirth_file.empty())
    {
        std::ifstream rf(rebirth_file);
        if (not rf) { std::fprintf(stderr, "replay: cannot open --rebirth %s\n", rebirth_file.c_str()); return 2; }
        std::string stem = argv[1];
        if (const auto sl = stem.find_last_of('/'); sl != std::string::npos) stem = stem.substr(sl + 1);
        if (const auto dot = stem.rfind(".bin"); dot != std::string::npos) stem = stem.substr(0, dot);
        std::string line;
        while (std::getline(rf, line))
        {
            std::vector<std::string_view> tok;
            for (std::size_t a = 0; a < line.size();)
            {
                const std::size_t b = line.find(' ', a);
                const std::size_t e = b == std::string::npos ? line.size() : b;
                if (e > a) tok.emplace_back(line.data() + a, e - a);
                a = e + 1;
            }
            if (tok.size() != 12 or tok[0] != stem) continue;
            std::array<float, 11> v{};
            bool good = true;
            for (int j = 0; j < 11; ++j)
            {
                const auto t = tok[std::size_t(j + 1)];
                const auto [p, ec] = std::from_chars(t.data(), t.data() + t.size(), v[std::size_t(j)]);
                good = good and ec == std::errc{} and p == t.data() + t.size();
            }
            if (not good) { std::fprintf(stderr, "replay: malformed --rebirth line for %s\n", stem.c_str()); return 2; }
            rebirth = v;
        }
        std::fprintf(stderr, "replay: rebirth %s\n", rebirth ? "from the re-derived birth (COUNTERFACTUAL)" : "none for this dump (as recorded)");
    }
    std::optional<std::pair<float, float>> card_radius;
    if (not cyl_truth_file.empty())
    {
        card_radius = card_file.empty() ? std::nullopt : read_card_radius(card_file);
        if (not card_radius) { std::fprintf(stderr, "replay: --cylinder needs --card FILE with a [prior.radius] mean_m and std_m\n"); return 2; }
        std::fprintf(stderr, "replay: --cylinder: radius prior %.4f +- %.4f from %s\n", card_radius->first, card_radius->second, card_file.c_str());
    }
    double worst_th = 0.0, worst_P = 0.0;
    long compared = 0, gn_total = 0, complements = 0, complements_rebuilt = 0, probe_frames = 0;
    std::array<double, 6> sd_max{};
    long upd = -1;
    const auto track = [&](const rc::CountableBelief& b)
    {   // after the first update only: before it Σ is the birth prior, not anything the estimator concluded
        if (upd < 0) return;
        for (int i = 0; i < 6; ++i) sd_max[std::size_t(i)] = std::max(sd_max[std::size_t(i)], std::sqrt(std::max(0.0, double(b.covariance()(i, i)))));
    };
    const bool ok = rc::replay::play(reader, belief,
        [&](const rc::replay::UpdateEv& ev, const rc::CountableBelief& b, float fe)
        {
            const double nan = std::numeric_limits<double>::quiet_NaN();
            flush(nan, nan);   // the previous update had no live result recorded
            ++upd;
            if (cylb)
            {   // --cylinder: every frame updates the cylinder belief beside the box one; its birth is the state after the first update
                cylb->update(ev.frame);
                if (upd == 0) { const auto& c = cylb->state(); cyl_birth = VecD<4>(c.cx, c.cy, c.H, c.r); }
            }
            if (upd == 0 and not joint_out_file.empty()) { const auto& s0 = b.state(); joint_birth = Vec6d(s0.cx, s0.cy, s0.H, s0.w, s0.h, double(s0.yaw)); }
            if (not probe_truth_file.empty() and probe_k++ % 12 == 0) { probe_frames_v.push_back(ev.frame); if (probe_zmin > -1e8f) cut_below(probe_frames_v.back(), probe_zmin); }
            if (not joint_out_file.empty())
            {   // views as F1; a look starts where the believed camera position changes (constant within a parked look)
                if (jview_c < 0 or ev.frame.rho_cam[0] < 1.0f) ++jview_c;
                if (jview_l < 0 or ev.frame.rho_L[0] < 1.0f) ++jview_l;
                const Eigen::Vector3f cam = ev.frame.view_cam ? *ev.frame.view_cam
                    : [&] { const Eigen::Vector2f c = ev.frame.camera_xy.value_or(ev.frame.robot_xy); return Eigen::Vector3f(c.x(), c.y(), 0.0f); }();
                if (jlook < 0 or not (cam == jcam)) { ++jlook; jcam = cam; }
                if (joint_k++ % 12 == 0) joint_frames_v.push_back({ev.frame, jview_c, jview_l, jlook});
            }
            if (not latent_truth_file.empty())
            {   // a view starts where the engine re-draws b (ρ_x < 1), counted over EVERY frame, kept or not
                if (view_c < 0 or ev.frame.rho_cam[0] < 1.0f) ++view_c;
                if (view_l < 0 or ev.frame.rho_L[0] < 1.0f) ++view_l;
                if (latent_k++ % 12 == 0) { latent_frames_v.push_back({ev.frame, view_c, view_l}); if (probe_zmin > -1e8f) cut_below(latent_frames_v.back().f, probe_zmin); }
            }
            if (ev.frame.complement)
            {   // play rebuilt it (Task 1b); the probe guard checks the rebuilt projection against the live libdsr samples
                ++complements;
                complements_rebuilt += ev.frame.complement->ok();
                probe_frames += rc::replay::complement_probe_mismatches(ev.frame) > 0;
            }
            if (frames_out)
                std::fprintf(frames_out, "%ld,%lld,%zu,%.6g,%.6g,%.6g,%.6g,%.4g,%zu,%d,%d\n", upd, static_cast<long long>(ev.cycle), ev.frame.points.size(),
                             ev.frame.look_weight, ev.frame.lidar_look_weight, ev.frame.fresh_cam[0], ev.frame.fresh_cam[3], ev.frame.dt_s,
                             ev.frame.beam.endpoints.size(), b.last_gn_converged() ? 1 : 0, b.last_gn_iters());
            if (lface_out and b.last_lidar_face_diag().seq != lface_seq)
            {   // one block of 4 rows per update whose LiDAR went through the face term (a frame on the beam writes none)
                const auto& d = b.last_lidar_face_diag();
                lface_seq = d.seq;
                for (int k = 0; k < 4; ++k)
                    std::fprintf(lface_out, "%lld,%ld,%d,%.5f,%.4f,%.4f,%.5f,%.4f,%.5f,%zu,%.5f\n", static_cast<long long>(ev.cycle), upd, k,
                                 d.e[std::size_t(k)], d.r[std::size_t(k)], d.m[std::size_t(k)], d.sigma[std::size_t(k)],
                                 d.top_share[std::size_t(k)], d.q_sum, d.n, d.sum_w);
            }
            if (face_out)
            {
                const auto& d = b.last_face_diag();
                std::fprintf(face_out, "%ld,%lld,%zu,%.3f,%.3f,%.3f,%.3f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%.4f,%.4f,%.4f\n",
                             upd, static_cast<long long>(ev.cycle), d.n, d.cam.x(), d.cam.y(), d.cam.z(), d.v_top, d.e[0], d.e[1], d.e[2], d.e[3],
                             d.half[0], d.half[2], d.r[0], d.r[1], d.r[2], d.r[3], d.m[0], d.m[1], d.m[2], d.m[3], d.sigma[0], d.sigma[1],
                             d.sigma[2], d.sigma[3]);
            }
            if ((gn_trace or to_given) and upd > to) { if (gn_trace) std::fclose(gn_trace); std::fprintf(stderr, "replay: --gn-trace stops after update %ld\n", to); std::exit(0); }
            if (upd < from or upd > to) return;
            const auto& s = b.state();
            const auto& S = b.covariance();
            const auto sd = [&](int i) { return std::sqrt(std::max(0.0f, S(i, i))); };
            const auto& om = b.log_volatility();
            const auto& Pb = b.dbg_Pbar_tt();
            const auto pd = [&](int i) { return std::sqrt(std::max(0.0f, Pb(i, i))); };
            gn_total += b.last_gn_iters();
            char row[1024];
            std::snprintf(row, sizeof row,
                          "%ld,%lld,%d,%zu,%d,%zu,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%d,%d,%.6g,"
                          "%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.9g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%d,%.6g,%d,%.4f,%.4g,%.9g,%.6g",
                          upd, static_cast<long long>(ev.cycle), ev.gated ? 1 : 0, ev.frame.points.size(),
                          ev.frame.lidar_only ? 1 : 0, ev.frame.beam.endpoints.size(),
                          s.cx, s.cy, s.H, s.w, s.h, s.yaw, sd(0), sd(1), sd(2), sd(3), sd(4),
                          std::sqrt(std::max(0.0f, b.yaw_marginal_var())), sd(5),
                          b.last_gn_iters(), b.last_gn_converged() ? 1 : 0, b.last_lambda(),
                          om(0), om(1), om(2), om(3), om(4), om(5), fe, pd(0), pd(1), pd(2), pd(3), pd(4), pd(5), b.last_wall_entered() ? 1 : 0,
                          ev.frame.wall.ok ? double((b.back_centre(s) - ev.frame.wall.p).dot(ev.frame.wall.n))
                                           : std::numeric_limits<double>::quiet_NaN(),
                          (b.last_gn_iters() >= b.params().gn_iters_max and not b.last_gn_converged()) ? 1 : 0,
                          double((ev.frame.camera_xy.value_or(ev.frame.robot_xy) - Eigen::Vector2f(s.cx, s.cy)).norm()),
                          b.last_jump_p(), b.proportion_value(0), b.params().shape_proportions.empty()
                                                              ? std::numeric_limits<double>::quiet_NaN() : b.proportion_std(0));
            pending = row;
            if (gn_trace) for (const auto& st : b.dbg_gn_steps())
            {
                std::fprintf(gn_trace, "%ld,%lld,%d,%.6g,%.6g,%.6g,%.9g,%.9g,%d,%.6g", upd, static_cast<long long>(ev.cycle), st.step, st.lambda,
                             st.rho, st.pred, st.J_before, st.J_after, st.accepted, st.db_norm);
                for (int c = 0; c < 5; ++c) std::fprintf(gn_trace, ",%.9g", st.parts_before[std::size_t(c)]);
                for (int c = 0; c < 5; ++c) std::fprintf(gn_trace, ",%.9g", st.parts_after[std::size_t(c)]);
                for (int k = 0; k < st.d.size(); ++k) std::fprintf(gn_trace, ",%.6g", st.d(k));
                for (int k = 0; k < st.d0_sigma.size(); ++k) std::fprintf(gn_trace, ",%.6g", st.d0_sigma(k));
                std::fputc('\n', gn_trace);
            }
            geom_tail.clear();
            if (wall_geom)
            {
                namespace ct = rc::containment;
                const auto& fw = ev.frame.wall;
                const double nan = std::numeric_limits<double>::quiet_NaN();
                double cg = nan, ct_true = nan, rg = nan;
                if (fw.ok)
                {
                    cg = ct_true = std::numeric_limits<double>::infinity();
                    const double dl = b.wall_offset_mean(fw);   // the TRUE wall is the staged line + δ̂·n (the engine's θ + B_w b)
                    for (const auto& k : ct::corners(s.cx, s.cy, s.w, s.h, s.yaw))
                    {
                        cg = std::min(cg, double((k.p - fw.p).dot(fw.n)));
                        ct_true = std::min(ct_true, double((k.p - fw.p).dot(fw.n)) - dl);
                    }
                }
                if (ev.frame.room_polygon.size() >= 3)
                    rg = ct::min_corner_distance(s.cx, s.cy, s.w, s.h, s.yaw, ev.frame.room_polygon, false, fw.p, fw.n);
                char g[96];
                std::snprintf(g, sizeof g, ",%.6g,%.6g,%.6g", cg, ct_true, rg);
                geom_tail = g;
            }
            cov_tail.clear();
            if (theta_cov)
                for (int i = 0; i < 6; ++i)
                    for (int j = i; j < 6; ++j)
                    {
                        char c[40];
                        std::snprintf(c, sizeof c, ",%.9g", double(S(i, j)));
                        cov_tail += c;
                    }
        },
        [&](const rc::replay::ResultEv& live, const rc::CountableBelief& b)
        {
            const auto& s = b.state();
            const double dth = std::max({std::abs(double(s.cx) - live.theta.cx), std::abs(double(s.cy) - live.theta.cy),
                                         std::abs(double(s.H) - live.theta.H), std::abs(double(s.w) - live.theta.w),
                                         std::abs(double(s.h) - live.theta.h), std::abs(double(s.yaw) - live.theta.yaw)});
            const auto& P = b.joint_covariance();
            // A dump recorded before K2a-L lacks the appended proportion latent(s) (the last rows of P): the common prefix is compared.
            const std::size_t n_cmp = live.p_diag.size() == std::size_t(P.rows()) ? live.p_diag.size()
                                    : live.p_diag.size() + std::size_t(rc::CountableEngineModel::kProportions) == std::size_t(P.rows())
                                        ? live.p_diag.size() : 0;
            double dP = n_cmp > 0 ? 0.0 : std::numeric_limits<double>::infinity();
            for (int i = 0; std::isfinite(dP) and i < int(n_cmp); ++i)
            {
                const double a = P(i, i), l = live.p_diag[std::size_t(i)], m = std::max(std::abs(a), std::abs(l));
                if (m > 0.0) dP = std::max(dP, std::abs(a - l) / m);
            }
            worst_th = std::max(worst_th, dth);
            worst_P  = std::max(worst_P, dP);
            ++compared;
            flush(dth, dP);
        },
        track,
        [&](rc::CountableFrame& f)
        {
            if (no_complement) f.complement.reset();
            if (lidar_sensor.ok() and not f.lidar_sensor.ok()) { f.lidar_sensor = lidar_sensor; ++sensor_applied; }
            if (f1_restage) f1_frame(f);
            const bool inject = not outline.empty() and f.room_polygon.size() < 3;
            if (inject)
            {   // what CountableFitter::stage_room stages from an outline: the polygon, its principal axis (room_axis), the wall below
                f.room_polygon = outline;
                if (not f.room_axis_ok)
                {
                    double sx = 0.0, sy = 0.0;
                    for (std::size_t i = 0; i < outline.size(); ++i)
                    {
                        const Eigen::Vector2f e = outline[(i + 1) % outline.size()] - outline[i];
                        const double len = e.norm(), th = std::atan2(e.y(), e.x());
                        sx += len * std::cos(4.0 * th); sy += len * std::sin(4.0 * th);
                    }
                    if (sx * sx + sy * sy > 1e-12) { f.room_axis_ok = true; f.room_axis = float(0.25 * std::atan2(sy, sx)); }
                }
            }
            if (restage_wall and (f.wall.ok or inject) and f.room_polygon.size() >= 3)
            {   // WF1: CountableFitter::stage_room's rule today — the polygon edge nearest the belief's BACK centre (the state's +Y
                // face; a symmetric class's centre), its normal from the polygon's orientation. The beam's foreign density in the
                // dump was staged with the recorded wall and is left as recorded.
                const auto& s = belief.state();
                const Eigen::Vector2f q = belief.params().symmetric ? Eigen::Vector2f(s.cx, s.cy) : belief.back_centre(s);
                const auto& poly = f.room_polygon;
                float best = std::numeric_limits<float>::max();
                int bi = -1;
                Eigen::Vector2f bf = Eigen::Vector2f::Zero();
                for (std::size_t i = 0; i < poly.size(); ++i)
                {
                    const Eigen::Vector2f a = poly[i], ab = poly[(i + 1) % poly.size()] - a;
                    if (not (ab.squaredNorm() > 1e-8f)) continue;
                    const Eigen::Vector2f foot = a + std::clamp((q - a).dot(ab) / ab.squaredNorm(), 0.0f, 1.0f) * ab;
                    if ((q - foot).squaredNorm() < best) { best = (q - foot).squaredNorm(); bi = int(i); bf = foot; }
                }
                if (bi >= 0) f.wall = rc::polygon_edge_wall(poly, bi, bf, f.wall.room);
            }
            if (sig2_cam_measured)
            {
                const float yaw_std = std::sqrt(std::max(0.0f, f.sig2_cam[5]));
                f.sig2_cam = rc::persistent_latent_inputs({0.0f, 0.0f, yaw_std}, rc::LatentView{}).sig2_cam;
            }
            if (not neighbour_manifests.empty())
                for (auto& nb : f.foreign_boxes)
                {
                    if (nb.cls.empty()) { ++neighbours_without_class; continue; }
                    if (const auto sd = rc::neighbour_size_std(neighbour_manifests + "/" + nb.cls + ".concept.toml"))
                    { nb.std(3) = (*sd)[0]; nb.std(4) = (*sd)[1]; }
                }
        },
        [&](rc::replay::SeedEv& seed)
        {
            if (not gn_trace_file.empty()) seed.params.gn_trace = 2;   // diagnostic only: no model effect
            if (top_precision >= 0.0f) seed.params.top_no_float_precision = top_precision;
            if (depth_unobs >= 0.0f) seed.params.depth_unobs_precision = depth_unobs;
            if (face_obs) seed.params.face_observations = true;
            if (axis_quarter) seed.params.room_axis_quarter = true;
            if (size_from_prior) seed.params.size_from_prior = true;
            if (not layer_spread_manifest.empty())
            {
                const auto ls = rc::manifest::layer_spread(layer_spread_manifest, 6);
                if (ls.delta_m.empty()) throw std::runtime_error(layer_spread_manifest + ": no [shape].layer_spread_m");
                std::ranges::copy(ls.delta_m, seed.params.layer_spread_m.begin());
            }
            if (lidar_face_obs) seed.params.lidar_face_observations = true;
            if (face_occ) seed.params.face_occlusion = true;
            if (face_resolved) seed.params.face_resolved = true;
            if (gn_iters > 0) seed.params.gn_iters_max = int(gn_iters);
            if (diag_cam > 0) seed.params.diag_cam = diag_cam;
            if (rebirth)
            {
                const auto& r = *rebirth;
                if (r[0] != 0.0f) seed.state = rc::CountableBeliefState{r[2], r[3], r[4], r[5], r[6], r[7]};
            }
            if (seed_h_rule)
            {   // F1 round 6.2's rule on the first camera frame (the birth cloud is not in the dump), at the recorded born pose
                const auto pts = rc::replay::first_camera_points(argv[1]);
                const float H0 = seed.state.H;
                if (not pts.empty()) seed.state.H = rc::CountableBelief(seed.state, seed.params).seed_height(pts, rc::kZedYoloBoundaryStdM);
                std::fprintf(stderr, "replay: seed H %.4f -> %.4f (the rule on the first camera frame, %zu points)\n", H0, seed.state.H, pts.size());
            }
            if (not permanence_manifests.empty())
                if (const auto pm = rc::manifest::permanence(permanence_manifests + "/" + rc::node_class(seed.node) + ".concept.toml"))
                {
                    seed.params.move_rate_per_day = pm->move_rate_per_day;
                    seed.params.move_scale_m = pm->move_scale_m;
                    seed.params.move_scale_rad = pm->move_scale_rad;
                }
            if (not parts_manifests.empty())
            {
                const std::string path = parts_manifests + "/" + rc::node_class(seed.node) + ".concept.toml";
                seed.params.shape_parts = rc::manifest::load_shape_parts(path);   // throws on a malformed table: a stream error
                seed.params.solid_parts = rc::manifest::load_solid_is_parts(path);
                seed.params.shape_proportions = rc::manifest::load_shape_proportions(path);
                std::fprintf(stderr, "replay: solid %s (%zu part(s)) from %s\n", seed.params.solid_parts ? "parts" : "box",
                             seed.params.shape_parts.size(), path.c_str());
            }
            if (not size_mixture_manifests.empty())
            {   // TB1: the type × swap size mixture + its moments as the Gaussian keys + the unpinned depth
                const std::string path = size_mixture_manifests + "/" + rc::node_class(seed.node) + ".concept.toml";
                auto& P = seed.params;
                P.size_mixture = rc::manifest::expand_swap(rc::manifest::load_size_mixture(path), P.symmetric);
                if (not P.size_mixture.empty())
                {
                    const auto m = rc::manifest::moments(P.size_mixture);   // over (H, w, h)
                    P.prior_height_m = float(m.mean[0]); P.prior_height_std = float(m.std[0]);
                    P.prior_footprint_m = float(m.mean[1]); P.prior_footprint_std = float(m.std[1]);
                    P.prior_depth_m = float(m.mean[2]); P.prior_depth_std = float(m.std[2]);
                    P.depth_unobs_precision = 0.0f;
                }
                std::fprintf(stderr, "replay: size mixture %zu component(s) from %s\n", P.size_mixture.size(), path.c_str());
            }
            if (not placement_manifests.empty())
            {   // CB1: the class's placement mixture (a dump recorded before CB1 lacks placement_p_against_wall)
                const std::string path = placement_manifests + "/" + rc::node_class(seed.node) + ".concept.toml";
                seed.params.placement_p_against_wall = rc::manifest::placement_p_against_wall(path).value_or(-1.0f);
                std::fprintf(stderr, "replay: placement p_against_wall %.2f from %s\n", seed.params.placement_p_against_wall, path.c_str());
            }
            if (standoff_manifests.empty()) return;
            const std::string path = standoff_manifests + "/" + rc::node_class(seed.node) + ".concept.toml";
            if (const auto so = rc::manifest::wall_standoff(path))
            {
                seed.params.wall_standoff_m = so->mean_m;
                seed.params.wall_standoff_std_m = so->std_m;
                std::fprintf(stderr, "replay: stand-off %.3f +- %.3f m from %s\n", so->mean_m, so->std_m, path.c_str());
            }
        },
        [&](const rc::CountableBelief&) { f1.restored = true; },
        [&](rc::CountableBelief& b)
        {
            if (not cyl_truth_file.empty())
            {   // the cylinder starts from the box's seed state, r = (w + h) / 4, under the dump's params + the card's cylinder members
                const auto& s0 = b.state(); auto p = b.params();
                p.cylinder = true; p.prior_radius_m = card_radius->first; p.prior_radius_std = card_radius->second;
                cylb = std::make_unique<rc::CylinderBelief>(rc::CylinderState{s0.cx, s0.cy, s0.H, 0.25f * (s0.w + s0.h)}, p);
            }
            if (not rebirth or (*rebirth)[0] == 0.0f) return;
            const auto& r = *rebirth;
            Eigen::Matrix2f C;
            C << r[8], r[9], r[9], r[10];
            b.set_birth_position_cov(C);
        });
    flush(std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN());

    // ET1: a dump recorded before ET1 carries no elapsed time (frame.dt_s, the predict's dt_s). The belief then predicts ONE nominal
    // period per call (dt_s = −1), which is exactly what the live run did at the time: not a default that changes the replay, so
    // it is a warning, not a FAIL.
    std::set<std::string> missing = reader.diag().missing;
    {
        bool no_dt = false;
        for (auto it = missing.begin(); it != missing.end();)
        {
            const std::string& n = *it;
            if (n == "dt_s" or (n.size() > 5 and n.ends_with(".dt_s"))) { no_dt = true; it = missing.erase(it); }
            // step 3b: a dump older than Model.FaceObservations was recorded with the point term — the default (false) IS the live run
            // task 3: a dump older than the staged unfloored labels / the SensorModel lacks them (empty / not ok): no default is lived
            else if (n == "q" or n.ends_with(".q") or n.ends_with("lidar_sensor") or n.starts_with("lidar_sensor.")
                     or n.find(".lidar_sensor.") != std::string::npos) it = missing.erase(it);
            else if (n.ends_with("face_observations") or n.ends_with("face_occlusion") or n.ends_with("face_resolved") or n.ends_with("lidar_face_observations") or n.ends_with("size_from_prior") or n.ends_with("room_axis_quarter") or n.ends_with("openings")) it = missing.erase(it);
            else ++it;
        }
        if (no_dt)
            std::fprintf(stderr, "replay: WARNING — the dump predates ET1 (no elapsed time per frame): every predict spans one nominal "
                         "period (predict_period_s), as the recording run did\n");
    }
    print_set("missing (default kept)", missing);
    if (not lidar_sensor_file.empty()) std::fprintf(stderr, "replay: --lidar-sensor-model applied to %ld frames\n", sensor_applied);
    print_set("unknown (skipped)", reader.diag().unknown);
    print_set("BAD (size mismatch, default kept)", reader.diag().bad);
    if (reader.skipped_events() > 0) std::fprintf(stderr, "replay: %d events of unknown type skipped\n", reader.skipped_events());
    if (not ok)
        std::fprintf(stderr, "replay: stream error: %s\n", reader.error().empty() ? "an event before the seed" : reader.error().c_str());
    {
        const auto& s = belief.state();
        const auto& S = belief.covariance();
        const auto sd = [&](int i) { return std::sqrt(std::max(0.0f, S(i, i))); };
        std::fprintf(stderr, "replay: final theta cx %.6f cy %.6f H %.6f w %.6f h %.6f yaw %.6f\n", s.cx, s.cy, s.H, s.w, s.h, s.yaw);
        std::fprintf(stderr, "replay: final std   cx %.6f cy %.6f H %.6f w %.6f h %.6f yaw %.6f\n", sd(0), sd(1), sd(2), sd(3), sd(4), sd(5));
        std::fprintf(stderr, "replay: max std     cx %.6f cy %.6f H %.6f w %.6f h %.6f yaw %.6f (every event after the first update)\n", sd_max[0], sd_max[1],
                     sd_max[2], sd_max[3], sd_max[4], sd_max[5]);
        std::fprintf(stderr, "replay: gn steps %ld\n", gn_total);
        if (complements > 0)
            std::fprintf(stderr, "replay: %ld frames carry the camera mask complement, %ld rebuilt%s\n", complements, complements_rebuilt,
                         complements_rebuilt < complements ? " (the rest replay with the term OFF: a dump older than its recorded inputs, "
                                                             "or a non-pinhole camera)" : "");
        if (probe_frames > 0)
            std::fprintf(stderr, "replay: WARNING — PROBE GUARD: on %ld frames the replay's pinhole copy does NOT reproduce the live "
                         "CameraAPI::project samples bit for bit (libdsr drifted from countable_image_projection.h): the complement "
                         "term replays, but not as it ran live\n", probe_frames);
        if (not belief.params().shape_proportions.empty())
            std::fprintf(stderr, "replay: final proportion %s %.6f std %.6f (prior mean %.6f std %.6f)\n",
                         belief.params().shape_proportions[0].name.c_str(), belief.proportion_value(0), belief.proportion_std(0),
                         0.5 * double(belief.params().shape_proportions[0].lo + belief.params().shape_proportions[0].hi),
                         double(belief.params().shape_proportions[0].hi - belief.params().shape_proportions[0].lo) / std::sqrt(12.0));
    }
    if (f1_restage)
        std::fprintf(stderr, "replay: COUNTERFACTUAL --f1-restage %.4f: %ld frames re-staged with F1's rho (viewpoint separation), %ld of "
                     "them with the LiDAR origin carried from the last beam — not the live run\n", f1_gap, f1.frames, f1.no_beam_origin);
    if (neighbours_without_class > 0)
        std::fprintf(stderr, "replay: %ld recorded neighbours carry no class (a dump older than ForeignBox::cls): their size std "
                     "left as recorded\n", neighbours_without_class);
    if (not probe_truth_file.empty() and ok) energy_probe(belief, probe_frames_v, argv[1], probe_truth_file, probe_out_file);
    if (not latent_truth_file.empty() and ok)
    {   // renumber the views to the kept frames (a view with no kept frame has no latent)
        std::map<int, int> rc_, rl_; for (auto& x : latent_frames_v) { x.vc = rc_.try_emplace(x.vc, int(rc_.size())).first->second; x.vl = rl_.try_emplace(x.vl, int(rl_.size())).first->second; }
        std::string stem = argv[1]; if (const auto sl = stem.find_last_of('/'); sl != std::string::npos) stem = stem.substr(sl + 1);
        if (const auto dot = stem.rfind(".bin"); dot != std::string::npos) stem = stem.substr(0, dot);
        std::ifstream tf(latent_truth_file); std::string line; std::optional<Vec6d> truth;
        while (std::getline(tf, line))
        {
            std::vector<std::string_view> tok;
            for (std::size_t a = 0; a < line.size();) { const std::size_t b = line.find(' ', a), e = b == std::string::npos ? line.size() : b; if (e > a) tok.emplace_back(line.data() + a, e - a); a = e + 1; }
            if (tok.size() != 7 or tok[0] != stem) continue;
            Vec6d v; bool good = true;
            for (int j = 0; j < 6; ++j) { const auto t = tok[std::size_t(j + 1)]; const auto [q, ec] = std::from_chars(t.data(), t.data() + t.size(), v[j]); good = good and ec == std::errc{}; }
            if (good) truth = v;
        }
        if (not truth) std::fprintf(stderr, "replay: --latent-probe: no truth line for %s\n", stem.c_str());
        else
        {
            const auto& es = belief.state(); Vec6d T = *truth; T[5] = double(es.yaw) + std::remainder(T[5] - double(es.yaw), 2 * M_PI);
            std::ofstream o(latent_out_file, std::ios::app); o.imbue(std::locale::classic());
            const Vec6d E6(es.cx, es.cy, es.H, es.w, es.h, double(es.yaw)); latent_probe(belief, latent_frames_v, T, E6, stem, o);
        }
    }
    if (cylb and ok and cyl_birth)
    {
        std::string stem = argv[1]; if (const auto sl = stem.find_last_of('/'); sl != std::string::npos) stem = stem.substr(sl + 1);
        if (const auto dot = stem.rfind(".bin"); dot != std::string::npos) stem = stem.substr(0, dot);
        const auto truth = read_truth_cyl(cyl_truth_file, stem);
        if (not truth) { std::fprintf(stderr, "replay: --cylinder: no truth line for %s\n", stem.c_str()); return 2; }
        std::ofstream detail(joint_out_file, std::ios::app); detail.imbue(std::locale::classic());
        std::ofstream out(cyl_out_file, std::ios::app); out.imbue(std::locale::classic());
        out << std::setprecision(9);
        cylinder_rows(*cylb, joint_frames_v, jlook + 1, *cyl_birth, *truth, stem, detail, out);
    }
    if (not joint_out_file.empty() and ok and joint_birth and not cylb)
    {
        std::string stem = argv[1]; if (const auto sl = stem.find_last_of('/'); sl != std::string::npos) stem = stem.substr(sl + 1);
        if (const auto dot = stem.rfind(".bin"); dot != std::string::npos) stem = stem.substr(0, dot);
        std::fprintf(stderr, "replay: joint solve: %d looks found (believed camera position changes), %zu kept frames\n", jlook + 1, joint_frames_v.size());
        std::ofstream o(joint_out_file, std::ios::app); o.imbue(std::locale::classic());
        std::optional<Constraints> cons;
        if (not constraints_mode.empty())
        {
            if (constraints_mode != "wall" and constraints_mode != "wall+nb") { std::fprintf(stderr, "replay: --constraints wall|wall+nb\n"); return 2; }
            cons.emplace(); cons->wall = true;
            if (constraints_mode == "wall+nb")
            {
                std::ifstream nf(neighbours_file); std::string line; std::string key = stem;
                if (const auto sl = key.find_last_of('/'); sl != std::string::npos) key = key.substr(sl + 1);
                if (const auto dot = key.rfind(".bin"); dot != std::string::npos) key = key.substr(0, dot);
                while (std::getline(nf, line))
                {
                    std::vector<std::string_view> tok;
                    for (std::size_t a = 0; a < line.size();) { const std::size_t b = line.find(' ', a), e = b == std::string::npos ? line.size() : b; if (e > a) tok.emplace_back(line.data() + a, e - a); a = e + 1; }
                    if (tok.size() != 14 or tok[0] != key) continue;
                    NbSpec n; bool good = true;
                    for (int j = 0; j < 12; ++j) { const auto t = tok[std::size_t(j + 2)]; double v = 0; const auto [q, ec] = std::from_chars(t.data(), t.data() + t.size(), v); good = good and ec == std::errc{}; (j < 6 ? n.mean : n.sd)[j % 6] = v; }
                    n.solid = rc::interp::load_neighbour_solid(std::string(tok[1]));
                    if (not good or not n.solid.known) { std::fprintf(stderr, "replay: --neighbours: bad line for %s\n", key.c_str()); return 2; }
                    cons->nbs.push_back(std::move(n));
                }
                if (cons->nbs.empty()) { std::fprintf(stderr, "replay: --neighbours: no line for %s in %s\n", key.c_str(), neighbours_file.c_str()); return 2; }
                std::fprintf(stderr, "replay: constraints: %zu neighbour(s) for %s\n", cons->nbs.size(), key.c_str());
            }
        }
        const Constraints* cp = cons ? &*cons : nullptr;
        if (not fd_out_file.empty())
        {
            const auto truth = read_truth(fd_truth_file, stem);
            if (not truth) { std::fprintf(stderr, "replay: --front-diag: no truth line for %s\n", stem.c_str()); return 2; }
            front_diag(belief, joint_frames_v, *joint_birth, *truth, stem, fd_out_file);
        }
        else if (not std::getenv("JOINT_ONLY_FRONT")) joint_solve(belief, joint_frames_v, jlook + 1, *joint_birth, stem, "all", o, cp);
        if (joint_ngood > 0 and joint_ngood < jlook + 1 and not std::getenv("JOINT_ONLY_FRONT")) joint_solve(belief, joint_frames_v, joint_ngood, *joint_birth, stem, "good", o, cp);
        if (fd_out_file.empty()) joint_solve(belief, joint_frames_v, 1, *joint_birth, stem, "front", o, cp);   // amendment: look 0 (frontal, ~2.4 m) alone, report-only
    }
    const bool defaults = not missing.empty() or not reader.diag().bad.empty();
    if (defaults and not allow_defaults)
        std::fprintf(stderr, "replay: FAIL — fields ran at their defaults (missing/bad above); pass --allow-defaults if intended\n");
    std::fprintf(stderr, "replay: %ld updates; against the %ld live results: max dth_live %.3g, max dP_live %.3g%s\n", upd + 1,
                 compared, worst_th, worst_P, compared > 0 and worst_th == 0.0 and worst_P == 0.0 ? " (bit-identical)" : "");
    return (not ok or (defaults and not allow_defaults)) ? 1 : 0;
}
