// engine_golden_test — the persistent update's trajectory before and after the shared-engine extraction (Task 3 of the
// shared-engine plan, spec docs/superpowers/specs/2026-11-23-shared-engine-design.md). Recorded with the code as it stood
// BEFORE the extraction (HEAD b36db5d9); the default mode re-runs the same sequence and compares.
//
// The sequence drives one persistent CountableBelief (the golden nightstand, persistent_belief_test's fixture) through:
//   - a birth with set_birth_position_cov;
//   - 8 parked updates with camera + LiDAR, 5 camera-only (after an inflate_for_age), 5 LiDAR-only, one predict-only frame;
//   - 11 updates while the robot moves round the box (ρ < 1, fresh ego-motion variances, a chain with a ψ part), mixing
//     both channels, camera-only and LiDAR-only;
//   - one mode rotation (w ↔ h);
//   - 10 parked updates at the last standpoint on the box moved 6 cm along x (the GN has somewhere to go), GnTrace = 2 on
//     the first of them and GnTrace = 1 on the rest.
// After each step it records θ, the whole diagonal of P (θ and the 40 latents, the shape latents s_cam / s_L and the wall latent included), the
// GN step count, the returned energy and the GnTrace rows. Compare: every double within 1e-9 relative, every count equal.
// Re-recorded for shared-engine Task 5 (the shape latent): the fixture now carries the nightstand manifest's layer spread Δ,
// so s_cam / s_L have non-zero variance.
// Re-recorded for plan rev 2 F1.2 (the volatility): the fixture infers Q, which the engine now learns from the EM statistic of
// every measured update (it was the raw camera step, in CountableBelief), so P's θ diagonal and the steps move from the second
// update on.
// Re-recorded for plan rev 2 F1.5: the camera channel no longer enters the wall's depth_unobs boost (the fixture stages a wall).
// Re-recorded for plan rev 2 F1.4: the wall latent (one more latent: P is 46×46) and the wall priors entered once at the first
// association, not per update (flush/parallel once as before, the no-cross hinge every update → a probit once).
// Re-recorded again for F1.4 after the ruling of 11-24 (option 1): no no-cross term on the persistent path (the stand-off prior
// carries it; this fixture declares none, so it gets the old flush form once and no no-cross).
// Re-recorded for F1 round 5 (owner ruling 11-24): no constant process noise on the persistent path (Q from the volatility
// estimate only, whose prior mean is 0), so no predict adds variance.
// Re-recorded for F1 round 6 (owner ruling 11-25): Q from the nightstand class permanence prior (fixture params), inferred
// around q0 by the spike-and-slab statistic.
// Re-recorded for F1 round 6.1b: the spike-and-slab statistic is JOINT over θ and counts the latents' predicted covariance in what
// the data's gradient may legitimately be.
// Re-recorded for F1 round 7 A2: the move evidence in information form on the joint x (no singular S_s solve), which changes
// P(moved), hence Q, in the 6 cm moved-box phase.
// Re-recorded for F1 round 7 A1: the move evidence reads the data linearised at the stayed posterior mode (written about x̄), so
// P(moved), hence Q, moves again in the moved-box phase.
// Re-recorded for CB1 fix round 1 (owner rulings I2/I3, 11-27): the persistent update ADOPTS the MAP yaw mode
// (resolve_front_geometric at the end of update_persistent_cycle), and its wall prior now decides only between the held mode and
// its half-turn. After the sequence's deliberate quarter-turn relabel (record 32, apply_mode_rotation_for_test(1), yaw 1.5706)
// the held front is side-on, 0.0002 rad INTO the staged wall (front·n = −2e−4), so the prior's half-turn is the MAP and the next
// update turns it to yaw −1.5706: still side-on (the prior never touches the quarter turns), same w/h labels as BASE. Records
// 0–32 are BASE's; 33–42 differ from BASE only by that half-turn of a side-on box (a near-tie, owner ruling I1: kept).
// Re-recorded for CW1 (11-27): the persistent containment (no footprint corner past a room wall, in the GN energy on every
// measured update, not in P; countable_containment.h). The fixture's truth nightstand is flush ON the staged wall (gap 0), so its
// back corners sit at the term's boundary from record 0 and the trajectory moves from there; no other change enters.
// Re-recorded for CW1 fix round 1: the containment is a prior on θ only (selector 0) with each wall's error profiled out
// (σ_s² + v_j, the staged wall latent's carried δ̄ / v), and it enters the move statistic's factor; records move from 0 again.
// Re-recorded for CW1 fix round 2: the support acts on θ decoupled from δ (κ = Σ_θδ/Σ_δδ), the vertex gradient carries ∂λ, and
// the attachment entry commits only on a converged update; records move from 0.
// Re-recorded for WD1 (11-28): the wall latent is 2-D (δ, φ: one more latent, P is 47×47), its prior derived from the two
// corners of the staged edge (each the 0.02 m stand-in, kRoomCornerSigmaStandInM): δ's σ at the edge's midpoint 0.0141, φ's
// √2·0.02/L; the wall priors and the containment predict through (δ, φ). Records move from 0.
// Re-recorded for WD3 (owner 2026-12-04, "Remove it": the wall-parallel yaw term retired; yaw relative to the room is the class
// room-axis prior, which this fixture stages at 3°). The --base reference is re-recorded too: bafca781's engine with the 12-03 ruling,
// the four-face prior AND the parallel term switched off (its guards skip it at wall_parallel_precision 0), so --base still pins only
// "σ_φ = 0 ⇔ the W = 1 latent". The --pre-ruling mode (back-on unchanged by the 12-03 ruling, vs 2fc860c1) is retired with the term
// it pinned (its golden removed).
// Re-recorded for WD1 fix round 3 (the four-face wall mode prior): records 0–32 unchanged bit for bit; from 33 the side-on label the
// sequence relabels to at record 32 is turned back to back-on by the wall prior (yaw 0.0004 instead of −1.5704).
// Re-recorded for WD1 fix round 2 (owner ruling 12-03, "any face parallel": the parallel residual is (u_x·n)(u_x·t) = ½ sin 2α):
// every record moves at the finite-difference level only (--pre-ruling: |Δθ| ≤ 8.3e-7, P_θθ ≤ 6.7e-5 relative).
// WD1 acceptance (3), CONTINUITY: --base runs the same sequence with the fixture's wall stating sigma_off_m = sigma_m (BASE's δ
// prior) and sigma_dir_rad = 0 (no direction latent, φ ≡ 0) and compares θ, P's first 46 diagonal entries (the W = 1 layout: φ is
// the 47th), the steps and the GnTrace rows against golden/engine_golden_base_w1_ruling.bin within 1e-9 relative.
// WHAT IT PINS (re-recorded for WD1 fix round 2, the owner ruling of 12-03 "any face parallel"): that reference was recorded by the
// engine of bafca781 (BASE: the W = 1, offset-only wall latent) with ONLY the ruling's parallel residual applied
// (CountableBelief::wall_par = (u_x·n)(u_x·t)), built from `git archive bafca781` in scratch. So it pins "the σ_φ = 0 limit of this
// 2-D engine is the 1-D engine with the same parallel term", independently of this engine's code; the ruling itself is pinned by
// --pre-ruling below and by the synthetic side-on tests. (Before fix round 2 the reference was BASE's own golden, recorded at
// bafca781 and never re-recorded: 6.5e-12.) Re-recorded for WD1 fix round 3: bafca781's engine with the ruling's wall_par AND the
// four-face wall mode prior (door_clearance_logprior over four faces, size_label_logprior, the birth adoption) patched in the same
// way, so it still pins only "the 2-D latent at σ_φ = 0 is the 1-D latent".
// WD1 fix round 3: --pre-ruling covers records 0–32 only — the back-on nightstand up to and including the sequence's deliberate
// quarter relabel (record 32, apply_mode_rotation_for_test(1)). From record 33 the four-face wall prior turns that side-on label back
// to back-on (yaw 0.0004), which is the round-3 ruling's intended behaviour; records 0–32 are bit-identical to round 2.
// WD1 fix round 2 (iii), BACK-ON / SIDE-ON UNCHANGED: --pre-ruling compares θ and P's θθ diagonal of every record against
// golden/engine_golden_pre_ruling_2fc860c1.bin (this sequence recorded at 2fc860c1, the code just before the ruling): the residual
// changes from sin α to ½ sin 2α, which differ by O(α³) at the back-on fit (α ~ 1e-4 rad here), so the trajectory may move only by
// the parallel term's finite-difference resolution in float: its Jacobian is a central difference at fd_eps = 1e-3 of a float of
// magnitude ≲ 1 (≈ 6e-8 / 1e-3 ≈ 6e-5 relative on λ_par·J_pJ_pᵀ), hence P_θθ within 1e-4 relative and θ within 1e-6 (the float
// state's resolution at the 1 m scale times a few GN steps), and the step counts equal. Measured: |Δθ| ≤ 8.3e-7, P_θθ ≤ 6.7e-5.
// Front-on is back-on turned by π, under which both residuals' energies are invariant.
// Re-recorded for ET1 (12-05, elapsed time): the volatility's running mean is over TIME — an interval of k predict periods forgets
// by λ^k and enters with weight k (it was λ and 1 per update, k floored at 1). The only k ≠ 1 interval of the sequence is the
// update after inflate_for_age(2.0, 0.5) (record 9: 4 aged periods + the update's own), so records 0–9 are BASE's bit for bit and
// from record 10 Q, hence P and the steps, move (worst 5.6e-2 relative). Verified: with the weighting switched back (ET1's dt
// plumbing and Poisson jump probability kept) the sequence matched the old golden at 0.0.
// ET1 fix round 1 (review M1): the W = 1 continuity reference re-recorded from the same scratch engine as before (bafca781 + the
// 12-03 ruling + the four-face prior, parallel term off; it reproduced the previous reference at 0.0) with ET1's volatility memory
// (λ^k, weight k, the interval unfloored) and Poisson jump probability patched in — so --base still pins only "σ_φ = 0 ⇔ the
// W = 1 latent", now under ET1's memory, with no test hook in the production structs.
// Re-recorded for the beam front-share fix (c7166441, from feat/mc1-mode-compare 56fda939; FX2 "Beam fix"): the edge information's
// front share o takes π on the panel rule B was integrated with, so o ≤ 1. The fixture's Helios sweep carries far-tail rays where the
// old o exceeded 1, so the beam INFORMATION (not the energy or the gradient) changes from record 0: |Δθ| ≤ 7.8e-7 m/rad, P's
// diagonal ≤ 1.5e-4 relative, the same GN step counts on every record. The W = 1 reference was re-recorded from the same scratch
// engine as ET1 round 1 (bafca781 + the 12-03 ruling + the four-face prior + ET1's memory; it reproduced the previous reference at
// 0.0) with the same beam_ray.h change patched in; --base passes at 2.6e-13. lidar_golden_test is bit-identical (unchanged).
//
// Run: ./engine_golden_test            (compare against golden/engine_golden.bin)
// Re-recorded for WF1 (owner 12-06): the wall prior is the wall-attachment factor (common/ai_belief/wall_attachment.h) instead of
// the flush weight two_sided·exp(−gap²/…) + (1 − two_sided)·π times the stand-off Gaussian; the fixture stages no room outline, so
// the factor is in its flagged attached-only limit (r = 1, the stand-off Gaussian at full weight) where BASE's weight was < 1 on
// two-sided frames; its Jacobian is the back centre's exact one (BASE: a slope-clamped central difference); the back face is the
// state's +Y face (here the face BASE's interior rule chose too); a capped update reports P̄ + ΔΔᵀ. (The footprint's depth hand-over
// keeps BASE's weight.) Records move from 0 (worst relative 0.79, on the wall-coupled entries). The --base reference is re-recorded as
// before: the W = 1 engine tree (bafca781 + the ruling + ET1 + the beam fix, scratch) with WF1's belief and engine changes patched in;
// --base passes at 1.9e-13.
// Re-recorded for WF1 round 1 (review I1 and minor): no outline is staged, so the factor now states the SQUARE ROOM ON THE STAGED
// WALL (L = 4 m: A = 16 m², P = 16 m) instead of the unbounded r = 1; its information is the EM majoriser's curvature (PSD part)
// with the exact support curvature; a capped update's yaw move is taken modulo the four-face period. Records move from 0 (worst
// relative 0.77 against round 0's); the --base reference re-built the same way (W = 1 tree + WF1 r1), --base passes at 3.1e-13.
// Re-recorded for WF1 round 2 (rulings c, I-A, I-B, I-D, I-E): the fixture stages NO outline, so the attachment factor now sends no
// message (round 1's square-room stand-in removed) and the mode prior has no wall; a capped update keeps b̄ and takes its kept move
// modulo the box's symmetry group; the LiDAR beam's hit density is the down-crossing one. Records move from 0 (worst relative 1.19
// against round 1's); --base: the W = 1 tree with WF1 r2 patched in, passes at 2.2e-13.
// Re-recorded for the Marquardt damping (8b36768a, TB1 round 2b, coordinator ruling 12-08): joint_step_damped scales λ by the diagonal of
// the FULL Gauss-Newton Hessian, data + prior (W_ii + 1/P̄_ii), not by W_ii alone. Record 0 takes LM steps (4 steps), so every record
// moves through the chain: max |Δ| free energy 1.1e-7, θ 1.5e-6, P diagonal 5.5e-8, GnTrace rows 5.9e-3, FD rows 2.1e2 (worst
// relative 2.5e-2), the same GN step count on every record. ISOLATION (scratch, not kept): the new damping applied ONLY on the
// updates that take no LM step (golden step count ≤ 1) and the old one elsewhere reproduced this golden at 0.0, and --base at its
// usual 2.2e-13 — nothing outside the damped path moved.
//      ./engine_golden_test --record   (rewrite the golden file; only for a change that is MEANT to move the trajectory)
//      ./engine_golden_test --base     (WD1 continuity: σ_φ = 0 against the W = 1 engine with the ruling's parallel term)
// Re-recorded 2026-12-28 for the double-precision information sums (owner-approved; persistent_engine.h): max change free energy 4e-7, theta 3e-6,
// P diagonal 3e-7. Recorded by a build with ONLY that change, so the own height of hanging objects and the given shape are held to it too.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <Eigen/Dense>
#include "countable_belief.h"
#include "test_scene.h"
#include "beam_fixture.h"

using namespace rc;
namespace ts = rc::test;

static constexpr float ty = -0.255f, tH = 0.62f, tw = 0.51f;
static float tx = 0.30f;                   // the box centre x; the last stretch moves the box
static constexpr int kDiagRecorded = 47;   // N + K: θ, e, b_cam, b_L, u_cam, u_L, s_cam, s_L, δ_wall (F1.4), φ_wall (WD1)
static constexpr int kDiagBase = 46;       // the W = 1 engine's N + K: no φ_wall
static bool g_base_wall = false;           // --base: the fixture's wall states BASE's prior (σ_off = σ_m, σ_dir = 0)

static CountableBeliefParams params()
{
    CountableBeliefParams p;
    p.prior_footprint_m = 0.51f; p.prior_footprint_std = 0.06f; p.prior_height_m = 0.62f; p.prior_height_std = 0.10f;
    p.plaus_height_min = 0.40f; p.plaus_height_soft = 0.08f;
    p.wall_flush_prior = 0.90f;
    p.room_axis_std    = 3.0f * 0.017453293f;
    p.volatility_infer = true;
    // F1 round 6: the nightstand class's permanence prior (the volatility's hyperprior), as the agent stages it.
    p.move_rate_per_day = 0.011f; p.move_scale_m = 0.3f; p.move_scale_rad = 0.5f;
    p.persistent       = true;
    p.beam             = ts::test_beam_config();
    p.layer_spread_m   = {0.025f, 0.025f, 0.0f, 0.04f, 0.05f, 0.0f};   // nightstand.concept.toml [shape].layer_spread_m (Task 5)
    return p;
}

// A deterministic noise source (no library distribution: the sequence must not depend on the standard library).
struct Lcg
{
    std::uint64_t s = 0x9E3779B97F4A7C15ull;
    float uniform(float a)   // in [−a, a]
    {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        const double u = double(s >> 11) * (1.0 / 9007199254740992.0);
        return float((2.0 * u - 1.0) * a);
    }
};

static ts::SceneBox truth_box() { return {Eigen::Vector2f(tx, ty), 0.0f, tw, tw, tH}; }
static const ts::SceneWall kWall{Eigen::Vector2f(-4.0f, 0.0f), Eigen::Vector2f(4.0f, 0.0f), 2.5f};

static Eigen::Matrix3d full_sigma_pose()
{
    Eigen::Matrix3d S;
    S << 9.0e-4, 2.0e-4, 1.0e-4,
         2.0e-4, 1.2e-3, -5.0e-5,
         1.0e-4, -5.0e-5, 4.0e-4;
    return S;
}

// What one step of the sequence stages: where the robot stands, which channels measure, the latents' ρ and fresh shares.
struct Step
{
    Eigen::Vector2f robot;
    bool camera = true, lidar = true;
    float rho_cam = 1.0f, rho_L = 1.0f, rho_chain = 1.0f;
    float fresh = 0.0f;                       // fresh (ego-motion) variance on every DOF of both channels
    Eigen::Vector2f chain_dr = Eigen::Vector2f::Zero();
    bool moving_pose = false;                 // the full Σ_pose (ψ part, cross terms) instead of 1 cm on (x, y)
};

// Camera points on the faces visible from the robot (front always; the left or right side when the robot stands beyond
// it), with ±4 mm deterministic noise, R = σ_base²; the room wall staged (flush anchor) and the room axis.
static void add_camera(CountableFrame& f, const Eigen::Vector2f& robot, Lcg& rng)
{
    const float x0 = tx - 0.5f * tw, x1 = tx + 0.5f * tw, y0 = ty - 0.5f * tw;
    for (int i = 0; i < 12; ++i) for (int j = 0; j < 10; ++j)
        f.points.emplace_back(x0 + tw * (i + 0.5f) / 12.0f + rng.uniform(0.004f), y0 + rng.uniform(0.004f),
                              tH * (j + 0.5f) / 10.0f + rng.uniform(0.004f));
    if (robot.x() < x0 or robot.x() > x1)
    {
        const float xs = robot.x() < x0 ? x0 : x1;
        for (int i = 0; i < 8; ++i) for (int j = 0; j < 10; ++j)
            f.points.emplace_back(xs + rng.uniform(0.004f), y0 + tw * (i + 0.5f) / 8.0f + rng.uniform(0.004f),
                                  tH * (j + 0.5f) / 10.0f + rng.uniform(0.004f));
    }
    f.R.assign(f.points.size(), params().sigma_base_m * params().sigma_base_m);
    f.z_top_obs = tH;
}

static CountableFrame make_frame(const Step& st, Lcg& rng)
{
    const CountableBeliefParams p = params();
    CountableFrame f;
    if (st.camera) add_camera(f, st.robot, rng);
    else f.z_top_obs = -1.0f;
    if (st.lidar)
    {
        const std::vector<ts::SceneBox> obj{truth_box()};
        const std::vector<ts::SceneWall> walls{kWall};
        f.beam = ts::helios_beam(Eigen::Vector3f(st.robot.x(), st.robot.y(), 1.1075f), obj, walls, truth_box(), 0.10f,
                                 ts::hand_labels(obj), 1.0, p.model_sigma_m);
        f.lidar_only = not st.camera;
    }
    f.wall.ok = true; f.wall.p = Eigen::Vector2f(0, 0); f.wall.n = Eigen::Vector2f(0, -1);
    f.wall.sigma_m = 0.02f; f.wall.length_m = 4.0f;   // the fixture's explicit wall σ (the stand-in's value, stated here)
    if (g_base_wall) { f.wall.sigma_off_m = f.wall.sigma_m; f.wall.sigma_dir_rad = 0.0f; }
    f.room_axis_ok = true; f.room_axis = 0.0f;
    const float pp = p.common_mode_pos_std * p.common_mode_pos_std, ss = p.common_mode_size_std * p.common_mode_size_std,
                yy = p.common_mode_yaw_std * p.common_mode_yaw_std;
    f.sig2_cam = {pp, pp, ss, ss, ss, yy};
    f.sig2_L   = {0.5f * pp, 0.5f * pp, ss, ss, ss, 0.5f * yy};
    f.rho_cam.fill(st.rho_cam); f.rho_L.fill(st.rho_L); f.rho_chain = st.rho_chain;
    f.fresh_cam.fill(st.fresh); f.fresh_L.fill(0.5f * st.fresh);
    f.sigma_pose = st.moving_pose ? full_sigma_pose() : Eigen::Matrix3d(Eigen::Vector3d(1e-4, 1e-4, 0.0).asDiagonal());
    f.chain_dr = st.chain_dr;
    f.robot_xy = st.robot;
    return f;
}

// One record: what the step left in the belief.
struct Record
{
    std::int32_t tag = 0;                     // 0 update, 1 mode rotation, 2 predict / inflate
    std::int32_t steps = 0, n_trace = 0, n_fd = 0;
    double fe = 0.0;
    std::vector<double> theta, pdiag, trace, fd;
};

static Record snapshot(const CountableBelief& b, int tag, double fe)
{
    Record r;
    r.tag = tag;
    r.steps = b.last_gn_iters();
    r.fe = fe;
    for (int i = 0; i < 6; ++i) r.theta.push_back(double(b.state().vec()(i)));
    const auto& P = b.joint_covariance();
    for (int i = 0; i < P.rows(); ++i) r.pdiag.push_back(P(i, i));
    r.n_trace = std::int32_t(b.dbg_gn_steps().size());
    for (const auto& s : b.dbg_gn_steps())
        for (const double v : {double(s.step), s.lambda, s.rho, s.pred, s.J_before, s.J_after, double(s.accepted)})
            r.trace.push_back(v);
    r.n_fd = std::int32_t(b.dbg_gn_fd().size());
    for (const auto& d : b.dbg_gn_fd())
        for (const double v : {double(d.at), double(d.channel), double(d.k), d.grad_an, d.grad_marg, d.grad_fd3, d.grad_fd4,
                               d.curv_an, d.curv_fd})
            r.fd.push_back(v);
    return r;
}

static std::vector<Record> run_sequence()
{
    std::vector<Record> out;
    Lcg rng;
    CountableBelief b(CountableBeliefState{tx + 0.05f, ty - 0.04f, tH + 0.03f, tw + 0.02f, tw - 0.01f, 0.03f}, params());
    b.set_room_interior(Eigen::Vector2f(0.0f, -3.0f));
    Eigen::Matrix2f excess;
    excess << 4.0e-3f, 1.5e-3f,
              1.5e-3f, 2.5e-3f;
    b.set_birth_position_cov(excess);                                   // fix B (rev 3.3.14)

    const Eigen::Vector2f park(tx, ty - 0.5f * tw - 1.5f);
    const auto update = [&](const Step& st)
    {
        const CountableFrame f = make_frame(st, rng);
        const float fe = b.update(f);
        out.push_back(snapshot(b, 0, double(fe)));
    };
    // Parked, both channels.
    for (int k = 0; k < 8; ++k) update(Step{park});
    // Parked, camera only, after an aged gap.
    b.inflate_for_age(2.0f, 0.5f);
    out.push_back(snapshot(b, 2, 0.0));
    for (int k = 0; k < 5; ++k) { Step s{park}; s.lidar = false; update(s); }
    // Parked, LiDAR only.
    for (int k = 0; k < 5; ++k) { Step s{park}; s.camera = false; update(s); }
    // A predict-only frame (no points, not LiDAR-only) and a bare predict.
    { Step s{park}; s.camera = false; s.lidar = false; update(s); }
    b.predict();
    out.push_back(snapshot(b, 2, 0.0));
    // Moving round the box: new views (ρ < 1), ego-motion fresh shares, a chain with a ψ part.
    Eigen::Vector2f robot = park;
    for (int k = 0; k < 11; ++k)
    {
        const Eigen::Vector2f next(tx - 0.9f + 0.15f * float(k), ty - 0.5f * tw - 1.5f + 0.03f * float(k % 4));
        Step s{next};
        s.camera = (k % 3) != 2;
        s.lidar  = (k % 3) != 1;
        s.rho_cam = 0.7f; s.rho_L = 0.8f; s.rho_chain = 0.95f;
        s.fresh = 4.0e-5f;
        s.chain_dr = next - robot;
        s.moving_pose = true;
        update(s);
        robot = next;
    }
    // The mode rotation (w ↔ h), the countable box's symmetry.
    b.apply_mode_rotation_for_test(1);
    out.push_back(snapshot(b, 1, 0.0));
    tx += 0.06f;
    // Parked at the last standpoint, the box moved 6 cm along x; GnTrace = 2 on the first update, 1 (the FD check on unconverged updates) on the rest.
    for (int k = 0; k < 10; ++k)
    {
        CountableBeliefParams p = b.params();
        p.gn_trace = (k == 0) ? 2 : 1;
        b.set_params(p);
        Step s{robot};
        s.moving_pose = true;
        update(s);
    }
    return out;
}

static void write_records(const std::string& path, const std::vector<Record>& rs)
{
    std::ofstream f(path, std::ios::binary);
    const std::int32_t n = std::int32_t(rs.size());
    f.write(reinterpret_cast<const char*>(&n), sizeof n);
    for (const auto& r : rs)
    {
        const std::int32_t hdr[6] = {r.tag, r.steps, r.n_trace, r.n_fd, std::int32_t(r.theta.size()), std::int32_t(r.pdiag.size())};
        f.write(reinterpret_cast<const char*>(hdr), sizeof hdr);
        f.write(reinterpret_cast<const char*>(&r.fe), sizeof r.fe);
        for (const auto* v : {&r.theta, &r.pdiag, &r.trace, &r.fd})
            f.write(reinterpret_cast<const char*>(v->data()), std::streamsize(v->size() * sizeof(double)));
    }
}

static bool read_records(const std::string& path, std::vector<Record>& rs)
{
    std::ifstream f(path, std::ios::binary);
    if (not f) return false;
    std::int32_t n = 0;
    f.read(reinterpret_cast<char*>(&n), sizeof n);
    for (int i = 0; i < n and f; ++i)
    {
        Record r;
        std::int32_t hdr[6];
        f.read(reinterpret_cast<char*>(hdr), sizeof hdr);
        r.tag = hdr[0]; r.steps = hdr[1]; r.n_trace = hdr[2]; r.n_fd = hdr[3];
        f.read(reinterpret_cast<char*>(&r.fe), sizeof r.fe);
        r.theta.resize(hdr[4]); r.pdiag.resize(hdr[5]); r.trace.resize(std::size_t(r.n_trace) * 7); r.fd.resize(std::size_t(r.n_fd) * 9);
        for (auto* v : {&r.theta, &r.pdiag, &r.trace, &r.fd})
            f.read(reinterpret_cast<char*>(v->data()), std::streamsize(v->size() * sizeof(double)));
        rs.push_back(std::move(r));
    }
    return bool(f) and int(rs.size()) == n;
}

// Relative equality at 1e-9 (both NaN counts as equal: GnTrace's ρ is NaN on the undamped proposal).
static bool close(double a, double b, double& worst)
{
    if (std::isnan(a) or std::isnan(b)) return std::isnan(a) and std::isnan(b);
    if (a == b) return true;
    const double rel = std::abs(a - b) / std::max(std::abs(a), std::abs(b));
    worst = std::max(worst, rel);
    return rel <= 1e-9;
}

int main(int argc, char** argv)
{
    const bool record = argc > 1 and std::strcmp(argv[1], "--record") == 0;
    g_base_wall = argc > 1 and std::strcmp(argv[1], "--base") == 0;
    const char* golden = g_base_wall ? BASE_GOLDEN_FILE : GOLDEN_FILE;
    const int n_diag = g_base_wall ? kDiagBase : kDiagRecorded;
    const std::vector<Record> got = run_sequence();
    int updates = 0;
    for (const auto& r : got) updates += r.tag == 0;
    if (record)
    {
        write_records(GOLDEN_FILE, got);
        std::printf("engine_golden_test: recorded %zu records (%d updates) to %s\n", got.size(), updates, GOLDEN_FILE);
        return 0;
    }
    std::vector<Record> want;
    if (not read_records(golden, want))
    {
        std::printf("FAIL: cannot read %s\n", golden);
        return 1;
    }
    int bad = 0;
    double worst = 0.0;
    if (want.size() != got.size()) { std::printf("FAIL: %zu records, golden %zu\n", got.size(), want.size()); return 1; }
    for (std::size_t i = 0; i < got.size(); ++i)
    {
        const Record& g = got[i];
        const Record& w = want[i];
        bool ok = g.tag == w.tag and g.steps == w.steps and g.n_trace == w.n_trace and g.n_fd == w.n_fd
                  and g.theta.size() == w.theta.size() and int(g.pdiag.size()) == kDiagRecorded
                  and int(w.pdiag.size()) == n_diag;
        if (not ok)
        {
            std::printf("FAIL record %zu: tag %d/%d steps %d/%d trace %d/%d fd %d/%d diag %zu/%zu\n", i, g.tag, w.tag, g.steps,
                        w.steps, g.n_trace, w.n_trace, g.n_fd, w.n_fd, g.pdiag.size(), w.pdiag.size());
            ++bad;
            continue;
        }
        ok = close(g.fe, w.fe, worst);
        for (std::size_t k = 0; k < g.theta.size(); ++k) ok = close(g.theta[k], w.theta[k], worst) and ok;
        for (int k = 0; k < n_diag; ++k) ok = close(g.pdiag[k], w.pdiag[k], worst) and ok;
        if (g_base_wall) ok = g.pdiag[kDiagBase] == 0.0 and ok;   // φ stays exactly 0 with zero variance
        for (std::size_t k = 0; k < g.trace.size(); ++k) ok = close(g.trace[k], w.trace[k], worst) and ok;
        for (std::size_t k = 0; k < g.fd.size(); ++k) ok = close(g.fd[k], w.fd[k], worst) and ok;
        if (not ok)
        {
            std::printf("FAIL record %zu (tag %d): values differ beyond 1e-9 relative\n", i, g.tag);
            ++bad;
        }
    }
    {   // per-field max |Δ| and the first record that moves (records chain: every later one starts from a moved state)
        double dfe = 0, dth = 0, dp = 0, dtr = 0, dfd = 0;
        int first = -1;
        for (std::size_t i = 0; i < got.size(); ++i)
        {
            const Record& g = got[i];
            const Record& w = want[i];
            if (g.theta.size() != w.theta.size() or g.trace.size() != w.trace.size() or g.fd.size() != w.fd.size()) { if (first < 0) first = int(i); continue; }
            const auto upd = [](double& m, double a, double b) { if (not (std::isnan(a) and std::isnan(b))) m = std::max(m, std::abs(a - b)); };
            const double m0 = dfe + dth + dp + dtr + dfd;
            upd(dfe, g.fe, w.fe);
            for (std::size_t k = 0; k < g.theta.size(); ++k) upd(dth, g.theta[k], w.theta[k]);
            for (int k = 0; k < n_diag; ++k) upd(dp, g.pdiag[k], w.pdiag[k]);
            for (std::size_t k = 0; k < g.trace.size(); ++k) upd(dtr, g.trace[k], w.trace[k]);
            for (std::size_t k = 0; k < g.fd.size(); ++k) upd(dfd, g.fd[k], w.fd[k]);
            if (first < 0 and (dfe + dth + dp + dtr + dfd > m0 or g.steps != w.steps)) first = int(i);
        }
        std::printf("  max |delta|: free energy %.3e, theta %.3e, P diagonal %.3e, GnTrace rows %.3e, FD rows %.3e; first moved record %d\n",
                    dfe, dth, dp, dtr, dfd, first);
        for (std::size_t i = 0; i < got.size(); ++i)
            if (got[i].steps != want[i].steps) std::printf("  record %2zu tag %d steps %d (golden %d)\n", i, got[i].tag, got[i].steps, want[i].steps);
    }
    int traced = 0;
    for (const auto& r : got) traced += r.n_trace > 0;
    std::printf("engine_golden_test%s: %zu records (%d updates, %d with GnTrace rows), worst relative deviation %.3e, %d failing\n",
                g_base_wall ? " --base (sigma_phi = 0 vs the W = 1 engine + the ruling)" : "", got.size(), updates, traced, worst, bad);
    return bad == 0 ? 0 : 1;
}
