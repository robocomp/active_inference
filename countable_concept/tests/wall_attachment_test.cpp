// wall_attachment_test — WF1 (owner 12-06): the staged-wall flush prior as a likelihood, one back face, an honest capped update and
// merge by explanation. Every truth here is GEOMETRY set by the test (where the box stands, the room's outline, the camera), never a
// prior's mean: the model's priors are those of the class, the truth is a placement the test chooses.
//
//  (a) a chair 0.85 m from a 0.6 m wall STUB, past its end, NOT against it (task-RC1-report B.2, P03's edge 11), a front-and-side
//      view from 2.8 m, the robot pose's live uncertainty (σ 0.112 / 0.081 m, 0.037 rad, the pose-chain latent's prior): the stub
//      is the staged wall. Must not be dragged: position NEES vs truth ≤ χ²₂ 99 % (9.21) and the attachment responsibility ≈ 0.
//      BASE (the gap-free (1 − two_sided)·π pull on the infinite line): 0.6–0.7 m toward the stub at σ 7 cm (live replay, RC1).
//  (b) a chair truly against a long wall (back 2 cm off it), its depth 2σ longer than the class mean, a FRONT-only view: the
//      attachment is still found (r ≥ 0.5) and the back face stands within one stand-off σ of the truth's.
//  (c) an L-shaped room (P04's bedroom outline, RC1 A.4) and a bed flush on its north wall seen partially from the doorway:
//      every edge's normal points into the room (the vertex-mean rule BASE used does not, on the notch edge, printed); the birth's
//      wall hypotheses put the back on the north wall (BASE's argmin picks the door wall, printed), the seed's 99 % ellipse holds the
//      truth and its footprint does not hold the camera; the belief's back face is the one the birth attached, for a body born on
//      either wall (A-T2: the vertex mean on the other side of the box).
//  (d) capped first updates (gn_iters_max 2), 40 seeds drawn from the class position prior (σ 0.3 m) about the truth: the reported
//      covariance covers the error — mean position NEES within the 99 % bound of a χ²₂ mean, at most 1 % + 1 trials past the per-trial
//      99 % bound. The same x̂ under P̄ (BASE's report) is printed beside it.
//  (a′) the segment's own say: one state with its back ON the stub's line, inside the segment and 0.3 m past its end.
//  (e) two overlapping instances: A displaced 1 m with σ 7 cm and 40 matched frames, B on the data with σ 0.3 m and 2: the merge key
//      keeps B on a detection rendered from the truth (its visible-surface centroid); with no detection it falls back to A (BASE).
// Run: LANG=es_ES.UTF-8 ./wall_attachment_test
#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include <genericworker.h>   // the test stub: the real ConfigLoader (manifest_stub/)
#include "countable_belief.h"
#include "countable_birth_seed.h"
#include "countable_config.h"
#include "countable_containment.h"
#include "countable_merge_explain.h"
#include "countable_room_walls.h"
#include "instance_tracker/instance_tracker.h"

using namespace rc;
static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

namespace
{
constexpr double kChi2_2_99 = 9.21;
// a chair (the chair manifest's box: 0.49 × 0.47 × 0.96, stand-off 0.05 ± 0.05, p_against_wall 0.5)
constexpr float kW = 0.49f, kD = 0.47f, kH = 0.96f;

// The P03-like room: a 4.23 × 5 room with a 0.373 × 0.6 m notch in its west wall (the stub x = −3.857, y ∈ [−4.02, −3.42]).
const std::vector<Eigen::Vector2f> kNotchRoom{{-4.23f, -5.0f}, {0.0f, -5.0f}, {0.0f, 0.0f}, {-4.23f, 0.0f},
                                             {-4.23f, -3.42f}, {-3.857f, -3.42f}, {-3.857f, -4.02f}, {-4.23f, -4.02f}};
// P04's bedroom outline (task-RC1-report A.4): an 8-vertex L.
const std::vector<Eigen::Vector2f> kLRoom{{-1.15f, 0.04f}, {3.03f, -0.01f}, {3.08f, 4.12f}, {-3.49f, 4.20f},
                                          {-3.57f, -2.06f}, {-1.61f, -2.09f}, {-1.60f, -1.14f}, {-1.16f, -1.14f}};

CountableBeliefParams chair_params()
{
    CountableBeliefParams p;
    p.prior_footprint_m = kW; p.prior_depth_m = kD; p.prior_footprint_std = 0.03f; p.prior_depth_std = 0.03f;
    p.prior_height_m = kH; p.prior_height_std = 0.05f;
    p.plaus_height_min = 0.40f; p.plaus_height_soft = 0.08f;
    p.depth_unobs_precision = 0.0f;
    p.room_axis_std = 3.0f * 0.017453293f;
    p.persistent = true;
    p.wall_standoff_m = 0.05f; p.wall_standoff_std_m = 0.05f;   // chair.concept.toml [prior.attachment]
    p.wall_flush_prior = 0.5f;                                   // chair_concept/etc/countable.toml WallFlushPrior (= p_against_wall)
    p.placement_p_against_wall = 0.5f;
    return p;
}

// The truth box's faces turned toward the camera, a grid per face, N(0, 1 cm) noise.
std::vector<Eigen::Vector3f> visible_points(const CountableBeliefState& t, const Eigen::Vector2f& cam, std::mt19937& rng)
{
    std::normal_distribution<float> nz(0.0f, 0.01f);
    std::vector<Eigen::Vector3f> pts;
    const Eigen::Vector2f c(t.cx, t.cy), ux(std::cos(t.yaw), std::sin(t.yaw)), uy(-std::sin(t.yaw), std::cos(t.yaw));
    const struct { Eigen::Vector2f n, along; float off, len; } faces[4] = {
        { ux, uy, 0.5f * t.w, t.h}, {-ux, uy, 0.5f * t.w, t.h}, { uy, ux, 0.5f * t.h, t.w}, {-uy, ux, 0.5f * t.h, t.w}};
    for (const auto& f : faces)
    {
        const Eigen::Vector2f fc = c + f.off * f.n;
        if (not (f.n.dot(cam - fc) > 0.0f)) continue;
        for (int i = 0; i < 12; ++i)
            for (int j = 0; j < 10; ++j)
            {
                const Eigen::Vector2f q = fc + f.along * (f.len * ((i + 0.5f) / 12.0f - 0.5f));
                pts.emplace_back(q.x() + nz(rng), q.y() + nz(rng), t.H * (j + 0.5f) / 10.0f + nz(rng));
            }
    }
    return pts;
}

// The fitter's staging: the polygon edge nearest q (segment distance), as a wall by the shared rule.
WallRef nearest_wall(const Eigen::Vector2f& q, const std::vector<Eigen::Vector2f>& room)
{
    float best = 1e30f;
    int bi = -1;
    Eigen::Vector2f bf = Eigen::Vector2f::Zero();
    for (std::size_t i = 0; i < room.size(); ++i)
    {
        const Eigen::Vector2f a = room[i], ab = room[(i + 1) % room.size()] - a;
        const float t = std::clamp((q - a).dot(ab) / ab.squaredNorm(), 0.0f, 1.0f);
        const Eigen::Vector2f foot = a + t * ab;
        if ((q - foot).squaredNorm() < best) { best = (q - foot).squaredNorm(); bi = int(i); bf = foot; }
    }
    return polygon_edge_wall(room, bi, bf, 1);
}

CountableFrame frame(const std::vector<Eigen::Vector3f>& pts, const CountableBelief& b, const std::vector<Eigen::Vector2f>& room,
                     const Eigen::Vector2f& cam, const Eigen::Vector3d& pose_std)
{
    CountableFrame f;
    f.points = pts;
    f.R.assign(f.points.size(), b.params().sigma_base_m * b.params().sigma_base_m);
    f.z_top_obs = kH;
    f.wall = nearest_wall(b.back_centre(b.state()), room);
    f.room_polygon = room;
    f.room_axis_ok = true; f.room_axis = 0.0f;
    const float c2 = 0.0289f * 0.0289f;
    f.sig2_cam = {c2, c2, c2, c2, c2, 0.03f * 0.03f};
    f.sig2_L = f.sig2_cam;
    f.sigma_pose = pose_std.cwiseProduct(pose_std).asDiagonal();
    f.rho_cam.fill(1.0f); f.rho_L.fill(1.0f); f.rho_chain = 1.0f;
    f.robot_xy = cam;
    f.camera_xy = cam;
    return f;
}

double pos_nees(const CountableBelief& b, float tx, float ty)
{
    const Eigen::Vector2d e(double(b.state().cx - tx), double(b.state().cy - ty));
    const Eigen::Matrix2d P = b.covariance().topLeftCorner<2, 2>().cast<double>();
    return e.dot(P.ldlt().solve(e));
}

rc::CountableConfig load(const std::string& dir, const std::string& file)
{
    std::filesystem::current_path(std::filesystem::path(REPO_DIR) / dir);
    ConfigLoader cl;
    cl.load(file);
    return rc::load_countable_config(cl);
}
}  // namespace

int main()
{
    std::setlocale(LC_ALL, "");
    std::printf("wall_attachment_test\n");
    std::mt19937 rng(20261206);
    const Eigen::Vector3d live_pose_std(0.112, 0.081, 0.037);   // the pose-chain latent's prior on the P03 chair dumps (RC1 B.2)

    // ── (a) a free chair near a stub ────────────────────────────────────────────────────────────────────────────────────────────
    {
        const CountableBeliefState truth{-3.10f, -3.09f, kH, kW, kD, 1.5707963f};   // back toward −x (local +Y = (−1, 0))
        const Eigen::Vector2f cam(-2.81f, -0.30f);
        const auto pts = visible_points(truth, cam, rng);
        CountableBelief b(CountableBeliefState{truth.cx + 0.03f, truth.cy - 0.03f, kH, kW, kD, truth.yaw + 0.03f}, chair_params());
        const WallRef w0 = nearest_wall(b.back_centre(b.state()), kNotchRoom);
        double r_end = 0.0;
        for (int k = 0; k < 10; ++k)
        {
            const CountableFrame f = frame(pts, b, kNotchRoom, cam, live_pose_std);
            b.update(f);
            r_end = b.attachment(b.state(), f).r;
            if (k < 3 or k == 9)
                std::printf("      (a) update %d: (%.3f, %.3f) sd (%.3f, %.3f) gn %d conv %d r %.2e\n", k + 1, b.state().cx, b.state().cy,
                            std::sqrt(b.covariance()(0, 0)), std::sqrt(b.covariance()(1, 1)), b.last_gn_iters(), int(b.last_gn_converged()), r_end);
        }
        const double nees = pos_nees(b, truth.cx, truth.cy);
        const float disp = std::hypot(b.state().cx - truth.cx, b.state().cy - truth.cy);
        std::printf("  (a) chair %.2f m past a 0.6 m stub's end: staged edge %d (L %.2f m); after 10 updates (%.3f, %.3f) disp %.3f m, "
                    "sd (%.3f, %.3f), NEES %.2f (99%% %.2f), attachment r %.2e\n",
                    truth.cy + 3.42f, w0.edge, w0.length_m, b.state().cx, b.state().cy, disp,
                    std::sqrt(b.covariance()(0, 0)), std::sqrt(b.covariance()(1, 1)), nees, kChi2_2_99, r_end);
        CHECK(w0.edge == 4 or w0.edge == 5);   // the stub (its top edge or its face) is what the fitter stages, as live
        CHECK(nees <= kChi2_2_99);
        CHECK(r_end < 1e-3);
    }

    // ── (a′) the segment: the same back gap to the stub's LINE, inside the segment and past its end ─────────────────────────────
    {
        CountableBelief b(CountableBeliefState{-3.857f + 0.05f + 0.5f * kD, -3.72f, kH, kW, kD, 1.5707963f}, chair_params());
        CountableFrame f;
        f.room_polygon = kNotchRoom;
        f.wall = polygon_edge_wall(kNotchRoom, 5, Eigen::Vector2f(-3.857f, -3.72f), 1);   // the stub's face, x = −3.857
        const double r_in = b.attachment(b.state(), f).r;
        CountableBeliefState past = b.state();
        past.cy = -3.42f + 0.30f;                                                           // 0.3 m past its end
        const double r_past = b.attachment(past, f).r;
        std::printf("  (a') back 5 cm off the stub's line: r %.3f on the segment, %.2e 0.3 m past its end\n", r_in, r_past);
        CHECK(r_in > 0.5);
        CHECK(r_past < 1e-3);
    }

    // ── (b) a chair truly against a long wall ───────────────────────────────────────────────────────────────────────────────────
    {
        const float h_true = kD + 0.06f, gap_true = 0.02f;
        const CountableBeliefState truth{-4.23f + gap_true + 0.5f * h_true, -1.5f, kH, kW, h_true, 1.5707963f};
        const Eigen::Vector2f cam(-1.8f, -1.5f);                      // straight in front: the front face only
        const auto pts = visible_points(truth, cam, rng);
        const float front = truth.cx + 0.5f * h_true;
        CountableBelief b(CountableBeliefState{front - 0.5f * kD + 0.02f, -1.48f, kH, kW, kD, truth.yaw - 0.02f}, chair_params());
        CountableFrame f;
        for (int k = 0; k < 10; ++k) { f = frame(pts, b, kNotchRoom, cam, live_pose_std); b.update(f); }
        const auto at = b.attachment(b.state(), f);
        const float gap = b.wall_gap(b.state(), f.wall) - b.wall_offset_mean(f.wall);   // to the wall the model believes in
        const double nees = pos_nees(b, truth.cx, truth.cy);
        std::printf("  (b) chair flush (back %.2f m off a %.2f m wall, depth %.2f vs class %.2f), front-only: staged edge %d; back gap %.3f, "
                    "h %.3f, r %.3f, NEES %.2f\n", gap_true, f.wall.length_m, h_true, kD, f.wall.edge, gap, b.state().h, at.r, nees);
        CHECK(f.wall.edge == 3);
        CHECK(at.r >= 0.5);
        CHECK(std::abs(gap - gap_true) <= 0.05f);   // within one stand-off σ
        CHECK(nees <= kChi2_2_99);
    }

    // ── (c) the L-shaped room: normals, the birth's wall, one back face ─────────────────────────────────────────────────────────
    {
        // every edge's inward normal points into the room (a point 5 cm in from the midpoint is inside); the vertex-mean rule printed
        Eigen::Vector2f vmean = Eigen::Vector2f::Zero();
        for (const auto& v : kLRoom) vmean += v;
        vmean /= float(kLRoom.size());
        int old_wrong = 0;
        for (int i = 0; i < int(kLRoom.size()); ++i)
        {
            const Eigen::Vector2f a = kLRoom[std::size_t(i)], b = kLRoom[(std::size_t(i) + 1) % kLRoom.size()], mid = 0.5f * (a + b);
            const WallRef w = polygon_edge_wall(kLRoom, i, mid, 1);
            CHECK(containment::inside_polygon(mid + 0.05f * w.n, kLRoom));
            Eigen::Vector2f n_old(-(b - a).y(), (b - a).x());
            n_old.normalize();
            if (n_old.dot(vmean - mid) < 0.0f) n_old = -n_old;
            if (not containment::inside_polygon(mid + 0.05f * n_old, kLRoom)) { ++old_wrong; std::printf("      edge %d: BASE's vertex-mean normal points OUT of the room\n", i); }
        }
        std::printf("  (c) L room: vertex mean (%.2f, %.2f); BASE's rule wrong on %d edge(s), the orientation rule on none\n", vmean.x(),
                    vmean.y(), old_wrong);

        // the birth: BED_1 flush on the north wall (edge 2), truth centre (−0.31, 3.06), seen from the doorway (0.0, 0.6, 1.1)
        const rc::CountableConfig bc = load("bed_concept", "etc/config.toml");
        const float d_bar = bc.ai2_prior_depth_m > 0.0f ? bc.ai2_prior_depth_m : bc.ai2_prior_footprint_m;
        const WallRef north = polygon_edge_wall(kLRoom, 2, Eigen::Vector2f(-0.31f, 4.16f), 1);
        const float yaw_n = std::atan2(north.n.x(), -north.n.y());
        const CountableBeliefState truth{-0.31f, 3.06f, 0.72f, 1.75f, 2.10f, yaw_n};
        const Eigen::Vector3f cam(0.0f, 0.6f, 1.1f);
        rc::BirthSolid so;
        for (const auto& pr : bc.shape_proportions) so.q.push_back(0.5 * (double(pr.lo) + double(pr.hi)));
        const auto T = so.table(bc);
        const rc::countable::VerticalSpan span = bc.birth_span();   // the class seeds the span at birth (OF1)
        std::normal_distribution<float> nz(0.0f, 0.01f);
        std::vector<Eigen::Vector3f> pts;
        // the camera's rays through a grid over the bed's NEAR half (the live mask: 1.05 of its 2.10 m depth in view)
        for (int i = 0; i <= 60; ++i) for (int j = 0; j <= 40; ++j) for (int k = 0; k <= 20; ++k)
        {
            const Eigen::Vector3f tgt(truth.cx - 0.9f + 1.8f * float(i) / 60.f, 1.95f + 1.10f * float(j) / 40.f, truth.H * float(k) / 20.f);
            Eigen::Vector3f d = (tgt - cam).normalized();
            float t = 0.f;
            for (int it = 0; it < 200 and t < 10.f; ++it)
            {
                const Eigen::Vector3f x = cam + t * d;
                const float s = rc::ai::parts::sdf(x, truth.cx, truth.cy, truth.H, truth.w, truth.h, truth.yaw, T, span);
                if (s < 1e-4f) { if (x.y() <= 2.01f + 1.05f) pts.emplace_back(x.x() + nz(rng), x.y() + nz(rng), x.z() + nz(rng)); break; }
                t += s;
            }
        }
        // the band the fitter uses at birth (CountableFitter::run_inference cold start)
        std::vector<float> zs;
        for (const auto& p : pts) zs.push_back(p.z());
        std::nth_element(zs.begin(), zs.begin() + std::ptrdiff_t(0.95f * float(zs.size() - 1)), zs.end());
        const float Hs = zs[std::size_t(0.95f * float(zs.size() - 1))];
        const float z_hi = Hs + 3.f * bc.ai2_sigma_base_m, z_lo = span.z0(Hs) + 3.f * bc.ai2_sigma_base_m;
        const auto mom = CountableBelief::footprint_moment(pts, z_lo, z_hi);
        CountableBeliefState s0{mom.cx, mom.cy, Hs, mom.ext_major, mom.ext_minor, mom.phi};
        const auto nw = [&](const Eigen::Vector2f& q) { return nearest_wall(q, kLRoom); };
        const WallRef argmin = nw(Eigen::Vector2f(mom.cx, mom.cy));
        rc::BirthView view;
        view.have_cam = true; view.cam = cam;
        view.room_polygon = kLRoom; view.room_id = 1;
        Eigen::Vector4f mode_lo = Eigen::Vector4f::Zero();
        const auto tb = std::chrono::steady_clock::now();
        const auto cov = rc::seed_birth(s0, pts, z_lo, z_hi, bc, true, nw, "wf1_bed", &view, nullptr, &mode_lo);
        const double birth_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb).count();
        std::printf("  (c) birth cost (review I4): %.1f ms for %zu edges, %zu points (-O2, this machine); mode log odds (%.2f, %.2f, %.2f, %.2f)\n",
                    birth_ms, kLRoom.size(), pts.size(), mode_lo(0), mode_lo(1), mode_lo(2), mode_lo(3));
        CHECK(cov.has_value());
        const float sp = CountableBeliefParams{}.prior_pos_std;
        Eigen::Matrix2d S = (sp * sp) * Eigen::Matrix2d::Identity();
        if (cov) S += cov->cast<double>();
        const Eigen::Vector2d e(double(truth.cx - s0.cx), double(truth.cy - s0.cy));
        const double d2 = e.dot(S.ldlt().solve(e));
        // the camera inside the seed's footprint?
        const Eigen::Vector2f dc = cam.head<2>() - Eigen::Vector2f(s0.cx, s0.cy);
        const float lx = std::cos(s0.yaw) * dc.x() + std::sin(s0.yaw) * dc.y(), ly = -std::sin(s0.yaw) * dc.x() + std::cos(s0.yaw) * dc.y();
        const bool cam_inside = std::abs(lx) <= 0.5f * s0.w and std::abs(ly) <= 0.5f * s0.h;
        CountableBeliefParams bp; bp.persistent = true;
        CountableBelief bb(s0, bp);
        const Eigen::Vector2f back = bb.back_centre(s0);
        const WallRef staged = nearest_wall(back, kLRoom);
        std::printf("  (c) bed: %zu points, cloud centre (%.2f, %.2f), the nearest wall (BASE) edge %d; seed (%.2f, %.2f) yaw %.2f, d² vs truth %.2f "
                    "(99%% %.2f), camera inside the seed %d; back centre (%.2f, %.2f) stages edge %d, gap %.3f\n",
                    pts.size(), mom.cx, mom.cy, argmin.edge, s0.cx, s0.cy, s0.yaw, d2, kChi2_2_99, int(cam_inside), back.x(), back.y(),
                    staged.edge, (back - north.p).dot(north.n));
        CHECK(d2 <= kChi2_2_99);
        CHECK(not cam_inside);
        CHECK(staged.edge == 2);
        CHECK(std::abs((back - north.p).dot(north.n)) <= 0.05f);
        (void)d_bar;

        // A-T2: a body born with its back on the DOOR wall (edge 0), centre (−0.38, 1.08) — the live seed; the vertex mean (−0.81, 0.24)
        // lies on the other side of it, so BASE's rule took the north face as the back. The back is the one the birth attached.
        const WallRef door = polygon_edge_wall(kLRoom, 0, Eigen::Vector2f(-0.38f, 0.02f), 1);
        const CountableBeliefState born{-0.38f, 1.08f, 0.92f, 1.75f, 2.10f, std::atan2(door.n.x(), -door.n.y())};
        const Eigen::Vector2f bk = bb.back_centre(born);
        const Eigen::Vector2f depth_axis(-std::sin(born.yaw), std::cos(born.yaw));
        const float sgn_old = depth_axis.dot(Eigen::Vector2f(born.cx, born.cy) - vmean) >= 0.0f ? 1.0f : -1.0f;
        const Eigen::Vector2f bk_old = Eigen::Vector2f(born.cx, born.cy) + sgn_old * 0.5f * born.h * depth_axis;
        std::printf("      A-T2: born on the door wall: back centre (%.2f, %.2f) gap to the door wall %.3f, stages edge %d; BASE's vertex-mean rule: "
                    "(%.2f, %.2f), stages edge %d\n", bk.x(), bk.y(), (bk - door.p).dot(door.n), nearest_wall(bk, kLRoom).edge, bk_old.x(),
                    bk_old.y(), nearest_wall(bk_old, kLRoom).edge);
        CHECK(std::abs((bk - door.p).dot(door.n)) <= 0.05f);
        CHECK(nearest_wall(bk, kLRoom).edge == 0);
    }

    // ── (d) capped first updates: seeds drawn from the class prior about the truth, the GN capped at 2 steps ──────────────────────
    {
        const CountableBeliefState truth{-2.0f, -2.5f, kH, kW, kD, 0.4f};   // mid-room, no wall within 1.7 m
        const Eigen::Vector2f cam(-2.0f, -0.5f);
        const auto pts = visible_points(truth, cam, rng);
        CountableBeliefParams p = chair_params();
        p.gn_iters_max = 2;
        const float sp = p.prior_pos_std;
        std::normal_distribution<float> seed_err(0.0f, sp);
        constexpr int kTrials = 40;
        int capped = 0, over = 0, over_prior = 0, moved = 0;
        double sum = 0.0, sum_prior = 0.0, worst = 0.0, worst_prior = 0.0;
        for (int k = 0; k < kTrials; ++k)
        {
            CountableBelief b(CountableBeliefState{truth.cx + seed_err(rng), truth.cy + seed_err(rng), kH, kW, kD, truth.yaw}, p);
            const Eigen::Vector2f seed(b.state().cx, b.state().cy);
            const CountableFrame f = frame(pts, b, kNotchRoom, cam, Eigen::Vector3d(1e-4, 1e-4, 1e-4));
            b.update(f);
            if (b.last_gn_converged()) continue;
            ++capped;
            moved += (Eigen::Vector2f(b.state().cx, b.state().cy) - seed).norm() > 0.0f ? 1 : 0;
            const double nees = pos_nees(b, truth.cx, truth.cy);
            const Eigen::Vector2d e(double(b.state().cx - truth.cx), double(b.state().cy - truth.cy));
            const double nees_prior = e.squaredNorm() / double(sp * sp);   // under P̄ (BASE's report on a capped first update)
            sum += nees; sum_prior += nees_prior;
            worst = std::max(worst, nees); worst_prior = std::max(worst_prior, nees_prior);
            over += nees > kChi2_2_99 ? 1 : 0; over_prior += nees_prior > kChi2_2_99 ? 1 : 0;
        }
        std::printf("  (d) %d of %d first updates capped (%d moved): mean NEES %.2f (worst %.2f, %d over the 99%% bound) under the reported Σ; "
                    "%.2f (worst %.2f, %d over) under P-bar (BASE)\n", capped, kTrials, moved, capped ? sum / capped : 0.0, worst, over,
                    capped ? sum_prior / capped : 0.0, worst_prior, over_prior);
        CHECK(capped >= kTrials / 2);
        CHECK(moved >= 1);
        // calibrated or conservative: the mean NEES of 2-D errors is ≤ 2 for a covering covariance; ≤ the 99 % bound of the mean of
        // `capped` χ²₂ draws (χ²_{2n}/n at 99 %, n ≥ 20: ≤ 2.94), and at most 1 + 1 % of the trials beyond the per-trial 99 % bound
        CHECK(capped == 0 or sum / capped <= 2.94);
        CHECK(over <= 1 + capped / 100);
        // (A-T3) a seed rendered 0.64 m off (outside the prior: what the live bed's birth did), the GN capped after k steps: the reported
        // covariance covers the move it kept, (x̂ − x̄)ᵀ P⁻¹ (x̂ − x̄) ≤ 1 by construction (P = P̄ + ΔΔᵀ); P̄ alone (BASE) does not
        for (const int cap : {3, 5, 8})
        {
            CountableBeliefParams pc = p;
            pc.gn_iters_max = cap;
            CountableBelief b(CountableBeliefState{truth.cx + 0.5f, truth.cy - 0.4f, kH, kW, kD, truth.yaw}, pc);
            const Eigen::Vector2f seed(b.state().cx, b.state().cy);
            b.update(frame(pts, b, kNotchRoom, cam, Eigen::Vector3d(1e-4, 1e-4, 1e-4)));
            const Eigen::Vector2d dx(double(b.state().cx - seed.x()), double(b.state().cy - seed.y()));
            const Eigen::Matrix2d P = b.covariance().topLeftCorner<2, 2>().cast<double>();
            const double move_rep = dx.dot(P.ldlt().solve(dx)), move_prior = dx.squaredNorm() / double(sp * sp);
            const Eigen::Vector2d e(double(b.state().cx - truth.cx), double(b.state().cy - truth.cy));
            std::printf("      seed 0.64 m off, cap %d: converged %d, moved %.3f m, error %.3f m; move² under the reported Σ %.2f (P-bar: %.2f); "
                        "NEES vs truth %.2f (P-bar: %.2f)\n", cap, int(b.last_gn_converged()), dx.norm(), e.norm(), move_rep, move_prior,
                        pos_nees(b, truth.cx, truth.cy), e.squaredNorm() / double(sp * sp));
            if (not b.last_gn_converged()) CHECK(move_rep <= 1.0 + 1e-3);
        }
    }

    // ── (e) merge keeps the explainer ───────────────────────────────────────────────────────────────────────────────────────────
    {
        const CountableBeliefState truth{-2.84f, -3.09f, kH, kW, kD, 1.5707963f};
        const Eigen::Vector2f cam(-2.81f, -0.30f);
        const auto pts = visible_points(truth, cam, rng);
        Eigen::Vector2f det = Eigen::Vector2f::Zero();   // the detection: the visible surface's centroid (what the mask sees)
        for (const auto& q : pts) det += q.head<2>();
        det /= float(pts.size());
        const std::vector<Eigen::Vector2f> dets{det};
        const float R = 0.2f;                             // chair Tracker.DetectionNoiseM
        const Eigen::Vector2f muA(-3.84f, -3.0f), muB(-2.86f, -3.05f);
        const Eigen::Matrix2f PA = 0.07f * 0.07f * Eigen::Matrix2f::Identity(), PB = 0.3f * 0.3f * Eigen::Matrix2f::Identity();
        const auto kA = merge_keep_key(muA, PA, dets, R, 40), kB = merge_keep_key(muB, PB, dets, R, 2);
        const auto nA = merge_keep_key(muA, PA, {}, R, 40), nB = merge_keep_key(muB, PB, {}, R, 2);
        std::printf("  (e) detection (%.2f, %.2f): key A (displaced, 40 frames) %.2f, key B (on the data, 2 frames) %.2f → keep %s; "
                    "no detection → keep %s\n", det.x(), det.y(), kA.loglik, kB.loglik, kB >= kA ? "B" : "A", nA >= nB ? "A" : "B");
        CHECK(kB > kA);
        CHECK(nA > nB);
        // Fable step 1 (2026-12-20): absorbed information decides first. A fragment born on the latest centroid that never converged
        // (absorbed 0) cannot beat an instance whose fit absorbed updates, however well it sits on the look; among two that both
        // absorbed, the one that absorbed more wins (the likelihood only breaks the tie).
        const auto aA = merge_keep_key(muA, PA, dets, R, 40, 30), aB = merge_keep_key(muB, PB, dets, R, 2, 0);
        CHECK(aA > aB);
        const auto cA = merge_keep_key(muA, PA, dets, R, 40, 30), cB = merge_keep_key(muB, PB, dets, R, 2, 31);
        CHECK(cB > cA);
    }

    // ── (f) WF1 round 1 (review I3): an inflated capped instance must not steal its neighbour's detections ──────────────────────
    // A: an instance whose capped first update reported P̄ + ΔΔᵀ (σ 0.88 / 0.82 m, bed_18's), 0.8 m from B toward the camera.
    // B: a settled instance (σ 5 cm) on its object. The detection is B's object's visible-surface centroid: biased 0.25 m toward the
    // camera (a chair's half depth). The tracker's own gate (m² ≤ 9) passes both; the ASSIGNMENT decides. With the raw m² cost
    // (BASE's countable setting) the wide A wins — its m² is small because it is wide; with the Gaussian NLL ½(m² + ln|S|), the
    // likelihood of the detection under each instance, B wins. The countable tracker now uses the NLL (specificworker_lifecycle.cpp).
    {
        const auto assign = [](bool nll)
        {
            rc::InstanceTracker tr;
            rc::TrackerParams tp;
            tp.gate_mahalanobis = 9.0f; tp.detection_noise_m = 0.2f; tp.multi_det_per_track = true; tp.nll_cost = nll;
            tp.birth_frames = 1000;
            tr.set_params(tp);
            rc::TrackView A, B;
            A.id = 1; A.xy = {0.0f, -0.8f}; A.cov = Eigen::Vector2f(0.88f * 0.88f, 0.82f * 0.82f).asDiagonal(); A.has_cov = true;
            B.id = 2; B.xy = {0.0f, 0.0f};  B.cov = 0.05f * 0.05f * Eigen::Matrix2f::Identity();               B.has_cov = true;
            rc::DetectionView d; d.xy = {0.0f, -0.25f}; d.slice_index = 0;
            const auto res = tr.update({A, B}, {d}, true);
            return res.assignment[0];
        };
        const int with_m2 = assign(false), with_nll = assign(true);
        std::printf("  (f) detection of B's object (0.25 m toward the camera): assigned to %s with the m² cost, to %s with the NLL cost\n",
                    with_m2 == 0 ? "A (stolen)" : with_m2 == 1 ? "B" : "none", with_nll == 0 ? "A (stolen)" : with_nll == 1 ? "B" : "none");
        CHECK(with_nll == 1);
        CHECK(with_m2 == 0);   // the defect the NLL removes (the test bites)
    }

    // ── (g) WF1 round 2 (review I-A): the four-face mode prior IS the attachment factor's per-mode log density ──────────────────────
    // Truth from geometry: an object 1.0 m wide (a stub of 0.6 m is SHORTER than its back face), its back toward the stub of the
    // notch room (edge 5, x = −3.857, y ∈ [−4.02, −3.42]), at gaps 0.05 (the class stand-off), 0.10, 0.30, 0.60; and the same object
    // centred 0.6 m PAST the stub's end at the stand-off. Preference = how much the held (back-to-stub) mode beats the best other
    // mode, in nats, min_k≠0 (lp_0 − lp_k). Physically: a back resting on the stub (most of the stub under it) is evidence for that
    // mode; a back 0.3 m and more off it, or beside its extension, is not. The round-1 weight (gain·π·exp(−(gap/0.15)²)·cos on the
    // infinite line) is printed beside it.
    {
        CountableBeliefParams p = chair_params();
        p.prior_footprint_m = 1.0f;
        const WallRef stub = polygon_edge_wall(kNotchRoom, 5, Eigen::Vector2f(-3.857f, -3.72f), 1);
        const auto pref = [&](float gap, float y)
        {
            const CountableBeliefState s{-3.857f + gap + 0.5f * kD, y, kH, 1.0f, kD, 1.5707963f};   // back (+Y) toward −x
            CountableBelief b(s, p);
            b.set_frame_wall_for_test(stub, kNotchRoom);
            const auto lp = b.door_clearance_logprior();
            float best_other = -1e30f;
            for (int k = 1; k < 4; ++k) best_other = std::max(best_other, lp[std::size_t(k)]);
            const float rel = (gap) / 0.15f;
            const float r1 = p.door_clearance_gain * 0.5f * std::exp(-rel * rel);   // round 1's lp_0 − lp_2 / 2 (cos = 1 vs −1)
            return std::pair<float, float>{lp[0] - best_other, r1};
        };
        std::printf("  (g) mode preference (nats) for the back-to-stub mode, object 1.0 m wide, stub 0.6 m:");
        float on05 = 0.f, on30 = 0.f, on60 = 0.f;
        for (const float g : {0.05f, 0.10f, 0.30f, 0.60f})
        {
            const auto [pr, r1] = pref(g, -3.72f);
            std::printf(" gap %.2f: %.3f (round 1 %.3f);", g, pr, r1);
            if (g == 0.05f) on05 = pr; if (g == 0.30f) on30 = pr; if (g == 0.60f) on60 = pr;
        }
        const auto [past, past_r1] = pref(0.05f, -3.42f + 0.6f);
        std::printf(" past the end at the stand-off: %.3g (round 1 %.3f)\n", past, past_r1);
        CHECK(on05 > 1.0f);                       // resting on the stub: the back-to-wall mode is preferred
        CHECK(on30 < 1e-2f and on60 < 1e-2f);     // well off it: no preference
        CHECK(std::abs(past) < 1e-2f);            // beside the stub's extension: none (round 1's infinite line gave the full weight)
        // a free-standing object 0.30 m off a LONG wall (edge 3, x = −4.23): no preference either
        const WallRef longw = polygon_edge_wall(kNotchRoom, 3, Eigen::Vector2f(-4.23f, -1.5f), 1);
        const CountableBeliefState sf{-4.23f + 0.30f + 0.5f * kD, -1.5f, kH, 1.0f, kD, 1.5707963f};
        CountableBelief bf(sf, p);
        bf.set_frame_wall_for_test(longw, kNotchRoom);
        const auto lpf = bf.door_clearance_logprior();
        const float free_pref = lpf[0] - std::max({lpf[1], lpf[2], lpf[3]});
        std::printf("      free-standing 0.30 m off a long wall: preference %.3g; no outline staged: lp = (%.1f %.1f %.1f %.1f)\n", free_pref,
                    [&]{ CountableBelief bn(sf, p); bn.set_frame_wall_for_test(longw); return bn.door_clearance_logprior()[0]; }(), 0.f, 0.f, 0.f);
        CHECK(std::abs(free_pref) < 1e-2f);
    }

    // ── (h) WF1 round 2 (review I-C): many walls, one right one ──────────────────────────────────────────────────────────────────
    // A 14-edge room (a rectangle with two notches and a bay), a bed against its north wall with a MODEST misfit (its back 8 cm off,
    // against the class stand-off 2 ± 2 cm, and its depth 2.20 m against the class 2.10), seen from the doorway. The posterior over the
    // 14 wall hypotheses must sit on the true edge: unrelated walls (render misses: the cloud as false returns, π_c^n) take no mass.
    {
        const rc::CountableConfig bc = load("bed_concept", "etc/config.toml");
        const std::vector<Eigen::Vector2f> room{{-3.5f, -0.5f}, {-1.2f, -0.5f}, {-1.2f, 0.0f}, {1.2f, 0.0f}, {1.2f, -0.5f}, {3.0f, -0.5f},
                                                {3.0f, 1.5f}, {3.6f, 1.5f}, {3.6f, 2.8f}, {3.0f, 2.8f}, {3.0f, 4.2f}, {-3.5f, 4.2f},
                                                {-3.5f, 2.6f}, {-3.9f, 2.6f}};
        // close the outline back to the first vertex through a west notch
        std::vector<Eigen::Vector2f> R = room; R.push_back({-3.9f, 1.4f}); R.push_back({-3.5f, 1.4f});
        const int north = 10;   // (3.0, 4.2) → (−3.5, 4.2)
        const WallRef nw = polygon_edge_wall(R, north, Eigen::Vector2f(-0.3f, 4.2f), 1);
        const float hb = 2.20f, gap_b = 0.08f;
        const CountableBeliefState truth{-0.3f, 4.2f - gap_b - 0.5f * hb, 0.72f, 1.75f, hb, std::atan2(nw.n.x(), -nw.n.y())};
        const Eigen::Vector3f cam(0.0f, 0.6f, 1.1f);
        rc::BirthSolid so;
        for (const auto& pr : bc.shape_proportions) so.q.push_back(0.5 * (double(pr.lo) + double(pr.hi)));
        const auto T = so.table(bc);
        const rc::countable::VerticalSpan span = bc.birth_span();   // the class seeds the span at birth (OF1)
        std::normal_distribution<float> nz(0.0f, 0.01f);
        std::vector<Eigen::Vector3f> pts;
        for (int i = 0; i <= 50; ++i) for (int j = 0; j <= 30; ++j) for (int k = 0; k <= 15; ++k)
        {
            const Eigen::Vector3f tgt(truth.cx - 0.9f + 1.8f * float(i) / 50.f, 1.9f + 1.2f * float(j) / 30.f, truth.H * float(k) / 15.f);
            Eigen::Vector3f d = (tgt - cam).normalized();
            float t = 0.f;
            for (int it = 0; it < 200 and t < 10.f; ++it)
            {
                const Eigen::Vector3f x = cam + t * d;
                const float sdf = rc::ai::parts::sdf(x, truth.cx, truth.cy, truth.H, truth.w, truth.h, truth.yaw, T, span);
                if (sdf < 1e-4f) { if (x.y() <= 3.15f) pts.emplace_back(x.x() + nz(rng), x.y() + nz(rng), x.z() + nz(rng)); break; }
                t += sdf;
            }
        }
        std::vector<float> zs;
        for (const auto& q : pts) zs.push_back(q.z());
        std::nth_element(zs.begin(), zs.begin() + std::ptrdiff_t(0.95f * float(zs.size() - 1)), zs.end());
        const float Hs = zs[std::size_t(0.95f * float(zs.size() - 1))];
        const float z_hi = Hs + 3.f * bc.ai2_sigma_base_m, z_lo = span.z0(Hs) + 3.f * bc.ai2_sigma_base_m;
        rc::BirthView view; view.have_cam = true; view.cam = cam; view.room_polygon = R; view.room_id = 1;
        const auto ws = rc::wall_seed_viewed(pts, z_lo, z_hi, bc, view, "wf1_many");
        CHECK(ws.has_value());
        if (ws)
        {
            std::printf("  (h) %zu-edge room, bed 8 cm off the north wall, depth 2.20: MAP edge %d (true %d), p %.4f; mode log odds (%.1f %.1f %.1f %.1f); "
                        "spread std (%.3f, %.3f)\n", R.size(), ws->w.edge, north, ws->map_p, ws->mode_logodds(0), ws->mode_logodds(1),
                        ws->mode_logodds(2), ws->mode_logodds(3), std::sqrt(ws->bf.pos_cov(0, 0)), std::sqrt(ws->bf.pos_cov(1, 1)));
            CHECK(ws->w.edge == north);
            CHECK(ws->map_p >= 0.99f);
        }
    }

    std::printf(bad ? "wall_attachment_test: %d FAILED\n" : "wall_attachment_test: OK\n", bad);
    return bad != 0;
}
