// cylinder_belief_test — CylinderBelief (4-DOF cylinder on the persistent engine), spec 2026-12-23-cylinder-primitive, Task 5.
// Synthetic, noise-free data from the exact geometry: camera points sampled analytically on the surface visible from the camera
// (side arc + the cap that faces it), LiDAR rays ray-cast with prim::ray_entry. The frames are built the way beam_belief_test.cpp
// builds its CountableFrame (set_latents at the config floors, parked ρ = 1; camera frame; LiDAR frame; beam config from
// rc::make_beam_config), with a cylinder in place of the box.
// Run: ./cylinder_belief_test
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numbers>
#include <vector>
#include "cylinder_belief.h"
#include "countable_beam_config.h"

using namespace rc;
namespace prim = rc::ai::prim;
static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

struct Truth { double cx, cy, z0, z1, r; };

static CountableBeliefParams base_params()
{
    CountableBeliefParams p;
    p.persistent = true;
    p.top_no_float_margin_m = 0.0f;               // the staged top is the exact top here
    p.beam = *rc::make_beam_config(0.02, 2500.0, 0.05, 0.0);
    return p;
}

// the latents at the config floors, parked (ρ = 1), the robot at the camera (as beam_belief_test::set_latents)
static void set_latents(CountableFrame& f, const CountableBeliefParams& p, const Eigen::Vector2f& robot)
{
    const float pp = p.common_mode_pos_std * p.common_mode_pos_std, ss = p.common_mode_size_std * p.common_mode_size_std,
                yy = p.common_mode_yaw_std * p.common_mode_yaw_std;
    f.sig2_cam = {pp, pp, ss, ss, ss, yy};
    f.sig2_L   = {pp, pp, ss, ss, ss, yy};
    f.sigma_pose = Eigen::Vector3d(1e-4, 1e-4, 0.0).asDiagonal();
    f.rho_cam.fill(1.0f); f.rho_L.fill(1.0f); f.rho_chain = 1.0f;
    f.robot_xy = robot;
}

// ~n_side points on the visible side arc (the arc facing the camera) + n_top on the cap that faces it (if the camera is above z1)
static std::vector<Eigen::Vector3f> surface_points(const Truth& t, const Eigen::Vector3d& cam, int n_arc, int n_z, int n_top, double arc = 0.98)
{
    std::vector<Eigen::Vector3f> pts;
    const Eigen::Vector2d d(cam.x() - t.cx, cam.y() - t.cy);
    const double D = d.norm(), phi0 = std::atan2(d.y(), d.x()), half = std::acos(t.r / D);   // visible: |φ − φ0| < acos(r/D)
    for (int i = 0; i < n_arc; ++i)
        for (int j = 0; j < n_z; ++j)
        {
            const double phi = phi0 + arc * half * (2.0 * (i + 0.5) / n_arc - 1.0), z = t.z0 + (t.z1 - t.z0) * (j + 0.5) / n_z;
            pts.emplace_back(float(t.cx + t.r * std::cos(phi)), float(t.cy + t.r * std::sin(phi)), float(z));
        }
    if (cam.z() > t.z1)
        for (int k = 0; k < n_top; ++k)
        {
            const double rho = t.r * std::sqrt((k + 0.5) / n_top), phi = k * std::numbers::pi * (3.0 - std::sqrt(5.0));
            pts.emplace_back(float(t.cx + rho * std::cos(phi)), float(t.cy + rho * std::sin(phi)), float(t.z1));
        }
    return pts;
}

// n_az × n_el rays from o across the cylinder's width (±1.3 r about its axis, so the silhouette edge is inside the fan) and height.
// A ray that enters the cylinder ends on it (prim::ray_entry) with the camera's label m = 0.9; one that passes beside it ends on the
// back wall y = wall_y with m = ε_px (the camera attributes it to nothing: q = 0). Both kinds are in the set a real select box holds,
// and both are needed: hits alone select on the outcome and fatten the fit (the hit probability near the edge rewards a wider body).
static rc::ai::beam::BeamRays cast_rays(const Truth& t, const Eigen::Vector3d& o, int n_az, int n_el, double span = 1.3, double wall_y = 4.5)
{
    rc::ai::beam::BeamRays r;
    r.origin = o;
    r.rho_max = 6.0; r.sigma_s = 0.01;
    const prim::Cyl c{t.cx, t.cy, t.z0, t.z1, t.r};
    const Eigen::Vector2d axis(t.cx - o.x(), t.cy - o.y());
    const Eigen::Vector2d perp(-axis.y(), axis.x());
    for (int i = 0; i < n_az; ++i)
        for (int j = 0; j < n_el; ++j)
        {
            const double s = span * (2.0 * (i + 0.5) / n_az - 1.0), z = t.z0 + (t.z1 - t.z0) * (j + 0.5) / n_el;
            const Eigen::Vector2d tgt = Eigen::Vector2d(t.cx, t.cy) + s * t.r * perp.normalized();
            const Eigen::Vector3d u = (Eigen::Vector3d(tgt.x(), tgt.y(), z) - o).normalized();
            prim::RayHit h;
            if (prim::ray_entry(c, o, u, 20.0, h))
            {
                r.endpoints.push_back(o + h.t * u);
                r.m.push_back(0.9);
                r.q_sum += (0.9 - 0.02) / (1.0 - 2.0 * 0.02);
            }
            else
            {
                r.endpoints.push_back(o + ((wall_y - o.y()) / u.y()) * u);
                r.m.push_back(0.02);
            }
        }
    return r;
}

static Eigen::Vector4d err(const CylinderBelief& b, const Truth& t)
{
    return Eigen::Vector4d(b.state().cx - t.cx, b.state().cy - t.cy, b.state().H - t.z1, b.state().r - t.r);
}
static bool finite(const CylinderBelief& b) { return b.state().vec().allFinite() and b.covariance().allFinite(); }

// The beam kernel's own optimum along the (cy, r) valley that keeps the FRONT surface (cy − r) fixed: the rays' energy minimised over
// d with (cy, r) = truth + (d, d). The rays say where the surface is along the line of sight, and only weakly how it curves away from it;
// the hit probability near the silhouette rewards a wider body (the box kernel has the same valley), so the optimum is not at d = 0.
static double beam_valley_min(const Truth& t, const rc::ai::beam::BeamRays& rays, const rc::ai::beam::BeamConfig& cfg)
{
    Eigen::Matrix<double, 5, 4> J = Eigen::Matrix<double, 5, 4>::Zero();
    J(0, 0) = 1; J(1, 1) = 1; J(3, 2) = 1; J(4, 3) = 1;
    double best = 1e300, arg = 0.0;
    for (double d = -0.03; d <= 0.0301; d += 5e-4)
    {
        const prim::Cyl c{t.cx, t.cy + d, t.z0, t.z1, t.r + d};
        double E = 0.0;
        rc::ai::beam::accumulate_beam_rays_convex<prim::Cyl, 4>(c, J, rays, cfg, nullptr, nullptr, &E);
        if (E < best) { best = E; arg = d; }
    }
    return arg;
}

// ── 1. noise-free floor cylinder ──
// The camera alone (400 points) is unbiased in the SDF form: every DOF within 1e-3. With the 200 LiDAR rays added, what the data fix
// is cx, H and the front surface cy − r (all within 1e-3); the split of that sum between cy and r is the weakly informed valley, where
// the engine lands between the camera's (unbiased) value and the beam kernel's own optimum, never beyond it.
static void converges_noise_free_floor()
{
    const Truth t{1.0, 2.0, 0.0, 0.8, 0.25};
    CountableBeliefParams p = base_params();
    p.prior_height_m = 0.70f; p.prior_height_std = 0.30f;
    p.prior_radius_m = 0.30f; p.prior_radius_std = 0.10f;
    const Eigen::Vector3d cam(1.0, -0.5, 1.2), lid(1.0, -0.6, 0.4);
    CountableFrame f;
    f.points = surface_points(t, cam, 20, 15, 100);   // 300 side + 100 top = 400
    f.R.assign(f.points.size(), p.sigma_base_m * p.sigma_base_m);
    f.z_top_obs = float(t.z1);
    set_latents(f, p, Eigen::Vector2f(1.0f, -0.5f));
    CHECK(f.points.size() == 400);
    {   // camera only
        CylinderBelief b({1.08f, 1.95f, 0.7f, 0.3f}, p);
        for (int k = 0; k < 20; ++k) b.update(f);
        const Eigen::Vector4d e = err(b, t);
        std::printf("  floor, camera only: 20 updates: err (cx, cy, H, r) = (%+.2e, %+.2e, %+.2e, %+.2e)\n", e(0), e(1), e(2), e(3));
        CHECK(finite(b));
        CHECK(e.cwiseAbs().maxCoeff() < 1e-3);
    }
    {   // camera + 200 rays
        CountableFrame g = f;
        g.beam = cast_rays(t, lid, 20, 10);
        CylinderBelief b({1.08f, 1.95f, 0.7f, 0.3f}, p);
        for (int k = 0; k < 20; ++k) b.update(g);
        const Eigen::Vector4d e = err(b, t);
        const double dstar = beam_valley_min(t, g.beam, p.beam);
        std::printf("  floor, camera + %zu rays: err (cx, cy, H, r) = (%+.2e, %+.2e, %+.2e, %+.2e); beam kernel's valley optimum d* = %+.4f\n",
                    g.beam.endpoints.size(), e(0), e(1), e(2), e(3), dstar);
        CHECK(finite(b));
        CHECK(g.beam.endpoints.size() == 200);
        CHECK(std::abs(e(0)) < 1e-3 and std::abs(e(2)) < 1e-3);
        CHECK(std::abs(e(1) - e(3)) < 1e-3);                                   // the front surface
        CHECK(dstar > 0.0 and e(3) > 0.0 and e(3) < dstar);                    // between the camera's value and the beam's optimum
    }
}

// The soft-silhouette (range) camera form, EC1 as the box: the weight's Φ at a point on the true edge is ½, so the faces are pulled out
// until the class prior balances (box comment, CountableBelief::sdf_prim): r grows by up to ~3σ_lat, cy with it (the front stays).
static void ray_form_camera()
{
    const Truth t{1.0, 2.0, 0.0, 0.8, 0.25};
    CountableBeliefParams p = base_params();
    p.prior_height_m = 0.70f; p.prior_height_std = 0.30f;
    p.prior_radius_m = 0.30f; p.prior_radius_std = 0.10f;
    p.camera_visibility = true;
    const Eigen::Vector3d cam(1.0, -0.5, 1.2);
    CountableFrame f;
    f.points = surface_points(t, cam, 20, 15, 100);
    f.R.assign(f.points.size(), p.sigma_base_m * p.sigma_base_m);
    f.z_top_obs = float(t.z1);
    f.has_rays = true; f.cam_origin = cam.cast<float>();
    set_latents(f, p, Eigen::Vector2f(1.0f, -0.5f));
    CylinderBelief b({1.08f, 1.95f, 0.7f, 0.3f}, p);
    for (int k = 0; k < 20; ++k) b.update(f);
    const Eigen::Vector4d e = err(b, t);
    const double sig_lat = double(p.pixel_sigma_over_f) * 2.5;   // at the cylinder's ~2.5 m range
    std::printf("  floor, camera ray form: err (cx, cy, H, r) = (%+.2e, %+.2e, %+.2e, %+.2e); 3 sigma_lat = %.2e\n", e(0), e(1), e(2), e(3), 3 * sig_lat);
    CHECK(finite(b));
    CHECK(std::abs(e(0)) < 1e-3 and std::abs(e(2)) < 1e-3);
    CHECK(std::abs(e(1) - e(3)) < 3.0 * sig_lat);   // the front face is displaced by no more than the faces are
    CHECK(e(3) > 0.0 and e(3) < 3.0 * sig_lat);
}

// ── 2. a bottle on a base known to 1 cm: H and r still converge, the base error carried ──
static void converges_resting_with_base_var()
{
    const double base = 0.75;
    const Truth t{1.0, 2.0, base, base + 0.20, 0.031};   // the card's bottle: r 0.031, own height 0.20
    CountableBeliefParams p = base_params();
    p.rests_on_support = true; p.support_base_m = float(base); p.support_base_var = 1e-4f;   // base_var = (0.01)²
    p.prior_height_m = 0.20f; p.prior_height_std = 0.03f;
    p.prior_radius_m = 0.031f; p.prior_radius_std = 0.005f;
    const Eigen::Vector3d cam(0.6, -0.3, 1.3), lid(1.0, -0.6, 0.85);
    CountableFrame f;
    f.points = surface_points(t, cam, 20, 15, 60);
    f.R.assign(f.points.size(), p.sigma_base_m * p.sigma_base_m);
    f.z_top_obs = float(t.z1);
    set_latents(f, p, Eigen::Vector2f(0.6f, -0.3f));
    const CylinderState seed{1.02f, 1.98f, float(t.z1) + 0.02f, 0.034f};
    {   // camera only: the brief's criterion
        CylinderBelief b(seed, p);
        for (int k = 0; k < 20; ++k) b.update(f);
        const Eigen::Vector4d e = err(b, t);
        const double sdH = std::sqrt(double(b.covariance()(2, 2)));
        std::printf("  resting, camera only: err (cx, cy, H, r) = (%+.2e, %+.2e, %+.2e, %+.2e); reported sd(H) = %.3e, |eH|/sd = %.2f\n",
                    e(0), e(1), e(2), e(3), sdH, std::abs(e(2)) / sdH);
        CHECK(finite(b));
        CHECK(std::abs(e(0)) < 1e-3 and std::abs(e(1)) < 1e-3 and std::abs(e(3)) < 1e-3);
        CHECK(std::abs(e(2)) < 2.0 * sdH);
    }
    {   // + 96 rays: cx and H (within 2 sd) hold. The depth split (cy, r) and the front move by a few mm: the beam kernel's soft hit
        // (sigma_s = 1 cm) is as wide as this body's radius (printed, not asserted: the same kernel property as the floor valley).
        CountableFrame g = f;
        g.beam = cast_rays(t, lid, 12, 8);
        CylinderBelief b(seed, p);
        for (int k = 0; k < 20; ++k) b.update(g);
        const Eigen::Vector4d e = err(b, t);
        const double sdH = std::sqrt(double(b.covariance()(2, 2)));
        std::printf("  resting, camera + %zu rays: err (cx, cy, H, r) = (%+.2e, %+.2e, %+.2e, %+.2e); reported sd(H) = %.3e, |eH|/sd = %.2f\n",
                    g.beam.endpoints.size(), e(0), e(1), e(2), e(3), sdH, std::abs(e(2)) / sdH);
        CHECK(finite(b));
        CHECK(std::abs(e(0)) < 1e-3);
        CHECK(std::abs(e(2)) < 2.0 * sdH);
    }
}

// ── 2b. the solver's gradient is the energy's: GnTrace's finite-difference check of every channel, on the cylinder ──
// (camera SDF form, camera ray form, and the LiDAR beam channel), at the returned state of an update started off the truth.
static void gradient_matches_energy()
{
    const Truth t{1.0, 2.0, 0.0, 0.8, 0.25};
    const Eigen::Vector3d cam(1.0, -0.5, 1.2), lid(1.0, -0.6, 0.4);
    for (int form = 0; form < 3; ++form)   // 0 SDF form, 1 ray form, 2 SDF form + rays
    {
        CountableBeliefParams p = base_params();
        p.prior_height_m = 0.70f; p.prior_height_std = 0.30f;
        p.prior_radius_m = 0.30f; p.prior_radius_std = 0.10f;
        p.camera_visibility = form == 1;
        p.gn_trace = 2;
        CountableFrame f;
        f.points = surface_points(t, cam, 12, 8, 30, 0.8);   // 0.8 of the visible arc: no grazing ray, where t is not smooth at the FD's step
        f.R.assign(f.points.size(), p.sigma_base_m * p.sigma_base_m);
        f.z_top_obs = float(t.z1);
        if (form == 1) { f.has_rays = true; f.cam_origin = cam.cast<float>(); }
        if (form == 2) f.beam = cast_rays(t, lid, 12, 6);
        set_latents(f, p, Eigen::Vector2f(1.0f, -0.5f));
        CylinderBelief b({1.03f, 1.96f, 0.75f, 0.28f}, p);
        b.update(f);
        // The analytic gradient is taken at the FLOAT state (θ is float: spacing 2.4e-7 at 2.0), the finite difference at its double
        // image, so the two differ by at most the curvature times that quantum, plus the difference's own truncation (1e-2 relative).
        constexpr double kQuantum = 2.4e-7;
        double worst = 0.0;   // |analytic - FD| in units of that allowance (< 1 passes)
        for (const auto& r : b.engine().dbg_gn_fd())
        {
            if (r.at != 1 or r.channel > 1) continue;
            const double allow = 1e-2 * std::max(std::abs(r.grad_an), std::abs(r.grad_fd4)) + 4.0 * r.curv_an * kQuantum + 1e-9;
            worst = std::max(worst, std::abs(r.grad_an - r.grad_fd4) / allow);
        }
        const char* name[] = {"camera SDF form", "camera ray form", "camera SDF + beam"};
        std::printf("  gradient check, %s: worst |analytic - FD| over the camera and LiDAR channels = %.2f of its allowance (%zu rows)\n", name[form],
                    worst, b.engine().dbg_gn_fd().size());
        CHECK(not b.engine().dbg_gn_fd().empty());
        CHECK(worst < 1.0);
    }
}

// ── 3. a frame with rays and no camera points ──
static void lidar_only_frame()
{
    const Truth t{1.0, 2.0, 0.0, 0.8, 0.25};
    CountableBeliefParams p = base_params();
    p.prior_height_m = 0.70f; p.prior_height_std = 0.30f;
    p.prior_radius_m = 0.30f; p.prior_radius_std = 0.10f;
    CountableFrame f;
    f.lidar_only = true;
    f.beam = cast_rays(t, Eigen::Vector3d(1.0, -0.6, 0.4), 20, 10);
    set_latents(f, p, Eigen::Vector2f(1.0f, -0.6f));
    CylinderBelief b({1.08f, 1.95f, 0.7f, 0.3f}, p);
    const double e0 = err(b, t).norm();
    bool ok = true;
    for (int k = 0; k < 10; ++k) { b.update(f); ok = ok and finite(b); }
    const Eigen::Vector4d e = err(b, t);
    std::printf("  lidar-only: |err| %.3e -> %.3e, err (cx, cy, H, r) = (%+.2e, %+.2e, %+.2e, %+.2e)\n", e0, e.norm(), e(0), e(1), e(2), e(3));
    CHECK(ok);
    CHECK(e.norm() < e0);
    // a frame with NEITHER points nor rays is a prediction, and does not divide by zero points
    CountableFrame empty;
    empty.lidar_only = true;
    set_latents(empty, p, Eigen::Vector2f(1.0f, -0.6f));
    CylinderBelief c({1.08f, 1.95f, 0.7f, 0.3f}, p);
    c.update(empty);
    CHECK(finite(c));
}

// ── 4. NI1's disc ──
static void ni_disc_penetration()
{
    // CylinderState is float: the separation and the radius are the floats' values (0.3f and 0.2f are not 0.3 and 0.2 in double), so the
    // expectation is 2r − sep computed from those, to 1e-9.
    const auto pen = [](float gap, double& expect)
    {
        const CylinderState a{1.0f, 1.0f, 0.8f, 0.2f}, b{1.0f + gap, 1.0f, 0.8f, 0.2f};
        expect = std::max(0.0, 2.0 * double(a.r) - (double(b.cx) - double(a.cx)));
        return rc::interp::penetration(ni_part(a, 0.0), ni_part(b, 0.0));
    };
    double e3 = 0.0, e5 = 0.0;
    const double p3 = pen(0.3f, e3), p5 = pen(0.5f, e5);
    std::printf("  ni disc: penetration at 0.3 m = %.12f (expect %.12f), at 0.5 m = %.12f\n", p3, e3, p5);
    CHECK(std::abs(p3 - e3) < 1e-9 and std::abs(p3 - 0.1) < 1e-6);
    CHECK(p5 == 0.0);
}

// ── 5. containment through the support function ──
static void containment_zero_inside()
{
    CountableBeliefParams p = base_params();
    const CylinderBelief b({2.0f, 2.0f, 0.8f, 0.2f}, p);
    CountableFrame f;
    f.room_polygon = {{0.0f, 0.0f}, {4.0f, 0.0f}, {4.0f, 4.0f}, {0.0f, 4.0f}};
    const double inside = b.containment_energy({2.0f, 0.3f, 0.8f, 0.2f}, f);      // r = 0.2 at 0.3 from the wall: 0.1 inside
    const double inside_far = b.containment_energy({2.0f, 2.0f, 0.8f, 0.2f}, f);
    const double crossing = b.containment_energy({2.0f, 0.1f, 0.8f, 0.2f}, f);     // the disc reaches 0.1 past the wall
    const double outside = b.containment_energy({2.0f, -0.5f, 0.8f, 0.2f}, f);     // the centre is outside the room
    std::printf("  containment: inside %.3e, centre of room %.3e, crossing %.3e, centre outside %.3e\n", inside, inside_far, crossing, outside);
    CHECK(inside == 0.0 and inside_far == 0.0);
    CHECK(crossing > 0.0);
    CHECK(outside > crossing);
    // the half-plane fallback (no polygon): a staged wall y = 0 facing +y
    CountableFrame h;
    h.wall.ok = true; h.wall.p = {0.0f, 0.0f}; h.wall.n = {0.0f, 1.0f};
    CHECK(b.containment_energy({2.0f, 0.3f, 0.8f, 0.2f}, h) == 0.0);
    CHECK(b.containment_energy({2.0f, 0.1f, 0.8f, 0.2f}, h) > 0.0);
}

int main()
{
    std::printf("cylinder_belief_test\n");
    converges_noise_free_floor();
    ray_form_camera();
    converges_resting_with_base_var();
    gradient_matches_energy();
    lidar_only_frame();
    ni_disc_penetration();
    containment_zero_inside();
    std::printf(bad ? "FAILED (%d)\n" : "OK\n", bad);
    return bad ? 1 : 0;
}
