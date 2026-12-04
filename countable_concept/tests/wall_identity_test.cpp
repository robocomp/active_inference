// wall_identity_test — the wall priors enter ONCE per physical wall (F1 round 6.3; review I2). The identity is geometric (same
// room, same facing, within 3σ in offset and angle on the lines' own σ), not room_concept's edge index: (1) the outline is
// renumbered between updates (edge 0 → 3 → 7 → 0) and the staged line jitters by 5 mm — the priors entered on the first update
// only; (2) the nearest wall alternates A → B → A → B (a box in a corner) — the priors entered on the first A and the first B
// only, never again (CW1 fix round 2: on the first update of each that converged, since an entry is committed only when absorbed).
// (3) WD1 fix round 2: the alternation of (2) with the parallel term ON (production), active since the "any face parallel" ruling.
// Run: ./wall_identity_test
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>
#include "countable_belief.h"

using namespace rc;
static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

static CountableBeliefParams params(bool parallel = true)
{
    CountableBeliefParams p;
    p.prior_footprint_m = 0.5f; p.prior_depth_m = 0.5f; p.prior_footprint_std = 0.06f; p.prior_height_m = 0.6f; p.prior_height_std = 0.1f;
    p.wall_flush_prior = 1.0f; p.room_axis_std = 3.0f * 0.017453293f; p.persistent = true;
    p.wall_standoff_m = 0.03f; p.wall_standoff_std_m = 0.02f;
    if (not parallel) p.wall_parallel_precision = 0.0f;
    return p;
}
static WallRef wall(float px, float py, float nx, float ny, int edge)
{
    WallRef w; w.ok = true; w.p = {px, py}; w.n = {nx, ny}; w.sigma_m = 0.02f; w.length_m = 3.0f; w.room = 1; w.edge = edge;
    return w;
}
static CountableFrame frame(const WallRef& w)
{
    CountableFrame f;
    for (int i = 0; i < 10; ++i) for (int j = 0; j < 8; ++j)      // the front face of a 0.5 box centred at (0.7, −0.28)
        f.points.emplace_back(0.45f + 0.5f * (i + 0.5f) / 10.0f, -0.53f, 0.6f * (j + 0.5f) / 8.0f);
    f.R.assign(f.points.size(), 0.03f * 0.03f);
    f.wall = w;
    f.room_axis_ok = true; f.room_axis = 0.0f;
    const float c2 = 0.0289f * 0.0289f;
    f.sig2_cam = {c2, c2, c2, c2, c2, 9e-4f}; f.sig2_L = f.sig2_cam;
    f.sigma_pose = Eigen::Vector3d(1e-8, 1e-8, 0.0).asDiagonal();
    f.rho_cam.fill(1.0f); f.rho_L.fill(1.0f); f.rho_chain = 1.0f;
    f.robot_xy = {0.7f, -2.5f};
    return f;
}

// WD1 fix round 1 / 2 (review I1; owner ruling 12-03 "any face parallel"): the alternation of (2) with the parallel term ON (the
// production configuration), AFTER (the fixture's derived σ_dir) or BASE-equivalent (σ_dir = 0, σ_off = σ_m: the W = 1 engine).
// Per update: entered, converged, the yaw and its reported σ; and the largest |φ̂|/σ_φ over the run.
struct Run { std::vector<int> entered, conv; std::vector<double> yaw, sd_yaw; double max_phi_z = 0.0; };
static Run alternate(bool base)
{
    WallRef A = wall(0.0f, 0.0f, 0.0f, -1.0f, 0), B = wall(1.0f, 0.0f, -1.0f, 0.0f, 1);
    if (base) for (WallRef* w : {&A, &B}) { w->sigma_off_m = w->sigma_m; w->sigma_dir_rad = 0.0f; }
    CountableBelief b(CountableBeliefState{0.7f, -0.28f, 0.6f, 0.5f, 0.5f, 0.0f}, params(/*parallel*/ true));
    b.set_room_interior(Eigen::Vector2f(0.0f, -3.0f));
    Run r;
    for (int k = 0; k < 6; ++k)
    {
        const WallRef& w = (k % 2) ? B : A;
        b.update(frame(w));
        r.entered.push_back(b.last_wall_entered() ? 1 : 0);
        r.conv.push_back(b.last_gn_converged() ? 1 : 0);
        r.yaw.push_back(b.state().yaw);
        r.sd_yaw.push_back(std::sqrt(double(b.covariance()(5, 5))));
        const double sd = base ? 0.0 : wall_prior_of(w).sigma_dir;   // φ belongs to the wall staged on this update
        if (sd > 0.0) r.max_phi_z = std::max(r.max_phi_z, std::abs(b.latent_mean()(CountableBelief::K - 1)) / sd);
    }
    return r;
}
static void print_run(const char* name, const Run& r)
{
    std::printf("  %s: entered", name);
    for (int e : r.entered) std::printf(" %d", e);
    std::printf("  converged");
    for (int c : r.conv) std::printf(" %d", c);
    std::printf("  yaw");
    for (double y : r.yaw) std::printf(" %+.4f", y);
    std::printf("  max |phi_hat|/sigma_phi %.2f\n", r.max_phi_z);
}

int main()
{
    std::printf("wall_identity_test (F1 round 6.3)\n");
    const WallRef A0 = wall(0.0f, 0.0f, 0.0f, -1.0f, 0);   // the wall behind the box (y = 0, room at y < 0)
    {   // (1) renumbering + 5 mm jitter
        CountableBelief b(CountableBeliefState{0.7f, -0.28f, 0.6f, 0.5f, 0.5f, 0.0f}, params());
        b.set_room_interior(Eigen::Vector2f(0.0f, -3.0f));
        std::vector<int> entered;
        int k = 0;
        for (const int edge : {0, 3, 7, 0, 5})
        {
            WallRef w = A0; w.edge = edge; w.p.y() += (k % 2 ? 0.005f : -0.005f);
            b.update(frame(w));
            entered.push_back(b.last_wall_entered() ? 1 : 0);
            ++k;
        }
        std::printf("  renumbered 0,3,7,0,5 (+-5 mm): entered %d %d %d %d %d\n", entered[0], entered[1], entered[2], entered[3], entered[4]);
        CHECK(entered == (std::vector<int>{1, 0, 0, 0, 0}));
    }
    {   // (2) alternation A → B → A → B (B: the side wall x = 1.0, room at x < 1)
        // WD1: this case runs with the parallel term OFF, so that it tests identity alone (kept, fix round 1). The production
        // configuration (parallel ON) is case (3), active since the owner's ruling of 12-03.
        const WallRef B = wall(1.0f, 0.0f, -1.0f, 0.0f, 1);
        CountableBelief b(CountableBeliefState{0.7f, -0.28f, 0.6f, 0.5f, 0.5f, 0.0f}, params(/*parallel*/ false));
        b.set_room_interior(Eigen::Vector2f(0.0f, -3.0f));
        std::vector<int> entered, conv;
        for (int k = 0; k < 6; ++k)
        {
            b.update(frame(k % 2 ? B : A0));
            entered.push_back(b.last_wall_entered() ? 1 : 0);
            conv.push_back(b.last_gn_converged() ? 1 : 0);
        }
        std::printf("  alternating A,B,A,B,A,B: entered %d %d %d %d %d %d  (GN converged %d %d %d %d %d %d)\n", entered[0], entered[1], entered[2],
                    entered[3], entered[4], entered[5], conv[0], conv[1], conv[2], conv[3], conv[4], conv[5]);
        // CW1 fix round 2 (N2): a wall's priors are recorded as entered only on an update that ABSORBED them (converged; an unconverged
        // update keeps P = P̄). So each physical wall enters exactly once, on its first converged update: A on the first A update that
        // converged, B on the first converged B update, and never again. (Here the B updates are side-on to B, where the parallel term
        // sits at its maximum — review M5, parked — and the first B updates cap.)
        std::vector<int> expect(6, 0);
        for (const int parity : {0, 1})
            for (int k = parity; k < 6; k += 2)
                if (conv[std::size_t(k)]) { expect[std::size_t(k)] = 1; break; }
        CHECK(entered == expect);
        CHECK(std::ranges::count(entered, 1) == 2);   // both walls DID enter, once each (catches "a wall never enters")
    }
    {   // (3) WD1 fix round 2 (review I1; owner ruling 12-03): the A → B → A alternation with the parallel term ON, ACTIVE. Before the
        // ruling the parallel residual was at its maximum on the side-on B wall: with the 2-D wall latent the energy along φ was concave
        // there (1/σ_φ² − λ_par = −λ_par/2), φ̂ ran to 58.7σ_φ, every B update capped and B never entered (fix round 1 record). With
        // the 90°-periodic term a side-on body is a minimum. Asserted on THIS run (stated before it): each wall enters once, on its first
        // converged update, and both enter; every update converges; φ̂ stays inside its prior's 3σ; the box is not turned (|yaw| ≤ 3σ_yaw:
        // the truth is yaw 0, back-on to A and side-on to B).
        const Run after = alternate(false), base = alternate(true);
        print_run("parallel ON, A,B,A,B,A,B, AFTER (sigma_dir derived)", after);
        print_run("parallel ON, A,B,A,B,A,B, sigma_dir = 0 (W = 1)    ", base);
        std::vector<int> expect(6, 0);
        for (const int parity : {0, 1})
            for (int k = parity; k < 6; k += 2)
                if (after.conv[std::size_t(k)]) { expect[std::size_t(k)] = 1; break; }
        CHECK(after.entered == expect);
        CHECK(std::ranges::count(after.entered, 1) == 2);
        CHECK(std::ranges::count(after.conv, 1) == 6);
        CHECK(after.max_phi_z <= 3.0);
        // the box's ORIENTATION (yaw mod π/2): the four-face mode prior (fix round 3) may relabel the square box's faces between the
        // A and the B updates (a quarter mode turn with w ↔ h, the same box); what must not happen is a physical turn
        for (std::size_t k = 0; k < after.yaw.size(); ++k) CHECK(std::abs(std::remainder(after.yaw[k], 0.5 * M_PI)) <= 3.0 * after.sd_yaw[k]);
    }
    std::printf(bad ? "wall_identity_test: %d FAILED\n" : "wall_identity_test: OK\n", bad);
    return bad != 0;
}
