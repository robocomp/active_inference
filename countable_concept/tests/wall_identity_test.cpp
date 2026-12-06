// wall_identity_test — the wall priors enter ONCE per physical wall (F1 round 6.3; review I2). The identity is geometric (same
// room, same facing, within 3σ in offset and angle on the lines' own σ), not room_concept's edge index: (1) the outline is
// renumbered between updates (edge 0 → 3 → 7 → 0) and the staged line jitters by 5 mm — the priors entered on the first update
// only; (2) the nearest wall alternates A → B → A → B (a box in a corner) — the priors entered on the first A and the first B
// only, never again (CW1 fix round 2: on the first update of each that converged, since an entry is committed only when absorbed).
// (3) the alternation of (2) in the PRODUCTION configuration (the four-face wall mode prior on): the faces may be relabelled between
// the A and B updates, but the box does not turn and its front always faces into the room from one of the two walls (WD3: the
// wall-parallel term is retired; (2) runs with the mode prior off so that it tests identity alone). WF1: (3) stages the room's outline,
// as production does (CW1), and asserts that every update converges (the known failure alternation_conv, review I7, fixed by WF1).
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

static CountableBeliefParams params(bool mode_prior = true)
{
    CountableBeliefParams p;
    p.prior_footprint_m = 0.5f; p.prior_depth_m = 0.5f; p.prior_footprint_std = 0.06f; p.prior_height_m = 0.6f; p.prior_height_std = 0.1f;
    p.wall_flush_prior = 1.0f; p.room_axis_std = 3.0f * 0.017453293f; p.persistent = true;
    p.wall_standoff_m = 0.03f; p.wall_standoff_std_m = 0.02f;
    if (not mode_prior) p.door_clearance_gain = 0.0f;   // the four-face wall mode prior off (WD1 fix round 3)
    return p;
}
static WallRef wall(float px, float py, float nx, float ny, int edge)
{
    WallRef w; w.ok = true; w.p = {px, py}; w.n = {nx, ny}; w.sigma_m = 0.02f; w.length_m = 3.0f; w.room = 1; w.edge = edge;
    return w;
}
static CountableFrame frame(const WallRef& w, bool outline = false)
{
    CountableFrame f;
    for (int i = 0; i < 10; ++i) for (int j = 0; j < 8; ++j)      // the front face of a 0.5 box centred at (0.7, −0.28)
        f.points.emplace_back(0.45f + 0.5f * (i + 0.5f) / 10.0f, -0.53f, 0.6f * (j + 0.5f) / 8.0f);
    f.R.assign(f.points.size(), 0.03f * 0.03f);
    f.wall = w;
    // WF1: the production staging carries the room's outline (CW1); A = edge 0 (y = 0), B = edge 1 (x = 1), the room [−3, 1] × [−3, 0].
    // Without it the attachment factor has no alternative support stated (its flagged attached-only limit, r = 1).
    if (outline) f.room_polygon = {{-3.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, -3.0f}, {-3.0f, -3.0f}};
    f.room_axis_ok = true; f.room_axis = 0.0f;
    const float c2 = 0.0289f * 0.0289f;
    f.sig2_cam = {c2, c2, c2, c2, c2, 9e-4f}; f.sig2_L = f.sig2_cam;
    f.sigma_pose = Eigen::Vector3d(1e-8, 1e-8, 0.0).asDiagonal();
    f.rho_cam.fill(1.0f); f.rho_L.fill(1.0f); f.rho_chain = 1.0f;
    f.robot_xy = {0.7f, -2.5f};
    return f;
}

// The alternation of (2) in the production configuration (the four-face mode prior on), AFTER (the fixture's derived σ_dir) or
// σ_dir = 0, σ_off = σ_m (the W = 1 engine).
// Per update: entered, converged, the yaw and its reported σ; and the largest |φ̂|/σ_φ over the run.
struct Run { std::vector<int> entered, conv; std::vector<double> yaw, sd_yaw; double max_phi_z = 0.0; };
static Run alternate(bool base)
{
    WallRef A = wall(0.0f, 0.0f, 0.0f, -1.0f, 0), B = wall(1.0f, 0.0f, -1.0f, 0.0f, 1);
    if (base) for (WallRef* w : {&A, &B}) { w->sigma_off_m = w->sigma_m; w->sigma_dir_rad = 0.0f; }
    CountableBelief b(CountableBeliefState{0.7f, -0.28f, 0.6f, 0.5f, 0.5f, 0.0f}, params(/*mode_prior*/ true));
    b.set_room_interior(Eigen::Vector2f(0.0f, -3.0f));
    Run r;
    for (int k = 0; k < 6; ++k)
    {
        const WallRef& w = (k % 2) ? B : A;
        b.update(frame(w, /*outline*/ true));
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

int main(int argc, char** argv)
{
    const bool kf_conv = argc > 2 and std::string(argv[1]) == "--known-failure" and std::string(argv[2]) == "alternation_conv";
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
        // This case runs with the four-face mode prior OFF, so that it tests identity alone (no relabels between the walls). The
        // production configuration is case (3). (Before WD3 it ran with the parallel term off, for review M5.)
        const WallRef B = wall(1.0f, 0.0f, -1.0f, 0.0f, 1);
        CountableBelief b(CountableBeliefState{0.7f, -0.28f, 0.6f, 0.5f, 0.5f, 0.0f}, params(/*mode_prior*/ false));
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
        // converged, B on the first converged B update, and never again.
        std::vector<int> expect(6, 0);
        for (const int parity : {0, 1})
            for (int k = parity; k < 6; k += 2)
                if (conv[std::size_t(k)]) { expect[std::size_t(k)] = 1; break; }
        CHECK(entered == expect);
        CHECK(std::ranges::count(entered, 1) == 2);   // both walls DID enter, once each (catches "a wall never enters")
    }
    {   // (3) the A → B → A alternation in the PRODUCTION configuration (the four-face mode prior on), ACTIVE. History: with the
        // parallel term at its side-on maximum φ̂ ran to 58.7σ_φ and B never entered (WD1 fix round 1); WD3 removed the term. Asserted on
        // THIS run (stated before it): each wall enters once, on its first converged update, and both enter; every update converges (the
        // known failure alternation_conv since WD3, review I7);
        // φ̂ stays inside its prior's 3σ; the BOX is not turned (yaw mod π/2 within 3σ_yaw: the truth is yaw 0, back-on to A, side-on
        // to B); and — the label, tightened after re-review 2 — the FRONT (door, local −Y) always faces into the room from one of the two
        // walls: max(front·n_A, front·n_B) > cos 45°, i.e. the back is against A or against B, never the front or a side against both.
        const Run after = alternate(false), base = alternate(true);
        print_run("production, A,B,A,B,A,B, AFTER (sigma_dir derived)", after);
        print_run("production, A,B,A,B,A,B, sigma_dir = 0 (W = 1)    ", base);
        std::vector<int> expect(6, 0);
        for (const int parity : {0, 1})
            for (int k = parity; k < 6; k += 2)
                if (after.conv[std::size_t(k)]) { expect[std::size_t(k)] = 1; break; }
        CHECK(after.entered == expect);
        CHECK(std::ranges::count(after.entered, 1) == 2);
        // WF1: "every update converges", the known failure alternation_conv (review I7, WD3) until WF1, is ACTIVE again: the first update
        // side-on to B capped because the stand-off acted through a side-on body's back centre (the face away from the room's interior);
        // the back is now the state's own +Y face and the attachment factor weighs the gap on B's segment, so nothing pulls the side.
        CHECK(std::ranges::count(after.conv, 1) == 6);
        (void)kf_conv;
        CHECK(after.max_phi_z <= 3.0);
        const Eigen::Vector2f nA(0.0f, -1.0f), nB(-1.0f, 0.0f);
        for (std::size_t k = 0; k < after.yaw.size(); ++k)
        {
            CHECK(std::abs(std::remainder(after.yaw[k], 0.5 * M_PI)) <= 3.0 * after.sd_yaw[k]);   // the box: not turned
            const Eigen::Vector2f front(float(std::sin(after.yaw[k])), float(-std::cos(after.yaw[k])));
            CHECK(std::max(front.dot(nA), front.dot(nB)) > std::cos(float(M_PI) / 4.0f));          // the label: back to A or to B
        }
    }
    std::printf(bad ? "wall_identity_test: %d FAILED\n" : "wall_identity_test: OK\n", bad);
    return bad != 0;
}
