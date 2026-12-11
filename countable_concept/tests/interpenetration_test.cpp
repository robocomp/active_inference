// interpenetration_test — NI1 task 1: the penetration of two unions of upright boxes and the profile term E = ½p²/(σ_s² + v)
// (countable_interpenetration.h). Every bound is exact geometry or a stated finite-difference rounding.
// Run: ./interpenetration_test MANIFEST_DIR
#include <clocale>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <string>
#include "countable_interpenetration.h"
#include "concept_manifest/shape_parts.h"
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <Eigen/Eigenvalues>
#include <vector>
#include "countable_belief.h"
#include "countable_belief_params.h"
#include "countable_config.h"
#include <genericworker.h>   // the test stub: the real ConfigLoader (manifest_stub/)
#include "beam_fixture.h"

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

using namespace rc::interp;
using Th = Eigen::Matrix<double, 6, 1>;
namespace parts = rc::ai::parts;
namespace mf = rc::manifest;

static Th theta(double cx, double cy, double H, double w, double h, double yaw) { Th t; t << cx, cy, H, w, h, yaw; return t; }

// A one-box class (solid = "parts", one row filling the body band).
static std::vector<mf::ShapePart> one_box_rows() { return {{"box", 0.f, 0.f, 1.f, 1.f, 0.f, 1.f}}; }
static parts::Table one_box(const std::vector<mf::ShapePart>& rows) { parts::Table T; T.parts = rows; T.solid_is_parts = true; return T; }

// The footprint separation of two boxes (the smallest footprint SAT overlap): the more negative the more separated.
static double footprint_overlap(const PartBox& a, const PartBox& b)
{
    PartBox a2 = a, b2 = b;
    a2.z0 = b2.z0 = 0.0; a2.z1 = b2.z1 = 1.0;   // drop the z axis
    return penetration(a2, b2);
}

// ── NI1 task 3: the term in the persistent engine (spec tests 1–5, persistent path) ──────────────────────────────────────────
// Each class's belief is built EXACTLY as the agent builds it: its own config through rc::load_countable_config (the class folder
// as cwd, under es_ES) and rc::countable_belief_params (UB1). The neighbour is a ForeignBox as CountableFitter::refresh_neighbours
// stages it: published pose, std, and its class's solid table (load_neighbour_solid). Every scene is a TRUE solid (solid_of at the
// truth θ): the camera points are its faces turned toward the camera on a 3 cm grid. The term on and off are the SAME build and
// data (set_interpenetration_for_test), so "off" is BASE.
namespace ni3
{
namespace beam = rc::ai::beam;
using rc::CountableBelief;
using rc::CountableBeliefParams;
using rc::CountableBeliefState;
using rc::CountableFrame;

inline CountableBeliefParams class_params(const std::string& cls, const std::string& rel)
{
    std::filesystem::current_path(std::filesystem::path(REPO_DIR) / (cls + "_concept"));
    ConfigLoader cl;
    cl.load(rel);
    const rc::CountableConfig c = rc::load_countable_config(cl);
    return rc::countable_belief_params(c, false, rc::test::test_beam_config());
}

inline Th theta_of(const CountableBeliefState& s) { return theta(s.cx, s.cy, s.H, s.w, s.h, s.yaw); }

// Points on the faces of the true solid turned toward the camera at `cam` (3 cm grid), none buried in another part. Vertical faces,
// and the top face of the topmost part (what a camera above the object's top sees of its top).
inline std::vector<Eigen::Vector3f> visible_faces(const std::vector<PartBox>& S, const Eigen::Vector3d& cam)
{
    double ztop = 0.0;
    for (const auto& b : S) ztop = std::max(ztop, b.z1);
    const auto buried = [&](const Eigen::Vector3d& q, std::size_t self)
    {
        for (std::size_t k = 0; k < S.size(); ++k)
        {
            if (k == self) continue;
            const auto& b = S[k];
            const Eigen::Vector2d d = q.head<2>() - b.c;
            const double lx = std::cos(b.yaw) * d.x() + std::sin(b.yaw) * d.y(), ly = -std::sin(b.yaw) * d.x() + std::cos(b.yaw) * d.y();
            if (std::abs(lx) < b.hw - 1e-3 and std::abs(ly) < b.hh - 1e-3 and q.z() > b.z0 + 1e-3 and q.z() < b.z1 - 1e-3) return true;
        }
        return false;
    };
    std::vector<Eigen::Vector3f> out;
    constexpr double g = 0.03;
    for (std::size_t k = 0; k < S.size(); ++k)
    {
        const auto& b = S[k];
        const Eigen::Vector2d ux(std::cos(b.yaw), std::sin(b.yaw)), uy(-std::sin(b.yaw), std::cos(b.yaw));
        const struct { Eigen::Vector2d n, along; double off, half; } faces[4] = {
            {ux, uy, b.hw, b.hh}, {-ux, uy, b.hw, b.hh}, {uy, ux, b.hh, b.hw}, {-uy, ux, b.hh, b.hw}};
        const int nz = std::max(2, int((b.z1 - b.z0) / g));
        for (const auto& f : faces)
        {
            const Eigen::Vector2d fc = b.c + f.off * f.n;
            if (not (f.n.dot(cam.head<2>() - fc) > 0.0)) continue;
            const int na = std::max(2, int(2.0 * f.half / g));
            for (int i = 0; i < na; ++i)
                for (int j = 0; j < nz; ++j)
                {
                    const Eigen::Vector2d xy = fc + (f.n * 2e-3) + f.along * (2.0 * f.half * ((i + 0.5) / na - 0.5));
                    const Eigen::Vector3d q(xy.x(), xy.y(), b.z0 + (b.z1 - b.z0) * (j + 0.5) / nz);
                    if (not buried(q, k)) out.push_back(q.cast<float>());
                }
        }
        if (b.z1 == ztop and cam.z() > ztop)
        {
            const int nx = std::max(2, int(2.0 * b.hw / g)), ny = std::max(2, int(2.0 * b.hh / g));
            for (int i = 0; i < nx; ++i)
                for (int j = 0; j < ny; ++j)
                {
                    const Eigen::Vector2d xy = b.c + ux * (2.0 * b.hw * ((i + 0.5) / nx - 0.5)) + uy * (2.0 * b.hh * ((j + 0.5) / ny - 0.5));
                    out.emplace_back(float(xy.x()), float(xy.y()), float(b.z1 + 2e-3));
                }
        }
    }
    return out;
}

// A parked persistent frame (the fixtures of chair_face_ranking_test / persistent_belief_test): the latents at the class floors,
// ρ = 1, the robot at the camera, no wall staged; `nb` the neighbours (the G3 foreign density AND the NI1 term read them).
inline CountableFrame parked_frame(const CountableBeliefParams& p, std::vector<Eigen::Vector3f> pts, float z_top,
                                   const Eigen::Vector2f& cam, std::vector<beam::ForeignBox> nb)
{
    CountableFrame f;
    f.points = std::move(pts);
    f.R.assign(f.points.size(), p.sigma_base_m * p.sigma_base_m);
    f.z_top_obs = z_top;
    const float pp = p.common_mode_pos_std * p.common_mode_pos_std, ss = p.common_mode_size_std * p.common_mode_size_std,
                yy = p.common_mode_yaw_std * p.common_mode_yaw_std;
    f.sig2_cam = {pp, pp, ss, ss, ss, yy};
    f.sig2_L   = {pp, pp, ss, ss, ss, yy};
    f.sigma_pose = Eigen::Vector3d(1e-4, 1e-4, 0.0).asDiagonal();
    f.rho_cam.fill(1.0f); f.rho_L.fill(1.0f); f.rho_chain = 1.0f;
    f.robot_xy = cam;
    f.camera_xy = cam;
    f.foreign_boxes = std::move(nb);
    f.mask_error_rate = 0.05;
    return f;
}

struct Run
{
    CountableBeliefState s;
    Eigen::Matrix<float, 6, 6> S;
    Eigen::MatrixXd P;
    double p_max = 0.0;    // the largest pair penetration of the fit against the neighbour, at the end
    bool all_converged = true;   // every update's GN reached its mode (else the engine reports the prior moment, not the Laplace P)
};

// The largest pair penetration between the belief's solid at its state and the neighbour's (the spec's p).
inline double max_penetration(const CountableBelief& b, const beam::ForeignBox& nb)
{
    const auto& s = b.state();
    const auto A = solid_of(theta_of(s), b.parts_table(), b.params().span().z0(double(s.H)));
    const auto B = solid_of(theta(nb.c.x(), nb.c.y(), double(nb.z0) + nb.H, nb.w, nb.h, nb.yaw), table_of(nb), nb.z0);
    double p = 0.0;
    for (const auto& x : A) for (const auto& y : B) p = std::max(p, penetration(x, y));
    return p;
}

inline Run run(const CountableBeliefParams& p, const CountableBeliefState& seed, const CountableFrame& f, int n, bool term)
{
    CountableBelief b(seed, p);
    b.set_room_interior(Eigen::Vector2f(0.0f, 0.0f));
    b.set_interpenetration_for_test(term);
    Run r;
    for (int k = 0; k < n; ++k)
    {
        b.update(f);
        r.all_converged = r.all_converged and b.last_gn_converged();
        if (std::getenv("NI_TRACE"))
            std::printf("      [%s] upd %2d cy %.4f h %.4f sd_cy %.4f jump_p %.3g gn %d conv %d p %.4f\n", term ? "on " : "off", k + 1,
                        b.state().cy, b.state().h, std::sqrt(b.covariance()(1, 1)), b.last_jump_p(), b.last_gn_iters(),
                        int(b.last_gn_converged()), f.foreign_boxes.empty() ? 0.0 : max_penetration(b, f.foreign_boxes[0]));
    }
    r.s = b.state();
    r.S = b.covariance();
    r.P = b.joint_covariance();
    for (const auto& nb : f.foreign_boxes) r.p_max = std::max(r.p_max, max_penetration(b, nb));
    return r;
}

inline bool bit_identical(const Run& a, const Run& b)
{
    return a.s.vec() == b.s.vec() and a.S == b.S and a.P.size() == b.P.size() and a.P == b.P;
}

// The table: the real table class's solid (its top slab over [top_under·H, H]), 1.2 × 0.8 m, H 0.75, at the origin, yaw 0 — the
// near edge at y = +0.4. Published std 1 cm on every DOF (rad on yaw) times `scale`.
inline beam::ForeignBox table(const std::string& dir, float scale = 1.0f)
{
    beam::ForeignBox tb;
    tb.c = {0.0f, 0.0f}; tb.H = 0.75f; tb.w = 1.2f; tb.h = 0.8f; tb.yaw = 0.0f; tb.z0 = 0.0f; tb.cls = "table"; tb.id = 42;
    tb.std = Eigen::Matrix<float, 6, 1>::Constant(0.01f * scale);
    tb.solid = load_neighbour_solid(dir + "/table.concept.toml");
    return tb;
}
}  // namespace ni3

static void belief_cases(const std::string& dir)
{
    using namespace ni3;
    std::printf("── NI1 task 3: the term in the persistent engine ──\n");
    const CountableBeliefParams chair_p = class_params("chair", "etc/countable.toml");
    CHECK(chair_p.non_interpenetration and chair_p.concept_class == "chair" and chair_p.persistent and chair_p.solid_parts);
    const double sig_s = chair_p.model_sigma_m;
    const beam::ForeignBox tb = table(dir);
    CHECK(tb.solid.known and ni_pair("chair", tb, std::span<const std::uint64_t>{}, tb.id));

    // The chair (its class mean: w = h 0.483, H 0.80, seat_top the class midpoint), yaw 0: its front (local −y) under the table, its
    // backrest (local y ∈ [0.384 h, 0.5 h]) on the far side of the table's near edge y = 0.4. Tucked: the backrest's table-side face
    // 5.5 mm outside the edge (cy = 0.22). The camera behind the chair (+y), 1.6 m out at 1.2 m height.
    const float tw = 0.483f, th = 0.483f, tH = 0.80f, tcy = 0.22f;
    const CountableBeliefState truth{0.0f, tcy, tH, tw, th, 0.0f};
    const Eigen::Vector3d cam(0.0, tcy + 1.6, 1.2);
    const Eigen::Vector2f cam2 = cam.head<2>().cast<float>();
    const auto chair_solid = solid_of(theta_of(truth), chair_p.parts_table(), 0.0);
    const auto clean = visible_faces(chair_solid, cam);
    {   // the scene's premise: the true chair and the table are apart (tucked, not touching)
        double p = 0.0;
        for (const auto& x : chair_solid)
            for (const auto& y : solid_of(theta(0, 0, 0.75, 1.2, 0.8, 0), table_of(tb), 0.0)) p = std::max(p, penetration(x, y));
        CHECK(p == 0.0);
    }
    // The contamination (Task 0: the chair's mask took in the table top): the table top's points over the chair's width, from the
    // backrest's front face 1 cm to 11 cm into the table (z = the top surface 0.75), as dense as the chair's own points.
    std::vector<Eigen::Vector3f> dirty = clean;
    for (int i = 0; i < 48; ++i)          // 1 cm grid over the chair's width (480 points beside its 432 clean ones)
        for (int j = 0; j < 10; ++j)
            dirty.emplace_back(-0.235f + 0.01f * i, 0.395f - 0.01f * j, 0.752f);

    constexpr int kUpdates = 20;
    // R7: the pulled-out cases START from the straddling configuration (the live drift path): the belief seeded with its backrest
    // 2.45 cm across the table's near edge (cy 0.19), the data the dirty cloud of the true, tucked chair.
    const CountableBeliefState straddle{0.0f, 0.19f, tH, tw, th, 0.0f};
    // (1) engine_tucked_chair_unmoved: the clean cloud, the term on and off — bit for bit
    {
        const CountableFrame f = parked_frame(chair_p, clean, tH, cam2, {tb});
        const Run off = run(chair_p, truth, f, kUpdates, false), on = run(chair_p, truth, f, kUpdates, true);
        std::printf("  (1) tucked chair: cy %.4f h %.4f p %.4g | on cy %.4f h %.4f p %.4g\n", off.s.cy, off.s.h, off.p_max, on.s.cy, on.s.h,
                    on.p_max);
        CHECK(off.p_max == 0.0);          // the fit never cut into the table: the term was 0 at the end
        CHECK(bit_identical(on, off));
    }
    // (2) engine_chair_pulled_out (R7: the straddling configuration, the live drift path): the dirty cloud
    {
        const CountableFrame f = parked_frame(chair_p, dirty, tH, cam2, {tb});
        const Run off = run(chair_p, straddle, f, kUpdates, false), on = run(chair_p, straddle, f, kUpdates, true);
        const double scx = std::sqrt(double(on.S(0, 0))), scy = std::sqrt(double(on.S(1, 1)));
        std::printf("  (2) pulled-out chair: OFF cx %.4f cy %.4f h %.4f p %.4f | ON cx %.4f cy %.4f h %.4f p %.4f (3σ_s %.3f) "
                    "σ(cx,cy) %.4f %.4f\n", off.s.cx, off.s.cy, off.s.h, off.p_max, on.s.cx, on.s.cy, on.s.h, on.p_max, 3.0 * sig_s, scx, scy);
        CHECK(off.p_max > 0.0);                          // RED without the term: the fitted backrest crosses the slab
        CHECK(off.all_converged and on.all_converged);   // a mode, so the reported σ below is the fit's Laplace marginal
        CHECK(on.p_max <= 3.0 * sig_s);                  // the term's own scale
        CHECK(std::abs(double(on.s.cx) - double(truth.cx)) <= 2.0 * scx);
        CHECK(std::abs(double(on.s.cy) - double(truth.cy)) <= 2.0 * scy);
    }
    // (3) engine_soft_in_table_std (R10: softness is a property of CONFLICT; orderings only, no numeric bounds)
    //  (i) one update from the straddling start on the dirty cloud (whose chair data agree with "outside"): the push |θ_on − θ_off| on
    //      (cx, cy) is strictly decreasing in the table's std — the less certain neighbour pushes less per update (re-applied, every
    //      std converges to the data's answer, so only the rate can depend on it);
    //  (ii) conflict equilibrium (R11: the constraint wins at equilibrium, as for walls; softness governs the per-update compromise
    //      (i), not the end state): the chair's clean observations from a truth that STRADDLES the edge (cy 0.19: the data say
    //      "inside"), run to convergence (every GN converged, and 3·kUpdates updates leave p where kUpdates left it). For every table std
    //      the converged p is within tol_sigma·σ_cy, an UPPER bound of the engine's own GN stop tolerance in metres. The stop rule
    //      (persistent_engine.h:1341, |d0_k| < tol_sigma·√P_kk, tol_sigma = CountableBeliefParams::gn_tol_sigma, set at
    //      countable_belief.cpp:1472) bounds the remaining undamped STEP, here on cy, the DOF p moves one for one; its √P_kk is the
    //      linearisation's σ with the term's channel included, never above the reported σ_cy used here.
    {
        double prev = std::numeric_limits<double>::infinity();
        for (const float k : {0.5f, 1.0f, 2.0f, 4.0f})
        {
            const CountableFrame f = parked_frame(chair_p, dirty, tH, cam2, {table(dir, k)});
            const Run off = run(chair_p, straddle, f, 1, false), on = run(chair_p, straddle, f, 1, true);
            const double push = std::hypot(double(on.s.cx) - double(off.s.cx), double(on.s.cy) - double(off.s.cy));
            std::printf("  (3i) table std ×%.1f: one-update push %.5f m, p on %.4f\n", k, push, on.p_max);
            CHECK(on.all_converged);
            CHECK(push < prev);
            prev = push;
        }
        const auto straddle_pts = visible_faces(solid_of(theta_of(straddle), chair_p.parts_table(), 0.0), cam);
        for (const float k : {0.5f, 1.0f, 2.0f, 4.0f})
        {
            const CountableFrame f = parked_frame(chair_p, straddle_pts, tH, cam2, {table(dir, k)});
            const Run on = run(chair_p, straddle, f, kUpdates, true), on3 = run(chair_p, straddle, f, 3 * kUpdates, true);
            std::printf("  (3ii) table std ×%.1f: residual p %.6g (after %d: %.6g), cy %.4f, stop tolerance %.4g m\n", k, on.p_max, 3 * kUpdates, on3.p_max, on.s.cy, chair_p.gn_tol_sigma * std::sqrt(double(on.S(1, 1))));
            const double tol_m = chair_p.gn_tol_sigma * std::sqrt(double(on.S(1, 1)));
            CHECK(on.all_converged and on3.all_converged and std::abs(on3.p_max - on.p_max) <= tol_m);
            CHECK(on.p_max <= tol_m);
        }
    }
    // (4) engine_not_in_covariance (R3) — BY CONSTRUCTION, not by a run. The brief's numeric form needs "the term-off mean path for
    // both runs"; the only hook that pins the mean path, gn_reject_all_for_test, leaves every update UNCONVERGED, and an unconverged
    // update reports the prior moment P̄ + (θ̂ − θ̄)(θ̂ − θ̄)ᵀ (persistent_engine.h, F1 round 9 b) which reads no channel at all: P on == P
    // off there for ANY term, so that comparison would pass vacuously (measured: max |ΔP| = 0 with the term active, E 1.34). The
    // code path instead: the term lives only in CountableEngineModel::accumulate_containment (countable_belief.cpp), which the engine
    // calls in build() AFTER n_info is fixed, appending its channel past chans_info(); P_ = joint_cov(P̄, chans_info(), θ-only) (Step 4)
    // never reads it. The static_assert below pins that the countable model still has that hook (it would otherwise switch off).
    static_assert(rc::ai::engine::PersistentEngine<rc::CountableEngineModel>::kContainment);
    // (5) engine_unrelated_untouched: pairs the term tests (ni_pair true) whose solids never meet — bit for bit on and off
    {   // a nightstand beside a bed, 2 cm gap: the bed 1.75 × 2.1 × 0.65 at the origin (its x-edge at 0.875), the nightstand 0.51 to
        // its right, its front seen from 1.6 m
        const CountableBeliefParams ns_p = class_params("nightstand", "etc/config.toml");
        beam::ForeignBox bed;
        bed.c = {0.0f, 0.0f}; bed.H = 0.65f; bed.w = 1.75f; bed.h = 2.1f; bed.yaw = 0.0f; bed.cls = "bed"; bed.id = 7;
        bed.std = Eigen::Matrix<float, 6, 1>::Constant(0.01f);
        bed.solid = load_neighbour_solid(dir + "/bed.concept.toml");
        CHECK(bed.solid.known and ni_pair(ns_p.concept_class, bed, std::span<const std::uint64_t>{}, bed.id));
        const CountableBeliefState ns{0.875f + 0.02f + 0.255f, 0.6f, 0.62f, 0.51f, 0.51f, 0.0f};
        const Eigen::Vector3d ncam(ns.cx, ns.cy - 1.6f, 1.2);
        const auto pts = visible_faces(solid_of(theta_of(ns), ns_p.parts_table(), 0.0), ncam);
        const CountableFrame f = parked_frame(ns_p, pts, ns.H, ncam.head<2>().cast<float>(), {bed});
        const Run off = run(ns_p, ns, f, kUpdates, false), on = run(ns_p, ns, f, kUpdates, true);
        std::printf("  (5a) nightstand beside bed: cx %.4f w %.4f p %.4g, bit-identical %d\n", on.s.cx, on.s.w, on.p_max, int(bit_identical(on, off)));
        CHECK(on.p_max == 0.0);
        CHECK(bit_identical(on, off));
    }
    {   // a hood over a worktop: the hood's body hangs [H − 0.50, H] at H 2.05, the worktop's solid a box to 0.90 under it
        const CountableBeliefParams hd_p = class_params("hood", "etc/countable.toml");
        CHECK(hd_p.span().hangs());
        beam::ForeignBox wt;
        wt.c = {0.0f, 0.0f}; wt.H = 0.90f; wt.w = 1.2f; wt.h = 0.6f; wt.yaw = 0.0f; wt.cls = "worktop"; wt.id = 9;
        wt.std = Eigen::Matrix<float, 6, 1>::Constant(0.01f);
        wt.solid.known = true;   // a solid = "box" class: the whole fitted box
        CHECK(ni_pair(hd_p.concept_class, wt, std::span<const std::uint64_t>{}, wt.id));
        const CountableBeliefState hd{0.0f, 0.05f, 2.05f, 0.90f, 0.50f, 0.0f};
        const Eigen::Vector3d hcam(0.0, -1.6, 1.2);
        const auto pts = visible_faces(solid_of(theta_of(hd), hd_p.parts_table(), hd_p.span().z0(2.05)), hcam);
        const CountableFrame f = parked_frame(hd_p, pts, hd.H, hcam.head<2>().cast<float>(), {wt});
        const Run off = run(hd_p, hd, f, kUpdates, false), on = run(hd_p, hd, f, kUpdates, true);
        std::printf("  (5b) hood over worktop: H %.4f p %.4g, bit-identical %d\n", on.s.H, on.p_max, int(bit_identical(on, off)));
        CHECK(on.p_max == 0.0);
        CHECK(bit_identical(on, off));
    }
}

int main(int argc, char** argv)
{
    std::setlocale(LC_ALL, "");
    const std::string dir = argc > 1 ? argv[1] : "../../../common/concept_manifest";
    const auto chair_rows = mf::load_shape_parts(dir + "/chair.concept.toml");
    // the chair's seat_top proportion: seat top at 0.45 of a 0.85 chair
    const std::vector<double> q{0.45 / 0.85};
    parts::Table chair; chair.parts = chair_rows; chair.solid_is_parts = true; chair.q = q; chair.n_q = 1;
    const auto top_rows = std::vector<mf::ShapePart>{{"top", 0.f, 0.f, 1.f, 1.f, 0.70f / 0.73f, 1.f}};
    const parts::Table top = one_box(top_rows);   // top 1.2 x 0.8 at z [0.70, 0.73]: H 0.73, z0 0
    const Th top_th = theta(0, 0, 0.73, 1.2, 0.8, 0);
    const Th std0 = Th::Zero();
    const double sig = 0.02;

    // solid_of: the chair is six solid boxes with seat top 0.45 and back top 0.85
    {
        const auto S = solid_of(theta(0, 0, 0.85, 0.5, 0.465, 0), chair, 0.0);
        CHECK(S.size() == 6);
        double zmax = 0, seat_top = 0;
        for (const auto& b : S) { zmax = std::max(zmax, b.z1); if (b.z0 > 0.2) seat_top = std::max(seat_top, b.z1); }
        CHECK(std::abs(zmax - 0.85) < 1e-6);
        CHECK(S.size() == 6 and std::abs(S[0].z1 - 0.45) < 1e-6);
        (void)seat_top;
    }
    // a region row is not solid
    {
        auto rows = one_box_rows(); rows.push_back({"base", 0.f, 0.f, 1.f, 1.f, 0.f, 0.5f, -1, -1, 0.f, 0.f, true});
        CHECK(solid_of(theta(0, 0, 1, 1, 1, 0), one_box(rows), 0.0).size() == 1);
    }

    // tucked_chair_zero: the backrest outside the top's footprint, the seat under it
    {
        const Term t = interpenetration_term(theta(0, 0.23, 0.85, 0.5, 0.465, 0), chair, 0.0, top_th, std0, top, 0.0, sig);
        CHECK(t.E == 0.0);
        CHECK(t.grad.isZero(0));
        CHECK(t.hess_gn.isZero(0));
    }
    // chair_through_top: the same chair centred under the top's centre
    {
        const Th own = theta(0, 0, 0.85, 0.5, 0.465, 0);
        const Term t = interpenetration_term(own, chair, 0.0, top_th, std0, top, 0.0, sig);
        CHECK(t.E > 0.0);
        // FINDING (R5 applied, see the report): the backrest vs the top has z depth min(0.85-0.70, 0.73-0.45) = 0.15, x depth 0.85 and
        // y depth 0.027 + 0.4 - 0.2055 = 0.2215 (the top CONTAINS the backrest's footprint, so its depth is the way out through the
        // top's far edge, not 0.054). z (0.15) is still the smallest axis: p does not depend on cx, cy there.
        // R7: z-only is the profile's correct answer here (moving the backrest top 0.15 is cheaper than the footprint 0.22)
        CHECK(t.grad(0) == 0.0 and t.grad(1) == 0.0 and t.grad(2) != 0.0);
    }
    // chair_through_top, the drift path (Task 0): the backrest STRADDLES the top's edge y = 0.4 (its centre on the edge), so the
    // footprint depth on the edge normal (0.027) is the smallest of the five axes and one GN step on (cx, cy) moves it out
    {
        const Th own = theta(0, 0.4 - 0.442 * 0.465, 0.85, 0.5, 0.465, 0);
        const Term t = interpenetration_term(own, chair, 0.0, top_th, std0, top, 0.0, sig);
        CHECK(t.E > 0.0);
        const Eigen::Matrix2d Hxy = t.hess_gn.topLeftCorner<2, 2>();
        const Eigen::Vector2d g = t.grad.head<2>();
        CHECK(g.norm() > 0.0 and g(1) < 0.0);   // E falls as the chair moves +y, out across the edge
        // hess is rank 1 (only the edge-normal axis): the ridge gives the minimum-norm Newton step
        const Eigen::Vector2d step = -(Hxy + 1e-9 * Eigen::Matrix2d::Identity()).ldlt().solve(g);
        Th moved = own; moved.head<2>() += step;
        const auto B = solid_of(top_th, top, 0.0);
        auto sep = [&](const Th& th) { return footprint_overlap(solid_of(th, chair, 0.0)[1], B[0]); };   // the backrest
        CHECK(sep(own) > 0.0 and sep(moved) < sep(own));
        CHECK(step(1) > 0.0);   // out across the edge
    }
    // the same through a THICK slab (z [0.46, 0.84]): the footprint axis is the minimum, so p depends on cx, cy and one GN step
    // on (cx, cy) increases the footprint separation
    {
        const auto rows = std::vector<mf::ShapePart>{{"slab", 0.f, 0.f, 1.f, 1.f, 0.46f / 0.84f, 1.f}};
        const parts::Table slab = one_box(rows);
        const Th sth = theta(0, 0, 0.84, 1.2, 0.8, 0);
        const Th own = theta(0.1, 0.0, 0.85, 0.5, 0.465, 0);
        const Term t = interpenetration_term(own, chair, 0.0, sth, std0, slab, 0.0, sig);
        CHECK(t.E > 0.0);
        const Eigen::Matrix2d Hxy = t.hess_gn.topLeftCorner<2, 2>();
        const Eigen::Vector2d g = t.grad.head<2>();
        CHECK(g.norm() > 0.0);
        // the back-rest/slab pair alone is rank 1 in (cx,cy): a tiny ridge makes the step defined (the minimum-norm step)
        const Eigen::Vector2d step = -(Hxy + 1e-9 * Eigen::Matrix2d::Identity()).ldlt().solve(g);
        Th moved = own; moved.head<2>() += step;
        const auto A0 = solid_of(own, chair, 0.0), A1 = solid_of(moved, chair, 0.0);
        const auto B = solid_of(sth, slab, 0.0);
        double s0 = 0, s1 = 0;
        for (const auto& a : A0) s0 += footprint_overlap(a, B[0]) > 0 and penetration(a, B[0]) > 0 ? footprint_overlap(a, B[0]) : 0.0;
        for (const auto& a : A1) s1 += footprint_overlap(a, B[0]) > 0 and penetration(a, B[0]) > 0 ? footprint_overlap(a, B[0]) : 0.0;
        CHECK(s1 < s0);
    }

    // contained_interval_depth (R5): the depth is the separating translation, not the intersection length
    {
        CHECK(std::abs(axis_depth(0.45, 0.85, 0.70, 0.73) - 0.15) < 1e-12);
        CHECK(std::abs(axis_depth(0.70, 0.73, 0.45, 0.85) - 0.15) < 1e-12);
        CHECK(axis_depth(0.0, 1.0, 1.0, 2.0) == 0.0 and axis_depth(0.0, 1.0, 1.5, 2.0) == 0.0);
        // boxes with a huge footprint overlap: z is the only small axis
        const PartBox a{{0, 0}, 0.0, 5.0, 5.0, 0.45, 0.85}, b{{0, 0}, 0.0, 5.0, 5.0, 0.70, 0.73};
        CHECK(std::abs(penetration(a, b) - 0.15) < 1e-12);
    }
    // rotated_pairs: symmetric in a<->b and continuous in yaw
    {
        const double yaws[] = {0.0, std::numbers::pi / 4, std::numbers::pi / 2};
        double jump = 0.0;
        for (double ya : yaws)
            for (double yb : yaws)
            {
                const PartBox a{{0.0, 0.0}, ya, 0.4, 0.25, 0.0, 1.0}, b{{0.3, 0.2}, yb, 0.35, 0.15, 0.2, 0.9};
                const double p = penetration(a, b);
                CHECK(p > 0.0);
                CHECK(std::abs(p - penetration(b, a)) < 1e-12);
                for (double e : {1e-6, 1e-9})
                {
                    PartBox a2 = a; a2.yaw += e;
                    PartBox b2 = b; b2.yaw -= e;
                    const double j = std::max(std::abs(penetration(a2, b) - p), std::abs(penetration(a, b2) - p));
                    // Lipschitz: every axis overlap moves by at most (ra + rb + |d|)·e <= 4 m·e per rad (a jump would not shrink with e)
                    CHECK(j < 4.0 * e);
                    jump = std::max(jump, j);
                }
            }
        CHECK(jump < 4e-6);
        // apart on one axis: zero; touching: zero
        CHECK(penetration({{0, 0}, 0.3, 0.5, 0.5, 0, 1}, {{3, 0}, 0.0, 0.5, 0.5, 0, 1}) == 0.0);
        CHECK(penetration({{0, 0}, 0.0, 0.5, 0.5, 0, 1}, {{1, 0}, 0.0, 0.5, 0.5, 0, 1}) == 0.0);
    }

    // partial_std: only the neighbour's position is uncertain
    {
        Th s = Th::Zero(); s(0) = s(1) = 0.05;
        const Term t = interpenetration_term(theta(0, 0, 0.85, 0.5, 0.465, 0), chair, 0.0, top_th, s, top, 0.0, sig);
        CHECK(std::isfinite(t.E) and t.grad.allFinite() and t.hess_gn.allFinite() and t.E > 0.0);
    }

    // hanging_over_base: a hood over [1.99, 2.28] above a worktop over [0.02, 0.76]
    {
        const auto rows = one_box_rows();
        const parts::Table T = one_box(rows);
        const Term t = interpenetration_term(theta(0, 0, 2.28, 0.6, 0.5, 0), T, 1.99, theta(0, 0, 0.76, 0.6, 0.5, 0), std0, T, 0.02, sig);
        CHECK(t.E == 0.0);
    }

    // soft_in_sigma: E strictly decreasing in s, no step
    {
        Th base; base << 0.05, 0.05, 0.02, 0.02, 0.02, 0.05;
        const Th own = theta(0, 0, 0.85, 0.5, 0.465, 0);
        double prev = std::numeric_limits<double>::infinity();
        for (double s : {0.0, 0.5, 1.0, 2.0, 4.0})
        {
            const Term t = interpenetration_term(own, chair, 0.0, top_th, s * base, top, 0.0, sig);
            CHECK(t.E > 0.0 and t.E < prev);
            prev = t.E;
        }
        // no step: a tiny s changes E by a tiny amount
        const double e0 = interpenetration_term(own, chair, 0.0, top_th, 0.0 * base, top, 0.0, sig).E;
        const double e1 = interpenetration_term(own, chair, 0.0, top_th, 1e-9 * base, top, 0.0, sig).E;
        CHECK(std::abs(e1 - e0) < 1e-9 * e0);
    }

    // the gradient equals an independent finite difference of the pair sum (v = 0): grad = Σ p ∂p/∂θ / σ_s²
    {
        const Th own = theta(0.1, 0.0, 0.85, 0.5, 0.465, 0.2);
        const auto rows = std::vector<mf::ShapePart>{{"slab", 0.f, 0.f, 1.f, 1.f, 0.46f / 0.84f, 1.f}};
        const parts::Table slab = one_box(rows);
        const Th sth = theta(0, 0, 0.84, 1.2, 0.8, 0);
        const Term t = interpenetration_term(own, chair, 0.0, sth, std0, slab, 0.0, sig);
        const auto B = solid_of(sth, slab, 0.0);
        auto E_of = [&](const Th& th)   // ½ Σ p²/σ² (p > 0)
        {
            double e = 0;
            for (const auto& a : solid_of(th, chair, 0.0)) { const double p = penetration(a, B[0]); e += 0.5 * p * p / (sig * sig); }
            return e;
        };
        for (int k = 0; k < 6; ++k)
        {
            Th up = own, dn = own; up(k) += 1e-5; dn(k) -= 1e-5;
            const double fd = (E_of(up) - E_of(dn)) / 2e-5;
            CHECK(std::abs(fd - t.grad(k)) <= 1e-6 * std::max(1.0, std::abs(fd)));
        }
    }

    // solid = "box" (no parts, or parts rows that are not the solid): one box over [z0, H]
    {
        auto rows = one_box_rows(); rows.push_back({"leg", 0.3f, 0.3f, 0.1f, 0.1f, 0.f, 0.5f});
        parts::Table T; T.parts = rows; T.solid_is_parts = false;
        const auto S = solid_of(theta(1, 2, 0.9, 0.6, 0.4, 0.3), T, 0.2);
        CHECK(S.size() == 1);
        CHECK(S.size() == 1 and S[0].c.isApprox(Eigen::Vector2d(1, 2), 1e-14) and S[0].yaw == 0.3);
        CHECK(S.size() == 1 and std::abs(S[0].hw - 0.3) < 1e-14 and std::abs(S[0].hh - 0.2) < 1e-14);
        CHECK(S.size() == 1 and S[0].z0 == 0.2 and S[0].z1 == 0.9);
    }
    // the back panel: an extra box over the ABSOLUTE height [0, panel_h_m] at local y = h/2 - t/2, whatever the body band
    // (a hanging class, z0 = 1.99, must not drag it up to its own band)
    {
        parts::Table T; T.solid_is_parts = false; T.panel_h_m = 1.0f; T.panel_t_m = 0.1f;
        const Th th = theta(1, 2, 2.28, 0.6, 0.4, 0.3);
        const auto S = solid_of(th, T, 1.99);
        CHECK(S.size() == 2);
        if (S.size() == 2)
        {
            CHECK(S[0].z0 == 1.99 and S[0].z1 == 2.28);
            const Eigen::Vector2d want = Eigen::Vector2d(1, 2) + Eigen::Vector2d(-std::sin(0.3), std::cos(0.3)) * (0.5 * 0.4 - 0.5 * double(0.1f));   // t is float
            CHECK(S[1].c.isApprox(want, 1e-12) and S[1].yaw == 0.3);
            CHECK(std::abs(S[1].hw - 0.3) < 1e-14 and std::abs(S[1].hh - 0.05) < 1e-7);   // t is float
            CHECK(S[1].z0 == 0.0 and std::abs(S[1].z1 - 1.0) < 1e-7);
        }
    }
    // the Jacobians against an ANALYTIC derivative of the active SAT axis (non-kink): own plate 2 x 2 at yaw 0.1, a 0.3 x 0.3 box
    // (yaw 0) just inside its +y face. The smallest axis is the plate's own y: p = hh_a + rb - s n.d, n = (-sin ya, cos ya),
    // rb = hw_b|sin ya| + hh_b cos ya, s = sign(n.d), d = c_b - c_a.
    {
        const double ya = 0.1, sy = std::sin(ya), cy = std::cos(ya);
        const Th own = theta(0.0, 0.0, 1.0, 2.0, 2.0, ya), nbt = theta(0.0, 1.1, 1.0, 0.3, 0.3, 0.0);
        const auto rows = one_box_rows();
        const parts::Table T = one_box(rows);
        const Eigen::Vector2d n(-sy, cy), d(nbt(0) - own(0), nbt(1) - own(1)), n_dyaw(-cy, -sy);
        const double s = n.dot(d) > 0 ? 1.0 : -1.0, hwb = 0.15, hhb = 0.15;
        const double p = 1.0 + hwb * sy + hhb * cy - s * n.dot(d);
        CHECK(std::abs(penetration(solid_of(own, T, 0.0)[0], solid_of(nbt, T, 0.0)[0]) - p) < 1e-12);   // the axis is the active one
        Th dpo = Th::Zero(), dpn = Th::Zero();
        dpo(0) = s * n(0); dpo(1) = s * n(1); dpo(4) = 0.5;
        dpo(5) = hwb * cy - hhb * sy - s * n_dyaw.dot(d);
        dpn(0) = -s * n(0); dpn(1) = -s * n(1); dpn(3) = 0.5 * sy; dpn(4) = 0.5 * cy;
        dpn(5) = -hwb * cy + hhb * sy;
        // own: grad = p dp/σ², hess = dp dpᵀ/σ² (v = 0)
        const Term t0 = interpenetration_term(own, T, 0.0, nbt, Th::Zero(), T, 0.0, sig);
        CHECK(std::abs(t0.E - 0.5 * p * p / (sig * sig)) <= 1e-9 * t0.E);
        for (int k = 0; k < 6; ++k)
            CHECK(std::abs(t0.grad(k) - p * dpo(k) / (sig * sig)) <= 1e-6 * std::max(1.0, std::abs(p * dpo(k) / (sig * sig))));
        CHECK((t0.hess_gn - dpo * dpo.transpose() / (sig * sig)).norm() <= 1e-6 * (dpo * dpo.transpose() / (sig * sig)).norm());
        // neighbour (R9): the yaw error is PROFILED, the other five go into v₋ᵧ to first order. With sd(5) = 0 the term is the
        // first-order form exactly: v = Σ_{k<5}(∂p/∂θ_nb,k · std_k)², read back from E = ½p²/(σ²+v).
        Th sd; sd << 0.05, 0.05, 0.02, 0.02, 0.02, 0.0;
        const double v = (dpn.array() * sd.array()).square().sum();
        CHECK(v > 0.0);
        const Term t1 = interpenetration_term(own, T, 0.0, nbt, sd, T, 0.0, sig);
        CHECK(t1.delta == 0.0);
        CHECK(std::abs(t1.E - 0.5 * p * p / (sig * sig + v)) <= 1e-6 * t1.E);
        for (int k = 0; k < 6; ++k)
            CHECK(std::abs(t1.grad(k) - p * dpo(k) / (sig * sig + v)) <= 1e-6 * std::max(1.0, std::abs(p * dpo(k) / (sig * sig + v))));
        // with the yaw std 0.05: E = min_δ J(δ) — no grid point of the derived bracket |δ| ≤ σ_y√(2J(0)) beats the term's δ*, and δ*
        // is a local minimum. At δ* the term is the outer one with yaw_nb + δ* held fixed (the envelope theorem; v₋ᵧ fixed as CW1 holds
        // v): the same analytic SAT axis at the relative yaw Δ = ya − δ*, p = 1 + hw_b|sin Δ| + hh_b cos Δ − s n·d, v₋ᵧ over five DOF.
        sd(5) = 0.05;
        const Term t2 = interpenetration_term(own, T, 0.0, nbt, sd, T, 0.0, sig);
        const auto J = [&](double dl) { return profile_objective(own, T, 0.0, nbt, sd, T, 0.0, sig, dl); };
        const double Bk = sd(5) * std::sqrt(2.0 * J(0.0));
        double Jgrid = J(0.0);
        for (int i = 0; i <= 20000; ++i) Jgrid = std::min(Jgrid, J(-Bk + 2.0 * Bk * i / 20000.0));
        std::printf("  profiled yaw: J(0) %.6g, E %.6g at delta* %.4g, grid min %.6g\n", J(0.0), t2.E, t2.delta, Jgrid);
        CHECK(t2.E <= Jgrid * (1.0 + 1e-12) and t2.E < J(0.0) and t2.delta != 0.0);
        CHECK(J(t2.delta + 1e-7) >= t2.E and J(t2.delta - 1e-7) >= t2.E);
        {
            const double D = ya - t2.delta, sD = std::sin(D), cD = std::cos(D);
            const double pD = 1.0 + hwb * std::abs(sD) + hhb * cD - s * n.dot(d);
            Th dpoD = dpo, dpnD = dpn;
            dpoD(5) = hwb * (sD > 0 ? cD : -cD) - hhb * sD - s * n_dyaw.dot(d);
            dpnD(3) = 0.5 * std::abs(sD); dpnD(4) = 0.5 * cD; dpnD(5) = 0.0;   // yaw: profiled, not in v
            const double vm = (dpnD.head<5>().array() * sd.head<5>().array()).square().sum();
            const double Eout = 0.5 * pD * pD / (sig * sig + vm) + 0.5 * t2.delta * t2.delta / (sd(5) * sd(5));
            CHECK(std::abs(t2.E - Eout) <= 1e-6 * t2.E);
            for (int k = 0; k < 6; ++k)
                CHECK(std::abs(t2.grad(k) - pD * dpoD(k) / (sig * sig + vm)) <= 1e-6 * std::max(1.0, std::abs(pD * dpoD(k) / (sig * sig + vm))));
        }
    }

    // yaw_kink_profiled (R9): a slab (w 0.48 along x, depth 0.10, z [0.5, 0.8]) straddling a top's +y edge (top 1.2 × 0.8, z [0.70,
    // 0.75]), both at yaw 0. Exact |·|: p = (0.45 − cy) + 0.24|sin Δ| + …, a V-kink at Δ = 0. The neighbour's yaw error profiled:
    //  · aligned CONTACT (cy 0.45: p = 0 at δ = 0) ⇒ E == 0 and grad == 0 exactly (no clearance push);
    //  · a small violation (cy 0.44): E(yaw_own) is C¹ across Δ̄ = 0 for σ_y > 0 — the one-sided slopes' gap closes linearly in the step
    //    (right − left = 2h·E''(0) + O(h³), so halving h halves it), where the exact form keeps a fixed gap — and E → the exact form as
    //    σ_y → 0 (0 ≤ E_exact − E_σ, decreasing over {1e-1, 1e-2, 1e-3}: the inner min includes δ = 0), taken at Δ̄ = 0.02, off the kink
    //    (AT the kink the inner objective ½λ(p₀ + c|δ|)² + ½δ²/σ_y² is smallest at δ = 0, so E_σ = E_exact there exactly).
    {
        const std::vector<mf::ShapePart> slab_rows{{"slab", 0.f, 0.f, 1.f, 1.f, 0.f, 1.f}};
        const std::vector<mf::ShapePart> tt_rows{{"top", 0.f, 0.f, 1.f, 1.f, float(0.70 / 0.75), 1.f}};
        const parts::Table slab = one_box(slab_rows), tt = one_box(tt_rows);
        const Th nbt = theta(0, 0, 0.75, 1.2, 0.8, 0);
        const auto term_at = [&](double cy, double dl, double sy)
        {
            Th sd = Th::Constant(0.01); sd(5) = sy;
            return interpenetration_term(theta(0, cy, 0.8, 0.48, 0.10, dl), slab, 0.5, nbt, sd, tt, 0.0, sig);
        };
        for (const double sy : {0.0, 1e-1, 1e-2})
        {
            const Term c = term_at(0.45, 0.0, sy);
            CHECK(c.E == 0.0 and c.grad.isZero(0.0) and c.hess_gn.isZero(0.0));
        }
        const auto gap = [&](double sy, double h)
        {
            const auto E = [&](double dl) { return term_at(0.44, dl, sy).E; };
            return std::abs((E(2 * h) - E(0)) / (2 * h) - (E(0) - E(-2 * h)) / (2 * h));
        };
        const double h = 1e-4;
        const double g_exact = gap(0.0, h), g_exact2 = gap(0.0, 0.5 * h);
        CHECK(g_exact > 0.0 and g_exact2 > 0.75 * g_exact);   // the kink: the gap does not close with the step (C¹ would halve it)
        for (const double sy : {1e-1, 1e-2})
        {
            const double g1 = gap(sy, h * sy), g2 = gap(sy, 0.5 * h * sy);
            std::printf("  yaw_kink_profiled sigma %.0e: slope gap %.3g at h, %.3g at h/2 (exact %.3g)\n", sy, g1, g2, g_exact);
            CHECK(g1 < g_exact and g2 <= 0.5 * g1 * (1.0 + 1e-3) + 1e-9);            // C¹: the gap is O(h)
        }
        CHECK(term_at(0.44, 0.0, 1e-1).E == term_at(0.44, 0.0, 0.0).E);
        const double e_exact = term_at(0.44, 0.02, 0.0).E;
        double prev = std::numeric_limits<double>::infinity();
        for (const double sy : {1e-1, 1e-2, 1e-3})
        {
            const double e = e_exact - term_at(0.44, 0.02, sy).E;
            CHECK(e >= 0.0 and e < prev);
            prev = e;
        }
    }

    // yaw_grad_on_kink (task-3 review fix 1): the profiled δ* lands ON the relative-yaw kink (the inner min aligns the boxes), where the
    // envelope theorem fails for the own yaw. The term's grad₅ is the profile's own slope: it must equal the central difference of E (the
    // inner min re-solved) on both sides of the kink and on it, at sub-σ_y relative yaw — the reviewer's scene: a 0.5 × 0.5 box at
    // (0.05, 0) against a 1.2 × 0.8 box at (0, 0.6) (5 cm overlap), std 0.02, σ_y 0.05, σ_s 0.03. Fix 2: (b)–(d) below.
    {
        const parts::Table Tb{};   // solid = "box": the whole fitted box
        const Th nbt = theta(0.0, 0.6, 0.75, 1.2, 0.8, 0.0);
        Th sd = Th::Constant(0.02); sd(5) = 0.05;
        for (const double y0 : {-0.01, -0.002, 0.0, 0.002, 0.01, 0.05})
        {
            const Th th = theta(0.05, 0.0, 0.9, 0.5, 0.5, y0);
            const Term t = interpenetration_term(th, Tb, 0.0, nbt, sd, Tb, 0.0, 0.03);
            const double hk = 1e-4;   // its own step, not the term's (1e-5): an independent difference of the same C¹ profile
            Th up = th, dn = th; up(5) += hk; dn(5) -= hk;
            const double fd = (interpenetration_term(up, Tb, 0.0, nbt, sd, Tb, 0.0, 0.03).E - interpenetration_term(dn, Tb, 0.0, nbt, sd, Tb, 0.0, 0.03).E) / (2.0 * hk);
            std::printf("  yaw_grad_on_kink yaw %+.3f: delta* %+.4f grad5 %+.6f FD(E) %+.6f hess55 %.4g\n", y0, t.delta, t.grad(5), fd, t.hess_gn(5, 5));
            CHECK(t.E > 0.0 and std::abs(t.grad(5) - fd) <= 1e-6 * std::max(1.0, std::abs(fd)));
            // (b) variable projection: hess_gn = JᵀJ, grad = Jᵀr of the profiled residuals (m = 2 here: one pair + δ*/σ_y, J of full row
            // rank), so the term's own GN step predicts a drop of ½gᵀH⁺g = ½rᵀJ(JᵀJ)⁺Jᵀr = ½|r|² = E EXACTLY — the old rank-1 yaw
            // block predicted 2E. The identity is exact in arithmetic; the tolerance is floating point through H's conditioning on its
            // range, 64·ε_mach·κ (κ over the eigenvalues the decomposition keeps), printed.
            const auto cod = t.hess_gn.completeOrthogonalDecomposition();
            const Th step = -cod.solve(t.grad);
            const double drop = -(t.grad.dot(step) + 0.5 * step.dot(t.hess_gn * step));
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> es(t.hess_gn);
            const auto ev = es.eigenvalues();   // ascending
            const double kappa = ev(5) / ev(6 - cod.rank());
            const double tol = 64.0 * std::numeric_limits<double>::epsilon() * kappa;
            std::printf("    GN predicted drop %.10g vs E %.10g (rank %ld, kappa %.3g, tol %.2g)\n", drop, t.E, long(cod.rank()), kappa, tol);
            CHECK(t.hess_gn.isApprox(t.hess_gn.transpose(), 0.0) and ev(0) >= -tol * ev(5));
            CHECK(std::abs(drop - t.E) <= tol * t.E);
            CHECK(t.hess_gn.row(5).head<5>().cwiseAbs().maxCoeff() > 0.0);   // the yaw is coupled to the translation it moves
        }
        // (d) the inner min by brute force at one configuration on the kink and one off it: no point of a dense grid on the derived
        // bracket |δ| ≤ σ_y√(2J(0)) beats the term's E.
        for (const double y0 : {0.002, 0.05})
        {
            const Th th = theta(0.05, 0.0, 0.9, 0.5, 0.5, y0);
            const Term t = interpenetration_term(th, Tb, 0.0, nbt, sd, Tb, 0.0, 0.03);
            const auto J = [&](double dl) { return profile_objective(th, Tb, 0.0, nbt, sd, Tb, 0.0, 0.03, dl); };
            const double Bk = sd(5) * std::sqrt(2.0 * J(0.0));
            double Jgrid = J(0.0);
            for (int i = 0; i <= 200000; ++i) Jgrid = std::min(Jgrid, J(-Bk + 2.0 * Bk * i / 200000.0));
            std::printf("  inner min yaw %.3f: E %.12g grid min %.12g\n", y0, t.E, Jgrid);
            CHECK(t.E <= Jgrid);
        }
        // (c) the curvature stays bounded at contact onset: overlap ε → 0 (cy = −0.05 + ε, the faces meeting at ε = 0), on the kink
        // (yaw 0) and off it. The residuals are Lipschitz, so hess_gn₅₅ must not grow as ε shrinks (an ordering over ε), and stays
        // within the value at a 1 mm overlap. (The rank-1 g²/2E form grew as 1/ε: 0.35, 7.9, 671, 6.6e4.)
        for (const double y0 : {0.0, 0.003})
        {
            std::vector<double> h55;
            for (const double eps : {1e-3, 1e-6, 1e-7, 1e-8, 1e-9})
            {
                const Term t = interpenetration_term(theta(0.05, -0.05 + eps, 0.9, 0.5, 0.5, y0), Tb, 0.0, nbt, sd, Tb, 0.0, 0.03);
                std::printf("  onset yaw %.3f overlap %.0e: E %.3g hess55 %.17g\n", y0, eps, t.E, t.hess_gn(5, 5));
                CHECK(t.E > 0.0 and std::isfinite(t.hess_gn(5, 5)));
                h55.push_back(t.hess_gn(5, 5));
            }
            // on the kink the column averages a shrinking penetrated side: strictly non-growing as ε shrinks. Off it (yaw 0.003) the inner
            // min rotates the boxes clear (E plateaus at ½δ*²/σ_y²) and hess55 is FLAT in ε to the yaw column's difference error (≈ 1e-6
            // relative, printed) — an ordering there would test that noise, so the bound asserted is the 1 mm value's, for every ε.
            if (y0 == 0.0)
                for (std::size_t i = 2; i < h55.size(); ++i) CHECK(h55[i] <= h55[i - 1]);
            for (std::size_t i = 1; i < h55.size(); ++i) CHECK(h55[i] <= h55.front());
        }
    }

    // ── NI1 task 2: the neighbour's solid reaches the frame ──
    {
        namespace beam = rc::ai::beam;
        // neighbour_solid_from_manifest: a table at a known θ yields exactly one solid part (the top), z0 = top_under·H, z1 = H
        beam::ForeignBox tb;
        tb.c = {1.0f, 2.0f}; tb.H = 0.75f; tb.w = 1.2f; tb.h = 0.8f; tb.yaw = 0.3f; tb.cls = "table";
        tb.solid = load_neighbour_solid(dir + "/table.concept.toml");
        CHECK(tb.solid.known);
        const auto props = mf::load_shape_proportions(dir + "/table.concept.toml");
        CHECK(props.size() == 1);
        const double top_under = 0.5 * (double(props[0].lo) + double(props[0].hi));
        const auto bx = solid_of(theta(1.0, 2.0, 0.75, 1.2, 0.8, 0.3), table_of(tb), 0.0);
        CHECK(bx.size() == 1);
        if (bx.size() == 1)
        {
            CHECK(std::abs(bx[0].z0 - top_under * 0.75) < 1e-6 and std::abs(bx[0].z1 - 0.75) < 1e-12);
            CHECK(std::abs(bx[0].hw - 0.6) < 1e-12 and std::abs(bx[0].hh - 0.4) < 1e-12 and bx[0].yaw == 0.3);
        }
        // a manifest that does not exist: unknown, inert
        CHECK(not load_neighbour_solid(dir + "/no_such_class.concept.toml").known);
        // same_class_skipped / support_pair_skipped / an unknown solid is inert
        beam::ForeignBox ch = tb; ch.cls = "chair";
        const std::vector<std::uint64_t> sup{7, 9};
        CHECK(ni_pair("chair", tb, sup, 3));          // a table against a chair: a pair
        CHECK(not ni_pair("chair", ch, sup, 3));      // same class
        CHECK(not ni_pair("chair", tb, sup, 9));      // a support
        CHECK(ni_pair("chair", tb, std::span<const std::uint64_t>{}, 9));
        beam::ForeignBox unk = tb; unk.solid = {};
        CHECK(not ni_pair("chair", unk, sup, 3));     // an old dump / no manifest
    }

    belief_cases(std::filesystem::absolute(dir).string());   // absolute: the class loader changes the cwd   // NI1 task 3: the term in the persistent engine

    std::printf(bad ? "FAILED: %d\n" : "interpenetration_test: all pass\n", bad);
    return bad ? 1 : 0;
}
