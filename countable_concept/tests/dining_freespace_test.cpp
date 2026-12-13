// dining_freespace_test — the dining-set misfit (owner 12-13; diagnosis 12-12 "table failures" item 3), on a SYNTHETIC dining set
// rendered by ray casting, through the table's and the chair's OWN loaded configurations and the persistent belief, as the agent
// builds them (rc::countable_belief_params).
//
// Live (tourDN, 12-13): the dining table's far face grew along the grazing line of sight onto CHAIR_0's backrest — 0.61 m and 1.00 m
// off TABLE_ROUND, and CHAIR_0 itself pushed 0.88 m. The table's own support cloud at its re-birth (tourDNw_p2, 347 points dumped by
// the agent) had 38 points (11 %) on the chairs: the table's YOLO mask bleeds onto the chair behind it. Two model faults let that
// bleed move the far face: (1) the camera term was ONE-SIDED — the table's predicted pixels its mask does not cover never pushed
// back (no free-space term); (2) the neighbour's share of a mask point was a constant ε = MaskPixelErrorRate (0.118 for the table)
// everywhere, also where the chair is the front-most surface at that pixel.
//
// The scene: a 1.20 × 0.80 table (H 0.75, top 4 cm, four legs) and a chair behind its far edge (the chair class model's own parts, backrest to 0.95);
// the camera on the near side at grazing elevation. Every pixel is ray cast (first hit). The table's MASK = the pixels the table
// owns, dilated by D px onto the CHAIR only (a mask that bleeds onto its neighbour), D the smallest dilation at which the chair's
// share of the mask reaches the measured 11 %. Camera points = the mask's pixels at a 3 px stride, deprojected at their true depth
// (the bled ones land on the chair). The chair is the table's neighbour (its published box, std 2 cm / 0.05 rad).
//
// Both scenes run at 2.4 m and at 4.3 m (the range of the table's re-birth in tourDNw_p2), each in four modes: the old model (no staged
// input: the pre-fix path, bit for bit), the complement only, the per-pixel ownership only, and both (the fix).
// Checks (the 3.29 is χ²₁(0.999), tb1_table_test's rule):
//   dining, fixed:   the far face's error within 3.29 of its posterior σ, and every θ component within 3.29 σ of the truth.
//                    RED on the old model at 4.3 m: far face +0.75 m, z +15.5 (the live 0.6–1.0 m).
//   clean table:     no chair, no bleed — the fixed estimate within 3.29 σ of the truth per component. NOT "unchanged": the old
//                    model is itself off on a clean table at grazing range (far face +0.24 m, h z +4.7 at 4.3 m: the one-sided camera
//                    term), so the fix moves it, onto the truth; the old run's z is printed.
//   chair alone:     a chair (the class model's own parts) — the term moves no θ component by more than the estimator's own σ, and
//                    the fixed estimate is within 3.29 σ of the truth.
// Run: LANG=es_ES.UTF-8 ./dining_freespace_test
#include <algorithm>
#include <array>
#include <clocale>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <vector>
#include "countable_belief.h"
#include "countable_belief_params.h"
#include "countable_config.h"
#include "countable_mask_complement.h"
#include <genericworker.h>
#include "beam_fixture.h"

#ifndef REPO_DIR
#error "REPO_DIR must name the repository root"
#endif
static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

static rc::CountableConfig config_of(const char* agent)
{
    const auto cwd = std::filesystem::current_path();
    std::filesystem::current_path(std::filesystem::path(REPO_DIR) / agent);
    ConfigLoader cl;
    cl.load("etc/countable.toml");
    const rc::CountableConfig c = rc::load_countable_config(cl);
    std::filesystem::current_path(cwd);
    return c;
}

// ── The scene ───────────────────────────────────────────────────────────────────────────────────────────────────────────────
enum Owner : unsigned char { kNone = 0, kTable = 1, kChair = 2 };
struct ABox { Eigen::Vector3f lo, hi; Owner who; };

static std::vector<ABox> table_boxes()
{
    std::vector<ABox> b;
    b.push_back({{-0.60f, -0.40f, 0.71f}, {0.60f, 0.40f, 0.75f}, kTable});   // top
    for (const float sx : {-1.0f, 1.0f})
        for (const float sy : {-1.0f, 1.0f})
        {
            const float x = sx * 0.50f, y = sy * 0.30f;
            b.push_back({{x - 0.03f, y - 0.03f, 0.0f}, {x + 0.03f, y + 0.03f, 0.71f}, kTable});
        }
    return b;
}
// The chair is the CLASS MODEL's own solid (chair.concept.toml's [[shape.part]] rows at H 0.95, w = h = 0.44 and the seat_top proportion's
// mean 0.588), so the chair-alone check measures the term, not a mismatch between this rendering and the class's shape.
static std::vector<ABox> chair_boxes(float cy)
{
    constexpr float H = 0.95f, W = 0.44f, D = 0.44f, st = 0.588f;
    const auto part = [&](float xf, float yf, float wf, float hf, float z0, float z1)
    {
        return ABox{{xf * W - 0.5f * wf * W, cy + yf * D - 0.5f * hf * D, z0}, {xf * W + 0.5f * wf * W, cy + yf * D + 0.5f * hf * D, z1}, kChair};
    };
    std::vector<ABox> b;
    b.push_back(part(0.0f, -0.058f, 1.0f, 0.884f, (st - 0.066f) * H, st * H));   // seat
    b.push_back(part(0.0f, 0.442f, 1.0f, 0.116f, st * H, H));                     // backrest (the side away from the table)
    for (const float sx : {-1.0f, 1.0f})
        for (const float sy : {-1.0f, 1.0f})
            b.push_back(part(sx * 0.4585f, sy * 0.4585f, 0.083f, 0.083f, 0.0f, (st - 0.066f) * H));
    return b;
}

struct Camera
{
    Eigen::Vector3f o, fwd, right, down;
    float f = 700.0f, cx = 640.0f, cy = 360.0f;
    int W = 1280, H = 720;
    static Camera looking(const Eigen::Vector3f& o, const Eigen::Vector3f& target)
    {
        Camera c; c.o = o;
        c.fwd = (target - o).normalized();
        c.right = c.fwd.cross(Eigen::Vector3f::UnitZ()).normalized();
        c.down = c.fwd.cross(c.right);
        return c;
    }
    std::optional<Eigen::Vector3f> project(const Eigen::Vector3f& x) const
    {
        const Eigen::Vector3f v = x - o;
        const float z = v.dot(fwd);
        if (not (z > 1e-3f)) return std::nullopt;
        const float col = cx + f * v.dot(right) / z, row = cy + f * v.dot(down) / z;
        if (col < 0.0f or row < 0.0f or col > float(W - 1) or row > float(H - 1)) return std::nullopt;
        return Eigen::Vector3f(col, row, z);
    }
    Eigen::Vector3f ray(int col, int row) const
    {
        return (fwd + (float(col) - cx) / f * right + (float(row) - cy) / f * down).normalized();
    }
};

static float hit(const ABox& b, const Eigen::Vector3f& o, const Eigen::Vector3f& u)
{
    float t0 = 0.0f, t1 = 1e9f;
    for (int k = 0; k < 3; ++k)
    {
        if (u[k] == 0.0f) { if (o[k] < b.lo[k] or o[k] > b.hi[k]) return -1.0f; continue; }
        float a = (b.lo[k] - o[k]) / u[k], c = (b.hi[k] - o[k]) / u[k];
        if (a > c) std::swap(a, c);
        t0 = std::max(t0, a); t1 = std::min(t1, c);
        if (t0 > t1) return -1.0f;
    }
    return t0 > 0.0f ? t0 : -1.0f;
}

// One rendered view: the owner and the 3-D point of every pixel (floor hits own nothing).
struct Render { std::vector<Owner> who; std::vector<Eigen::Vector3f> pt; };
static Render render(const Camera& cam, const std::vector<ABox>& boxes)
{
    Render r; r.who.assign(std::size_t(cam.W * cam.H), kNone); r.pt.assign(r.who.size(), Eigen::Vector3f::Zero());
    for (int row = 0; row < cam.H; ++row)
        for (int col = 0; col < cam.W; ++col)
        {
            const Eigen::Vector3f u = cam.ray(col, row);
            float best = u.z() < 0.0f ? -cam.o.z() / u.z() : 1e9f;   // the floor
            Owner w = kNone;
            for (const auto& b : boxes) { const float t = hit(b, cam.o, u); if (t > 0.0f and t < best) { best = t; w = b.who; } }
            const std::size_t i = std::size_t(row * cam.W + col);
            r.who[i] = w; r.pt[i] = cam.o + best * u;
        }
    return r;
}

// Felzenszwalb's 1-D squared EDT, and the 2-D one by rows then columns: distance (px) to the nearest pixel with on = true.
static void edt1(const std::vector<float>& f, std::vector<float>& d, int n)
{
    std::vector<int> v(static_cast<std::size_t>(n)); std::vector<float> z(static_cast<std::size_t>(n + 1));
    int k = 0; v[0] = 0; z[0] = -1e20f; z[1] = 1e20f;
    for (int q = 1; q < n; ++q)
    {
        float s;
        while (true)
        {
            s = ((f[std::size_t(q)] + float(q * q)) - (f[std::size_t(v[std::size_t(k)])] + float(v[std::size_t(k)] * v[std::size_t(k)])))
                / float(2 * q - 2 * v[std::size_t(k)]);
            if (s <= z[std::size_t(k)]) { --k; continue; }
            break;
        }
        ++k; v[std::size_t(k)] = q; z[std::size_t(k)] = s; z[std::size_t(k + 1)] = 1e20f;
    }
    k = 0;
    for (int q = 0; q < n; ++q)
    {
        while (z[std::size_t(k + 1)] < float(q)) ++k;
        const float dq = float(q - v[std::size_t(k)]);
        d[std::size_t(q)] = dq * dq + f[std::size_t(v[std::size_t(k)])];
    }
}
static std::vector<float> edt(const std::vector<bool>& on, int W, int H)
{
    std::vector<float> g(on.size());
    for (std::size_t i = 0; i < on.size(); ++i) g[i] = on[i] ? 0.0f : 1e20f;
    std::vector<float> f(std::size_t(std::max(W, H))), d(f.size());
    for (int x = 0; x < W; ++x)
    {
        for (int y = 0; y < H; ++y) f[std::size_t(y)] = g[std::size_t(y * W + x)];
        edt1(f, d, H);
        for (int y = 0; y < H; ++y) g[std::size_t(y * W + x)] = d[std::size_t(y)];
    }
    for (int y = 0; y < H; ++y)
    {
        for (int x = 0; x < W; ++x) f[std::size_t(x)] = g[std::size_t(y * W + x)];
        edt1(f, d, W);
        for (int x = 0; x < W; ++x) g[std::size_t(y * W + x)] = std::sqrt(d[std::size_t(x)]);
    }
    return g;
}

// The mask of `self`, bled by `bleed_px` onto `other`'s pixels; its signed distance raster (+ inside, pixel centres at ±½ like
// MaskMembership); its camera points (3 px stride) and the image area each stands for.
struct Mask
{
    std::vector<bool> in;
    std::vector<float> sd;
    std::vector<Eigen::Vector3f> pts;
    double px_per_point = 0.0;
    double other_share = 0.0;
    int W = 0, H = 0;
    float signed_px(float col, float row) const
    {
        const float c = std::clamp(col, 0.0f, float(W - 1)), r = std::clamp(row, 0.0f, float(H - 1));
        const int c0 = std::min(int(c), W - 2), r0 = std::min(int(r), H - 2);
        const float a = c - float(c0), b = r - float(r0);
        const auto at = [&](int x, int y) { return sd[std::size_t(y * W + x)]; };
        return (1 - a) * (1 - b) * at(c0, r0) + a * (1 - b) * at(c0 + 1, r0) + (1 - a) * b * at(c0, r0 + 1) + a * b * at(c0 + 1, r0 + 1);
    }
};
static Mask make_mask(const Camera& cam, const Render& rd, Owner self, Owner other, int bleed_px)
{
    Mask m; m.W = cam.W; m.H = cam.H;
    std::vector<bool> own(rd.who.size());
    for (std::size_t i = 0; i < own.size(); ++i) own[i] = rd.who[i] == self;
    const std::vector<float> d_own = edt(own, cam.W, cam.H);
    m.in.assign(own.size(), false);
    std::size_t n_in = 0, n_other = 0;
    for (std::size_t i = 0; i < own.size(); ++i)
    {
        m.in[i] = own[i] or (rd.who[i] == other and d_own[i] <= float(bleed_px));
        n_in += m.in[i]; n_other += m.in[i] and not own[i];
    }
    m.other_share = n_in ? double(n_other) / double(n_in) : 0.0;
    const std::vector<float> d_in = edt(m.in, cam.W, cam.H);
    std::vector<bool> out(m.in.size()); for (std::size_t i = 0; i < out.size(); ++i) out[i] = not m.in[i];
    const std::vector<float> d_out = edt(out, cam.W, cam.H);
    m.sd.resize(m.in.size());
    for (std::size_t i = 0; i < m.in.size(); ++i) m.sd[i] = m.in[i] ? d_out[i] - 0.5f : -(d_in[i] - 0.5f);
    for (int row = 0; row < cam.H; row += 3)
        for (int col = 0; col < cam.W; col += 3)
            if (const std::size_t i = std::size_t(row * cam.W + col); m.in[i]) m.pts.push_back(rd.pt[i]);
    m.px_per_point = m.pts.empty() ? 0.0 : double(n_in) / double(m.pts.size());
    return m;
}

// ── The belief ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
struct Run { rc::CountableBeliefState s; Eigen::Matrix<float, 6, 6> P; };
constexpr int kOld = 0, kComplement = 1, kOwnership = 2, kBoth = 3;   // which of the two terms the frames stage

static Run run(const rc::CountableConfig& c, const rc::CountableBeliefState& seed, const Mask& m, const Camera& cam,
               const std::vector<rc::ai::beam::ForeignBox>& nbs, int fix)
{
    const rc::CountableBeliefParams p = rc::countable_belief_params(c, /*have_room_geometry*/ false, rc::test::test_beam_config());
    rc::CountableFrame f;
    f.points = m.pts;
    f.R.assign(f.points.size(), p.sigma_base_m * p.sigma_base_m);
    float top = 0.0f; for (const auto& q : f.points) top = std::max(top, q.z());
    f.z_top_obs = top;
    const float pp = p.common_mode_pos_std * p.common_mode_pos_std, ss = p.common_mode_size_std * p.common_mode_size_std,
                yy = p.common_mode_yaw_std * p.common_mode_yaw_std;
    f.sig2_cam = {pp, pp, ss, ss, ss, yy};
    f.sig2_L = f.sig2_cam;
    f.sigma_pose = Eigen::Vector3d(1e-4, 1e-4, 0.0).asDiagonal();
    f.rho_cam.fill(1.0f); f.rho_L.fill(1.0f); f.rho_chain = 1.0f;
    f.robot_xy = cam.o.head<2>();
    if (p.camera_visibility) { f.cam_origin = cam.o; f.has_rays = true; }   // the fitter's staging (TB1)
    f.foreign_boxes = nbs;
    f.mask_error_rate = c.mask_pixel_error_rate;
    if (fix & kOwnership) f.view_cam = cam.o;   // per-pixel neighbour ownership: the points' rays
    if (fix & kComplement)
    {
        rc::complement::MaskComplement mc;
        mc.origin = cam.o;
        mc.project = [&cam](const Eigen::Vector3f& x) { return cam.project(x); };
        mc.signed_px = [&m](float col, float row) { return m.signed_px(col, row); };
        mc.f_px = cam.f; mc.stride_px = 1.0f;
        mc.sigma_range_m = c.existence_sensor_sigma_m;
        mc.eps = c.mask_pixel_error_rate;
        mc.px_per_point = m.px_per_point;
        mc.occluders.floor = false;
        mc.occluders.neighbours = nbs;
        f.complement = mc;
    }
    rc::CountableBelief b(seed, p);
    for (int k = 0; k < 30; ++k) b.update(f);
    return {b.state(), b.covariance()};
}

static void print(const char* name, const Run& r)
{
    const auto& s = r.s;
    std::printf("%-26s cx %+.3f cy %+.3f H %.3f w %.3f h %.3f yaw %+.3f | sd %.3f %.3f %.3f %.3f %.3f %.3f\n", name, s.cx, s.cy, s.H, s.w,
                s.h, s.yaw, std::sqrt(r.P(0, 0)), std::sqrt(r.P(1, 1)), std::sqrt(r.P(2, 2)), std::sqrt(r.P(3, 3)), std::sqrt(r.P(4, 4)),
                std::sqrt(r.P(5, 5)));
}

// The far face (+y, away from the camera) on the estimate's c2v sheet: its error against the truth `y_far` and its posterior σ.
static std::pair<double, double> far_face(const Run& r, double y_far)
{
    const bool swapped = std::abs(std::remainder(double(r.s.yaw), M_PI)) > 0.25 * M_PI;   // the extent along y is w on the swap sheet
    const int iy = swapped ? 3 : 4;
    const double ext = swapped ? r.s.w : r.s.h;
    const double e = double(r.s.cy) + 0.5 * ext - y_far;
    const double v = double(r.P(1, 1)) + 0.25 * double(r.P(iy, iy)) + double(r.P(1, iy));
    return {e, std::sqrt(std::max(0.0, v))};
}

static bool within_own_sigma(const char* name, const Run& off, const Run& on)
{
    const auto a = off.s.vec(), b = on.s.vec();
    bool ok = true;
    for (int i = 0; i < 6; ++i)
    {
        const double d = i == 5 ? std::remainder(double(b(i) - a(i)), M_PI) : double(b(i) - a(i));
        const double sd = std::sqrt(double(off.P(i, i)));
        std::printf("   %s θ%d: change %+.4f vs its σ %.4f (z %+.2f)\n", name, i, d, sd, d / sd);
        ok = ok and std::abs(d) <= sd;
    }
    return ok;
}

static rc::ai::beam::ForeignBox chair_neighbour(float cy)
{
    rc::ai::beam::ForeignBox nb;
    nb.c = {0.0f, cy}; nb.H = 0.95f; nb.w = 0.44f; nb.h = 0.44f; nb.yaw = 0.0f;
    nb.std << 0.02f, 0.02f, 0.02f, 0.02f, 0.02f, 0.05f;
    nb.cls = "chair";
    return nb;
}

// Every θ component of a run within 3.29 of its posterior σ of the truth (yaw modulo π: c2v / a chair's mode is not the question here).
static bool at_truth(const char* name, const Run& r, const rc::CountableBeliefState& t)
{
    const auto a = r.s.vec(), b = t.vec();
    bool ok = true;
    for (int i = 0; i < 6; ++i)
    {
        const double d = i == 5 ? std::remainder(double(a(i) - b(i)), M_PI) : double(a(i) - b(i));
        const double sd = std::sqrt(double(r.P(i, i)));
        ok = ok and std::abs(d) <= 3.29 * sd;
        std::printf("   %s θ%d: err %+.4f σ %.4f (z %+.2f)\n", name, i, d, sd, d / sd);
    }
    return ok;
}

int main()
{
    std::setlocale(LC_ALL, "");
    const rc::CountableConfig tc = config_of("table_concept");
    const rc::CountableConfig cc = config_of("chair_concept");
    constexpr float kChairY = 0.68f;   // CHAIR_0 stands 0.68 m from TABLE_ROUND's centre (fixture three_rooms_objects_live1212)
    const rc::CountableBeliefState t_true{0.0f, 0.0f, 0.75f, 1.20f, 0.80f, 0.0f};
    // Two ranges: 2.4 m, and 4.3 m — the range of the table's re-birth in tourDNw_p2 ("[yaw-jump] … range=4.32", obliquity cos 0.04)
    for (const float cam_y : {-2.40f, -4.30f})
    {
        const Camera cam = Camera::looking({0.35f, cam_y, 1.20f}, {0.0f, 0.0f, 0.60f});
        std::printf("── camera %.1f m from the table's centre ──\n", -cam_y);
        // (1) the dining set, the table's mask bled onto the chair at the measured share
        {
            auto boxes = table_boxes();
            for (const auto& b : chair_boxes(kChairY)) boxes.push_back(b);
            const Render rd = render(cam, boxes);
            Mask m; int D = 0;
            for (D = 0; D <= 80; D += 2) { m = make_mask(cam, rd, kTable, kChair, D); if (m.other_share >= 0.11) break; }
            std::printf("dining: bleed %d px, chair share of the table mask %.3f, %zu camera points, %.1f px² each\n", D, m.other_share,
                        m.pts.size(), m.px_per_point);
            const std::vector<rc::ai::beam::ForeignBox> nbs{chair_neighbour(kChairY)};
            const char* names[4] = {"dining, old model", "dining, complement only", "dining, ownership only", "dining, both (fixed)"};
            Run r[4];
            for (int k = 0; k < 4; ++k)
            {
                r[k] = run(tc, t_true, m, cam, nbs, k);
                print(names[k], r[k]);
                const auto [e, sd] = far_face(r[k], 0.40);
                std::printf("   far face err %+.3f σ %.3f (z %+.2f)\n", e, sd, e / sd);
            }
            const auto [e1, s1] = far_face(r[kBoth], 0.40);
            CHECK(std::abs(e1) <= 3.29 * s1);
            CHECK(at_truth("dining, fixed", r[kBoth], t_true));
        }
        // (2) a clean table: no chair, no bleed. The old model is NOT at the truth here either (the one-sided camera term); the
        //     fixed one must be — and is checked against the truth, not against the old estimate.
        {
            const Render rd = render(cam, table_boxes());
            const Mask m = make_mask(cam, rd, kTable, kChair, 0);
            const Run off = run(tc, t_true, m, cam, {}, kOld), on = run(tc, t_true, m, cam, {}, kBoth);
            print("clean table, old model", off);
            print("clean table, fixed", on);
            (void)at_truth("clean table, old model", off, t_true);
            CHECK(at_truth("clean table, fixed", on, t_true));
        }
    }
    // (3) a chair alone (the class model's own solid): the term moves no θ component by more than the estimator's own σ
    {
        const Camera cc_cam = Camera::looking({0.30f, -1.80f, 1.20f}, {0.0f, kChairY, 0.45f});
        const Render rd = render(cc_cam, chair_boxes(kChairY));
        const Mask m = make_mask(cc_cam, rd, kChair, kTable, 0);
        const rc::CountableBeliefState c_seed{0.0f, kChairY, 0.95f, 0.44f, 0.44f, 0.0f};
        const Run off = run(cc, c_seed, m, cc_cam, {}, kOld), on = run(cc, c_seed, m, cc_cam, {}, kBoth);
        print("chair alone, old model", off);
        print("chair alone, fixed", on);
        CHECK(within_own_sigma("chair alone", off, on));
        CHECK(at_truth("chair alone, fixed", on, c_seed));
    }
    std::printf(bad ? "dining_freespace_test: %d FAILED\n" : "dining_freespace_test: all passed\n", bad);
    return bad ? 1 : 0;
}
