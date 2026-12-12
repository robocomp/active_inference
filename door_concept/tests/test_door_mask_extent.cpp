// test_door_mask_extent.cpp — the mask's IMAGE extent in the association weight (existence_update.h mask_extent_lr), rebuilt as a
// likelihood ratio p(extent | this door) / p(extent | clutter) with a FRAGMENT component (review I4, 2026-12-12).
//
// door_22 (tourY_p1): position-only association let masks on a fridge front count as hits of a 2.1 m door. The first fix multiplied the
// weight by a Gaussian of the size mismatch: not a likelihood ratio, and a 1 m mask became a miss. Checks:
//   (n) both densities are proper (integrate to 1 over y = ln(e_obs/e_pred)); Λ is positive and finite everywhere;
//   (a) a mask the size the door projects is evidence FOR it (Λ > 1); a mask TALLER than the door can be is evidence against (Λ << 1);
//       a SHORT mask is a possible fragment: Λ bounded away from 0 (never a miss);
//   (c) occlusion holds: the door's lower half hidden behind a non-door mask, a mask over the visible upper half is a whole-door match;
//   (d) the image border holds: a door taller than the image, a mask clipped at the border matches;
//   (e) a mask with no known extent (a 360 slice) is Λ = 1; association_weight is the posterior responsibility w Λ / (w Λ + 1 − w).
// Red (before the rebuild): (n) and the short-mask checks of (a) and (e) fail — the old factor sent a 1 m mask to weight ~0.
// Built by tests/CMakeLists.txt (door_core_lib). Run from door_concept/.
#include <clocale>
#include <cmath>
#include <numbers>
#include <print>
#include <string>
#include <vector>
#include "core/existence_update.h"

using namespace rc::door::core;

static int failures = 0;
static void check(bool ok, const std::string& what)
{
    std::println("  [{}] {}", ok ? "PASS" : "FAIL", what);
    if (not ok) ++failures;
}

constexpr float kWallY = 4.99f;
const std::vector<Vec2f> kRoom{{-5.f, -5.f}, {5.f, -5.f}, {5.f, 5.f}, {-5.f, 5.f}};

static Mat4d cam_at(float range, double z)
{   // facing +y (the wall), camera frame X right, Y forward, Z up = room axes
    Mat4d T = Mat4d::Identity();
    T(0, 3) = 1.0; T(1, 3) = kWallY - range; T(2, 3) = z;
    return T;
}
static CameraSpec zed()
{
    CameraSpec s; s.width = 1280; s.height = 720; s.focal_x = 700.f; s.focal_y = 700.f; return s;
}
// the image rows of the door's centre line between heights z0 and z1, seen from T
static std::pair<float, float> rows(const Mat4d& T, float z0, float z1)
{
    const Mat4d iT = T.inverse();
    const auto v = [&](double z) { return project(zed(), (iT * Eigen::Vector4d(1.0, kWallY, z, 1.0)).head<3>())->y(); };
    return {static_cast<float>(std::min(v(z0), v(z1))), static_cast<float>(std::max(v(z0), v(z1)))};
}

int main()
{
    std::setlocale(LC_ALL, "");
    const rc::DoorConfig cfg;
    const rc::DoorFitState door = typical_door_at({1.0f, kWallY}, 0.9f, 2.1f, kRoom);
    const auto f = [&](const Mat4d& T, float r0, float r1, const MaskCells* cells = nullptr)
    {
        FrameDetection d; d.row_top = r0; d.row_bottom = r1; d.col = 640.f;
        return mask_extent_lr(d, door, T, zed(), cells, cfg.door_prior_h_std, cfg.exist_boundary_sigma_m, cfg.exist_mask_seg_sigma_px,
                              cfg.exist_mask_fragment_prob);
    };
    const Mat4d T = cam_at(4.0f, 1.2);

    std::println("(n) proper densities");
    {
        for (const double s2 : {0.0025, 0.02, 0.2})
        {
            double area = 0.0;
            const double dy = 1e-4, H = 720.0;
            for (double y = -12.0; y <= 6.0; y += dy) area += mask_extent_lr_of(y, s2, H, cfg.exist_mask_fragment_prob) / std::log(H) * dy;
            std::println("    sigma^2 {:.4f}: integral of p(y | door) = {:.4f}", s2, area);
            check(std::abs(area - 1.0) < 1e-3, "p(y | door) integrates to 1 (whole + fragment), so Lambda is a ratio of densities");
        }
        bool ok = true;
        for (double y = -8.0; y <= 4.0; y += 0.01) { const double L = mask_extent_lr_of(y, 0.01, 720.0, 0.5); ok = ok and std::isfinite(L) and L > 0.0; }
        check(ok, "Lambda is positive and finite for every extent");
    }

    std::println("(a) size");
    const auto [t0, t1] = rows(T, 0.0f, 2.1f);
    const auto [s0, s1] = rows(T, 0.0f, 1.0f);
    const auto [g0, g1] = rows(T, 0.0f, 3.0f);
    const float full = f(T, t0, t1), shortm = f(T, s0, s1), tall = f(T, std::max(0.0f, g0), g1);
    std::println("    Lambda: full-height mask {:.2f}   1.0 m mask {:.3f}   3.0 m mask {:.2e}", full, shortm, tall);
    check(full > 1.0f, "a mask the size the door projects is evidence it is this door's (Lambda > 1)");
    check(tall < 0.01f * full and tall < 1.0f, "a mask taller than the door can project is evidence against");
    {
        const double phi = cfg.exist_mask_fragment_prob, y = std::log((s1 - s0 + 1.0) / (t1 - t0 + 1.0));
        const double floor_frag = phi * std::exp(y) * 0.5 * std::log(720.0);   // the fragment density at y with half its Gaussian mass, times ln H
        check(shortm > float(floor_frag), std::format("a 1 m mask is a possible fragment: Lambda >= phi e^y ln(H) / 2 = {:.3f}, never a miss", floor_frag));
    }
    std::println("(b) continuity");
    bool cont = true;
    float last = f(T, t0, t1);
    for (float h = 2.1f; h >= 0.3f; h -= 0.01f)
    {
        const auto [a, b] = rows(T, 0.0f, h);
        const float v = f(T, a, b);
        cont = cont and v > 0.0f and std::abs(std::log(v / last)) < 0.5f;
        last = v;
    }
    check(cont, "Lambda moves continuously as the mask shrinks (no step), and is never 0");

    std::println("(c) occlusion holds");
    {
        MaskPacket pkt; pkt.valid = true;
        MaskSlice s; s.label = "chair"; s.pixel_begin = 0;
        const auto [m0, m1] = rows(T, 0.0f, 1.05f);   // a chair-like mask over the door's lower half
        for (float r = m0; r <= m1; r += 2.f) for (float c = 560.f; c <= 720.f; c += 2.f) pkt.mask_pixels.emplace_back(c, r);
        s.pixel_end = pkt.mask_pixels.size();
        pkt.slices.push_back(s);
        const MaskCells cells = build_mask_cells(pkt);
        const auto [u0, u1] = rows(T, 1.05f, 2.1f);
        const float occ = f(T, u0, u1, &cells), bare = f(T, u0, u1);
        std::println("    upper-half mask: Lambda {:.2f} with the chair's mask, {:.3f} without", occ, bare);
        check(occ > 1.0f, "a mask over the visible half of a half-hidden door is a whole-door match");
        check(bare < occ, "...and the same mask without the occluder is only a possible fragment");
    }

    std::println("(d) the image border holds");
    {
        const Mat4d Tn = cam_at(1.0f, 1.2);   // 1 m from the wall: the door overflows the 720-row image
        const auto [a, b] = rows(Tn, 0.0f, 2.1f);
        std::println("    projected rows {:.0f}..{:.0f}", a, b);
        const float v = f(Tn, std::max(0.0f, a), std::min(719.0f, b));
        check(v > 1.0f, std::format("a mask clipped at the image border matches (Lambda {:.2f})", v));
    }

    std::println("(e) unknown extent; the association weight");
    {
        FrameDetection d;
        check(f(T, std::nanf(""), std::nanf("")) == 1.0f, "a mask with no image extent (a 360 slice) is Lambda = 1");
        rc::DoorConfig c2 = cfg;
        c2.exist_one_model = false;
        const auto weight = [&](float r0, float r1, bool with_extent, float w)
        {
            FrameDetection dl; dl.xy = door.aperture.centre_xy(); dl.row_top = r0; dl.row_bottom = r1; dl.col = 640.f; dl.w = w;
            std::vector<FrameDetection> dets{dl};
            return association_weight(dets, 0, door.aperture.centre_xy(), 0.01f, 1.0f, c2,
                                      with_extent ? std::function<float(const FrameDetection&)>([&](const FrameDetection& x)
                                      { return mask_extent_lr(x, door, T, zed(), nullptr, cfg.door_prior_h_std, cfg.exist_boundary_sigma_m,
                                                              cfg.exist_mask_seg_sigma_px, cfg.exist_mask_fragment_prob); })
                                                  : std::function<float(const FrameDetection&)>{});
        };
        const float w = 0.6f;
        const float plain = weight(s0, s1, false, w), w_full = weight(t0, t1, true, w), w_short = weight(s0, s1, true, w), w_tall = weight(std::max(0.0f, g0), g1, true, w);
        std::println("    a detection of weight {:.2f} on the place: full-size {:.3f}, 1 m {:.3f}, 3 m {:.4f}", plain, w_full, w_short, w_tall);
        const double L = full, expect = w * L / (w * L + 1.0 - w);
        check(std::abs(w_full - float(expect)) < 1e-4f, "association_weight is the posterior responsibility w Lambda / (w Lambda + 1 - w)");
        check(w_full > plain and w_tall < plain and w_short > 0.0f, "a full-size mask raises it, a too-tall one lowers it, a short one never makes it a miss");
        check(weight(t0, t1, true, 1.0f) == 1.0f, "a detection already certain to be this door's stays so");
    }

    std::println("{}", failures == 0 ? "ALL PASS" : std::format("{} FAILED", failures));
    return failures == 0 ? 0 : 1;
}
