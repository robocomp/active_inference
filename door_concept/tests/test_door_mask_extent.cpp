// test_door_mask_extent.cpp — the mask's IMAGE extent in the association weight (existence_update.h mask_extent_match).
//
// door_22 (tourY_p1, 2026-12-12): position-only association let 0.6-1.1 m masks on a fridge front count as hits of a 2.1 m door.
// The door predicts its own extent in each camera; the factor scores the mask's vertical extent against it, with a width from the
// same projection (height prior σ, one registration σ per mask edge). Checks:
//   (a) a mask the size the door projects keeps (almost) its whole weight; a 1 m mask at the same place almost none;
//   (b) the factor falls continuously with the mismatch (no cutoff);
//   (c) occlusion holds: the door's lower half hidden behind a non-door mask, a mask over the visible upper half matches;
//   (d) the image border holds: a door taller than the image, a mask clipped at the border matches;
//   (e) a mask with no known extent (a 360 slice) is unchanged; association_weight carries the factor.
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
        return mask_extent_match(d, door, T, zed(), cells, cfg.door_prior_h_std, cfg.exist_boundary_sigma_m);
    };
    const Mat4d T = cam_at(4.0f, 1.2);

    std::println("(a) size");
    const auto [t0, t1] = rows(T, 0.0f, 2.1f);
    const auto [s0, s1] = rows(T, 0.0f, 1.0f);
    const float full = f(T, t0, t1), shortm = f(T, s0, s1);
    std::println("    full-height mask {:.3f}   1.0 m mask {:.4f}", full, shortm);
    check(full > 0.95f, "a mask the size the door projects keeps its weight");
    check(shortm < 0.05f, "a 1 m mask where a 2.1 m door projects is almost no hit");

    std::println("(b) continuity");
    bool mono = true;
    float last = 2.0f;
    for (float h = 2.1f; h >= 0.6f; h -= 0.05f)
    {
        const auto [a, b] = rows(T, 0.0f, h);
        const float v = f(T, a, b);
        mono = mono and v <= last + 1e-6f and v > 0.0f;
        last = v;
    }
    check(mono, "the factor falls continuously as the mask shrinks, and is never exactly 0");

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
        std::println("    upper-half mask: {:.3f} with the chair's mask, {:.4f} without", occ, bare);
        check(occ > 0.8f, "a mask over the visible half of a half-hidden door matches");
        check(bare < occ, "...and the same mask without the occluder does not");
    }

    std::println("(d) the image border holds");
    {
        const Mat4d Tn = cam_at(1.0f, 1.2);   // 1 m from the wall: the door overflows the 720-row image
        const auto [a, b] = rows(Tn, 0.0f, 2.1f);
        std::println("    projected rows {:.0f}..{:.0f}", a, b);
        const float v = f(Tn, std::max(0.0f, a), std::min(719.0f, b));
        check(v > 0.95f, std::format("a mask clipped at the image border matches ({:.3f})", v));
    }

    std::println("(e) unknown extent; the association weight");
    {
        FrameDetection d;
        check(mask_extent_match(d, door, T, zed(), nullptr, cfg.door_prior_h_std, cfg.exist_boundary_sigma_m) == 1.0f,
              "a mask with no image extent (a 360 slice) is unchanged");
        rc::DoorConfig c2 = cfg;
        c2.exist_one_model = false;
        FrameDetection dl; dl.xy = door.aperture.centre_xy(); dl.row_top = s0; dl.row_bottom = s1; dl.col = 640.f;
        std::vector<FrameDetection> dets{dl};
        const float plain = association_weight(dets, 0, door.aperture.centre_xy(), 0.01f, 1.0f, c2);
        const float with = association_weight(dets, 0, door.aperture.centre_xy(), 0.01f, 1.0f, c2,
                                              [&](const FrameDetection& x)
                                              { return mask_extent_match(x, door, T, zed(), nullptr, cfg.door_prior_h_std, cfg.exist_boundary_sigma_m); });
        std::println("    a 1 m mask on the place: weight {:.3f} by position only, {:.4f} with its extent", plain, with);
        check(plain > 0.9f and with < 0.05f, "association_weight carries the extent factor");
    }

    std::println("{}", failures == 0 ? "ALL PASS" : std::format("{} FAILED", failures));
    return failures == 0 ? 0 : 1;
}
