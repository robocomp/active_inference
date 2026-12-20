// visible_part_test — step 3 (2026-12-20): the visibility renderer (countable_visible_part.h) on a synthetic sofa box and a pinhole
// camera (the Webots ZED: 1280×720, f 448). Checks: a frontal uncut view measures every plane it reaches; a low view loses the back
// plane; a right-border cut censors the right plane only; a wall in front of the left end censors the left plane only; the predicted
// mask centroid and area match the projected box; the visible fraction drops under occlusion.
#include <cmath>
#include <cstdio>
#include <optional>
#include <Eigen/Dense>
#include "countable_visible_part.h"

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

// camera at o looking along +y: col = 640 + f·x/y, row = 360 − f·z/y (relative to o); nullopt behind or off the image
static rc::vis::Camera pinhole(Eigen::Vector3d o, int cols = 1280)
{
    rc::vis::Camera c;
    c.origin = o; c.cols = cols; c.rows = 720; c.f_px = 448.0; c.stride_px = 4.0;
    c.project = [o, cols](const Eigen::Vector3f& p) -> std::optional<Eigen::Vector3f>
    {
        const Eigen::Vector3d d = p.cast<double>() - o;
        if (not (d.y() > 0.05)) return std::nullopt;
        const double col = 640.0 + 448.0 * d.x() / d.y(), row = 360.0 - 448.0 * d.z() / d.y();
        if (col < 0.0 or col > cols - 1.0 or row < 0.0 or row > 719.0) return std::nullopt;
        return Eigen::Vector3f(float(col), float(row), float(d.y()));
    };
    return c;
}

int main()
{
    const rc::vis::Box sofa{0.0, 3.0, 0.0, 0.8, 1.95, 0.92, 0.0};   // w along x, depth along y, front face at y = 2.54
    const rc::vis::Uncertainty u{0.05, 0.05};
    // 1. frontal, camera above the top: every plane measured (front face; the ends and the back through the top's edges)
    {
        const auto v = rc::vis::visible_part(sofa, pinhole({0.0, 0.0, 1.2}), u);
        std::printf("frontal high: m = %.3f %.3f %.3f %.3f  area %.0f px²  centroid (%.1f, %.1f)\n", v.measured[0], v.measured[1],
                    v.measured[2], v.measured[3], v.area_px, v.centroid_px.x(), v.centroid_px.y());
        for (int k = 0; k < 4; ++k) CHECK(v.measured[std::size_t(k)] > 0.95);
        CHECK(v.facing[rc::vis::kNY] > 0.99 and v.facing[rc::vis::kPY] < 0.01);
        CHECK(std::abs(v.centroid_px.x() - 640.0) < 1.0);   // symmetric about the optical axis
        // the front face alone projects to f²·w·H/y² = 448²·1.95·0.8/2.54²; the top adds; the area is at least the front's
        const double front = 448.0 * 448.0 * 1.95 * 0.8 / (2.54 * 2.54);
        CHECK(v.area_px > front and v.area_px < 2.0 * front);
        CHECK(std::abs(v.area_px / v.area_px_uncut - 1.0) < 1e-9);   // nothing cut or occluded
    }
    // 2. frontal, camera below the top: the back plane is reached by no seen surface
    {
        const auto v = rc::vis::visible_part(sofa, pinhole({0.0, 0.0, 0.5}), u);
        std::printf("frontal low:  m = %.3f %.3f %.3f %.3f\n", v.measured[0], v.measured[1], v.measured[2], v.measured[3]);
        CHECK(v.measured[rc::vis::kPY] < 0.05);
        CHECK(v.measured[rc::vis::kNY] > 0.95 and v.measured[rc::vis::kPX] > 0.95 and v.measured[rc::vis::kNX] > 0.95);
    }
    // 3. the right image border cuts the sofa: camera 1.6 m to the left; the mask touches the right border.
    //    900 px wide: the whole right end (front edge col ≈ 1094, the top's far corner col ≈ 973) is off ⇒ the +x plane is censored.
    //    1000 px wide: the top's far corner is back on the image ⇒ the plane is partly measured (a sliver of the cloud reaches it).
    {
        auto cam = pinhole({-1.6, 0.0, 1.2}, 900);
        cam.touch = {false, true, false, false};
        const auto v = rc::vis::visible_part(sofa, cam, u);
        std::printf("right cut:    m = %.3f %.3f %.3f %.3f  in(front) %.2f\n", v.measured[0], v.measured[1], v.measured[2], v.measured[3],
                    v.in_image[rc::vis::kNY]);
        CHECK(v.measured[rc::vis::kPX] < 0.05);
        CHECK(v.measured[rc::vis::kNX] > 0.95);
        CHECK(v.area_px < v.area_px_uncut);
        auto camp = pinhole({-1.6, 0.0, 1.2}, 1000);
        camp.touch = cam.touch;
        const auto vp = rc::vis::visible_part(sofa, camp, u);
        std::printf("partial cut:  m = %.3f %.3f %.3f %.3f\n", vp.measured[0], vp.measured[1], vp.measured[2], vp.measured[3]);
        CHECK(vp.measured[rc::vis::kPX] > 0.1 and vp.measured[rc::vis::kPX] < 0.9);
        // the same view with the mask NOT touching the right border: the left plane stays measured
        auto cam2 = cam; cam2.touch = {false, false, false, false};
        const auto v2 = rc::vis::visible_part(sofa, cam2, u);
        CHECK(v2.measured[rc::vis::kNX] > 0.95);
    }
    // 4. a wall in front of the left end (x < −0.3, at y = 1.5): the left plane is occluded, the right one is not
    {
        rc::ai::beam::RoomSurfaces occ;
        occ.floor = false;
        occ.walls.push_back({Eigen::Vector2d(-3.0, 1.5), Eigen::Vector2d(-0.2, 1.5), 0.02});
        auto cam = pinhole({0.0, 0.0, 1.2});
        cam.occluders = &occ;
        const auto v = rc::vis::visible_part(sofa, cam, u);
        std::printf("left wall:    m = %.3f %.3f %.3f %.3f  visible fraction %.2f\n", v.measured[0], v.measured[1], v.measured[2],
                    v.measured[3], v.area_px / v.area_px_uncut);
        CHECK(v.measured[rc::vis::kNX] < 0.05);
        CHECK(v.measured[rc::vis::kPX] > 0.95);
        CHECK(v.area_px / v.area_px_uncut > 0.3 and v.area_px / v.area_px_uncut < 0.8);
        CHECK(v.centroid_px.x() > 640.0);   // the predicted mask shifts toward the visible right part
    }
    // 4a. an UNCERTAIN wall near the sofa's left end (σ 0.3 m: a prior P(occluded) well inside (0, 1)), conditioned on the mask:
    //     the mask covers the whole sofa ⇒ the camera sees past it, the left plane is measured; the mask stops at x ≈ −0.35 ⇒ the end
    //     is hidden, still censored. (A wall certain to stand in front — prior exactly 1 — cannot be overturned by the mask: the model
    //     has no P(the wall is solid there) term yet; stated in the header.)
    {
        rc::ai::beam::RoomSurfaces occ;
        occ.floor = false;
        occ.walls.push_back({Eigen::Vector2d(-3.0, 2.45), Eigen::Vector2d(-0.2, 2.45), 0.3});
        auto cam = pinhole({0.0, 0.0, 1.2});
        cam.occluders = &occ;
        const auto v0 = rc::vis::visible_part(sofa, cam, u);
        cam.eps = 0.05;
        cam.signed_px = [](double, double) { return 50.0; };   // every pixel of the sofa is in the mask
        const auto va = rc::vis::visible_part(sofa, cam, u);
        cam.signed_px = [](double c, double) { return c - 578.0; };   // col 640 + 448·(−0.35)/2.54 ≈ 578: the mask starts there
        const auto vb = rc::vis::visible_part(sofa, cam, u);
        std::printf("wall+mask:    prior m_nx %.3f  seen-through %.3f  hidden %.3f  (m_px %.3f)\n", v0.measured[rc::vis::kNX],
                    va.measured[rc::vis::kNX], vb.measured[rc::vis::kNX], vb.measured[rc::vis::kPX]);
        CHECK(v0.measured[rc::vis::kNX] > 0.05 and v0.measured[rc::vis::kNX] < 0.95);
        CHECK(va.measured[rc::vis::kNX] > v0.measured[rc::vis::kNX] and va.measured[rc::vis::kNX] > 0.9);
        CHECK(vb.measured[rc::vis::kNX] < v0.measured[rc::vis::kNX]);
        CHECK(vb.measured[rc::vis::kPX] > 0.95);
    }
    // 4c. the certain wall of case 4 with a DOOR in it (x ∈ [−1.0, −0.3], 2 m high): open ⇒ the left end is seen through it; closed
    //     (p_open 0) ⇒ hidden as before; open but a 0.3 m-high opening (the rays cross the wall plane at z ≈ 0.5–1.0) ⇒ hidden
    {
        rc::ai::beam::RoomSurfaces occ;
        occ.floor = false;
        occ.walls.push_back({Eigen::Vector2d(-3.0, 1.5), Eigen::Vector2d(-0.2, 1.5), 0.02});
        std::vector<rc::vis::Opening> doors(1);
        doors[0].wall = 0; doors[0].c = {-0.65, 1.5}; doors[0].u = {1.0, 0.0}; doors[0].half_w = 0.35; doors[0].height = 2.0;
        doors[0].p_open = 1.0;
        auto cam = pinhole({0.0, 0.0, 1.2});
        cam.occluders = &occ;
        cam.openings = &doors;
        const auto vo = rc::vis::visible_part(sofa, cam, u);
        doors[0].p_open = 0.0;
        const auto vc = rc::vis::visible_part(sofa, cam, u);
        doors[0].p_open = 1.0; doors[0].height = 0.3;
        const auto vl = rc::vis::visible_part(sofa, cam, u);
        std::printf("door:         open m_nx %.3f  closed %.3f  low lintel %.3f\n", vo.measured[rc::vis::kNX], vc.measured[rc::vis::kNX],
                    vl.measured[rc::vis::kNX]);
        CHECK(vo.measured[rc::vis::kNX] > 0.9);
        CHECK(vc.measured[rc::vis::kNX] < 0.05);
        CHECK(vl.measured[rc::vis::kNX] < 0.05);
    }
    // 4b. a duplicate fragment (a neighbour box over the sofa's left half) does not hide the sofa: overlapping solids compete for the
    //     space; the same box 1 m in front of the camera's line to the left end does hide it
    {
        rc::ai::beam::RoomSurfaces occ;
        occ.floor = false;
        rc::ai::beam::ForeignBox dup;
        dup.c = Eigen::Vector2f(-0.5f, 2.95f); dup.w = 0.9f; dup.h = 1.0f; dup.H = 0.8f;   // covers the left half, front face included
        dup.std.setConstant(0.02f);   // a published belief (usable() needs a σ)
        occ.neighbours.push_back(dup);
        auto cam = pinhole({0.0, 0.0, 1.2});
        cam.occluders = &occ;
        const auto v = rc::vis::visible_part(sofa, cam, u);
        std::printf("duplicate:    m = %.3f %.3f %.3f %.3f  visible fraction %.2f\n", v.measured[0], v.measured[1], v.measured[2],
                    v.measured[3], v.area_px / v.area_px_uncut);
        CHECK(v.measured[rc::vis::kNX] > 0.95);
        CHECK(v.area_px / v.area_px_uncut > 0.95);
        occ.neighbours[0].c = Eigen::Vector2f(-0.45f, 1.6f);   // in front: between the camera and the left end
        occ.neighbours[0].w = 0.5f; occ.neighbours[0].h = 0.4f; occ.neighbours[0].H = 1.5f;
        const auto vf = rc::vis::visible_part(sofa, cam, u);
        std::printf("in front:     m = %.3f %.3f %.3f %.3f\n", vf.measured[0], vf.measured[1], vf.measured[2], vf.measured[3]);
        CHECK(vf.measured[rc::vis::kNX] < 0.05);
    }
    // 5. an end view (camera on the +x side looking along −x would need another camera; rotate the sofa instead): yaw 90°, so the
    //    box's +y face looks at −x and the box's −x face (local) looks at the camera
    {
        rc::vis::Box end = sofa; end.yaw = M_PI / 2.0;   // local +x now points along room +y: the camera sees the local −x face
        const auto v = rc::vis::visible_part(end, pinhole({0.0, 0.0, 1.2}), u);
        std::printf("end view:     m = %.3f %.3f %.3f %.3f\n", v.measured[0], v.measured[1], v.measured[2], v.measured[3]);
        CHECK(v.facing[rc::vis::kNX] > 0.99 and v.facing[rc::vis::kPX] < 0.01);
        CHECK(v.measured[rc::vis::kNX] > 0.95);
    }
    std::printf("visible_part_test: %s\n", bad ? "FAILED" : "all passed");
    return bad ? 1 : 0;
}
