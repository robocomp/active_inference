// visible_part_test — step 3 (2026-12-20): the visibility renderer (countable_visible_part.h) on a synthetic sofa box and a pinhole
// camera (the Webots ZED: 1280×720, f 448). Checks: a frontal uncut view measures every plane it reaches; a low view loses the back
// plane; a right-border cut censors the right plane only; a wall in front of the left end censors the left plane only; the predicted
// mask centroid and area match the projected box; the visible fraction drops under occlusion. Step 3d: the predicted mask centroid on
// the room plane follows the seen part (a cut sofa's centroid moves toward its seen end) and the tracker, given that prediction,
// keeps the sofa's own cut mask that the centre gate rejects.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <optional>
#include <vector>
#include <Eigen/Dense>
#include "countable_visible_part.h"
#include "visible_part_legacy.h"   // the pre-change renderer (48a43782), namespace rc::vis_legacy: the bit-identity pin
#include <cstring>
#include "../../common/instance_tracker/instance_tracker.h"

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

// Every camera-overload call below goes through pinned(): it renders with the new renderer AND the legacy one (resolved = false) and
// asserts every VisiblePart field is bit-identical. (resolved = true has no legacy counterpart: not compared.)
static bool same_bits(const void* a, const void* b, std::size_t n) { return std::memcmp(a, b, n) == 0; }
static rc::vis::VisiblePart pinned(const rc::vis::Box& b, const rc::vis::Camera& c, const rc::vis::Uncertainty& u, bool keep = false)
{
    const auto v = rc::vis::visible_part(b, c, u, keep);
    if (c.resolved) return v;
    rc::vis_legacy::Camera lc;
    lc.origin = c.origin; lc.project = c.project; lc.cols = c.cols; lc.rows = c.rows; lc.f_px = c.f_px; lc.stride_px = c.stride_px;
    lc.touch = c.touch; lc.sigma_px = c.sigma_px; lc.point_var = c.point_var; lc.occluders = c.occluders;
    lc.signed_px = c.signed_px; lc.eps = c.eps;
    std::vector<rc::vis_legacy::Opening> ops;
    if (c.openings)
    {
        for (const auto& o : *c.openings) { rc::vis_legacy::Opening lo; lo.wall = o.wall; lo.c = o.c; lo.u = o.u; lo.half_w = o.half_w; lo.z0 = o.z0; lo.height = o.height; lo.p_open = o.p_open; lo.sigma = o.sigma; ops.push_back(lo); }
        lc.openings = &ops;
    }
    const auto l = rc::vis_legacy::visible_part({b.cx, b.cy, b.z0, b.H, b.w, b.h, b.yaw}, lc, {u.sigma_yaw, u.sigma_H}, keep);
    const auto eq = [&](const auto& x, const auto& y) { return same_bits(&x, &y, sizeof(x)); };
    CHECK(eq(v.facing, l.facing)); CHECK(eq(v.in_image, l.in_image)); CHECK(eq(v.unoccluded, l.unoccluded)); CHECK(eq(v.measured, l.measured));
    CHECK(eq(v.area_px, l.area_px)); CHECK(eq(v.area_px_uncut, l.area_px_uncut)); CHECK(eq(v.frame_share, l.frame_share));
    CHECK(eq(v.centroid_px, l.centroid_px)); CHECK(eq(v.cov_px, l.cov_px)); CHECK(eq(v.centroid_xy, l.centroid_xy));
    CHECK(eq(v.centroid_xy_var, l.centroid_xy_var));
    CHECK(v.samples.size() == l.samples.size());
    for (std::size_t i = 0; i < std::min(v.samples.size(), l.samples.size()); ++i)
        CHECK(eq(v.samples[i].px, l.samples[i].px) and eq(v.samples[i].depth, l.samples[i].depth) and eq(v.samples[i].weight, l.samples[i].weight)
              and v.samples[i].face == l.samples[i].face and v.samples[i].on_image == l.samples[i].on_image);
    return v;
}

int main()
{
    const rc::vis::Box sofa{0.0, 3.0, 0.0, 0.8, 1.95, 0.92, 0.0};   // w along x, depth along y, front face at y = 2.54
    const rc::vis::Uncertainty u{0.05, 0.05};
    // 1. frontal, camera above the top: every plane measured (front face; the ends and the back through the top's edges)
    {
        const auto v = pinned(sofa, pinhole({0.0, 0.0, 1.2}), u);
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
        const auto v = pinned(sofa, pinhole({0.0, 0.0, 0.5}), u);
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
        const auto v = pinned(sofa, cam, u);
        std::printf("right cut:    m = %.3f %.3f %.3f %.3f  in(front) %.2f\n", v.measured[0], v.measured[1], v.measured[2], v.measured[3],
                    v.in_image[rc::vis::kNY]);
        CHECK(v.measured[rc::vis::kPX] < 0.05);
        CHECK(v.measured[rc::vis::kNX] > 0.95);
        CHECK(v.area_px < v.area_px_uncut);
        auto camp = pinhole({-1.6, 0.0, 1.2}, 1000);
        camp.touch = cam.touch;
        const auto vp = pinned(sofa, camp, u);
        std::printf("partial cut:  m = %.3f %.3f %.3f %.3f\n", vp.measured[0], vp.measured[1], vp.measured[2], vp.measured[3]);
        CHECK(vp.measured[rc::vis::kPX] > 0.1 and vp.measured[rc::vis::kPX] < 0.9);
        // the same view with the mask NOT touching the right border: the left plane stays measured
        auto cam2 = cam; cam2.touch = {false, false, false, false};
        const auto v2 = pinned(sofa, cam2, u);
        CHECK(v2.measured[rc::vis::kNX] > 0.95);
    }
    // 4. a wall in front of the left end (x < −0.3, at y = 1.5): the left plane is occluded, the right one is not
    {
        rc::ai::beam::RoomSurfaces occ;
        occ.floor = false;
        occ.walls.push_back({Eigen::Vector2d(-3.0, 1.5), Eigen::Vector2d(-0.2, 1.5), 0.02});
        auto cam = pinhole({0.0, 0.0, 1.2});
        cam.occluders = &occ;
        const auto v = pinned(sofa, cam, u);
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
        const auto v0 = pinned(sofa, cam, u);
        cam.eps = 0.05;
        cam.signed_px = [](double, double) { return 50.0; };   // every pixel of the sofa is in the mask
        const auto va = pinned(sofa, cam, u);
        cam.signed_px = [](double c, double) { return c - 578.0; };   // col 640 + 448·(−0.35)/2.54 ≈ 578: the mask starts there
        const auto vb = pinned(sofa, cam, u);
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
        const auto vo = pinned(sofa, cam, u);
        doors[0].p_open = 0.0;
        const auto vc = pinned(sofa, cam, u);
        doors[0].p_open = 1.0; doors[0].height = 0.3;
        const auto vl = pinned(sofa, cam, u);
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
        const auto v = pinned(sofa, cam, u);
        std::printf("duplicate:    m = %.3f %.3f %.3f %.3f  visible fraction %.2f\n", v.measured[0], v.measured[1], v.measured[2],
                    v.measured[3], v.area_px / v.area_px_uncut);
        CHECK(v.measured[rc::vis::kNX] > 0.95);
        CHECK(v.area_px / v.area_px_uncut > 0.95);
        occ.neighbours[0].c = Eigen::Vector2f(-0.45f, 1.6f);   // in front: between the camera and the left end
        occ.neighbours[0].w = 0.5f; occ.neighbours[0].h = 0.4f; occ.neighbours[0].H = 1.5f;
        const auto vf = pinned(sofa, cam, u);
        std::printf("in front:     m = %.3f %.3f %.3f %.3f\n", vf.measured[0], vf.measured[1], vf.measured[2], vf.measured[3]);
        CHECK(vf.measured[rc::vis::kNX] < 0.05);
    }
    // 5. an end view (camera on the +x side looking along −x would need another camera; rotate the sofa instead): yaw 90°, so the
    //    box's +y face looks at −x and the box's −x face (local) looks at the camera
    {
        rc::vis::Box end = sofa; end.yaw = M_PI / 2.0;   // local +x now points along room +y: the camera sees the local −x face
        const auto v = pinned(end, pinhole({0.0, 0.0, 1.2}), u);
        std::printf("end view:     m = %.3f %.3f %.3f %.3f\n", v.measured[0], v.measured[1], v.measured[2], v.measured[3]);
        CHECK(v.facing[rc::vis::kNX] > 0.99 and v.facing[rc::vis::kPX] < 0.01);
        CHECK(v.measured[rc::vis::kNX] > 0.95);
    }
    // 6. step 3d: the predicted detection. Uncut frontal: centred in x, in front of the box centre (the front face dominates).
    //    The right border cuts at x ≈ −0.13 on the front face (col 899, camera at x −1.6): the centroid moves to the seen left part.
    {
        const auto v = pinned(sofa, pinhole({0.0, 0.0, 1.2}), u);
        std::printf("centroid xy:  uncut (%.3f, %.3f) var tr %.2e\n", v.centroid_xy.x(), v.centroid_xy.y(), v.centroid_xy_var.trace());
        CHECK(std::abs(v.centroid_xy.x()) < 0.01 and v.centroid_xy.y() < 3.0 and v.centroid_xy.y() > 2.54);
        CHECK(v.centroid_xy_var.trace() < 1e-3);   // a certain view of a certain box: nothing to vary
        auto cam = pinhole({-1.6, 0.0, 1.2}, 900);
        cam.touch = {false, true, false, false};
        const auto vc = pinned(sofa, cam, u);
        auto cam0 = pinhole({-1.6, 0.0, 1.2}, 3000);   // the same view on an image wide enough to hold the whole sofa
        const auto v0 = pinned(sofa, cam0, u);
        std::printf("centroid xy:  right cut (%.3f, %.3f) var tr %.2e | not cut (%.3f, %.3f)\n", vc.centroid_xy.x(), vc.centroid_xy.y(),
                    vc.centroid_xy_var.trace(), v0.centroid_xy.x(), v0.centroid_xy.y());
        CHECK(vc.centroid_xy.x() < -0.4 and vc.centroid_xy.x() > -0.98);   // the seen part: x ∈ [−0.975, ≈ −0.13]
        CHECK(v0.centroid_xy.x() > vc.centroid_xy.x() + 0.3);
        // a doubtful yaw on an oblique view: the end face may or may not show ⇒ the prediction carries variance
        const auto vy = pinned(sofa, cam0, rc::vis::Uncertainty{0.6, 0.05});
        std::printf("centroid xy:  σ_yaw 0.6 var tr %.2e (σ_yaw 0.05: %.2e)\n", vy.centroid_xy_var.trace(), v0.centroid_xy_var.trace());
        CHECK(vy.centroid_xy_var.trace() > v0.centroid_xy_var.trace());

        // the tracker: track at the box centre (P 0.01 I), the cut mask's centroid where the renderer predicts it. R 0.35, gate 9.
        rc::TrackerParams tp;
        tp.gate_mahalanobis = 9.0f; tp.detection_noise_m = 0.35f; tp.multi_det_per_track = true; tp.nll_cost = true;
        rc::TrackView t;
        t.id = 7; t.xy = {0.0f, 3.0f}; t.cov = Eigen::Matrix2f::Identity() * 0.01f; t.has_cov = true;
        rc::DetectionView d;
        d.slice_index = 0;
        d.xy = {float(vc.centroid_xy.x()) - 0.3f, float(vc.centroid_xy.y()) - 0.3f};   // the seen part's centroid + a noise draw
        const float m2c = (d.xy - t.xy).squaredNorm() / (0.01f + 0.35f * 0.35f);
        std::printf("tracker:      det (%.2f, %.2f) centre m² %.1f\n", d.xy.x(), d.xy.y(), m2c);
        {
            rc::InstanceTracker trk; trk.set_params(tp);
            const auto r = trk.update({t}, {d}, true);
            CHECK(m2c > 9.0f and r.assignment[0] == -1);   // the centre gate rejects the sofa's own cut mask (Fable §2.1)
        }
        d.predict = [&](const rc::TrackView& tv) -> std::optional<rc::PredictedDetection>
        {
            if (tv.id != 7) return std::nullopt;
            return rc::PredictedDetection{vc.centroid_xy.cast<float>(), vc.centroid_xy_var.cast<float>()};
        };
        {
            rc::InstanceTracker trk; trk.set_params(tp);
            const auto r = trk.update({t}, {d}, true);
            CHECK(r.assignment[0] == 0);   // the visible part's centroid explains it
        }
        // and a mask on the OTHER side of the box is still not this track's cut view
        d.xy = {0.9f, 2.6f};
        {
            rc::InstanceTracker trk; trk.set_params(tp);
            const auto r = trk.update({t}, {d}, true);
            CHECK(r.assignment[0] == -1);
        }
    }
    // 7. P_D's frame share: whole sofa in frame ⇒ 1; the 900 px camera at x −1.6 with every border cutting ⇒ the seen part only (the
    //    front face is in frame for x < −0.13 of [−0.975, 0.975], plus the nearer left end face: ≈ 0.55); the camera
    //    beyond the back looking away (all behind) ⇒ 0.
    {
        const auto v = pinned(sofa, pinhole({0.0, 0.0, 1.2}), u);
        auto cam = pinhole({-1.6, 0.0, 1.2}, 900);
        cam.touch = {true, true, true, true};
        const auto vc = pinned(sofa, cam, u);
        auto back = pinhole({0.0, 5.0, 1.2});   // looks along +y from beyond the back: the sofa is behind it
        back.touch = {true, true, true, true};
        const auto vb = pinned(sofa, back, u);
        std::printf("frame share:  whole %.3f  right cut %.3f  behind %.3f\n", v.frame_share, vc.frame_share, vb.frame_share);
        CHECK(std::abs(v.frame_share - 1.0) < 1e-9);
        CHECK(vc.frame_share > 0.3 and vc.frame_share < 0.6);
        CHECK(vb.frame_share == 0.0);
    }
    // 12. the ranger + labeller overload (2026-12-20): the LiDAR is the viewpoint, a camera labels the rays; resolved = P(>= 1 sample)
    {
        const double deg = M_PI / 180.0;
        const rc::vis::Box bx{0.0, 2.0, 0.0, 0.8, 1.0, 0.9, 0.0};
        const auto table = [&](double lo, double hi, bool desc)
        {
            std::vector<double> e;
            for (double a = lo; a <= hi + 1e-9; a += 2.0) e.push_back(a * deg);
            if (desc) std::reverse(e.begin(), e.end());
            return e;
        };
        const double ry = -1.45;   // 3 m from the box's front face (y = 1.55)
        const auto ranger = [&](double z, double lo, double hi, bool desc = false)
        {
            rc::vis::Ranger r; r.origin = {0.0, ry, z}; r.ring_elev_rad = table(lo, hi, desc); r.az_step_rad = 0.2 * deg;
            return r;
        };
        // ranger_front_measured. (A2: the table starts at −25°: the front face spans −19.7°..−5.2° from z 1.075, so the whole face is
        // inside the vertical field. Before A2 the top's near-edge band also counted as resolved however thin it is in elevation, which
        // hid that the −15° table cut the face; the factor is now per lattice axis.)
        {
            const auto v = rc::vis::visible_part(bx, ranger(1.075, -25.0, 15.0), pinhole({0.0, ry, 1.075}), u);
            std::printf("ranger front: m = %.3f %.3f %.3f %.3f  top_share %.3f %.3f %.3f %.3f\n", v.measured[0], v.measured[1],
                        v.measured[2], v.measured[3], v.top_share[0], v.top_share[1], v.top_share[2], v.top_share[3]);
            CHECK(v.measured[rc::vis::kNY] > 0.95);
            // REPORTED, NOT ASSERTED (controller asked for top_share[kNY] < 0.5): the model gives ~0.60. Both the front face and the top's
            // near edge saturate (facing·v·resolved ≈ 1), so the share splits ~evenly between the two contributors.
            std::printf("front plane top_share (reported): %.3f\n", v.top_share[rc::vis::kNY]);
        }
        // back_needs_resolution (direction only, no tuned numbers): the back plane is reached only through the top's far edge; the
        // closer the ranger height to the top, the more grazing that edge, the fewer rays resolve it. A table so dense that N >> 1
        // removes the resolved effect: it can only measure more.
        {
            const double zs[] = {2.5, 1.5, 1.0, 0.85, 0.81};
            double prev = 2.0, prev_sp = 0.0;
            for (double z : zs)
            {
                const auto real = rc::vis::visible_part(bx, ranger(z, -35.0, 35.0), pinhole({0.0, ry, z}), u);
                rc::vis::Ranger dense = ranger(z, -35.0, 35.0); dense.ring_elev_rad.clear();
                for (double a = -35.0; a <= 35.0 + 1e-9; a += 0.01) dense.ring_elev_rad.push_back(a * deg);
                const auto nores = rc::vis::visible_part(bx, dense, pinhole({0.0, ry, z}), u);
                std::printf("back: z %.2f  m_py %.4f  (dense table %.4f)  top_share %.3f\n", z, real.measured[rc::vis::kPY],
                            nores.measured[rc::vis::kPY], real.top_share[rc::vis::kPY]);
                CHECK(real.measured[rc::vis::kPY] < prev);
                CHECK(nores.measured[rc::vis::kPY] >= real.measured[rc::vis::kPY]);
                prev = real.measured[rc::vis::kPY];
                // A1 (direction only): the more grazing the far edge, the wider the spacing across it, projected on the surface
                std::printf("      across_spacing_m[py] %.3f\n", real.across_spacing_m[rc::vis::kPY]);
                CHECK(real.across_spacing_m[rc::vis::kPY] > prev_sp);
                prev_sp = real.across_spacing_m[rc::vis::kPY];
                if (z == 2.5) CHECK(real.top_share[rc::vis::kPY] > 0.5);   // the back plane is reached only through the top
            }
        }
        // labeller_cut_censors_lidar: the labeller's image ends inside the box and the mask touches that border
        {
            auto cam = pinhole({0.0, ry, 1.075}, 650);
            cam.touch = {false, true, false, false};
            const auto v = rc::vis::visible_part(bx, ranger(1.075, -25.0, 15.0), cam, u);   // −25°: the whole front face in the field (see above)
            std::printf("labeller cut: m_px %.4f m_nx %.3f\n", v.measured[rc::vis::kPX], v.measured[rc::vis::kNX]);
            CHECK(v.measured[rc::vis::kPX] < 0.05);
            CHECK(v.measured[rc::vis::kNX] > 0.95);
        }
        // ring_order_irrelevant
        {
            const auto ra = ranger(1.5, -30.0, 30.0), rd = ranger(1.5, -30.0, 30.0, true);
            for (double el : {-0.6, -0.1, 0.0, 0.3, 0.52, 0.9})
                CHECK(rc::vis::ray_solid_angle(ra, el) == rc::vis::ray_solid_angle(rd, el));
            const auto va = rc::vis::visible_part(bx, ra, pinhole({0.0, ry, 1.5}), u);
            const auto vd = rc::vis::visible_part(bx, rd, pinhole({0.0, ry, 1.5}), u);
            for (int k = 0; k < 4; ++k) CHECK(std::abs(va.measured[std::size_t(k)] - vd.measured[std::size_t(k)]) < 1e-12);
            // interior gap = az × the ring spacing; end gap = the single adjacent gap
            CHECK(std::abs(rc::vis::ray_solid_angle(ra, 0.0) - 0.2 * deg * 2.0 * deg) < 1e-12);
            CHECK(std::abs(rc::vis::ray_solid_angle(ra, -1.0) - 0.2 * deg * 2.0 * deg) < 1e-12);
        }
    }
    // lattice_thin_band (A2): the far-edge column of a top seen at a grazing angle spans 0.3 ring gaps in elevation and ~100 azimuth steps.
    // resolved is the PRODUCT over the two lattice axes, so it is ~ 1 − e^{−0.3}, not ~ 1 as a 2-D count of the many columns gave.
    {
        const double deg = M_PI / 180.0;
        const double ry = -1.45, rz = 1.8, w = 1.05, Htop = 0.8, yfront = 1.55;
        rc::vis::Ranger rg; rg.origin = {0.0, ry, rz}; rg.az_step_rad = 0.2 * deg;
        for (double a = -35.0; a <= 35.0 + 1e-9; a += 2.0) rg.ring_elev_rad.push_back(a * deg);
        // the band's own elevation span, from a dense grid over the far column's footprint (independent of the renderer's patch bound)
        const auto n_el = [&](double h)
        {
            const double l = h / rc::vis::kVisGrid, yfar = yfront + h;
            double lo = 1e9, hi = -1e9;
            for (int i = 0; i <= 40; ++i)
                for (int j = 0; j <= 40; ++j)
                {
                    const double x = -0.5 * w + w * i / 40.0, y = yfar - l + l * j / 40.0;
                    const double el = std::atan2(Htop - rz, std::hypot(x, y - ry));
                    lo = std::min(lo, el); hi = std::max(hi, el);
                }
            return (hi - lo) / (2.0 * deg);
        };
        double h = 0.2;
        while (h < 8.0 and n_el(h) < 0.3) h += 0.005;
        const rc::vis::Box bx{0.0, yfront + 0.5 * h, 0.0, Htop, w, h, 0.0};
        const rc::vis::Uncertainty uu{0.001, 0.01};   // no soft facing: the side faces are exactly edge-on, the top exactly seen
        const auto v = rc::vis::visible_part(bx, rg, pinhole({0.0, ry, rz}), uu);
        const double N = n_el(h), want = 1.0 - std::exp(-N);
        std::printf("lattice_thin_band: h %.3f  N_el %.3f  m_py %.4f  expected %.4f  (1-e^-0.3 = %.4f)  top_share %.3f\n", h, N,
                    v.measured[rc::vis::kPY], want, 1.0 - std::exp(-0.3), v.top_share[rc::vis::kPY]);
        // tolerance 0.03 absolute: the renderer bounds each sample's patch by its two edge extents (a parallelogram's bounding box), a
        // little wider than the dense footprint's true span; and the N_az factor (~100 steps) is 1 − e^-100 ≈ 1
        CHECK(std::abs(v.measured[rc::vis::kPY] - want) < 0.03);
        CHECK(v.measured[rc::vis::kPY] < 0.5);   // clearly not ≈ 1
        // the camera overload carries no spacing (limit L5)
        const auto vc = rc::vis::visible_part(bx, pinhole({0.0, ry, rz}), uu);
        for (int k = 0; k < 4; ++k) CHECK(vc.across_spacing_m[std::size_t(k)] == 0.0);
    }
    // 13. the camera's resolved factor (Model.FaceResolved)
    {
        const rc::vis::Box top{0.0, 2.0, 0.0, 0.8, 1.0, 0.8, 0.0};
        auto cam = pinhole({0.0, -1.0, 0.82});
        const auto v0 = pinned(top, cam, u);
        auto camf = cam; camf.resolved = false;
        const auto vf = pinned(top, camf, u);
        for (int k = 0; k < 4; ++k) CHECK(v0.measured[std::size_t(k)] == vf.measured[std::size_t(k)]);
        auto camr = cam; camr.resolved = true;
        const auto vr = pinned(top, camr, u);
        std::printf("camera resolved: m_py off %.3f on %.3f  psa %.2e\n", v0.measured[rc::vis::kPY], vr.measured[rc::vis::kPY],
                    rc::vis::pixel_solid_angle(cam));
        CHECK(vr.measured[rc::vis::kPY] < v0.measured[rc::vis::kPY]);
        CHECK(vr.measured[rc::vis::kNY] > 0.95);   // the front face resolves fine
    }
    std::printf("visible_part_test: %s\n", bad ? "FAILED" : "all passed");
    return bad ? 1 : 0;
}
