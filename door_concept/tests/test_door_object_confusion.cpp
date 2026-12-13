// test_door_object_confusion.cpp — the modelled-object confusion term (object_confusion.h; door_22, owner ruling 2026-12-13).
// A ZED door mask at a place a MODELLED non-door object stands in front of is explained by p(door label | that object's class): the hit
// likelihood is the mixture P(mask | D) = q' ⊕ c against P(mask | N) = f' ⊕ c. The scene is test_door_core_existence's: a 10 x 10 m room,
// the door in the top wall (y = 5), the ZED 1280 x 720, f = 700, 1.2 m up. ZED channel only (the ricoh is off).
//   (a) a fridge covering the place: the place loses its ZED hits (the term is exactly 0 where the fridge hides the whole aperture);
//   (b) a real door beside a chair keeps them;
//   (c) a real door next to a fridge (adjacent, not overlapping) keeps them;
//   (d) no object on the sightlines: the flag ON is today's arithmetic EXACTLY (same ledger string, same L, every frame);
//   (e) the class of a node and its generic prior.
// Red check: DOOR_CONFUSION_OFF=1 runs (a)-(c) with the term off — (a) must then FAIL (the fridge front supports a door).
#include <cmath>
#include <cstdlib>
#include <numbers>
#include <print>
#include <string>
#include <vector>
#include "../src/core/existence_update.h"
#include "../src/core/object_confusion.h"

using namespace rc::door::core;
static int fails = 0;
#define CHECK(c) do { if (not (c)) { ++fails; std::print("FAIL {}:{}: {}\n", __FILE__, __LINE__, #c); } } while (0)

constexpr float kWallY = 4.99f;
constexpr int kW = 1280, kH = 720;
constexpr float kF = 700.f;
const std::vector<Vec2f> kRoom{{-5.f, -5.f}, {5.f, -5.f}, {5.f, 5.f}, {-5.f, 5.f}};

static Mat4d body_pose(const Vec2f& at, const Vec2f& target)
{
    const Vec2f d = (target - at).normalized();
    const double th = std::atan2(d.y(), d.x()) - std::numbers::pi / 2.0;
    Mat4d T = Mat4d::Identity();
    T(0, 0) = std::cos(th); T(0, 1) = -std::sin(th);
    T(1, 0) = std::sin(th); T(1, 1) = std::cos(th);
    T(0, 3) = at.x(); T(1, 3) = at.y();
    return T;
}
static Mat4d lift(double z) { Mat4d T = Mat4d::Identity(); T(2, 3) = z; return T; }
static CameraIntrinsics zed_cam() { CameraIntrinsics c; c.present = true; c.width = kW; c.height = kH; c.focal_x = kF; c.focal_y = kF; return c; }
static Vec2f stand(float range, float deg, float door_x)
{
    const float a = deg * std::numbers::pi_v<float> / 180.0f;
    return {door_x + range * std::sin(a), kWallY - range * std::cos(a)};
}
// A floor-standing object against nothing in particular: footprint centre, extents along x / y, height.
static rc::exclusion::Claim box(std::string name, float cx, float cy, float wx, float wy, float H)
{
    return {std::move(name), 1, {cx, cy, wx, wy, 0.0f}, 0.0f, H};
}

struct Run { float zed = 0.f, L = 0.f; std::vector<std::string> ledgers; std::vector<float> Ls, hidden, conf, zed_view; };

// `frames` ZED frames from each standpoint (one visit per standpoint: separate views), a door mask at the place in every frame.
static Run run(bool on, const rc::DoorFitState& th, std::span<const rc::exclusion::Claim> objects, std::span<const Vec2f> standpoints,
               int frames, bool hits = true, int objects_from_view = 0, std::string panel_label = "", int panel_c0 = 0, int panel_c1 = 0)
{
    rc::DoorConfig cfg;
    cfg.exist_object_confusion = on;
    MaskPacket pkt; pkt.valid = true;
    if (not panel_label.empty())
    {   // a retina mask of this label over the image columns [panel_c0, panel_c1), every row (the ZED's: source 0)
        MaskSlice sl; sl.label = panel_label; sl.source = 0; sl.pixel_begin = 0;
        for (int c = panel_c0; c < panel_c1; c += 2) for (int r = 0; r < kH; r += 2) pkt.mask_pixels.emplace_back(float(c), float(r));
        sl.pixel_end = pkt.mask_pixels.size();
        pkt.slices.push_back(sl);
        // ...and the door mask the detector puts on the same front (the whole image: a front labelled both door and <class> hides nothing)
        MaskSlice dm; dm.label = "door"; dm.source = 0; dm.pixel_begin = pkt.mask_pixels.size();
        for (int c = 0; c < kW; c += 2) for (int r = 0; r < kH; r += 2) pkt.mask_pixels.emplace_back(float(c), float(r));
        dm.pixel_end = pkt.mask_pixels.size();
        pkt.slices.push_back(dm);
    }
    std::vector<std::pair<std::uint64_t, rc::DoorFitState*>> doors;
    const DetectorTable det = default_detectors();
    const CameraIntrinsics cam = zed_cam();
    const Vec2f door_xy = th.aperture.centre_xy();
    Run out;
    PlaceBelief pb;
    int visit = 0;
    for (const Vec2f& at : standpoints)
    {
        const Mat4d body = body_pose(at, door_xy);
        const std::optional<Mat4d> rtz = body * lift(1.2);
        const ObjectCover oc = object_cover(rtz->block<3, 1>(0, 3), th.aperture, objects);
        out.hidden.push_back(oc.hidden);
        out.conf.push_back(oc.confusion);
        out.zed_view.push_back(0.0f);
        for (int k = 0; k < frames; ++k)
        {
            const ExistenceScene scene{cfg, rtz, cam, pkt, kRoom, rc::door::RoomBand{cfg.exist_wall_thickness_m, cfg.exist_boundary_sigma_m}, doors};
            ExistenceFrame fr{scene, cfg, det};
            fr.zed_ran = true; fr.zed_spec = camera_spec(cam);
            std::vector<FrameDetection> dets;
            if (hits) dets.push_back({door_xy, -1.0f, 0});
            fr.dets = dets;
            if (visit >= objects_from_view) fr.objects = objects;   // a node born later: the earlier frames ran without it
            const auto t = observe_place(pb, th, fr, visit, 0.0f, nullptr);
            if (std::isfinite(t.zed_dl)) { out.zed += t.zed_dl; out.zed_view.back() += t.zed_dl; }
            out.ledgers.push_back(pb.ledger.serialise());
            out.Ls.push_back(pb.L());
        }
        ++visit;
    }
    out.L = pb.L();
    return out;
}

int main()
{
    const bool off = std::getenv("DOOR_CONFUSION_OFF") != nullptr;   // the red run: the term off where (a)-(c) expect it on
    const rc::DoorConfig dc;
    // ── (e) the class of a node and its generic prior ─────────────────────────────────────────────────────────────────────────────
    CHECK(object_class("refrigerator_26") == "refrigerator");
    CHECK(object_class("chair_325") == "chair");
    CHECK(object_class("dining_set_0") == "dining_set");
    CHECK(object_class("kitchen") == "kitchen");
    CHECK(std::abs(confusion_prior("refrigerator").mean() - 0.5f) < 1e-6f);
    CHECK(std::abs(confusion_prior("chair").mean() - 0.1f) < 1e-6f);
    CHECK(confusion_prior("cabinet").mean() > confusion_prior("table").mean());

    const std::vector<Vec2f> views{stand(3.0f, 0.0f, 1.0f), stand(3.0f, -25.0f, 1.0f), stand(3.0f, 25.0f, 1.0f)};
    // ── (a) a fridge covering the place: door_22's case. The place was fitted to the fridge front (its width), the fridge (0.68 x 0.60 x
    //    1.90 m) stands against the wall over it. A door mask in every frame. ──
    {
        const rc::DoorFitState th = typical_door_at({1.0f, kWallY}, 0.68f, dc.door_prior_h_m, kRoom);
        const std::vector<rc::exclusion::Claim> fridge{box("refrigerator_26", 1.0f, 5.0f - 0.30f, 0.68f, 0.60f, 1.90f)};
        const Run none = run(false, th, fridge, views, 10), cf = run(not off, th, fridge, views, 10);
        std::print("(a) fridge over the place: hidden {:.3f}/{:.3f}/{:.3f} | ZED sum off {:+.3f} on {:+.6f} | L off {:+.3f} on {:+.3f}\n",
                   cf.hidden[0], cf.hidden[1], cf.hidden[2], none.zed, cf.zed, none.L, cf.L);
        CHECK(none.zed > 0.0f);                              // without the term the fridge front's masks support a door
        // face-on, the fridge hides the whole aperture: the masks are the fridge's — no hit, and no miss either (occlusion holds)
        CHECK(cf.hidden[0] == 1.0f and cf.zed_view[0] == 0.0f);
        // obliquely a sliver of the aperture shows above the fridge's top corner: a view's ZED term (one trial: at most its hit constant)
        // is bounded by the model itself, ln[(q' + c - q'c)/(f' + c - f'c)] <= ln(1 + (1 - o) h / c), h the hit rate (q' <= (1 - o) h, f' >= 0)
        for (std::size_t v = 0; v < cf.hidden.size(); ++v)
        {
            const double bound = std::log1p((1.0 - cf.hidden[v]) * default_detectors().zed.hit_rate / std::max(1e-9f, cf.conf[v]));
            std::print("    view {}: o {:.3f} c {:.3f} ZED {:+.5f} (model bound {:.5f}; off {:+.3f})\n", v, cf.hidden[v], cf.conf[v], cf.zed_view[v], bound, none.zed_view[v]);
            // (the bound is the one-trial hit constant's; under Existence.ViewRateModel a view is a multi-frame marginal: less than without the term)
            CHECK(cf.hidden[v] > 0.0f and (dc.exist_view_rate_model ? cf.zed_view[v] < none.zed_view[v] : cf.zed_view[v] <= bound + 1e-6));
        }
        CHECK(cf.L < none.L);
    }
    // ── (b) a real door (0.85 m) beside a chair (0.5 x 0.5 x 0.9 m, 0.4 m beside the jamb, 0.4 m out from the wall) ──
    {
        std::vector<Vec2f> views_b = views;
        views_b.push_back(stand(2.0f, 60.0f, 1.0f));
        const rc::DoorFitState th = typical_door_at({1.0f, kWallY}, 0.85f, dc.door_prior_h_m, kRoom);
        const std::vector<rc::exclusion::Claim> chair{box("chair_3", 1.0f + 0.425f + 0.40f + 0.25f, 5.0f - 0.40f - 0.25f, 0.5f, 0.5f, 0.9f)};
        const Run none = run(false, th, chair, views_b, 10), cf = run(not off, th, chair, views_b, 10);
        std::print("(b) door beside a chair: hidden {:.3f}/{:.3f}/{:.3f}/{:.3f} | ZED sum off {:+.3f} on {:+.3f} | L off {:+.3f} on {:+.3f}\n",
                   cf.hidden[0], cf.hidden[1], cf.hidden[2], cf.hidden[3], none.zed, cf.zed, none.L, cf.L);
        CHECK(none.zed > 0.0f and cf.zed > 0.0f);
        CHECK(cf.L > 0.0f);                                  // still a door by the decision line
        // a standpoint from which the chair hides nothing scores exactly as without the term (the first view: its frames come first)
        // from low on the chair's side (2 m, 60 deg) the chair hides the door's lower part
        CHECK(cf.hidden[3] > 0.0f and cf.hidden[3] < 1.0f);
        CHECK(cf.hidden[0] == 0.0f and cf.ledgers[9] == none.ledgers[9] and cf.Ls[9] == none.Ls[9]);
    }
    // ── (c) a real door next to a fridge: the fridge against the wall 5 cm beyond the jamb (adjacent, no overlap) ──
    {
        const rc::DoorFitState th = typical_door_at({1.0f, kWallY}, 0.85f, dc.door_prior_h_m, kRoom);
        const std::vector<rc::exclusion::Claim> fridge{box("refrigerator_26", 1.0f + 0.425f + 0.05f + 0.34f, 5.0f - 0.30f, 0.68f, 0.60f, 1.90f)};
        const Run none = run(false, th, fridge, views, 10), cf = run(not off, th, fridge, views, 10);
        std::print("(c) door next to a fridge: hidden {:.3f}/{:.3f}/{:.3f} | ZED sum off {:+.3f} on {:+.3f} | L off {:+.3f} on {:+.3f}\n",
                   cf.hidden[0], cf.hidden[1], cf.hidden[2], none.zed, cf.zed, none.L, cf.L);
        CHECK(none.zed > 0.0f and cf.zed > 0.0f);
        CHECK(cf.L > 0.0f);
        CHECK(cf.hidden[0] == 0.0f and cf.ledgers[9] == none.ledgers[9] and cf.Ls[9] == none.Ls[9]);
        // from the fridge's side (+25 deg) the fridge hides part of the door: the hits there are worth less, never nothing
        CHECK(cf.hidden[2] > 0.0f and cf.hidden[2] < 1.0f);
    }
    // ── (d) no object on the sightlines: the term ON is today's arithmetic exactly. No objects at all, and an object BEHIND the camera
    //    (it is on no sightline to the place); hits and misses. ──
    {
        const rc::DoorFitState th = typical_door_at({1.0f, kWallY}, 0.85f, dc.door_prior_h_m, kRoom);
        const std::vector<rc::exclusion::Claim> behind{box("wardrobe_1", 1.0f, -4.5f, 1.0f, 0.6f, 2.0f)};
        for (const bool hits : {true, false})
            for (const auto& objs : {std::vector<rc::exclusion::Claim>{}, behind})
            {
                const Run a = run(false, th, objs, views, 10, hits), b = run(true, th, objs, views, 10, hits);
                bool same = a.ledgers.size() == b.ledgers.size();
                for (std::size_t i = 0; same and i < a.ledgers.size(); ++i) same = a.ledgers[i] == b.ledgers[i] and a.Ls[i] == b.Ls[i];
                std::print("(d) hits={} objects={}: identical ledgers and L over {} frames: {}\n", hits, objs.size(), a.ledgers.size(), same);
                CHECK(same);
            }
    }

    // ── (f) RE-PRICE PAST VIEWS (owner 12-13, fix 1): the fridge node is born AFTER the door's first views (tourDM p1: refrigerator_26 36 s
    //    into the run, door_22 earlier). The ledger keeps every view's raw detector sums and re-derives their cover from the CURRENT claims,
    //    so the history must not matter: a run where the fridge arrives at view 3 ends with EXACTLY the ledger of a run where it was there
    //    from the first frame (q ⊕ c and f_eff are linear in q, view_ledger.h apply_cover). What the model then says of the place: every
    //    face-on view fully hidden by the fridge is worth exactly 0 (ρ = f̄/q̄ = 1), the oblique ones at most ln(1 + (1 − o)·hr/c) as in (a);
    //    with no other channel, L sits at the prior: occlusion holds, a door the fridge hides is neither confirmed nor refuted. ──
    {
        const rc::DoorFitState th22 = typical_door_at({1.0f, kWallY}, 0.68f, dc.door_prior_h_m, kRoom);
        const std::vector<rc::exclusion::Claim> fridge{box("refrigerator_26", 1.0f, 5.0f - 0.30f, 0.68f, 0.60f, 1.90f)};
        const std::vector<Vec2f> six{stand(3.0f, 0.0f, 1.0f), stand(3.0f, -25.0f, 1.0f), stand(3.0f, 25.0f, 1.0f),
                                     stand(2.5f, 10.0f, 1.0f), stand(2.5f, -10.0f, 1.0f), stand(3.5f, 0.0f, 1.0f)};
        const Run late = run(not off, th22, fridge, six, 30, true, 3), always = run(not off, th22, fridge, six, 30, true, 0),
                  never = run(not off, th22, {}, six, 30, true, 0);
        std::print("(f) door_22 with the fridge born after 3 views: L {:+.4f}; fridge known from the start {:+.4f}; no fridge {:+.4f}\n",
                   late.L, always.L, never.L);
        CHECK(std::abs(late.L - always.L) < 1e-4f);                       // history-independent: the late node re-prices the early views
        CHECK(late.L < never.L);
        // a real door 1.2 m from a fridge that arrives later: its views never had the fridge on a sightline, so nothing changes
        const std::vector<rc::exclusion::Claim> beside{box("refrigerator_26", 1.0f + 0.5f + 0.7f + 0.34f, 5.0f - 0.30f, 0.68f, 0.60f, 1.90f)};
        const Run real_late = run(not off, th22, beside, six, 30, true, 3);
        std::print("    a real door with a fridge born beside it later: L {:+.4f} (no fridge {:+.4f})\n", real_late.L, never.L);
        CHECK(std::abs(real_late.L - never.L) < 1e-4f);
        // a REMEMBERED ledger (serialised before the fridge existed, the CV1 raw block) re-prices the same way once a reader has the claim
        const auto parsed = ViewLedger::parse(never.ledgers.back(), false, false);
        const auto parsed_always = ViewLedger::parse(always.ledgers.back(), false, false);
        CHECK(parsed.has_value() and parsed_always.has_value() and never.ledgers.back().find(" CV2 ") != std::string::npos);
        if (parsed and parsed_always)
        {
            ViewLedger L = *parsed;
            L.view_rate_model = dc.exist_view_rate_model;
            L.apply_cover(th22.aperture.centre_xy(), th22.aperture.across_u(), false, [&](const Eigen::Vector3d& cam)
            { const ObjectCover oc = object_cover(cam, th22.aperture, fridge); return std::pair{oc.hidden, oc.confusion}; });
            ViewLedger A = *parsed_always;
            A.view_rate_model = dc.exist_view_rate_model;
            A.apply_cover(th22.aperture.centre_xy(), th22.aperture.across_u(), false, [&](const Eigen::Vector3d& cam)
            { const ObjectCover oc = object_cover(cam, th22.aperture, fridge); return std::pair{oc.hidden, oc.confusion}; });
            for (std::size_t i = 0; i < L.views().size(); ++i) { L.recompute(i, false); A.recompute(i, false); }
            std::print("    remembered without the fridge, re-priced on restore: Sc {:+.4f}; remembered with it {:+.4f}\n", L.perceptual_sum(), A.perceptual_sum());
            CHECK(std::abs(L.perceptual_sum() - A.perceptual_sum()) < 1e-3f);
        }
    }
    // ── (g) CONFUSION FROM THE IMAGE (owner 12-13, fix 2): a retina mask of a panel-front class over the door's predicted pixels is a
    //    confusing cause with the class's generic prior, node or no node. ──
    {
        const rc::DoorFitState th = typical_door_at({1.0f, kWallY}, 0.85f, dc.door_prior_h_m, kRoom);
        const std::vector<Vec2f> face{stand(3.0f, 0.0f, 1.0f), stand(2.5f, 0.0f, 1.0f), stand(3.5f, 0.0f, 1.0f)};
        const Run plain = run(not off, th, {}, views, 30);
        //  a wardrobe-like front no agent models: retina labels it "cabinet" over the whole image
        const Run cab = run(not off, th, {}, views, 30, true, 0, "cabinet", 0, kW);
        //  a non-panel class over the same pixels is not a cause (chair: not on the list)
        const Run chair = run(not off, th, {}, views, 30, true, 0, "chair", 0, kW);
        //  a fridge mask BESIDE the door: the left 200 columns, which the door's pixels never reach from these standpoints
        const Run beside = run(not off, th, {}, views, 30, true, 0, "refrigerator", 0, 200);
        std::print("(g) image cause: plain L {:+.3f}; under a cabinet mask {:+.3f}; under a chair mask {:+.3f}; fridge mask beside {:+.3f}\n",
                   plain.L, cab.L, chair.L, beside.L);
        CHECK(cab.L < plain.L - 1.0f);                         // the panel front explains the masks
        CHECK(std::abs(chair.L - plain.L) < 1e-5f);            // not a panel-front class: no cause
        CHECK(std::abs(beside.L - plain.L) < 1e-5f);           // not on the door's pixels: no cause
        //  the fridge seen in the image BEFORE its node exists, and after: ONE cause per sample. Face-on views, where the node hides the
        //  whole aperture (o = 1): mask + node is exactly the node alone (the image explains only what no modelled object hides)
        const std::vector<rc::exclusion::Claim> fridge{box("refrigerator_26", 1.0f, 5.0f - 0.30f, 0.68f, 0.60f, 1.90f)};
        const rc::DoorFitState th22 = typical_door_at({1.0f, kWallY}, 0.68f, dc.door_prior_h_m, kRoom);
        const Run node_only = run(not off, th22, fridge, face, 30), both_late = run(not off, th22, fridge, face, 30, true, 1, "refrigerator", 0, kW);
        const Run mask_only = run(not off, th22, {}, face, 30, true, 0, "refrigerator", 0, kW), none22 = run(not off, th22, {}, face, 30);
        std::print("    fridge: no cause {:+.4f}; mask only (before the node) {:+.4f}; node only {:+.4f}; mask + node born at view 1 {:+.4f}\n",
                   none22.L, mask_only.L, node_only.L, both_late.L);
        CHECK(mask_only.L < none22.L - 1.0f);
        CHECK(std::abs(both_late.L - node_only.L) < 1e-4f);
    }
    if (fails == 0) std::print("test_door_object_confusion: all passed\n");
    else std::print("test_door_object_confusion: {} FAILURE(S)\n", fails);
    return fails == 0 ? 0 : 1;
}
