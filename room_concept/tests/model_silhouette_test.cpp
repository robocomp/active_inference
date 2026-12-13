// model_silhouette_test.cpp — the ZED overlay's model z-buffer (src/model_silhouette.h), on synthetic scenes.
//
//   make -C build model_silhouette_test && ../bin/model_silhouette_test
//
// Cases:
//   1. a box fully behind a wall is hidden (and the same box with no wall is not);
//   2. a chair (the REAL chair.concept.toml part model) partly behind a table top shows exactly its visible share:
//      every chair pixel the table took is a pixel where the table is nearer, and no other;
//   3. one part's silhouette area matches the analytic pinhole projection of its face;
//   4. a wall crossing the camera plane is near-clipped, not mirrored;
//   5. a segment on the floor behind an object is cut where the object hides it.
// Pure: Eigen + the manifest readers, no Qt, no DSR. Runs under the user's locale like the agent (CLAUDE.md, locale rule).
#include "model_silhouette.h"

#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <string>

#ifndef RC_MANIFEST_DIR
#error "RC_MANIFEST_DIR must point at common/concept_manifest"
#endif

namespace
{
int g_fail = 0;
void check(bool ok, const char* what)
{
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (not ok) ++g_fail;
}

// Camera frame as DSR::CameraAPI: x right, y FORWARD (depth), z up. A 1280×720 pinhole, f = 500 px.
constexpr int   kW = 1280, kH = 720;
constexpr float kF = 500.0f;
const rc::overlay::Projector kPinhole = [](const Eigen::Vector3f& p) -> std::optional<Eigen::Vector2f>
{
    if (not (p.y() > 1e-6f)) return std::nullopt;
    return Eigen::Vector2f(kF * p.x() / p.y() + 0.5f * kW, 0.5f * kH - kF * p.z() / p.y());
};

// Object pose: base centre (x, y, z_base) and yaw, as the RT edge gives it.
Eigen::Affine3f pose(float x, float y, float z, float yaw = 0.0f)
{
    Eigen::Affine3f T = Eigen::Affine3f::Identity();
    T.translate(Eigen::Vector3f(x, y, z));
    T.rotate(Eigen::AngleAxisf(yaw, Eigen::Vector3f::UnitZ()));
    return T;
}

// A vertical wall quad facing the camera at depth y, as two triangles.
std::vector<rc::overlay::Tri> wall_at(float y, float x0, float x1, float z0, float z1)
{
    return {rc::overlay::Tri{Eigen::Vector3f(x0, y, z0), Eigen::Vector3f(x1, y, z0), Eigen::Vector3f(x1, y, z1)},
            rc::overlay::Tri{Eigen::Vector3f(x0, y, z0), Eigen::Vector3f(x1, y, z1), Eigen::Vector3f(x0, y, z1)}};
}
}  // namespace

int main()
{
    std::setlocale(LC_ALL, "");   // the agent runs under es_ES (decimal COMMA); the manifest reader must not care
    using namespace rc::overlay;

    // ── 1. a box fully behind a wall ───────────────────────────────────────────────────────────────────
    {
        const auto box = object_solid_tris(pose(0.0f, 5.0f, -0.5f), 1.0f, 1.0f, 1.0f, 0.0f, nullptr);
        DepthRaster alone(kW, kH, 1);
        alone.add_triangles(box, 1, kPinhole);
        DepthRaster scene(kW, kH, 1);
        scene.add_triangles(wall_at(3.0f, -5.0f, 5.0f, -3.0f, 3.0f), 0, kPinhole);
        scene.add_triangles(box, 1, kPinhole);
        check(alone.count(1) > 1000, "1a. a box with nothing in front of it is drawn");
        check(scene.count(1) == 0, "1b. the same box behind a wall is hidden entirely");
        // Insertion order must not matter: the z-buffer, not the painter's order, decides.
        DepthRaster rev(kW, kH, 1);
        rev.add_triangles(box, 1, kPinhole);
        rev.add_triangles(wall_at(3.0f, -5.0f, 5.0f, -3.0f, 3.0f), 0, kPinhole);
        check(rev.count(1) == 0 and rev.count(0) == scene.count(0), "1c. ...whichever is drawn first");
    }

    // ── 2. a chair partly behind a table top (the chair's REAL part model) ───────────────────────────────
    {
        const std::string chair_path = std::string(RC_MANIFEST_DIR) + "/chair.concept.toml";
        const std::string table_path = std::string(RC_MANIFEST_DIR) + "/table.concept.toml";
        const auto chair = load_class_parts(chair_path);
        const auto table = load_class_parts(table_path);
        check(chair.has_value() and chair->parts.size() == 6, "2a. chair manifest: 6 parts (seat, back, four legs)");
        check(table.has_value() and table->parts.size() == 2, "2b. table manifest: top + base region");
        if (chair and table)
        {
            // Chair facing the camera (+y is its BACK, so yaw 0 puts the backrest away from the camera), 4 m out; a 0.75 m table
            // in front of it at 2.5 m, the camera at 1.2 m above the floor looking level. The table top covers the seat, not the
            // backrest above it.
            const float cam_z = 1.2f;
            const auto chair_tris = object_solid_tris(pose(0.0f, 4.0f, -cam_z), 0.483f, 0.483f, 0.80f, 0.0f, &*chair);
            const auto table_tris = object_solid_tris(pose(0.0f, 2.5f, -cam_z), 1.2f, 0.8f, 0.75f, 0.0f, &*table);
            DepthRaster chair_only(kW, kH, 1), table_only(kW, kH, 1), both(kW, kH, 1);
            chair_only.add_triangles(chair_tris, 1, kPinhole);
            table_only.add_triangles(table_tris, 2, kPinhole);
            both.add_triangles(chair_tris, 1, kPinhole);
            both.add_triangles(table_tris, 2, kPinhole);
            const std::size_t n_alone = chair_only.count(1), n_vis = both.count(1);
            std::size_t expected_hidden = 0, wrong = 0;
            for (int y = 0; y < kH; ++y)
                for (int x = 0; x < kW; ++x)
                {
                    if (chair_only.id_at(x, y) != 1) continue;
                    const bool table_nearer = table_only.id_at(x, y) == 2 and table_only.depth_at(x, y) < chair_only.depth_at(x, y);
                    if (table_nearer) ++expected_hidden;
                    if (table_nearer == (both.id_at(x, y) == 1)) ++wrong;   // hidden iff the table is nearer
                }
            std::printf("     chair alone %zu px, visible %zu px (share %.2f), hidden by the table %zu px\n", n_alone, n_vis,
                        n_alone ? double(n_vis) / double(n_alone) : 0.0, expected_hidden);
            check(n_vis > 0 and n_vis < n_alone, "2c. the chair is PARTLY hidden");
            check(n_vis + expected_hidden == n_alone and wrong == 0, "2d. exactly the pixels where the table is nearer are hidden");
            // The parts, not the box: between the legs (below the seat, inside the chair's footprint) a part model is see-through.
            DepthRaster chair_box(kW, kH, 1);
            chair_box.add_triangles(object_solid_tris(pose(0.0f, 4.0f, -cam_z), 0.483f, 0.483f, 0.80f, 0.0f, nullptr), 1, kPinhole);
            check(chair_box.count(1) > n_alone + n_alone / 10, "2e. the chair's part silhouette is smaller than its box (air between the legs)");
            // The table's base REGION is no solid: the table is its top only, so a point under the top, between the legs, is see-through.
            const auto [ux, uy] = std::pair{kW / 2, int(0.5f * kH - kF * (0.3f - cam_z) / 2.1f)};   // 0.3 m up, at the table's front face
            check(table_only.id_at(ux, uy) != 2, "2f. the table's base region claims no pixel (the model commits to no base form)");
        }
    }

    // ── 3. a part's silhouette area against the analytic projection ───────────────────────────────────────
    {
        // One part: half the width, centred at x_f = 0.25 (to the right), z from 20 % to 80 % of the height. Seen face-on from
        // a camera level with its centre, the silhouette is exactly the front face: (f·w_part/d) × (f·h_part/d), d its distance.
        ClassParts one;
        one.parts.push_back({"p", 0.25f, 0.0f, 0.5f, 1.0f, 0.2f, 0.8f});
        const float w = 1.2f, d = 0.6f, h = 1.0f, y_c = 4.0f;
        const float z_mid = 0.5f;   // the part's z centre ((0.2+0.8)/2 · h); place the camera level with it
        const auto tris = object_solid_tris(pose(0.0f, y_c, -z_mid), w, d, h, 0.0f, &one);
        DepthRaster r(kW, kH, 1);
        r.add_triangles(tris, 7, kPinhole);
        const float face_d = y_c - 0.5f * d;
        const double sx = double(kF * 0.5f * w / face_d), sy = double(kF * 0.6f * h / face_d);   // the face's projected sides (px)
        const double analytic = sx * sy;
        const double got = double(r.count(7));
        std::printf("     part silhouette %.0f px vs analytic %.0f px (%.2f %%)\n", got, analytic, 100.0 * (got - analytic) / analytic);
        // Pixel-centre sampling can gain or lose at most one column and one row of the rectangle: |err| <= sx + sy + 1.
        check(std::abs(got - analytic) <= sx + sy + 1.0, "3a. one part's pixel area = the analytic projection, within one row + one column");
        // ...and it sits where x_f says: its pixel centroid is at f·(0.25·w)/d right of the principal point.
        const auto st = r.stats(8);
        const double cx = st[7].n ? st[7].sx / double(st[7].n) : 0.0;
        check(std::abs(cx - (0.5 * kW + kF * 0.25f * w / face_d)) < 1.0, "3b. ...centred where x_f puts it");
        // The reduced-resolution raster measures the same area at its own scale.
        DepthRaster half(kW, kH, 2);
        half.add_triangles(tris, 7, kPinhole);
        const double half_bound = 4.0 * (0.5 * sx + 0.5 * sy + 1.0);   // the same one row + one column, in half-resolution pixels
        check(std::abs(4.0 * double(half.count(7)) - analytic) <= half_bound, "3c. a downscale-2 raster agrees, within its own row + column");
    }

    // ── 4. a wall crossing the camera plane ──────────────────────────────────────────────────────────────
    {
        // A wall running from 2 m BEHIND the camera to 4 m in front, along x = 1 (to the right). Unclipped, the corners behind
        // the camera project mirrored onto the LEFT half; clipped, the wall stays on the right.
        const std::vector<Tri> side = {
            Tri{Eigen::Vector3f(1.0f, -2.0f, -1.0f), Eigen::Vector3f(1.0f, 4.0f, -1.0f), Eigen::Vector3f(1.0f, 4.0f, 1.0f)},
            Tri{Eigen::Vector3f(1.0f, -2.0f, -1.0f), Eigen::Vector3f(1.0f, 4.0f, 1.0f), Eigen::Vector3f(1.0f, -2.0f, 1.0f)}};
        DepthRaster r(kW, kH, 1);
        r.add_triangles(side, 3, kPinhole);
        std::size_t left = 0;
        for (int y = 0; y < kH; ++y)
            for (int x = 0; x < kW / 2 - 1; ++x) left += r.id_at(x, y) == 3;
        check(r.count(3) > 0 and left == 0, "4. a wall through the camera plane is near-clipped (nothing mirrored to the left)");
    }

    // ── 5. a floor segment behind an object ─────────────────────────────────────────────────────────────
    {
        const float cam_z = 1.2f;
        DepthRaster r(kW, kH, 1);
        r.add_triangles(object_solid_tris(pose(0.0f, 3.0f, -cam_z), 1.0f, 1.0f, 1.0f, 0.0f, nullptr), 1, kPinhole);
        // A floor line across the view at 5 m: its middle runs behind the box, its ends are clear.
        const Eigen::Vector3f a(-4.0f, 5.0f, -cam_z), b(4.0f, 5.0f, -cam_z);
        const auto pieces = r.visible_pieces(a, b, kPinhole);
        float vis_len = 0.0f;
        for (const auto& [p, q] : pieces) vis_len += (q - p).norm();
        std::printf("     floor line: %zu visible piece(s), %.2f of 8.00 m\n", pieces.size(), vis_len);
        // The box (1 m wide, its front face at 2.5 m, its rear face at 3.5 m) shadows the floor line at 5 m over |x| < 0.5·5/2.5
        // = 1.0 m (rays through the front face) and certainly over |x| < 0.5·5/3.5 ≈ 0.71 m; the visible length is between.
        check(pieces.size() == 2, "5a. the floor line is cut into two pieces by the box");
        check(vis_len > 8.0f - 2.0f * 1.0f - 0.15f and vis_len < 8.0f - 2.0f * 0.71f + 0.15f, "5b. ...and loses the box's shadow, no more");
        DepthRaster empty(kW, kH, 1);
        check(empty.visible_pieces(a, b, kPinhole).size() == 1, "5c. with nothing in front the line is one piece");
    }

    // ── 6. cost: a furnished room, as the overlay builds it each frame ─────────────────────────────────────────
    {
        // 4 walls of a 6 × 8 m room around the camera + 4 beyond them (another room), 30 objects (chairs and tables alternating,
        // their real part models), the ZED's 1280 × 720 at the overlay's downscale 2. Measures raster + compose, not drawing.
        const auto chair = load_class_parts(std::string(RC_MANIFEST_DIR) + "/chair.concept.toml");
        const auto table = load_class_parts(std::string(RC_MANIFEST_DIR) + "/table.concept.toml");
        std::vector<std::vector<Tri>> objects;
        for (int i = 0; i < 30; ++i)
        {
            const float x = -2.5f + 0.17f * float(i), y = 1.5f + 0.2f * float(i % 10);
            objects.push_back(i % 2 ? object_solid_tris(pose(x, y, -1.2f, 0.3f * float(i)), 0.48f, 0.48f, 0.8f, 0.0f, chair ? &*chair : nullptr)
                                    : object_solid_tris(pose(x, y, -1.2f, 0.3f * float(i)), 1.2f, 0.8f, 0.75f, 0.0f, table ? &*table : nullptr));
        }
        std::vector<std::vector<Tri>> walls = {wall_at(6.0f, -3.0f, 3.0f, -1.2f, 1.3f), wall_at(9.0f, -3.0f, 3.0f, -1.2f, 1.3f)};
        for (const float x : {-3.0f, 3.0f, -6.0f, 6.0f})
            walls.push_back({Tri{Eigen::Vector3f(x, -2.0f, -1.2f), Eigen::Vector3f(x, 6.0f, -1.2f), Eigen::Vector3f(x, 6.0f, 1.3f)},
                             Tri{Eigen::Vector3f(x, -2.0f, -1.2f), Eigen::Vector3f(x, 6.0f, 1.3f), Eigen::Vector3f(x, -2.0f, 1.3f)}});
        std::vector<std::uint32_t> fill(64, 0x40806040u), edge(64, 0xC0806040u), img;
        constexpr int kReps = 50;
        const auto t0 = std::chrono::steady_clock::now();
        std::size_t sink = 0;
        for (int rep = 0; rep < kReps; ++rep)
        {
            DepthRaster r(kW, kH, 2);
            int id = 0;
            for (const auto& w : walls) r.add_triangles(w, id++, kPinhole);
            for (const auto& o : objects) r.add_triangles(o, id++, kPinhole);
            r.compose_argb(fill, edge, img);
            sink += r.stats(id)[0].n;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kReps;
        std::size_t n_tris = 0;
        for (const auto& o : objects) n_tris += o.size();
        std::printf("     cost: %.2f ms/frame (%zu object triangles, 640x360 buffer; sink %zu)\n", ms, n_tris, sink);
        check(ms < 15.0, "6. raster + compose of a furnished room fits a 20 Hz overlay frame with room to spare (< 15 ms)");
    }

    std::printf("%s (%d failure%s)\n", g_fail ? "FAILED" : "ALL PASS", g_fail, g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
