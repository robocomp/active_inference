/*
 * model_silhouette.h — the room MODEL as the camera would see it: every modelled surface (walls, and each object's PART solid)
 * rasterised into one depth buffer, so each pixel carries the id of the NEAREST model surface along its ray and its depth.
 * The ZED overlay (camera_visualizer.cpp) draws from it: a wall or an object is painted only where it is the nearest model
 * surface, so an object behind a wall, or a chair behind a table, shows only the share of it the camera could see.
 *
 * ★OCCLUSION IS A DEPTH BUFFER, NOT A RULE. Nothing here decides "a wall hides what is behind it" or "objects are drawn after
 *   walls": every surface writes its depth, the nearest wins per pixel, and insertion order cannot change the picture.
 *
 * ★THE OBJECT SOLID IS THE CLASS PART MODEL, THE ONE THE COUNTABLE ENGINE USES. The parts come from the class manifest's
 *   [[shape.part]] rows and [prior.headboard] (common/concept_manifest/shape_parts.h, back_panel.h), laid out on the published
 *   box by rc::ai::parts::carve_parts (common/ai_belief/parts_geometry.h) — the SAME function the engine's existence carve
 *   calls, so the overlay cannot drift from the model: a chair is its seat, backrest and four legs; a table its top (its base
 *   is a support REGION, which claims no solid, so the overlay draws none); a bed its mattress + footboard + headboard. A class
 *   with no manifest, or no rows, is its whole box — the same fallback carve_parts gives.
 *
 * Camera frame as DSR::CameraAPI: x right, y FORWARD (depth), z up. The caller transforms room → camera and owns the projection
 * (a pinhole CameraAPI::project). Triangles are near-clipped in 3-D at y = near_m BEFORE projecting, so a surface crossing the
 * camera plane is cut rather than mirrored. Depth is interpolated perspective-correctly (1/y is affine in a pinhole image).
 *
 * Header-only, pure (Eigen + the textual manifest readers): no Qt, no DSR, no OpenCV — tests/model_silhouette_test.cpp runs the
 * same code the overlay runs.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "../../common/ai_belief/parts_geometry.h"           // rc::ai::parts::Table, carve_parts
#include "../../common/concept_manifest/shape_parts.h"       // rc::manifest::ShapePart, load_shape_parts
#include "../../common/concept_manifest/back_panel.h"        // rc::manifest::BackPanel, load_back_panel

namespace rc::overlay
{
using Tri = std::array<Eigen::Vector3f, 3>;
// Camera-frame point (y forward) → FULL-resolution pixel, or nullopt (behind / not finite). Called only on near-clipped points.
using Projector = std::function<std::optional<Eigen::Vector2f>(const Eigen::Vector3f&)>;

// ── The class part model ───────────────────────────────────────────────────────────────────────────────────────────────────
struct ClassParts
{
    std::vector<rc::manifest::ShapePart>   parts;   // [[shape.part]] (support regions included; carve_parts skips them)
    std::optional<rc::manifest::BackPanel> panel;   // [prior.headboard]
};

// Read a class manifest. nullopt when it cannot be opened or a table is malformed (the caller falls back to the box and says
// so once). Numbers go through the manifest readers' std::from_chars (locale-safe).
inline std::optional<ClassParts> load_class_parts(const std::string& path)
{
    try
    {
        bool opened = false;
        ClassParts c;
        c.panel = rc::manifest::load_back_panel(path, &opened);
        if (not opened) return std::nullopt;
        c.parts = rc::manifest::load_shape_parts(path);
        return c;
    }
    catch (const std::exception&) { return std::nullopt; }
}

// The 12 triangles of an axis-aligned box (centre c, half extents hf) in a local frame, mapped by T.
inline void append_box(std::vector<Tri>& out, const Eigen::Affine3f& T, const Eigen::Vector3f& c, const Eigen::Vector3f& hf)
{
    std::array<Eigen::Vector3f, 8> v;
    for (int i = 0; i < 8; ++i)
        v[i] = T * (c + Eigen::Vector3f((i & 1) ? hf.x() : -hf.x(), (i & 2) ? hf.y() : -hf.y(), (i & 4) ? hf.z() : -hf.z()));
    static constexpr int faces[6][4] = {{0, 1, 3, 2}, {4, 6, 7, 5}, {0, 4, 5, 1}, {2, 3, 7, 6}, {0, 2, 6, 4}, {1, 5, 7, 3}};
    for (const auto& f : faces)
    {
        out.push_back(Tri{v[f[0]], v[f[1]], v[f[2]]});
        out.push_back(Tri{v[f[0]], v[f[2]], v[f[3]]});
    }
}

// An object's solid, as triangles in the frame T maps into. The object's local frame is the published one: origin at the
// centre of the footprint, x across the width w, +y toward the BACK across the depth d, z up; the body spans [z_lo, z_lo + h]
// (z_lo = 0 for every base-anchored concept, −h/2 for a centre-anchored bottle). `cls` null ⇒ the whole box.
// The part z fractions scale over the body band, the panel height is absolute from the local origin — carve_parts' contract.
inline std::vector<Tri> object_solid_tris(const Eigen::Affine3f& T, float w, float d, float h, float z_lo, const ClassParts* cls)
{
    rc::ai::parts::Table table;
    if (cls != nullptr)
    {
        table.parts = cls->parts;
        if (cls->panel) { table.panel_h_m = cls->panel->height_m; table.panel_t_m = cls->panel->thickness_m; }
    }
    std::vector<Tri> out;
    for (const auto& b : rc::ai::parts::carve_parts(w, d, z_lo + h, table, z_lo))
        append_box(out, T, Eigen::Vector3f(b.cx, b.cy, 0.5f * (b.z0 + b.z1)),
                   Eigen::Vector3f(0.5f * b.sx, 0.5f * b.sy, 0.5f * (b.z1 - b.z0)));
    return out;
}

// ── The depth buffer ───────────────────────────────────────────────────────────────────────────────────────────────────────
class DepthRaster
{
public:
    // full_w × full_h: the image the projector maps into; the buffer is that divided by `downscale` (≥ 1), rounded up.
    DepthRaster(int full_w, int full_h, int downscale)
        : ds_(std::max(1, downscale)), w_((std::max(0, full_w) + ds_ - 1) / ds_), h_((std::max(0, full_h) + ds_ - 1) / ds_),
          depth_(std::size_t(w_) * std::size_t(h_), kFar), id_(std::size_t(w_) * std::size_t(h_), -1) {}

    int width() const { return w_; }
    int height() const { return h_; }
    int downscale() const { return ds_; }
    int id_at(int x, int y) const { return in(x, y) ? id_[idx(x, y)] : -1; }
    float depth_at(int x, int y) const { return in(x, y) ? depth_[idx(x, y)] : kFar; }   // camera-frame y (m); kFar = empty
    std::size_t count(int id) const { return std::size_t(std::ranges::count(id_, id)); }

    // Rasterise camera-frame triangles under `id`; a pixel takes the id when this surface is nearer than what it holds.
    void add_triangles(std::span<const Tri> tris, int id, const Projector& project, float near_m = 0.05f)
    {
        for (const auto& t : tris) add_triangle(t, id, project, near_m);
    }

    // Is a camera-frame point the nearest model surface (or in front of every one) at its pixel? A point ON a surface passes:
    // the tolerance (abs + rel·depth) absorbs the buffer's sampling of the surface it lies on.
    bool point_visible(const Eigen::Vector3f& p, const Projector& project, float near_m = 0.05f, float tol_abs = 0.03f,
                       float tol_rel = 0.02f) const
    {
        if (not (p.y() > near_m)) return false;
        const auto uv = project(p);
        if (not uv) return false;
        const int x = int(std::floor(uv->x() / float(ds_))), y = int(std::floor(uv->y() / float(ds_)));
        if (not in(x, y)) return true;   // outside the image: not this buffer's to hide
        return p.y() <= depth_at(x, y) + tol_abs + tol_rel * p.y();
    }

    // A camera-frame segment cut into the pieces that are visible (nearest model surface, or nothing in front). Sampled at
    // about every 3 buffer pixels of its projected length; the caller draws each returned piece.
    std::vector<std::pair<Eigen::Vector3f, Eigen::Vector3f>> visible_pieces(const Eigen::Vector3f& a, const Eigen::Vector3f& b,
                                                                           const Projector& project, float near_m = 0.05f) const
    {
        std::vector<std::pair<Eigen::Vector3f, Eigen::Vector3f>> out;
        Eigen::Vector3f p = a, q = b;
        if (not clip_segment(p, q, near_m)) return out;
        const auto up = project(p), uq = project(q);
        if (not up or not uq) return out;
        const float len_px = (*uq - *up).norm() / float(ds_);
        const int n = std::clamp(int(std::ceil(len_px / 3.0f)), 1, 400);
        std::optional<Eigen::Vector3f> start;
        for (int k = 0; k < n; ++k)
        {
            const Eigen::Vector3f s0 = p + (q - p) * (float(k) / float(n)), s1 = p + (q - p) * (float(k + 1) / float(n));
            const bool vis = point_visible(0.5f * (s0 + s1), project, near_m);
            if (vis and not start) start = s0;
            if (not vis and start) { out.emplace_back(*start, s0); start.reset(); }
        }
        if (start) out.emplace_back(*start, q);
        return out;
    }

    // Per-id pixel statistics in FULL-resolution pixels (centres of buffer pixels): count, sums of x and y, and the topmost row.
    struct IdStats { std::size_t n = 0; double sx = 0.0, sy = 0.0; double min_y = std::numeric_limits<double>::infinity(); };
    std::vector<IdStats> stats(int n_ids) const
    {
        std::vector<IdStats> s(std::size_t(std::max(0, n_ids)));
        for (int y = 0; y < h_; ++y)
            for (int x = 0; x < w_; ++x)
            {
                const int id = id_[idx(x, y)];
                if (id < 0 or id >= n_ids) continue;
                auto& e = s[std::size_t(id)];
                const double fx = (x + 0.5) * ds_, fy = (y + 0.5) * ds_;
                ++e.n; e.sx += fx; e.sy += fy; e.min_y = std::min(e.min_y, fy);
            }
        return s;
    }

    // The overlay image at the BUFFER's resolution, 0xAARRGGBB (non-premultiplied): a pixel takes fill[id]; a pixel on an
    // OCCLUDING contour (a 4-neighbour that is empty or farther) takes edge[id]. An internal boundary between two parts of
    // the same object is no contour (same id), so each object reads as one silhouette.
    void compose_argb(std::span<const std::uint32_t> fill, std::span<const std::uint32_t> edge, std::vector<std::uint32_t>& out) const
    {
        out.assign(std::size_t(w_) * std::size_t(h_), 0u);
        for (int y = 0; y < h_; ++y)
            for (int x = 0; x < w_; ++x)
            {
                const int id = id_[idx(x, y)];
                if (id < 0 or std::size_t(id) >= fill.size()) continue;
                const float z = depth_[idx(x, y)];
                const auto farther = [&](int nx, int ny)
                {
                    if (not in(nx, ny)) return false;
                    const int nid = id_[idx(nx, ny)];
                    return nid != id and (nid < 0 or depth_[idx(nx, ny)] > z);
                };
                const bool contour = farther(x - 1, y) or farther(x + 1, y) or farther(x, y - 1) or farther(x, y + 1);
                out[idx(x, y)] = contour and std::size_t(id) < edge.size() ? edge[std::size_t(id)] : fill[std::size_t(id)];
            }
    }

private:
    static constexpr float kFar = std::numeric_limits<float>::infinity();
    int ds_, w_, h_;
    std::vector<float> depth_;
    std::vector<int>   id_;

    bool in(int x, int y) const { return x >= 0 and y >= 0 and x < w_ and y < h_; }
    std::size_t idx(int x, int y) const { return std::size_t(y) * std::size_t(w_) + std::size_t(x); }

    static bool clip_segment(Eigen::Vector3f& p, Eigen::Vector3f& q, float near_m)
    {
        const bool ip = p.y() >= near_m, iq = q.y() >= near_m;
        if (not ip and not iq) return false;
        if (ip and iq) return true;
        const float t = (near_m - p.y()) / (q.y() - p.y());
        const Eigen::Vector3f c = p + t * (q - p);
        (ip ? q : p) = c;
        return true;
    }

    void add_triangle(const Tri& t, int id, const Projector& project, float near_m)
    {
        // Sutherland–Hodgman against y ≥ near: a triangle becomes 0, 3 or 4 vertices.
        std::array<Eigen::Vector3f, 4> poly;
        int n = 0;
        for (int i = 0; i < 3; ++i)
        {
            const Eigen::Vector3f& a = t[std::size_t(i)];
            const Eigen::Vector3f& b = t[std::size_t((i + 1) % 3)];
            const bool ia = a.y() >= near_m, ib = b.y() >= near_m;
            if (ia) poly[std::size_t(n++)] = a;
            if (ia != ib and n < 4) poly[std::size_t(n++)] = a + (b - a) * ((near_m - a.y()) / (b.y() - a.y()));
        }
        if (n < 3) return;
        // Project once; buffer coordinates, and 1/depth for perspective-correct interpolation.
        std::array<Eigen::Vector3f, 4> s;   // (x, y, 1/depth)
        for (int i = 0; i < n; ++i)
        {
            const auto uv = project(poly[std::size_t(i)]);
            if (not uv or not std::isfinite(uv->x()) or not std::isfinite(uv->y())) return;
            s[std::size_t(i)] = Eigen::Vector3f(uv->x() / float(ds_), uv->y() / float(ds_), 1.0f / poly[std::size_t(i)].y());
        }
        for (int i = 1; i + 1 < n; ++i) raster(s[0], s[std::size_t(i)], s[std::size_t(i + 1)], id);
    }

    // Edge-function fill at pixel centres; a pixel on a shared edge is written by both triangles of a quad, harmlessly (the
    // depth test keeps one). Winding-agnostic: the sign of the area orients the edge functions.
    void raster(const Eigen::Vector3f& a, const Eigen::Vector3f& b, const Eigen::Vector3f& c, int id)
    {
        const float area = (b.x() - a.x()) * (c.y() - a.y()) - (b.y() - a.y()) * (c.x() - a.x());
        if (not (std::abs(area) > 1e-9f)) return;
        const int x0 = std::max(0, int(std::floor(std::min({a.x(), b.x(), c.x()}))));
        const int x1 = std::min(w_ - 1, int(std::ceil(std::max({a.x(), b.x(), c.x()}))));
        const int y0 = std::max(0, int(std::floor(std::min({a.y(), b.y(), c.y()}))));
        const int y1 = std::min(h_ - 1, int(std::ceil(std::max({a.y(), b.y(), c.y()}))));
        if (x0 > x1 or y0 > y1) return;
        const float inv = 1.0f / area;
        const auto ef = [](const Eigen::Vector3f& p, const Eigen::Vector3f& q, float x, float y)
        { return (q.x() - p.x()) * (y - p.y()) - (q.y() - p.y()) * (x - p.x()); };
        for (int y = y0; y <= y1; ++y)
        {
            const float py = float(y) + 0.5f;
            for (int x = x0; x <= x1; ++x)
            {
                const float px = float(x) + 0.5f;
                const float w0 = ef(b, c, px, py) * inv, w1 = ef(c, a, px, py) * inv, w2 = ef(a, b, px, py) * inv;
                if (w0 < 0.0f or w1 < 0.0f or w2 < 0.0f) continue;
                const float inv_z = w0 * a.z() + w1 * b.z() + w2 * c.z();
                if (not (inv_z > 0.0f)) continue;
                const float z = 1.0f / inv_z;
                float& dz = depth_[idx(x, y)];
                if (z < dz) { dz = z; id_[idx(x, y)] = id; }
            }
        }
    }
};

}  // namespace rc::overlay
