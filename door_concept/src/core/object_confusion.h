// object_confusion.h — ★A DOOR MASK ON A MODELLED OBJECT IS EXPLAINED BY THAT OBJECT (2026-12-13, door_22; owner ruling 12-13).
// Header-only, DSR-free: the objects are the cycle's foreign claims (DoorCore::claims_, rc::exclusion::Claim — the same set the
// birth filter and the fit's point exclusion read).
//
// door_22 was born in 9 of 9 tours on the front of FRIDGE_0: the ZED's door detector labels a refrigerator front "door" now and then,
// and the legacy likelihood had only two causes for a mask at a place — the door, or an independent false alarm at f = 0.02. A MODELLED
// object standing in front of the place is a third cause the generative model knows about. Per camera and frame, with o the share of the
// place's aperture that object hides from this camera (line of sight, below) and p_k = P(the detector labels an object of class k "door"
// | it is in view):
//   under a door D:  the door reports only through its visible share, q' = q (1 − o)  (occlusion HOLDS: a hidden door is no trial);
//                    false alarms pass the same front end, f' = f_eff(q');
//                    and the object reports a door at the place at rate c = Σ_samples p_k(s) / N  (s hidden by k);
//   under nothing N: f' and the same c.
//   P(mask | D) = q' ⊕ c,  P(mask | N) = f' ⊕ c   (a ⊕ b = a + b − ab: either cause reports)
// so a hit is worth ln[(q' ⊕ c) / (f' ⊕ c)] — 0 when the object hides the whole place (o = 1: both sides are c) — and a miss
// ln[(1 − q') / (1 − f')] (c cancels: a frame without a mask says nothing about the object). With no object on the sightlines o = c = 0
// and both are TODAY's terms exactly (ViewLedger::add_bernoulli keeps the old arithmetic then).
// Explaining-away, not a gate: the hit is still a hit; its likelihood ratio has one more cause in both hypotheses.
//
// p_k: ONE GENERIC BETA PRIOR PER CLASS (owner 12-13: owner-style generic, never measured on graded objects). One frame is one Bernoulli
// trial, whose marginal under p ~ Beta(a, b) is its mean a / (a + b) exactly, so the ledger's per-frame form needs only the mean.
//   · a class whose front is a door-sized panel with hinges and a handle (refrigerator, wardrobe, closet, cabinet, cupboard, kitchen run,
//     dresser, bookcase, shelf): Beta(1, 1) — no knowledge of how often such a front is labelled "door", anything from never to always;
//   · every other class (chair, table, bed, toilet, nightstand, a generated class, …): Beta(1, 9) — rarely, held weakly (ten pseudo-trials).
//   ★ Both are GENERIC, OWNER-APPROVED 12-13, NEVER MEASURED ON GRADED OBJECTS.
// ⚑ Both are PRIORS, not fits; nothing was measured. The class is the node's name without its "_<n>" serial.
//
// o, c: the aperture rectangle (the published aperture: the wall line, floor to lintel) sampled on a kGrid × kGrid lattice of cell
// centres; a sample is hidden by the NEAREST claim box its segment from the camera crosses (an oriented footprint extruded over its
// height band; an unknown band spans every height — claims.h's own rule). No range cutoff, no overlap threshold.
#pragma once
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <limits>
#include <span>
#include <string_view>
#include <Eigen/Dense>
#include "../door_geometry.h"
#include "../../../common/exclusion/claims.h"

namespace rc::door::core
{
struct ConfusionPrior
{
    float a = 1.0f, b = 9.0f;
    [[nodiscard]] float mean() const { return a / (a + b); }
};

/// The class of a node: its name without a trailing "_<digits>" serial ("refrigerator_26" -> "refrigerator").
[[nodiscard]] inline std::string_view object_class(std::string_view node)
{
    const auto us = node.rfind('_');
    if (us == std::string_view::npos or us + 1 >= node.size()) return node;
    const auto tail = node.substr(us + 1);
    return std::ranges::all_of(tail, [](char ch) { return std::isdigit(static_cast<unsigned char>(ch)) != 0; }) ? node.substr(0, us) : node;
}

/// The generic prior of P(the door detector labels an object of this class "door" | it is in view). See the header.
[[nodiscard]] inline ConfusionPrior confusion_prior(std::string_view cls)
{
    static constexpr std::array<std::string_view, 12> kPanelFronts{
        "refrigerator", "fridge", "wardrobe", "closet", "cabinet", "cupboard", "kitchen", "dresser", "bookcase", "bookshelf", "shelf", "shelving"};
    for (const auto p : kPanelFronts)
        if (cls.starts_with(p)) return {1.0f, 1.0f};
    return {1.0f, 9.0f};
}

/// A class whose front is a door-sized panel (the Beta(1, 1) list above). ★Fix 2 (owner 12-13): retina masks of such a class on a door's
/// predicted pixels are a confusing cause even with no node in the graph. Of retina's emitted labels (retina/etc/config.toml
/// Yolo.accepted_labels, Semantic.accepted_labels) these are: refrigerator, cabinet, bookshelf, shelf, kitchen island (by "kitchen").
[[nodiscard]] inline bool is_panel_front(std::string_view cls) { const auto p = confusion_prior(cls); return p.a == 1.0f and p.b == 1.0f; }

/// What the modelled objects do to one camera's view of one place: `hidden` = o, the share of the aperture's samples some object hides;
/// `confusion` = c, the rate at which those objects report a door at the place (Σ over hidden samples of the hiding object's prior mean / N).
struct ObjectCover { float hidden = 0.0f, confusion = 0.0f; };

/// The entry parameter of the segment p0 → p1 (t ∈ [0, 1]) into a claim's box, or +inf when it does not cross it. A segment that ENDS
/// inside the box (the box stands over the sample, e.g. against the wall) crosses it.
[[nodiscard]] inline double segment_box_entry(const Eigen::Vector3d& p0, const Eigen::Vector3d& p1, const rc::exclusion::Claim& c)
{
    const double cy = std::cos(double(c.fp.yaw)), sy = std::sin(double(c.fp.yaw));
    const auto local = [&](const Eigen::Vector3d& p) {
        const double dx = p.x() - c.fp.cx, dy = p.y() - c.fp.cy;
        return Eigen::Vector3d(cy * dx + sy * dy, -sy * dx + cy * dy, p.z());
    };
    const Eigen::Vector3d a = local(p0), d = local(p1) - a;
    constexpr double inf = std::numeric_limits<double>::infinity();
    const std::array<double, 3> lo{-0.5 * c.fp.w, -0.5 * c.fp.h, c.has_z() ? double(c.z0) : -inf};
    const std::array<double, 3> hi{0.5 * c.fp.w, 0.5 * c.fp.h, c.has_z() ? double(c.z1) : inf};
    // a camera INSIDE a solid is a box the model has wrong there (a camera cannot stand in furniture): it hides nothing from it
    if (a(0) >= lo[0] and a(0) <= hi[0] and a(1) >= lo[1] and a(1) <= hi[1] and a(2) >= lo[2] and a(2) <= hi[2]) return inf;
    double t0 = 0.0, t1 = 1.0;
    for (int i = 0; i < 3; ++i)
    {
        if (std::abs(d(i)) < 1e-12)
        {
            if (a(i) < lo[i] or a(i) > hi[i]) return inf;
            continue;
        }
        double ta = (lo[i] - a(i)) / d(i), tb = (hi[i] - a(i)) / d(i);
        if (ta > tb) std::swap(ta, tb);
        t0 = std::max(t0, ta);
        t1 = std::min(t1, tb);
        if (t0 > t1) return inf;
    }
    return t0;
}

/// o and c for the camera at `cam` (room frame) looking at the aperture `ap`. Empty `objects` -> {0, 0}.
[[nodiscard]] inline ObjectCover object_cover(const Eigen::Vector3d& cam, const rc::door::Aperture& ap,
                                              std::span<const rc::exclusion::Claim> objects)
{
    ObjectCover out;
    if (objects.empty() or not (ap.w > 0.0f) or not (ap.h > 0.0f)) return out;
    constexpr int kGrid = 9;
    const Eigen::Vector2f c = ap.centre_xy();
    int hidden = 0;
    double conf = 0.0;
    for (int i = 0; i < kGrid; ++i)
        for (int j = 0; j < kGrid; ++j)
        {
            const float sa = (float(i) + 0.5f) / kGrid - 0.5f, sz = (float(j) + 0.5f) / kGrid;
            const Eigen::Vector2f xy = c + sa * ap.w * ap.wall_u;
            const Eigen::Vector3d p(xy.x(), xy.y(), double(ap.floor_z) + double(sz) * ap.h);
            double best = std::numeric_limits<double>::infinity();
            const rc::exclusion::Claim* who = nullptr;
            for (const auto& o : objects)
                if (const double t = segment_box_entry(cam, p, o); t < best) { best = t; who = &o; }
            if (who == nullptr) continue;
            ++hidden;
            conf += confusion_prior(object_class(who->node)).mean();
        }
    constexpr double n = double(kGrid * kGrid);
    out.hidden = float(hidden / n);
    out.confusion = float(conf / n);
    return out;
}
}  // namespace rc::door::core
