#pragma once
// Places a person took from this agent: "cabinet_w0_base is a bathroom vanity", "that is not a cabinet". The space there belongs to something
// else, so it enters where other agents' objects already do: the fit drops the points inside (rc::exclusion::Claim) and a run that lies in it
// is retired and not born again (SceneObjectBox, KitchenManager::run_engulfed). Derived from the open answers at every poll: a later "yes, it
// is a cabinet" gives the place back.
#include <Eigen/Core>

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "cabinet_belief.h"                    // rc::SceneObjectBox
#include "../../common/exclusion/claims.h"     // rc::exclusion::Claim
#include "../../common/reported/class_answers.h"

namespace rc::denied_places
{
/// The storeys of a kitchen wall: a run stands on the floor or hangs. A place taken from a run takes that storey only.
struct Storeys { float base_top = 0.90f, wall_bottom = 1.45f, ceiling = 2.6f; };

/// The box this answer takes in `room`; nullopt when it takes nothing from a cabinet there.
inline std::optional<rc::SceneObjectBox> taken(const rc::reported::ClassReport& r, std::string_view room, const Storeys& s)
{
    const auto& c = r.claim;
    if (not c.place or c.place->room != room or rc::reported::class_of_node(c.object) != "cabinet") return std::nullopt;
    if (r.is == (c.cls == "cabinet")) return std::nullopt;                // still a cabinet
    const bool hangs = c.object.ends_with("_up");
    return rc::SceneObjectBox{.cx = c.place->x, .cy = c.place->y, .yaw = c.place->yaw, .w = c.place->w, .d = c.place->d,
                              .z0 = hangs ? s.base_top : 0.0f, .z1 = hangs ? s.ceiling : s.wall_bottom};
}

/// The places the open answers take in `room`, a newer answer at a place correcting the older ones (class_answers.h).
inline std::vector<rc::SceneObjectBox> taken_places(std::span<const rc::reported::OpenReport> open, std::string_view room, const Storeys& s)
{
    std::vector<rc::reported::ClassReport> about_class;
    for (const auto& r : open)
        if (auto c = rc::reported::class_report(r.report.predicate, r.report.target, r.nats, r.stamp)) about_class.push_back(std::move(*c));
    std::vector<rc::SceneObjectBox> out;
    for (const auto& r : rc::reported::settled(std::move(about_class)))
        if (const auto b = taken(r, room, s)) out.push_back(*b);
    return out;
}

inline rc::exclusion::Claim claim_of(const rc::SceneObjectBox& b)
{
    rc::exclusion::Claim c;
    c.node = "a person's answer";
    c.fp = {b.cx, b.cy, b.w, b.d, b.yaw};
    c.z0 = b.z0; c.z1 = b.z1;
    return c;
}
}   // namespace rc::denied_places
