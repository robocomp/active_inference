#pragma once
// The person's open answers about what CLASS an object is of, and which of them still hold. LTOM replaces an answer only by a newer one about
// the same object NAME. An object that is handed over to another agent gets a new name: after "sofa_1 is an armchair" the thing is
// "armchair_1", and "armchair_1 is a sofa" is a correction of the first answer that LTOM cannot see. Pure, stdlib only.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "reported.h"

namespace rc::reported
{
struct ClassReport { std::uint64_t stamp = 0; ClassClaim claim; bool is = true; double nats = 0.0; };

/// nullopt: not an answer about a class, or one without a place or a finite weight.
inline std::optional<ClassReport> class_report(Predicate p, std::string_view target, double nats, std::uint64_t stamp)
{
    if ((p != Predicate::is_a and p != Predicate::is_not) or not std::isfinite(nats)) return std::nullopt;
    auto c = decode_class(target);
    if (not c or not c->place) return std::nullopt;
    return ClassReport{stamp, std::move(*c), p == Predicate::is_a, nats};
}

/// Can the two boxes be of ONE solid thing: the centre of one lies inside the other. Two things standing beside each other cannot.
inline bool same_spot(const Place& a, const Place& b)
{
    const auto holds = [](const Place& box, const Place& p)
    {
        const float dx = p.x - box.x, dy = p.y - box.y, c = std::cos(box.yaw), s = std::sin(box.yaw);
        return std::abs(c * dx + s * dy) <= 0.5f * box.w and std::abs(c * dy - s * dx) <= 0.5f * box.d;
    };
    return a.room == b.room and (holds(a, b) or holds(b, a));
}

/// The answers as they hold now, oldest first. An answer "it is an X" is corrected by a newer one, at the same spot, about an object held AS
/// an X that says it is something else: the thing is then what the newer one says, so the older one says that too (its object is still not
/// what it was drawn as, and retina may still call it that). When the newer one only says "not an X", nothing is left of the older one.
/// "It is not an X" ends with a newer "it is an X" at the same spot.
inline std::vector<ClassReport> settled(std::vector<ClassReport> open)
{
    std::ranges::sort(open, std::ranges::greater{}, &ClassReport::stamp);
    std::vector<ClassReport> kept;                                        // newest first, already corrected
    for (auto& r : open)
    {
        if (not r.claim.place) continue;
        const std::string said = r.claim.cls;
        const auto by = std::ranges::find_if(kept, [&](const ClassReport& n)
        {
            if (n.stamp <= r.stamp or not same_spot(*n.claim.place, *r.claim.place)) return false;
            if (not r.is) return n.is and n.claim.cls == said;
            return class_of_node(n.claim.object) == said and n.is != (n.claim.cls == said);
        });
        if (by != kept.end())
        {
            if (not r.is or not by->is) continue;
            r.claim.cls = by->claim.cls;
        }
        kept.push_back(std::move(r));
    }
    std::ranges::reverse(kept);
    return kept;
}
}   // namespace rc::reported
