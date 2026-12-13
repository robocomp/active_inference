// OF1 Task 8: the graph walk behind collect_support_candidates (countable_support_stager.h). Main thread only (ts = 0 transforms).
#include "countable_support_stager.h"
#include "countable_data_solid.h"   // NI1 v3 R16

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <string_view>

#include <dsr/api/dsr_api.h>
#include <dsr/api/dsr_inner_eigen_api.h>
#include "../../common/support_parent/support_parent.h"            // rc::support::top_belief
#include "../../common/room_resolve/room_resolve.h"                 // rc::room::current_room_frame
#include "../../common/interaction_anchor/interaction_anchor.h"     // rc::interaction::is_anchor

namespace rc::countable::support
{
namespace
{
// The RT covariance's xy block of the room→node edge: the newest slot's 36-block (by rt_timestamps when the edge carries one
// block per slot), or the single block. Zero when the edge publishes none: the support's xy then adds nothing to Sc (stated in
// Candidate::xy_cov).
Eigen::Matrix2f rt_xy_cov(DSR::DSRGraph& G, std::uint64_t room_id, std::uint64_t id)
{
    Eigen::Matrix2f S = Eigen::Matrix2f::Zero();
    const auto e = G.get_edge(room_id, id, "RT");
    if (not e.has_value()) return S;
    const auto cv = G.get_attrib_by_name<rt_covariance_att>(e.value());
    if (not cv.has_value()) return S;
    const std::vector<float>& c = cv->get();
    if (c.empty() or c.size() % 36 != 0) return S;
    std::size_t blk = c.size() / 36 - 1;
    if (const auto st = G.get_attrib_by_name<rt_timestamps_att>(e.value()); st.has_value() and st->get().size() == c.size() / 36)
    {
        std::uint64_t best = 0;
        for (std::size_t b = 0; b < st->get().size(); ++b)
            if (st->get()[b] >= best) { best = st->get()[b]; blk = b; }
    }
    const float* C = c.data() + 36 * blk;
    S << C[0], C[1], C[6], C[7];
    if (not S.allFinite()) S.setZero();   // a malformed block is no information, not a NaN footprint
    return S;
}
}  // namespace

std::vector<Candidate> collect_support_candidates(DSR::DSRGraph& G, DSR::InnerEigenAPI* ie, std::uint64_t room_id,
                                                  const rc::manifest::SupportBlock& sb)
{
    std::vector<Candidate> out{floor_candidate(sb), unmodelled_candidate(sb)};
    if (ie == nullptr or room_id == 0) return out;
    const std::string room_frame = rc::room::current_room_frame(G);
    if (room_frame.empty()) return out;

    // Pass 1: the support nodes that can be weighed, with their class; pass 2 sets each one's share of its class's prior.
    std::vector<std::pair<Candidate, std::string>> found;
    // "object" for every fitted object (table_1, nightstand_2); "box" for the cabinet agent's nodes (cabinet_*, CLAUDE.md).
    for (const char* type : {"object", "box"})
        for (const auto& n : G.get_nodes_by_type(type))
        {
            const std::string_view name(n.name());
            const auto cls = std::ranges::find_if(sb.on, [&](const std::string& c)
                                                  { return name.size() > c.size() and name.starts_with(c) and name[c.size()] == '_'; });
            if (cls == sb.on.end()) continue;
            if (rc::interaction::is_anchor(G, n)) continue;                 // a robot-relative copy, not a surface
            if (not G.get_edge(room_id, n.id(), "RT").has_value()) continue;   // not hung from this room
            const auto w = G.get_attrib_by_name<width_m_att>(n);
            const auto d = G.get_attrib_by_name<depth_m_att>(n);
            if (not (w.has_value() and d.has_value() and w.value() > 0.0f and d.value() > 0.0f)) continue;   // no footprint
            const auto top = rc::support::top_belief(G, ie, room_id, n);
            if (not top.has_value()) continue;                             // it states no height (or no variance for it)
            const auto T = ie->get_transformation_matrix(room_frame, n.name(), 0);
            if (not T.has_value()) continue;                               // ALWAYS check: a broken RT chain is nullopt
            const Eigen::Matrix4d M = T->matrix();
            Candidate k;
            k.kind = Kind::node;
            k.id = n.id();
            k.top_mean = top->mean;
            k.top_var = top->var;
            k.centre = Eigen::Vector2f(float(M(0, 3)), float(M(1, 3)));
            k.yaw = float(std::atan2(M(1, 0), M(0, 0)));
            k.round = G.get_attrib_by_name<obj_shape_att>(n).value_or(std::string{}) == "round";
            k.half_extent = Eigen::Vector2f(0.5f * w.value(), 0.5f * d.value());   // round: x is the radius (width_m = the diameter)
            // NI1 v3 R16: the support base is part of this agent's RECURSION — a supporter that publishes its data-only solid is
            // read there (centre, yaw, footprint, top = z + height_m), not at its NI-projected RT + extents. The top's variance
            // stays top_belief's (the published covariance is the data-only belief's own: the projection never changes it).
            if (const auto a = G.get_attrib_by_name<data_solid_att>(n); a.has_value())
                if (const auto ds = rc::parse_data_solid(a.value()); ds.has_value())
                {
                    k.centre = Eigen::Vector2f(ds->x, ds->y);
                    k.yaw = ds->yaw;
                    k.half_extent = Eigen::Vector2f(0.5f * ds->w, 0.5f * ds->d);
                    k.top_mean = ds->z + ds->height;
                }
            k.prior = 0.0f;
            k.xy_cov = rt_xy_cov(G, room_id, n.id());
            found.emplace_back(k, *cls);
        }
    std::map<std::string, int> per_class;
    for (const auto& [k, c] : found) ++per_class[c];
    for (auto& [k, c] : found)
    {
        k.prior = node_prior(sb, per_class[c]);
        out.push_back(k);
    }
    return out;
}
}  // namespace rc::countable::support
