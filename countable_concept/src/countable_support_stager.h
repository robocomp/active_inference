#pragma once
// OF1 Task 8: the agent's side of the support mixture (countable_support_mixture.h) — WHICH candidates a rests_on instance may
// stand on (the graph walk), and the per-tick STAGING of its base onto the instance span.
//
//   collect_support_candidates  graph → {floor, unmodelled surface, every support node in the room}   (countable_support_stager.cpp)
//   stage_support               pure:  readout over the CUMULATIVE beliefs → moment match → the span's (base_m, base_var)
//
// The engine's xy and H beliefs are cumulative, so the posterior over supports is a READOUT each tick (support::readout), never a
// recursion (support::step is not called from here: it would count the same evidence once per tick). Only a rests_on class calls
// either function; floor-anchored and hanging instances never reach this file (their span is the class's, bit for bit).
//
// Priors, from the manifest's [model.rests_on] block (rc::manifest::SupportBlock):
//   floor        π = floor_prior,       top 0, var 0, everywhere in the room;
//   unmodelled   π = unmodelled_prior,  top N(unmodelled_mean_m, unmodelled_sd_m²), everywhere (a surface no agent models);
//   node k       π = on_class_prior() / n_c, n_c = the nodes of k's class present: on_class_prior is P(rests on SOME <class>), shared
//                by the instances of that class (two tables do not double the prior of "on a table").
// The room's area enters the floor and unmodelled footprints (p(c | k) = 1/A_room): the outline's, else the manifest's documented
// room-area prior, flagged (`defaulted`) so the caller logs it.
#include <cstdint>
#include <span>
#include <vector>
#include <Eigen/Dense>

#include "countable_support_mixture.h"
#include "countable_vertical_span.h"
#include "../../common/concept_manifest/manifest_toml.h"     // rc::manifest::SupportBlock
#include "../../common/recall_match/recall_match.h"          // rc::polygon_area (the one shoelace)
#include "../../common/exclusion/claims.h"                   // rc::exclusion::Claim, SupportHypothesis (review I1)
#include "countable_belief.h"                                // resting_class_log_evidence (review I2)
#include "countable_class_evidence.h"

namespace DSR { class DSRGraph; class InnerEigenAPI; }

namespace rc::countable::support
{
// The object's own height prior h = H − b ([model.rests_on] own_height_*).
inline ClassHeight class_height(const rc::manifest::SupportBlock& sb)
{
    return {sb.own_height_mean_m, sb.own_height_sd_m * sb.own_height_sd_m};
}

inline Candidate floor_candidate(const rc::manifest::SupportBlock& sb)
{
    return {Kind::floor, 0, 0.0f, 0.0f, Eigen::Vector2f::Zero(), 0.0f, Eigen::Vector2f::Zero(), false, sb.floor_prior};
}

inline Candidate unmodelled_candidate(const rc::manifest::SupportBlock& sb)
{
    return {Kind::unmodelled, 0, sb.unmodelled_mean_m, sb.unmodelled_sd_m * sb.unmodelled_sd_m, Eigen::Vector2f::Zero(), 0.0f,
            Eigen::Vector2f::Zero(), false, sb.unmodelled_prior};
}

// π of ONE node of a class with n_of_class nodes present (n ≥ 1): the class's share split over its instances.
inline float node_prior(const rc::manifest::SupportBlock& sb, int n_of_class)
{
    return sb.on_class_prior() / static_cast<float>(n_of_class);
}

struct RoomArea { double m2 = 0.0; bool defaulted = false; };
// A_room: the outline's area; ≤ 0 (no outline yet, < 3 vertices) ⇒ the manifest's room_area_prior_m2, defaulted = true.
inline RoomArea room_area(const std::vector<Eigen::Vector2f>& outline, const rc::manifest::SupportBlock& sb)
{
    const double a = rc::polygon_area(outline);
    if (a > 0.0) return {a, false};
    return {double(sb.room_area_prior_m2), true};
}

// THE staging step: st ← readout(cands | class height, evidence, A_room); the returned span is `proto` (its kind, extent and
// rests flag kept) with base_m, base_var the moment-matched base of st. Pure; evaluating it N times on the same beliefs gives the
// same span. An empty candidate set (never passed by the agent, which always carries the floor) gives the floor base {0, 0}.
inline VerticalSpan stage_support(State& st, std::span<const Candidate> cands, const ClassHeight& ch, const Evidence& e,
                                  double room_area_m2, VerticalSpan proto)
{
    st = readout(cands, ch, e, room_area_m2);
    const Base b = moment_match(st, cands);
    proto.base_m = b.mean;
    proto.base_var = b.var;
    return proto;
}

// A CANDIDATE's base (no instance yet: the tracker's birth weighting, the claims band, the born node's RT z): the prior-only
// readout at the detection's centre with the detection's position covariance (no H data — the birth plausibility scores the
// cloud's top itself, so it is not counted twice), its responsibilities in `r`, and their moment-matched base.
inline Base candidate_base(State& r, std::span<const Candidate> cands, const ClassHeight& ch, const Eigen::Vector2f& centre,
                           const Eigen::Matrix2f& centre_cov, double room_area_m2)
{
    r = readout(cands, ch, Evidence{centre, centre_cov, std::nullopt}, room_area_m2);
    return moment_match(r, cands);
}

// Review I1: the claims a body resting on the mixture meets, per support hypothesis k. Under "rests on k" the body stands on k's top,
// so its band is [top_k + rel_z0, top_k + rel_z1], and k's OWN claim is not a competitor (k is what it stands on, not what it is
// inside). One entry per candidate present in `r`, carrying r_k and the claimed fraction of `fp` by every OTHER claim in that
// band — the per-frame claims test's rule (tracker core resting_unclaimed), handed to rc::exclusion::Seniority so seniority and the
// occupancy weight are expectations over the same responsibilities. No z-overlap switch on the expected base: a base b̄ that sits
// millimetres under k's top no longer decides whether k's footprint swallows the body.
inline std::vector<rc::exclusion::SupportHypothesis> support_hypotheses(const rc::geom::Footprint& fp,
                                                                       const std::vector<rc::exclusion::Claim>& claims,
                                                                       std::span<const Candidate> cands, const State& r,
                                                                       float rel_z0, float rel_z1)
{
    std::vector<rc::exclusion::SupportHypothesis> out;
    std::vector<rc::exclusion::Claim> others;
    for (const auto& k : cands)
    {
        const auto it = std::ranges::find(r.r, key_of(k), &std::pair<std::uint64_t, float>::first);
        if (it == r.r.end()) continue;
        others.clear();
        for (const auto& c : claims) if (not (k.kind == Kind::node and c.id == k.id)) others.push_back(c);
        const rc::exclusion::Claim* w = nullptr;
        const float f = rc::exclusion::claimed_fraction(fp, others, &w, k.top_mean + rel_z0, k.top_mean + rel_z1);
        out.push_back({it->first, it->second, f, w ? w->node : std::string{}});
    }
    return out;
}

// Review I2: the class factor's Λ for a RESTING instance. The size likelihood's H is the data; its class prior is the own height
// shifted by the base of the PRIOR-ONLY support readout at the instance's xy belief (no H evidence, as the birth plausibility and
// candidate_base). Staging the base from a readout weighted by that same H would tilt the prior toward whichever support best
// explains the top (an empirical-Bayes plug-in, biased by up to log 1/r_prior). `cp` is the class's params; the instance's span kind
// and contact σ are kept.
inline float resting_class_log_evidence(const rc::CountableBelief& b, rc::CountableBeliefParams cp, std::span<const Candidate> cands,
                                        const ClassHeight& ch, double room_area_m2, float alt_std)
{
    const auto& s = b.state();
    State r;
    const Base pb = candidate_base(r, cands, ch, Eigen::Vector2f(s.cx, s.cy), b.covariance().topLeftCorner<2, 2>(), room_area_m2);
    VerticalSpan span = b.params().span();
    span.base_m = pb.mean;
    span.base_var = pb.var;
    cp.set_span(span);
    cp.support_contact_sigma_m = b.params().support_contact_sigma_m;
    return class_log_evidence(b.size_likelihood(), cp.class_shape_prior(), alt_std);
}

// The candidates in room `room_id`: the floor, the unmodelled surface, and every `object` / `box` node whose name starts with an
// `on` class + "_" and that hangs from the room by an RT edge, with its top belief (rc::support::top_belief), the RT origin xy and
// yaw (room frame, ts = 0 — main thread), the RT covariance's xy block (newest slot), width_m/depth_m and obj_shape ("round" ⇒ a
// disc of radius width_m/2). A node with no top belief (it states no height, or no variance for it), no footprint (width_m or
// depth_m missing / ≤ 0) or no resolvable transform is skipped: it cannot be weighed. Main-thread only (ts = 0 transforms).
std::vector<Candidate> collect_support_candidates(DSR::DSRGraph& G, DSR::InnerEigenAPI* ie, std::uint64_t room_id,
                                                  const rc::manifest::SupportBlock& sb);
}  // namespace rc::countable::support
