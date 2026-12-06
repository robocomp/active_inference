/*
 * countable_room_walls.h — a room polygon's edges as walls (WF1, owner 12-06). Pure (no DSR): the fitter's nearest_wall and the
 * birth's wall hypotheses (countable_birth_seed.h) read the same rule, and the tests call it on synthetic rooms.
 *
 * ★The inward normal is the polygon's ORIENTATION's (left of each edge for a counter-clockwise outline, rc::containment::
 * inward_normal), not "the side the room's vertex mean is on". The vertex mean is outside the body of an L-shaped room and on the
 * wrong side of its notch edges, so the old rule could point a wall's normal out of the room (task-RC1-report A.5, concern 5).
 */
#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include <Eigen/Dense>

#include "countable_belief.h"
#include "countable_containment.h"
#include "../../common/ai_belief/wall_attachment.h"

namespace rc
{

// Edge i of `poly` as a WallRef staged at `foot` (a point on the edge's line), inward normal by orientation, the corner stand-in σ
// and the WD1 line prior (offset / direction stds referred to the midpoint, as CountableFitter::nearest_wall states them).
inline WallRef polygon_edge_wall(const std::vector<Eigen::Vector2f>& poly, int i, const Eigen::Vector2f& foot, std::uint64_t room)
{
    WallRef w;
    const std::size_t n = poly.size();
    if (n < 3 or i < 0 or std::size_t(i) >= n) return w;
    const Eigen::Vector2f& a = poly[std::size_t(i)];
    const Eigen::Vector2f ab = poly[(std::size_t(i) + 1) % n] - a;
    if (not (ab.squaredNorm() > 0.0f)) return w;
    const Eigen::Vector2f nrm = rc::containment::inward_normal(poly, i);
    w.ok = true; w.p = foot; w.n = nrm; w.sigma_m = kRoomCornerSigmaStandInM;
    w.room = room; w.edge = i; w.length_m = ab.norm();
    const double va = double(kRoomCornerSigmaStandInM) * double(kRoomCornerSigmaStandInM);
    const WallLinePrior lp = wall_line_prior(va, va, double(w.length_m));
    const Eigen::Vector2f t(nrm.y(), -nrm.x());
    const Eigen::Vector2f ref = a + 0.5f * ab + lp.s_star * t;
    w.sigma_off_m = lp.sigma_off;
    w.sigma_dir_rad = lp.sigma_dir;
    w.along_m = (foot - ref).dot(t);
    return w;
}

// The projection of q onto edge i's LINE (unclamped: a hypothesis "attached to wall i" places the body on the line and lets the
// segment's support say whether the wall is there).
inline Eigen::Vector2f edge_line_foot(const std::vector<Eigen::Vector2f>& poly, int i, const Eigen::Vector2f& q)
{
    const Eigen::Vector2f& a = poly[std::size_t(i)];
    const Eigen::Vector2f ab = poly[(std::size_t(i) + 1) % poly.size()] - a;
    const float l2 = ab.squaredNorm();
    return l2 > 0.0f ? Eigen::Vector2f(a + ((q - a).dot(ab) / l2) * ab) : a;
}

// log of the share of a back face of width w centred at along-coordinate u (from the edge's first vertex) on a segment of length L,
// both ends' std σ — the
// attachment factor's own (common/ai_belief/wall_attachment.h), so the birth's hypotheses and the belief read one support.
inline double log_segment_support(double u, double w, double L, double sigma)
{
    const double S = rc::ai::attach::face_support(u, w, L, sigma, sigma).S;
    return S > 0.0 ? std::log(S) : -std::numeric_limits<double>::infinity();
}

}  // namespace rc
