// WallMap spatial evidence: FreeGrid, frontiers, visibility decoration, beam scoring, and jump referee.
#include "wall_map.h"
#include "../../common/status_stream/status_sink.h"
#include "corner_visibility.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace rc::wallmap
{
    Polygon WallMap::decorate(const Polygon& pub) const
    {
        if (not params.enable_level2 or not pub.closed or pub.verts.size() < 4 or not fgrid.ready()) return pub;
        const float cell = fgrid.cell;
        // Residual cells: latched matter inside the polygon, free space outside it, each at least
        // one and a half cells from every edge (nearer is the wall's own surface and range noise),
        // outside cells within a margin of the polygon's box.
        Eigen::Vector2f lo = pub.verts.front(), hi = lo;
        for (const auto& v : pub.verts) { lo = lo.cwiseMin(v); hi = hi.cwiseMax(v); }
        const float margin = 1.5f;
        const int i0 = std::max(0, static_cast<int>((lo.x() - margin - fgrid.x0) / cell));
        const int i1 = std::min(fgrid.nx - 1, static_cast<int>((hi.x() + margin - fgrid.x0) / cell));
        const int j0 = std::max(0, static_cast<int>((lo.y() - margin - fgrid.y0) / cell));
        const int j1 = std::min(fgrid.ny - 1, static_cast<int>((hi.y() + margin - fgrid.y0) / cell));
        const auto edge_dist = [](const Eigen::Vector2f& p, const std::vector<Eigen::Vector2f>& V, int& emin)
        {
            float dmin = std::numeric_limits<float>::infinity(); emin = -1;
            for (size_t e = 0; e < V.size(); ++e)
            {
                const Eigen::Vector2f& a = V[e]; const Eigen::Vector2f ab = V[(e + 1) % V.size()] - a;
                const float l2 = ab.squaredNorm();
                const float tt = l2 > 1e-9f ? std::clamp((p - a).dot(ab) / l2, 0.f, 1.f) : 0.f;
                const float d = (p - (a + tt * ab)).norm();
                if (d < dmin) { dmin = d; emin = static_cast<int>(e); }
            }
            return dmin;
        };
        // Freshness rule: exterior free space counts only if marked free after the decorated edge's
        // born_ms (the grid never forgets stale free cells after a room change).
        const auto born_of_edge = [&](const std::vector<std::uint64_t>& woe, int e)
        {
            if (woe.empty()) return std::int64_t{0};
            const auto* w = find(woe[static_cast<size_t>(e) % woe.size()]);
            return w == nullptr ? std::int64_t{0} : w->born_ms;
        };
        std::vector<std::int8_t> cls(static_cast<size_t>(fgrid.nx * fgrid.ny), 0);   // 1 matter inside, 2 free outside
        for (int i = i0; i <= i1; ++i)
            for (int j = j0; j <= j1; ++j)
            {
                const Eigen::Vector2f p = fgrid.at(i, j);
                const bool inside = corner_visibility::point_in_polygon(p, pub.verts);
                std::int8_t c = 0;
                if (inside and fgrid.is_occupied(i, j)) c = 1;
                else if (not inside and fgrid.is_free(i, j)) c = 2;
                if (c == 0) continue;
                int e; if (edge_dist(p, pub.verts, e) < params.level2_clear_cells * cell) continue;
                if (c == 2 and fgrid.free_ms[static_cast<size_t>(fgrid.idx(i, j))] < born_of_edge(pub.wall_of_edge, e)) continue;
                cls[static_cast<size_t>(fgrid.idx(i, j))] = c;
            }
        // Connected components (4-connected), largest first.
        std::vector<std::vector<int>> comps;
        {
            std::vector<char> seen(cls.size(), 0);
            for (int i = i0; i <= i1; ++i)
                for (int j = j0; j <= j1; ++j)
                {
                    const int id = fgrid.idx(i, j);
                    if (cls[static_cast<size_t>(id)] == 0 or seen[static_cast<size_t>(id)]) continue;
                    const std::int8_t c = cls[static_cast<size_t>(id)];
                    std::vector<int> comp, stack{id}; seen[static_cast<size_t>(id)] = 1;
                    while (not stack.empty())
                    {
                        const int q = stack.back(); stack.pop_back(); comp.push_back(q);
                        const int qi = q % fgrid.nx, qj = q / fgrid.nx;
                        for (const auto& [di, dj] : std::initializer_list<std::pair<int, int>>{{1, 0}, {-1, 0}, {0, 1}, {0, -1}})
                        {
                            const int ni = qi + di, nj = qj + dj;
                            if (not fgrid.in(ni, nj)) continue;
                            const int nid = fgrid.idx(ni, nj);
                            if (seen[static_cast<size_t>(nid)] or cls[static_cast<size_t>(nid)] != c) continue;
                            seen[static_cast<size_t>(nid)] = 1; stack.push_back(nid);
                        }
                    }
                    if (comp.size() >= 4) comps.push_back(std::move(comp));
                }
            std::sort(comps.begin(), comps.end(), [](const auto& a, const auto& b) { return a.size() > b.size(); });
        }
        // Each component proposes a rectangular step of the edge it is attached to; the step is
        // accepted when the grid evidence it explains exceeds the code length of the edges it adds.
        Polygon out = pub;
        int accepted = 0;
        for (const auto& comp : comps)
        {
            if (accepted >= 8) break;
            const std::int8_t c = cls[static_cast<size_t>(comp.front())];
            // The attached edge of the CURRENT polygon: nearest to the component's centroid.
            Eigen::Vector2f cen = Eigen::Vector2f::Zero();
            for (const int id : comp) cen += fgrid.at(id % fgrid.nx, id / fgrid.nx);
            cen /= static_cast<float>(comp.size());
            int e; edge_dist(cen, out.verts, e);
            if (e < 0) continue;
            const size_t E = out.verts.size();
            const Eigen::Vector2f a = out.verts[static_cast<size_t>(e)], b = out.verts[(static_cast<size_t>(e) + 1) % E];
            const float len = (b - a).norm();
            if (len < 3.f * cell) continue;
            const Eigen::Vector2f t = (b - a) / len, n(-t.y(), t.x());   // n: interior side (CCW)
            // The component's footprint in the edge's frame; it must touch the edge (a decoration
            // of the boundary, not a free-standing blob) and lie on the side its class says.
            float s0 = std::numeric_limits<float>::infinity(), s1 = -s0, h = 0.f, near = s0;
            bool side_ok = true;
            for (const int id : comp)
            {
                const Eigen::Vector2f d = fgrid.at(id % fgrid.nx, id / fgrid.nx) - a;
                const float s = t.dot(d), z = n.dot(d) * (c == 1 ? 1.f : -1.f);
                if (z < 0.f) { side_ok = false; break; }
                s0 = std::min(s0, s); s1 = std::max(s1, s); h = std::max(h, z); near = std::min(near, z);
            }
            if (not side_ok or near > 3.f * cell) continue;
            const float raw_width = s1 - s0;   // the matter's own extent, before any padding
            // ── MID-EDGE STEP or CORNER STEP? A zone that reaches an end of its edge is a feature
            // AT THE CORNER, and the corner is where a mid-edge step cannot go: it would have a
            // zero-length side, and collapsing that vertex leaves a diagonal. Such a zone instead
            // replaces the corner VERTEX with three, which is +2 edges rather than +4 — a corner
            // feature is cheaper to describe because it reuses the corner. Only matter at a CONVEX
            // corner is offered: that is what a column standing in a corner is.
            const auto convex_at = [&](size_t v)
            {
                const size_t E2 = out.verts.size();
                const Eigen::Vector2f tp = (out.verts[v] - out.verts[(v + E2 - 1) % E2]).normalized();
                const Eigen::Vector2f tn = (out.verts[(v + 1) % E2] - out.verts[v]).normalized();
                return tp.x() * tn.y() - tp.y() * tn.x() > 0.f;
            };
            const size_t E0 = out.verts.size();
            // Reach tolerance = 2 * level2_clear_cells * cell so corner columns excluded by the edge
            // clearance band still trigger a corner step (+2 edges).
            const float reach_tol = 2.f * params.level2_clear_cells * cell;
            const bool corner_hi = c == 1 and s1 > len - reach_tol and convex_at((static_cast<size_t>(e) + 1) % E0);
            const bool corner_lo = c == 1 and s0 < reach_tol and not corner_hi and convex_at(static_cast<size_t>(e));
            const bool corner = corner_hi or corner_lo;
            h += 0.5f * cell;
            if (corner_hi)      { s0 = std::max(0.5f * cell, s0 - 0.5f * cell); s1 = len; }
            else if (corner_lo) { s1 = std::min(len - 0.5f * cell, s1 + 0.5f * cell); s0 = 0.f; }
            else
            {
                s0 = std::max(0.5f * cell, s0 - 0.5f * cell);
                s1 = std::min(len - 0.5f * cell, s1 + 0.5f * cell);
            }
            if (s1 - s0 < params.level2_min_m or h < params.level2_min_m) continue;
            // ── FIT THE THREE DEGREES OF FREEDOM (Params doc). The cell box above is the
            // initialisation; each of the step's three faces now takes the median of the returns
            // that lie on it, which is the maximum-likelihood placement of that face under a
            // symmetric noise model and is robust to the returns of whatever stands beside it.
            if (params.level2_fit and not beams.empty())
            {
                const float sg = (c == 1) ? 1.f : -1.f;   // matter steps into the room, free steps out
                const auto median = [](std::vector<float>& v)
                { std::nth_element(v.begin(), v.begin() + static_cast<long>(v.size() / 2), v.end()); return v[v.size() / 2]; };
                // One pass of the fit. A face may only look at returns that could belong to IT: the
                // band never reaches back to the host wall (which would drag a shallow step's depth
                // toward zero — a 20 cm column read through a 24 cm band is measured against the
                // wall's own returns) nor across to the opposite side, and a beam that grazes a face
                // cannot place it, because its range error projects along the face instead of across
                // it. Called twice: once wide to find the faces, once narrow to measure them.
                const auto refit = [&](float band_cells)
                {
                    const float zlo = std::min(0.f, sg * h), zhi = std::max(0.f, sg * h);
                    const float bf = std::min(band_cells * cell, 0.4f * h);
                    const float bs = std::min(band_cells * cell, 0.4f * (s1 - s0));
                    const float zin = 0.2f * (zhi - zlo);
                    std::vector<float> front, lo_side, hi_side;
                    for (const auto& bm : beams)
                    {
                        const Eigen::Vector2f q = bm.o + bm.d * bm.r - a;
                        const float sq = t.dot(q), zq = n.dot(q);
                        if (std::abs(n.dot(bm.d)) > 0.2f
                            and sq > s0 + bs and sq < s1 - bs and std::abs(zq - sg * h) < bf)
                            front.push_back(zq);
                        if (std::abs(t.dot(bm.d)) > 0.2f and zq > zlo + zin and zq < zhi - zin)
                        {
                            if (std::abs(sq - s0) < bs) lo_side.push_back(sq);
                            if (std::abs(sq - s1) < bs) hi_side.push_back(sq);
                        }
                    }
                    if (front.size()   >= 20) h  = std::abs(median(front));
                    // A corner step has only ONE side face; the other end is the corner itself, and
                    // the returns there belong to the neighbouring wall.
                    const bool got_lo = lo_side.size() >= 20 and not corner_lo;
                    const bool got_hi = hi_side.size() >= 20 and not corner_hi;
                    if (got_lo) s0 = median(lo_side);
                    if (got_hi) s1 = median(hi_side);
                    // One-sided visibility on deep thin protrusions (aspect h > 2 * raw_width): when only
                    // one side face has returns, place the unseen face at stub_thickness instead of keeping
                    // the padded cell box.
                    if (c == 1 and not corner and got_lo != got_hi
                        and h > 2.f * raw_width
                        and s1 - s0 > 1.5f * params.stub_thickness)
                    {
                        if (got_hi) s0 = s1 - params.stub_thickness;
                        else        s1 = s0 + params.stub_thickness;
                        if (params.debug_splice)
                            rc::status::cprintf("[level2] one-sided: unseen face placed by the thin-wall prior, s=[%.3f,%.3f]\n", s0, s1);
                    }
                    if (params.debug_splice)
                        rc::status::cprintf("[level2] fit(%.1f cells): s=[%.3f,%.3f] h=%.3f (front %zu, sides %zu/%zu)\n",
                                    band_cells, s0, s1, h, front.size(), lo_side.size(), hi_side.size());
                };
                refit(3.f);
                refit(1.f);
                if (not corner_lo) s0 = std::max(0.5f * cell, s0);
                if (not corner_hi) s1 = std::min(len - 0.5f * cell, s1);
                if (s1 - s0 < params.level2_min_m or h < params.level2_min_m) continue;
            }
            // A matter zone steps the boundary INTO the room around it; a free zone steps it OUT.
            const Eigen::Vector2f off = n * h * (c == 1 ? 1.f : -1.f);
            std::vector<Eigen::Vector2f> nv;
            nv.reserve(E + 4);
            if (corner)
            {
                // Replace the corner vertex with three: back along this edge to s0 (or forward to
                // s1), across by the depth, and out to where the next edge resumes.
                const size_t vrep = corner_hi ? (static_cast<size_t>(e) + 1) % E : static_cast<size_t>(e);
                const Eigen::Vector2f b_end = out.verts[(static_cast<size_t>(e) + 1) % E];
                const Eigen::Vector2f P1 = corner_hi ? Eigen::Vector2f(a + t * s0)       : Eigen::Vector2f(a + off);
                const Eigen::Vector2f P2 = corner_hi ? Eigen::Vector2f(a + t * s0 + off) : Eigen::Vector2f(a + off + t * s1);
                const Eigen::Vector2f P3 = corner_hi ? Eigen::Vector2f(b_end + off)      : Eigen::Vector2f(a + t * s1);
                for (size_t k = 0; k < E; ++k)
                {
                    if (k == vrep) { nv.push_back(P1); nv.push_back(P2); nv.push_back(P3); }
                    else nv.push_back(out.verts[k]);
                }
            }
            else
            {
                for (size_t k = 0; k <= static_cast<size_t>(e); ++k) nv.push_back(out.verts[k]);
                for (const Eigen::Vector2f& q : {Eigen::Vector2f(a + t * s0), Eigen::Vector2f(a + t * s0 + off),
                                                 Eigen::Vector2f(a + t * s1 + off), Eigen::Vector2f(a + t * s1)})
                    nv.push_back(q);
                for (size_t k = static_cast<size_t>(e) + 1; k < E; ++k) nv.push_back(out.verts[k]);
            }
            // INVARIANT: level 2 may not make the published polygon less rectilinear than it
            // found it. Every edge of the trial must be parallel or perpendicular to the host edge
            // (which the projection has already put on an axis); anything else is refused.
            {
                bool rectilinear = true;
                for (size_t k = 0; k < nv.size() and rectilinear; ++k)
                {
                    const Eigen::Vector2f e2 = nv[(k + 1) % nv.size()] - nv[k];
                    const float L2 = e2.norm();
                    if (L2 < 1e-4f) { rectilinear = false; break; }
                    rectilinear = std::min(std::abs(t.dot(e2)), std::abs(n.dot(e2))) < 1e-3f * L2;
                }
                if (not rectilinear)
                {
                    if (params.debug_splice)
                        rc::status::cprintf("[level2] refused: the step would leave a non-rectilinear edge\n");
                    continue;
                }
            }
            Polygon trial = out;
            trial.verts = nv;
            const int added = static_cast<int>(nv.size()) - static_cast<int>(E);
            if (added <= 0) continue;
            const float cost = static_cast<float>(added) * edge_code_nats(true);
            const float gain = jump_delta_nats(out, trial, c == 2 ? born_of_edge(out.wall_of_edge, e) : 0);
            if (params.debug_splice)
                rc::status::cprintf("[level2] %s %s zone %zu cells on edge %d: s=[%.2f,%.2f] h=%.2f +%d edges gain=%.1f cost=%.1f -> %s\n",
                            corner ? "CORNER" : "mid-edge", c == 1 ? "matter" : "free", comp.size(), e, s0, s1, h, added, gain, cost,
                            gain > cost ? "ACCEPT" : "refuse");
            referee("level2", gain > cost, gain, cost, cost, out.verts, trial.verts);
            if (gain <= cost) continue;
            // Bookkeeping the consumers expect: one wall id and one corner per edge.
            const std::uint64_t host = out.wall_of_edge.empty() ? 0 : out.wall_of_edge[static_cast<size_t>(e) % out.wall_of_edge.size()];
            const Corner hc = out.corners.empty() ? Corner{} : out.corners[static_cast<size_t>(e) % out.corners.size()];
            trial.wall_of_edge.assign(nv.size(), host);
            trial.corners.assign(nv.size(), hc);
            for (size_t k = 0; k < nv.size(); ++k)
            {
                // Original edges keep their ids where the vertex survived unchanged.
                for (size_t m = 0; m < E; ++m)
                    if ((nv[k] - out.verts[m]).norm() < 1e-6f and m < out.wall_of_edge.size())
                    { trial.wall_of_edge[k] = out.wall_of_edge[m]; if (m < out.corners.size()) trial.corners[k] = out.corners[m]; break; }
            }
            // An edge keeps its wall's covariance only if it still lies ON that wall: it starts at a surviving vertex
            // and runs along the original edge. A step edge has no wall of its own (NaN: the model term is published).
            trial.wall_cov.assign(nv.size(), Eigen::Matrix2f::Constant(std::numeric_limits<float>::quiet_NaN()));
            for (size_t k = 0; k < nv.size(); ++k)
                for (size_t m = 0; m < E and m < out.wall_cov.size(); ++m)
                    if ((nv[k] - out.verts[m]).norm() < 1e-6f)
                    {
                        const Eigen::Vector2f dk = nv[(k + 1) % nv.size()] - nv[k], dm = out.verts[(m + 1) % E] - out.verts[m];
                        const float cr = dk.x() * dm.y() - dk.y() * dm.x();
                        if (std::abs(cr) <= 1e-6f * dk.norm() * dm.norm() and dk.dot(dm) > 0.f) trial.wall_cov[k] = out.wall_cov[m];
                        break;
                    }
            out = trial;
            ++accepted;
        }
        if (accepted > 0) out.status += " +L2:" + std::to_string(accepted);
        return out;
    }

    void WallMap::FreeGrid::init(const Eigen::Vector2f& centre, float half_span)
    {
        cell = 0.08f;
        nx = ny = static_cast<int>(2.f * half_span / cell) + 1;
        x0 = centre.x() - half_span;
        y0 = centre.y() - half_span;
        lodds.assign(static_cast<size_t>(nx * ny), 0.f);
        hits.assign(static_cast<size_t>(nx * ny), 0);
        free_ms.assign(static_cast<size_t>(nx * ny), -1);
    }

    void WallMap::FreeGrid::mark(const Eigen::Vector2f& origin, const std::vector<Eigen::Vector2f>& pts_map,
                                 std::int64_t ts_ms)
    {
        for (const auto& p : pts_map)
        {
            const Eigen::Vector2f d = p - origin;
            const float L = d.norm();
            if (L < 1e-3f) continue;
            // A hit localises matter to one cell precisely; a traversal of a PARTIALLY occupied cell
            // is weak counter-evidence (the beam may pass through the cell's free part). Hence the
            // asymmetric odds, and free-marching stops short of the endpoint so range noise cannot
            // erase the very cell the return supports.
            const int steps = std::max(0, static_cast<int>((L - 1.5f * cell) / cell));
            for (int k = 0; k < steps; ++k)
            {
                const Eigen::Vector2f q = origin + d * (static_cast<float>(k) * cell / L);
                const int i = static_cast<int>((q.x() - x0) / cell), j = static_cast<int>((q.y() - y0) / cell);
                if (not in(i, j)) continue;
                float& l = lodds[static_cast<size_t>(idx(i, j))];
                // The residual layer's grazing-beam lesson: matter established by RETURNS latches;
                // grazing passes cannot erase it (see FreeGrid::hits). Unestablished cells take full
                // free evidence, which keeps the free region dense enough to trace.
                if (hits[static_cast<size_t>(idx(i, j))] >= 3 or l > 1.5f)
                    l = std::max(-4.f, l - 0.02f);
                else
                {
                    l = std::max(-4.f, l - 0.4f);
                    free_ms[static_cast<size_t>(idx(i, j))] = ts_ms;   // full-weight free passage NOW
                }
            }
            const int i = static_cast<int>((p.x() - x0) / cell), j = static_cast<int>((p.y() - y0) / cell);
            if (in(i, j))
            {
                lodds[static_cast<size_t>(idx(i, j))] = std::min(4.f, lodds[static_cast<size_t>(idx(i, j))] + 1.0f);
                if (hits[static_cast<size_t>(idx(i, j))] < 65535) ++hits[static_cast<size_t>(idx(i, j))];
            }
        }
    }

    std::vector<Eigen::Vector2f> WallMap::frontiers() const
    {
        std::vector<Eigen::Vector2f> out;
        if (not fgrid.ready()) return out;
        for (int i = 1; i + 1 < fgrid.nx; i += 2)
            for (int j = 1; j + 1 < fgrid.ny; j += 2)
            {
                if (not fgrid.is_free(i, j)) continue;
                const bool touches_unknown = fgrid.is_unknown(i + 1, j) or fgrid.is_unknown(i - 1, j)
                                          or fgrid.is_unknown(i, j + 1) or fgrid.is_unknown(i, j - 1);
                if (not touches_unknown) continue;
                // An unknown EXPLAINED by matter is not a question: the cells behind every wall are
                // for ever unknown, and counting them made the boundary one endless false frontier
                // (the explorer never terminated). Occupied anywhere in the 3×3 ⇒ the unknown
                // neighbour is the wall's shadow, not unexplored space.
                bool walled = false;
                for (int di = -1; di <= 1 and not walled; ++di)
                    for (int dj = -1; dj <= 1 and not walled; ++dj)
                        if (fgrid.is_occupied(i + di, j + dj))
                            walled = true;
                if (not walled) out.push_back(fgrid.at(i, j));
            }
        return out;
    }

    std::vector<Eigen::Vector2f> WallMap::weak_matter() const
    {
        std::vector<Eigen::Vector2f> out;
        if (not fgrid.ready()) return out;
        for (int i = 0; i < fgrid.nx; i += 2)
            for (int j = 0; j < fgrid.ny; j += 2)
            {
                const auto h = fgrid.hits[static_cast<size_t>(fgrid.idx(i, j))];
                const float l = fgrid.lodds[static_cast<size_t>(fgrid.idx(i, j))];
                const bool suspected = (h >= 1 and h <= 2);            // seen once or twice, unconfirmed
                const bool contested = (h >= 3 and l < 0.5f);          // returns vs grazing passes disagree
                if (not suspected and not contested) continue;
                // Thin-wall signature: free space on two opposite sides of the cell (distinguishes
                // interior wall gaps from boundary fringes that have unknown space behind them).
                const auto free2 = [&](int di, int dj)
                { return fgrid.is_free(i + di, j + dj) or fgrid.is_free(i + 2 * di, j + 2 * dj); };
                const bool thin = (free2(1, 0) and free2(-1, 0)) or (free2(0, 1) and free2(0, -1))
                               or (free2(1, 1) and free2(-1, -1)) or (free2(1, -1) and free2(-1, 1));
                if (thin) out.push_back(fgrid.at(i, j));
            }
        return out;
    }

    std::vector<char> WallMap::free_component(const Eigen::Vector2f& seed_map) const
    {
        if (not fgrid.ready()) return {};
        const int nx = fgrid.nx, ny = fgrid.ny;
        // Free-for-flood: free and not 8-adjacent to occupied matter (one-cell dilation prevents
        // 4-connected leaks through 8 cm thin walls aliased across two columns).
        const auto flood_free = [&](int i, int j) -> bool
        {
            if (not fgrid.is_free(i, j)) return false;
            for (int di = -1; di <= 1; ++di)
                for (int dj = -1; dj <= 1; ++dj)
                    if (fgrid.is_occupied(i + di, j + dj)) return false;
            return true;
        };
        int ri = static_cast<int>((seed_map.x() - fgrid.x0) / fgrid.cell);
        int rj = static_cast<int>((seed_map.y() - fgrid.y0) / fgrid.cell);
        // The seed's own cell may sit within the dilation ring of a nearby wall: seed from the
        // nearest flood-free cell in a small window instead of giving up.
        if (not flood_free(ri, rj))
        {
            bool found = false;
            for (int r2 = 1; r2 <= 4 and not found; ++r2)
                for (int di = -r2; di <= r2 and not found; ++di)
                    for (int dj = -r2; dj <= r2 and not found; ++dj)
                        if (flood_free(ri + di, rj + dj)) { ri += di; rj += dj; found = true; }
            if (not found) return {};
        }
        std::vector<char> comp(static_cast<size_t>(nx * ny), 0);
        std::vector<int> stack = {fgrid.idx(ri, rj)};
        comp[static_cast<size_t>(fgrid.idx(ri, rj))] = 1;
        while (not stack.empty())
        {
            const int u = stack.back(); stack.pop_back();
            const int ui = u % nx, uj = u / nx;
            const int di[4] = {1, -1, 0, 0}, dj[4] = {0, 0, 1, -1};
            for (int k = 0; k < 4; ++k)
            {
                const int vi = ui + di[k], vj = uj + dj[k];
                if (flood_free(vi, vj) and comp[static_cast<size_t>(fgrid.idx(vi, vj))] == 0)
                { comp[static_cast<size_t>(fgrid.idx(vi, vj))] = 1; stack.push_back(fgrid.idx(vi, vj)); }
            }
        }
        return comp;
    }

    float WallMap::jump_delta_nats(const Polygon& cur, const Polygon& trial, std::int64_t fresh_ref_ms,
                                   float* var_out) const
    {
        if (var_out != nullptr) *var_out = 0.f;
        if (not fgrid.ready() or not cur.closed or not trial.closed) return 0.f;
        // The two claims differ only near vertices one polygon has and the other lacks.
        float x0 = 1e9f, x1 = -1e9f, y0 = 1e9f, y1 = -1e9f;
        const auto unmatched = [&](const std::vector<Eigen::Vector2f>& A, const std::vector<Eigen::Vector2f>& B)
        {
            for (const auto& a : A)
            {
                bool m = false;
                for (const auto& b : B) if ((a - b).norm() < 1e-3f) { m = true; break; }
                if (not m)
                { x0 = std::min(x0, a.x()); x1 = std::max(x1, a.x()); y0 = std::min(y0, a.y()); y1 = std::max(y1, a.y()); }
            }
        };
        unmatched(cur.verts, trial.verts);
        unmatched(trial.verts, cur.verts);
        if (x0 > x1) return 0.f;
        const float M = 0.6f;
        const int i0 = std::max(0, static_cast<int>((x0 - M - fgrid.x0) / fgrid.cell));
        const int i1 = std::min(fgrid.nx - 1, static_cast<int>((x1 + M - fgrid.x0) / fgrid.cell));
        const int j0 = std::max(0, static_cast<int>((y0 - M - fgrid.y0) / fgrid.cell));
        const int j1 = std::min(fgrid.ny - 1, static_cast<int>((y1 + M - fgrid.y0) / fgrid.cell));
        float dn = 0.f;
        int n_mat_in = 0, n_mat_out = 0, n_free_in = 0, n_free_out = 0;
        float e_mat_in = 0.f, e_mat_out = 0.f, e_free_in = 0.f, e_free_out = 0.f;
        for (int i = i0; i <= i1; ++i)
            for (int j = j0; j <= j1; ++j)
            {
                const Eigen::Vector2f p = fgrid.at(i, j);
                const bool in_t = corner_visibility::point_in_polygon(p, trial.verts);
                const bool in_c = corner_visibility::point_in_polygon(p, cur.verts);
                if (in_t == in_c) continue;
                const size_t id = static_cast<size_t>(fgrid.idx(i, j));
                const float l = fgrid.lodds[id];
                const bool matter = fgrid.hits[id] >= 3 or l > 1.5f;
                // Price fresh free space by its log-odds from the first pass (matching matter latency).
                const bool fresh_free = l < 0.f and fgrid.hits[id] < 3 and fgrid.free_ms[id] >= fresh_ref_ms;
                float w = 0.f;
                if (matter) w = -std::max(l, 2.f);      // claiming matter as interior costs
                else if (fresh_free) w = -l;            // claiming fresh free as interior gains (−l > 0)
                else continue;                          // stale free / unknown: silent
                const float e = in_t ? w : -w;
                dn += e;
                if (var_out != nullptr)
                {
                    // Two-valued outcome: this cell is really matter with p = sigmoid(l_eff) and
                    // really free otherwise, and the sign of its contribution follows. The spread
                    // between the two outcomes is 2|w|, so the variance is (2w)²·p(1−p).
                    const float l_eff = matter ? std::max(l, 2.f) : l;
                    const float p = 1.f / (1.f + std::exp(-l_eff));
                    *var_out += 4.f * w * w * p * (1.f - p);
                }
                if (matter and in_t) { ++n_mat_in; e_mat_in += e; } else if (matter) { ++n_mat_out; e_mat_out += e; }
                else if (in_t) { ++n_free_in; e_free_in += e; } else { ++n_free_out; e_free_out += e; }
            }
        if (params.debug_splice)
            rc::status::cprintf("[gridterm] dn=%.1f | matter->in %d (%.1f) matter->out %d (%.1f) | free->in %d (%.1f) free->out %d (%.1f)\n",
                        dn, n_mat_in, e_mat_in, n_mat_out, e_mat_out, n_free_in, e_free_in, n_free_out, e_free_out);
        return dn;
    }

    // ─────────────────────────────────────────────────────────────────────────────────────────────
    //  Resolving a trial adoption.
    // ─────────────────────────────────────────────────────────────────────────────────────────────
    // Both outlines are scored against the grid AS IT IS NOW — which has had the whole trial window
    // of new beams added to it, including beams aimed at the region the two disagree about, because
    // the explorer goes where the map is uncertain. That is the entire mechanism: the proposal was
    // judged on a grid that could not settle it, and the verdict is passed on one that can.
    //
    // The comparison is not perfectly fair and it is worth being explicit about how. The challenger
    // has had the window to evolve — splices, births, deaths — while the snapshot is frozen at the
    // moment of the proposal, so a challenger is judged in its improved form against an incumbent
    // in its original one. Running both maps forward would fix that and cost twice the compute for
    // a difference that is second order over tens of frames: wall refinement in that window is
    // sub-centimetre against an 8 cm cell, and structural moves the challenger earned are mostly
    // ones the incumbent would have earned too.
    void WallMap::resolve_trial()
    {
        if (not trial_.open) return;
        const Polygon pnow = build_polygon();
        // Re-score the original disputed outlines (inc_verts vs cha_verts) on the current grid,
        // keeping the proposal-time non-grid energy terms fixed.
        Polygon pinc; pinc.verts = trial_.inc_verts; pinc.closed = trial_.inc_verts.size() >= 3;
        Polygon pcha; pcha.verts = trial_.cha_verts; pcha.closed = trial_.cha_verts.size() >= 3;
        float var = 0.f;
        const float grid_now = (pinc.closed and pcha.closed) ? jump_delta_nats(pinc, pcha, 0, &var) : 0.f;
        // The SAME energy the proposal was judged on, with only the grid term re-read. The other
        // three are properties of the two outlines, not of the evidence, so re-deriving them would
        // change the question rather than answer it.
        const float dE_now = grid_now + trial_.support_in - trial_.surrender - trial_.code;
        // A challenger whose cycle has since fallen open has failed outright, whatever the nats say.
        const bool survives = pnow.closed and pinc.closed and pcha.closed and dE_now > 0.f;
        if (params.debug_splice)
            rc::status::cprintf("[trial] RESOLVE at frame %d (opened %d, dE was %.1f): now dE %.1f = grid %.1f + in %.1f - out %.1f - code %.1f (sigma %.1f), closed %d -> %s\n",
                        frames_observed_, trial_.opened_at, trial_.dE_at_open, dE_now, grid_now,
                        trial_.support_in, trial_.surrender, trial_.code,
                        std::sqrt(std::max(var, 0.f)), static_cast<int>(pnow.closed),
                        survives ? "KEEP" : "REVERT");
        if (not survives)
        {
            walls = std::move(trial_.walls);
            order = std::move(trial_.order);
            candidates = std::move(trial_.candidates);
            heal_order();
            reclassify_all();
            seed_extents_from_polygon();
        }
        trial_ = Trial{};
    }

    float WallMap::beam_loglik(const Beam& b, const std::vector<Eigen::Vector2f>& poly) const
    {
        float r_pred = params.sensor_range;
        for (size_t e = 0; e < poly.size(); ++e)
            if (const auto t = corner_visibility::ray_segment_t(b.o, b.d, poly[e], poly[(e + 1) % poly.size()]); t and *t > 0.f)
                r_pred = std::min(r_pred, *t);
        const float sig = params.beam_sigma_m;
        const float z = b.r, zmax = params.sensor_range;
        const float w_rand = std::max(0.f, 1.f - params.beam_w_hit - params.beam_w_short);
        const float dz = (z - r_pred) / sig;
        const float p_hit   = params.beam_w_hit * std::exp(-0.5f * dz * dz) / (sig * 2.5066283f);
        const float p_short = (z < r_pred) ? params.beam_w_short / std::max(r_pred, sig) : 0.f;
        const float p_rand  = w_rand / zmax;
        return std::log(std::max(p_hit + p_short + p_rand, 1e-30f));
    }

    float WallMap::forward_delta(const std::vector<Eigen::Vector2f>& cur, const std::vector<Eigen::Vector2f>& trial) const
    {
        if (beams.empty() or cur.size() < 3 or trial.size() < 3) return 0.f;
        // Only beams whose ray enters the box of the vertices the two polygons do not share can
        // see a different first hit; everything else cancels exactly.
        Eigen::Vector2f lo(1e9f, 1e9f), hi(-1e9f, -1e9f);
        const auto unmatched = [&](const std::vector<Eigen::Vector2f>& A, const std::vector<Eigen::Vector2f>& B)
        {
            for (const auto& a : A)
            {
                bool m = false;
                for (const auto& q : B) if ((a - q).norm() < 1e-3f) { m = true; break; }
                if (not m) { lo = lo.cwiseMin(a); hi = hi.cwiseMax(a); }
            }
        };
        unmatched(cur, trial); unmatched(trial, cur);
        if (lo.x() > hi.x()) return 0.f;
        lo.array() -= 0.3f; hi.array() += 0.3f;
        const auto ray_hits_box = [&](const Beam& b)
        {
            float t0 = 0.f, t1 = b.r + 3.f * params.beam_sigma_m;
            for (int k = 0; k < 2; ++k)
            {
                const float o = b.o[k], d = b.d[k];
                if (std::abs(d) < 1e-9f) { if (o < lo[k] or o > hi[k]) return false; continue; }
                float ta = (lo[k] - o) / d, tb = (hi[k] - o) / d;
                if (ta > tb) std::swap(ta, tb);
                t0 = std::max(t0, ta); t1 = std::min(t1, tb);
                if (t0 > t1) return false;
            }
            return true;
        };
        float dll = 0.f;
        for (const auto& b : beams)
            if (ray_hits_box(b)) dll += beam_loglik(b, trial) - beam_loglik(b, cur);
        return dll;
    }

    void WallMap::referee(const char* site, bool accepted, float evidence, float cost, float fwd_cost,
                          const std::vector<Eigen::Vector2f>& cur, const std::vector<Eigen::Vector2f>& trial) const
    {
        if (not params.referee_log) return;
        Decision d;
        d.site = site; d.frame = frames_observed_; d.accepted = accepted;
        d.evidence = evidence; d.cost = cost; d.fwd_cost = fwd_cost;
        d.fwd_dll = forward_delta(cur, trial);
        d.cur = cur; d.trial = trial;
        if (params.debug_splice)
            rc::status::cprintf("[referee] %-6s incumbent %s (%.1f vs %.1f) | forward %s (dll %.1f vs %.1f)\n",
                        site, accepted ? "ACCEPT" : "refuse", evidence, cost,
                        d.fwd_dll > fwd_cost ? "ACCEPT" : "refuse", d.fwd_dll, fwd_cost);
        decisions.push_back(std::move(d));
    }
} // namespace rc::wallmap
