// WallMap polygon re-derivation from free space.
#include "wall_map.h"
#include "wall_map_internal.h"
#include "../../common/status_stream/status_sink.h"
#include "corner_visibility.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace rc::wallmap
{
    using namespace detail;

    float point_to_segment_local(const Eigen::Vector2f& p, const Eigen::Vector2f& a, const Eigen::Vector2f& b)
    {
        const Eigen::Vector2f ab = b - a;
        const float t = std::clamp((p - a).dot(ab) / std::max(1e-9f, ab.squaredNorm()), 0.f, 1.f);
        return (p - (a + t * ab)).norm();
    }

    bool WallMap::re_derive(const Eigen::Vector2f& robot_map)
    {
        if (not fgrid.ready()) return false;
        const int nx = fgrid.nx, ny = fgrid.ny;
        // Connected free component containing the robot.
        const std::vector<char> comp = free_component(robot_map);
        if (comp.empty())
        { if (params.debug_splice) rc::status::cprintf("[rederive] bail: no free component\n"); return false; }
        const auto inc = [&](int i, int j) { return fgrid.in(i, j) and comp[static_cast<size_t>(fgrid.idx(i, j))] != 0; };
        // Moore boundary trace of the component, CCW.
        int si = -1, sj = -1;
        for (int j = 0; j < ny and si < 0; ++j)
            for (int i = 0; i < nx; ++i)
                if (inc(i, j)) { si = i; sj = j; break; }
        if (si < 0) return false;
        std::vector<Eigen::Vector2f> contour;
        {
            const int di8[8] = {1, 1, 0, -1, -1, -1, 0, 1};
            const int dj8[8] = {0, 1, 1, 1, 0, -1, -1, -1};
            int ci = si, cj = sj, dir = 6;   // came from below
            const int max_steps = 4 * nx * ny;
            for (int step = 0; step < max_steps; ++step)
            {
                contour.push_back(fgrid.at(ci, cj));
                int k = (dir + 6) % 8;   // start search from the right-rear (Moore tracing)
                bool moved = false;
                for (int t = 0; t < 8; ++t, k = (k + 1) % 8)
                {
                    const int niq = ci + di8[k], njq = cj + dj8[k];
                    if (inc(niq, njq)) { ci = niq; cj = njq; dir = k; moved = true; break; }
                }
                if (not moved) break;                       // isolated cell
                if (ci == si and cj == sj and contour.size() > 8) break;
            }
        }
        if (contour.size() < 12)
        { if (params.debug_splice) rc::status::cprintf("[rederive] bail: contour %zu cells\n", contour.size()); return false; }
        // Simplify: Douglas-Peucker with the grid's own resolution as tolerance.
        std::vector<Eigen::Vector2f> simp;
        {
            const float eps = 1.6f * fgrid.cell;
            std::vector<char> keep(contour.size(), 0);
            keep.front() = keep.back() = 1;
            std::vector<std::pair<int, int>> st = {{0, static_cast<int>(contour.size()) - 1}};
            while (not st.empty())
            {
                auto [a, b] = st.back(); st.pop_back();
                if (b - a < 2) continue;
                float worst = 0.f; int wi = -1;
                for (int m = a + 1; m < b; ++m)
                {
                    const float dcur = point_to_segment_local(contour[static_cast<size_t>(m)], contour[static_cast<size_t>(a)], contour[static_cast<size_t>(b)]);
                    if (dcur > worst) { worst = dcur; wi = m; }
                }
                if (worst > eps and wi > 0) { keep[static_cast<size_t>(wi)] = 1; st.push_back({a, wi}); st.push_back({wi, b}); }
            }
            for (size_t m = 0; m < contour.size(); ++m) if (keep[m]) simp.push_back(contour[m]);
            if (simp.size() > 1 and (simp.front() - simp.back()).norm() < 1e-3f) simp.pop_back();
        }
        if (simp.size() < 3)
        { if (params.debug_splice) rc::status::cprintf("[rederive] bail: simplified to %zu verts\n", simp.size()); return false; }
        // Ensure CCW.
        {
            float a2 = 0.f;
            for (size_t m = 0; m < simp.size(); ++m)
            { const auto& p = simp[m]; const auto& q = simp[(m + 1) % simp.size()]; a2 += p.x() * q.y() - q.x() * p.y(); }
            if (a2 < 0.f) std::reverse(simp.begin(), simp.end());
        }
        // Snap each contour edge to the best evidence line (walls first, then candidates; the
        // Manhattan prior enters through classify()). Unmatched long runs create new walls from the
        // contour itself with weak info, offset outward by 1.5 cells (dilated free space runs inside
        // the wall), which the point factors then refine.
        std::vector<std::uint64_t> new_order;
        std::vector<Eigen::Vector2f> starts;   // edge-start per new_order entry (junction anchors)
        std::vector<WallLandmark> created;
        float support_in = 0.f;   // line support the created walls bring in (candidate bins, one currency)
        const int M = static_cast<int>(simp.size());
        for (int m = 0; m < M; ++m)
        {
            const Eigen::Vector2f a = simp[static_cast<size_t>(m)], b = simp[static_cast<size_t>((m + 1) % M)];
            const float len = (b - a).norm();
            if (len < 2.f * fgrid.cell) continue;
            const Eigen::Vector2f e = (b - a) / len;
            const Eigen::Vector2f n(-e.y(), e.x());     // interior on the left of a CCW walk
            const float phi_c = std::atan2(n.y(), n.x());
            const float d_c = n.dot(a);
            std::uint64_t chosen = 0; float best = 1e9f;
            const auto consider = [&](float phi_w, float d_w, std::uint64_t id)
            {
                const float dphi = std::abs(wrap_pi(phi_c - phi_w));
                const float dd = std::abs(d_c - d_w);
                if (dphi > 0.25f or dd > 0.35f) return;
                const float sc = dphi * 2.f + dd;
                if (sc < best) { best = sc; chosen = id; }
            };
            for (const auto& w : walls) consider(w.phi, w.d, w.id);
            if (chosen == 0)
                for (size_t ciq = 0; ciq < candidates.size(); ++ciq)
                    if (candidates[ciq].npts >= 50)
                        consider(candidates[ciq].phi, candidates[ciq].d, 1000000000ULL + ciq);
            if (chosen == 0)
            {
                const Eigen::Matrix2f weak = Eigen::Vector2f(30.f, 15.f).asDiagonal();
                // Offset the traced contour outward by 1.5 cells (dilated free space runs inside the wall)
                // and snap to the nearest Manhattan direction when manhattan_strict is enabled.
                float phi_w = phi_c, d_w = d_c;
                if (params.manhattan_strict and theta0_born)
                {
                    float best_eps = std::numeric_limits<float>::infinity();
                    for (int k2 = 0; k2 < 4; ++k2)
                    {
                        const float eps = wrap_pi(phi_c - theta0 - static_cast<float>(k2) * kPi * 0.5f);
                        if (std::abs(eps) < std::abs(best_eps))
                        { best_eps = eps; phi_w = wrap_pi(theta0 + static_cast<float>(k2) * kPi * 0.5f); }
                    }
                    d_w = linefit::normal_of(phi_w).dot(0.5f * (a + b));
                }
                WallLandmark w = make_wall(phi_w, d_w - 1.5f * fgrid.cell, weak, 0.5f * params.birth_nats, 0);
                const Eigen::Vector2f tv = w.tangent();
                w.s_min = std::min(tv.dot(a), tv.dot(b)); w.s_max = std::max(tv.dot(a), tv.dot(b));
                w.has_extent = true;
                created.push_back(w);
                chosen = w.id;
            }
            if (new_order.empty() or new_order.back() != chosen)
            { new_order.push_back(chosen); starts.push_back(a); }
        }
        // (rectilinearization happens AFTER candidate promotion below — a run snapped to a
        // candidate ref would otherwise be invisible to it and keep a parallel adjacency.)
        const auto rectilinearize = [&]()
        {
        if (params.manhattan_strict and new_order.size() >= 3 and starts.size() == new_order.size())
        {
            const auto dir_of = [&](std::uint64_t id) -> const WallLandmark*
            {
                if (id >= 1000000000ULL) return nullptr;   // candidate refs: promoted later, skip
                for (const auto& w : created) if (w.id == id) return &w;
                return find(id);
            };
            const Eigen::Matrix2f weak2 = Eigen::Vector2f(30.f, 15.f).asDiagonal();
            // Implied ⊥ connector through the junction; its normal is interior-LEFT of the walk,
            // which travels from wa2's line to wb2's line along wa2's normal. Fetch nothing from
            // wa2/wb2 after created.push_back — the pointers dangle on reallocation.
            const auto connect = [&](const WallLandmark* wa2, const WallLandmark* wb2, bool par,
                                     const Eigen::Vector2f& vj) -> std::uint64_t
            {
                const float gap = par ? std::abs(wa2->d - wb2->d) : std::abs(wa2->d + wb2->d);
                const Eigen::Vector2f na = wa2->normal();
                const float d_target = par ? wb2->d : -wb2->d;
                const Eigen::Vector2f wd = na * ((d_target - wa2->d) >= 0.f ? 1.f : -1.f);
                const Eigen::Vector2f nc(-wd.y(), wd.x());
                WallLandmark conn = make_wall(std::atan2(nc.y(), nc.x()), nc.dot(vj),
                                              weak2, 0.5f * params.birth_nats, 0);
                const Eigen::Vector2f tc2 = conn.tangent();
                conn.s_min = tc2.dot(vj) - gap - 0.15f;
                conn.s_max = tc2.dot(vj) + gap + 0.15f;
                conn.has_extent = true;
                created.push_back(conn);
                return conn.id;
            };
            // Single forward pass with merging: collapse adjacent near-collinear walls within
            // 2.5 cells (below grid resolution), keeping the better-supported wall, so closure
            // does not fail on parallel adjacent edges.
            std::vector<std::uint64_t> ro;
            const auto push_entry = [&](std::uint64_t id, const Eigen::Vector2f& vj)
            {
                while (true)
                {
                    if (ro.empty()) { ro.push_back(id); return; }
                    if (ro.back() == id) return;
                    const auto* wa2 = dir_of(ro.back());
                    const auto* wb2 = dir_of(id);
                    if (wa2 == nullptr or wb2 == nullptr) { ro.push_back(id); return; }
                    const float dphi2 = wrap_pi(wa2->phi - wb2->phi);
                    const bool par  = std::abs(dphi2) < 0.1f;
                    const bool anti = std::abs(wrap_pi(dphi2 - kPi)) < 0.1f;
                    if (not par and not anti) { ro.push_back(id); return; }
                    const float gap = par ? std::abs(wa2->d - wb2->d) : std::abs(wa2->d + wb2->d);
                    if (par and gap < 2.5f * fgrid.cell)
                    {
                        // Merge: keep the better-supported line and RE-CHECK against the new back.
                        if (wb2->points_seen > wa2->points_seen) { ro.pop_back(); continue; }
                        return;
                    }
                    ro.push_back(connect(wa2, wb2, par, vj));
                    ro.push_back(id);
                    return;
                }
            };
            const int M2 = static_cast<int>(new_order.size());
            for (int m = 0; m < M2; ++m)
                push_entry(new_order[static_cast<size_t>(m)], starts[static_cast<size_t>(m)]);
            // The seam (back ↔ front) obeys the same rules.
            while (ro.size() > 3)
            {
                if (ro.back() == ro.front()) { ro.pop_back(); continue; }
                const auto* wa2 = dir_of(ro.back());
                const auto* wb2 = dir_of(ro.front());
                if (wa2 == nullptr or wb2 == nullptr) break;
                const float dphi2 = wrap_pi(wa2->phi - wb2->phi);
                const bool par  = std::abs(dphi2) < 0.1f;
                const bool anti = std::abs(wrap_pi(dphi2 - kPi)) < 0.1f;
                if (not par and not anti) break;
                const float gap = par ? std::abs(wa2->d - wb2->d) : std::abs(wa2->d + wb2->d);
                if (par and gap < 2.5f * fgrid.cell) { ro.pop_back(); continue; }
                ro.push_back(connect(wa2, wb2, par, starts.front()));
                break;
            }
            new_order = std::move(ro);
        }
        };
        // Promote referenced candidates to walls.
        for (auto& id : new_order)
            if (id >= 1000000000ULL)
            {
                const auto& c = candidates[static_cast<size_t>(id - 1000000000ULL)];
                WallLandmark w = make_wall(c.phi, c.d, c.information, params.birth_nats, c.last_ms);
                w.s_min = c.s_min; w.s_max = c.s_max; w.has_extent = c.npts > 0;
                w.frames_seen = c.frames; w.points_seen = c.npts;
                // Born with the support its candidate observed (one currency), which is also what
                // the adoption may spend for it.
                if (not c.bins.empty())
                {
                    w.bins_s0 = c.bins_s0;
                    w.exist_bins.resize(c.bins.size());
                    for (size_t b = 0; b < c.bins.size(); ++b)
                        w.exist_bins[b] = std::min(2.f * params.birth_nats, params.birth_nats + c.bins[b]);
                }
                support_in += c.evidence();
                created.push_back(w);
                id = w.id;
            }
        // Rectilinearize after candidate promotion: merge near-collinear parallel runs (< 2.5 cells),
        // insert perpendicular jogs between offset parallel runs, and insert caps between anti-parallel runs.
        rectilinearize();
        if (new_order.size() > 1 and new_order.front() == new_order.back()) new_order.pop_back();
        if (new_order.size() < 3)
        { if (params.debug_splice) rc::status::cprintf("[rederive] bail: only %zu runs after snap\n", new_order.size()); return false; }

        // Adopt iff the new cycle explains the observed free space BETTER (grid IoU) — the global
        // free-energy comparison, evaluated on the evidence both cycles claim to explain.
        for (const auto& w : created) walls.push_back(w);
        // Wrap preservation: transplant any evidence-backed anti-parallel thin pair (>= 500 pts)
        // missing as a pair from new_order so area-based adoption does not erase thin interior walls.
        {
            const auto near3 = [&](const WallLandmark* x, const WallLandmark* y)
            { return std::abs(wrap_pi(x->phi - y->phi)) < 0.2f and std::abs(x->d - y->d) < 0.3f; };
            for (size_t a2 = 0; a2 < order.size(); ++a2)
                for (size_t b2 = a2 + 1; b2 < order.size(); ++b2)
                {
                    const auto* fa = find(order[a2]);
                    const auto* fb = find(order[b2]);
                    if (fa == nullptr or fb == nullptr or fa->id == fb->id) continue;
                    if (std::abs(wrap_pi(wrap_pi(fa->phi - fb->phi) - kPi)) >= 0.35f
                        or std::abs(fa->d + fb->d) >= 0.5f) continue;
                    const auto* fs = (fa->points_seen >= fb->points_seen) ? fa : fb;
                    if (fs->points_seen < 500) continue;                         // evidence-backed only
                    // Check for loss as a PAIR: the new cycle must hold a matching anti-parallel
                    // thin pair, not just one surviving boundary face.
                    bool pair_present = false;
                    for (size_t k3 = 0; k3 < new_order.size() and not pair_present; ++k3)
                        for (size_t k4 = k3 + 1; k4 < new_order.size() and not pair_present; ++k4)
                        {
                            const auto* x2 = find(new_order[k3]);
                            const auto* y2 = find(new_order[k4]);
                            if (x2 == nullptr or y2 == nullptr) continue;
                            if (std::abs(wrap_pi(wrap_pi(x2->phi - y2->phi) - kPi)) >= 0.35f
                                or std::abs(x2->d + y2->d) >= 0.5f) continue;
                            if ((near3(x2, fa) and near3(y2, fb)) or (near3(x2, fb) and near3(y2, fa)))
                                pair_present = true;
                        }
                    if (pair_present) continue;
                    if (params.debug_splice)
                        rc::status::cprintf("[wrap-keep?] lost pair (d=%.3f pts=%d / d=%.3f pts=%d) — searching anchor\n",
                                    fa->d, fa->points_seen, fb->d, fb->points_seen);
                    // Anchor at the surviving member's entry and insert the cap and missing face
                    // beside it, letting polygon validation pick the valid variant.
                    int surv_pos = -1;
                    const WallLandmark* miss = nullptr;
                    for (size_t k3 = 0; k3 < new_order.size() and surv_pos < 0; ++k3)
                        if (const auto* w2 = find(new_order[k3]); w2 != nullptr)
                        {
                            if (near3(w2, fa)) { surv_pos = static_cast<int>(k3); miss = fb; }
                            else if (near3(w2, fb)) { surv_pos = static_cast<int>(k3); miss = fa; }
                        }
                    if (surv_pos < 0)
                    {
                        if (params.debug_splice)
                            rc::status::cprintf("[wrap-keep?] no anchor for the lost pair in the new cycle\n");
                        continue;
                    }
                    (void)miss;
                    // Transplant the pair's validated sub-path (faces plus cap, <= 5 entries) from the
                    // old cycle, trying orientations and neighbour resume modes until one builds cleanly.
                    int pa = -1, pb = -1;
                    for (size_t k3 = 0; k3 < order.size(); ++k3)
                    {
                        if (order[k3] == fa->id and pa < 0) pa = static_cast<int>(k3);
                        if (order[k3] == fb->id and pb < 0) pb = static_cast<int>(k3);
                    }
                    if (pa < 0 or pb < 0) continue;
                    const int NO = static_cast<int>(order.size());
                    const auto arc = [&](int from, int to)
                    {
                        std::vector<std::uint64_t> s2;
                        for (int k3 = from; ; k3 = (k3 + 1) % NO)
                        {
                            s2.push_back(order[static_cast<size_t>(k3)]);
                            if (k3 == to) break;
                            if (static_cast<int>(s2.size()) > 5) { s2.clear(); break; }
                        }
                        return s2;
                    };
                    std::vector<std::uint64_t> sub = arc(pa, pb);
                    if (sub.empty()) sub = arc(pb, pa);
                    if (sub.empty())
                    {
                        if (params.debug_splice)
                            rc::status::cprintf("[wrap-keep?] pair's old arc longer than 5 entries — skipped\n");
                        continue;
                    }
                    if (params.debug_splice)
                    {
                        rc::status::cprintf("[wk-arc]");
                        for (const auto ida2 : sub)
                            if (const auto* wA = find(ida2); wA != nullptr)
                                rc::status::cprintf(" (id=%llu phi=%.2f d=%.2f pts=%d)",
                                            (unsigned long long)wA->id, wA->phi, wA->d, wA->points_seen);
                        rc::status::cprintf("\n");
                    }
                    bool injected = false;
                    for (const bool fwd : {true, false})
                    {
                        if (injected) break;
                        std::vector<std::uint64_t> path = sub;
                        if (not fwd) std::reverse(path.begin(), path.end());
                        for (const int resume3 : {0, 1, 2})   // none / resume-prev after / resume-next before
                        {
                            if (injected) break;
                            std::vector<std::uint64_t> o2;
                            const int NN = static_cast<int>(new_order.size());
                            for (int j = 0; j < NN; ++j)
                            {
                                if (j == surv_pos)
                                {
                                    if (resume3 == 2) o2.push_back(new_order[static_cast<size_t>((j + 1) % NN)]);
                                    for (const auto idp : path) o2.push_back(idp);
                                    if (resume3 == 1) o2.push_back(new_order[static_cast<size_t>((j + NN - 1) % NN)]);
                                    continue;                 // the near-duplicate entry is replaced
                                }
                                o2.push_back(new_order[static_cast<size_t>(j)]);
                            }
                            const Polygon t2 = build_from(o2);
                            bool ok2 = t2.closed;
                            const char* wv = ok2 ? "valid" : "not-closed";
                            for (size_t e2 = 0; e2 < t2.verts.size() and ok2; ++e2)
                            {
                                const Eigen::Vector2f dv = t2.verts[(e2 + 1) % t2.verts.size()] - t2.verts[e2];
                                if (dv.norm() < 0.04f) { ok2 = false; wv = "short-edge"; break; }
                                const auto* We3 = find(t2.wall_of_edge[e2]);
                                if (We3 == nullptr) { ok2 = false; wv = "missing-wall"; break; }
                                if (Eigen::Vector2f(-dv.y(), dv.x()).dot(We3->normal()) <= 0.f)
                                { ok2 = false; wv = "interior"; break; }
                            }
                            if (params.debug_splice and not ok2)
                                rc::status::cprintf("[wk-var] arc=%zu fwd=%d res=%d -> %s [%.60s]\n",
                                            path.size(), static_cast<int>(fwd), resume3, wv, t2.status.c_str());
                            if (ok2)
                            {
                                new_order = std::move(o2);
                                injected = true;
                                if (params.debug_splice)
                                    rc::status::cprintf("[wrap-keep] transplanted the pair's %zu-entry arc (pts=%d) into the contour cycle\n",
                                                path.size(), fs->points_seen);
                            }
                        }
                    }
                    if (not injected and params.debug_splice)
                        rc::status::cprintf("[wrap-keep?] all transplant variants refused (surv_pos=%d)\n", surv_pos);
                }
        }
        const auto grid_iou = [&](const Polygon& poly) -> float
        {
            if (not poly.closed) return -1.f;
            long inter = 0, uni = 0;
            for (int i = 0; i < nx; i += 2)
                for (int j = 0; j < ny; j += 2)
                {
                    const bool fr_ = inc(i, j);
                    const bool in_ = corner_visibility::point_in_polygon(fgrid.at(i, j), poly.verts);
                    if (fr_ and in_) ++inter;
                    if (fr_ or in_) ++uni;
                }
            return (uni > 0) ? static_cast<float>(inter) / static_cast<float>(uni) : -1.f;
        };
        // Optionally repair self-crossings on a copy (moving beams/decisions aside to avoid copying them).
        if (params.adopt_repair)
        {
            // The copy needs walls and grid, not the beam store or the decision log: move those
            // out for the duration of the copy (a const-correct copy without them is not available).
            auto saved_beams = std::move(beams);
            auto saved_decisions = std::move(decisions);
            WallMap fix(*this);
            beams = std::move(saved_beams);
            decisions = std::move(saved_decisions);
            fix.order = new_order;
            Polygon pf = fix.build_polygon();
            for (size_t guard = 0; not pf.closed and not pf.crossing_edges.empty() and guard < fix.order.size(); ++guard)
            {
                if (not fix.repair_if_crossing(/*immediate=*/true)) break;
                pf = fix.build_polygon();
            }
            if (fix.order.size() != new_order.size() and params.debug_splice)
                rc::status::cprintf("[rederive] self-crossing repaired: %zu -> %zu entries\n", new_order.size(), fix.order.size());
            new_order = fix.order;
        }
        const Polygon pnew = build_from(new_order);
        const Polygon pold = build_from(order);
        const float iou_new = grid_iou(pnew);
        const float iou_old = grid_iou(pold);
        // Surrender: observed existence support above birth_nats erased by the new cycle (counted once
        // per wall; per-bin when surrender_by_extent is true, else only when no matching line remains).
        float surrender = 0.f;
        for (auto it = order.begin(); it != order.end(); ++it)
        {
            if (std::find(order.begin(), it, *it) != it) continue;   // count each wall once
            const auto* w = find(*it);
            if (w == nullptr) continue;
            // The span the new cycle holds on this line, over every entry that lies on it.
            bool held = false;
            float hs_min = std::numeric_limits<float>::infinity();
            float hs_max = -std::numeric_limits<float>::infinity();
            for (const auto id2 : new_order)
                if (const auto* w2 = find(id2); w2 != nullptr
                    and std::abs(wrap_pi(w->phi - w2->phi)) < 0.2f
                    and std::abs(w->d - w2->d) < 0.3f)
                {
                    held = true;
                    if (w2->has_extent) { hs_min = std::min(hs_min, w2->s_min); hs_max = std::max(hs_max, w2->s_max); }
                }
            if (held and not params.surrender_by_extent) continue;
            if (held and not w->has_extent) continue;          // nothing testable to compare
            if (held and hs_min > hs_max) continue;            // held, but the holder has no extent
            for (size_t bi = 0; bi < w->exist_bins.size(); ++bi)
            {
                const float above = std::max(0.f, w->exist_bins[bi] - params.birth_nats);
                if (above <= 0.f) continue;
                if (held)
                {
                    const float s = w->bins_s0 + (static_cast<float>(bi) + 0.5f) * params.exist_bin_m;
                    if (s >= hs_min and s <= hs_max) continue;  // this stretch survives
                }
                surrender += above;
            }
        }
        // ONE ENERGY for the adoption, the same as a splice: the grid's area term over the region
        // where the two cycles disagree, plus the support the created walls bring in, minus the
        // support surrendered, minus the code length of the vertices the new cycle adds.
        float e_var = 0.f;
        const float e_grid = pnew.closed and pold.closed ? jump_delta_nats(pold, pnew, 0, &e_var) : 0.f;
        const float code   = (static_cast<float>(pnew.verts.size()) - static_cast<float>(pold.verts.size())) * edge_code_nats(true);
        const float dE     = e_grid + support_in - surrender - code;
        // Health waiver: allow adoption without the +0.02 IoU margin when the incumbent fails
        // publish_corner_sigma and the challenger improves it; when adopt_waiver_priced is true,
        // require 2*ln(sigma_old/sigma_new) > code.
        float waiver_gain = 0.f;
        if (pnew.closed and pold.closed and pnew.worst_corner_sigma > 0.f
            and pold.worst_corner_sigma > 0.f)
            waiver_gain = 2.f * std::log(pold.worst_corner_sigma / pnew.worst_corner_sigma);
        const bool health_waiver = pnew.closed and pold.closed
            and iou_new >= iou_old
            and pold.worst_corner_sigma > params.publish_corner_sigma
            and pnew.worst_corner_sigma < pold.worst_corner_sigma
            and (not params.adopt_waiver_priced or waiver_gain > code);
        // Judge 3 adopts only when dE exceeds adopt_sigma_k * e_sigma (the uncertainty of the
        // grid evidence difference reported by jump_delta_nats). Judge 2 adopts any closed cycle,
        // judge 1 requires dE > 0, and judge 0 requires +0.02 grid IoU (or health_waiver) within
        // adopt_surrender_nats.
        const float e_sigma = std::sqrt(std::max(e_var, 0.f));
        const bool adopt_ok = params.adopt_judge == 3
            ? (pnew.closed and dE > params.adopt_sigma_k * e_sigma)
            : params.adopt_judge == 2
                ? pnew.closed
                : params.adopt_judge == 1
                    ? (pnew.closed and dE > 0.f)
                    : (((iou_new > iou_old + 0.02f) or health_waiver) and surrender <= params.adopt_surrender_nats);
        if (params.debug_splice)
        {
            rc::status::cprintf("[rederive] runs=%zu created=%zu closed=%d dE=%.1f (grid %.1f + in %.1f - out %.1f - code %.1f) iou %.3f->%.3f -> %s [%.70s]\n",
                        new_order.size(), created.size(), static_cast<int>(pnew.closed),
                        dE, e_grid, support_in, surrender, code, iou_old, iou_new,
                        adopt_ok ? "ADOPT" : "keep", pnew.status.c_str());
            rc::status::cprintf("[rederive]   margin: dE %.1f vs %.1f x sigma %.1f = %.1f nats -> %s\n",
                        dE, params.adopt_sigma_k, e_sigma, params.adopt_sigma_k * e_sigma,
                        dE > params.adopt_sigma_k * e_sigma ? "significant" : "noise");
            rc::status::cprintf("[rederive]   waiver: corner %.4f -> %.4f, gain %.1f nats vs code %.1f -> %s\n",
                        pold.worst_corner_sigma, pnew.worst_corner_sigma, waiver_gain, code,
                        health_waiver ? "waived" : "no");
        }
        // Debug trace when an adopted cycle drops an anti-parallel thin-wall pair.
        if (params.debug_splice and adopt_ok)
        {
            const auto pairs_of = [&](const std::vector<std::uint64_t>& ord)
            {
                std::vector<std::pair<const WallLandmark*, const WallLandmark*>> out;
                for (size_t a2 = 0; a2 < ord.size(); ++a2)
                    for (size_t b2 = a2 + 1; b2 < ord.size(); ++b2)
                    {
                        const auto* wa2 = find(ord[a2]);
                        const auto* wb2 = find(ord[b2]);
                        if (wa2 == nullptr or wb2 == nullptr or wa2->id == wb2->id) continue;
                        if (std::abs(wrap_pi(wrap_pi(wa2->phi - wb2->phi) - kPi)) < 0.35f
                            and std::abs(wa2->d + wb2->d) < 0.5f)
                            out.push_back({wa2, wb2});
                    }
                return out;
            };
            const auto near2 = [&](const WallLandmark* x, const WallLandmark* y)
            { return std::abs(wrap_pi(x->phi - y->phi)) < 0.2f and std::abs(x->d - y->d) < 0.3f; };
            const auto new_pairs = pairs_of(new_order);
            for (const auto& [oa, ob] : pairs_of(order))
            {
                bool kept = false;
                for (const auto& [na2, nb2] : new_pairs)
                    if ((near2(oa, na2) and near2(ob, nb2)) or (near2(oa, nb2) and near2(ob, na2)))
                    { kept = true; break; }
                if (not kept)
                    rc::status::cprintf("[adopt-loss] wrapped pair LOST by adoption: "
                                "(phi=%.3f d=%.3f pts=%d bins=%zu)/(phi=%.3f d=%.3f pts=%d bins=%zu) iou %.3f->%.3f\n",
                                oa->phi, oa->d, oa->points_seen, oa->exist_bins.size(),
                                ob->phi, ob->d, ob->points_seen, ob->exist_bins.size(),
                                iou_old, iou_new);
            }
        }
        referee("adopt", adopt_ok, dE, 0.f, code, pold.verts, pnew.verts);
        // Trial adoption: if the primary judge declines a closed cycle with dE > 0 and no trial is
        // open, snapshot the incumbent and re-evaluate inc_verts vs cha_verts after trial_frames.
        bool trial_open_now = false;
        if (not adopt_ok and params.trial_adoption and not trial_.open
            and pnew.closed and pold.closed and dE > 0.f)
        {
            trial_.walls = walls;
            // The trial's own new walls are already in `walls`; the snapshot is the map WITHOUT
            // them, so a revert leaves no orphans behind.
            for (const auto& w : created)
                for (int wi = static_cast<int>(trial_.walls.size()) - 1; wi >= 0; --wi)
                    if (trial_.walls[static_cast<size_t>(wi)].id == w.id)
                    { trial_.walls.erase(trial_.walls.begin() + wi); break; }
            trial_.order = order;
            trial_.candidates = candidates;
            trial_.inc_verts = pold.verts;
            trial_.cha_verts = pnew.verts;
            trial_.support_in = support_in;
            trial_.surrender = surrender;
            trial_.code = code;
            trial_.open = true;
            trial_.frames_left = std::max(1, params.trial_frames);
            trial_.opened_at = frames_observed_;
            trial_.dE_at_open = dE;
            trial_open_now = true;
            if (params.debug_splice)
                rc::status::cprintf("[trial] OPEN at frame %d: dE %.1f, iou %.3f->%.3f, %zu -> %zu edges, %d frames to prove it\n",
                            frames_observed_, dE, iou_old, iou_new, pold.verts.size(), pnew.verts.size(),
                            trial_.frames_left);
        }
        if (adopt_ok or trial_open_now)
        {
            order = new_order;
            // Erase promoted candidates (largest indices first) and orphaned walls.
            std::vector<size_t> promoted;
            for (const auto& w : created) (void)w;
            for (size_t ciq = candidates.size(); ciq-- > 0;)
            {
                bool used = false;
                // a promoted candidate's params now live in a wall on the order; drop near-duplicates
                for (const auto& id : order)
                    if (const auto* w = find(id); w != nullptr
                        and std::abs(wrap_pi(w->phi - candidates[ciq].phi)) < 0.05f
                        and std::abs(w->d - candidates[ciq].d) < 0.10f) { used = true; break; }
                if (used) candidates.erase(candidates.begin() + static_cast<long>(ciq));
            }
            for (int wi = static_cast<int>(walls.size()) - 1; wi >= 0; --wi)
                if (std::find(order.begin(), order.end(), walls[static_cast<size_t>(wi)].id) == order.end())
                    walls.erase(walls.begin() + wi);
            heal_order();
            reclassify_all();
            seed_extents_from_polygon();
            // The conservative judge approving a further change while a trial is open is the map
            // moving on with its blessing: the trial has served its purpose and its snapshot is
            // now older than anything worth restoring.
            if (adopt_ok and trial_.open and not trial_open_now)
            {
                if (params.debug_splice)
                    rc::status::cprintf("[trial] CLOSED by a judged adoption at frame %d\n", frames_observed_);
                trial_ = Trial{};
            }
            return true;
        }
        // Not better: discard the trial walls.
        for (const auto& w : created)
            if (const int wi = index_of(w.id); wi >= 0) walls.erase(walls.begin() + wi);
        return false;
    }
} // namespace rc::wallmap
