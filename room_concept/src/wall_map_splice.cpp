// WallMap topology surgery: candidate wall splicing and wall-order healing.
#include "wall_map.h"
#include "wall_map_internal.h"
#include "../../common/status_stream/status_sink.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace rc::wallmap
{
    using namespace detail;

    void WallMap::splice_out(std::uint64_t id)
    {
        order.erase(std::remove(order.begin(), order.end(), id), order.end());
        if (const int i = index_of(id); i >= 0) walls.erase(walls.begin() + i);
        heal_order();
    }

    void WallMap::heal_order()
    {
        // Heal: adjacent duplicates collapse; adjacent near-parallel edges have no corner — drop the
        // weaker one; an A,B,A sandwich is a zero-width spike (its two corners coincide) — drop B.
        // Runs after every death, merge and commit: a merge that fuses a jog into a real wall is what
        // creates the sandwiches.
        bool again = true;
        while (again and order.size() >= 2)
        {
            again = false;
            const int N = static_cast<int>(order.size());
            for (int i = 0; i < N; ++i)
            {
                const std::uint64_t ida = order[static_cast<size_t>(i)];
                const std::uint64_t idb = order[static_cast<size_t>((i + 1) % N)];
                if (ida == idb)
                { order.erase(order.begin() + i); again = true; break; }
                const auto* A = find(ida); const auto* B = find(idb);
                if (A == nullptr or B == nullptr)
                { order.erase(order.begin() + ((A == nullptr) ? i : (i + 1) % N)); again = true; break; }
                const float sin_ab = std::abs(A->normal().x() * B->normal().y() - A->normal().y() * B->normal().x());
                if (sin_ab < 5e-2f)
                {
                    const bool drop_a = A->points_seen < B->points_seen;
                    order.erase(order.begin() + (drop_a ? i : (i + 1) % N));
                    again = true; break;
                }
                // A,B,A — a zero-width spike (both corners coincide): drop B, the duplicate collapses next pass.
                const std::uint64_t idc = order[static_cast<size_t>((i + 2) % N)];
                if (ida == idc and N >= 3)
                { order.erase(order.begin() + (i + 1) % N); again = true; break; }
            }
        }
        // Walls no longer referenced by the order are not part of the model any more.
        for (int i = static_cast<int>(walls.size()) - 1; i >= 0; --i)
            if (std::find(order.begin(), order.end(), walls[static_cast<size_t>(i)].id) == order.end())
                walls.erase(walls.begin() + i);
    }

    // ─────────────────────────────────────────────────────────────────────────────────────────────
    //  Splice jumps.
    // ─────────────────────────────────────────────────────────────────────────────────────────────
    int WallMap::try_splice(const Candidate& c, FrameResult& fr, std::int64_t ts)
    {
        if (order.size() < 3) return -1;
        // STRICT MANHATTAN: an off-axis candidate is not structural at this stage. It is kept in
        // the candidate bank (rejection preserves it) as the input of the chamfer postprocessing.
        if (params.manhattan_strict and theta0_born)
        {
            float best_eps = std::numeric_limits<float>::infinity();
            for (int k = 0; k < 4; ++k)
                best_eps = std::min(best_eps,
                                    std::abs(wrap_pi(c.phi - theta0 - static_cast<float>(k) * kPi * 0.5f)));
            // The gate widens by θ0's own honest uncertainty and anneals as walls confirm.
            if (best_eps > params.manhattan_gate_rad + 2.f * theta0_sigma())
            {
                if (params.debug_splice)
                    rc::status::cprintf("[mh-gate] refused cand phi=%.3f d=%.3f npts=%d eps=%.1fdeg gate=%.1fdeg\n",
                                c.phi, c.d, c.npts, best_eps * 180.f / kPi,
                                (params.manhattan_gate_rad + 2.f * theta0_sigma()) * 180.f / kPi);
                return -1;
            }
        }
        const int N = static_cast<int>(order.size());
        // Chosen across ALL hosts and cases by SCORE, not first-valid: a valid polygon cannot tell
        // the right corner from a wrong one (the chamfer once replaced a dead ghost at the ghost's
        // position, wherever that was). The score is how much of C's OBSERVED extent lies on the
        // polygon edge C would get — evidence placing the jump, not geometry alone.
        struct Best { float score = -1.f; std::vector<WallLandmark> new_walls; std::vector<std::uint64_t> ord; std::uint64_t host = 0; bool is_stub = false; };
        Best best_v;
        // Occam on ties: a notch side wall and a free-standing stub both start at the host and run
        // interior, and both variants place the candidate's full extent — the SCORE ties. At equal
        // evidence the simpler structure (fewer new walls) must win, or the stub (listed first)
        // hijacks every notch. Lexicographic (score, −new walls).
        const auto better = [&](float score, size_t n_new)
        {
            if (score > best_v.score + 1e-3f) return true;
            if (score < best_v.score - 1e-3f) return false;
            return best_v.score >= 0.f and n_new < best_v.new_walls.size();
        };
        const Eigen::Vector2f n_c = linefit::normal_of(c.phi), t_c = linefit::tangent_of(c.phi);
        const Eigen::Vector2f c0 = n_c * c.d + t_c * c.s_min, c1 = n_c * c.d + t_c * c.s_max;
        const float tol = params.splice_end_tol;

        // ── Stub-vs-boundary discriminator, measured on the free grid ────────────────────────────
        // Every boundary splice (notch, corner cut, replacement, direct) makes C a boundary edge:
        // interior in FRONT of C, exterior BEHIND it. The STUB claims the opposite — the room
        // CONTINUES behind the face and wraps around a free-standing interior wall. The two classes
        // differ over exactly one observable region (the strip behind C beyond the thin-wall
        // thickness), so the global ΔF selection the stub was gated on reduces to evidence there:
        // free cells count only if CONNECTED to the robot's own free component (a room change can
        // leave stale free log-odds behind a new wall — the grid never forgets — but that region is
        // sealed off, and unreachable free space supports no wrap); occupied cells refute; unknown
        // cells are silent.
        if (comp_cache_ts_ != ts)
        {
            comp_cache_ = free_component(last_pose_xy_);
            comp_cache_ts_ = ts;
        }
        const float wrap_evidence = [&]() -> float
        {
            if (not fgrid.ready() or comp_cache_.empty() or c.s_max <= c.s_min) return 0.f;
            int net = 0, ntot = 0;
            const float ds = std::max(fgrid.cell, (c.s_max - c.s_min) / 24.f);
            const float t_from = params.stub_thickness + fgrid.cell, t_to = params.stub_thickness + 0.5f;
            for (float s = c.s_min + 0.5f * ds; s < c.s_max; s += ds)
            {
                // Skip columns where a fresh connected-free cell lies directly on the candidate line
                // (extent spill past the real wall end into open room).
                {
                    const Eigen::Vector2f pl = n_c * c.d + t_c * s;
                    const int li = static_cast<int>((pl.x() - fgrid.x0) / fgrid.cell);
                    const int lj = static_cast<int>((pl.y() - fgrid.y0) / fgrid.cell);
                    if (fgrid.in(li, lj) and fgrid.is_free(li, lj)
                        and comp_cache_[static_cast<size_t>(fgrid.idx(li, lj))] != 0
                        and fgrid.free_ms[static_cast<size_t>(fgrid.idx(li, lj))] >= c.first_ms) continue;
                }
                for (float t = t_from + 0.5f * fgrid.cell; t < t_to; t += fgrid.cell)
                {
                    const Eigen::Vector2f p = n_c * (c.d - t) + t_c * s;
                    const int gi = static_cast<int>((p.x() - fgrid.x0) / fgrid.cell);
                    const int gj = static_cast<int>((p.y() - fgrid.y0) / fgrid.cell);
                    if (not fgrid.in(gi, gj)) continue;
                    ++ntot;
                    // A free cell asserts the wrap only when (a) currently CONNECTED to the robot's
                    // free component and (b) marked free at full weight AFTER this face first
                    // existed: passage while the face stood proves the room goes AROUND it. A room
                    // change leaves stale free log-odds behind a new wall (the grid never forgets),
                    // and a young wall's porous seal lets a bare connectivity flood leak through.
                    if (fgrid.is_occupied(gi, gj)) --net;
                    else if (fgrid.is_free(gi, gj) and comp_cache_[static_cast<size_t>(fgrid.idx(gi, gj))] != 0
                             and fgrid.free_ms[static_cast<size_t>(fgrid.idx(gi, gj))] >= c.first_ms) ++net;
                }
            }
            return (ntot > 0) ? static_cast<float>(net) / static_cast<float>(ntot) : 0.f;
        }();
        const bool wraps_behind = params.enable_stub_jumps and wrap_evidence > params.stub_free_behind_min;
        // Do not fabricate a new mirror face if an anti-parallel mapped wall already overlaps C;
        // wrap-completion uses the existing wall as the mirror instead.
        bool mirror_exists = false;
        if (wraps_behind)
            for (const auto& w2 : walls)
                if (std::abs(wrap_pi(wrap_pi(w2.phi - c.phi) - kPi)) < 0.35f
                    and std::abs(w2.d + c.d) < 0.35f and w2.has_extent
                    and -w2.s_max < c.s_max and -w2.s_min > c.s_min)
                    { mirror_exists = true; break; }
        const Polygon poly_cur = build_polygon();
        if (params.debug_splice)
            rc::status::cprintf("[splice] cand phi=%.3f d=%.3f s[%.2f,%.2f] npts=%d wrap=%.2f %s\n",
                        c.phi, c.d, c.s_min, c.s_max, c.npts, wrap_evidence,
                        wraps_behind ? "STUB-CLASS" : "boundary-class");

        for (int i = 0; i < N; ++i)
        {
            WallLandmark* E = find(order[static_cast<size_t>(i)]);
            if (E == nullptr or not E->has_extent) continue;
            // `E` points into `walls`; the trial loop below push_backs (may reallocate) and
            // resizes back (does not restore the old buffer). Nothing may read `E` after the first
            // trial push — the host id is the only thing needed there, so it is copied out here.
            const std::uint64_t host_id = E->id;
            const float dphi = wrap_pi(c.phi - E->phi);
            const bool parallel = std::abs(dphi) < kPi / 4.f;
            // Anti-parallel: a face looking the other way is not an edge of THIS boundary — except
            // as the FAR FACE of the host itself, when the room provably wraps around it (the
            // WRAP-COMPLETION family below). Everything else skips anti-parallel hosts.
            const bool antiparallel = std::abs(dphi) > 3.f * kPi / 4.f;
            if (antiparallel and params.debug_splice)
                rc::status::cprintf("[splice]   antipar host %llu: dsum=%.2f ext=%d wrap_ok=%d\n",
                            (unsigned long long)E->id, c.d + E->d,
                            static_cast<int>(E->has_extent), static_cast<int>(wraps_behind));
            if (antiparallel and not (wraps_behind and std::abs(c.d + E->d) < 0.35f and E->has_extent))
                continue;

            const Eigen::Vector2f tE = E->tangent();
            float a = tE.dot(c0), b = tE.dot(c1);
            if (a > b) std::swap(a, b);
            if (b < E->s_min - tol or a > E->s_max + tol) continue;   // no overlap with the host span
            if (parallel)
            {
                // A parallel candidate at (nearly) the host's own offset is a twin, not a jump.
                const float dd = std::abs(c.d - E->d);
                if (dd < 3.f * params.map_sigma_d) continue;
            }

            const std::uint64_t prev_id = order[static_cast<size_t>((i + N - 1) % N)];
            const std::uint64_t next_id = order[static_cast<size_t>((i + 1) % N)];
            const bool at_lo = a <= E->s_min + tol;   // reaches the corner shared with NEXT (s decreasing walk)
            const bool at_hi = b >= E->s_max - tol;   // reaches the corner shared with PREV

            // Jog line ⊥ to E through tangent coordinate s0: normal ±t_E, offset ±s0. The normal must
            // point INTO the room; both signs are tried and the polygon validation plus an interior
            // test picks the survivor.
            const auto make_jog = [&](float s0, int sign) -> WallLandmark
            {
                const float phi_j = wrap_pi(E->phi + static_cast<float>(sign) * kPi * 0.5f);
                const Eigen::Vector2f n_j = linefit::normal_of(phi_j);
                const float d_j = n_j.dot(tE * s0);
                const Eigen::Matrix2f prior_info =
                    Eigen::Vector2f(1.f / (params.rect_prior_sigma_phi_rad * params.rect_prior_sigma_phi_rad),
                                    1.f / (params.rect_prior_sigma_d * params.rect_prior_sigma_d)).asDiagonal();
                WallLandmark J = make_wall(phi_j, d_j, prior_info, 0.5f * params.birth_nats, ts);
                // The jog physically spans from the host's line to the candidate's line — DECLARE
                // that, or the corner-evidence gate cannot see a jog edge amputate a room: an
                // extent-less trial wall is skipped by the gate, and a jog once extended 4 m to the
                // opposite wall, cutting off everything beyond it (synthetic spur harness).
                const Eigen::Vector2f t_j = linefit::tangent_of(phi_j);
                const Eigen::Vector2f p1 = linefit::normal_of(E->phi) * E->d + tE * s0;
                const Eigen::Vector2f p2 = p1 + n_c * (c.d - n_c.dot(p1));
                J.s_min = std::min(t_j.dot(p1), t_j.dot(p2)) - 0.10f;
                J.s_max = std::max(t_j.dot(p1), t_j.dot(p2)) + 0.10f;
                J.has_extent = true;
                return J;
            };

            // Enumerate order variants (walls listed by VALUE first; committed only on validation).
            struct Variant { std::vector<WallLandmark> new_walls; std::vector<std::uint64_t> ord; bool is_stub = false; };
            std::vector<Variant> variants;
            const auto splice_at = [&](const std::vector<std::uint64_t>& inserted, bool replace_host_after) -> std::vector<std::uint64_t>
            {
                std::vector<std::uint64_t> o;
                for (int j = 0; j < N; ++j)
                {
                    o.push_back(order[static_cast<size_t>(j)]);
                    if (j == i)
                    {
                        for (auto id : inserted) o.push_back(id);
                        if (replace_host_after) o.push_back(E->id);   // the host line resumes (notch)
                    }
                }
                return o;
            };

            WallLandmark C = make_wall(c.phi, c.d, c.information, params.birth_nats, ts);
            C.s_min = c.s_min; C.s_max = c.s_max; C.has_extent = c.npts > 0;
            C.frames_seen = c.frames; C.points_seen = c.npts;
            // The wall is born with the support its candidate observed, on top of the birth seed:
            // a bin at exactly the seed is untested, everything above it was seen (one currency).
            if (not c.bins.empty())
            {
                C.bins_s0 = c.bins_s0;
                C.exist_bins.resize(c.bins.size());
                for (size_t b = 0; b < c.bins.size(); ++b)
                    C.exist_bins[b] = std::min(2.f * params.birth_nats, params.birth_nats + c.bins[b]);
            }

            // Run replacement: substitute a consecutive run of edges starting at E when their
            // combined point support is strictly less than the candidate's own.
            if (not antiparallel)
            for (int L = 1; L <= std::min(5, N - 3); ++L)
            {
                int run_pts = 0;
                bool run_ok = true;
                for (int j = 0; j < L; ++j)
                {
                    const auto* Wj = find(order[static_cast<size_t>((i + j) % N)]);
                    if (Wj == nullptr) { run_ok = false; break; }
                    run_pts += Wj->points_seen;
                }
                if (not run_ok or run_pts >= c.npts) continue;
                Variant v;
                v.new_walls = {C};
                std::vector<std::uint64_t> o;
                for (int j = 0; j < N; ++j)
                {
                    const int rel = (j - i + N) % N;
                    if (rel == 0) o.push_back(C.id);
                    if (rel < L) continue;               // the run is gone
                    o.push_back(order[static_cast<size_t>(j)]);
                }
                v.ord = std::move(o);
                variants.push_back(std::move(v));
            }

            // REPLACEMENT: C substitutes E outright. Allowed on the evidence, not on geometry alone —
            // validation cannot tell "the prior's side was wrong" from "amputate a supported wall"
            // (swapping the east wall for a notch line also builds a valid polygon). A host that has
            // NEVER been confirmed (frames_seen == 0: a tilted OBB side the gate refused for ever) may
            // be substituted; a supported host only when the candidate covers both its ends.
            if (not antiparallel and (E->frames_seen == 0 or (at_lo and at_hi)))
            {
                Variant v;
                v.new_walls = {C};
                std::vector<std::uint64_t> o = order;
                o[static_cast<size_t>(i)] = C.id;
                v.ord = std::move(o);
                variants.push_back(std::move(v));
            }
            for (int sign : {+1, -1})
            {
                if (parallel and not at_lo and not at_hi)
                {
                    // Middle notch/extension: E, jog(b), C, jog(a), E.
                    Variant v;
                    v.new_walls = {make_jog(b, sign), C, make_jog(a, -sign)};
                    v.ord = splice_at({v.new_walls[0].id, v.new_walls[1].id, v.new_walls[2].id}, true);
                    variants.push_back(std::move(v));
                }
                if (parallel and at_lo and not at_hi)
                {
                    // Corner cut with NEXT: E, jog(b), C, next.
                    Variant v;
                    v.new_walls = {make_jog(b, sign), C};
                    v.ord = splice_at({v.new_walls[0].id, v.new_walls[1].id}, false);
                    variants.push_back(std::move(v));
                }
                if (parallel and at_hi and not at_lo)
                {
                    // Corner cut with PREV: prev, C, jog(a), E.
                    Variant v;
                    v.new_walls = {C, make_jog(a, sign)};
                    std::vector<std::uint64_t> o;
                    for (int j = 0; j < N; ++j)
                    {
                        if (j == i) { o.push_back(v.new_walls[0].id); o.push_back(v.new_walls[1].id); }
                        o.push_back(order[static_cast<size_t>(j)]);
                    }
                    v.ord = std::move(o);
                    variants.push_back(std::move(v));
                }
            }
            // STUB: a candidate roughly ⊥ to the host whose extent runs from the host's line INTO
            // the interior is not a T-junction to ignore — it is a WALL IN THE MIDDLE of the space,
            // and the boundary wraps around it: [E, near-face, tip, far-face, E]. The observed
            // candidate is one face; its mirror starts at a thin-wall prior thickness and the tip at
            // the deep end; evidence (and the other face's own candidate, which twin-fuses into the
            // mirror) refines both. This is what makes the room CONCAVE around interior walls.
            if (not parallel and not antiparallel and wraps_behind and not mirror_exists)
            {
                const float e0 = E->normal().dot(c0) - E->d;   // distances from the host line,
                const float e1 = E->normal().dot(c1) - E->d;   // positive = interior side
                const float near_e = std::min(e0, e1), far_e = std::max(e0, e1);
                const Eigen::Vector2f near_p = (e0 <= e1) ? c0 : c1;
                const Eigen::Vector2f far_p  = (e0 <= e1) ? c1 : c0;
                const float s_att = tE.dot(near_p);
                if (params.debug_splice)
                    rc::status::cprintf("[splice]   stub geom @host %llu: near_e=%.2f far_e=%.2f s_att=%.2f span[%.2f,%.2f]\n",
                                (unsigned long long)E->id, near_e, far_e, s_att, E->s_min, E->s_max);
                if (near_e >= -tol and near_e <= tol
                    and far_e >= 4.f * params.exist_bin_m
                    and s_att > E->s_min + tol and s_att < E->s_max - tol)
                {
                    // The mirror goes WHERE THE MATTER IS: scan depth behind C for the boundary
                    // where free space begins — matter cannot be where free passage was observed.
                    // The fixed thickness prior put the mirror 4 cm into open space beside a real
                    // 8 cm wall, and the false face wrecked the cycle when the real one arrived.
                    // Unobserved depths fall back to the prior thickness.
                    float t0 = -1.f;
                    for (float tt = fgrid.cell; tt <= 0.4f + 1e-3f; tt += fgrid.cell)
                    {
                        int fre = 0, tot = 0;
                        const float ds2 = std::max(fgrid.cell, (c.s_max - c.s_min) / 16.f);
                        for (float s2 = c.s_min + 0.5f * ds2; s2 < c.s_max; s2 += ds2)
                        {
                            const Eigen::Vector2f p2 = n_c * (c.d - tt) + t_c * s2;
                            const int gi2 = static_cast<int>((p2.x() - fgrid.x0) / fgrid.cell);
                            const int gj2 = static_cast<int>((p2.y() - fgrid.y0) / fgrid.cell);
                            if (not fgrid.in(gi2, gj2)) continue;
                            ++tot;
                            if (fgrid.is_free(gi2, gj2)) ++fre;
                        }
                        if (tot > 0 and 2 * fre > tot) { t0 = std::max(tt - fgrid.cell, fgrid.cell); break; }
                    }
                    if (t0 < 0.f) t0 = params.stub_thickness;
                    const Eigen::Matrix2f prior_info =
                        Eigen::Vector2f(1.f / (params.rect_prior_sigma_phi_rad * params.rect_prior_sigma_phi_rad),
                                        1.f / (params.rect_prior_sigma_d * params.rect_prior_sigma_d)).asDiagonal();
                    // Mirror face: parallel to C at t0 on the side OPPOSITE C's normal, facing back.
                    WallLandmark M = make_wall(wrap_pi(c.phi + kPi), t0 - c.d, prior_info,
                                               0.5f * params.birth_nats, ts);
                    // Tip: ⊥ to C through the deep end, both normal signs tried via variants.
                    const float s_far = linefit::tangent_of(c.phi).dot(far_p);
                    for (int tsign : {+1, -1})
                    {
                        const float phi_t = wrap_pi(c.phi + static_cast<float>(tsign) * kPi * 0.5f);
                        WallLandmark T = make_wall(phi_t,
                                                   linefit::normal_of(phi_t).dot(linefit::tangent_of(c.phi) * s_far),
                                                   prior_info, 0.5f * params.birth_nats, ts);
                        for (bool c_first : {true, false})
                        {
                            Variant v;
                            v.is_stub = true;
                            WallLandmark Cw = C, Mw = M, Tw = T;
                            v.new_walls = c_first ? std::vector<WallLandmark>{Cw, Tw, Mw}
                                                  : std::vector<WallLandmark>{Mw, Tw, Cw};
                            v.ord = splice_at({v.new_walls[0].id, v.new_walls[1].id, v.new_walls[2].id}, true);
                            variants.push_back(std::move(v));
                        }
                    }
                }
            }

            // Wrap completion: when C is the anti-parallel far face of host E within thin-wall
            // separation and free space wraps behind C, insert a tip cap T between E and C (with
            // optional neighbour resume) rather than fabricating a duplicate mirror.
            if (antiparallel and wraps_behind and std::abs(c.d + E->d) < 0.35f and E->has_extent)
            {
                const Eigen::Matrix2f prior_info =
                    Eigen::Vector2f(1.f / (params.rect_prior_sigma_phi_rad * params.rect_prior_sigma_phi_rad),
                                    1.f / (params.rect_prior_sigma_d * params.rect_prior_sigma_d)).asDiagonal();
                for (float s_end : {c.s_min, c.s_max})
                    for (int tsign : {+1, -1})
                    {
                        const float phi_t = wrap_pi(c.phi + static_cast<float>(tsign) * kPi * 0.5f);
                        const Eigen::Vector2f p_tip = n_c * c.d + t_c * s_end;
                        const WallLandmark T = make_wall(phi_t, linefit::normal_of(phi_t).dot(p_tip),
                                                         prior_info, 0.5f * params.birth_nats, ts);
                        for (bool c_after : {true, false})
                            for (bool resume : {false, true})
                            {
                                Variant v;
                                v.is_stub = true;
                                v.new_walls = {T, C};
                                std::vector<std::uint64_t> o;
                                for (int j = 0; j < N; ++j)
                                {
                                    if (j == i and not c_after)
                                    {
                                        if (resume) o.push_back(order[static_cast<size_t>((j + 1) % N)]);
                                        o.push_back(C.id); o.push_back(T.id);
                                    }
                                    o.push_back(order[static_cast<size_t>(j)]);
                                    if (j == i and c_after)
                                    {
                                        o.push_back(T.id); o.push_back(C.id);
                                        if (resume) o.push_back(order[static_cast<size_t>((j + N - 1) % N)]);
                                    }
                                }
                                v.ord = std::move(o);
                                variants.push_back(std::move(v));
                            }
                    }
            }

            // Direct connection, no jog — for ANY angle: a 45° chamfer sits exactly on the
            // parallel/oblique boundary, and when the candidate's endpoint lies ON the host line the
            // jog is zero-length by geometry. Validation + score decide against the jog variants.
            if (not antiparallel and at_lo)
            {
                Variant v; v.new_walls = {C};
                v.ord = splice_at({C.id}, false);
                variants.push_back(std::move(v));
            }
            if (not antiparallel and at_hi)
            {
                Variant v; v.new_walls = {C};
                std::vector<std::uint64_t> o;
                for (int j = 0; j < N; ++j)
                {
                    if (j == i) o.push_back(C.id);
                    o.push_back(order[static_cast<size_t>(j)]);
                }
                v.ord = std::move(o);
                variants.push_back(std::move(v));
            }
            (void)prev_id; (void)next_id;

            for (auto& v : variants)
            {
                // The discriminator's verdict is class-wide: connected free space behind C refutes
                // every boundary variant (they all claim exterior there); its absence refutes the stub.
                if (v.is_stub != wraps_behind) continue;
                // Trial: add the new walls, build, validate, score, roll back.
                const size_t walls_before = walls.size();
                for (const auto& w : v.new_walls) walls.push_back(w);
                Polygon poly = build_from(v.ord);
                bool ok = poly.closed;
                const char* why = ok ? "valid" : "not-closed";
                std::uint64_t c_id = v.new_walls.back().id;
                for (const auto& w : v.new_walls) if (std::abs(wrap_pi(w.phi - c.phi)) < 1e-4f) c_id = w.id;
                float score = -1.f;
                if (ok)
                {
                    // LOCAL interior test, exact for any simple polygon: on a CCW cycle the interior
                    // is LEFT of travel, so each edge's walk direction must have the wall's inward
                    // normal on its left. The old "normal points at the centroid" test was a
                    // convexity assumption in disguise — it would refuse every deep concavity (the
                    // mid-space walls the room wraps around) by construction.
                    for (size_t e = 0; e < poly.verts.size() and ok; ++e)
                    {
                        const Eigen::Vector2f dirv = poly.verts[(e + 1) % poly.verts.size()] - poly.verts[e];
                        if (dirv.norm() < 0.05f) { ok = false; break; }
                        const auto* We = find(poly.wall_of_edge[e]);
                        if (We == nullptr) { ok = false; break; }
                        const Eigen::Vector2f left(-dirv.y(), dirv.x());
                        if (left.dot(We->normal()) <= 0.f) { ok = false; break; }
                    }
                }
                if (not ok and why[0] == 'v') why = "interior";
                if (ok)
                {
                    // Every corner of the trial cycle must sit NEAR the observed evidence of the two
                    // edges forming it. A cycle can look valid while a near-parallel adjacency throws
                    // a corner kilometres out (run replacement produced a 4e6 m "corner"): a corner
                    // beyond any observed extent is speculation, and commits are evidence-gated.
                    const int np = static_cast<int>(poly.verts.size());
                    for (int e2 = 0; e2 < np and ok; ++e2)
                    {
                        const auto* W2 = find(poly.wall_of_edge[static_cast<size_t>(e2)]);
                        if (W2 == nullptr) { ok = false; break; }
                        float smin = 0.f, smax = 0.f; bool have = false;
                        if (W2->has_extent) { smin = W2->s_min; smax = W2->s_max; have = true; }
                        else if (W2->id == c_id) { smin = c.s_min; smax = c.s_max; have = true; }
                        if (not have) continue;
                        const Eigen::Vector2f tv2 = W2->tangent();
                        for (const Eigen::Vector2f& vv : {poly.verts[static_cast<size_t>(e2)],
                                                          poly.verts[static_cast<size_t>((e2 + 1) % np)]})
                        {
                            const float sc = tv2.dot(vv);
                            if (sc < smin - 1.0f or sc > smax + 1.0f) { ok = false; break; }
                        }
                    }
                }
                if (not ok and why[0] == 'v') why = "corner";
                if (ok and not comp_cache_.empty())
                {
                    // A NEW wall's edge may not run through space the robot has seen FREE while
                    // this candidate existed: matter cannot be where fresh passage was observed.
                    // The amputating corner-cut passes every geometric gate — a jog spanning 4 m of
                    // toured room to reach a distant host is self-consistent — but the grid watched
                    // beams cross its claimed line (synthetic spur harness). Stale free history
                    // stays silent, so a genuine room change (the notch) still commits over its past.
                    for (size_t e2 = 0; e2 < poly.verts.size() and ok; ++e2)
                    {
                        const std::uint64_t eid = poly.wall_of_edge[e2];
                        bool is_new = false;
                        for (const auto& nwl : v.new_walls) if (nwl.id == eid) { is_new = true; break; }
                        if (not is_new) continue;
                        const Eigen::Vector2f a2 = poly.verts[e2];
                        const Eigen::Vector2f b2 = poly.verts[(e2 + 1) % poly.verts.size()];
                        int nfree = 0, ntot2 = 0;
                        const int nsamp = std::max(2, static_cast<int>((b2 - a2).norm() / fgrid.cell));
                        for (int k2 = 0; k2 <= nsamp; ++k2)
                        {
                            const Eigen::Vector2f p = a2 + (b2 - a2) * (static_cast<float>(k2) / static_cast<float>(nsamp));
                            const int gi = static_cast<int>((p.x() - fgrid.x0) / fgrid.cell);
                            const int gj = static_cast<int>((p.y() - fgrid.y0) / fgrid.cell);
                            if (not fgrid.in(gi, gj)) continue;
                            ++ntot2;
                            if (fgrid.is_free(gi, gj) and comp_cache_[static_cast<size_t>(fgrid.idx(gi, gj))] != 0
                                and fgrid.free_ms[static_cast<size_t>(fgrid.idx(gi, gj))] >= c.first_ms) ++nfree;
                        }
                        if (ntot2 > 0 and 2 * nfree > ntot2) ok = false;
                    }
                    if (not ok and why[0] == 'v') why = "edge-free";
                }
                if (ok)
                {
                    // Score: length of C's observed extent that lies on C's polygon edge.
                    for (size_t e = 0; e < poly.wall_of_edge.size(); ++e)
                        if (poly.wall_of_edge[e] == c_id)
                        {
                            const Eigen::Vector2f tc = linefit::tangent_of(c.phi);
                            float s0 = tc.dot(poly.verts[e]);
                            float s1 = tc.dot(poly.verts[(e + 1) % poly.verts.size()]);
                            if (s0 > s1) std::swap(s0, s1);
                            score = std::max(score, std::min(s1, c.s_max) - std::max(s0, c.s_min));
                        }
                }
                walls.resize(walls_before);
                if (params.debug_splice)
                    rc::status::cprintf("[splice]   %s-variant nw=%zu ord=%zu why=%s score=%.2f host=%llu\n",
                                v.is_stub ? "stub" : "bnd",
                                v.new_walls.size(), v.ord.size(), why, score, (unsigned long long)host_id);
                // Require minimal overlap (> 0.5 bin) so collinear-merged candidates are not rejected;
                // order-quantized global acceptance below filters bad placements on evidence.
                if (ok and score > 0.5f * params.exist_bin_m and better(score, v.new_walls.size()))
                    best_v = Best{score, v.new_walls, v.ord, host_id, v.is_stub};
            }
        }
        if (best_v.score < 0.f)
        {
            if (params.debug_splice and wraps_behind)
                rc::status::cprintf("[splice]   no stub variant survived for cand phi=%.3f d=%.3f\n", c.phi, c.d);
            return -1;
        }
        // Order-quantized global acceptance: the winner must pay for its new edges (edge_code_nats)
        // plus surrendered support using newly explained evidence where the two polygons disagree.
        for (const auto& w : best_v.new_walls) walls.push_back(w);
        {
            const Polygon trial = build_from(best_v.ord);
            // Stub claims pay in candidate bin evidence (thin wall bodies are carved by grazing beams
            // in the grid); boundary splices pay in grid cell log-odds.
            const float dnats = best_v.is_stub ? c.evidence() : jump_delta_nats(poly_cur, trial, c.first_ms);   // per-bin currency
            const int dorder = static_cast<int>(best_v.ord.size()) - static_cast<int>(order.size());
            // Code length of new edges: |dorder| edges floored at replace_code_edges (even replacements
            // pay a noise floor); an odd jump's extra edge is off-class and pays for its angle too.
            const int new_edges = std::max(params.replace_code_edges, std::abs(dorder));
            const bool off_class = std::abs(dorder) % 2 == 1;
            float cost = static_cast<float>(new_edges) * edge_code_nats(true)
                       + (off_class ? edge_code_nats(false) - edge_code_nats(true) : 0.f);
            // SURRENDER, the same term and the same currency the re-derivation judge uses: the
            // observed existence support this cycle would erase. Counted once per wall, only for
            // walls the new cycle does not hold anywhere along their LINE, and only ABOVE the birth
            // seed — a wall that has merely been born costs nothing to drop, a wall the sensor has
            // confirmed for a hundred frames costs what it earned.
            float surrender = 0.f;
            if (params.splice_surrender)
                for (auto it = order.begin(); it != order.end(); ++it)
                {
                    if (std::find(order.begin(), it, *it) != it) continue;   // once per wall
                    if (std::find(best_v.ord.begin(), best_v.ord.end(), *it) != best_v.ord.end()) continue;
                    const auto* w = find(*it);
                    if (w == nullptr) continue;
                    const WallLandmark* held_by = nullptr;
                    for (const auto id2 : best_v.ord)
                        if (const auto* w2 = find(id2); w2 != nullptr
                            and std::abs(wrap_pi(w->phi - w2->phi)) < 0.2f
                            and std::abs(w->d - w2->d) < 0.3f) { held_by = w2; break; }
                    if (held_by != nullptr)
                    {
                        // A near-parallel twin holds the host's support only to the extent the host's
                        // absorbed observations agree with the twin's line: 0.5 * r' * I * r nats.
                        const Eigen::Vector2f r(wrap_pi(w->phi - held_by->phi), w->d - held_by->d);
                        const float ev = 0.5f * r.dot(w->information * r);
                        if (std::isfinite(ev)) surrender += ev;
                        continue;
                    }
                    for (const float b : w->exist_bins) surrender += std::max(0.f, b - params.birth_nats);
                }
            cost += surrender;
            if (params.debug_splice)
                rc::status::cprintf("[splice]   jump dorder=%+d dnats=%.1f cost=%.1f (code %.1f + surrender %.1f) -> %s\n",
                            dorder, dnats, cost, cost - surrender, surrender,
                            dnats > cost ? "ACCEPT" : "refuse");
            referee("splice", dnats > cost, dnats, cost, cost, poly_cur.verts, trial.verts);
            if (dnats <= cost)
            {
                walls.resize(walls.size() - best_v.new_walls.size());
                return -1;
            }
        }
        order = best_v.ord;
        for (int wi = static_cast<int>(walls.size()) - 1; wi >= 0; --wi)
            if (std::find(order.begin(), order.end(), walls[static_cast<size_t>(wi)].id) == order.end())
                walls.erase(walls.begin() + wi);
        heal_order();
        reclassify_all();
        seed_extents_from_polygon();
        BirthInfo bi;
        bi.id = best_v.new_walls.back().id;
        for (const auto& w : best_v.new_walls) if (std::abs(wrap_pi(w.phi - c.phi)) < 1e-4f) bi.id = w.id;
        bi.phi = c.phi; bi.d = c.d; bi.npts = c.npts; bi.frames = c.frames;
        bi.nearest_wall = best_v.host;
        fr.births_info.push_back(bi);
        fr.births++;
        return index_of(bi.id);
    }
} // namespace rc::wallmap
