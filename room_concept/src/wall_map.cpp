// WallMap core: observation loop, landmark lookup, existence updates, merging, spur-wraps, and down-jumps.
#include "wall_map.h"
#include "wall_map_internal.h"
#include "corner_visibility.h"
#include "../../common/status_stream/status_sink.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <ranges>
#include <set>

namespace rc::wallmap
{
    using namespace detail;

    namespace
    {
        /// The carried (phi, d) covariance a consumer should use: the accumulated information
        /// inverted, then SATURATED by the common mode repetition cannot remove (see
        /// Params::carry_sat_sigma_*). Every reader of a wall's carried uncertainty goes through
        /// this — the association gate, the candidate "same line" test, merge_indistinguishable and
        /// the corner sigma — or they disagree about how well the same wall is known.
        std::optional<Eigen::Matrix2f> carried_cov(const Eigen::Matrix2f& info,
                                                   const rc::wallmap::Params& P)
        {
            auto c = cov_of(info);
            if (not c) return c;
            (*c)(0, 0) += P.carry_sat_sigma_phi * P.carry_sat_sigma_phi;
            (*c)(1, 1) += P.carry_sat_sigma_d * P.carry_sat_sigma_d;
            return c;
        }

        float chi2_of(const Eigen::Vector2f& r, const Eigen::Matrix2f& S)
        {
            const float det = S.determinant();
            if (not (det > 0.f)) return std::numeric_limits<float>::infinity();
            const float v = r.dot(S.inverse() * r);
            return std::isfinite(v) ? v : std::numeric_limits<float>::infinity();
        }

        /// Information-weighted fusion of two (φ, d) estimates. φ_b is first brought onto φ_a's branch.
        void fuse(float& phi, float& d, Eigen::Matrix2f& info,
                  float phi_b, float d_b, const Eigen::Matrix2f& info_b)
        {
            const float phib = phi + wrap_pi(phi_b - phi);
            const Eigen::Matrix2f L = info + info_b;
            const Eigen::Vector2f xa(phi, d), xb(phib, d_b);
            const float det = L.determinant();
            if (det > 0.f)
            {
                const Eigen::Vector2f x = L.inverse() * (info * xa + info_b * xb);
                if (x.allFinite()) { phi = wrap_pi(x(0)); d = x(1); }
            }
            else if (info_b.trace() > info.trace()) { phi = wrap_pi(phib); d = d_b; }
            info = L;
        }

        /// The systematic (model-error) covariance every innovation carries — see Params::map_sigma_d.
        Eigen::Matrix2f sys_cov(const Params& p)
        {
            return Eigen::Vector2f(p.map_sigma_phi_rad * p.map_sigma_phi_rad,
                                   p.map_sigma_d * p.map_sigma_d).asDiagonal();
        }
    } // namespace

    const WallLandmark* WallMap::find(std::uint64_t id) const
    {
        for (const auto& w : walls) if (w.id == id) return &w;
        return nullptr;
    }

    WallLandmark* WallMap::find(std::uint64_t id)
    {
        for (auto& w : walls) if (w.id == id) return &w;
        return nullptr;
    }

    int WallMap::index_of(std::uint64_t id) const
    {
        for (size_t i = 0; i < walls.size(); ++i) if (walls[i].id == id) return static_cast<int>(i);
        return -1;
    }

    void WallMap::to_map(float phi_r, float d_r, const Eigen::Vector3f& pose,
                         float& phi_m, float& d_m, Eigen::Matrix<float, 2, 3>& H)
    {
        phi_m = wrap_pi(phi_r + pose.z());
        const Eigen::Vector2f n = linefit::normal_of(phi_m);
        const Eigen::Vector2f tv = linefit::tangent_of(phi_m);
        const Eigen::Vector2f t = pose.head<2>();
        d_m = d_r + n.dot(t);
        H << 0.f, 0.f, 1.f,
             n.x(), n.y(), tv.dot(t);
    }

    /// THE LINE-EVIDENCE RULE (Params doc, "ONE CURRENCY FOR LINE CLAIMS"): one frame's support
    /// and refutation of one extent bin → one increment in [−1, 1] nats. Shared by wall bins and
    /// candidate bins so their nats mean the same thing and one toll can price them all.
    static float frame_evidence_delta(float sup, float ref, float p_det)
    {
        const float denom = sup + p_det * ref;
        if (denom <= 0.f) return 0.f;
        return std::clamp((sup - p_det * ref) / std::max(denom, 1.f), -1.f, 1.f);
    }

    WallLandmark WallMap::make_wall(float phi, float d, const Eigen::Matrix2f& info, float exist_seed,
                                    std::int64_t ts)
    {
        WallLandmark w;
        w.id = next_id_++;
        w.phi = wrap_pi(phi);
        w.d = d;
        w.information = info;
        w.prior_mu = Eigen::Vector2f(w.phi, d);
        w.exist_lodds = exist_seed;
        w.last_seen_ms = ts;
        w.born_ms = ts;
        return w;
    }

    void WallMap::initialize_rect(const std::vector<Eigen::Vector2f>& rect_ccw)
    {
        walls.clear(); candidates.clear(); order.clear(); corner_residue.clear();
        if (rect_ccw.size() < 3) return;
        const Eigen::Matrix2f prior_info =
            Eigen::Vector2f(1.f / (params.rect_prior_sigma_phi_rad * params.rect_prior_sigma_phi_rad),
                            1.f / (params.rect_prior_sigma_d * params.rect_prior_sigma_d)).asDiagonal();
        const int N = static_cast<int>(rect_ccw.size());
        for (int i = 0; i < N; ++i)
        {
            const Eigen::Vector2f a = rect_ccw[static_cast<size_t>(i)];
            const Eigen::Vector2f b = rect_ccw[static_cast<size_t>((i + 1) % N)];
            const Eigen::Vector2f e = (b - a).normalized();
            const Eigen::Vector2f n(-e.y(), e.x());     // left of the CCW edge = inside
            WallLandmark w = make_wall(std::atan2(n.y(), n.x()), n.dot(a), prior_info, params.birth_nats, 0);
            const Eigen::Vector2f tv = w.tangent();
            w.s_min = std::min(tv.dot(a), tv.dot(b));
            w.s_max = std::max(tv.dot(a), tv.dot(b));
            w.has_extent = true;
            walls.push_back(w);
            order.push_back(w.id);
        }
        theta0 = walls.front().phi;
        theta0_born = true;
        theta0_information = 1.f / (params.rect_prior_sigma_phi_rad * params.rect_prior_sigma_phi_rad);
        theta0_gauge = theta0;          // the convention the map frame is held to from here on
        theta0_gauge_set = true;
        reclassify_all();
    }

    // ─────────────────────────────────────────────────────────────────────────────────────────────
    //  Existence (the step-back operator), per extent bin.
    // ─────────────────────────────────────────────────────────────────────────────────────────────
    void WallMap::update_existence(const std::vector<Eigen::Vector2f>& pts_robot, const Eigen::Vector3f& pose,
                                   FrameResult& fr)
    {
        if (walls.empty() or pts_robot.empty()) return;
        const Eigen::Matrix2f Rm = rot2(pose.z());
        const Eigen::Matrix2f Rt = Rm.transpose();
        const Eigen::Vector2f t = pose.head<2>();
        const Eigen::Vector2f origin = Eigen::Vector2f::Zero();
        const float bw = std::max(0.05f, params.exist_bin_m);
        const float lo_clamp = -1.5f * params.birth_nats, hi_clamp = 2.f * params.birth_nats;

        // Exempt spur tip caps (between anti-parallel thin-wall twins): beams passing the opening
        // beside a narrow cap refute it while its faces hold the evidence; it dies via heal_order
        // when its twin faces go.
        std::set<std::uint64_t> cap_ids;
        {
            const int N = static_cast<int>(order.size());
            for (int i = 0; i < N; ++i)
            {
                const auto* wa = find(order[static_cast<size_t>((i + N - 1) % N)]);
                const auto* wb = find(order[static_cast<size_t>((i + 1) % N)]);
                if (wa != nullptr and wb != nullptr
                    and std::abs(wrap_pi(wrap_pi(wa->phi - wb->phi) - kPi)) < 0.35f
                    and std::abs(wa->d + wb->d) < 0.5f)
                    cap_ids.insert(order[static_cast<size_t>(i)]);
            }
        }

        for (auto& w : walls)
        {
            if (not w.has_extent or w.s_max - w.s_min < bw) continue;
            if (cap_ids.count(w.id) > 0) continue;
            const float seed = std::clamp(w.exist_lodds, 0.f, params.birth_nats);
            if (w.exist_bins.empty())
            {
                w.bins_s0 = w.s_min;
                w.exist_bins.assign(static_cast<size_t>(std::max(1.f, std::ceil((w.s_max - w.s_min) / bw))), seed);
            }
            while (w.bins_s0 > w.s_min)
            { w.exist_bins.insert(w.exist_bins.begin(), seed); w.bins_s0 -= bw; }
            while (w.bins_s0 + bw * static_cast<float>(w.exist_bins.size()) < w.s_max - 0.5f * bw)
                w.exist_bins.push_back(seed);
            const int nb = static_cast<int>(w.exist_bins.size());

            const Eigen::Vector2f n = w.normal(), tv = w.tangent();
            const Eigen::Vector2f a_r = Rt * ((n * w.d + tv * w.s_min) - t);
            const Eigen::Vector2f b_r = Rt * ((n * w.d + tv * w.s_max) - t);
            const Eigen::Vector2f n_r = Rt * n;

            std::vector<float> sup(static_cast<size_t>(nb), 0.f), ref(static_cast<size_t>(nb), 0.f);
            for (const auto& p : pts_robot)
            {
                const float r = p.norm();
                if (r < 1e-3f) continue;
                const Eigen::Vector2f dir = p / r;
                const auto hit = corner_visibility::ray_segment_t(origin, dir, a_r, b_r);
                if (not hit) continue;
                const float s_hit = tv.dot(Rm * (dir * *hit) + t);
                const int bin = std::clamp(static_cast<int>(std::floor((s_hit - w.bins_s0) / bw)), 0, nb - 1);
                const float inc = std::abs(n_r.dot(dir));
                const float dr  = r - *hit;
                if (std::abs(dr) <= params.huber_delta)      sup[static_cast<size_t>(bin)] += inc;
                else if (dr > params.huber_delta)            ref[static_cast<size_t>(bin)] += inc;
            }
            for (int bin = 0; bin < nb; ++bin)
            {
                const float delta = frame_evidence_delta(sup[static_cast<size_t>(bin)], ref[static_cast<size_t>(bin)], params.exist_refute_pdet);
                if (delta == 0.f) continue;
                w.exist_bins[static_cast<size_t>(bin)] = std::clamp(w.exist_bins[static_cast<size_t>(bin)] + delta, lo_clamp, hi_clamp);
            }
            int first = 0, last = nb - 1;
            while (first < nb and w.exist_bins[static_cast<size_t>(first)] < -params.birth_nats) ++first;
            while (last >= first and w.exist_bins[static_cast<size_t>(last)] < -params.birth_nats) --last;
            const float testable = (first > last) ? 0.f
                : std::min(w.s_max, w.bins_s0 + bw * static_cast<float>(last + 1))
                  - std::max(w.s_min, w.bins_s0 + bw * static_cast<float>(first));
            // Kill when no surviving bins remain, or when testable span < 2*bw (unless
            // span_kill_respects_support is enabled and a surviving bin holds positive evidence).
            float best_surviving = -1e9f;
            if (first <= last)
                for (int b = first; b <= last; ++b)
                    best_surviving = std::max(best_surviving, w.exist_bins[static_cast<size_t>(b)]);
            const bool span_gone = (first > last) or
                (testable < 2.f * bw and (not params.span_kill_respects_support or best_surviving <= 0.f));
            if (span_gone)
            {
                if (params.debug_splice)
                {
                    rc::status::cprintf("[exist-kill] wall %llu span=%.2f m (s %.2f..%.2f) bins=%d testable=%.3f < %.3f | bins:",
                                (unsigned long long)w.id, w.s_max - w.s_min, w.s_min, w.s_max, nb, testable, 2.f * bw);
                    for (int b = 0; b < nb; ++b) rc::status::cprintf(" %.1f", w.exist_bins[static_cast<size_t>(b)]);
                    float S = 0.f, R = 0.f;
                    for (int b = 0; b < nb; ++b) { S += sup[static_cast<size_t>(b)]; R += ref[static_cast<size_t>(b)]; }
                    rc::status::cprintf(" | this frame sup=%.1f ref=%.1f\n", S, R);
                }
                w.exist_lodds = lo_clamp; continue;
            }
            if (first > 0 or last < nb - 1)
            {
                w.exist_bins.assign(w.exist_bins.begin() + first, w.exist_bins.begin() + last + 1);
                w.bins_s0 += bw * static_cast<float>(first);
                w.s_min = std::max(w.s_min, w.bins_s0);
                w.s_max = std::min(w.s_max, w.bins_s0 + bw * static_cast<float>(w.exist_bins.size()));
            }
            w.exist_lodds = *std::max_element(w.exist_bins.begin(), w.exist_bins.end());
        }

        // Collect dead wall ids before splicing: splice_out() runs heal_order(), which may erase
        // other unreferenced walls from `walls`. Spliced in descending order (last-born first);
        // note that heal_order() is order-dependent across simultaneous deaths.
        std::vector<std::uint64_t> dead;
        for (const auto& w : walls)
        {
            if (w.exist_lodds > lo_clamp + 1e-3f) continue;
            if (params.debug_splice)
                rc::status::cprintf("[death-exist] wall %llu phi=%.3f d=%.3f lodds=%.1f frames=%d pts=%d bins=%zu\n",
                            (unsigned long long)w.id, w.phi, w.d, w.exist_lodds,
                            w.frames_seen, w.points_seen, w.exist_bins.size());
            fr.deaths_info.push_back({w.id, w.exist_lodds, w.frames_seen, w.points_seen});
            fr.deaths++;
            dead.push_back(w.id);
        }
        // Respect the 4-edge floor (death_floor, matching try_down_jumps): a wall held here keeps
        // its refuted log-odds so it is removed if the cycle later grows past four edges.
        for (auto it = dead.rbegin(); it != dead.rend(); ++it)
        {
            const bool in_cycle = std::find(order.begin(), order.end(), *it) != order.end();
            if (params.death_floor and in_cycle and order.size() <= 4)
            {
                if (params.debug_splice)
                    rc::status::cprintf("[death-exist] wall %llu HELD: the cycle is already at %zu edges\n",
                                (unsigned long long)*it, order.size());
                continue;
            }
            splice_out(*it);
        }
    }

    int WallMap::try_spur_wraps(FrameResult& fr, std::int64_t ts)
    {
        if (order.size() < 3 or not params.enable_stub_jumps or not fgrid.ready()) return -1;
        const Polygon poly = build_polygon();
        if (not poly.closed) return -1;
        if (comp_cache_ts_ != ts) { comp_cache_ = free_component(last_pose_xy_); comp_cache_ts_ = ts; }
        if (comp_cache_.empty()) return -1;
        const int NE = static_cast<int>(poly.verts.size());
        if (NE != static_cast<int>(order.size())) return -1;
        for (int e = 0; e < NE; ++e)
        {
            if (poly.wall_of_edge[static_cast<size_t>(e)] != order[static_cast<size_t>(e)]) continue;
            const WallLandmark* Wp = find(order[static_cast<size_t>(e)]);
            if (Wp == nullptr or not Wp->has_extent or Wp->exist_bins.empty()) continue;
            // A VALUE copy: every (side, resume, tsign) trial below push_backs two walls (may
            // reallocate `walls`) and resizes back, and the next trial reads the host again — a
            // pointer into `walls` would be read after free. The host is never mutated here, and
            // the copy (a few hundred bins at most) is far cheaper than one trial polygon.
            const WallLandmark W = *Wp;
            const Eigen::Vector2f tW = W.tangent(), nW = W.normal();
            const float sa = tW.dot(poly.verts[static_cast<size_t>(e)]);
            const float sb = tW.dot(poly.verts[static_cast<size_t>((e + 1) % NE)]);
            const float e_lo = std::min(sa, sb), e_hi = std::max(sa, sb);
            for (int side : {+1, -1})
            {
                const float corner_s = (side > 0) ? e_hi : e_lo;
                const float reach    = (side > 0) ? W.s_max - corner_s : corner_s - W.s_min;
                if (reach < 2.f * params.exist_bin_m) continue;
                // Contiguous SOLID bins from the corner outward place the tip from evidence — the
                // existence layer already knows where the matter on this line ENDS.
                float tip_s = corner_s;
                float bin_nats = 0.f;   // the overshoot's accumulated existence evidence — the wrap's purse
                int bi = static_cast<int>((corner_s - W.bins_s0) / params.exist_bin_m) + side;
                // SOLID = observed support strictly above birth_nats (untested bins hold birth_nats
                // and end the run). The purse keeps each tested bin's full value, matching the
                // currency of the 30-nat toll.
                while (bi >= 0 and bi < static_cast<int>(W.exist_bins.size())
                       and W.exist_bins[static_cast<size_t>(bi)] > params.birth_nats)
                {
                    tip_s = W.bins_s0 + (static_cast<float>(bi) + (side > 0 ? 1.f : 0.f)) * params.exist_bin_m;
                    bin_nats += W.exist_bins[static_cast<size_t>(bi)] - params.birth_nats;
                    bi += side;
                }
                const float overshoot = (side > 0) ? tip_s - corner_s : corner_s - tip_s;
                if (overshoot < 2.f * params.exist_bin_m) continue;
                // The room must provably WRAP: connected free space observed behind the overshoot
                // stretch (beyond thin-wall thickness). Same measurement as the stub discriminator.
                const float s0 = std::min(corner_s, tip_s), s1 = std::max(corner_s, tip_s);
                int net = 0, ntot = 0;
                {
                    const float ds = std::max(fgrid.cell, (s1 - s0) / 24.f);
                    const float t_from = params.stub_thickness + fgrid.cell;
                    const float t_to   = params.stub_thickness + 0.5f;
                    for (float s = s0 + 0.5f * ds; s < s1; s += ds)
                        for (float t = t_from + 0.5f * fgrid.cell; t < t_to; t += fgrid.cell)
                        {
                            const Eigen::Vector2f p = nW * (W.d - t) + tW * s;
                            const int gi = static_cast<int>((p.x() - fgrid.x0) / fgrid.cell);
                            const int gj = static_cast<int>((p.y() - fgrid.y0) / fgrid.cell);
                            if (not fgrid.in(gi, gj)) continue;
                            ++ntot;
                            if (fgrid.is_occupied(gi, gj)) --net;
                            else if (fgrid.is_free(gi, gj)
                                     and comp_cache_[static_cast<size_t>(fgrid.idx(gi, gj))] != 0) ++net;
                        }
                }
                if (ntot == 0 or static_cast<float>(net) / static_cast<float>(ntot) <= params.stub_free_behind_min)
                    continue;
                // Skip fabricating a mirror if an anti-parallel mapped wall already overlaps this overshoot;
                // global re-derivation handles rearranging an existing far face.
                {
                    bool twin_exists = false;
                    for (const auto& w2 : walls)
                        if (std::abs(wrap_pi(wrap_pi(w2.phi - W.phi) - kPi)) < 0.35f
                            and std::abs(w2.d + W.d) < 0.35f and w2.has_extent
                            and -w2.s_max < s1 and -w2.s_min > s0)   // overlap in W's tangent coords
                            { twin_exists = true; break; }
                    if (twin_exists) continue;
                }
                if (params.debug_splice)
                    rc::status::cprintf("[spur] wall %llu edge %d side %+d corner_s=%.2f tip_s=%.2f wrap=%.2f\n",
                                (unsigned long long)W.id, e, side, corner_s, tip_s,
                                static_cast<float>(net) / static_cast<float>(ntot));
                // Trial: mirror M (extent = the overshoot, mirrored) and tip cap T (both signs).
                const Eigen::Matrix2f prior_info =
                    Eigen::Vector2f(1.f / (params.rect_prior_sigma_phi_rad * params.rect_prior_sigma_phi_rad),
                                    1.f / (params.rect_prior_sigma_d * params.rect_prior_sigma_d)).asDiagonal();
                const std::uint64_t w_id = W.id;
                // Try resuming the neighbouring boundary after the mirror first so the spur is a narrow
                // notch rather than amputating the room beyond it.
                for (const bool resume : {true, false})
                for (int tsign : {+1, -1})
                {
                    const size_t walls_before = walls.size();
                    WallLandmark M = make_wall(wrap_pi(W.phi + kPi), params.stub_thickness - W.d,
                                               prior_info, 0.5f * params.birth_nats, ts);
                    M.s_min = -s1; M.s_max = -s0; M.has_extent = true;   // t_M = −t_W
                    const float phi_t = wrap_pi(W.phi + static_cast<float>(tsign) * kPi * 0.5f);
                    const Eigen::Vector2f p_tip = nW * W.d + tW * tip_s;
                    WallLandmark T = make_wall(phi_t, linefit::normal_of(phi_t).dot(p_tip),
                                               prior_info, 0.5f * params.birth_nats, ts);
                    // T carries a BOUNDED extent from the start — the cap is exactly the thin-wall
                    // thickness — so the corner-evidence gate applies to its corners at trial time
                    // (an extent-less T was skipped, and a near-parallel adjacency once threw its
                    // corner 8 m out of the room).
                    {
                        const float sT = linefit::tangent_of(phi_t).dot(p_tip);
                        T.s_min = sT - params.stub_thickness - 0.10f;
                        T.s_max = sT + params.stub_thickness + 0.10f;
                        T.has_extent = true;
                    }
                    std::vector<std::uint64_t> o;
                    const bool at_end_vertex = std::abs(sb - corner_s) < 1e-4f;
                    for (int j = 0; j < NE; ++j)
                    {
                        if (j == e and not at_end_vertex)
                        {
                            if (resume) o.push_back(order[static_cast<size_t>((j + 1) % NE)]);
                            o.push_back(M.id); o.push_back(T.id);
                        }
                        o.push_back(order[static_cast<size_t>(j)]);
                        if (j == e and at_end_vertex)
                        {
                            o.push_back(T.id); o.push_back(M.id);
                            if (resume) o.push_back(order[static_cast<size_t>((j + NE - 1) % NE)]);
                        }
                    }
                    walls.push_back(T); walls.push_back(M);
                    const Polygon p2 = build_from(o);
                    bool ok = p2.closed;
                    const char* why = ok ? "valid" : "not-closed";
                    for (size_t e2 = 0; e2 < p2.verts.size() and ok; ++e2)
                    {
                        const Eigen::Vector2f dirv = p2.verts[(e2 + 1) % p2.verts.size()] - p2.verts[e2];
                        if (dirv.norm() < 0.05f) { ok = false; break; }
                        const auto* We2 = find(p2.wall_of_edge[e2]);
                        if (We2 == nullptr) { ok = false; break; }
                        const Eigen::Vector2f left(-dirv.y(), dirv.x());
                        if (left.dot(We2->normal()) <= 0.f)
                        {
                            if (params.debug_splice)
                                rc::status::cprintf("[spur]     interior-fail edge %zu wall %llu dir(%.2f,%.2f) n(%.2f,%.2f)\n",
                                            e2, (unsigned long long)p2.wall_of_edge[e2],
                                            dirv.x(), dirv.y(), We2->normal().x(), We2->normal().y());
                            ok = false; break;
                        }
                    }
                    if (not ok and why[0] == 'v') why = "interior";
                    for (size_t e2 = 0; e2 < p2.verts.size() and ok; ++e2)
                    {
                        const auto* W2 = find(p2.wall_of_edge[e2]);
                        if (W2 == nullptr) { ok = false; break; }
                        if (not W2->has_extent) continue;
                        const Eigen::Vector2f tv2 = W2->tangent();
                        for (const Eigen::Vector2f& vv : {p2.verts[e2], p2.verts[(e2 + 1) % p2.verts.size()]})
                        {
                            const float sc = tv2.dot(vv);
                            if (sc < W2->s_min - 1.0f or sc > W2->s_max + 1.0f) { ok = false; break; }
                        }
                    }
                    if (not ok and why[0] == 'v') why = "corner";
                    if (not ok)
                    {
                        if (params.debug_splice)
                            rc::status::cprintf("[spur]   tsign %+d REFUSED: %s (%s)\n", tsign, why, p2.status.c_str());
                        walls.resize(walls_before);
                        continue;
                    }
                    // Price the wrap in overshoot existence-bin nats plus grid area delta against wrap_code_edges.
                    {
                        const float e_grid = jump_delta_nats(poly, p2, 0);
                        const float dnats = bin_nats + e_grid;
                        const float cost = static_cast<float>(params.wrap_code_edges) * edge_code_nats(true);
                        if (params.debug_splice)
                            rc::status::cprintf("[spur]   jump dnats=%.1f (bins %.1f + grid %.1f) cost=%.1f -> %s\n",
                                        dnats, bin_nats, e_grid, cost, dnats > cost ? "ACCEPT" : "refuse");
                        referee("wrap", dnats > cost, dnats, cost, cost, poly.verts, p2.verts);
                        if (dnats <= cost)
                        {
                            walls.resize(walls_before);
                            continue;
                        }
                    }
                    order = std::move(o);
                    heal_order();
                    reclassify_all();
                    seed_extents_from_polygon();
                    BirthInfo biM;
                    biM.id = M.id; biM.phi = M.phi; biM.d = M.d;
                    biM.nearest_wall = w_id;
                    fr.births_info.push_back(biM);
                    fr.births++;
                    if (params.debug_splice)
                        rc::status::cprintf("[spur]   WRAPPED wall %llu: tip T=%llu mirror M=%llu (tsign %+d)\n",
                                    (unsigned long long)w_id, (unsigned long long)T.id,
                                    (unsigned long long)M.id, tsign);
                    return index_of(M.id);
                }
            }
        }
        return -1;
    }

    bool WallMap::mirror_backed(const WallLandmark& w) const
    {
        bool twin = false;
        for (const auto& w2 : walls)
            // Signed thin separation: a genuine mirror's twin lies behind it (w2.d + w.d = +thickness > 0);
            // a negative sum puts the twin on the outward side (phantom in front of a boundary wall).
            if (w2.points_seen > 0
                and std::abs(wrap_pi(wrap_pi(w2.phi - w.phi) - kPi)) < 0.35f
                and (w2.d + w.d) > 0.f and (w2.d + w.d) < 0.35f) { twin = true; break; }
        if (not twin or not w.has_extent or comp_cache_.empty() or not fgrid.ready()) return false;
        int nfree3 = 0, ntot3 = 0;
        const Eigen::Vector2f nw3 = w.normal(), tw3 = w.tangent();
        const float ds3 = std::max(fgrid.cell, (w.s_max - w.s_min) / 12.f);
        for (float s3 = w.s_min + 0.5f * ds3; s3 < w.s_max; s3 += ds3)
            for (float t3 = fgrid.cell; t3 <= 0.3f + 1e-3f; t3 += fgrid.cell)
            {
                const Eigen::Vector2f p3 = nw3 * (w.d + t3) + tw3 * s3;
                const int gi3 = static_cast<int>((p3.x() - fgrid.x0) / fgrid.cell);
                const int gj3 = static_cast<int>((p3.y() - fgrid.y0) / fgrid.cell);
                if (not fgrid.in(gi3, gj3)) continue;
                ++ntot3;
                if (fgrid.is_free(gi3, gj3)
                    and comp_cache_[static_cast<size_t>(fgrid.idx(gi3, gj3))] != 0) ++nfree3;
            }
        return ntot3 > 0 and 2 * nfree3 > ntot3;
    }

    int WallMap::try_down_jumps(FrameResult& fr, std::int64_t ts)
    {
        if (order.size() <= 4 or not fgrid.ready()) return -1;   // never below the rectangle
        const Polygon cur = build_polygon();
        if (not cur.closed) return -1;
        if (comp_cache_ts_ != ts) { comp_cache_ = free_component(last_pose_xy_); comp_cache_ts_ = ts; }
        const int N = static_cast<int>(order.size());
        // Only entries that can be surrendered cheaply are proposed: a zero-evidence wall, or a
        // DUPLICATE ride of a wall that stays in the cycle elsewhere.
        const auto qualifies = [&](int i) -> bool
        {
            const auto* w = find(order[static_cast<size_t>(i)]);
            if (w == nullptr) return false;
            if (w->points_seen > 0
                and std::count(order.begin(), order.end(), order[static_cast<size_t>(i)]) <= 1)
                return false;
            // Exempt wrap members (tip cap between anti-parallel thin twins, or mirror_backed wall):
            // they carry zero points by nature while their twin faces hold the evidence.
            const auto* wa = find(order[static_cast<size_t>((i + N - 1) % N)]);
            const auto* wb = find(order[static_cast<size_t>((i + 1) % N)]);
            if (w->points_seen == 0                       // a real cap has no points BY NATURE —
                and wa != nullptr and wb != nullptr       // a heavy wall between twins is no cap
                and std::abs(wrap_pi(wrap_pi(wa->phi - wb->phi) - kPi)) < 0.35f
                and std::abs(wa->d + wb->d) < 0.5f) return false;
            if (w->points_seen == 0 and mirror_backed(*w)) return false;
            return true;
        };
        std::vector<std::vector<int>> props;
        for (int i = 0; i < N; ++i)
            if (qualifies(i))
            {
                props.push_back({i});
                for (int j = i + 1; j < N; ++j)
                    if (qualifies(j)) props.push_back({i, j});
            }
        float best_margin = 0.f;
        float best_refund = 0.f;
        std::vector<Eigen::Vector2f> best_t;
        std::vector<std::uint64_t> best_o;
        int best_removed = 0;
        for (const auto& pr : props)
        {
            std::vector<std::uint64_t> o;
            for (int i = 0; i < N; ++i)
                if (std::find(pr.begin(), pr.end(), i) == pr.end())
                    o.push_back(order[static_cast<size_t>(i)]);
            // Collapse immediate duplicates the removal created.
            for (size_t k = o.size(); k-- > 1;)
                if (o[k] == o[k - 1]) o.erase(o.begin() + static_cast<long>(k));
            while (o.size() > 1 and o.front() == o.back()) o.pop_back();
            if (o.size() < 4) continue;
            const Polygon t = build_from(o);
            if (not t.closed) continue;
            bool ok = true;
            for (size_t e2 = 0; e2 < t.verts.size() and ok; ++e2)
            {
                const Eigen::Vector2f dirv = t.verts[(e2 + 1) % t.verts.size()] - t.verts[e2];
                if (dirv.norm() < 0.05f) { ok = false; break; }
                const auto* We2 = find(t.wall_of_edge[e2]);
                if (We2 == nullptr) { ok = false; break; }
                const Eigen::Vector2f left(-dirv.y(), dirv.x());
                if (left.dot(We2->normal()) <= 0.f) { ok = false; break; }
            }
            if (not ok) continue;
            // Evidence surrendered: the grid delta of the new claims, minus the existence-bin nats
            // of walls that leave the cycle entirely (bins are beam-endpoint evidence FOR them).
            float dnats = jump_delta_nats(cur, t, 0);
            for (const auto& w : walls)
                if (std::find(order.begin(), order.end(), w.id) != order.end()
                    and std::find(o.begin(), o.end(), w.id) == o.end())
                    for (const float b : w.exist_bins) dnats -= std::max(0.f, b - params.birth_nats);
            const int dorder = N - static_cast<int>(o.size());
            const float refund = params.order_keep_fraction * static_cast<float>(dorder) * edge_code_nats(true);
            const float margin = dnats + refund;
            if (margin > best_margin + 1e-3f)
            { best_margin = margin; best_o = o; best_removed = dorder; best_refund = refund; best_t = t.verts; }
        }
        if (best_o.empty()) return -1;
        referee("down", true, best_margin - best_refund, -best_refund, -best_refund, cur.verts, best_t);
        if (params.debug_splice)
            rc::status::cprintf("[down] removing %d order entries, margin=%.1f nats\n", best_removed, best_margin);
        order = std::move(best_o);
        for (int wi = static_cast<int>(walls.size()) - 1; wi >= 0; --wi)
            if (std::find(order.begin(), order.end(), walls[static_cast<size_t>(wi)].id) == order.end()
                and walls[static_cast<size_t>(wi)].points_seen == 0)
                walls.erase(walls.begin() + wi);
        heal_order();
        reclassify_all();
        seed_extents_from_polygon();
        fr.deaths++;
        return best_removed;
    }

    void WallMap::seed_extents_from_polygon()
    {
        const Polygon poly = build_polygon();
        if (not poly.closed) return;
        const int n = static_cast<int>(poly.verts.size());
        for (int i = 0; i < n; ++i)
        {
            auto* w = find(poly.wall_of_edge[static_cast<size_t>(i)]);
            if (w == nullptr or w->has_extent) continue;
            const Eigen::Vector2f tv = w->tangent();
            const float s0 = tv.dot(poly.verts[static_cast<size_t>(i)]);
            const float s1 = tv.dot(poly.verts[static_cast<size_t>((i + 1) % n)]);
            w->s_min = std::min(s0, s1);
            w->s_max = std::max(s0, s1);
            w->has_extent = true;
        }
    }

    // ─────────────────────────────────────────────────────────────────────────────────────────────
    //  The per-frame pipeline.
    // ─────────────────────────────────────────────────────────────────────────────────────────────
    FrameResult WallMap::observe(const wallseg::Result& seg, const std::vector<Eigen::Vector2f>& pts_robot,
                                 const Eigen::VectorXf& weights, const Eigen::Vector3f& pose,
                                 const Eigen::Matrix3f& pose_cov, std::int64_t timestamp_ms)
    {
        FrameResult fr;
        {
            // Free-space evidence first: beams traverse free space and end on matter.
            last_pose_xy_ = pose.head<2>();
            if (not fgrid.ready()) fgrid.init(pose.head<2>(), params.sensor_range);
            const Eigen::Matrix2f Rm = rot2(pose.z());
            std::vector<Eigen::Vector2f> pm;
            pm.reserve(pts_robot.size());
            for (const auto& pr : pts_robot)
                pm.push_back(Rm * pr + pose.head<2>());
            fgrid.mark(pose.head<2>(), pm, timestamp_ms);
            ++frames_observed_;
            if (params.forward_referee)
            {
                for (const auto& pr : pts_robot)
                {
                    const float r = pr.norm();
                    if (r < 1e-3f) continue;
                    const Beam b{pose.head<2>(), Rm * (pr / r), r};
                    if (beams.size() < params.beam_store_max) beams.push_back(b);
                    else { beams[beam_next_] = b; beam_next_ = (beam_next_ + 1) % beams.size(); }
                }
            }
        }
        // A trial adoption is measured in FRAMES of fresh evidence, so the window ticks here and
        // nowhere else — one tick per scan actually taken in, not per re-derivation attempted.
        if (trial_.open and --trial_.frames_left <= 0) resolve_trial();
        update_existence(pts_robot, pose, fr);

        const int S = static_cast<int>(seg.segments.size());
        const int W = static_cast<int>(walls.size());
        fr.seg_to_wall.assign(static_cast<size_t>(S), -1);
        fr.seg_pda.assign(static_cast<size_t>(S), 0.f);
        fr.seg_best_chi2.assign(static_cast<size_t>(S), std::numeric_limits<float>::infinity());
        fr.seg_best_dphi.assign(static_cast<size_t>(S), 0.f);
        fr.seg_best_dd.assign(static_cast<size_t>(S), 0.f);
        fr.seg_best_sig_phi.assign(static_cast<size_t>(S), 0.f);
        fr.seg_best_sig_d.assign(static_cast<size_t>(S), 0.f);
        fr.seg_to_candidate.assign(static_cast<size_t>(S), -1);
        fr.unexplained_points = static_cast<int>(seg.unexplained.size());
        const Eigen::Matrix2f R = rot2(pose.z());
        const Eigen::Vector2f t = pose.head<2>();
        // ── HOW FAST IS THE ROBOT TURNING, AND THEREFORE HOW WELL DO WE KNOW THE SCAN'S HEADING ──
        // omega from consecutive observe() calls; the resulting variance is added to the heading the
        // gate transports. Still robot ⇒ zero extra, so nothing changes for the case that already
        // worked; spinning robot ⇒ the gate opens by exactly what the timing mismatch can cost.
        Eigen::Matrix3f pose_cov_eff = pose_cov;
        if (last_obs_ts_ > 0 and timestamp_ms > last_obs_ts_)
        {
            const float dt = static_cast<float>(timestamp_ms - last_obs_ts_) * 1e-3f;
            if (dt > 1e-3f and dt < 1.0f)
            {
                const float omega = wrap_pi(pose.z() - last_obs_theta_) / dt;
                const float st = params.scan_timing_sigma_s;
                pose_cov_eff(2, 2) += omega * omega * st * st;
            }
        }
        last_obs_ts_ = timestamp_ms; last_obs_theta_ = pose.z();
        // Bounded pose covariance for the per-segment gate: combine pose_cov_eff with the flat prior
        // (Lam_prior) in covariance form S1 - S1*(S1+S2)^-1*S1 so singular pose covariances stay valid
        // while unobserved directions stay bounded by cmode_prior_*.
        Eigen::Matrix3f Lam_prior = Eigen::Matrix3f::Zero();
        {
            const float sx = params.cmode_prior_sigma_xy, sa = params.cmode_prior_sigma_phi;
            if (sx > 0.f and sa > 0.f) { Lam_prior(0, 0) = 1.f / (sx * sx); Lam_prior(1, 1) = 1.f / (sx * sx); Lam_prior(2, 2) = 1.f / (sa * sa); }
        }
        Eigen::Matrix3f P_prior = Lam_prior.inverse();
        if (pose_cov_eff.allFinite())
        {
            const Eigen::Matrix3f Sf = Lam_prior.inverse();
            const Eigen::Matrix3f sum = pose_cov_eff + Sf;
            const Eigen::Matrix3f Pc = pose_cov_eff - pose_cov_eff * sum.inverse() * pose_cov_eff;
            if (Pc.allFinite()) P_prior = Pc;
        }

        // ── Every segment in the map frame, with the covariance the association test needs ───────
        struct SegMap
        {
            float phi = 0.f, d = 0.f;
            Eigen::Matrix2f Sigma = Eigen::Matrix2f::Zero();      // local + pose (today's gate)
            Eigen::Matrix2f Sigma_loc = Eigen::Matrix2f::Zero();  // LOCAL only: fit + wall + sys_cov
            Eigen::Matrix<float, 2, 3> H = Eigen::Matrix<float, 2, 3>::Zero();  // d(phi,d)/d(x,y,theta)
            bool ok = false;
        };
        std::vector<SegMap> sm(static_cast<size_t>(S));
        for (int s = 0; s < S; ++s)
        {
            const auto& sg = seg.segments[static_cast<size_t>(s)];
            Eigen::Matrix<float, 2, 3> H;
            to_map(sg.phi, sg.d, pose, sm[s].phi, sm[s].d, H);
            const auto cov_r = cov_of(sg.info_phi_d);
            if (not cov_r) continue;
            Eigen::Matrix2f J = Eigen::Matrix2f::Identity();
            J(1, 0) = linefit::tangent_of(sm[s].phi).dot(t);
            sm[s].Sigma_loc = J * (*cov_r) * J.transpose();   // the segment fit alone; wall + sys_cov are added per wall
            sm[s].H = H;
            sm[s].Sigma = sm[s].Sigma_loc + H * P_prior * H.transpose();   // FIX-G: bounded pose term
            sm[s].ok = sm[s].Sigma.allFinite();
            // DIRECTION EVIDENCE (update_theta0): every segment votes on the room's reference
            // direction, whatever the Manhattan gate later does with it. This is the only place
            // θ0 hears from anything, and segments are the only thing here that is measured.
            if (sm[s].ok and sm[s].Sigma(0, 0) > 0.f)
            {
                const double w = 1.0 / (16.0 * static_cast<double>(sm[s].Sigma(0, 0)));
                if (std::isfinite(w) and w > 0.0)
                {
                    double u = 4.0 * static_cast<double>(sm[s].phi) + orient_off_;
                    u -= 2.0 * kPi * std::floor(u / (2.0 * kPi));
                    const int b = std::clamp(static_cast<int>(u * kOrientBins / (2.0 * kPi)),
                                             0, kOrientBins - 1);
                    orient_hist_[static_cast<size_t>(b)] += w;
                }
            }
        }

        // Corner explanation: suppress oblique segments straddling a modelled corner (one endpoint on
        // each meeting wall, oblique to both) from associating or spawning candidates, and accumulate
        // them in corner_residue so real chamfers persist for postprocessing.
        std::vector<char> corner_explained(static_cast<size_t>(S), 0);
        if (not order.empty())
        {
            const Polygon pcx = build_polygon();
            if (pcx.closed)
                for (int s = 0; s < S; ++s)
                {
                    if (not sm[s].ok) continue;
                    const auto& sgx = seg.segments[static_cast<size_t>(s)];
                    const Eigen::Vector2f e0 = R * sgx.p0 + t;
                    const Eigen::Vector2f e1 = R * sgx.p1 + t;
                    const float len = (e1 - e0).norm();
                    if (len < 1e-3f) continue;
                    const Eigen::Vector2f sd = (e1 - e0) / len;
                    const float band = 3.f * (params.map_sigma_d
                                              + std::sqrt(std::max(0.f, sm[s].Sigma(1, 1))));
                    const int NC = static_cast<int>(pcx.verts.size());
                    for (int c2 = 0; c2 < NC and corner_explained[static_cast<size_t>(s)] == 0; ++c2)
                    {
                        const Eigen::Vector2f& cv = pcx.verts[static_cast<size_t>(c2)];
                        const float sc = sd.dot(cv - e0);
                        if (sc < -0.2f or sc > len + 0.2f) continue;      // corner within the span
                        const auto* wA = find(pcx.wall_of_edge[static_cast<size_t>((c2 + NC - 1) % NC)]);
                        const auto* wB = find(pcx.wall_of_edge[static_cast<size_t>(c2)]);
                        if (wA == nullptr or wB == nullptr or wA->id == wB->id) continue;
                        // Oblique to BOTH walls: a mixture's direction lies strictly between theirs.
                        const float sgate = std::sin(params.manhattan_gate_rad + 2.f * theta0_sigma());
                        if (std::abs(sd.dot(wA->normal())) <= sgate
                            or std::abs(sd.dot(wB->normal())) <= sgate) continue;
                        const float dA0 = std::abs(wA->normal().dot(e0) - wA->d);
                        const float dB0 = std::abs(wB->normal().dot(e0) - wB->d);
                        const float dA1 = std::abs(wA->normal().dot(e1) - wA->d);
                        const float dB1 = std::abs(wB->normal().dot(e1) - wB->d);
                        // Neither wall alone explains it (else it associates normally)…
                        if ((dA0 < band and dA1 < band) or (dB0 < band and dB1 < band)) continue;
                        // …but the pair does, one end each.
                        if ((dA0 < band and dB1 < band) or (dB0 < band and dA1 < band))
                        {
                            corner_explained[static_cast<size_t>(s)] = 1;
                            if (params.debug_splice)
                                rc::status::cprintf("[corner-explained] seg %d npts=%d phi=%.3f at corner %d\n",
                                            s, sgx.npts, sm[s].phi, c2);
                            bool fused_cr = false;
                            for (auto& cr : corner_residue)
                                if (std::abs(wrap_pi(sm[s].phi - cr.phi)) < 0.2f
                                    and std::abs(sm[s].d - cr.d) < 0.3f)   // ledger bucketing, not inference
                                {
                                    const float w = static_cast<float>(cr.npts)
                                                    / static_cast<float>(cr.npts + sgx.npts);
                                    cr.phi = wrap_pi(cr.phi + (1.f - w) * wrap_pi(sm[s].phi - cr.phi));
                                    cr.d   = w * cr.d + (1.f - w) * sm[s].d;
                                    cr.npts += sgx.npts; cr.frames += 1; fused_cr = true; break;
                                }
                            if (not fused_cr and corner_residue.size() < 64)
                            {
                                Candidate cr; cr.phi = sm[s].phi; cr.d = sm[s].d;
                                cr.npts = sgx.npts; cr.frames = 1;
                                corner_residue.push_back(cr);
                            }
                        }
                    }
                }
        }

        // Common-mode marginalisation: estimate the shared SE(2) pose error delta from all OTHER
        // segments (leave-one-out) so a shared pose error does not fail every segment simultaneously
        // while keeping each segment unable to explain itself away.
        Eigen::Matrix3f Lam_all = Eigen::Matrix3f::Zero();
        Eigen::Vector3f eta_all = Eigen::Vector3f::Zero();
        std::vector<Eigen::Matrix3f> Lam_s(static_cast<size_t>(S), Eigen::Matrix3f::Zero());
        std::vector<Eigen::Vector3f> eta_s(static_cast<size_t>(S), Eigen::Vector3f::Zero());
        const bool cmode = params.common_mode_gate;
        if (cmode)
        {
            // Keep the consensus prior weak and flat (cmode_prior_*), NOT pose_cov: a tight pose
            // prior pins delta near 0 and collapses the leave-one-out test back to the diagonal gate.
            // Its sole role is keeping Lambda invertible along directions the scan cannot observe.
            Eigen::Matrix3f Lp = Eigen::Matrix3f::Zero();
            const float sx = params.cmode_prior_sigma_xy, sa = params.cmode_prior_sigma_phi;
            if (sx > 0.f and sa > 0.f)
            { Lp(0, 0) = 1.f / (sx * sx); Lp(1, 1) = 1.f / (sx * sx); Lp(2, 2) = 1.f / (sa * sa); }
            Lam_all = Lp;
            for (int s = 0; s < S; ++s)
            {
                if (not sm[s].ok or corner_explained[static_cast<size_t>(s)] == 1) continue;
                // Provisional pairing: the wall this segment is closest to under TODAY's test. Only
                // used to build the consensus; the verdict below is recomputed for every wall.
                int bw = -1; float bc = std::numeric_limits<float>::infinity();
                for (int w = 0; w < W; ++w)
                {
                    const auto& wl = walls[static_cast<size_t>(w)];
                    const auto cw = carried_cov(wl.information, params);
                    const Eigen::Matrix2f Sm = sys_cov(params) + (cw ? (sm[s].Sigma + *cw).eval() : sm[s].Sigma);
                    const Eigen::Vector2f r(wrap_pi(sm[s].phi - wl.phi), sm[s].d - wl.d);
                    const float c = chi2_of(r, Sm);
                    if (c < bc) { bc = c; bw = w; }
                }
                if (bw < 0 or not std::isfinite(bc)) continue;
                // A pairing only votes in proportion to how well it already fits: a segment that
                // matches nothing must not drag the consensus. Continuous, no cut-off.
                const float vote = 1.f / (1.f + bc);
                const auto& wl = walls[static_cast<size_t>(bw)];
                const auto cw = carried_cov(wl.information, params);
                const Eigen::Matrix2f Sloc = sys_cov(params)
                                           + (cw ? (sm[s].Sigma_loc + *cw).eval() : sm[s].Sigma_loc);
                const Eigen::Matrix2f Wl = Sloc.inverse();
                if (not Wl.allFinite()) continue;
                const Eigen::Vector2f r(wrap_pi(sm[s].phi - wl.phi), sm[s].d - wl.d);
                Lam_s[static_cast<size_t>(s)] = vote * sm[s].H.transpose() * Wl * sm[s].H;
                eta_s[static_cast<size_t>(s)] = vote * sm[s].H.transpose() * (Wl * r);
                Lam_all += Lam_s[static_cast<size_t>(s)];
                eta_all += eta_s[static_cast<size_t>(s)];
            }
        }

        // ── Association: Mahalanobis under the innovation covariance, MANY-TO-ONE, PDA ───────────
        std::vector<std::vector<float>> chi2(static_cast<size_t>(S), std::vector<float>(static_cast<size_t>(W), std::numeric_limits<float>::infinity()));
        for (int s = 0; s < S; ++s)
        {
            if (not sm[s].ok) continue;
            if (corner_explained[static_cast<size_t>(s)] == 1) continue;   // predicted, not evidence
            // The consensus WITHOUT this segment, and the covariance of that consensus.
            Eigen::Vector3f d_los = Eigen::Vector3f::Zero();
            Eigen::Matrix3f P_los = Eigen::Matrix3f::Zero();
            bool los_ok = false;
            if (cmode)
            {
                const Eigen::Matrix3f Lam = Lam_all - Lam_s[static_cast<size_t>(s)];
                const Eigen::Vector3f eta = eta_all - eta_s[static_cast<size_t>(s)];
                const Eigen::Matrix3f P = Lam.inverse();
                if (P.allFinite()) { P_los = P; d_los = P * eta; los_ok = d_los.allFinite(); }
            }
            for (int w = 0; w < W; ++w)
            {
                const auto& wl = walls[static_cast<size_t>(w)];
                const auto cov_w = carried_cov(wl.information, params);
                const Eigen::Vector2f r(wrap_pi(sm[s].phi - wl.phi), sm[s].d - wl.d);
                Eigen::Matrix2f Sm;
                Eigen::Vector2f e;
                if (cmode and los_ok)
                {
                    // Test the residual AFTER the shared pose error the other segments agree on.
                    const Eigen::Matrix2f Sloc = sys_cov(params)
                                               + (cov_w ? (sm[s].Sigma_loc + *cov_w).eval() : sm[s].Sigma_loc);
                    e  = r - sm[s].H * d_los;
                    Sm = Sloc + sm[s].H * P_los * sm[s].H.transpose();
                }
                else
                {
                    e  = r;
                    Sm = sys_cov(params) + (cov_w ? (sm[s].Sigma + *cov_w).eval() : sm[s].Sigma);
                }
                chi2[s][w] = chi2_of(e, Sm);
                if (chi2[s][w] < fr.seg_best_chi2[static_cast<size_t>(s)])
                {
                    fr.seg_best_chi2[static_cast<size_t>(s)] = chi2[s][w];
                    fr.seg_best_dphi[static_cast<size_t>(s)] = e(0);
                    fr.seg_best_dd[static_cast<size_t>(s)]   = e(1);
                    fr.seg_best_sig_phi[static_cast<size_t>(s)] = std::sqrt(std::max(0.f, Sm(0, 0)));
                    fr.seg_best_sig_d[static_cast<size_t>(s)]   = std::sqrt(std::max(0.f, Sm(1, 1)));
                }
            }
        }
        for (int s = 0; s < S; ++s)
        {
            int w = -1;
            float best = std::numeric_limits<float>::infinity();
            for (int w2 = 0; w2 < W; ++w2)
                if (chi2[s][w2] <= params.assoc_chi2 and chi2[s][w2] < best) { best = chi2[s][w2]; w = w2; }
            if (w < 0) continue;
            fr.segments_associated++;
            float denom = 0.f;
            for (int w2 = 0; w2 < W; ++w2)
                if (chi2[s][w2] <= params.assoc_chi2) denom += std::exp(-0.5f * chi2[s][w2]);
            const float pda = (denom > 0.f) ? std::exp(-0.5f * chi2[s][w]) / denom : 1.f;
            fr.seg_to_wall[static_cast<size_t>(s)] = w;
            fr.seg_pda[static_cast<size_t>(s)] = pda;

            const auto& sg = seg.segments[static_cast<size_t>(s)];
            auto& wl = walls[static_cast<size_t>(w)];
            WallAssoc a;
            a.wall_id = wl.id;
            a.pda = pda;
            // The line measurement, sensor frame, with the information the fit actually supports.
            a.seg_phi = sg.phi; a.seg_d = sg.d;
            a.seg_info = sg.info_phi_d;
            a.seg_ok = a.seg_info.allFinite() and a.seg_info(1, 1) > 0.f;
            a.pts.resize(static_cast<long>(sg.inliers.size()), 2);
            a.weights.resize(static_cast<long>(sg.inliers.size()));
            const Eigen::Vector2f tv = wl.tangent();
            const Eigen::Vector2f nv = wl.normal();
            std::vector<float> resid;  resid.reserve(sg.inliers.size());
            for (size_t i = 0; i < sg.inliers.size(); ++i)
            {
                const Eigen::Vector2f& p = pts_robot[static_cast<size_t>(sg.inliers[i])];
                resid.push_back(nv.dot(R * p + t) - wl.d);
                a.pts(static_cast<long>(i), 0) = p.x();
                a.pts(static_cast<long>(i), 1) = p.y();
                a.weights(static_cast<long>(i)) = (weights.size() > sg.inliers[i]) ? weights(sg.inliers[i]) : 1.f;
                const float sc = tv.dot(R * p + t);
                if (not wl.has_extent) { wl.s_min = wl.s_max = sc; wl.has_extent = true; }
                else { wl.s_min = std::min(wl.s_min, sc); wl.s_max = std::max(wl.s_max, sc); }
            }
            if (not resid.empty())
            {
                std::ranges::nth_element(resid, resid.begin() + static_cast<long>(resid.size() / 2));
                a.resid_med = resid[resid.size() / 2];
                a.resid_n   = static_cast<int>(resid.size());
            }
            wl.frames_seen++;
            wl.points_seen += sg.npts;
            wl.last_seen_ms = timestamp_ms;
            fr.assoc.push_back(std::move(a));
        }

        // ── Unexplained segments → candidates ───────────────────────────────────────────────────
        for (auto& c : candidates) c.this_frame_seg = -1;
        for (int s = 0; s < S; ++s)
        {
            if (fr.seg_to_wall[static_cast<size_t>(s)] >= 0 or not sm[s].ok
                or corner_explained[static_cast<size_t>(s)] == 1) continue;
            const auto& sg = seg.segments[static_cast<size_t>(s)];
            const Eigen::Matrix2f info_m = sm[s].Sigma.inverse();
            if (not info_m.allFinite()) continue;

            int best = -1; float best_chi2 = std::numeric_limits<float>::infinity();
            for (size_t ci = 0; ci < candidates.size(); ++ci)
            {
                const auto& c = candidates[ci];
                if (c.this_frame_seg >= 0) continue;
                const auto cov_c = cov_of(c.information);
                const Eigen::Matrix2f Sm = sys_cov(params)
                                         + (cov_c ? (sm[s].Sigma + *cov_c).eval() : sm[s].Sigma);
                const Eigen::Vector2f r(wrap_pi(sm[s].phi - c.phi), sm[s].d - c.d);
                const float c2 = chi2_of(r, Sm);
                if (c2 <= params.assoc_chi2 and c2 < best_chi2) { best_chi2 = c2; best = static_cast<int>(ci); }
            }
            if (best < 0)
            {
                Candidate c;
                c.phi = sm[s].phi; c.d = sm[s].d;
                c.information = info_m;
                c.first_ms = timestamp_ms;
                candidates.push_back(c);
                best = static_cast<int>(candidates.size()) - 1;
            }
            else
                fuse(candidates[static_cast<size_t>(best)].phi, candidates[static_cast<size_t>(best)].d,
                     candidates[static_cast<size_t>(best)].information, sm[s].phi, sm[s].d, info_m);

            auto& c = candidates[static_cast<size_t>(best)];
            c.this_frame_seg = s;
            c.frames++;
            c.last_ms = timestamp_ms;
            fr.seg_to_candidate[static_cast<size_t>(s)] = best;
            const Eigen::Vector2f n = linefit::normal_of(c.phi);
            const Eigen::Vector2f tv = linefit::tangent_of(c.phi);
            const float extent = std::max(sg.s_max - sg.s_min, params.obs_sigma);
            std::vector<float> scs;
            scs.reserve(sg.inliers.size());
            for (int idx : sg.inliers)
            {
                const Eigen::Vector2f q = R * pts_robot[static_cast<size_t>(idx)] + t;
                const float r = n.dot(q) - c.d;
                c.gain += wallseg::point_gain_nats(r, sg.sigma2(), seg.clutter_area, extent);
                const float sc = tv.dot(q);
                scs.push_back(sc);
                if (c.npts == 0) { c.s_min = c.s_max = sc; }
                else { c.s_min = std::min(c.s_min, sc); c.s_max = std::max(c.s_max, sc); }
                c.npts++;
            }
            // Line support in the ONE CURRENCY: each extent bin this frame's points touch gains at
            // most one nat, saturating at birth_nats — the same rule as a wall's existence bins.
            // c.gain (per point) decides BIRTH; this decides what a splice may SPEND.
            if (not scs.empty())
            {
                const float bw = params.exist_bin_m;
                if (c.bins.empty()) { c.bins_s0 = std::floor(c.s_min / bw) * bw; c.bins.assign(1, 0.f); }
                while (c.bins_s0 > c.s_min) { c.bins.insert(c.bins.begin(), 0.f); c.bins_s0 -= bw; }
                while (c.bins_s0 + bw * static_cast<float>(c.bins.size()) < c.s_max - 0.5f * bw) c.bins.push_back(0.f);
                const int nb = static_cast<int>(c.bins.size());
                std::vector<char> touched(static_cast<size_t>(nb), 0);
                for (const float sc : scs)
                    touched[static_cast<size_t>(std::clamp(static_cast<int>(std::floor((sc - c.bins_s0) / bw)), 0, nb - 1))] = 1;
                for (int b = 0; b < nb; ++b)
                    if (touched[static_cast<size_t>(b)])
                        c.bins[static_cast<size_t>(b)] = std::min(params.birth_nats, c.bins[static_cast<size_t>(b)] + 1.f);
            }
        }

        // ── Jumps by model comparison ───────────────────────────────────────────────────────────
        const float var_phi_prior = kPi * kPi / 3.f;
        const float var_d_prior   = params.sensor_range * params.sensor_range / 12.f;
        const Eigen::Matrix2f L_prior = Eigen::Vector2f(1.f / var_phi_prior, 1.f / var_d_prior).asDiagonal();
        for (int ci = static_cast<int>(candidates.size()) - 1; ci >= 0; --ci)
        {
            auto& c = candidates[static_cast<size_t>(ci)];
            if (c.this_frame_seg < 0 or c.frames < params.birth_min_frames) continue;
            const Eigen::Matrix2f L_post = L_prior + c.information;
            const float occam = 0.5f * std::log(std::max(L_post.determinant(), 1e-30f) / L_prior.determinant());
            const auto cls = classify(c.phi);
            const float dF = c.gain - occam - cls.cost;
            if (not std::isfinite(dF) or dF <= params.birth_nats) continue;

            // "Two edges cannot occupy the same line": a candidate the gate cannot separate from an
            // existing edge IS that edge — fuse its evidence in rather than jumping.
            int nearest_idx = -1; float nearest_chi2 = -1.f; std::uint64_t nearest_id = 0;
            for (size_t wi = 0; wi < walls.size(); ++wi)
            {
                const auto& wl = walls[wi];
                const auto cov_w = carried_cov(wl.information, params);
                const auto cov_c = cov_of(c.information);
                const Eigen::Matrix2f Sm = sys_cov(params) + (cov_w ? *cov_w : Eigen::Matrix2f::Zero())
                                         + (cov_c ? *cov_c : Eigen::Matrix2f::Zero());
                const Eigen::Vector2f r(wrap_pi(c.phi - wl.phi), c.d - wl.d);
                const float c2 = chi2_of(r, Sm);
                if (nearest_chi2 < 0.f or c2 < nearest_chi2)
                { nearest_chi2 = c2; nearest_idx = static_cast<int>(wi); nearest_id = wl.id; }
            }
            if (nearest_idx >= 0 and nearest_chi2 <= params.assoc_chi2)
            {
                auto& wl = walls[static_cast<size_t>(nearest_idx)];
                // Fuse a twin candidate into its wall. Note: candidate information is in raw line-fit
                // units whereas wall information is deflated by WallPointFactor's slot point count;
                // twin_fuse_information = false keeps the wall's prior information unchanged (experiment).
                // TODO: convert candidate information into wall units before fusing.
                if (params.debug_splice)
                    rc::status::cprintf("[twin-fuse] wall %llu info_d %.1f + cand info_d %.1f (cand npts=%d frames=%d) — mean fused, information UNCHANGED\n",
                                (unsigned long long)wl.id, wl.information(1, 1), c.information(1, 1),
                                c.npts, c.frames);
                {
                    const Eigen::Matrix2f keep = wl.information;
                    fuse(wl.phi, wl.d, wl.information, c.phi, c.d, c.information);
                    if (not params.twin_fuse_information) wl.information = keep;
                }
                if (c.npts > 0)
                {
                    if (not wl.has_extent) { wl.s_min = c.s_min; wl.s_max = c.s_max; wl.has_extent = true; }
                    else { wl.s_min = std::min(wl.s_min, c.s_min); wl.s_max = std::max(wl.s_max, c.s_max); }
                }
                candidates.erase(candidates.begin() + ci);
                fr.twins_fused++;
                continue;
            }

            const int seg_idx = c.this_frame_seg;
            const float dF_committed = dF;
            const int w = try_splice(c, fr, timestamp_ms);
            if (w < 0)
            {
                fr.splice_rejected++;   // kept: the polygon may grow a place for it later
                continue;
            }
            fr.births_info.back().nearest_chi2 = nearest_chi2;
            fr.births_info.back().dF = dF_committed;
            fr.births_info.back().seg = seg_idx;
            (void)nearest_id;
            // The completing segment is this frame's observation of the new edge.
            const auto& sg = seg.segments[static_cast<size_t>(seg_idx)];
            auto& wl = walls[static_cast<size_t>(w)];
            fr.seg_to_wall[static_cast<size_t>(seg_idx)] = w;
            fr.seg_pda[static_cast<size_t>(seg_idx)] = 1.f;
            fr.seg_to_candidate[static_cast<size_t>(seg_idx)] = -1;
            WallAssoc a;
            a.wall_id = wl.id; a.pda = 1.f;
            a.pts.resize(static_cast<long>(sg.inliers.size()), 2);
            a.weights.resize(static_cast<long>(sg.inliers.size()));
            for (size_t i = 0; i < sg.inliers.size(); ++i)
            {
                const Eigen::Vector2f& p = pts_robot[static_cast<size_t>(sg.inliers[i])];
                a.pts(static_cast<long>(i), 0) = p.x(); a.pts(static_cast<long>(i), 1) = p.y();
                a.weights(static_cast<long>(i)) = (weights.size() > sg.inliers[i]) ? weights(sg.inliers[i]) : 1.f;
            }
            fr.assoc.push_back(std::move(a));
            candidates.erase(candidates.begin() + ci);
        }

        while (static_cast<int>(candidates.size()) > params.max_candidates)
        {
            auto weakest = std::min_element(candidates.begin(), candidates.end(),
                [](const Candidate& a, const Candidate& b) { return a.npts < b.npts; });
            candidates.erase(weakest);
        }
        fr.candidates = static_cast<int>(candidates.size());
        fr.merged = merge_indistinguishable();
        repair_if_crossing();
        try_spur_wraps(fr, timestamp_ms);
        try_down_jumps(fr, timestamp_ms);
        // Prune zero-evidence micro-edges (< 0.2 m, < 50 pts) except spur tip caps between anti-parallel
        // thin-wall twins, at most one per frame.
        {
            const Polygon pnow = build_polygon();
            if (pnow.closed)
                for (size_t e = 0; e < pnow.verts.size(); ++e)
                {
                    const float elen = (pnow.verts[(e + 1) % pnow.verts.size()] - pnow.verts[e]).norm();
                    if (elen > 0.2f) continue;
                    const std::uint64_t id = pnow.wall_of_edge[e];
                    const auto* w = find(id);
                    if (w == nullptr or w->points_seen >= 50) continue;
                    if (std::count(order.begin(), order.end(), id) != 1) continue;
                    // Exempt spur tip caps (between anti-parallel thin twins): short and low-return by nature.
                    const auto* wa = find(pnow.wall_of_edge[(e + pnow.verts.size() - 1) % pnow.verts.size()]);
                    const auto* wb = find(pnow.wall_of_edge[(e + 1) % pnow.verts.size()]);
                    if (wa != nullptr and wb != nullptr
                        and std::abs(wrap_pi(wrap_pi(wa->phi - wb->phi) - kPi)) < 0.35f
                        and std::abs(wa->d + wb->d) < 0.5f) continue;
                    splice_out(id);
                    break;   // one per frame; the rebuilt polygon decides the next
                }
        }
        // Cull standing zero-evidence walls (points_seen == 0, so no existence bins exist) whose edge
        // runs mostly through connected free space, exempting tip caps and mirror_backed walls (<= 1/frame).
        if (fgrid.ready())
        {
            if (comp_cache_ts_ != timestamp_ms)
            { comp_cache_ = free_component(last_pose_xy_); comp_cache_ts_ = timestamp_ms; }
            const Polygon pz = build_polygon();
            if (pz.closed and not comp_cache_.empty())
                for (size_t e = 0; e < pz.verts.size(); ++e)
                {
                    const auto* w = find(pz.wall_of_edge[e]);
                    if (w == nullptr or w->points_seen > 0) continue;
                    const auto skip = [&](const char* why2)
                    {
                        if (params.debug_splice)
                            rc::status::cprintf("[cull-skip] wall %llu: %s\n",
                                        (unsigned long long)w->id, why2);
                    };
                    if (std::count(order.begin(), order.end(), pz.wall_of_edge[e]) != 1) { skip("dup-in-order"); continue; }
                    // Exempt tip caps between anti-parallel thin twins (0 points by nature).
                    {
                        const auto* wa = find(pz.wall_of_edge[(e + pz.verts.size() - 1) % pz.verts.size()]);
                        const auto* wb = find(pz.wall_of_edge[(e + 1) % pz.verts.size()]);
                        if (wa != nullptr and wb != nullptr
                            and std::abs(wrap_pi(wrap_pi(wa->phi - wb->phi) - kPi)) < 0.35f
                            and std::abs(wa->d + wb->d) < 0.5f) { skip("tip-cap"); continue; }
                    }
                    // MIRROR exemption: a points-0 wall whose ANTI-PARALLEL TWIN carries real
                    // observations, with the far space OBSERVED connected-free on its outward
                    // side, is the far face of a wrapped thin wall. Its line often READS free —
                    // grazing traffic carves an 8 cm wall on an 8 cm grid — but the observed near
                    // face plus proven free space behind it assert a boundary there; culling it
                    // re-opened the wrap each frame on exactly the carved seeds. The far-free
                    // verification keeps a phantom twin behind a boundary wall cullable.
                    if (mirror_backed(*w)) { skip("mirror-verified"); continue; }
                    const Eigen::Vector2f a2 = pz.verts[e];
                    const Eigen::Vector2f b2 = pz.verts[(e + 1) % pz.verts.size()];
                    int nfree = 0, ntot = 0;
                    const int nsamp = std::max(2, static_cast<int>((b2 - a2).norm() / fgrid.cell));
                    for (int k2 = 0; k2 <= nsamp; ++k2)
                    {
                        const Eigen::Vector2f p = a2 + (b2 - a2) * (static_cast<float>(k2) / static_cast<float>(nsamp));
                        const int gi = static_cast<int>((p.x() - fgrid.x0) / fgrid.cell);
                        const int gj = static_cast<int>((p.y() - fgrid.y0) / fgrid.cell);
                        if (not fgrid.in(gi, gj)) continue;
                        ++ntot;
                        if (fgrid.is_free(gi, gj)
                            and comp_cache_[static_cast<size_t>(fgrid.idx(gi, gj))] != 0) ++nfree;
                    }
                    if (ntot > 0 and 2 * nfree > ntot)
                    {
                        if (params.debug_splice)
                            rc::status::cprintf("[cull] zero-evidence wall %llu phi=%.3f d=%.3f edge through free (%d/%d)\n",
                                        (unsigned long long)w->id, w->phi, w->d, nfree, ntot);
                        splice_out(pz.wall_of_edge[e]);
                        fr.deaths++;
                        break;
                    }
                    skip("edge-not-free");
                }
        }
        // STRICT MANHATTAN eviction: an order wall whose class error exceeds the annealed gate is
        // not structural at this stage, however many points it carries — an oblique junk line
        // admitted during the wide-gate transient must leave once θ0 is trusted, or it keeps the
        // polygon (and, through max-trust, once kept the gate itself) wrong. One per frame.
        if (params.manhattan_strict and theta0_born and order.size() > 4)
        {
            const float gate_eff = params.manhattan_gate_rad + 2.f * theta0_sigma();
            for (const auto id : order)
            {
                const auto* w = find(id);
                if (w == nullptr) continue;
                if (std::count(order.begin(), order.end(), id) != 1) continue;
                float best_eps = std::numeric_limits<float>::infinity();
                for (int k = 0; k < 4; ++k)
                    best_eps = std::min(best_eps,
                                        std::abs(wrap_pi(w->phi - theta0 - static_cast<float>(k) * kPi * 0.5f)));
                if (best_eps > gate_eff)
                {
                    if (params.debug_splice)
                        rc::status::cprintf("[mh-evict] wall %llu phi=%.3f pts=%d eps=%.1fdeg > gate %.1fdeg\n",
                                    (unsigned long long)w->id, w->phi, w->points_seen,
                                    best_eps * 180.f / kPi, gate_eff * 180.f / kPi);
                    splice_out(id);
                    fr.deaths++;
                    break;
                }
            }
        }
        // Classes follow the walls: an edge that converged onto a Manhattan direction after being
        // born off it (the tilted-OBB transient) regains its class — and its room factor — here.
        reclassify_all();
        // Ghost sweep: retire the weaker of two adjacent, same-facing, near-parallel walls claiming
        // the same span (<= 1/frame). Keep full heal_order() event-driven so staged insertions survive.
        for (size_t oi = 0; oi < order.size() and order.size() >= 3; ++oi)
        {
            const auto* A = find(order[oi]);
            const auto* B = find(order[(oi + 1) % order.size()]);
            if (A == nullptr or B == nullptr or A->id == B->id) continue;
            if (not A->has_extent or not B->has_extent) continue;
            const float sin_ab = std::abs(A->normal().x() * B->normal().y()
                                          - A->normal().y() * B->normal().x());
            if (sin_ab >= 5e-2f or A->normal().dot(B->normal()) <= 0.f) continue;
            const float ov = std::min(A->s_max, B->s_max) - std::max(A->s_min, B->s_min);
            const float shorter = std::min(A->s_max - A->s_min, B->s_max - B->s_min);
            if (shorter <= 0.f or ov <= 0.5f * shorter) continue;
            const std::uint64_t victim = (A->points_seen < B->points_seen) ? A->id : B->id;
            if (params.debug_splice)
                rc::status::cprintf("[ghost-sweep] wall %llu retired from the cycle (same-facing same-span with %llu)\n",
                            static_cast<unsigned long long>(victim),
                            static_cast<unsigned long long>((victim == A->id) ? B->id : A->id));
            order.erase(std::remove(order.begin(), order.end(), victim), order.end());
            heal_order();
            break;   // one repair per frame — bounded, gentle
        }
        return fr;
    }

    int WallMap::merge_indistinguishable()
    {
        int merged = 0;
        bool again = true;
        while (again)
        {
            again = false;
            for (size_t a = 0; a < walls.size() and not again; ++a)
                for (size_t b = a + 1; b < walls.size() and not again; ++b)
                {
                    auto& A = walls[a]; auto& B = walls[b];
                    const auto ca = carried_cov(A.information, params), cb = carried_cov(B.information, params);
                    if (not ca or not cb) continue;
                    const Eigen::Vector2f r(wrap_pi(A.phi - B.phi), A.d - B.d);
                    const float c2 = chi2_of(r, *ca + *cb + sys_cov(params));
                    if (not (c2 <= params.merge_chi2)) continue;
                    if (A.prior_info.trace() > 0.f or B.prior_info.trace() > 0.f)
                    {
                        float mphi = A.prior_mu.x(), md = A.prior_mu.y();
                        Eigen::Matrix2f lb = B.prior_info;
                        fuse(mphi, md, A.prior_info, B.prior_mu.x(), B.prior_mu.y(), lb);   // Λ_A += Λ_B, μ fused
                        A.prior_mu = Eigen::Vector2f(mphi, md);
                    }
                    fuse(A.phi, A.d, A.information, B.phi, B.d, B.information);
                    if (B.has_extent)
                    {
                        if (not A.has_extent) { A.s_min = B.s_min; A.s_max = B.s_max; A.has_extent = true; }
                        else { A.s_min = std::min(A.s_min, B.s_min); A.s_max = std::max(A.s_max, B.s_max); }
                    }
                    A.frames_seen += B.frames_seen;
                    A.points_seen += B.points_seen;
                    A.exist_lodds = std::max(A.exist_lodds, B.exist_lodds);
                    A.exist_bins.clear();
                    if (A.k < 0 and B.k >= 0) { A.k = B.k; A.manhattan_var = B.manhattan_var; }
                    const std::uint64_t dead = B.id, kept = A.id;
                    walls.erase(walls.begin() + static_cast<long>(b));
                    for (auto& id : order) if (id == dead) id = kept;
                    // Adjacent duplicates in the cycle collapse (non-adjacent repeats are a notch and legal).
                    for (int i = static_cast<int>(order.size()) - 1; i >= 0 and order.size() > 1; --i)
                        if (order[static_cast<size_t>(i)] == order[static_cast<size_t>((i + 1) % order.size())])
                            order.erase(order.begin() + i);
                    ++merged; again = true;
                }
        }
        if (merged > 0) heal_order();
        return merged;
    }
} // namespace rc::wallmap
