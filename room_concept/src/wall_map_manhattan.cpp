// WallMap Manhattan frame: theta0 orientation belief, wall classification, polygon building, crossing repair, and reanchoring.
#include "wall_map.h"
#include "wall_map_internal.h"
#include "corner_visibility.h"
#include "../../common/status_stream/status_sink.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

namespace rc::wallmap
{
    using namespace detail;

    // Global mixture search for theta0 on the quadrupled-angle circle (folding the four Manhattan
    // classes): von Mises component about 4*theta0 (kappa = 1/(16*sigma_M^2)) plus uniform outlier
    // component (manhattan_off_prior) so chamfers, furniture, and corner chords do not bias theta0.
    // Searches the full quarter turn to avoid local-minimum class traps.
    void WallMap::update_theta0()
    {
        if (not params.theta0_posterior or not theta0_born) return;
        double tot = 0.0;
        for (const double w : orient_hist_) tot += w;
        if (not (tot > 0.0)) return;

        // Mixture terms, up to a common 1/2π: the von Mises is written relative to its own peak so
        // exp() never overflows, and the uniform is scaled by the same factor.
        const double kappa = 1.0 / (16.0 * static_cast<double>(params.manhattan_sigma_rad)
                                         * static_cast<double>(params.manhattan_sigma_rad));
        const double pi_m = 1.0 - std::clamp(static_cast<double>(params.manhattan_off_prior), 1e-6, 1.0 - 1e-6);
        // I0(κ) for κ ≫ 1: e^κ/√(2πκ). Written as vM/uniform = √(2πκ)·e^(κ(cos u − 1)).
        const double amp = std::sqrt(2.0 * kPi * kappa);
        const double bin = 2.0 * kPi / static_cast<double>(kOrientBins);
        const auto loglik = [&](double u0)      // u0 = 4·θ0 in the histogram's frame
        {
            double L = 0.0;
            for (int b = 0; b < kOrientBins; ++b)
            {
                const double w = orient_hist_[static_cast<size_t>(b)];
                if (w <= 0.0) continue;
                const double du = (static_cast<double>(b) + 0.5) * bin - u0;
                const double ratio = amp * std::exp(kappa * (std::cos(du) - 1.0));
                L += w * std::log(pi_m * ratio + (1.0 - pi_m));
            }
            return L;
        };
        // GLOBAL search over the quarter turn (one full period of the quadrupled angle), then one
        // responsibility-weighted M-step for sub-grid resolution.
        double best_u = 0.0, best_L = -std::numeric_limits<double>::infinity();
        for (int g = 0; g < kOrientBins; ++g)
        {
            const double u0 = (static_cast<double>(g) + 0.5) * bin;
            if (const double L = loglik(u0); L > best_L) { best_L = L; best_u = u0; }
        }
        double cr = 0.0, ci = 0.0, kk = 0.0;
        for (int b = 0; b < kOrientBins; ++b)
        {
            const double w = orient_hist_[static_cast<size_t>(b)];
            if (w <= 0.0) continue;
            const double uc = (static_cast<double>(b) + 0.5) * bin;
            const double ratio = amp * std::exp(kappa * (std::cos(uc - best_u) - 1.0));
            const double r = pi_m * ratio / (pi_m * ratio + (1.0 - pi_m));   // responsibility
            cr += w * r * std::cos(uc); ci += w * r * std::sin(uc); kk += w * r;
        }
        const double mag = std::hypot(cr, ci);
        const double u_hat = (mag > 0.0) ? std::atan2(ci, cr) : best_u;
        // Back to θ0 in the map frame, then lift to the branch nearest the incumbent so the class
        // LABELS stay continuous: branches sit π/2 apart, so a real rotation of up to a quarter
        // class is followed and a mere relabelling never happens.
        const float mode = static_cast<float>((u_hat - orient_off_) / 4.0);
        const float step = kPi * 0.5f;
        theta0 = mode + step * std::round((theta0 - mode) / step);
        // Reported spread: the resultant length of what the Manhattan component actually claimed.
        // It is a DISPERSION, not a standard error — it says how much the directions the room owns
        // disagree with each other, and does not shrink merely because the robot stood still and
        // re-observed them. (It is not the Manhattan gate's width; see theta0_sigma.)
        if (kk > 0.0)
        {
            const double R = std::clamp(mag / kk, 0.0, 1.0);
            const float sig = std::sqrt(static_cast<float>((1.0 - R) / 8.0));
            theta0_information = 1.f / (sig * sig + 1e-12f);
        }
    }

    WallMap::Precisions WallMap::precisions() const
    {
        Precisions pr;
        pr.frame = frames_observed_;
        const float r2d = 180.f / kPi;
        pr.theta0_deg = wrap_pi(theta0) * r2d;
        pr.theta0_disp_deg = (theta0_information > 0.f) ? r2d / std::sqrt(theta0_information) : 0.f;
        pr.theta0_gate_deg = (params.manhattan_gate_rad + 2.f * theta0_sigma()) * r2d;
        pr.n_walls = static_cast<int>(walls.size());
        pr.n_cand  = static_cast<int>(candidates.size());
        pr.n_order = static_cast<int>(order.size());
        std::vector<float> sp, sd, ex, ce;
        for (const auto id : order)
        {
            const auto* w = find(id);
            if (w == nullptr) continue;
            if (const auto c = cov_of(w->information); c)
            {
                if ((*c)(0, 0) > 0.f) sp.push_back(std::sqrt((*c)(0, 0)) * r2d);
                if ((*c)(1, 1) > 0.f) sd.push_back(std::sqrt((*c)(1, 1)));
            }
            ex.push_back(w->exist_lodds);
            if (w->k >= 0)
                ce.push_back(std::abs(wrap_pi(w->phi - theta0 - static_cast<float>(w->k) * kPi * 0.5f)) * r2d);
        }
        const auto med = [](std::vector<float>& v) -> float
        {
            if (v.empty()) return 0.f;
            std::nth_element(v.begin(), v.begin() + static_cast<long>(v.size() / 2), v.end());
            return v[v.size() / 2];
        };
        pr.sigma_phi_deg = med(sp);
        pr.sigma_d_m     = med(sd);
        pr.exist_nats    = med(ex);
        pr.class_err_deg = med(ce);
        std::vector<float> cs;
        for (const auto& c : build_polygon().corners)
        {
            pr.corner_sigma_m = std::max(pr.corner_sigma_m, c.sigma);
            if (std::isfinite(c.sigma)) cs.push_back(c.sigma);
        }
        pr.n_corners = static_cast<int>(cs.size());
        pr.corners_over_bar = static_cast<int>(std::count_if(cs.begin(), cs.end(),
                                  [&](float v){ return v > params.publish_corner_sigma; }));
        pr.corner_sigma_med_m = med(cs);
        return pr;
    }

    float WallMap::theta0_sigma() const
    {
        // Median class disagreement of confirmed order walls (>= 500 pts), falling back to the OBB
        // prior width until at least one wall is confirmed. Uses median (not max) so one off-axis wall
        // cannot hold the Manhattan gate open, and measures wall-to-class lag (not update_theta0's
        // segment dispersion) so tilted OBB walls can anneal onto their classes.
        std::vector<float> eps_list;
        for (const auto id : order)
            if (const auto* w = find(id); w != nullptr and w->points_seen >= 500 and w->k >= 0)
                eps_list.push_back(std::abs(wrap_pi(w->phi - theta0 - static_cast<float>(w->k) * kPi * 0.5f)));
        if (eps_list.empty()) return params.rect_prior_sigma_phi_rad;
        std::nth_element(eps_list.begin(), eps_list.begin() + static_cast<long>(eps_list.size() / 2), eps_list.end());
        return std::max(eps_list[eps_list.size() / 2], params.manhattan_sigma_rad);
    }

    WallMap::ClassChoice WallMap::classify(float phi) const
    {
        ClassChoice c;
        if (not theta0_born) { c.k = 0; c.eps = 0.f; c.cost = 0.f; return c; }
        const float s0 = theta0_sigma();
        const float var = params.manhattan_sigma_rad * params.manhattan_sigma_rad + s0 * s0;
        float best = std::numeric_limits<float>::infinity();
        for (int k = 0; k < 4; ++k)
        {
            const float eps = wrap_pi(phi - theta0 - static_cast<float>(k) * kPi * 0.5f);
            const float cost = 0.5f * eps * eps / var;
            if (cost < best) { best = cost; c.k = k; c.eps = eps; c.cost = cost; }
        }
        const float off_cost = -std::log(std::clamp(params.manhattan_off_prior, 1e-6f, 1.f - 1e-6f));
        // Strict mode admits no class-less walls: the nearest class always stands, and structure
        // that cannot live with that is refused UPSTREAM (the splice gate), not exempted here.
        if (best > off_cost and not params.manhattan_strict) { c.k = -1; c.eps = 0.f; c.cost = off_cost; }
        return c;
    }

    void WallMap::reclassify_all()
    {
        update_theta0();
        for (auto& w : walls)
        {
            const auto cls = classify(w.phi);
            w.k = cls.k;
            // In strict mode, scale factor variance by max(sigma^2, eps^2) so a tilted wall anneals
            // onto its class as data rotates it instead of being yanked by a tight prior.
            const float sig2 = params.manhattan_sigma_rad * params.manhattan_sigma_rad;
            w.manhattan_var = (w.k >= 0) ? std::max(sig2, cls.eps * cls.eps) : 0.f;
        }
    }

    void WallMap::enforce_manhattan()
    {
        // Projection EM at the map layer (touches no solver state): project Manhattan walls onto
        // their class axes about their extent centres.
        if (not params.manhattan_strict or not theta0_born) return;
        // Skip the class-conditional M-step when update_theta0 owns theta0.
        if (not params.theta0_posterior)
        {
            float num = 0.f, den = 0.f;
            for (const auto& w : walls)
                if (w.k >= 0 and w.points_seen > 0)
                {
                    const float wgt = static_cast<float>(w.points_seen);
                    num += wgt * wrap_pi(w.phi - theta0 - static_cast<float>(w.k) * kPi * 0.5f);
                    den += wgt;
                }
            if (den > 0.f) theta0 = wrap_pi(theta0 + num / den);
        }
        // Under theta0_posterior, only project walls whose Manhattan component responsibility exceeds
        // the uniform component so tilted initial OBB sides are not swung into free space mid-transient.
        const double kappa_m = 1.0 / (16.0 * static_cast<double>(params.manhattan_sigma_rad)
                                           * static_cast<double>(params.manhattan_sigma_rad));
        const double pi_m = 1.0 - std::clamp(static_cast<double>(params.manhattan_off_prior),
                                             1e-6, 1.0 - 1e-6);
        const double amp_m = std::sqrt(2.0 * kPi * kappa_m);
        for (auto& w : walls)
        {
            if (w.k < 0) continue;
            const float phi_new = wrap_pi(theta0 + static_cast<float>(w.k) * kPi * 0.5f);
            if (std::abs(wrap_pi(phi_new - w.phi)) < 1e-7f) continue;
            if (params.theta0_posterior)
            {
                const double du = 4.0 * static_cast<double>(wrap_pi(phi_new - w.phi));
                const double ratio = amp_m * std::exp(kappa_m * (std::cos(du) - 1.0));
                if (pi_m * ratio < (1.0 - pi_m)) continue;   // the uniform component explains it better
            }
            // Pivot about the wall's own extent centre: d and extents co-rotate, geometry moves
            // only at second order (the origin-pivot alternative swept far extents sideways).
            const Eigen::Vector2f n_old = w.normal(), t_old = w.tangent();
            const Eigen::Vector2f pc = n_old * w.d
                + t_old * (w.has_extent ? 0.5f * (w.s_min + w.s_max) : 0.f);
            w.phi = phi_new;
            const Eigen::Vector2f n_new = w.normal(), t_new = w.tangent();
            w.d = n_new.dot(pc);
            if (w.has_extent)
            {
                const float sc = t_new.dot(pc), half = 0.5f * (w.s_max - w.s_min);
                w.s_min = sc - half; w.s_max = sc + half;
            }
        }
    }

    bool WallMap::cycle_manhattan_converged(const Polygon& p, float* worst_nats,
                                            std::uint64_t* worst_wall) const
    {
        const float off_cost = -std::log(std::clamp(params.manhattan_off_prior, 1e-6f, 1.f - 1e-6f));
        float worst = 0.f;
        std::uint64_t worst_id = 0;
        bool ok = true;
        for (const auto id : p.wall_of_edge)
        {
            const auto* w = find(id);
            if (w == nullptr) continue;
            const float cost = classify(w->phi).cost;
            if (cost > worst) { worst = cost; worst_id = id; }
            if (cost > off_cost) ok = false;
        }
        if (worst_nats != nullptr) *worst_nats = worst;
        if (worst_wall != nullptr) *worst_wall = worst_id;
        return ok;
    }

    Polygon WallMap::manhattan_polygon() const
    {
        WallMap proj(*this);            // project a copy; the live model is never touched
        proj.enforce_manhattan();
        // Projection makes same-class adjacent walls EXACTLY parallel (no corner) and can fold a
        // strongly tilted wall across a neighbour — both are the copy's problem, healed for free.
        proj.heal_order();
        Polygon p = proj.build_polygon();
        // The copy has no history, so the live 5-frame persistence would never fire on it: repair
        // immediately, and keep going while a crossing remains (uncrossing one pair can expose the
        // next). Bounded by the cycle length — every pass removes a wall.
        for (size_t guard = 0; not p.closed and not p.crossing_edges.empty() and guard < proj.order.size(); ++guard)
        {
            if (not proj.repair_if_crossing(/*immediate=*/true)) break;
            p = proj.build_polygon();
        }
        return decorate(p);
    }

    Corner WallMap::intersect_walls(const WallLandmark& a, const WallLandmark& b, bool inferred,
                                    float model_sigma)
    {
        Corner c;
        c.wall_a = a.id; c.wall_b = b.id; c.inferred = inferred;
        c.sigma = std::numeric_limits<float>::infinity();
        const auto p = linefit::intersect(a.line(), b.line());
        if (not p) return c;
        c.p = *p;
        Eigen::Matrix2f M; M.row(0) = a.normal().transpose(); M.row(1) = b.normal().transpose();
        const Eigen::Matrix2f Mi = M.inverse();
        const auto Ja = [&](const WallLandmark& w, int row)
        {
            Eigen::Matrix2f J;
            const Eigen::Vector2f col_d = Mi.col(row);
            J.col(0) = -col_d * w.tangent().dot(*p);   // ∂p/∂φ
            J.col(1) =  col_d;                         // ∂p/∂d
            return J;
        };
        // NOT saturated here: the corner already has its own "more returns cannot remove this" term
        // (Params::corner_model_sigma, added below), so applying the carry saturation as well would
        // charge the same systematic twice.
        const auto ca = cov_of(a.information), cb = cov_of(b.information);
        if (not ca or not cb) return c;
        Eigen::Matrix2f Sp = Ja(a, 0) * (*ca) * Ja(a, 0).transpose() + Ja(b, 1) * (*cb) * Ja(b, 1).transpose();
        // The part of the error that more returns cannot remove (Params::corner_model_sigma).
        if (std::isfinite(model_sigma) and model_sigma > 0.f)
            Sp += (model_sigma * model_sigma) * Eigen::Matrix2f::Identity();
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix2f> eig(Sp);
        const float lmax = eig.eigenvalues().maxCoeff();
        c.sigma = (std::isfinite(lmax) and lmax >= 0.f) ? std::sqrt(lmax) : std::numeric_limits<float>::infinity();
        return c;
    }

    Polygon WallMap::manhattan_polygon_with(const std::unordered_map<std::uint64_t, Eigen::Matrix2f>& extra) const
    {
        if (extra.empty()) return manhattan_polygon();
        WallMap copy = *this;
        for (auto& w : copy.walls)
            if (const auto it = extra.find(w.id); it != extra.end() and it->second.allFinite())
                w.information += it->second;
        return copy.manhattan_polygon();
    }

    Polygon WallMap::build_polygon_with(const std::unordered_map<std::uint64_t, Eigen::Matrix2f>& extra) const
    {
        if (extra.empty()) return build_polygon();
        WallMap copy = *this;
        for (auto& w : copy.walls)
            if (const auto it = extra.find(w.id); it != extra.end() and it->second.allFinite())
                w.information += it->second;
        return copy.build_polygon();
    }

    Polygon WallMap::build_polygon() const { return build_from(order); }

    float WallMap::edge_code_nats(bool manhattan_class) const
    {
        const float res  = fgrid.ready() ? fgrid.cell : 0.08f;
        const float span = 2.f * params.sensor_range;
        const float offset = std::log(span / res);
        const float angle  = manhattan_class ? std::log(4.f) : std::log(2.f * kPi * params.sensor_range / res);
        return offset + angle;
    }

    bool WallMap::repair_if_crossing(bool immediate)
    {
        const Polygon poly = build_from(order);
        if (poly.crossing_edges.empty()) { crossing_frames_ = 0; return false; }
        if (not immediate and ++crossing_frames_ < 5) return false;   // persistence: one bad refinement frame must not amputate
        crossing_frames_ = 0;
        std::uint64_t weakest = 0; int weakest_pts = std::numeric_limits<int>::max();
        for (int e : poly.crossing_edges)
        {
            if (e < 0 or e >= static_cast<int>(poly.wall_of_edge.size())) continue;
            const auto* w = find(poly.wall_of_edge[static_cast<size_t>(e)]);
            if (w != nullptr and w->points_seen < weakest_pts) { weakest_pts = w->points_seen; weakest = w->id; }
        }
        if (weakest != 0)
        {
            if (params.debug_splice)
                rc::status::cprintf("[death-cross] wall %llu pts=%d spliced out to uncross the cycle\n",
                            (unsigned long long)weakest, weakest_pts);
            splice_out(weakest);
            return true;
        }
        return false;
    }

    Polygon WallMap::build_from(const std::vector<std::uint64_t>& ord) const
    {
        Polygon poly;
        std::ostringstream st;
        const int n = static_cast<int>(ord.size());
        if (n < 3) { poly.status = "fewer than 3 edges in the cycle"; return poly; }

        std::vector<Corner> corners;
        bool closed = true;
        for (int i = 0; i < n; ++i)
        {
            const auto* A = find(ord[static_cast<size_t>((i + n - 1) % n)]);
            const auto* B = find(ord[static_cast<size_t>(i)]);
            if (A == nullptr or B == nullptr) { st << "edge " << i << " references a missing wall; "; closed = false; break; }
            Corner c = intersect_walls(*A, *B, false, params.corner_model_sigma);
            if (not c.p.allFinite() or (c.p.x() == 0.f and c.p.y() == 0.f and not linefit::intersect(A->line(), B->line())))
            { st << "edges " << (i + n - 1) % n << " and " << i << " are parallel (no corner); "; closed = false; break; }
            corners.push_back(c);
        }
        if (closed)
        {
            for (int i = 0; i < n; ++i)
            {
                poly.verts.push_back(corners[static_cast<size_t>(i)].p);
                poly.wall_of_edge.push_back(ord[static_cast<size_t>(i)]);
            }
            poly.corners = corners;
            for (int i = 0; i < n; ++i)
            {
                const auto* W = find(ord[static_cast<size_t>(i)]);
                const auto c = W != nullptr ? cov_of(W->information) : std::nullopt;
                poly.wall_cov.push_back(c ? *c : Eigen::Matrix2f::Constant(std::numeric_limits<float>::quiet_NaN()));
            }
            for (int i = 0; i < n and closed; ++i)
                for (int j = i + 2; j < n; ++j)
                {
                    if (i == 0 and j == n - 1) continue;
                    if (corner_visibility::segments_cross(poly.verts[static_cast<size_t>(i)], poly.verts[static_cast<size_t>((i + 1) % n)],
                                                          poly.verts[static_cast<size_t>(j)], poly.verts[static_cast<size_t>((j + 1) % n)]))
                    {
                        st << "self-crossing edges " << i << " and " << j << "; ";
                        closed = false;
                        poly.crossing_edges.push_back(i);
                        poly.crossing_edges.push_back(j);
                    }
                }
            float area2 = 0.f;
            for (int i = 0; i < n; ++i)
            {
                const auto& p = poly.verts[static_cast<size_t>(i)];
                const auto& q = poly.verts[static_cast<size_t>((i + 1) % n)];
                area2 += p.x() * q.y() - q.x() * p.y();
            }
            if (area2 <= 0.02f) { st << "polygon is not counter-clockwise or is degenerate; "; closed = false; }
            for (const auto& c : corners) poly.worst_corner_sigma = std::max(poly.worst_corner_sigma, c.sigma);
        }
        poly.closed = closed;
        poly.status = st.str();
        poly.publishable = closed and poly.status.empty()
                           and std::isfinite(poly.worst_corner_sigma)
                           and poly.worst_corner_sigma < params.publish_corner_sigma;
        if (closed and not poly.publishable and poly.status.empty())
        {
            std::ostringstream s2;
            s2 << "closed; worst corner sigma " << poly.worst_corner_sigma << " m >= " << params.publish_corner_sigma;
            poly.status = s2.str();
        }
        return poly;
    }

    void WallMap::reanchor(const Eigen::Vector2f& c, float rot)
    {
        const auto xf = [&](float& phi, float& d, Eigen::Matrix2f& info, float* s_min, float* s_max)
        {
            const Eigen::Vector2f n = linefit::normal_of(phi);
            const Eigen::Vector2f tv = linefit::tangent_of(phi);
            Eigen::Matrix2f J = Eigen::Matrix2f::Identity();
            J(1, 0) = -tv.dot(c);
            if (const auto cov = cov_of(info))
            {
                const Eigen::Matrix2f cov2 = J * (*cov) * J.transpose();
                if (cov2.determinant() > 0.f) info = cov2.inverse();
            }
            d = d - n.dot(c);
            phi = wrap_pi(phi - rot);
            if (s_min) *s_min -= tv.dot(c);
            if (s_max) *s_max -= tv.dot(c);
        };
        for (auto& w : walls)
        {
            const float shift = linefit::tangent_of(w.phi).dot(c);
            xf(w.phi, w.d, w.information, w.has_extent ? &w.s_min : nullptr, w.has_extent ? &w.s_max : nullptr);
            w.bins_s0 -= shift;
            if (w.prior_info.trace() > 0.f)
                xf(w.prior_mu.x(), w.prior_mu.y(), w.prior_info, nullptr, nullptr);
        }
        for (auto& cd : candidates) xf(cd.phi, cd.d, cd.information, &cd.s_min, &cd.s_max);
        // An open trial's snapshot lives in the same frame and must move with it, or reverting
        // would put the map back in the OLD frame — a silent (c, rot) error appearing tens of
        // frames after the re-anchor that caused it.
        if (trial_.open)
        {
            for (auto& w : trial_.walls)
            {
                const float shift = linefit::tangent_of(w.phi).dot(c);
                xf(w.phi, w.d, w.information, w.has_extent ? &w.s_min : nullptr,
                   w.has_extent ? &w.s_max : nullptr);
                w.bins_s0 -= shift;
                if (w.prior_info.trace() > 0.f)
                    xf(w.prior_mu.x(), w.prior_mu.y(), w.prior_info, nullptr, nullptr);
            }
            for (auto& cd : trial_.candidates) xf(cd.phi, cd.d, cd.information, &cd.s_min, &cd.s_max);
            // The two outlines on trial are compared with beams in this frame.
            const Eigen::Matrix2f Rt = rot2(-rot);
            for (auto* verts : {&trial_.inc_verts, &trial_.cha_verts})
                for (auto& v : *verts) v = Rt * (v - c);
        }
        if (theta0_born) theta0 = wrap_pi(theta0 - rot);
        // THE GAUGE MOVES WITH THE FRAME IT IS A CONVENTION ABOUT. A re-anchor rewrites the internal
        // frame by −rot, so the fixed reference has to be rewritten by exactly the same amount or the
        // anchor would fight the re-anchor it was never meant to notice.
        if (theta0_gauge_set) theta0_gauge = wrap_pi(theta0_gauge - rot);
        // The histogram lives in the map frame like everything else. Rotating the map by −rot
        // rotates the quadrupled angle by −4·rot; carrying that as an offset avoids re-binning
        // (and the interpolation error a re-bin would add at every re-anchor).
        orient_off_ -= 4.0 * static_cast<double>(rot);
        // Stored beams move with the frame: p' = R(−rot)(p − c).
        const Eigen::Matrix2f Rb = rot2(-rot);
        for (auto& b : beams) { b.o = Rb * (b.o - c); b.d = Rb * b.d; }
        // Resample the free-space grid into the re-anchored frame: old point p = R(rot) * p' + c.
        if (fgrid.ready())
        {
            FreeGrid g2;
            g2.cell = fgrid.cell;
            g2.nx = fgrid.nx; g2.ny = fgrid.ny;
            g2.x0 = -0.5f * static_cast<float>(g2.nx) * g2.cell;
            g2.y0 = -0.5f * static_cast<float>(g2.ny) * g2.cell;
            g2.lodds.assign(static_cast<size_t>(g2.nx * g2.ny), 0.f);
            g2.hits.assign(static_cast<size_t>(g2.nx * g2.ny), 0);
            g2.free_ms.assign(static_cast<size_t>(g2.nx * g2.ny), -1);
            const Eigen::Matrix2f Rf = rot2(rot);
            for (int j = 0; j < g2.ny; ++j)
                for (int i = 0; i < g2.nx; ++i)
                {
                    const Eigen::Vector2f p = Rf * g2.at(i, j) + c;
                    const int oi = static_cast<int>(std::floor((p.x() - fgrid.x0) / fgrid.cell));
                    const int oj = static_cast<int>(std::floor((p.y() - fgrid.y0) / fgrid.cell));
                    if (not fgrid.in(oi, oj)) continue;
                    const size_t o = static_cast<size_t>(fgrid.idx(oi, oj)), n = static_cast<size_t>(g2.idx(i, j));
                    g2.lodds[n] = fgrid.lodds[o]; g2.hits[n] = fgrid.hits[o]; g2.free_ms[n] = fgrid.free_ms[o];
                }
            fgrid = std::move(g2);
            comp_cache_ts_ = -1;   // the cached free component is in the old frame
        }
    }
} // namespace rc::wallmap
