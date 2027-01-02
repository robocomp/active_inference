#include "room_boxes_channel.h"
#include "../../common/status_stream/status_sink.h"   // rc::status::print/println/cprintf (routed)

#include <algorithm>
#include <cmath>
#include <deque>
#include <cstdlib>
#include <limits>
#include <locale>
#include <set>

namespace rc::boxch
{
    static int layout_components(const rc::boxes::Layout& L);   // defined below
    static constexpr float kPiF = 3.14159265358979323846f;
    // Until refit() constrains an offset, a single-scan hull gets the room's own span^2 variance
    // (when prior_span is true) rather than sigma_flat^2, so consumers do not trust an unfitted seed.
    static float seed_offset_var(const rc::boxes::Box& b, float sigma_flat, bool prior_span)
    {
        if (not prior_span) return sigma_flat * sigma_flat;
        const float span = std::max(1.f, b.width() + b.height());
        return span * span;
    }

    void Channel::observe(const std::vector<Eigen::Vector3f>& pts_robot,
                          const Eigen::Vector3f& pose, const Eigen::Matrix3f& cov,
                          const std::vector<float>& seg_phi, const std::vector<float>& seg_len)
    {
        if (not p_.enabled) return;
        ++frames_;

        // ── THE BAND. Not a tuning knob: a 2-D layout built from 3-D returns must exclude the
        // floor and the ceiling, and a ceiling return inside a wall SDF is a documented way to
        // stop a room stabilising while every pose diagnostic still looks healthy.
        std::vector<Eigen::Vector2f> band;
        band.reserve(pts_robot.size());
        for (const auto& q : pts_robot)
            if (q.z() >= p_.z_min and q.z() <= p_.z_max) band.emplace_back(q.x(), q.y());
        if (band.size() < 20) return;

        const float c = std::cos(pose.z()), s = std::sin(pose.z());

        // ⚠ NO init_from_scan() HERE. It seeds the box AND votes on the gauge from ONE scan,
        // using consecutive point differences — unusable on this input (see observe()'s header).
        // The layout is created in step() instead, once the segment vote has a frame to build in,
        // and from the FUSED cloud rather than a single view. Nothing is lost by waiting: returns
        // are still being accumulated, in the agent's own frame, from the first scan onwards.

        // ── FOLD THE SCAN IN, each return carrying the 1-sigma uncertainty of WHERE IT IS:
        // pose translation plus the lever arm of the heading error at that range. First-order
        // propagation of cov through p = t + R(theta) q. A point is no sharper than the pose that
        // placed it, and saying otherwise is what let drift be spent on structure.
        float smax = 0.f;
        for (const auto& q : band)
        {
            const float sg = point_sigma(cov, c, s, q);
            if (not std::isfinite(sg)) continue;
            // ⚠ The voxel map is kept in the AGENT'S MAP FRAME, not the layout's. The gauge is
            // still being estimated, and evidence stored in a frame that is itself moving cannot
            // be re-read once that frame corrects itself. fuse() applies the current yaw on the
            // way out instead, so every past frame benefits from every later vote.
            const Eigen::Vector2f g(c * q.x() - s * q.y() + pose.x(), s * q.x() + c * q.y() + pose.y());
            const float s0 = std::sqrt(sg * sg + p_.sensor_sigma * p_.sensor_sigma);
            const double w = 1.0 / (static_cast<double>(s0) * s0);
            auto& v = vmap_[{static_cast<int>(std::floor(g.x() / p_.cell)),
                             static_cast<int>(std::floor(g.y() / p_.cell))}];
            v.acc += w * g.cast<double>();
            v.w   += w;
            v.smin = std::min(v.smin, sg);
            smax = std::max(smax, sg);
        }
        last_sigma_ = smax;

        // ── Provisional single-scan hull layout ──────────────────────────────────────────────
        // Gives frame 2 an immediate layout to register against (avoiding initial dead reckoning)
        // until rebuild_from_free() replaces it via the adoption judge.
        if (L_.empty() and yaw_votes_ > 0)
        {
            const double a4 = std::atan2(yaw4_sin_, yaw4_cos_);
            const float gy = static_cast<float>(a4 / 4.0);
            const float cg = std::cos(-gy), sg2 = std::sin(-gy);
            std::vector<float> xs, ys;
            xs.reserve(band.size()); ys.reserve(band.size());
            for (const auto& q : band)
            {
                const Eigen::Vector2f g(c * q.x() - s * q.y() + pose.x(), s * q.x() + c * q.y() + pose.y());
                xs.push_back(cg * g.x() - sg2 * g.y());
                ys.push_back(sg2 * g.x() + cg * g.y());
            }
            const auto quant = [](std::vector<float>& v, float f)
            {
                const size_t k = std::clamp<size_t>(static_cast<size_t>(f * static_cast<float>(v.size() - 1)),
                                                    0, v.size() - 1);
                std::nth_element(v.begin(), v.begin() + static_cast<long>(k), v.end());
                return v[k];
            };
            std::vector<float> xs2 = xs, ys2 = ys;
            rc::boxes::Box b;
            b.lo = {quant(xs, 0.01f), quant(ys, 0.01f)};
            b.hi = {quant(xs2, 0.99f), quant(ys2, 0.99f)};
            if (b.valid() and b.width() > 0.5f and b.height() > 0.5f)
            {
                yaw_ = gy;
                L_.boxes.push_back(b);
                L_.cov = Eigen::MatrixXf::Identity(4, 4) * seed_offset_var(b, p_.sigma_flat, p_.seed_prior_span);
            }
        }

        // Keep a bounded, subsampled record of the evidence in the frame it was measured in.
        if (frames_ - last_key_f_ >= 25 and keys_.size() < 200)
        {
            KeyFrame kf;
            kf.pose = pose; kf.sigma = smax; kf.cov = cov;
            last_cov_ = cov;
            kf.pts.reserve(band.size() / 3 + 1);
            for (size_t i = 0; i < band.size(); i += 3) kf.pts.push_back(band[i]);
            keys_.push_back(std::move(kf));
            last_key_f_ = frames_;
        }

        // ── MARK THE FREE SPACE EACH BEAM SWEPT ─────────────────────────────────────────────
        // From the sensor to just short of the return: those cells were seen through, so they are
        // room. The last cell is NOT marked — that is where the surface is.
        {
            const Eigen::Vector2f o = pose.head<2>();
            auto& fo = free_;
            const float step = 0.5f * p_.cell;
            for (const auto& q : band)
            {
                const Eigen::Vector2f g(c * q.x() - s * q.y() + pose.x(), s * q.x() + c * q.y() + pose.y());
                const Eigen::Vector2f d = g - o;
                const float len = d.norm();
                if (len < 1e-3f) continue;
                const Eigen::Vector2f u = d / len;
                for (float t = 0.f; t < len - p_.cell; t += step)
                {
                    const Eigen::Vector2f m = o + u * t;
                    ++fo[{static_cast<int>(std::floor(m.x() / p_.cell)),
                          static_cast<int>(std::floor(m.y() / p_.cell))}];
                }
            }
            last_cell_ = {static_cast<int>(std::floor(pose.x() / p_.cell)),
                          static_cast<int>(std::floor(pose.y() / p_.cell))};
            have_cell_ = true;
            ++free_[last_cell_];             // the robot is where it is
        }

        // ── THE GAUGE, VOTED FROM THE AGENT'S OWN WALL SEGMENTS ─────────────────────────────
        // A fitted segment's normal is an orientation estimate that does not care what order the
        // points arrived in, and its extent is the natural weight: a 4-metre wall should outvote a
        // 30-centimetre fragment. Quadrupled angle, so the four indistinguishable quarter-turns
        // coincide and average instead of cancelling.
        for (size_t k = 0; k < seg_phi.size() and k < seg_len.size(); ++k)
        {
            const float w = seg_len[k];
            if (not (w > 0.f) or not std::isfinite(seg_phi[k])) continue;
            const double a4 = 4.0 * (static_cast<double>(seg_phi[k]) + static_cast<double>(pose.z()));
            yaw4_cos_ += static_cast<double>(w) * std::cos(a4);
            yaw4_sin_ += static_cast<double>(w) * std::sin(a4);
            ++yaw_votes_;
        }
    }

    void Channel::reanchor(const Eigen::Vector2f& c, float rot)
    {
        if (not p_.enabled) return;
        const float cr = std::cos(-rot), sr = std::sin(-rot);
        // The voxel map is keyed by position, so it has to be rebuilt, not edited in place.
        std::map<std::pair<int, int>, Vox> nv;
        for (const auto& [k, v] : vmap_)
        {
            if (v.w <= 0.0) continue;
            const Eigen::Vector2f m(static_cast<float>(v.acc.x() / v.w) - c.x(),
                                    static_cast<float>(v.acc.y() / v.w) - c.y());
            const Eigen::Vector2f q(cr * m.x() - sr * m.y(), sr * m.x() + cr * m.y());
            auto& t = nv[{static_cast<int>(std::floor(q.x() / p_.cell)),
                          static_cast<int>(std::floor(q.y() / p_.cell))}];
            t.acc += v.w * q.cast<double>(); t.w += v.w; t.smin = std::min(t.smin, v.smin);
        }
        vmap_.swap(nv);

        // ⚠ Move the boxes with the map origin: after map' = R(-rot)(map - c) and yaw' = yaw - rot,
        // layout coords transform by a pure translation p' = p - R(-yaw)c (using the OLD yaw_),
        // which keeps the boxes axis-aligned through the gauge change.
        const float cy = std::cos(-yaw_), sy = std::sin(-yaw_);      // OLD yaw, before the update
        const Eigen::Vector2f t(cy * c.x() - sy * c.y(), sy * c.x() + cy * c.y());
        for (auto& b : L_.boxes) { b.lo -= t; b.hi -= t; }
        yaw_ = yaw_ - rot;
        // The gauge's accumulated evidence is a direction, and directions rotate. Turning the
        // running quadrupled-angle sum by -4*rot keeps every past vote valid instead of throwing
        // the session's evidence away and re-converging from the next frame.
        const double a = -4.0 * static_cast<double>(rot);
        const double ca = std::cos(a), sa = std::sin(a);
        const double x = yaw4_cos_, y = yaw4_sin_;
        yaw4_cos_ = ca * x - sa * y;
        yaw4_sin_ = sa * x + ca * y;
    }

    rc::boxes::Box Channel::grow_free_box(const std::pair<int, int>& seed) const
    {
        const auto is_free = [&](int x, int y)
        {   // one beam sweep marks a cell free
            const auto it = free_.find({x, y});
            return it != free_.end() and it->second >= 1;
        };
        int x0 = seed.first, x1 = seed.first, y0 = seed.second, y1 = seed.second;
        bool moved = true;
        while (moved)
        {
            moved = false;
            // Each side advances only if the ENTIRE next line is free — the box stays a box, and
            // the stopping rule is "the data says no", not a tuned size.
            bool ok = true;
            for (int x = x0; x <= x1 and ok; ++x) ok = is_free(x, y1 + 1);
            if (ok) { ++y1; moved = true; }
            ok = true;
            for (int x = x0; x <= x1 and ok; ++x) ok = is_free(x, y0 - 1);
            if (ok) { --y0; moved = true; }
            ok = true;
            for (int y = y0; y <= y1 and ok; ++y) ok = is_free(x1 + 1, y);
            if (ok) { ++x1; moved = true; }
            ok = true;
            for (int y = y0; y <= y1 and ok; ++y) ok = is_free(x0 - 1, y);
            if (ok) { --x0; moved = true; }
        }
        rc::boxes::Box b;
        b.lo = {static_cast<float>(x0) * p_.cell, static_cast<float>(y0) * p_.cell};
        b.hi = {static_cast<float>(x1 + 1) * p_.cell, static_cast<float>(y1 + 1) * p_.cell};
        return b;
    }

    int Channel::simplify()
    {
        if (L_.boxes.size() < 2 or cloud_.empty()) return 0;
        rc::boxes::GrowParams gp;
        gp.sensor_sigma = p_.sensor_sigma; gp.sigma_flat = p_.sigma_flat; gp.free_force = p_.free_force;
        gp.cell = p_.cell; gp.min_cluster = p_.min_cluster;

        // The free space, in layout-frame cells, so the cost can see an empty claim.
        std::set<std::pair<int, int>> fl;
        {
            const float cy = std::cos(-yaw_), sy = std::sin(-yaw_);
            for (const auto& [k, n] : free_)
            {
                if (n < 1) continue;
                const Eigen::Vector2f m((static_cast<float>(k.first) + 0.5f) * p_.cell,
                                        (static_cast<float>(k.second) + 0.5f) * p_.cell);
                const Eigen::Vector2f q(cy * m.x() - sy * m.y(), sy * m.x() + cy * m.y());
                fl.insert({static_cast<int>(std::floor(q.x() / p_.cell)),
                           static_cast<int>(std::floor(q.y() / p_.cell))});
            }
        }
        int removed = 0;
        for (int round = 0; round < 40; ++round)
        {
            const float base = rc::boxes::mdl_cost(L_, cloud_, gp, &fl);
            float best = base; rc::boxes::Layout bestL; bool have = false;

            // (a) DELETE a box outright.
            for (size_t i = 0; i < L_.boxes.size(); ++i)
            {
                if (L_.boxes.size() < 2) break;
                rc::boxes::Layout T = L_;
                T.boxes.erase(T.boxes.begin() + static_cast<long>(i));
                if (T.polygon().size() < 4) continue;
                rc::boxes::refit(T, cloud_, gp, 3);
                const float cst = rc::boxes::mdl_cost(T, cloud_, gp, &fl);
                if (cst < best) { best = cst; bestL = T; have = true; }
            }
            // (b) MERGE a pair into their bounding box. Unlike the free-space merge this is
            //     PRICED rather than forbidden: swallowing a little non-free area is allowed when
            //     the description it saves is worth more than the returns it misplaces.
            for (size_t i = 0; i < L_.boxes.size(); ++i)
                for (size_t j = i + 1; j < L_.boxes.size(); ++j)
                {
                    if (not L_.boxes[i].positive or not L_.boxes[j].positive) continue;
                    rc::boxes::Layout T = L_;
                    T.boxes[i].lo = L_.boxes[i].lo.cwiseMin(L_.boxes[j].lo);
                    T.boxes[i].hi = L_.boxes[i].hi.cwiseMax(L_.boxes[j].hi);
                    T.boxes.erase(T.boxes.begin() + static_cast<long>(j));
                    if (T.polygon().size() < 4) continue;
                    rc::boxes::refit(T, cloud_, gp, 3);
                    const float cst = rc::boxes::mdl_cost(T, cloud_, gp, &fl);
                    if (cst < best) { best = cst; bestL = T; have = true; }
                }

            if (not have) break;
            L_ = bestL;
            ++removed;
        }
        n_removed_ += removed;
        return removed;
    }

    void Channel::refresh_free_keys() const
    {
        // ⚠ Must be in the LAYOUT frame (rotated by -yaw_ from map): refit() tests these cells
        // against L.sdf(), which lives in the layout frame.
        free_keys_.clear();
        const float cy = std::cos(-yaw_), sy = std::sin(-yaw_);
        for (const auto& [k, c] : free_)
        {
            if (c < 1) continue;
            const Eigen::Vector2f m((static_cast<float>(k.first) + 0.5f) * p_.cell,
                                    (static_cast<float>(k.second) + 0.5f) * p_.cell);
            const Eigen::Vector2f q(cy * m.x() - sy * m.y(), sy * m.x() + cy * m.y());
            free_keys_.insert({static_cast<int>(std::floor(q.x() / p_.cell)),
                               static_cast<int>(std::floor(q.y() / p_.cell))});
        }
    }

    void Channel::observe_obstacles(const std::vector<Eigen::Vector3f>& pts_robot, const Eigen::Vector3f& pose)
    {
        std::vector<Eigen::Vector2f> band;
        band.reserve(pts_robot.size());
        for (const auto& q : pts_robot)
            if (q.z() >= p_.obs_z_min and q.z() <= p_.obs_z_max) band.emplace_back(q.x(), q.y());
        observe_obstacles(band, pose);
    }

    void Channel::observe_obstacles(const std::vector<Eigen::Vector2f>& pts_robot, const Eigen::Vector3f& pose)
    {
        const float c = std::cos(pose.z()), sn = std::sin(pose.z());
        for (const auto& q : pts_robot)
        {
            const Eigen::Vector2f g(c * q.x() - sn * q.y() + pose.x(), sn * q.x() + c * q.y() + pose.y());
            ++obs_[{static_cast<int>(std::floor(g.x() / p_.cell)), static_cast<int>(std::floor(g.y() / p_.cell))}];
        }
    }

    float Channel::obstacle_clearance(const Eigen::Vector2f& m, float horizon) const
    {
        if (obs_.empty()) return horizon;
        const int r = std::max(1, static_cast<int>(std::ceil(horizon / p_.cell)));
        const int cx = static_cast<int>(std::floor(m.x() / p_.cell)), cy = static_cast<int>(std::floor(m.y() / p_.cell));
        float best = horizon;
        for (int dy = -r; dy <= r; ++dy)
            for (int dx = -r; dx <= r; ++dx)
            {
                if (obs_.find({cx + dx, cy + dy}) == obs_.end()) continue;
                const Eigen::Vector2f cc((static_cast<float>(cx + dx) + 0.5f) * p_.cell, (static_cast<float>(cy + dy) + 0.5f) * p_.cell);
                best = std::min(best, (cc - m).norm());
            }
        return best;
    }

    float Channel::model_sdf(const Eigen::Vector2f& m) const
    {
        if (L_.empty()) return std::numeric_limits<float>::max();
        const float c = std::cos(-yaw_), sn = std::sin(-yaw_);
        return L_.sdf({c * m.x() - sn * m.y(), sn * m.x() + c * m.y()});
    }

    bool Channel::traversable(const Eigen::Vector2f& m) const
    {
        const std::pair<int, int> c{static_cast<int>(std::floor(m.x() / p_.cell)),
                                    static_cast<int>(std::floor(m.y() / p_.cell))};
        const auto it = free_.find(c);
        if (it == free_.end() or it->second < 1) return false;     // never swept: not floor
        const int r = std::max(0, static_cast<int>(std::ceil(p_.body_radius / p_.cell)));
        for (int dy = -r; dy <= r; ++dy)
            for (int dx = -r; dx <= r; ++dx)
            {
                if (dx * dx + dy * dy > r * r) continue;            // a disc, as in plan_path
                const auto v = vmap_.find({c.first + dx, c.second + dy});
                if (v != vmap_.end() and v->second.w > 0.0) return false;
            }
        return true;
    }

    std::vector<Eigen::Vector2f> Channel::plan_path(const Eigen::Vector2f& from_map, float horizon_m) const
    {
        last_gain_ = 0;
        std::vector<Eigen::Vector2f> out;
        if (free_.empty()) return out;
        // One objective or the rate heuristic, chosen once for the whole plan (see the G(v) note
        // at the frontier scoring below). lambda is nats per metre: the agent's price of driving.
        static const bool efe = std::getenv("WS_EFE") != nullptr;
        static const double lambda = [] {
            const char* v = std::getenv("WS_EFE_LAMBDA");
            double d = 0.7;                                   // from_chars, never atof (CLAUDE.md)
            if (v != nullptr) { double x = 0; if (std::from_chars(v, v + std::strlen(v), x).ec == std::errc()) d = x; }
            return d;
        }();

        // Dense flat-array scratch grid for O(1) ray/frontier probes during planning (free_ stays authority).
        int lox = std::numeric_limits<int>::max(), loy = lox;
        int hix = std::numeric_limits<int>::min(), hiy = hix;
        for (const auto& [k, n] : free_)
        {
            if (n < 1) continue;
            lox = std::min(lox, k.first);  hix = std::max(hix, k.first);
            loy = std::min(loy, k.second); hiy = std::max(hiy, k.second);
        }
        if (lox > hix) return out;
        const int W = hix - lox + 3, H = hiy - loy + 3;     // one cell of unknown margin all round
        // ⚠ Three states: FREE (beam passed through), OCCUPIED (return landed here), UNKNOWN (neither).
        // Treating occupied as unknown would make walls look like unexplored frontier targets.
        std::vector<char> gridf(static_cast<size_t>(W) * static_cast<size_t>(H), 0);
        std::vector<char> grido(static_cast<size_t>(W) * static_cast<size_t>(H), 0);
        const auto idx = [&](int x, int y) { return static_cast<size_t>((y - loy + 1) * W + (x - lox + 1)); };
        for (const auto& [k, n] : free_)
            if (n >= 1 and k.first >= lox and k.first <= hix and k.second >= loy and k.second <= hiy)
                gridf[idx(k.first, k.second)] = 1;
        for (const auto& [k, v] : vmap_)
        {
            if (v.w <= 0.0) continue;
            const Eigen::Vector2f m(static_cast<float>(v.acc.x() / v.w), static_cast<float>(v.acc.y() / v.w));
            const int ox = static_cast<int>(std::floor(m.x() / p_.cell)), oy = static_cast<int>(std::floor(m.y() / p_.cell));
            if (ox < lox or ox > hix or oy < loy or oy > hiy) continue;
            grido[idx(ox, oy)] = 1;
        }
        const auto is_occ = [&](int x, int y)
        {
            if (x < lox - 1 or x > hix + 1 or y < loy - 1 or y > hiy + 1) return false;
            return grido[idx(x, y)] != 0;
        };
        // UNKNOWN is the only thing worth travelling to see.
        const auto is_unknown = [&](int x, int y)
        {
            if (x < lox - 1 or x > hix + 1 or y < loy - 1 or y > hiy + 1) return false;  // beyond the map: not a target
            return gridf[idx(x, y)] == 0 and grido[idx(x, y)] == 0;
        };
        const auto is_free = [&](const std::pair<int, int>& k)
        {
            if (k.first < lox - 1 or k.first > hix + 1 or k.second < loy - 1 or k.second > hiy + 1) return false;
            return gridf[idx(k.first, k.second)] != 0;
        };

        // Plan in configuration space: erode free space by body_radius against KNOWN OCCUPANCY only
        // (never against unknown, or frontiers adjacent to unknown would become unreachable).
        const int brad = std::max(0, static_cast<int>(std::ceil(p_.body_radius / p_.cell)));
        std::vector<char> blocked(gridf.size(), 0);
        for (int y = loy - 1; y <= hiy + 1; ++y)
            for (int x = lox - 1; x <= hix + 1; ++x)
            {
                if (grido[idx(x, y)] == 0) continue;
                for (int dy = -brad; dy <= brad; ++dy)
                    for (int dx = -brad; dx <= brad; ++dx)
                    {
                        if (dx * dx + dy * dy > brad * brad) continue;      // a disc, not a square
                        const int nx = x + dx, ny = y + dy;
                        if (nx < lox - 1 or nx > hix + 1 or ny < loy - 1 or ny > hiy + 1) continue;
                        blocked[idx(nx, ny)] = 1;
                    }
            }
        // ── LOW-BAND OBSTACLES BLOCK THE BODY, NOT THE WALL SENSOR ─────────────────────────────
        // Furniture is eroded by the body radius exactly like a wall, so no route or viewpoint puts
        // the robot in it. It is NOT added to grido: the wall band sees over it, so the planner's
        // predicted rays must pass over it too, and nothing here makes it evidence about the room.
        for (const auto& [k, n] : obs_)
        {
            if (n < 1) continue;
            for (int dy = -brad; dy <= brad; ++dy)
                for (int dx = -brad; dx <= brad; ++dx)
                {
                    if (dx * dx + dy * dy > brad * brad) continue;
                    const int nx = k.first + dx, ny = k.second + dy;
                    if (nx < lox - 1 or nx > hix + 1 or ny < loy - 1 or ny > hiy + 1) continue;
                    blocked[idx(nx, ny)] = 1;
                }
        }
        // Model-based C-space (WS_PATCH / WS_MODEL_CSPACE): occupancy erosion alone can leak through
        // thin walls where grazing beams leave gaps. Require sdf <= -body_radius for normal traversal
        // and sdf < 0 for the stranded-start escape fallback (never cross a wall).
        static const bool model_cspace = std::getenv("WS_PATCH") != nullptr        // planner: bench-only
                                      or std::getenv("WS_MODEL_CSPACE") != nullptr;
        std::vector<float> gridsd;
        if (model_cspace and not L_.empty())
        {
            gridsd.assign(gridf.size(), 0.f);
            const float cy0 = std::cos(-yaw_), sy0 = std::sin(-yaw_);
            for (int y = loy - 1; y <= hiy + 1; ++y)
                for (int x = lox - 1; x <= hix + 1; ++x)
                {
                    const Eigen::Vector2f m((static_cast<float>(x) + 0.5f) * p_.cell,
                                            (static_cast<float>(y) + 0.5f) * p_.cell);
                    gridsd[idx(x, y)] = L_.sdf({cy0 * m.x() - sy0 * m.y(), sy0 * m.x() + cy0 * m.y()});
                }
        }
        const auto model_sd = [&](const std::pair<int, int>& k)
        { return gridsd.empty() ? -std::numeric_limits<float>::max() : gridsd[idx(k.first, k.second)]; };
        const auto is_trav = [&](const std::pair<int, int>& k)
        {
            if (not is_free(k)) return false;
            if (model_sd(k) > -p_.body_radius) return false;
            return blocked[idx(k.first, k.second)] == 0;
        };
        const auto is_escape = [&](const std::pair<int, int>& k)
        { return is_free(k) and model_sd(k) < 0.f and obs_.find(k) == obs_.end(); };   // never through furniture

        // Weight unknown cells by p_room(cell) = Phi(-sdf / sigma_face) rather than hard-gating
        // sdf >= 0: well-known walls (tiny sigma) suppress rays leaking outdoors, while poorly-known
        // or extrapolated cover faces (wide prior sigma) keep unknown space beyond them near 0.5
        // so missing rooms/alcoves remain worth visiting.
        const float cyl = std::cos(-yaw_), syl = std::sin(-yaw_);

        // ── WS_PATCH: EVIDENCE PER BOUNDARY PATCH, NOT PER OFFSET ───────────────────────────
        // ⚠ An offset's posterior answers "how well is this FACE's position known"; a cell beyond
        // the boundary asks "is there a wall at THIS PATCH". A recess mouth in the middle of a wall
        // pinned to millimetres by its two flanks inherits those millimetres, so p_room -> 0 beyond
        // it and the mouth is worth nothing. Likewise a wall seen only from 5 m has returns — its
        // offset is "known" — but each of them carries the heading lever arm at 5 m, and nothing
        // in the offset posterior says that going closer would sharpen that patch.
        // So give every cell-length patch of the boundary its own information, accumulated from
        // the condensed voxels that lie on it, with the estimator's own per-voxel sigma:
        //     H_patch = sum 1/(s0^2 + cell^2/12 + smin^2),   var_patch = 1/(H_patch + 1/span^2)
        // cell^2/12 is the voxel's quantisation variance — a condensed point is a voxel centroid —
        // and it gives the precision term a true floor instead of an unreachable zero. span^2 is
        // the same room-sized prior refit hands an offset with no evidence. One quantity then
        // serves p_room beyond the patch and the precision value of looking at it.
        static const bool patch_mode = std::getenv("WS_PATCH") != nullptr;
        struct Patch { Eigen::Vector2f m{0.f, 0.f}; double H = 0.0; };
        std::vector<Patch> patches;
        std::map<std::pair<int, int>, std::vector<int>> patch_at;   // map-frame cell -> patches
        const double sq_patch = static_cast<double>(p_.sensor_sigma) * p_.sensor_sigma
                              + static_cast<double>(p_.sigma_flat) * p_.sigma_flat
                              + static_cast<double>(p_.cell) * p_.cell / 12.0;
        double span_prior = 0.0;
        for (const auto& b : L_.boxes) span_prior = std::max(span_prior, static_cast<double>(b.width() + b.height()));
        span_prior = std::max(span_prior, static_cast<double>(p_.cell));
        const auto cell_of = [&](const Eigen::Vector2f& m)
        { return std::pair<int, int>{static_cast<int>(std::floor(m.x() / p_.cell)),
                                     static_cast<int>(std::floor(m.y() / p_.cell))}; };
        // nearest patch to a map-frame point within `r` cells, or -1
        const auto nearest_patch = [&](const Eigen::Vector2f& m, int r) -> int
        {
            const auto c = cell_of(m);
            int best_i = -1; float bd = std::numeric_limits<float>::max();
            for (int dy = -r; dy <= r; ++dy)
                for (int dx = -r; dx <= r; ++dx)
                {
                    const auto it = patch_at.find({c.first + dx, c.second + dy});
                    if (it == patch_at.end()) continue;
                    for (const int i : it->second)
                    {
                        const float d = (patches[static_cast<size_t>(i)].m - m).squaredNorm();
                        if (d < bd) { bd = d; best_i = i; }
                    }
                }
            return best_i;
        };
        const auto var_patch = [&](int i)
        { return 1.0 / (patches[static_cast<size_t>(i)].H + 1.0 / (span_prior * span_prior)); };
        if (patch_mode and not L_.empty())
        {
            const float cyo = std::cos(yaw_), syo = std::sin(yaw_);          // box -> map
            for (const auto& b : L_.boxes)
            {
                if (not b.positive) continue;
                const Eigen::Vector2f corner[4] = {{b.lo.x(), b.lo.y()}, {b.hi.x(), b.lo.y()},
                                                   {b.hi.x(), b.hi.y()}, {b.lo.x(), b.hi.y()}};
                const Eigen::Vector2f nrm[4] = {{0.f,-1.f}, {1.f, 0.f}, {0.f, 1.f}, {-1.f, 0.f}};
                for (int e = 0; e < 4; ++e)
                {
                    const Eigen::Vector2f a = corner[e], z = corner[(e + 1) % 4];
                    const int ns = std::max(1, static_cast<int>((z - a).norm() / p_.cell));
                    for (int i = 0; i < ns; ++i)
                    {
                        const Eigen::Vector2f s = a + ((static_cast<float>(i) + 0.5f) / static_cast<float>(ns)) * (z - a);
                        if (L_.inside(s + p_.cell * nrm[e])) continue;     // seam: the region goes on
                        const Eigen::Vector2f m(cyo * s.x() - syo * s.y(), syo * s.x() + cyo * s.y());
                        patch_at[cell_of(m)].push_back(static_cast<int>(patches.size()));
                        patches.push_back({m, 0.0});
                    }
                }
            }
            // every condensed voxel informs the patch it lies on (within two cells)
            for (const auto& [k, v] : vmap_)
            {
                if (v.w <= 0.0) continue;
                const Eigen::Vector2f m(static_cast<float>(v.acc.x() / v.w), static_cast<float>(v.acc.y() / v.w));
                const int i = nearest_patch(m, 2);
                if (i < 0) continue;
                const double sm = static_cast<double>(v.smin);
                patches[static_cast<size_t>(i)].H += 1.0 / (sq_patch + sm * sm);
            }
        }

        std::vector<float> gridp(gridf.size(), 1.f);       // p(cell is room)
        std::vector<char> gridi(gridf.size(), 1);          // p >= 0.5, for the binary consumers
        if (not L_.empty())
        {
            const bool cov_sized = L_.cov.rows() == static_cast<long>(L_.n_offsets())
                               and L_.cov.cols() == static_cast<long>(L_.n_offsets());
            double span = 0.0;
            for (const auto& b : L_.boxes) span = std::max(span, static_cast<double>(b.width() + b.height()));
            for (int y = loy - 1; y <= hiy + 1; ++y)
                for (int x = lox - 1; x <= hix + 1; ++x)
                {
                    const Eigen::Vector2f m((static_cast<float>(x) + 0.5f) * p_.cell,
                                            (static_cast<float>(y) + 0.5f) * p_.cell);
                    const Eigen::Vector2f ml(cyl * m.x() - syl * m.y(), syl * m.x() + cyl * m.y());
                    const float sd = L_.sdf(ml);
                    double sig = span;                      // unknown face => prior width
                    const int off = rc::boxes::active_face(L_, ml);
                    if (cov_sized and off >= 0 and static_cast<size_t>(off) < L_.n_offsets())
                    {
                        const float v = L_.cov(off, off);
                        if (std::isfinite(v) and v > 0.f) sig = std::sqrt(static_cast<double>(v));
                    }
                    // WS_PATCH: an UNKNOWN cell takes the sigma of the boundary patch nearest it,
                    // so the space beyond an unbacked mouth stays ~0.5 room however well the
                    // face's flanks pin its offset
                    if (patch_mode and not patches.empty() and is_unknown(x, y))
                    {
                        int bi = -1; float bd = std::numeric_limits<float>::max();
                        for (size_t i = 0; i < patches.size(); ++i)
                        {
                            const float d = (patches[i].m - m).squaredNorm();
                            if (d < bd) { bd = d; bi = static_cast<int>(i); }
                        }
                        if (bi >= 0) sig = std::sqrt(var_patch(bi));
                    }
                    sig = std::max(sig, static_cast<double>(p_.cell));   // never sharper than a cell
                    const double z = -static_cast<double>(sd) / sig;
                    const float pr = static_cast<float>(0.5 * std::erfc(-z * M_SQRT1_2));
                    gridp[idx(x, y)] = pr;
                    gridi[idx(x, y)] = (pr >= 0.5f) ? 1 : 0;
                }
        }
        const auto p_room = [&](int x, int y)
        {
            if (x < lox - 1 or x > hix + 1 or y < loy - 1 or y > hiy + 1) return 0.f;
            return gridp[idx(x, y)];
        };
        const auto is_inside = [&](int x, int y)
        {
            if (x < lox - 1 or x > hix + 1 or y < loy - 1 or y > hiy + 1) return false;
            return gridi[idx(x, y)] != 0;
        };

        const std::pair<int, int> start{static_cast<int>(std::floor(from_map.x() / p_.cell)),
                                        static_cast<int>(std::floor(from_map.y() / p_.cell))};
        if (not is_free(start)) return out;

        // Dijkstra-on-a-grid is unnecessary here: every step costs the same, so breadth-first over
        // free cells gives exact shortest paths and the parent map reconstructs them.
        std::vector<int> dist_a(gridf.size(), -1);
        std::vector<int> par_a(gridf.size(), -1);
        std::map<std::pair<int, int>, std::pair<int, int>> parent;
        std::map<std::pair<int, int>, int> dist;
        // ⚠ Seed BFS at start unconditionally even if inside the eroded margin (otherwise the robot
        // freezes in place). If the eroded grid strands it, retry once on is_escape below.
        bool eroded = true;
        const auto passable = [&](const std::pair<int, int>& k)
        { return eroded ? is_trav(k) : is_escape(k); };
        std::deque<std::pair<int, int>> q{start};
        dist[start] = 0; dist_a[idx(start.first, start.second)] = 0;
        while (not q.empty())
        {
            const auto cur = q.front(); q.pop_front();
            const int d = dist[cur];
            const std::pair<int, int> nb[4] = {{cur.first + 1, cur.second}, {cur.first - 1, cur.second},
                                               {cur.first, cur.second + 1}, {cur.first, cur.second - 1}};
            for (const auto& n : nb)
            {
                if (not passable(n) or dist_a[idx(n.first, n.second)] >= 0) continue;
                dist_a[idx(n.first, n.second)] = d + 1;
                par_a[idx(n.first, n.second)] = static_cast<int>(idx(cur.first, cur.second));
                dist[n] = d + 1; parent[n] = cur; q.push_back(n);
            }
        }

        // The erosion can strand a robot that is already inside the margin: one cell reached means
        // every neighbour is blocked. Retry once on bare free space so it can drive out.
        if (dist.size() <= 1 and eroded)
        {
            eroded = false;
            dist.clear(); parent.clear();
            std::fill(dist_a.begin(), dist_a.end(), -1);
            std::fill(par_a.begin(), par_a.end(), -1);
            std::deque<std::pair<int, int>> q2{start};
            dist[start] = 0; dist_a[idx(start.first, start.second)] = 0;
            while (not q2.empty())
            {
                const auto cur = q2.front(); q2.pop_front();
                const int d = dist[cur];
                const std::pair<int, int> nb[4] = {{cur.first + 1, cur.second}, {cur.first - 1, cur.second},
                                                   {cur.first, cur.second + 1}, {cur.first, cur.second - 1}};
                for (const auto& n : nb)
                {
                    if (not is_escape(n) or dist_a[idx(n.first, n.second)] >= 0) continue;
                    dist_a[idx(n.first, n.second)] = d + 1;
                    par_a[idx(n.first, n.second)] = static_cast<int>(idx(cur.first, cur.second));
                    dist[n] = d + 1; parent[n] = cur; q2.push_back(n);
                }
            }
        }

        // Frontier gain horizon (m); WS_HORIZON overrides horizon_m when set.
        static const float horizon_env = [] {
            const char* v = std::getenv("WS_HORIZON");
            float f = 0.f;                                    // from_chars, never atof (CLAUDE.md)
            if (v != nullptr) { float x = 0; if (std::from_chars(v, v + std::strlen(v), x).ec == std::errc()) f = x; }
            return f;
        }();
        const float horizon_use = horizon_env > 0.f ? horizon_env : horizon_m;
        const int R = std::max(1, static_cast<int>(horizon_use / p_.cell));
        const int R2 = R * R;
        (void)R2;

        // Group adjacent frontier cells into connected clusters and evaluate one middle representative each.
        std::set<std::pair<int, int>> fr;
        for (const auto& [k, d] : dist)
        {
            const std::pair<int, int> nb4[4] = {{k.first + 1, k.second}, {k.first - 1, k.second},
                                                {k.first, k.second + 1}, {k.first, k.second - 1}};
            bool isf = false;
            for (const auto& n : nb4)
                if (is_unknown(n.first, n.second) and p_room(n.first, n.second) > 0.05f)
                { isf = true; break; }
            if (not isf) continue;
            if (passable(k)) fr.insert(k);
        }
        std::vector<std::pair<int, int>> reps;
        {
            std::set<std::pair<int, int>> seen;
            for (const auto& s : fr)
            {
                if (seen.count(s)) continue;
                std::vector<std::pair<int, int>> stack{s}, cluster;
                seen.insert(s);
                while (not stack.empty())
                {
                    const auto cur = stack.back(); stack.pop_back();
                    cluster.push_back(cur);
                    for (int dx = -1; dx <= 1; ++dx)
                        for (int dy = -1; dy <= 1; ++dy)
                        {
                            const std::pair<int, int> n{cur.first + dx, cur.second + dy};
                            if (fr.count(n) and not seen.count(n)) { seen.insert(n); stack.push_back(n); }
                        }
                }
                // the cluster's middle, snapped back to a real frontier cell
                double mx = 0, my = 0;
                for (const auto& q : cluster) { mx += q.first; my += q.second; }
                mx /= static_cast<double>(cluster.size()); my /= static_cast<double>(cluster.size());
                std::pair<int, int> bestc = cluster.front(); double bd = 1e18;
                for (const auto& q : cluster)
                {
                    const double dd = (q.first - mx) * (q.first - mx) + (q.second - my) * (q.second - my);
                    if (dd < bd) { bd = dd; bestc = q; }
                }
                reps.push_back(bestc);
            }
        }

        // ── WHAT THE MODEL DOES NOT EXPLAIN, PER FACE, IN NATS ──────────────────────────────
        // The precision term above asks "how much better would I KNOW this offset". It is silent
        // about a different and more valuable kind of ignorance: a face whose returns DO NOT FIT.
        // A cluster of points sitting off a wall is evidence of matter the layout does not model —
        // a recess, a pier, a bay — and no amount of re-observing a well-fitting wall discovers it.
        // ★ AND IT IS THE ONE TERM condense() CANNOT DISCARD. Voxel condensation throws away
        // repeated LOOKS at a surface, which is why the precision term is inert once a face has
        // been seen; it does not throw away the surface's DISAGREEMENT with the model.
        // Cost in nats: every point on face k is paying -log N(d; 0, sigma_eff) for its residual,
        // so the excess over what noise alone would cost is
        //     misfit_k = 1/2 * sum_points [ (d/sigma_eff)^2 - 1 ]   (floored at zero)
        // which is exactly the likelihood a successful structure edit could recover there. Same
        // units as I_prec and I_cov, so it needs no weight of its own.
        // ⚠ MISFIT IS NOT ERROR. A wall carried off by a gauge rotation fits its own returns
        // perfectly — low residual, high truth error — so this finds ghost walls and unmodelled
        // structure and will NOT find a correctly-shaped room in the wrong place. It is a
        // complement to the precision term, never a substitute.
        std::map<int, double> face_misfit;
        if (efe and not L_.empty() and not cloud_.empty())
            for (const auto& q : cloud_)
            {
                const int off = rc::boxes::active_face(L_, q.p);
                if (off < 0 or static_cast<size_t>(off) >= L_.n_offsets()) continue;
                const double se = std::sqrt(static_cast<double>(p_.sensor_sigma) * p_.sensor_sigma
                                          + static_cast<double>(p_.sigma_flat) * p_.sigma_flat
                                          + static_cast<double>(q.sigma_pose) * q.sigma_pose);
                const double z = static_cast<double>(L_.sdf(q.p)) / std::max(1e-6, se);
                const double excess = 0.5 * (z * z - 1.0);
                if (excess > 0.0) face_misfit[off] += excess;
            }

        // ── EXPECTED INFORMATION GAIN, IN THE ESTIMATOR'S OWN CURRENCY ──────────────────────
        // ⚠ THE FRONTIER SCORE BELOW COUNTS CELLS; THIS COUNTS NATS ABOUT THE ESTIMAND.
        // The layout's parameters are the box face offsets, and the estimator's evidence rule is
        // explicit: `condense()` keeps ONE point per voxel, the best one, so a return informs an
        // offset only if it lands in a voxel that face has not got yet, or lands in one whose
        // stored `smin` is WORSE than the pose sigma it would be captured at. Everything else is
        // condensed away and buys nothing.
        // So the expected Fisher gain of standing at v is computable exactly from state that
        // already exists: cast the same rays, march until the first occupied cell OR the layout
        // boundary (the layout IS the generative model, so the crossing is the PREDICTED return),
        // ask active_face() which offset that patch belongs to, and accumulate
        //     dH_k = sum over predicted cells of  1/(s0^2 + min(smin_c, s_v)^2) - 1/(s0^2 + smin_c^2)
        // with the second term zero for a cell no return has ever landed in. |d sdf / d offset| = 1
        // on a face interior, so there is no incidence factor — refit has none either, and under
        // this estimator incidence only matters through how many distinct voxels one scan touches,
        // which the ray cast already counts.
        // The value of that gain in NATS is exact for a diagonal Gaussian posterior:
        //     I_prec(v) = 1/2 * sum_k log(1 + dH_k * var_k),   var_k = L_.cov(k,k)
        // ★ A coincident or seam offset gets dH = 0 for free here, because no ray lands on it —
        // the degeneracy of [[coincident-offsets-are-unobservable]] needs no special case.
        const double s0sq = static_cast<double>(p_.sensor_sigma) * p_.sensor_sigma
                          + static_cast<double>(p_.sigma_flat) * p_.sigma_flat;
        // Range-dependent pose sigma (translation variance + heading lever arm cov(2,2)*rng^2,
        // heading-independent trace average) — must depend on range rather than scan max so near
        // returns can beat stored voxel smin.
        const auto sigma_at_range = [&](double rng) -> double
        {
            const double tr = static_cast<double>(last_cov_(0, 0) + last_cov_(1, 1))
                            + static_cast<double>(last_cov_(2, 2)) * rng * rng;
            return std::sqrt(std::max(0.0, tr) * 0.5);
        };
        const bool cov_ok = L_.cov.rows() == static_cast<long>(L_.n_offsets())
                        and L_.cov.cols() == static_cast<long>(L_.n_offsets());
        const auto info_nats = [&](const std::pair<int, int>& from, int* unknown_out) -> double
        {
            std::map<int, double> dH;
            std::map<int, double> dHp;         // WS_PATCH: patch index -> Fisher gain
            // Weight each visible face's misfit by the best resolving quality from this viewpoint:
            // cos^2(incidence) * s0^2 / (s0^2 + sv^2) in (0, 1], rewarding closer and squarer views.
            std::map<int, double> faces_seen;  // offset -> best resolving quality from here
            int unknown_seen = 0;
            for (int a = 0; a < 48; ++a)
            {
                const float th = 2.f * kPiF * static_cast<float>(a) / 48.f;
                const float ux = std::cos(th), uy = std::sin(th);
                for (int step = 1; step <= R; ++step)
                {
                    const int cx = from.first  + static_cast<int>(std::lround(ux * static_cast<float>(step)));
                    const int cy = from.second + static_cast<int>(std::lround(uy * static_cast<float>(step)));
                    const bool occ = is_occ(cx, cy);
                    const bool in  = is_inside(cx, cy);
                    if (is_unknown(cx, cy) and in) ++unknown_seen;
                    if (not occ and in) continue;            // free room: the beam carries on
                    // this cell is the predicted surface: a real return, or the model's boundary
                    if (not L_.empty() and (cov_ok or patch_mode))
                    {
                        const Eigen::Vector2f m((static_cast<float>(cx) + 0.5f) * p_.cell,
                                                (static_cast<float>(cy) + 0.5f) * p_.cell);
                        const Eigen::Vector2f ml(cyl * m.x() - syl * m.y(), syl * m.x() + cyl * m.y());
                        const int off = rc::boxes::active_face(L_, ml);
                        if (off >= 0 and static_cast<size_t>(off) < L_.n_offsets())
                        {
                            {
                                // incidence: the ray direction against the face normal, both in
                                // the layout frame (offset%4 is lo.x, lo.y, hi.x, hi.y)
                                const float rx = cyl * ux - syl * uy, ry = syl * ux + cyl * uy;
                                const int side = off % 4;
                                const float nx = (side == 0) ? -1.f : (side == 2) ? 1.f : 0.f;
                                const float ny = (side == 1) ? -1.f : (side == 3) ? 1.f : 0.f;
                                const double cosi = std::abs(rx * nx + ry * ny);
                                const double rr = static_cast<double>(step) * p_.cell;
                                const double sv = std::max(1e-3, sigma_at_range(rr));
                                const double q = cosi * cosi * s0sq / (s0sq + sv * sv);
                                auto& best = faces_seen[off];
                                if (q > best) best = q;
                            }
                            const auto vit = vmap_.find({cx, cy});
                            const double smin = (vit == vmap_.end() or vit->second.w <= 0.0)
                                              ? std::numeric_limits<double>::infinity()
                                              : static_cast<double>(vit->second.smin);
                            const double rng = static_cast<double>(step) * p_.cell;
                            const double s_v = std::max(1e-3, sigma_at_range(rng));
                            if (patch_mode and not patches.empty())
                            {
                                // the same gain, credited to the PATCH it lands on and valued
                                // against that patch's own variance (below)
                                const int pi = nearest_patch(m, 2);
                                const double now = std::isfinite(smin) ? 1.0 / (sq_patch + smin * smin) : 0.0;
                                const double then = 1.0 / (sq_patch + std::min(smin, s_v) * std::min(smin, s_v));
                                if (pi >= 0 and then > now) dHp[pi] += then - now;
                            }
                            else
                            {
                            const double now = std::isfinite(smin) ? 1.0 / (s0sq + smin * smin) : 0.0;
                            const double then = 1.0 / (s0sq + std::min(smin, s_v) * std::min(smin, s_v));
                            if (then > now) dH[off] += then - now;
                            }
                        }
                    }
                    break;                                   // the beam stops here either way
                }
            }
            if (unknown_out) *unknown_out = unknown_seen;
            double nats = 0.0, raw = 0.0;
            for (const auto& [off, h] : dH)
            {
                const double var = static_cast<double>(L_.cov(off, off));
                if (var > 0.0 and std::isfinite(var)) nats += 0.5 * std::log1p(h * var);
                raw += h;
            }
            for (const auto& [pi, h] : dHp)
            {
                nats += 0.5 * std::log1p(h * var_patch(pi));
                raw += h;
            }
            last_dH_sum_ = static_cast<float>(raw);   // raw Fisher, for the predicted-vs-realised test
            // Weighted unexplained residual visible from here. Omitted in patch_mode because
            // unresolvable gauge-tilt misfit has no reachable zero and parks the robot in place.
            double mis = 0.0;
            if (not patch_mode)
            for (const auto& [off, q] : faces_seen)
            {
                const auto it = face_misfit.find(off);
                if (it != face_misfit.end()) mis += q * it->second;
            }
            last_misfit_nats_ = static_cast<float>(mis);
            return nats + mis;
        };

        // Under WS_EFE, evaluate all passable free cells on a 0.20 m stride so coverage, precision,
        // and misfit compete across the whole room rather than only at frontier clusters.
        std::vector<std::pair<int, int>> efe_cands;
        if (efe)
        {
            const int stride = std::max(1, static_cast<int>(std::lround(0.20f / p_.cell)));
            for (const auto& [k, dd] : dist)
                if (k.first % stride == 0 and k.second % stride == 0 and passable(k))
                    efe_cands.push_back(k);
        }

        std::pair<int, int> best{0, 0}; double best_score = 0.0; bool have = false;
        static const bool gprobe = std::getenv("WS_G_PROBE") != nullptr;
        int n_pos = 0, n_neg = 0;
        double best_prec = 0, best_cov = 0, best_mis = 0, best_cost = 0;
        for (const auto& k : (efe ? efe_cands : reps))
        {
            const int d = dist_a[idx(k.first, k.second)];
            if (d < 0) continue;
            // Ray-cast (stopping at first occupied cell so unreachable wall interiors are excluded)
            // and sum p_room over visible unknown cells.
            double unknown_w = 0.0;
            const int NB = 48;                      // bearings; a coarse scan is enough to rank
            for (int a = 0; a < NB; ++a)
            {
                const float th = 2.f * kPiF * static_cast<float>(a) / static_cast<float>(NB);
                const float ux = std::cos(th), uy = std::sin(th);
                for (int s = 1; s <= R; ++s)
                {
                    const int cx = k.first  + static_cast<int>(std::lround(ux * static_cast<float>(s)));
                    const int cy = k.second + static_cast<int>(std::lround(uy * static_cast<float>(s)));
                    if (is_occ(cx, cy)) break;      // the beam stops here
                    if (is_unknown(cx, cy)) unknown_w += static_cast<double>(p_room(cx, cy));
                }
            }
            // ── ONE OBJECTIVE, IN NATS, OR THE RATE HEURISTIC ──────────────────────────────
            // WS_EFE=1 scores the expected free energy of standing at v:
            //     G(v) = I_prec(v) [nats about the offsets]
            //          + unobserved_nats * m(v) [nats of coverage still owed]
            //          - lambda * d(v) [the price of getting there]
            // and the planner stops when no reachable viewpoint scores above zero. The relative
            // weight of coverage and precision is NOT a knob: the precision term is scaled by the
            // posterior var_k (large early, at its floor once a face is well seen) and the coverage
            // term by the unknown cells that remain (large early, zero when swept), so which one
            // dominates falls out of the belief.
            // `unobserved_nats` is the model's own coverage statement — mdl_cost charges one nat per
            // claimed-but-unswept cell, so sweeping one is worth exactly that.
            // ⚠ lambda IS THE ONE UNAVOIDABLE CONSTANT AND IT IS NOT A MODEL TERM. It is the price
            // of a metre of driving — the agent's preference over time, the pragmatic half of
            // expected free energy. No generative model of a room can supply it. Declared here in
            // nats/m with that name: one lap of the ladder (~36 m) costing about one box's
            // description length (4*log(span/s0) ~ 24 nats) puts it near 0.7.
            double score;
            if (efe)
            {
                int m_seen = 0;
                const double i_prec = info_nats(k, &m_seen);
                const double i_cov  = unknown_w;        // nats of coverage still owed, weighted
                // Under WS_PATCH, discount expected gain (not travel cost) by P_fit = Phi((-sdf - r) / sigma_patch),
                // so uncertain narrow slots are viewed from outside rather than targeted directly.
                double p_fit = 1.0;
                if (patch_mode and not patches.empty() and not gridsd.empty())
                {
                    const Eigen::Vector2f mv((static_cast<float>(k.first) + 0.5f) * p_.cell,
                                             (static_cast<float>(k.second) + 0.5f) * p_.cell);
                    int bi = -1; float bd = std::numeric_limits<float>::max();
                    for (size_t i = 0; i < patches.size(); ++i)
                    {
                        const float dd = (patches[i].m - mv).squaredNorm();
                        if (dd < bd) { bd = dd; bi = static_cast<int>(i); }
                    }
                    if (bi >= 0)
                    {
                        const double sg = std::max(static_cast<double>(p_.cell), std::sqrt(var_patch(bi)));
                        const double zf = (-static_cast<double>(model_sd(k)) - p_.body_radius) / sg;
                        p_fit = 0.5 * std::erfc(-zf * M_SQRT1_2);
                    }
                }
                score = p_fit * (i_prec + i_cov) - lambda * static_cast<double>(d) * p_.cell;
                last_info_nats_ = static_cast<float>(i_prec);
                if (score > 0.0) ++n_pos; else ++n_neg;
                if (score > best_score)
                { best_prec = i_prec - last_misfit_nats_; best_cov = i_cov;
                  best_mis = last_misfit_nats_; best_cost = lambda * static_cast<double>(d) * p_.cell; }
            }
            else
                score = unknown_w / (1.0 + static_cast<double>(d) * p_.cell);
            if (score > best_score)
            { best_score = score; best = k; have = true;
              last_gain_ = static_cast<int>(std::lround(unknown_w)); phase_ = Phase::Explore; }
        }
        // ── PHASE 2: REFINE THE WORST-KNOWN WALL ────────────────────────────────────────────
        // No frontier means coverage is finished, NOT that the layout is finished. Find the face
        // whose offset the data constrains least, then stand square to it at a workable range.
        if (efe and not have) { phase_ = Phase::Done; }   // max G(v) <= 0: nothing pays
        if (not efe and not have and not L_.empty())
        {
            phase_ = Phase::Refine;
            // Rank faces by posterior offset variance L_.cov(k,k) from refit() so Refine targets
            // the least-constrained offset (unknown entries default to room span^2).
            struct FaceInfo { Eigen::Vector2f mid{0.f,0.f}, nrm{0.f,0.f}; double var = 0.0; };
            std::vector<FaceInfo> faces;
            // An offset with no posterior entry is UNKNOWN, not well known: score it at the room's
            // own size, the weakest proper statement there is (and what refit's own prior uses).
            double span = 0.0;
            for (const auto& b : L_.boxes) span = std::max(span, static_cast<double>(b.width() + b.height()));
            const double var_unknown = std::max(1e-6, span * span);
            const bool have_cov = L_.cov.rows() == static_cast<long>(L_.n_offsets())
                              and L_.cov.cols() == static_cast<long>(L_.n_offsets());
            const auto var_of = [&](size_t k)
            {
                if (not have_cov) return var_unknown;
                const float v = L_.cov(static_cast<long>(k), static_cast<long>(k));
                if (not std::isfinite(v) or v <= 0.f) return var_unknown;
                return static_cast<double>(v);
            };
            // Walk the region boundary and attribute samples via active_face() so internal seams
            // and redundant coincident faces (which have H = 0) are never elected for refinement.
            struct Bucket { Eigen::Vector2f acc{0.f, 0.f}; Eigen::Vector2f nrm{0.f, 0.f}; int n = 0; };
            std::map<int, Bucket> buckets;
            for (size_t bi = 0; bi < L_.boxes.size(); ++bi)
            {
                const auto& b = L_.boxes[bi];
                if (not b.positive) continue;
                const Eigen::Vector2f corner[4] = {{b.lo.x(), b.lo.y()}, {b.hi.x(), b.lo.y()},
                                                   {b.hi.x(), b.hi.y()}, {b.lo.x(), b.hi.y()}};
                const Eigen::Vector2f nrm[4] = {{0.f,-1.f}, {1.f, 0.f}, {0.f, 1.f}, {-1.f, 0.f}};
                for (int e = 0; e < 4; ++e)
                {
                    const Eigen::Vector2f a = corner[e], z = corner[(e + 1) % 4];
                    const int ns = std::max(2, static_cast<int>((z - a).norm() / p_.cell) + 1);
                    for (int i = 0; i < ns; ++i)
                    {
                        const float t = static_cast<float>(i) / static_cast<float>(ns - 1);
                        const Eigen::Vector2f s = a + t * (z - a);
                        if (L_.inside(s + p_.cell * nrm[e])) continue;   // seam: the region goes on
                        const int off = rc::boxes::active_face(L_, s + 0.5f * p_.cell * nrm[e]);
                        if (off < 0 or static_cast<size_t>(off) >= L_.n_offsets()) continue;
                        auto& bk = buckets[off];
                        bk.acc += s; bk.nrm = nrm[e]; ++bk.n;
                    }
                }
            }
            // Filter out degenerate coincident offsets whose finite-difference SDF Jacobian is
            // < 1e-4 (matching refit()'s sensitivity test): Layout::sdf() takes min over boxes, so
            // a masked copy has zero sensitivity and cannot be improved from any viewpoint.
            std::vector<int> face_off;
            {
                rc::boxes::Layout T = L_;
                const float eps = 1e-3f;
                for (const auto& [off, bk] : buckets)
                {
                    if (bk.n <= 0) continue;
                    const Eigen::Vector2f mid = bk.acc / static_cast<float>(bk.n);
                    const Eigen::Vector2f probe = mid + 0.5f * p_.cell * bk.nrm;
                    const size_t k = static_cast<size_t>(off);
                    rc::boxes::Box& tb = T.boxes[k / 4];
                    float& o = (k % 4 == 0) ? tb.lo.x() : (k % 4 == 1) ? tb.lo.y()
                             : (k % 4 == 2) ? tb.hi.x() : tb.hi.y();
                    const float keep = o;
                    const float d0 = T.sdf(probe);
                    o += eps;
                    const float jk = (T.sdf(probe) - d0) / eps;
                    o = keep;
                    if (std::abs(jk) < 1e-4f) continue;          // the same test refit applies
                    faces.push_back({mid, bk.nrm, var_of(k)});
                    face_off.push_back(off);
                }
            }
            if (faces.empty()) { phase_ = Phase::Done; return out; }
            size_t worst = 0;
            for (size_t i = 1; i < faces.size(); ++i) if (faces[i].var > faces[worst].var) worst = i;
            worst_face_sigma_ = static_cast<float>(std::sqrt(faces[worst].var));
            static const bool probe = std::getenv("WS_IG_PROBE") != nullptr;
            if (probe)
            {
                rc::status::cprintf_err("[refine] %zu faces (of %zu offsets, cov %ld) worst=%zu var=%.4g "
                                     "mid=(%.2f,%.2f) nrm=(%+.0f,%+.0f) | vars:",
                             faces.size(), L_.n_offsets(), static_cast<long>(L_.cov.rows()), worst,
                             faces[worst].var, faces[worst].mid.x(), faces[worst].mid.y(),
                             faces[worst].nrm.x(), faces[worst].nrm.y());
                for (const auto& fc : faces) rc::status::cprintf_err(" %.3g", std::sqrt(fc.var));
                rc::status::cprintf_err(" | off:");
                for (const int o : face_off) rc::status::cprintf_err(" %d", o);
                rc::status::cprintf_err(" | cloudpts:");
                for (const int o : face_off)
                {
                    int n = 0;
                    for (const auto& q : cloud_) if (rc::boxes::active_face(L_, q.p) == o) ++n;
                    rc::status::cprintf_err(" %d", n);
                }
                rc::status::cprintf_err("\n");
            }

            // Stop non-EFE Refine once the reducible posterior std (1/sqrt(H)) falls to or below
            // the irreducible common-mode wall flatness sigma_flat. (EFE stops via max G(v) <= 0.)
            if (not efe and worst_face_sigma_ <= p_.sigma_flat) { phase_ = Phase::Done; return out; }

            // Pick a viewpoint square to the worst face within [0.7, 2.6] m, ranked by cosi / (1 + 0.25*d)
            // (or EFE G(v) > 0).
            // ⚠ Require is_inside so free cells leaked outside the walls are never chosen as viewpoints.
            std::pair<int, int> goal{0, 0}; double bestv = -1.0; bool gotv = false;
            for (const auto& [k, d] : dist)
            {
                if (not is_inside(k.first, k.second) or not passable(k)) continue;
                const Eigen::Vector2f m((static_cast<float>(k.first) + 0.5f) * p_.cell,
                                        (static_cast<float>(k.second) + 0.5f) * p_.cell);
                const Eigen::Vector2f ml(cyl * m.x() - syl * m.y(), syl * m.x() + cyl * m.y());
                const Eigen::Vector2f r = ml - faces[worst].mid;
                const float rng = r.norm();
                if (rng < 0.7f or rng > 2.6f) continue;
                const float cosi = std::abs(r.dot(faces[worst].nrm)) / std::max(1e-3f, rng);
                double v;
                if (efe)
                {
                    int m_seen = 0;
                    v = info_nats(k, &m_seen) + 1.0 * static_cast<double>(m_seen)
                      - lambda * static_cast<double>(d) * p_.cell;
                    // ★ Done is max_v G(v) <= 0: nothing reachable pays for the drive.
                    if (v <= 0.0) continue;
                }
                else
                    v = static_cast<double>(cosi) / (1.0 + 0.25 * static_cast<double>(d) * p_.cell);
                if (v > bestv) { bestv = v; goal = k; gotv = true; last_info_nats_ = static_cast<float>(v); }
            }
            if (not gotv) { phase_ = Phase::Done; return out; }
            best = goal; have = true; last_gain_ = 0;
        }
        if (gprobe)
        {
            double mis_tot = 0.0;
            for (const auto& [o, m] : face_misfit) mis_tot += m;
            // the coverage the model still OWES over the whole map, not just what the best
            // viewpoint would sweep: unknown cells weighted by p(room), and the claimed ones alone
            double owed = 0.0; int claimed_unswept = 0;
            for (int y = loy - 1; y <= hiy + 1; ++y)
                for (int x = lox - 1; x <= hix + 1; ++x)
                    if (is_unknown(x, y))
                    { owed += p_room(x, y); if (is_inside(x, y)) ++claimed_unswept; }
            rc::status::cprintf_err("[G] owed %.1f (claimed-unswept %d cells) | ", owed, claimed_unswept);
            rc::status::cprintf_err("[G] cands=%zu pos=%d neg=%d | best=(%.2f,%.2f) score=%.1f"
                                 " = prec %.1f + cov %.1f + misfit %.1f - cost %.1f"
                                 " | misfit total %.1f over %zu faces | phase=%s\n",
                         (efe ? efe_cands.size() : reps.size()), n_pos, n_neg,
                         (static_cast<float>(best.first) + 0.5f) * p_.cell,
                         (static_cast<float>(best.second) + 0.5f) * p_.cell,
                         best_score, best_prec, best_cov, best_mis, best_cost,
                         mis_tot, face_misfit.size(),
                         phase_ == Phase::Explore ? "explore" : phase_ == Phase::Refine ? "refine" : "done");
        }
        if (not have) { phase_ = Phase::Done; return out; }

        std::vector<std::pair<int, int>> rev;
        for (auto cur = best; cur != start; cur = parent[cur])
        {
            rev.push_back(cur);
            if (not parent.count(cur)) return out;      // unreachable; should not happen after BFS
        }
        // String-pull the 4-connected BFS path: extend each chord only while every sample at
        // 0.4-cell spacing is passable, so chords never cut across thin fins or walls.
        const auto seg_free = [&](const std::pair<int, int>& a, const std::pair<int, int>& b)
        {
            const float ax = static_cast<float>(a.first) + 0.5f, ay = static_cast<float>(a.second) + 0.5f;
            const float bx = static_cast<float>(b.first) + 0.5f, by = static_cast<float>(b.second) + 0.5f;
            const float dx = bx - ax, dy = by - ay;
            // sample at 0.4 of a cell: finer than the thinnest thing the grid can represent, so a
            // 2-cell fin cannot slip between two samples
            const int ns = std::max(1, static_cast<int>(std::ceil(std::max(std::abs(dx), std::abs(dy)) / 0.4f)));
            for (int k = 0; k <= ns; ++k)
            {
                const float t = static_cast<float>(k) / static_cast<float>(ns);
                const std::pair<int, int> c{static_cast<int>(std::floor(ax + t * dx)),
                                            static_cast<int>(std::floor(ay + t * dy))};
                if (not passable(c)) return false;
            }
            return true;
        };
        std::vector<std::pair<int, int>> fwd(rev.rbegin(), rev.rend());   // start-adjacent first
        std::pair<int, int> anchor = start;
        for (size_t i = 0; i < fwd.size(); ++i)
            if (i + 1 == fwd.size() or not seg_free(anchor, fwd[i + 1]))
            {
                out.emplace_back((static_cast<float>(fwd[i].first) + 0.5f) * p_.cell,
                                 (static_cast<float>(fwd[i].second) + 0.5f) * p_.cell);
                anchor = fwd[i];
            }
        const Eigen::Vector2f goal_m((static_cast<float>(best.first) + 0.5f) * p_.cell,
                                     (static_cast<float>(best.second) + 0.5f) * p_.cell);
        if (out.empty() or (out.back() - goal_m).norm() > 0.05f) out.emplace_back(goal_m);
        return out;
    }

    float Channel::reproject()
    {
        if (keys_.empty() or L_.empty()) return 0.f;
        const float gy = yaw_, cg = std::cos(-gy), sg = std::sin(-gy);
        const float cb = std::cos(gy), sb = std::sin(gy);
        double moved = 0.0; long n = 0;

        // 1. Re-register each keyframe against the CURRENT layout, starting from where it thought
        //    it was. The layout is the shared reference; this is what makes the poses mutually
        //    consistent instead of each one frozen at whatever the map looked like at the time.
        for (auto& kf : keys_)
        {
            const Eigen::Vector3f p_L(cg * kf.pose.x() - sg * kf.pose.y(),
                                      sg * kf.pose.x() + cg * kf.pose.y(),
                                      std::atan2(std::sin(kf.pose.z() - gy), std::cos(kf.pose.z() - gy)));
            rc::boxes::RegisterOptions ro;
            ro.map_var = p_.reg_map_var;   // a wall nobody has measured cannot pull the pose
            const auto rr = rc::boxes::register_scan(L_, kf.pts, p_L, p_.sensor_sigma, &ro);
            if (not rr.ok) continue;
            const Eigen::Vector3f np(cb * rr.pose.x() - sb * rr.pose.y(),
                                     sb * rr.pose.x() + cb * rr.pose.y(),
                                     std::atan2(std::sin(rr.pose.z() + gy), std::cos(rr.pose.z() + gy)));
            moved += (np.head<2>() - kf.pose.head<2>()).norm(); ++n;
            kf.pose = np;
            // The re-registered pose comes with its own covariance, in the LAYOUT frame — rotate it
            // into the map frame the keyframe lives in and keep it. This is the one place a past
            // frame's evidence can get BETTER: a keyframe re-registered against a sharper layout
            // has a tighter pose, so its returns legitimately carry more information than when they
            // were captured. Without it a revisit can never pay and the explorer has no reason to
            // look at a wall twice.
            if (rr.cov.allFinite())
            {
                Eigen::Matrix3f R3 = Eigen::Matrix3f::Identity();
                R3.topLeftCorner<2, 2>() = Eigen::Rotation2Df(gy).toRotationMatrix();
                kf.cov = R3 * rr.cov * R3.transpose();
            }
        }

        // 2. Rebuild the occupancy from the corrected poses. THIS is the step a counter-based map
        //    can never do: cells swept in error are simply not swept again.
        vmap_.clear(); free_.clear();
        for (const auto& kf : keys_)
        {
            const float c = std::cos(kf.pose.z()), s = std::sin(kf.pose.z());
            const Eigen::Vector2f o = kf.pose.head<2>();
            for (const auto& q : kf.pts)
            {
                // Compute pose sigma per point (matching observe()) so near returns are not charged
                // the scan's far-point lever arm.
                const float sg = point_sigma(kf.cov, c, s, q);
                if (not std::isfinite(sg)) continue;
                const float s0 = std::sqrt(sg * sg + p_.sensor_sigma * p_.sensor_sigma);
                const double w = 1.0 / (static_cast<double>(s0) * s0);
                const Eigen::Vector2f g(c * q.x() - s * q.y() + o.x(), s * q.x() + c * q.y() + o.y());
                auto& v = vmap_[{static_cast<int>(std::floor(g.x() / p_.cell)),
                                 static_cast<int>(std::floor(g.y() / p_.cell))}];
                v.acc += w * g.cast<double>(); v.w += w; v.smin = std::min(v.smin, sg);
                const Eigen::Vector2f d = g - o;
                const float len = d.norm();
                if (len < 1e-3f) continue;
                const Eigen::Vector2f u = d / len;
                for (float t = 0.f; t < len - p_.cell; t += 0.5f * p_.cell)
                {
                    const Eigen::Vector2f m = o + u * t;
                    ++free_[{static_cast<int>(std::floor(m.x() / p_.cell)),
                             static_cast<int>(std::floor(m.y() / p_.cell))}];
                }
            }
            ++free_[{static_cast<int>(std::floor(o.x() / p_.cell)),
                     static_cast<int>(std::floor(o.y() / p_.cell))}];
        }
        free_at_rebuild_ = free_.size();
        return n ? static_cast<float>(moved / static_cast<double>(n)) : 0.f;
    }

    void Channel::snap_coplanar()
    {
        // Cluster box faces separated by <= one grid cell to remove cover quantisation staircases.
        // ⚠ Use p_.cell (not measured wall residual) as the snap tolerance so a high residual
        // cannot collapse distinct walls together.
        if (L_.empty()) return;
        const float tol = p_.cell;
        auto snap_axis = [&](bool xaxis)
        {
            std::vector<float> vals;
            for (const auto& b : L_.boxes)
            { vals.push_back(xaxis ? b.lo.x() : b.lo.y()); vals.push_back(xaxis ? b.hi.x() : b.hi.y()); }
            std::sort(vals.begin(), vals.end());
            std::vector<float> reps;                      // cluster means, in order
            size_t i = 0;
            while (i < vals.size())
            {
                size_t j = i; double sum = 0.0;
                while (j < vals.size() and vals[j] - vals[i] <= tol) { sum += vals[j]; ++j; }
                reps.push_back(static_cast<float>(sum / static_cast<double>(j - i)));
                i = j;
            }
            const auto nearest = [&](float v)
            {
                float best = v, bd = std::numeric_limits<float>::max();
                for (float r : reps) { const float d = std::abs(r - v); if (d < bd) { bd = d; best = r; } }
                return bd <= tol ? best : v;
            };
            for (auto& b : L_.boxes)
            {
                if (xaxis) { b.lo.x() = nearest(b.lo.x()); b.hi.x() = nearest(b.hi.x()); }
                else       { b.lo.y() = nearest(b.lo.y()); b.hi.y() = nearest(b.hi.y()); }
            }
        };
        snap_axis(true);
        snap_axis(false);
        // A box that collapsed to zero width is gone — `width -> 0` IS the removal event.
        for (size_t k = L_.boxes.size(); k-- > 0;)
            if (not L_.boxes[k].valid()) L_.boxes.erase(L_.boxes.begin() + static_cast<long>(k));
        // Snapping makes previously-misaligned neighbours exactly coincident, so absorb any box
        // now contained in another.
        for (size_t a = L_.boxes.size(); a-- > 0;)
            for (size_t b = 0; b < L_.boxes.size(); ++b)
            {
                if (a == b or a >= L_.boxes.size()) continue;
                if (L_.boxes[b].lo.x() <= L_.boxes[a].lo.x() + 1e-4f and
                    L_.boxes[b].hi.x() >= L_.boxes[a].hi.x() - 1e-4f and
                    L_.boxes[b].lo.y() <= L_.boxes[a].lo.y() + 1e-4f and
                    L_.boxes[b].hi.y() >= L_.boxes[a].hi.y() - 1e-4f)
                { L_.boxes.erase(L_.boxes.begin() + static_cast<long>(a)); break; }
            }
    }

    bool Channel::rebuild_from_free()
    {
        if (free_.empty()) { if (std::getenv("WS_COVER_PROBE")) rc::status::cprintf_err("[cover]   skip: free empty\n"); return false; }
        // Recompute only when free_ has grown by >= 1% since last rebuild (or when L_ is empty).
        if (not L_.empty() and free_.size() < free_at_rebuild_ + free_at_rebuild_ / 100) { if (std::getenv("WS_COVER_PROBE")) rc::status::cprintf_err("[cover]   skip: throttled\n"); return false; }
        free_at_rebuild_ = free_.size();
        std::set<std::pair<int, int>> F;
        // Any cell swept by >= 1 beam counts as free. When cover_layout is true, pull-sample F on
        // the LAYOUT grid (not map grid) so greedy axis-aligned rectangles align with yaw_ rather
        // than staircasing and biasing the gauge toward yaw_ = 0.
        const bool cover_layout = p_.cover_layout;
        if (cover_layout)
        {
            const float cm = std::cos(yaw_), sm = std::sin(yaw_);          // layout -> map
            const float cl = std::cos(-yaw_), sl = std::sin(-yaw_);        // map -> layout
            int lx0 = std::numeric_limits<int>::max(), ly0 = lx0, lx1 = std::numeric_limits<int>::min(), ly1 = lx1;
            for (const auto& [k, n] : free_)
            {
                if (n < 1) continue;
                const Eigen::Vector2f m((static_cast<float>(k.first) + 0.5f) * p_.cell,
                                        (static_cast<float>(k.second) + 0.5f) * p_.cell);
                const Eigen::Vector2f q(cl * m.x() - sl * m.y(), sl * m.x() + cl * m.y());
                const int qx = static_cast<int>(std::floor(q.x() / p_.cell)), qy = static_cast<int>(std::floor(q.y() / p_.cell));
                lx0 = std::min(lx0, qx); lx1 = std::max(lx1, qx); ly0 = std::min(ly0, qy); ly1 = std::max(ly1, qy);
            }
            for (int qy = ly0 - 1; qy <= ly1 + 1; ++qy)
                for (int qx = lx0 - 1; qx <= lx1 + 1; ++qx)
                {
                    const Eigen::Vector2f q((static_cast<float>(qx) + 0.5f) * p_.cell,
                                            (static_cast<float>(qy) + 0.5f) * p_.cell);
                    const Eigen::Vector2f m(cm * q.x() - sm * q.y(), sm * q.x() + cm * q.y());
                    const auto it = free_.find({static_cast<int>(std::floor(m.x() / p_.cell)),
                                                static_cast<int>(std::floor(m.y() / p_.cell))});
                    if (it != free_.end() and it->second >= 1) F.insert({qx, qy});
                }
        }
        else
            for (const auto& [k, n] : free_) if (n >= 1) F.insert(k);
        if (F.size() < 12) { if (std::getenv("WS_COVER_PROBE")) rc::status::cprintf_err("[cover]   skip: F<12\n"); return false; }

        std::set<std::pair<int, int>> covered;
        std::vector<rc::boxes::Box> out;
        const auto is_free = [&](int x, int y) { return F.count({x, y}) > 0; };

        // Compute budget for the greedy rectangle loop (MDL stops boxes that do not pay for themselves).
        const int max_rects = std::max(1, p_.cover_max_rects);
        for (int iter = 0; iter < max_rects; ++iter)
        {
            // The largest free rectangle containing some UNCOVERED cell. Seeds are sampled rather
            // than exhaustive: the cover is greedy anyway, so an exact argmax buys nothing.
            long best_area = 0; rc::boxes::Box best; bool have = false;
            int tried = 0;
            for (const auto& s : F)
            {
                if (covered.count(s)) continue;
                if (++tried > 1200) break;
                int x0 = s.first, x1 = s.first, y0 = s.second, y1 = s.second;
                bool moved = true;
                while (moved)
                {
                    moved = false;
                    bool ok = true;
                    for (int x = x0; x <= x1 and ok; ++x) ok = is_free(x, y1 + 1);
                    if (ok) { ++y1; moved = true; }
                    ok = true;
                    for (int x = x0; x <= x1 and ok; ++x) ok = is_free(x, y0 - 1);
                    if (ok) { --y0; moved = true; }
                    ok = true;
                    for (int y = y0; y <= y1 and ok; ++y) ok = is_free(x1 + 1, y);
                    if (ok) { ++x1; moved = true; }
                    ok = true;
                    for (int y = y0; y <= y1 and ok; ++y) ok = is_free(x0 - 1, y);
                    if (ok) { --x0; moved = true; }
                }
                long gain = 0;
                for (int x = x0; x <= x1; ++x)
                    for (int y = y0; y <= y1; ++y) if (not covered.count({x, y})) ++gain;
                if (gain > best_area)
                {
                    best_area = gain; have = true;
                    best.lo = {static_cast<float>(x0) * p_.cell, static_cast<float>(y0) * p_.cell};
                    best.hi = {static_cast<float>(x1 + 1) * p_.cell, static_cast<float>(y1 + 1) * p_.cell};
                }
            }
            if (not have) break;
            // MDL: a box costs four offsets at the Occam precision log(span/sigma). It must explain
            // more cells than that many nats. Same currency as grow(); no new constant.
            const float sig = std::sqrt(p_.sensor_sigma * p_.sensor_sigma + p_.sigma_flat * p_.sigma_flat);
            const float span = std::max(1.f, best.width() + best.height());
            const float code = 4.f * std::log(span / sig);
            if (static_cast<float>(best_area) < code and not out.empty()) break;
            out.push_back(best);
            for (int x = static_cast<int>(std::floor(best.lo.x() / p_.cell));
                 x < static_cast<int>(std::floor(best.hi.x() / p_.cell)); ++x)
                for (int y = static_cast<int>(std::floor(best.lo.y() / p_.cell));
                     y < static_cast<int>(std::floor(best.hi.y() / p_.cell)); ++y)
                    covered.insert({x, y});
        }
        if (out.empty()) { if (std::getenv("WS_COVER_PROBE")) rc::status::cprintf_err("[cover]   skip: no rectangles\n"); return false; }

        // Lossless merge: replace any pair of boxes by their bounding box iff it contains no
        // non-free cell (identical region, shorter description), then drop boxes wholly inside another.
        for (bool again = true; again; )
        {
            again = false;
            for (size_t i = 0; i < out.size() and not again; ++i)
                for (size_t j = i + 1; j < out.size() and not again; ++j)
                {
                    rc::boxes::Box u;
                    u.lo = out[i].lo.cwiseMin(out[j].lo);
                    u.hi = out[i].hi.cwiseMax(out[j].hi);
                    bool all_free = true;
                    for (int x = static_cast<int>(std::floor(u.lo.x() / p_.cell));
                         x < static_cast<int>(std::floor(u.hi.x() / p_.cell)) and all_free; ++x)
                        for (int y = static_cast<int>(std::floor(u.lo.y() / p_.cell));
                             y < static_cast<int>(std::floor(u.hi.y() / p_.cell)) and all_free; ++y)
                            if (not is_free(x, y)) all_free = false;
                    if (not all_free) continue;
                    out[i] = u;
                    out.erase(out.begin() + static_cast<long>(j));
                    again = true;
                }
        }
        // A box wholly inside another contributes nothing but vertices.
        for (size_t i = out.size(); i-- > 0;)
            for (size_t j = 0; j < out.size(); ++j)
            {
                if (i == j) continue;
                if (out[j].lo.x() <= out[i].lo.x() + 1e-4f and out[j].hi.x() >= out[i].hi.x() - 1e-4f and
                    out[j].lo.y() <= out[i].lo.y() + 1e-4f and out[j].hi.y() >= out[i].hi.y() - 1e-4f)
                { out.erase(out.begin() + static_cast<long>(i)); break; }
            }

        // Transform valid boxes into the layout frame (connectivity is enforced by the adoption judge below).
        // (under WS_COVER_LAYOUT the rectangles are already in the layout frame: identity)
        const float cy = cover_layout ? 1.f : std::cos(-yaw_), sy = cover_layout ? 0.f : std::sin(-yaw_);
        rc::boxes::Layout N;
        for (const auto& b : out)
        {
            const Eigen::Vector2f a(cy * b.lo.x() - sy * b.lo.y(), sy * b.lo.x() + cy * b.lo.y());
            const Eigen::Vector2f d(cy * b.hi.x() - sy * b.hi.y(), sy * b.hi.x() + cy * b.hi.y());
            rc::boxes::Box t; t.lo = a.cwiseMin(d); t.hi = a.cwiseMax(d);
            if (not t.valid()) continue;
            N.boxes.push_back(t);
        }
        if (N.boxes.empty()) { if (std::getenv("WS_COVER_PROBE")) rc::status::cprintf_err("[cover]   skip: no boxes in layout frame\n"); return false; }

        // Single writer: the cover proposes a complete rival candidate N and adopts it only if
        // mdl_cost improves over the refitted incumbent, preventing cover-vs-simplify oscillation.
        rc::boxes::GrowParams gp;
        gp.sensor_sigma = p_.sensor_sigma; gp.sigma_flat = p_.sigma_flat; gp.free_force = p_.free_force;
        gp.cell = p_.cell; gp.min_cluster = p_.min_cluster;
        fuse();
        if (cloud_.empty()) { if (std::getenv("WS_COVER_PROBE")) rc::status::cprintf_err("[cover]   skip: cloud empty\n"); return false; }
        std::set<std::pair<int, int>> flc;
        {
            const float cyc = std::cos(-yaw_), syc = std::sin(-yaw_);
            for (const auto& [k, nn] : free_)
            {
                if (nn < 1) continue;
                const Eigen::Vector2f m((static_cast<float>(k.first) + 0.5f) * p_.cell,
                                        (static_cast<float>(k.second) + 0.5f) * p_.cell);
                const Eigen::Vector2f q(cyc * m.x() - syc * m.y(), syc * m.x() + cyc * m.y());
                flc.insert({static_cast<int>(std::floor(q.x() / p_.cell)),
                            static_cast<int>(std::floor(q.y() / p_.cell))});
            }
        }
        // Candidate must be a complete rival layout (not incumbent + new boxes) so mdl_cost compares
        // two complete descriptions of the same evidence.
        if (std::getenv("WS_COVER_PROBE"))
        {
            // is the FREE SET itself connected (4-connectivity on its own grid)?
            std::set<std::pair<int, int>> todo = F;
            int fcomp = 0; size_t biggest = 0;
            while (not todo.empty())
            {
                ++fcomp; size_t sz = 0;
                std::vector<std::pair<int, int>> st{*todo.begin()}; todo.erase(todo.begin());
                while (not st.empty())
                {
                    const auto [ci, cj] = st.back(); st.pop_back(); ++sz;
                    const std::pair<int, int> nb[4] = {{ci + 1, cj}, {ci - 1, cj}, {ci, cj + 1}, {ci, cj - 1}};
                    for (const auto& n : nb)
                    { const auto it = todo.find(n); if (it != todo.end()) { todo.erase(it); st.push_back(n); } }
                }
                biggest = std::max(biggest, sz);
            }
            rc::status::cprintf_err("[cover]   free cells %zu in %d component(s), biggest %zu; cover rectangles %zu\n",
                         F.size(), fcomp, biggest, out.size());
            // how much of the free set the rectangles actually cover, and where the remainder is
            size_t unc = 0; Eigen::Vector2f ulo(1e9f, 1e9f), uhi(-1e9f, -1e9f);
            for (const auto& c : F)
            {
                const Eigen::Vector2f m((static_cast<float>(c.first) + 0.5f) * p_.cell, (static_cast<float>(c.second) + 0.5f) * p_.cell);
                bool covered = false;
                for (const auto& b : out) if (b.contains(m)) { covered = true; break; }
                if (not covered) { ++unc; ulo = ulo.cwiseMin(m); uhi = uhi.cwiseMax(m); }
            }
            rc::status::cprintf_err("[cover]   uncovered free cells %zu (%.1f%%) bbox x[%.2f,%.2f] y[%.2f,%.2f]\n",
                         unc, 100.0 * static_cast<double>(unc) / static_cast<double>(std::max<size_t>(1, F.size())),
                         ulo.x(), uhi.x(), ulo.y(), uhi.y());
            const rc::boxes::Layout save = L_; L_ = N;
            rc::status::cprintf_err("[comp] f=%llu cover as BUILT: %d components, %zu boxes\n",
                         static_cast<unsigned long long>(frames_), components(), N.boxes.size());
            L_ = save;
        }
        rc::boxes::Layout cand = N;
        if (std::getenv("WS_ADOPT_PROBE") and not L_.empty())
        {
            rc::boxes::Layout k2 = L_, c2 = cand;
            rc::boxes::refit(k2, cloud_, gp, 3); rc::boxes::refit(c2, cloud_, gp, 3);
            rc::status::cprintf_err("[adopt] keep=%zu boxes cost=%.0f | cand=%zu boxes cost=%.0f | %s\n",
                         k2.boxes.size(), rc::boxes::mdl_cost(k2, cloud_, gp, &flc),
                         c2.boxes.size(), rc::boxes::mdl_cost(c2, cloud_, gp, &flc),
                         rc::boxes::mdl_cost(c2, cloud_, gp, &flc) < rc::boxes::mdl_cost(k2, cloud_, gp, &flc)
                            ? "ADOPT" : "reject");
        }
        if (not L_.empty())
        {
            rc::boxes::Layout keep = L_;
            rc::boxes::refit(keep, cloud_, gp, 3);
            rc::boxes::refit(cand, cloud_, gp, 3);
            // Connectivity invariant: a room is a single connected region (Layout::polygon() traces
            // only one loop). When connected is true, refuse candidates that increase component count
            // above max(1, keep_components); when connected_price is true, charge 4*log(span/s0)
            // nats per extra component instead.
            const auto region_price = [&](const rc::boxes::Layout& L)
            {
                const int c = layout_components(L);
                if (c <= 1) return 0.0;
                double span = 1.0;
                for (const auto& b : L.boxes) span = std::max(span, static_cast<double>(b.width() + b.height()));
                const double s0 = std::sqrt(static_cast<double>(p_.sensor_sigma) * p_.sensor_sigma
                                          + static_cast<double>(p_.sigma_flat) * p_.sigma_flat);
                return static_cast<double>(c - 1) * 4.0 * std::log(span / s0);
            };
            const bool want_connected = p_.connected;
            const int keep_components = layout_components(keep);
            if (want_connected and layout_components(cand) > std::max(1, keep_components))
            {
                if (std::getenv("WS_COVER_PROBE"))
                    rc::status::cprintf_err("[cover]   REJECT cand: %d components vs incumbent %d (a room is one region)\n",
                                 layout_components(cand), keep_components);
                L_ = keep; return false;
            }
            const double cand_cost = static_cast<double>(rc::boxes::mdl_cost(cand, cloud_, gp, &flc))
                                   + (p_.connected_price ? region_price(cand) : 0.0);
            const double keep_cost = static_cast<double>(rc::boxes::mdl_cost(keep, cloud_, gp, &flc))
                                   + (p_.connected_price ? region_price(keep) : 0.0);
            if (cand_cost >= keep_cost)
            {
                if (std::getenv("WS_COVER_PROBE"))
                {
                    Eigen::Vector2f clo(1e9f, 1e9f), chi(-1e9f, -1e9f);
                    for (const auto& b : cand.boxes) { clo = clo.cwiseMin(b.lo); chi = chi.cwiseMax(b.hi); }
                    rc::status::cprintf_err("[cover]   REJECT cand %zu boxes x[%.2f,%.2f] y[%.2f,%.2f] cost %.0f vs keep %zu boxes cost %.0f\n",
                                 cand.boxes.size(), clo.x(), chi.x(), clo.y(), chi.y(),
                                 rc::boxes::mdl_cost(cand, cloud_, gp, &flc), keep.boxes.size(),
                                 rc::boxes::mdl_cost(keep, cloud_, gp, &flc));
                }
                L_ = keep; return false;
            }          // the proposal does not pay — nothing is written
        }
        // ⚠ Reset gauge votes upon adopting the first cover so votes collected against the biased
        // provisional single-scan hull do not persist in the accumulator.
        if (not adopted_once_)
        {
            adopted_once_ = true;
            yaw4_cos_ = 0.0; yaw4_sin_ = 0.0; yaw_votes_ = 0;
        }
        L_ = cand;
        if (std::getenv("WS_COVER_PROBE")) rc::status::cprintf_err("[comp] f=%llu just ADOPTED: %d components, %zu boxes\n", static_cast<unsigned long long>(frames_), components(), L_.boxes.size());
        // The reference the evidence was registered against has just changed, so the evidence is
        // re-registered against it and rebuilt. Without this the adoption drags the pose instead
        // of the pose following the map.
        if (keys_.size() >= 4) reproject();
        // Merge across the whole layout, older boxes included: a new box often completes a
        // rectangle an older one only had part of.
        {
            const float cyb = std::cos(yaw_), syb = std::sin(yaw_);
            for (bool again = true; again; )
            {
                again = false;
                for (size_t i = 0; i < L_.boxes.size() and not again; ++i)
                    for (size_t j = i + 1; j < L_.boxes.size() and not again; ++j)
                    {
                        if (not L_.boxes[i].positive or not L_.boxes[j].positive) continue;
                        rc::boxes::Box u;
                        u.lo = L_.boxes[i].lo.cwiseMin(L_.boxes[j].lo);
                        u.hi = L_.boxes[i].hi.cwiseMax(L_.boxes[j].hi);
                        bool all_free = true;
                        for (float x = u.lo.x() + 0.5f * p_.cell; x < u.hi.x() and all_free; x += p_.cell)
                            for (float y = u.lo.y() + 0.5f * p_.cell; y < u.hi.y() and all_free; y += p_.cell)
                            {
                                // F is on the LAYOUT grid under WS_COVER_LAYOUT, so the union's own
                                // (layout) coordinates index it directly; otherwise rotate to the map
                                const Eigen::Vector2f mp = cover_layout ? Eigen::Vector2f(x, y)
                                                         : Eigen::Vector2f(cyb * x - syb * y, syb * x + cyb * y);
                                if (not is_free(static_cast<int>(std::floor(mp.x() / p_.cell)),
                                                static_cast<int>(std::floor(mp.y() / p_.cell)))) all_free = false;
                            }
                        if (not all_free) continue;
                        L_.boxes[i] = u;
                        L_.boxes.erase(L_.boxes.begin() + static_cast<long>(j));
                        again = true;
                    }
            }
        }
        // ⚠ Do not reset L_.cov here; refit() maintains the posterior variance.
        return true;
    }

    // WS_COVER_PROBE: how many CONNECTED COMPONENTS the layout's union has. Layout::polygon()
    // traces ONE closed loop from the lowest-left inside cell, so anything beyond the first
    // component is silently dropped at publication. Same arrangement grid polygon() itself uses.
    // Connected components of a layout's region, on the grid its own box edges induce. Used by the
    // trial-adoption judge and by the published-polygon check below.
    static int layout_components(const rc::boxes::Layout& L_)   // (declared above)
    {
        if (L_.empty()) return 0;
        std::vector<float> xs, ys;
        for (const auto& b : L_.boxes)
        { xs.push_back(b.lo.x()); xs.push_back(b.hi.x()); ys.push_back(b.lo.y()); ys.push_back(b.hi.y()); }
        std::sort(xs.begin(), xs.end()); xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
        std::sort(ys.begin(), ys.end()); ys.erase(std::unique(ys.begin(), ys.end()), ys.end());
        const int nx = static_cast<int>(xs.size()) - 1, ny = static_cast<int>(ys.size()) - 1;
        if (nx < 1 or ny < 1) return 0;
        const auto in_cell = [&](int i, int j)
        {
            if (i < 0 or j < 0 or i >= nx or j >= ny) return false;
            return L_.inside({0.5f * (xs[static_cast<size_t>(i)] + xs[static_cast<size_t>(i + 1)]),
                              0.5f * (ys[static_cast<size_t>(j)] + ys[static_cast<size_t>(j + 1)])});
        };
        std::vector<char> seen(static_cast<size_t>(nx) * static_cast<size_t>(ny), 0);
        int comps = 0;
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i)
            {
                if (seen[static_cast<size_t>(j) * nx + i] or not in_cell(i, j)) continue;
                ++comps;
                std::vector<std::pair<int, int>> st{{i, j}};
                seen[static_cast<size_t>(j) * nx + i] = 1;
                while (not st.empty())
                {
                    const auto [ci, cj] = st.back(); st.pop_back();
                    const std::pair<int, int> nb[4] = {{ci + 1, cj}, {ci - 1, cj}, {ci, cj + 1}, {ci, cj - 1}};
                    for (const auto& [ni, nj] : nb)
                        if (in_cell(ni, nj) and not seen[static_cast<size_t>(nj) * nx + ni])
                        { seen[static_cast<size_t>(nj) * nx + ni] = 1; st.push_back({ni, nj}); }
                }
            }
        return comps;
    }

    int Channel::components() const { return layout_components(L_); }

    std::vector<Eigen::Vector2f> Channel::polygon() const
    {
        if (L_.empty()) return {};
        // ⚠ Layout::polygon() traces only one closed loop from the lowest-left inside cell; warn
        // if multiple components exist because extra components are omitted from the published polygon.
        if (const int nc = layout_components(L_); nc > 1)
        {
            static int warned = 0;
            if (warned < 20)
            {
                ++warned;
                rc::status::cprintf_err("[boxes] ⚠ layout has %d components — polygon() publishes ONE of them "
                                     "(%zu boxes). The published room is missing area.\n", nc, L_.boxes.size());
            }
        }
        const float cy = std::cos(yaw_), sy = std::sin(yaw_);
        std::vector<Eigen::Vector2f> out;
        for (const auto& v : L_.polygon())
            out.emplace_back(cy * v.x() - sy * v.y(), sy * v.x() + cy * v.y());
        return out;
    }

    // Maximum-likelihood gauge fit: golden-section search over ±1 deg rotating fused returns
    // about their centroid c to minimize mdl_cost, then shift boxes by R(-yaw-d)c - R(-yaw)c so
    // the layout rotates about c while staying axis-aligned.
    float Channel::fit_gauge_ml(const rc::boxes::GrowParams& gp)
    {
        if (L_.empty() or vmap_.empty()) return 0.f;
        std::vector<Eigen::Vector2f> m;  std::vector<float> sg;
        m.reserve(vmap_.size()); sg.reserve(vmap_.size());
        Eigen::Vector2d acc(0.0, 0.0);
        for (const auto& [k, v] : vmap_)
        {
            if (v.w <= 0.0) continue;
            const Eigen::Vector2f q(static_cast<float>(v.acc.x() / v.w), static_cast<float>(v.acc.y() / v.w));
            m.push_back(q); sg.push_back(v.smin); acc += q.cast<double>();
        }
        if (m.size() < static_cast<size_t>(gp.min_cluster)) return 0.f;
        const Eigen::Vector2f c = (acc / static_cast<double>(m.size())).cast<float>();
        const float cy = std::cos(-yaw_), sy = std::sin(-yaw_);
        std::vector<rc::boxes::CloudPoint> pts(m.size());
        // ⚠ Set gp_ml.cell = 1e-3f so mdl_cost() does not re-voxelise already-condensed vmap_
        // centroids onto the layout grid (which creates a spurious minimum at yaw_ + d = 0).
        rc::boxes::GrowParams gp_ml = gp;
        gp_ml.cell = 1e-3f;
        const auto cost = [&](double d) -> double
        {
            const float cd = static_cast<float>(std::cos(-d)), sd = static_cast<float>(std::sin(-d));
            for (size_t i = 0; i < m.size(); ++i)
            {
                const Eigen::Vector2f r = m[i] - c;
                const Eigen::Vector2f w(c.x() + cd * r.x() - sd * r.y(), c.y() + sd * r.x() + cd * r.y());
                pts[i] = {Eigen::Vector2f(cy * w.x() - sy * w.y(), sy * w.x() + cy * w.y()), sg[i]};
            }
            return static_cast<double>(rc::boxes::mdl_cost(L_, pts, gp_ml, nullptr));
        };
        const double half = M_PI / 180.0;          // one degree either side
        const double gr = 0.5 * (std::sqrt(5.0) - 1.0);
        double a = -half, b = half;
        double x1 = b - gr * (b - a), x2 = a + gr * (b - a);
        double f1 = cost(x1), f2 = cost(x2);
        for (int it = 0; it < 20; ++it)
        {
            if (f1 < f2) { b = x2; x2 = x1; f2 = f1; x1 = b - gr * (b - a); f1 = cost(x1); }
            else         { a = x1; x1 = x2; f1 = f2; x2 = a + gr * (b - a); f2 = cost(x2); }
        }
        const double d = 0.5 * (a + b);
        const double f0 = cost(0.0), fd = cost(d);
        if (const char* pr = std::getenv("WS_GAUGE_PROFILE"))
        {
            static int calls = 0;
            if (++calls == std::atoi(pr))
            {
                rc::status::cprintf_err("[gauge-profile] frame=%llu yaw=%+.3f |", static_cast<unsigned long long>(frames_), yaw_ * 180.0 / M_PI);
                for (double dd = -2.0; dd <= 2.001; dd += 0.25)
                    rc::status::cprintf_err(" %+.2f:%.1f", yaw_ * 180.0 / M_PI + dd, cost(dd * M_PI / 180.0) - f0);
                rc::status::cprintf_err("\n");
            }
        }
        static const bool probe = std::getenv("WS_GAUGE_PROBE") != nullptr;
        if (probe)
            rc::status::cprintf_err("[gauge] yaw=%+.3f deg  best d=%+.3f deg  cost %.1f -> %.1f\n",
                         yaw_ * 180.0 / M_PI, d * 180.0 / M_PI, f0, fd);
        if (not (fd < f0)) return 0.f;             // the incumbent frame explains the returns best
        const float yo = yaw_, yn = yaw_ + static_cast<float>(d);
        const Eigen::Vector2f t(std::cos(-yn) * c.x() - std::sin(-yn) * c.y() - (std::cos(-yo) * c.x() - std::sin(-yo) * c.y()),
                                std::sin(-yn) * c.x() + std::cos(-yn) * c.y() - (std::sin(-yo) * c.x() + std::cos(-yo) * c.y()));
        for (auto& bx : L_.boxes) { bx.lo += t; bx.hi += t; }
        yaw_ = yn;
        return static_cast<float>(d);
    }

    void Channel::fuse()
    {
        // The evidence is FUSED, never appended. A capped accumulator stops taking data partway
        // through the run, so the map is decided by the earliest and worst-registered frames and no
        // later view can correct them. Fusing per cell by information weight keeps every frame and
        // bounds the set by the ROOM's size rather than the session's length.
        // Sigma kept is the best SINGLE look at the cell, never the fused one: repeated views of a
        // wall are correlated, and claiming sqrt(N) precision from them is the same error as
        // [[wall-factor-5000x-too-weak]].
        const float cy = std::cos(-yaw_), sy = std::sin(-yaw_);
        cloud_.clear();
        cloud_.reserve(vmap_.size());
        for (const auto& [k, v] : vmap_)
        {
            if (v.w <= 0.0) continue;
            const Eigen::Vector2f m(static_cast<float>(v.acc.x() / v.w),
                                    static_cast<float>(v.acc.y() / v.w));
            cloud_.push_back({Eigen::Vector2f(cy * m.x() - sy * m.y(), sy * m.x() + cy * m.y()), v.smin});
        }
    }

    void Channel::open_csv(const std::string& path)
    {
        csv_.open(path, std::ios::out | std::ios::trunc);
        if (not csv_.is_open()) return;
        // ⚠ imbue the CLASSIC locale. These machines run LANG=es_ES.UTF-8, where the decimal
        // separator is a COMMA; a data file written under it cannot be read back by from_chars
        // and — worse — is silently truncated by any strtof-based reader. See CLAUDE.md.
        csv_.imbue(std::locale::classic());
        // bw,bh: first box width/height in layout frame (axis-aligned).
        // w,h: map-frame polygon bounding box (differs from bw,bh whenever yaw_ != 0).
        csv_ << "frame,boxes,verts,w,h,bw,bh,rms,proposed,admitted,removed,last_dL,cells,sigma_pose,yaw_deg,votes,frac_out,frac_in,rms_core\n";
    }

    bool Channel::step()
    {
        if (not p_.enabled) return false;
        if (L_.empty() and yaw_votes_ <= 0) return false;   // no frame yet ⇒ nothing to build in
        if (p_.every_frames <= 0 or frames_ % static_cast<std::uint64_t>(p_.every_frames) != 0) return false;

        rc::boxes::GrowParams gp;
        gp.sensor_sigma = p_.sensor_sigma;
        gp.free_force   = p_.free_force;
        gp.sigma_flat   = p_.sigma_flat;
        gp.cell         = p_.cell;
        gp.min_cluster  = p_.min_cluster;

        // Adopt voted gauge: circular mean on quadrupled angle, snapped to the quarter-turn nearest
        // the incumbent yaw_ to keep the polygon continuous. Freeze voting once a cover exists when
        // WS_GAUGE_FREEZE or gauge_ml is enabled (to avoid registration-vs-vote positive feedback).
        const bool gauge_freeze = std::getenv("WS_GAUGE_FREEZE") != nullptr   // bench-only experiment
                               or p_.gauge_ml;                                // ML owns the gauge then
        if (yaw_votes_ > 0 and (yaw4_cos_ != 0.0 or yaw4_sin_ != 0.0)
            and not (gauge_freeze and adopted_once_ and not L_.empty()))
        {
            const double a = std::atan2(yaw4_sin_, yaw4_cos_) / 4.0;
            const double q = M_PI / 2.0;
            const double k = std::round((static_cast<double>(yaw_) - a) / q);
            yaw_ = static_cast<float>(a + k * q);
        }

        // Extend the free-space cover only during Explore; after Explore ends, consolidate via
        // refit/simplify without re-fragmenting the layout.
        // ⚠ Evaluate rebuild_from_free() before combining with have_cover_ (short-circuiting
        // `have_cover_ or rebuild_from_free()` would skip every subsequent rebuild).
        static const bool cover_probe = std::getenv("WS_COVER_PROBE") != nullptr;
        if (cover_probe)
        {
            Eigen::Vector2f flo(1e9f, 1e9f), fhi(-1e9f, -1e9f);
            for (const auto& [k, n] : free_)
            {
                if (n < 1) continue;
                const Eigen::Vector2f m((static_cast<float>(k.first) + 0.5f) * p_.cell, (static_cast<float>(k.second) + 0.5f) * p_.cell);
                flo = flo.cwiseMin(m); fhi = fhi.cwiseMax(m);
            }
            Eigen::Vector2f blo(1e9f, 1e9f), bhi(-1e9f, -1e9f);
            for (const auto& b : L_.boxes) { blo = blo.cwiseMin(b.lo); bhi = bhi.cwiseMax(b.hi); }
            rc::status::cprintf_err("[cover] f=%llu phase=%s cover=%d free=%zu (at_rebuild %zu) freebox x[%.2f,%.2f] y[%.2f,%.2f] | boxes=%zu layoutbox x[%.2f,%.2f] y[%.2f,%.2f]\n",
                         static_cast<unsigned long long>(frames_), phase_name(), have_cover_ ? 1 : 0,
                         free_.size(), free_at_rebuild_, flo.x(), fhi.x(), flo.y(), fhi.y(),
                         L_.boxes.size(), blo.x(), bhi.x(), blo.y(), bhi.y());
        }
        const bool extended = (phase_ == Phase::Explore) ? rebuild_from_free() : false;
        if (have_cover_ or extended)
        {
            have_cover_ = true;
            // Reproject periodically (unconditional on adoption) to pull early pre-layout keyframes
            // into agreement with the current layout.
            if (keys_.size() >= 4 and (structure_steps_++ % 3) == 0) reproject();
            fuse();
            refresh_free_keys();
            if (not cloud_.empty()) rms_ = rc::boxes::refit(L_, cloud_, gp, 10, &free_keys_);
            if (p_.gauge_ml and not cloud_.empty() and std::abs(fit_gauge_ml(gp)) > 0.f)
            {
                fuse();
                refresh_free_keys();
                rms_ = rc::boxes::refit(L_, cloud_, gp, 10, &free_keys_);
            }
            if (std::getenv("WS_CLOUD_PROBE") and not cloud_.empty())
            {
                // Histogram the fused returns along x. A 6 m room drives 6 m of wall; if the cloud
                // spans more, the extra is GHOST WALLS written by a drifting pose, and any layout
                // that fits it will be that wide too.
                std::map<int, int> hx;
                float lo = 1e9f, hi = -1e9f;
                for (const auto& q : cloud_)
                { hx[static_cast<int>(std::floor(q.p.x() / 0.25f))]++; lo = std::min(lo, q.p.x()); hi = std::max(hi, q.p.x()); }
                rc::status::cprintf_err("[cloud] x span %.2f m (%.2f..%.2f)  peaks:", hi - lo, lo, hi);
                for (const auto& [b, n] : hx) if (n > 30) rc::status::cprintf_err(" %.2f(%d)", b * 0.25f, n);
                rc::status::cprintf_err("\n");
            }
        if (std::getenv("WS_COVER_PROBE")) rc::status::cprintf_err("[comp] f=%llu after refit/gauge: %d components, %zu boxes\n", static_cast<unsigned long long>(frames_), components(), L_.boxes.size());
            snap_coplanar();
        if (std::getenv("WS_COVER_PROBE")) rc::status::cprintf_err("[comp] f=%llu after snap_coplanar: %d components, %zu boxes\n", static_cast<unsigned long long>(frames_), components(), L_.boxes.size());

            if (std::getenv("WS_BOXES_NOSIMP") == nullptr)
                simplify();      // measure the complexity, then force it down
        if (std::getenv("WS_COVER_PROBE")) rc::status::cprintf_err("[comp] f=%llu after simplify: %d components, %zu boxes\n", static_cast<unsigned long long>(frames_), components(), L_.boxes.size());

            return true;
        }

        // ── BORN IN THE VOTED FRAME, FROM THE FUSED CLOUD ───────────────────────────────────
        // The smallest hypothesis: one box, the interval hull of everything seen so far, taken at
        // a quantile so a handful of stray returns cannot inflate it. Manhattan, closed and simply
        // connected by construction — there is no shape to validate.
        if (L_.empty())
        {
            fuse();
            if (cloud_.size() < static_cast<std::size_t>(gp.min_cluster)) return false;
            // ── SEED FROM FREE SPACE, NOT FROM THE HULL ─────────────────────────────────────
            if (have_cell_)
            {
                const rc::boxes::Box fb = grow_free_box(last_cell_);
                if (fb.valid() and fb.width() > 3.f * p_.cell and fb.height() > 3.f * p_.cell)
                {
                    const float cy = std::cos(-yaw_), sy = std::sin(-yaw_);
                    const Eigen::Vector2f c1(cy * fb.lo.x() - sy * fb.lo.y(), sy * fb.lo.x() + cy * fb.lo.y());
                    const Eigen::Vector2f c2(cy * fb.hi.x() - sy * fb.hi.y(), sy * fb.hi.x() + cy * fb.hi.y());
                    rc::boxes::Box b;
                    b.lo = c1.cwiseMin(c2); b.hi = c1.cwiseMax(c2);
                    L_.boxes.push_back(b);
                    L_.cov = Eigen::MatrixXf::Identity(4, 4) * seed_offset_var(b, p_.sigma_flat, p_.seed_prior_span);
                    return true;
                }
            }
            std::vector<float> xs, ys;
            xs.reserve(cloud_.size()); ys.reserve(cloud_.size());
            for (const auto& q : cloud_) { xs.push_back(q.p.x()); ys.push_back(q.p.y()); }
            const auto quant = [](std::vector<float>& v, float f)
            {
                const size_t k = std::clamp<size_t>(static_cast<size_t>(f * static_cast<float>(v.size() - 1)),
                                                    0, v.size() - 1);
                std::nth_element(v.begin(), v.begin() + static_cast<long>(k), v.end());
                return v[k];
            };
            std::vector<float> xs2 = xs, ys2 = ys;
            rc::boxes::Box b;
            b.lo = {quant(xs, 0.005f), quant(ys, 0.005f)};
            b.hi = {quant(xs2, 0.995f), quant(ys2, 0.995f)};
            if (not b.valid()) return false;
            L_.boxes.push_back(b);
            L_.cov = Eigen::MatrixXf::Identity(4, 4) * seed_offset_var(b, p_.sigma_flat, p_.seed_prior_span);
            qInfo_first_ = true;
        }

        bool changed = false;
        // Run refit() before grow() so structure proposals only see residuals that continuous
        // parameter updates cannot remove.
        for (int it = 0; it < 4; ++it)
        {
            fuse();
            if (cloud_.size() < static_cast<std::size_t>(gp.min_cluster)) return changed;
            refresh_free_keys();
            rms_ = rc::boxes::refit(L_, cloud_, gp, 10, &free_keys_);
            // Free space, in the LAYOUT frame and on grow()'s grid.
            std::set<std::pair<int, int>> fl;
            {
                const float cy = std::cos(-yaw_), sy = std::sin(-yaw_);
                for (const auto& [k, n] : free_)
                {
                    if (n < 2) continue;
                    const Eigen::Vector2f m((static_cast<float>(k.first) + 0.5f) * p_.cell,
                                            (static_cast<float>(k.second) + 0.5f) * p_.cell);
                    const Eigen::Vector2f q(cy * m.x() - sy * m.y(), sy * m.x() + cy * m.y());
                    fl.insert({static_cast<int>(std::floor(q.x() / p_.cell)),
                               static_cast<int>(std::floor(q.y() / p_.cell))});
                }
            }
            const auto gr = rc::boxes::grow(L_, cloud_, gp, &fl);
            n_proposed_ += gr.proposed;
            if (gr.admitted > 0) { ++n_admitted_; last_dL_ = gr.best_dL; changed = true; }
            else if (gr.admitted < 0) { ++n_removed_; changed = true; }
            else break;
        }
        // ── WHERE IS THE RESIDUAL? ───────────────────────────────────────────────────────────
        {
            long nout = 0, nin = 0, ncore = 0; double ss = 0.0;
            const float s0 = std::sqrt(p_.sensor_sigma * p_.sensor_sigma + p_.sigma_flat * p_.sigma_flat);
            for (const auto& q : cloud_)
            {
                const float dd = L_.sdf(q.p);
                const float t = 3.f * std::sqrt(s0 * s0 + q.sigma_pose * q.sigma_pose);
                if (dd >  t) { ++nout; continue; }     // beyond a wall: unreachable by a carve
                if (dd < -t) { ++nin;  continue; }     // deep inside: a column would explain it
                ss += static_cast<double>(dd) * dd; ++ncore;
            }
            const float n = static_cast<float>(std::max<size_t>(1, cloud_.size()));
            frac_out_ = static_cast<float>(nout) / n;
            frac_in_  = static_cast<float>(nin) / n;
            rms_core_ = ncore ? static_cast<float>(std::sqrt(ss / static_cast<double>(ncore))) : 0.f;
        }
        if (csv_.is_open())
        {
            // The polygon's own extent, so SIZE is graded from the thing that is published rather
            // than from the first box's width — with a carve, those are not the same number.
            const auto vs = polygon();
            Eigen::Vector2f lo(1e9f, 1e9f), hi(-1e9f, -1e9f);
            for (const auto& v : vs) { lo = lo.cwiseMin(v); hi = hi.cwiseMax(v); }
            const float bw = L_.boxes.empty() ? 0.f : L_.boxes.front().width();
            const float bh = L_.boxes.empty() ? 0.f : L_.boxes.front().height();
            csv_ << frames_ << ',' << L_.boxes.size() << ',' << vs.size() << ','
                 << (vs.empty() ? 0.f : hi.x() - lo.x()) << ',' << (vs.empty() ? 0.f : hi.y() - lo.y()) << ','
                 << bw << ',' << bh << ','
                 << rms_ << ',' << n_proposed_ << ',' << n_admitted_ << ',' << n_removed_ << ','
                 << last_dL_ << ',' << vmap_.size() << ',' << last_sigma_ << ','
                 << yaw_ * 180.f / static_cast<float>(M_PI) << ',' << yaw_votes_ << ','
                 << frac_out_ << ',' << frac_in_ << ',' << rms_core_ << '\n' << std::flush;
        }
        return changed;
    }
}   // namespace rc::boxch
