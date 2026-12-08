#pragma once
// ═══════════════════════════════════════════════════════════════════════════════════════════════════════════
// LAYOUT REFINEMENT AFTER PROMOTION (2026-10-10) — model comparison on the shadow-SLAM evidence.
//
// After the start-up proto is promoted the room is GIVEN and the pose is solved against its SDF. Plain SLAM keeps
// running as a SHADOW on its own map; that map is the model-independent evidence this class scores layouts against:
//   evidence   one observation per 5 cm cell, never per return. surface = a cell where beams STOPPED at least as often
//              as they PASSED (hits >= passes, >= 2 hits: the MAP decision of an occupancy log-odds with symmetric
//              confusion); free = passes > hits. (The bare "hits >= 2" rule let ceiling arcs and furniture ghosts
//              through: 2512 of 3692 such cells on the live apartment were refuted by their own passes.)
//   likelihood surface cell at distance d from the polygon: (1-eps) N(d; 0, sigma) + eps / R_eff, R_eff = A / P
//              (the distance-to-boundary density of a uniform point in the room — no range constant);
//              free cell d_out beyond the boundary: (1-eps) Phi(-d_out / sigma) + eps  (a beam through a modelled
//              wall IS an outlier return: one eps, not two). sigma and eps are fitted by EM under the CURRENT polygon;
//              ★ ONE OBSERVATION PER CROSSING (2026-11-10, clean33): the free cells outside a polygon are scored per
//              5 cm of the polygon's boundary their beams crossed — the mean of their terms counts once — not once per
//              cell. A beam through a wall says "the wall is open HERE"; the cells it then sweeps behind the wall all
//              repeat that one fact. Per cell, a 2 cm slit at a shut door's jamb let ~1350 cells of the next room
//              outweigh 20 vertices (kappa ~5.7 each) and room_1 annexed it. The crossing is found on the segment from
//              the cell's mean beam origin (FreeSpacePolygon::evidence_cells `origin_free`) to the cell: its first exit
//              through the polygon. A cell with no origin, or whose segment never leaves the polygon (seen from outside
//              it), keeps its own term, as before.
//              ★ ...ONE PER RESOLVABLE BEAM THROUGH THE CROSSING (2026-11-12, clean52/53). Counted per 5 cm piece, the
//              number of observations depended on WHERE the hypothesis put the wall, not on the evidence: beams from a
//              standpoint 0.65 m from a modelled wall fan through only ~5 pieces of it, so 1189 free cells of a real 4.7 m2
//              arm counted 5 observations (0.8 nats) when the arm was left out — and the same beams, once the arm was
//              taken in, crossed its FAR wall over many more pieces, so including the arm made the free term WORSE
//              (+11.8 nats). A model whose observation count moves with the hypothesis prefers walls close to the sensor.
//              Now the cells behind one piece are split into the beams the evidence itself can tell apart: directions
//              from their origin binned at the angle ONE CELL subtends at the deepest cell behind that piece (beams closer
//              than that land in the same cells and are not distinguishable in the raster). A slit's fan stays a handful
//              of beams (refine_crossing_test: slit still rejected); a wide mouth seen from close counts its whole fan.
//              each cell is weighted w = cell / ell, ell the residual correlation length along the walls (fitted
//              from the residual autocorrelation) — adjacent cells of one wall are not independent observations.
//   criterion  adopt edit e iff   dNLL + kappa * d|V| + ln(n_edges) < 0,   kappa = ln(L / sigma):
//              two-part MDL — the data under the new polygon, the polygon as a vertex list (one free coordinate per
//              Manhattan vertex, resolved to sigma over the span L), and the address of the edited feature. Nothing
//              here is a threshold: a vertex that explains less than kappa never appears, a move that explains less
//              than its own address is never uploaded, and the margin grows with evidence in nats on its own.
//   candidates generated from the evidence, never enumerated: per edge the weighted-median offset of the cells it
//              owns (slide = vertex surgery, strip = union/difference of the strip), a change-point jog along it,
//              and the K largest rectangles of the two contested masks — swept-free OUTSIDE the polygon (extend) and
//              never-swept INSIDE it (notch: a face and whatever stands behind it). K is a CPU budget, flagged.
//   weights    each cell's term is multiplied by its occupancy posterior for its class (FreeSpacePolygon::evidence_cells
//              `conf`): a cell seen twice carries little, one confirmed forty times carries ~1, so an edit's margin
//              GROWS with repeated looks — that is the hysteresis, with no counter and no delay constant.
//   surface position = the MEAN of the returns that ended in the cell, not the cell centre (a centre is biased by up
//              to cell/2 from the face; offline that bias moved every refined wall and cost 2.3 cm of pose on walhit).
// Offline (scratchpad/refine/refine2.py + refine3.py, same algorithm; logs run3_*.log, seq_*.log): IoU .893→.95
// (sdfloc, 28 verts: the promoted layout had cut the kitchen wing 60 cm short), .932→.96 (slam1), .954→.97 (walhit).
// ═══════════════════════════════════════════════════════════════════════════════════════════════════════════
#include "free_space_polygon.h"
#include "outline_information.h"
#include <Eigen/Dense>
#include <boost/geometry.hpp>
#include <boost/geometry/geometries/point_xy.hpp>
#include <boost/geometry/geometries/polygon.hpp>
#include <boost/geometry/geometries/multi_polygon.hpp>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <limits>
#include <functional>
#include <optional>
#include <ranges>
#include <string>
#include <vector>
#include <atomic>
#include <thread>

namespace rc::refine
{
struct Params
{
    float cell       = 0.05f;   ///< m — the evidence raster (= the SLAM map's cell)
    float reach      = 0.40f;   ///< m — how far an edge looks for its wall (= manhattan_layout's snap reach)
    int   k_rect     = 8;       ///< ★CPU budget, flagged: largest rectangles tried per contested mask per round
    int   max_rounds = 12;      ///< ★CPU budget, flagged: greedy rounds per proposal
    float sigma0     = 0.03f;   ///< m — EM start (scan_slam sigma_lidar); the fitted value is what is used
};

struct Edit
{
    std::string kind;   ///< slide | strip | jog | notch | extend
    int   edge = -1;
    float value = 0.f;  ///< offset (m) for slide/strip/jog; cell count for notch/extend
    float gain = 0.f;   ///< dNLL + kappa d|V| + ln n  (negative = adopted)
};

/// A known doorway of the room, map frame: its opening a..b and how far a return from its leaf may lie off that line.
struct Doorway
{
    Eigen::Vector2f a{0.f, 0.f}, b{0.f, 0.f};
    float depth = 0.f;   ///< m — DoorAperture::half_depth (LiDAR noise + half the door depth)
};

/// A region another outline of the map drew differently: added to (add) or cut from the room as ONE edit. Kept from
/// promotion when it was a near miss (adopt_from_pool), so the refiner re-judges it as evidence arrives.
struct Region
{
    std::vector<Eigen::Vector2f> ring;   ///< map frame
    bool add = true;
};

struct Result
{
    std::vector<Eigen::Vector2f> polygon;   ///< map frame, CCW
    std::vector<Edit> edits;
    float sigma = 0.f, eps = 0.f, ell = 0.f, kappa = 0.f, w = 1.f;
    float nll_before = 0.f, nll_after = 0.f;
    /// Contested cells (room axes → map frame already applied): the cells whose explanation would change under the
    /// best REJECTED candidates — where a look would decide. The epistemic planner weights standpoints by how many
    /// of these are visible (the "testing behaviour").
    std::vector<Eigen::Vector2f> contested;
    /// adopt_from_pool only: the pool regions that did not pay yet but came within one vertex (gain < kappa) — the
    /// same near-miss rule that makes cells contested. Hand them to propose() so later evidence can decide them.
    std::vector<Region> regions;
};

class LayoutRefiner
{
public:
    explicit LayoutRefiner(Params p = {}) : p_(p) {}

    /// surf/free: evidence cells in the MAP frame (FreeSpacePolygon::evidence_cells), with their class posteriors
    /// (empty = all 1). poly: the given room, map frame. The result is kept (last()) for the explorer's gain.
    [[nodiscard]] Result propose(const std::vector<Eigen::Vector2f>& poly,
                                 const std::vector<Eigen::Vector2f>& surf,
                                 const std::vector<Eigen::Vector2f>& free,
                                 const std::vector<float>& conf_surf = {},
                                 const std::vector<float>& conf_free = {},
                                 const std::vector<Doorway>& doorways = {},
                                 const std::vector<Eigen::Vector2f>& origin_free = {},
                                 const std::vector<Region>& regions = {})
    {
        last_ = propose_impl(poly, surf, free, conf_surf, conf_free, doorways, origin_free, regions);
        return last_;
    }
    [[nodiscard]] const Result& last() const { return last_; }

    /// Per-edge statistical information of (offset, angle) about each edge's midpoint, for the CCW ring `poly` (map
    /// frame), from this evidence (outline_information.h). The noise (sigma, eps, ell) is fitted on the ring exactly as
    /// propose() fits it, so the information is that of the likelihood the refiner judges edits by. Zero = no evidence.
    [[nodiscard]] std::vector<Eigen::Matrix2f> edge_information(const std::vector<Eigen::Vector2f>& poly,
                                                                const std::vector<Eigen::Vector2f>& surf,
                                                                const std::vector<float>& conf_surf = {}) const
    {
        if (poly.size() < 4 or surf.size() < 20 or freespace::signed_area(poly) <= 0.f)
            return std::vector<Eigen::Matrix2f>(poly.size(), Eigen::Matrix2f::Zero());
        const float th = dominant_theta(poly);
        const auto S = rot(surf, -th);
        const std::vector<Eigen::Vector2f> none;
        const auto cs = conf_surf.size() == surf.size() ? conf_surf : std::vector<float>(surf.size(), 1.f);
        Scorer sc(S, none, p_, cs, {}, {});
        sc.fit(snap_axes(rot(poly, -th)));
        return outline::edge_information(poly, surf, cs, sc.sigma, sc.eps, sc.w);
    }

    /// Description length (nats) of each candidate layout on ONE evidence set: weighted NLL + kappa |V|, the same
    /// two terms an edit is judged by in propose(). The nuisances (sigma, eps, ell, kappa) are fitted once on `ref`
    /// and the candidates are rotated into ref's axes, so every candidate is charged on the same scale. Used at
    /// promotion to choose among the outlines the map has produced instead of taking whichever was drawn last.
    [[nodiscard]] std::vector<float> description_lengths(const std::vector<std::vector<Eigen::Vector2f>>& cands,
                                                         const std::vector<Eigen::Vector2f>& ref,
                                                         const std::vector<Eigen::Vector2f>& surf,
                                                         const std::vector<Eigen::Vector2f>& free,
                                                         const std::vector<float>& conf_surf = {},
                                                         const std::vector<float>& conf_free = {},
                                                         const std::vector<Eigen::Vector2f>& origin_free = {}) const
    {
        std::vector<float> dl(cands.size(), std::numeric_limits<float>::infinity());
        if (ref.size() < 4 or surf.size() < 20) return dl;
        const float th = dominant_theta(ref);
        auto norm = [&](const std::vector<Eigen::Vector2f>& P)
        {
            auto V = rot(P, -th); if (freespace::signed_area(V) < 0.f) std::ranges::reverse(V);
            return snap_axes(V);
        };
        const auto S = rot(surf, -th), Fr = rot(free, -th);
        const auto OF = origin_free.size() == free.size() ? rot(origin_free, -th) : std::vector<Eigen::Vector2f>{};
        Scorer sc(S, Fr, p_, conf_surf.size() == S.size() ? conf_surf : std::vector<float>(S.size(), 1.f),
                  conf_free.size() == Fr.size() ? conf_free : std::vector<float>(Fr.size(), 1.f), OF);
        sc.fit(norm(ref));
        for (std::size_t i = 0; i < cands.size(); ++i)
            if (cands[i].size() >= 4)
            {
                const auto V = norm(cands[i]);
                dl[i] = sc.nll(V) + sc.kappa * float(V.size());
            }
        return dl;
    }

    /// ★ PROMOTION JUDGES THE POOL EDIT BY EDIT, NOT OUTLINE BY OUTLINE (2026-11-12, clean53). Choosing among WHOLE
    /// outlines charged a real feature for every unrelated defect drawn with it: the outlines that had the dead-end arm to
    /// DOOR_1 (4.7 m2, -35 nats of wall evidence) also carried two incidental vertices and other crossings elsewhere, and
    /// lost by ~6 nats to an arm-less one. Here the whole-outline winner (description_lengths) is only the START; every
    /// region where another outline of the pool differs from it (each connected piece of C \ V and of V \ C) is then
    /// proposed as ONE edit and judged by exactly the criterion propose() judges its own edits by:
    ///   dNLL + kappa d|V| + ln n < 0,
    /// greedily, best first, until none pays. The pool is a candidate GENERATOR (what the map has drawn), never a vote.
    /// Same nuisances as description_lengths (fitted once on `ref`). Edits that grow through a known doorway are excluded,
    /// as in propose(). Result.edits: kind "pool_add" / "pool_cut", value = the piece's area (m2).
    [[nodiscard]] Result adopt_from_pool(const std::vector<std::vector<Eigen::Vector2f>>& pool,
                                         const std::vector<Eigen::Vector2f>& ref,
                                         const std::vector<Eigen::Vector2f>& surf,
                                         const std::vector<Eigen::Vector2f>& free,
                                         const std::vector<float>& conf_surf = {},
                                         const std::vector<float>& conf_free = {},
                                         const std::vector<Eigen::Vector2f>& origin_free = {},
                                         const std::vector<Doorway>& doorways = {}) const
    {
        Result R;
        if (ref.size() < 4 or surf.size() < 20 or pool.empty()) { R.polygon = ref; return R; }
        const float th = dominant_theta(ref);
        auto norm = [&](const std::vector<Eigen::Vector2f>& P)
        {
            auto V = rot(P, -th); if (freespace::signed_area(V) < 0.f) std::ranges::reverse(V);
            return snap_axes(V);
        };
        const auto S = rot(surf, -th), Fr = rot(free, -th);
        const auto OF = origin_free.size() == free.size() ? rot(origin_free, -th) : std::vector<Eigen::Vector2f>{};
        std::vector<Doorway> D;
        for (const auto& d : doorways) { const auto ab = rot({d.a, d.b}, -th); D.push_back({ab[0], ab[1], d.depth}); }
        Scorer sc(S, Fr, p_, conf_surf.size() == S.size() ? conf_surf : std::vector<float>(S.size(), 1.f),
                  conf_free.size() == Fr.size() ? conf_free : std::vector<float>(Fr.size(), 1.f), OF);
        sc.fit(norm(ref));
        R.sigma = sc.sigma; R.eps = sc.eps; R.ell = sc.ell; R.kappa = sc.kappa; R.w = sc.w;
        std::vector<std::vector<Eigen::Vector2f>> C;
        for (const auto& P : pool) if (P.size() >= 4) if (auto Q = norm(P); std::ranges::find(C, Q) == C.end()) C.push_back(std::move(Q));
        if (C.empty()) { R.polygon = ref; return R; }
        // the start: the whole-outline winner
        std::vector<Eigen::Vector2f> V; float F0 = std::numeric_limits<float>::infinity();
        for (const auto& Q : C)
            if (const float dl = sc.nll(Q) + sc.kappa * float(Q.size()); dl < F0) { F0 = dl; V = Q; }
        F0 = sc.nll(V);
        R.nll_before = F0;
        for (int round = 0; round < p_.max_rounds; ++round)
        {
            std::vector<std::pair<Edit, std::vector<Eigen::Vector2f>>> cands;
            std::vector<std::pair<std::vector<Eigen::Vector2f>, bool>> near_pieces;   // aligned with cands (room axes)
            for (const auto& Q : C)
                for (const bool add : {true, false})
                    for (auto& piece : pieces(add ? Q : V, add ? V : Q))
                        if (auto Vq = region_edit(V, piece, add); Vq and not grows_through_doorway(V, *Vq, D)
                            and std::ranges::none_of(cands, [&](const auto& c) { return c.second == *Vq; }))
                        {
                            cands.push_back({{add ? "pool_add" : "pool_cut", -1, std::abs(freespace::signed_area(piece)), 0.f}, std::move(*Vq)});
                            near_pieces.emplace_back(std::move(piece), add);
                        }
            const auto gains = edit_gains(sc, cands, F0, V.size());
            std::optional<std::size_t> best; float best_gain = 0.f;
            for (std::size_t i = 0; i < cands.size(); ++i)
                if (gains[i] < best_gain) { best_gain = gains[i]; best = i; }
            if (not best)
            {   // nothing pays: the near misses (within one vertex, propose()'s contested rule) are kept, best first —
                // ★k_rect of them, a CPU budget (flagged): each is one more candidate in every later refinement round
                std::vector<std::size_t> order(cands.size());
                std::iota(order.begin(), order.end(), std::size_t{0});
                std::ranges::sort(order, {}, [&](std::size_t i) { return gains[i]; });
                std::vector<Eigen::Vector2f> cells;
                for (const auto i : order | std::views::take(static_cast<std::size_t>(p_.k_rect)))
                    if (gains[i] < sc.kappa)
                    {
                        R.regions.push_back({rot(near_pieces[i].first, th), near_pieces[i].second});
                        sc.changed_cells(V, cands[i].second, cells);
                    }
                R.contested = rot(cells, th);
                break;
            }
            auto [e, Vq] = std::move(cands[*best]);
            e.gain = best_gain; R.edits.push_back(e);
            V = std::move(Vq); F0 = sc.nll(V);
        }
        R.nll_after = F0;
        R.polygon = rot(V, th);
        return R;
    }
    [[nodiscard]] const Params& params() const { return p_; }

private:
    /// The criterion of every edit, dNLL + kappa d|V| + ln n, for all candidates. Scorer::nll is const and reads only,
    /// so the candidates are scored on a few threads (★CPU budget, flagged: at most 8; promotion scores ~600 pool
    /// regions per round at ~0.8 ms each, which serially stalled the update for ~2 s).
    template <class Sc>
    static std::vector<float> edit_gains(const Sc& sc, const std::vector<std::pair<Edit, std::vector<Eigen::Vector2f>>>& cands,
                                         float F0, std::size_t n_verts)
    {
        std::vector<float> g(cands.size());
        const auto one = [&](std::size_t i)
        {
            const auto& Vq = cands[i].second;
            g[i] = sc.nll(Vq) - F0 + sc.kappa * float(int(Vq.size()) - int(n_verts)) + std::log(float(n_verts));
        };
        const unsigned nt = std::min<unsigned>({8u, std::max(1u, std::thread::hardware_concurrency()),
                                                static_cast<unsigned>((cands.size() + 15) / 16)});
        if (nt <= 1) { for (std::size_t i = 0; i < cands.size(); ++i) one(i); return g; }
        std::atomic<std::size_t> next{0};
        {
            std::vector<std::jthread> workers;
            for (unsigned t = 0; t < nt; ++t)
                workers.emplace_back([&] { for (std::size_t i; (i = next.fetch_add(1)) < cands.size();) one(i); });
        }   // joined
        return g;
    }
    /// The connected pieces of A \ B (each an outer ring; a piece with a hole is not a region a room can gain or lose).
    static std::vector<std::vector<Eigen::Vector2f>> pieces(const std::vector<Eigen::Vector2f>& A, const std::vector<Eigen::Vector2f>& B)
    {
        namespace bg = boost::geometry;
        const auto to_b = [](const std::vector<Eigen::Vector2f>& P)
        {
            BPoly out;
            for (const auto& v : P) bg::append(out.outer(), BPt(v.x(), v.y()));
            bg::append(out.outer(), BPt(P.front().x(), P.front().y()));
            bg::correct(out);
            return out;
        };
        bg::model::multi_polygon<BPoly> diff;
        bg::difference(to_b(A), to_b(B), diff);
        std::vector<std::vector<Eigen::Vector2f>> out;
        for (const auto& p : diff)
        {
            if (not p.inners().empty()) continue;
            std::vector<Eigen::Vector2f> ring;
            for (std::size_t k = 0; k + 1 < p.outer().size(); ++k)
                ring.emplace_back(static_cast<float>(p.outer()[k].x()), static_cast<float>(p.outer()[k].y()));
            if (ring.size() >= 3) out.push_back(std::move(ring));
        }
        return out;
    }
    /// V ∪ piece (add) or V \ piece (cut), on the vector polygons: one room, no hole, simple — else no edit.
    static std::optional<std::vector<Eigen::Vector2f>> region_edit(const std::vector<Eigen::Vector2f>& V,
                                                                   const std::vector<Eigen::Vector2f>& piece, bool add)
    {
        namespace bg = boost::geometry;
        BPoly P, B;
        for (const auto& v : V) bg::append(P.outer(), BPt(v.x(), v.y()));
        bg::append(P.outer(), BPt(V.front().x(), V.front().y()));
        bg::correct(P);
        for (const auto& v : piece) bg::append(B.outer(), BPt(v.x(), v.y()));
        bg::append(B.outer(), BPt(piece.front().x(), piece.front().y()));
        bg::correct(B);
        return ring_of(P, B, add);
    }
    static std::optional<std::vector<Eigen::Vector2f>> ring_of(const auto& P, const auto& B, bool add)
    {
        namespace bg = boost::geometry;
        bg::model::multi_polygon<BPoly> out;
        if (add) bg::union_(P, B, out); else bg::difference(P, B, out);
        if (out.size() != 1 or not out.front().inners().empty()) return std::nullopt;   // split or holed: not a room
        std::vector<Eigen::Vector2f> ring;
        const auto& o = out.front().outer();
        for (std::size_t k = 0; k + 1 < o.size(); ++k)   // drop the closing point
        {
            const Eigen::Vector2f q(static_cast<float>(o[k].x()), static_cast<float>(o[k].y()));
            if (ring.empty() or (q - ring.back()).squaredNorm() > 0.f) ring.push_back(q);
        }
        while (ring.size() > 1 and (ring.front() - ring.back()).squaredNorm() == 0.f) ring.pop_back();
        ring = freespace::FreeSpacePolygon::merge_collinear(ring);
        if (ring.size() < 4) return std::nullopt;
        if (freespace::signed_area(ring) < 0.f) std::ranges::reverse(ring);
        if (not freespace::is_simple(ring)) return std::nullopt;
        return ring;
    }

    Params p_;
    Result last_;

    [[nodiscard]] Result propose_impl(const std::vector<Eigen::Vector2f>& poly,
                                      const std::vector<Eigen::Vector2f>& surf,
                                      const std::vector<Eigen::Vector2f>& free,
                                      const std::vector<float>& conf_surf,
                                      const std::vector<float>& conf_free,
                                      const std::vector<Doorway>& doorways,
                                      const std::vector<Eigen::Vector2f>& origin_free,
                                      const std::vector<Region>& regions = {}) const
    {
        Result R;
        if (poly.size() < 4 or surf.size() < 20) { R.polygon = poly; return R; }
        const float th = dominant_theta(poly);
        auto V = rot(poly, -th); if (freespace::signed_area(V) < 0.f) std::ranges::reverse(V);
        V = snap_axes(V);
        const auto S = rot(surf, -th), Fr = rot(free, -th);
        const auto OF = origin_free.size() == free.size() ? rot(origin_free, -th) : std::vector<Eigen::Vector2f>{};
        std::vector<Doorway> D;
        for (const auto& d : doorways) { const auto ab = rot({d.a, d.b}, -th); D.push_back({ab[0], ab[1], d.depth}); }
        Scorer sc(S, Fr, p_, conf_surf.size() == S.size() ? conf_surf : std::vector<float>(S.size(), 1.f),
                  conf_free.size() == Fr.size() ? conf_free : std::vector<float>(Fr.size(), 1.f), OF);
        sc.fit(V);
        R.sigma = sc.sigma; R.eps = sc.eps; R.ell = sc.ell; R.kappa = sc.kappa; R.w = sc.w;
        R.nll_before = sc.nll(V);
        float F0 = R.nll_before;
        std::vector<Eigen::Vector2f> best_rejected_cells;
        for (int round = 0; round < p_.max_rounds; ++round)
        {
            auto cands = candidates(V, sc);
            for (const auto& g : regions)   // the pool's near misses (adopt_from_pool), re-judged on today's evidence
                if (auto Vq = region_edit(V, rot(g.ring, -th), g.add))
                    cands.push_back({{g.add ? "pool_add" : "pool_cut", -1, std::abs(freespace::signed_area(g.ring)), 0.f}, std::move(*Vq)});
            std::erase_if(cands, [&](const auto& c) { return grows_through_doorway(V, c.second, D); });
            if (cands.empty()) break;
            const auto gains = edit_gains(sc, cands, F0, V.size());
            std::optional<std::size_t> best; float best_gain = 0.f;
            for (std::size_t i = 0; i < cands.size(); ++i)
                if (gains[i] < best_gain) { best_gain = gains[i]; best = i; }
            if (not best)
            {   // nothing pays: the contested cells are those of the near-miss candidates (gain within one vertex)
                for (std::size_t i = 0; i < cands.size(); ++i)
                    if (gains[i] < sc.kappa) sc.changed_cells(V, cands[i].second, best_rejected_cells);
                break;
            }
            auto [e, Vq] = cands[*best];
            e.gain = best_gain; R.edits.push_back(e);
            V = std::move(Vq); F0 = sc.nll(V);
        }
        R.nll_after = F0;
        R.polygon = rot(V, th);
        R.contested = rot(best_rejected_cells, th);
        return R;
    }

    // ── A DOORWAY IS WHERE A ROOM ENDS (explore_tour15) ──────────────────────────────────────────────────────
    // Free cells seen through an opening are the next room's floor. The per-beam door filter keeps them out of the
    // evidence only while the door is believed OPEN; live, door_concept held DOOR_0 shut (p_open 0.01) while it stood
    // open, and the refiner adopted a 0.3 x 2.6 m 'extend' through it — which, excluded from the next room's map,
    // then blinded that room. The opening's GEOMETRY is known whatever the leaf's state, so the outline is held to it:
    // an edit that newly covers the line just past the door's own depth (one cell beyond, the raster's resolution)
    // across the opening has grown through it. The room's side of the line is the side the current outline is on;
    // when the outline is on both or neither (it does not end at this doorway) the doorway says nothing.
    [[nodiscard]] bool grows_through_doorway(const std::vector<Eigen::Vector2f>& V, const std::vector<Eigen::Vector2f>& Vq,
                                             const std::vector<Doorway>& D) const
    {
        for (const auto& d : D)
        {
            const Eigen::Vector2f m = 0.5f * (d.a + d.b), ab = d.b - d.a;
            const float half = 0.5f * ab.norm();
            if (half < p_.cell) continue;
            const Eigen::Vector2f t = ab / (2.f * half);
            Eigen::Vector2f n(-t.y(), t.x());
            const float past = d.depth + p_.cell;
            const bool in_plus = freespace::point_in_polygon(m + n * past, V), in_minus = freespace::point_in_polygon(m - n * past, V);
            if (in_plus == in_minus) continue;
            if (in_plus) n = -n;                       // n points OUT of the room
            for (float u = -half; u <= half; u += p_.cell)
            {
                const Eigen::Vector2f q = m + t * u + n * past;
                if (freespace::point_in_polygon(q, Vq) and not freespace::point_in_polygon(q, V)) return true;
            }
        }
        return false;
    }

    // ── geometry ───────────────────────────────────────────────────────────────────────────────────────────
    struct Edge { int k; bool h; float v, lo, hi, sgn; };   // horizontal?, coordinate, extent, outward sign

    static std::vector<Eigen::Vector2f> rot(const std::vector<Eigen::Vector2f>& P, float th)
    {
        const float c = std::cos(th), s = std::sin(th);
        std::vector<Eigen::Vector2f> out; out.reserve(P.size());
        for (const auto& q : P) out.emplace_back(c * q.x() - s * q.y(), s * q.x() + c * q.y());
        return out;
    }
    static float dominant_theta(const std::vector<Eigen::Vector2f>& V)
    {
        double zr = 0, zi = 0;
        for (std::size_t k = 0; k < V.size(); ++k)
        {
            const Eigen::Vector2f d = V[(k + 1) % V.size()] - V[k]; const double L = d.norm();
            if (L <= 0) continue;
            const double a = 4.0 * std::atan2(d.y(), d.x()); zr += L * std::cos(a); zi += L * std::sin(a);
        }
        return static_cast<float>(0.25 * std::atan2(zi, zr));
    }
    /// Make an almost-Manhattan ring exactly axis-aligned: each edge takes its class, consecutive vertices share it.
    static std::vector<Eigen::Vector2f> snap_axes(std::vector<Eigen::Vector2f> V)
    {
        const std::size_t n = V.size();
        for (std::size_t k = 0; k < n; ++k)
        {
            auto& a = V[k]; auto& b = V[(k + 1) % n]; const Eigen::Vector2f d = b - a;
            if (std::abs(d.x()) >= std::abs(d.y())) { const float m = 0.5f * (a.y() + b.y()); a.y() = b.y() = m; }
            else                                     { const float m = 0.5f * (a.x() + b.x()); a.x() = b.x() = m; }
        }
        return V;
    }
    static std::vector<Edge> edges(const std::vector<Eigen::Vector2f>& V)
    {
        std::vector<Edge> E; const int n = static_cast<int>(V.size());
        for (int k = 0; k < n; ++k)
        {
            const auto& a = V[k]; const auto& b = V[(k + 1) % n]; const Eigen::Vector2f d = b - a;
            const bool h = std::abs(d.x()) >= std::abs(d.y());
            // CCW ring: outward normal = (dy, -dx)
            const float sgn = h ? (-d.x() >= 0.f ? 1.f : -1.f) : (d.y() >= 0.f ? 1.f : -1.f);
            if (h) E.push_back({k, true, 0.5f * (a.y() + b.y()), std::min(a.x(), b.x()), std::max(a.x(), b.x()), sgn});
            else   E.push_back({k, false, 0.5f * (a.x() + b.x()), std::min(a.y(), b.y()), std::max(a.y(), b.y()), sgn});
        }
        return E;
    }
    struct Near { float d; int edge; bool along; float across; };   // nearest edge of a point, signed outward offset
    static Near nearest(const Eigen::Vector2f& q, const std::vector<Edge>& E)
    {
        Near best{std::numeric_limits<float>::infinity(), -1, false, 0.f};
        for (std::size_t m = 0; m < E.size(); ++m)
        {
            const auto& e = E[m];
            const float along = e.h ? q.x() : q.y(), across = e.h ? q.y() : q.x();
            const float da = std::max({lo_gap(e.lo, along), along - e.hi, 0.f});
            const float d = std::hypot(da, across - e.v);
            if (d < best.d) best = {d, static_cast<int>(m), da == 0.f, e.sgn * (across - e.v)};
        }
        return best;
    }
    static float lo_gap(float lo, float x) { return lo - x; }

    // ── the model ──────────────────────────────────────────────────────────────────────────────────────────
    struct Scorer
    {
        const std::vector<Eigen::Vector2f>& S; const std::vector<Eigen::Vector2f>& Fr; Params p;
        std::vector<float> CS, CF;   ///< per-cell class posteriors (the accumulated-evidence weights)
        std::vector<Eigen::Vector2f> OF;   ///< per free cell, the mean origin of its beams (empty = unknown: per cell)
        float sigma, eps = 0.3f, ell, w = 1.f, kappa = 0.f, L = 1.f;
        Scorer(const std::vector<Eigen::Vector2f>& s, const std::vector<Eigen::Vector2f>& f, Params pp,
               std::vector<float> cs, std::vector<float> cf, std::vector<Eigen::Vector2f> of = {})
            : S(s), Fr(f), p(pp), CS(std::move(cs)), CF(std::move(cf)),
              OF(of.size() == f.size() ? std::move(of) : std::vector<Eigen::Vector2f>{}), sigma(pp.sigma0), ell(pp.cell) {}

        /// Where the segment o -> q first LEAVES the ring with edges E (outward crossing, smallest t in (0, 1]): the
        /// edge and the index of the `cell`-long piece of it crossed. nullopt when the segment never leaves the ring.
        static std::optional<std::pair<int, int>> first_exit(const Eigen::Vector2f& o, const Eigen::Vector2f& q,
                                                             const std::vector<Edge>& E, float cell)
        {
            const Eigen::Vector2f d = q - o;
            float best_t = std::numeric_limits<float>::infinity(); std::optional<std::pair<int, int>> out;
            for (std::size_t m = 0; m < E.size(); ++m)
            {
                const auto& e = E[m];
                const float dn = e.h ? d.y() : d.x();                      // along the edge's normal axis
                if (not (dn * e.sgn > 0.f)) continue;                      // not moving outward through this edge
                const float t = (e.v - (e.h ? o.y() : o.x())) / dn;
                if (not (t > 0.f and t <= 1.f) or t >= best_t) continue;
                const float along = e.h ? o.x() + t * d.x() : o.y() + t * d.y();
                if (along < e.lo or along > e.hi) continue;
                best_t = t;
                out = std::pair{static_cast<int>(m), static_cast<int>(std::floor((along - e.lo) / cell))};
            }
            return out;
        }

        static float log_norm(float d, float sig) { return -0.5f * (d / sig) * (d / sig) - std::log(sig * 2.5066283f); }
        static float log_phi_tail(float x)   // log Phi(-x), x >= 0
        { return x < 5.f ? std::log(0.5f * std::erfc(x * 0.70710678f)) : -0.5f * x * x - std::log(x * 2.5066283f); }
        static float lse(float a, float b) { const float m = std::max(a, b); return m + std::log(std::exp(a - m) + std::exp(b - m)); }

        void fit(const std::vector<Eigen::Vector2f>& V)
        {
            const auto E = edges(V); const auto poly_ap = area_perim(V);
            const float lo = -std::log(poly_ap.first / poly_ap.second);
            std::vector<Near> nr(S.size()); for (std::size_t i = 0; i < S.size(); ++i) nr[i] = nearest(S[i], E);
            float sig = p.sigma0, e = 0.3f;
            for (int it = 0; it < 50; ++it)
            {
                double sr = 0, sd2 = 0;
                for (const auto& n : nr)
                {
                    const float a = std::log(1 - e) + log_norm(n.d, sig), b = std::log(e) + lo;
                    const float r = 1.f / (1.f + std::exp(std::clamp(b - a, -50.f, 50.f)));   // inlier responsibility
                    sr += r; sd2 += r * n.d * n.d;
                }
                e = static_cast<float>(1.0 - sr / double(nr.size())); sig = static_cast<float>(std::sqrt(sd2 / std::max(sr, 1e-9)));
            }
            sigma = sig; eps = std::clamp(e, 1e-3f, 0.95f);
            // residual correlation length along the walls: mean offset per along-cell bin, lag autocorrelation
            // ★NO LAG WINDOW (2026-12-08): lags run as far as the walls carry them (a lag needs >= 10 bin pairs on some
            // wall); Geyer's pair sequence below is the only stopping rule. The old fixed 12 lags (0.55 m) truncated the
            // live walls' ell (0.33-0.86 m): outline_information_test mc_corr_long NEES/dof 1.58 at ell 0.5 m, 1.82 at 0.8 m.
            std::vector<double> acs; std::vector<int> acn;
            for (std::size_t m = 0; m < E.size(); ++m)
            {
                const auto& ed = E[m]; const int nb = static_cast<int>((ed.hi - ed.lo) / p.cell) + 1;
                if (nb < 30) continue;
                std::vector<double> sum(nb, 0.0); std::vector<int> cnt(nb, 0);
                for (std::size_t i = 0; i < S.size(); ++i)
                    if (nr[i].edge == static_cast<int>(m) and nr[i].along and nr[i].d < 3 * sigma)
                    {
                        const float along = ed.h ? S[i].x() : S[i].y();
                        const int b = std::clamp(static_cast<int>((along - ed.lo) / p.cell), 0, nb - 1);
                        sum[b] += nr[i].across; ++cnt[b];
                    }
                std::vector<double> x(nb, 0.0); std::vector<bool> ok(nb, false); double mean = 0; int nok = 0;
                for (int b = 0; b < nb; ++b) if (cnt[b]) { x[b] = sum[b] / cnt[b]; ok[b] = true; mean += x[b]; ++nok; }
                if (nok < 30) continue;
                mean /= nok; double var = 0;
                for (int b = 0; b < nb; ++b) if (ok[b]) { x[b] -= mean; var += x[b] * x[b]; }
                var /= nok; if (var <= 0) continue;
                if (static_cast<int>(acs.size()) < nb) { acs.resize(nb, 0.0); acn.resize(nb, 0); }
                for (int lag = 0; lag < nb; ++lag)
                {
                    double acc = 0; int nn = 0;
                    for (int b = 0; b + lag < nb; ++b) if (ok[b] and ok[b + lag]) { acc += x[b] * x[b + lag]; ++nn; }
                    if (nn >= 10) { acs[lag] += acc / nn / var; ++acn[lag]; }
                }
            }
            // Integrated autocorrelation time 1 + 2 sum_k rho_k by Geyer's initial positive sequence (2026-12-05): pairs
            // Gamma_m = rho_2m + rho_2m+1 (rho_0 = 1) summed while positive, 1 + 2 tau = -1 + 2 sum Gamma_m. The old sum of
            // max(0, rho_k) over 11 lags added every positive NOISE lag: +0.3 on independent cells, sigma 13 % too large
            // (outline_information_test mc_iid NEES 0.77). The pair sum is the standard consistent estimator, no new constant.
            double iat = -1.0;
            for (int m = 0; 2 * m + 1 < static_cast<int>(acs.size()); ++m)
            {
                if (not acn[2 * m] or not acn[2 * m + 1]) break;
                const double g = acs[2 * m] / acn[2 * m] + acs[2 * m + 1] / acn[2 * m + 1];
                if (not (g > 0.0)) break;
                iat += 2.0 * g;
            }
            if (not (iat > 0.0)) iat = 1.0;   // no wall long enough to measure it: cells independent (the old tau = 0)
            ell = p.cell * static_cast<float>(iat); w = p.cell / ell;
            float x0 = 1e9f, x1 = -1e9f, y0 = 1e9f, y1 = -1e9f;
            for (const auto& v : V) { x0 = std::min(x0, v.x()); x1 = std::max(x1, v.x()); y0 = std::min(y0, v.y()); y1 = std::max(y1, v.y()); }
            L = std::max(x1 - x0, y1 - y0); kappa = std::log(L / sigma);
        }
        static std::pair<float, float> area_perim(const std::vector<Eigen::Vector2f>& V)
        {
            float per = 0.f; for (std::size_t k = 0; k < V.size(); ++k) per += (V[(k + 1) % V.size()] - V[k]).norm();
            return {std::abs(freespace::signed_area(V)), per};
        }
        /// -log p(evidence | V), weighted. (No complexity term: that is charged on the EDIT in propose().)
        float nll(const std::vector<Eigen::Vector2f>& V) const
        {
            const auto E = edges(V); const auto ap = area_perim(V); const float lo = -std::log(ap.first / ap.second);
            double acc = 0;
            for (std::size_t i = 0; i < S.size(); ++i)
            {
                const auto n = nearest(S[i], E);
                acc -= CS[i] * lse(std::log(1 - eps) + log_norm(n.d, sigma), std::log(eps) + lo);
            }
            // free cells outside V: one observation per RESOLVABLE BEAM through a crossing (header) — the mean term of the
            // cells of that beam behind it
            struct Through { std::int64_t key; double term; float alpha, r; };
            std::vector<Through> through;
            for (std::size_t i = 0; i < Fr.size(); ++i)
            {
                if (freespace::point_in_polygon(Fr[i], V)) continue;
                const auto n = nearest(Fr[i], E);
                const double term = -CF[i] * lse(std::log(1 - eps) + log_phi_tail(n.d / sigma), std::log(eps));
                const auto x = OF.empty() ? std::nullopt : first_exit(OF[i], Fr[i], E, p.cell);
                if (x)
                {
                    const Eigen::Vector2f d = Fr[i] - OF[i];
                    through.push_back({std::int64_t(x->first) * (std::int64_t(1) << 32) + x->second, term, std::atan2(d.y(), d.x()), d.norm()});
                }
                else acc += term;
            }
            std::ranges::sort(through, {}, &Through::key);
            std::vector<std::pair<std::int64_t, double>> beams;   // (direction bin, term) of one crossing
            for (std::size_t a = 0; a < through.size();)
            {
                std::size_t b = a; float r_far = 0.f;
                for (; b < through.size() and through[b].key == through[a].key; ++b) r_far = std::max(r_far, through[b].r);
                const float delta = p.cell / std::max(r_far, p.cell);   // the angle one cell subtends at the deepest cell
                beams.clear();
                for (std::size_t k = a; k < b; ++k)
                    beams.emplace_back(static_cast<std::int64_t>(std::floor(through[k].alpha / delta)), through[k].term);
                std::ranges::sort(beams, {}, &std::pair<std::int64_t, double>::first);
                for (std::size_t u = 0; u < beams.size();)
                {
                    std::size_t v = u; double s = 0.0;
                    for (; v < beams.size() and beams[v].first == beams[u].first; ++v) s += beams[v].second;
                    acc += s / double(v - u);
                    u = v;
                }
                a = b;
            }
            return static_cast<float>(w * acc);
        }
        /// Cells whose status (explained / inside / outside) differs between V and Vq — what a look would decide.
        void changed_cells(const std::vector<Eigen::Vector2f>& V, const std::vector<Eigen::Vector2f>& Vq,
                           std::vector<Eigen::Vector2f>& out) const
        {
            const auto E = edges(V), Eq = edges(Vq);
            for (const auto& q : S)
                if ((nearest(q, E).d < 2 * sigma) != (nearest(q, Eq).d < 2 * sigma)) out.push_back(q);
            for (const auto& q : Fr)
                if (freespace::point_in_polygon(q, V) != freespace::point_in_polygon(q, Vq)) out.push_back(q);
        }
    };

    // ── raster: only for the contested masks (which cells are swept-free outside / never-swept inside) ────────────
    // ★ THE RASTER SPANS THE EVIDENCE, NOT THE POLYGON (2026-11-12, clean53). It was the polygon's box + 0.5 m, so a
    //   swept-free arm reaching 2 m past the outline was proposed only as its first 0.5 m: a box ending mid-floor, which
    //   explains none of the arm's far walls and leaves its far free cells outside — every such slice cost more than its
    //   vertices (+23..+25 nats) and the 4.7 m2 dead-end arm to DOOR_1 was never on the table in 25 s of refinement.
    //   The extent is where candidates may come from; whether one is taken is still the scorer's decision.
    struct Raster { float u0, v0; int W, H; std::vector<std::uint8_t> m; };
    Raster rasterize(const std::vector<Eigen::Vector2f>& V, float pad, const std::vector<Eigen::Vector2f>& evidence = {}) const
    {
        float x0 = 1e9f, x1 = -1e9f, y0 = 1e9f, y1 = -1e9f;
        for (const auto& v : V) { x0 = std::min(x0, v.x()); x1 = std::max(x1, v.x()); y0 = std::min(y0, v.y()); y1 = std::max(y1, v.y()); }
        for (const auto& v : evidence) { x0 = std::min(x0, v.x()); x1 = std::max(x1, v.x()); y0 = std::min(y0, v.y()); y1 = std::max(y1, v.y()); }
        Raster r; r.u0 = x0 - pad; r.v0 = y0 - pad;
        r.W = static_cast<int>((x1 - x0 + 2 * pad) / p_.cell) + 2; r.H = static_cast<int>((y1 - y0 + 2 * pad) / p_.cell) + 2;
        r.m.assign(static_cast<std::size_t>(r.W) * r.H, 0);
        for (int j = 0; j < r.H; ++j) for (int i = 0; i < r.W; ++i)
            r.m[static_cast<std::size_t>(j) * r.W + i] =
                freespace::point_in_polygon(Eigen::Vector2f(r.u0 + (i + 0.5f) * p_.cell, r.v0 + (j + 0.5f) * p_.cell), V) ? 1 : 0;
        return r;
    }
    // ── EXACT box edits (2026-10-10). A candidate is the polygon ∪/∖ ONE axis-aligned box, computed on the vector
    // polygon. It used to go polygon → 5 cm raster → paint → re-trace, which edited the WHOLE ring as a side effect:
    // every vertex snapped to the grid and any feature thinner than a cell vanished. Live (2026-10-10 20:37) the promoted
    // layout's fin (a wall stub drawn 2 mm thick) was erased by a "strip" on an unrelated edge, and the MDL term paid
    // ~4 kappa for the dropped vertices — a deletion nobody proposed and nobody scored. Now an edit changes the room
    // only inside its own box; removing a fin needs an edit that is about the fin and pays for it in the data.
    using BPt   = boost::geometry::model::d2::point_xy<double>;
    using BPoly = boost::geometry::model::polygon<BPt, false>;   // CCW, closed
    static std::optional<std::vector<Eigen::Vector2f>> box_edit(const std::vector<Eigen::Vector2f>& V, float a0, float b0, float a1, float b1, bool add)
    {
        namespace bg = boost::geometry;
        if (not (a1 > a0 and b1 > b0)) return std::nullopt;
        BPoly P, B;
        for (const auto& v : V) bg::append(P.outer(), BPt(v.x(), v.y()));
        bg::append(P.outer(), BPt(V.front().x(), V.front().y()));
        bg::correct(P);
        for (const auto& [x, y] : std::array<std::array<float, 2>, 5>{{{a0, b0}, {a1, b0}, {a1, b1}, {a0, b1}, {a0, b0}}})
            bg::append(B.outer(), BPt(x, y));
        bg::correct(B);
        return ring_of(P, B, add);
    }
    /// A contested rectangle comes from the 5 cm mask and stops a cell short of the walls (cells within sigma of an
    /// edge are excluded by construction). Close that representation gap: a box side within sigma + one cell of a
    /// parallel edge that overlaps it moves onto that edge, so the box meets the room instead of floating beside it.
    static std::array<float, 4> snap_box(std::array<float, 4> b, const std::vector<Edge>& E, float reach)
    {
        auto snap = [&](float& side, bool vertical_side, float lo, float hi)
        {
            float best = reach, to = side;
            for (const auto& e : E)
                if (e.h != vertical_side and e.hi > lo and e.lo < hi)
                    if (const float d = std::abs(e.v - side); d < best) { best = d; to = e.v; }
            side = to;
        };
        snap(b[0], true, b[1], b[3]); snap(b[2], true, b[1], b[3]);
        snap(b[1], false, b[0], b[2]); snap(b[3], false, b[0], b[2]);
        return b;
    }
    /// The box a strip of edge `e` over [a0,a1] moved by dv paints: from the edge's line to dv along its outward normal.
    static std::array<float, 4> strip_box(const Edge& e, float a0, float a1, float dv)
    {
        const float lo = std::min(e.v, e.v + e.sgn * dv), hi = std::max(e.v, e.v + e.sgn * dv);
        return e.h ? std::array<float, 4>{a0, lo, a1, hi} : std::array<float, 4>{lo, a0, hi, a1};
    }

    /// Greedy maximal rectangles of a mask (histogram method), cell units.
    static std::vector<std::array<int, 4>> largest_rectangles(std::vector<std::uint8_t> M, int W, int H, int K)
    {
        std::vector<std::array<int, 4>> out;
        for (int t = 0; t < K; ++t)
        {
            std::vector<int> h(W, 0); int best_area = 0; std::array<int, 4> best{};
            for (int j = 0; j < H; ++j)
            {
                for (int i = 0; i < W; ++i) h[i] = M[static_cast<std::size_t>(j) * W + i] ? h[i] + 1 : 0;
                std::vector<std::pair<int, int>> st;
                for (int i = 0; i <= W; ++i)
                {
                    const int cur = i < W ? h[i] : 0; int start = i;
                    while (not st.empty() and st.back().second >= cur)
                    {
                        const auto [si, sh] = st.back(); st.pop_back();
                        if (const int area = sh * (i - si); area > best_area) { best_area = area; best = {si, j - sh + 1, i, j + 1}; }
                        start = si;
                    }
                    st.emplace_back(start, cur);
                }
            }
            if (best_area < 2) break;
            out.push_back(best);
            for (int j = best[1]; j < best[3]; ++j) for (int i = best[0]; i < best[2]; ++i) M[static_cast<std::size_t>(j) * W + i] = 0;
        }
        return out;
    }

    /// Bounding boxes of the mask's 4-connected components (cell units), largest first.
    static std::vector<std::array<int, 4>> component_boxes(const std::vector<std::uint8_t>& M, int W, int H, int K)
    {
        std::vector<std::pair<int, std::array<int, 4>>> comps;
        std::vector<std::uint8_t> seen(M.size(), 0); std::vector<int> st;
        for (int s = 0; s < W * H; ++s)
        {
            if (not M[s] or seen[s]) continue;
            std::array<int, 4> b{s % W, s / W, s % W + 1, s / W + 1}; int n = 0;
            st.assign(1, s); seen[s] = 1;
            while (not st.empty())
            {
                const int k = st.back(); st.pop_back(); ++n;
                const int i = k % W, j = k / W;
                b = {std::min(b[0], i), std::min(b[1], j), std::max(b[2], i + 1), std::max(b[3], j + 1)};
                for (const auto [di, dj] : {std::pair{1, 0}, {-1, 0}, {0, 1}, {0, -1}})
                    if (const int ii = i + di, jj = j + dj; ii >= 0 and jj >= 0 and ii < W and jj < H)
                        if (const int kk = jj * W + ii; M[kk] and not seen[kk]) { seen[kk] = 1; st.push_back(kk); }
            }
            if (n >= 2) comps.push_back({n, b});
        }
        std::ranges::sort(comps, std::greater{}, &std::pair<int, std::array<int, 4>>::first);
        std::vector<std::array<int, 4>> out;
        for (const auto& c : comps | std::views::take(K)) out.push_back(c.second);
        return out;
    }
    /// Rectangles a contested mask proposes: its largest rectangles AND the bounding box of each connected component.
    /// ★The component box (2026-10-11, synthetic room 2): a bay seen only obliquely through its mouth is swept as a
    /// TRIANGLE (the visibility wedge); the largest rectangles of a triangle are a staircase, each step buying back a
    /// few free cells, so the refiner climbed it one step at a time (14 → 38 vertices). The one-rectangle bay that
    /// covers the whole wedge was never on the table, though it is cheaper (its far walls lie in never-swept cells,
    /// which the likelihood does not charge, and it costs 2-4 vertices instead of dozens). Proposing it changes no
    /// criterion: the scorer still decides between the box and the steps.
    static std::vector<std::array<int, 4>> rectangle_proposals(const std::vector<std::uint8_t>& M, int W, int H, int K)
    {
        auto out = largest_rectangles(M, W, H, K);
        for (const auto& b : component_boxes(M, W, H, K))
            if (std::ranges::find(out, b) == out.end()) out.push_back(b);
        return out;
    }

    // ── candidates from the evidence ───────────────────────────────────────────────────────────────────────
    std::vector<std::pair<Edit, std::vector<Eigen::Vector2f>>> candidates(const std::vector<Eigen::Vector2f>& V, const Scorer& sc) const
    {
        std::vector<std::pair<Edit, std::vector<Eigen::Vector2f>>> out;
        const auto E = edges(V); const int n = static_cast<int>(V.size());
        std::vector<Near> nr(sc.S.size()); for (std::size_t i = 0; i < sc.S.size(); ++i) nr[i] = nearest(sc.S[i], E);
        for (int m = 0; m < n; ++m)
        {
            const auto& e = E[m];
            std::vector<std::pair<float, float>> own;   // (along, outward offset)
            for (std::size_t i = 0; i < sc.S.size(); ++i)
                if (nr[i].edge == m and nr[i].along and nr[i].d < p_.reach) own.emplace_back(e.h ? sc.S[i].x() : sc.S[i].y(), nr[i].across);
            if (own.size() < 4) continue;
            std::ranges::sort(own);
            auto median = [](std::vector<float> v) { std::ranges::nth_element(v, v.begin() + static_cast<long>(v.size() / 2)); return v[v.size() / 2]; };
            std::vector<float> offs; for (const auto& q : own) offs.push_back(q.second);
            const float med = median(offs);
            if (std::abs(med) >= 0.25f * p_.cell)
            {
                // slide: vertex surgery, count-preserving
                auto Vs = V; const int ax = e.h ? 1 : 0;
                Vs[m][ax] += e.sgn * med; Vs[(m + 1) % n][ax] += e.sgn * med;
                if (freespace::is_simple(Vs) and freespace::signed_area(Vs) > 0.f)
                    out.push_back({{"slide", m, med, 0.f}, freespace::FreeSpacePolygon::merge_collinear(Vs)});
                // strip: union/difference of the strip over the edge's extent
                if (auto q = strip(V, e, e.lo, e.hi, med)) out.push_back({{"strip", m, med, 0.f}, *q});
            }
            if (own.size() >= 12)
            {   // jog: the best single change-point (two medians, L1 cost)
                std::size_t bc = 0; float bcost = std::numeric_limits<float>::infinity(), m1 = 0, m2 = 0;
                for (std::size_t c = 4; c + 4 < own.size(); ++c)
                {
                    if (own[c].first - own[c - 1].first < 1e-6f) continue;
                    std::vector<float> a, b; for (std::size_t i = 0; i < own.size(); ++i) (i < c ? a : b).push_back(own[i].second);
                    const float ma = median(a), mb = median(b); float cost = 0.f;
                    for (float x : a) cost += std::abs(x - ma); for (float x : b) cost += std::abs(x - mb);
                    if (cost < bcost) { bcost = cost; bc = c; m1 = ma; m2 = mb; }
                }
                if (bc > 0 and std::abs(m1 - m2) >= 0.5f * p_.cell)
                {
                    const float cp = 0.5f * (own[bc - 1].first + own[bc].first);
                    std::optional<std::vector<Eigen::Vector2f>> q = V;
                    for (const auto& [a0, a1, dv] : {std::tuple{e.lo, cp, m1}, std::tuple{cp, e.hi, m2}})
                        if (q and std::abs(dv) >= 0.25f * p_.cell)
                        {   // both halves are boxes on the ORIGINAL edge line; the second applies to the first's result
                            const auto b = strip_box(e, a0, a1, dv);
                            q = box_edit(*q, b[0], b[1], b[2], b[3], dv > 0.f);
                        }
                    if (q) out.push_back({{"jog", m, m1 - m2, 0.f}, *q});
                }
            }
        }
        // contested masks in the room axes: EXT = free & outside & beyond sigma; UNS = inside & not free & beyond sigma
        {
            auto r = rasterize(V, p_.reach + 2 * p_.cell, sc.Fr);
            std::vector<std::uint8_t> freem(r.m.size(), 0), ext(r.m.size(), 0), uns(r.m.size(), 0);
            auto at = [&](const Eigen::Vector2f& q, int& i, int& j)
            { i = static_cast<int>(std::floor((q.x() - r.u0) / p_.cell)); j = static_cast<int>(std::floor((q.y() - r.v0) / p_.cell)); return i >= 0 and j >= 0 and i < r.W and j < r.H; };
            for (const auto& q : sc.Fr) if (int i, j; at(q, i, j)) freem[static_cast<std::size_t>(j) * r.W + i] = 1;
            for (int j = 0; j < r.H; ++j) for (int i = 0; i < r.W; ++i)
            {
                const std::size_t k = static_cast<std::size_t>(j) * r.W + i;
                const Eigen::Vector2f c(r.u0 + (i + 0.5f) * p_.cell, r.v0 + (j + 0.5f) * p_.cell);
                const bool near = nearest(c, E).d <= sc.sigma;
                ext[k] = (freem[k] and not r.m[k] and not near) ? 1 : 0;
                uns[k] = (r.m[k] and not freem[k] and not near) ? 1 : 0;
            }
            for (const auto& [kind, M, add] : {std::tuple{"extend", &ext, true}, std::tuple{"notch", &uns, false}})
                for (const auto& b : rectangle_proposals(*M, r.W, r.H, p_.k_rect))
                {
                    const auto bx = snap_box({r.u0 + b[0] * p_.cell, r.v0 + b[1] * p_.cell, r.u0 + b[2] * p_.cell, r.v0 + b[3] * p_.cell},
                                             E, sc.sigma + p_.cell);
                    if (auto q = box_edit(V, bx[0], bx[1], bx[2], bx[3], add)) out.push_back({{kind, -1, float((b[2] - b[0]) * (b[3] - b[1])), 0.f}, *q});
                }
        }
        return out;
    }
    std::optional<std::vector<Eigen::Vector2f>> strip(const std::vector<Eigen::Vector2f>& V, const Edge& e, float a0, float a1, float dv) const
    {
        const auto b = strip_box(e, a0, a1, dv);
        return box_edit(V, b[0], b[1], b[2], b[3], dv > 0.f);
    }
};
} // namespace rc::refine
