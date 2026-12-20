/*
 * countable_existence.cpp — see countable_existence.h and countable_existence_model.h (EX1: one existence model).
 */

#include "countable_existence.h"
#include "tick_timing.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <print>
#include <string>
#include <utility>
#include <vector>

#include "countable_fitter.h"                                    // rc::CountableFitter (instances, silhouette)
#include "countable_existence_model.h"                           // rc::countable::existence — THE model
#include "../../common/footprint/footprint.h"                    // rc::geom::corners
#include "../../common/dashboard/evidence_monitor.h"             // rc::EvidenceGlobals

namespace rc {

namespace ex  = rc::countable::existence;
namespace pmb = rc::countable::pmb;

CountableExistence::CountableExistence(std::shared_ptr<DSR::DSRGraph> graph, const CountableConfig& cfg)
    : G_(std::move(graph)), cfg_(cfg)
{
    const float depth = cfg_.ai2_prior_depth_m > 0.0f ? cfg_.ai2_prior_depth_m : cfg_.ai2_prior_footprint_m;   // ≤0 = square
    short_side_ = std::min(cfg_.ai2_prior_footprint_m, depth);
    hazard_ = ex::hazard_per_s(cfg_.move_rate_per_day, cfg_.move_scale_m, short_side_);
    std::print("{}: [existence] one model (EX1): hazard {:.3e}/s from [prior.permanence] ({:.5f} moves/day, scale {:.2f} m, "
               "footprint short side {:.2f} m); P_D and clutter from {}\n", cfg_.agent_name, hazard_, cfg_.move_rate_per_day,
               cfg_.move_scale_m, short_side_, cfg_.mask_pd_table_path);
}

bool CountableExistence::ensure_table()
{
    if (not table_ and not table_failed_)
    {
        std::string why;
        bool generic = false;
        table_ = rc::capture::detection_table_or_generic(cfg_.mask_pd_table_path, cfg_.concept_class, &generic, &why);
        if (not table_)
        {
            table_failed_ = true;
            std::print(stderr, "{}: [existence] ★ no detection table ({}): existence is NOT updated and nothing is removed\n",
                       cfg_.agent_name, why);
        }
        else
        {
            rates_.pd = *table_;
            rates_.lambda_fa = table_->clutter_rate;
            if (generic)
                std::print("{}: [existence] class '{}' unmeasured: the GENERIC detection prior (P_D Beta(1/2,1/2), clutter {:.2f}/frame)\n",
                           cfg_.agent_name, cfg_.concept_class, table_->clutter_rate);
        }
    }
    return table_.has_value();
}

void CountableExistence::update_and_remove(CountableFitter& fitter, bool fresh_masks, std::uint64_t mask_stamp_ms,
                                           EvidenceGlobals& ev_g,
                                           const std::function<void(std::uint64_t, const CountableInstance&)>& on_remove)
{
    // One look per NEW mask frame. No frame, no camera pose, no room, or no scene time: nothing was looked at, so nothing changes
    // (the hazard is exact over any interval, so a skipped frame is caught up at the next look).
    if (not fresh_masks or mask_stamp_ms == 0 or not view_ or not fitter.has_room_polygon() or not scene_.known())
        return;
    if (not ensure_table())
        return;

    const auto& poly = fitter.room_polygon();
    view_grid_.set_polygon(poly, short_side_, ex::kViewRes);

    // The known furniture blocks the line of sight (occlusion HOLDS): this class's nodes and every other concept's claims, each
    // with its vertical band. A node never occludes itself (owner id): an object cannot hide behind its own footprint.
    // LS1: each node hides in proportion to its existence p (a phantom duplicate does not hold its twin); a claim of another concept
    // is that concept's published object, p = 1. The share hidden is continuous (pmb::visible_share), not a centre ray.
    pmb::View v = *view_;
    v.occluders.clear();
    std::vector<std::uint64_t> owner;
    for (const auto& [id, inst] : fitter.instances())
    {
        if (not inst.ai2_initialized) continue;
        const auto& st = inst.ai2_belief.state();
        const auto cn = rc::geom::corners(rc::geom::Footprint{st.cx, st.cy, st.w, st.h, st.yaw});
        const auto span = inst.ai2_belief.params().span();
        v.occluders.push_back({{cn[0], cn[1], cn[2], cn[3]}, span.z0(st.H), st.H, inst.p_exists()});
        owner.push_back(id);
    }
    if (claims_)
        for (const auto& cl : *claims_)
        {
            const auto cn = rc::geom::corners(cl.fp);
            v.occluders.push_back({{cn[0], cn[1], cn[2], cn[3]}, cl.z0, cl.z1});
            owner.push_back(0);
        }
    const double a_view = view_grid_.view_area(v);   // κ's support this frame
    occluders_ = v.occluders;
    occluder_owner_ = owner;
    const float  R2 = cfg_.tracker_detection_noise_m * cfg_.tracker_detection_noise_m;

    // ── pass 1: every node's look geometry BEFORE any update (the neighbours enter each other's association at their prior) ──
    struct Look
    {
        std::uint64_t id = 0;
        CountableInstance* inst = nullptr;
        bool looked = false, first = false;
        double dt = -1.0, pf = 0.0, m_cell = 0.0, pd_pred = 0.0;
        float pd = 0.0f, unoccluded = 1.0f, frame = -1.0f;
        int cell = -1;
        Eigen::Vector2f mean;
        Eigen::Matrix2f P;
        Eigen::Vector2f det_mean;                                   // where its mask's centroid is predicted (3d; the centre when off)
        Eigen::Matrix2f det_cov = Eigen::Matrix2f::Zero();          // that prediction's variance (beyond P)
    };
    std::vector<Look> looks;
    for (auto& [id, inst] : fitter.instances())
    {
        if (not inst.ai2_initialized) continue;
        Look lk;
        lk.id = id; lk.inst = &inst;
        // ── elapsed scene time since this node's previous look (ET1: raw stamps through the current mapping) ──────────────────
        if (inst.ex_last_ms != 0 and inst.ex_last_epoch == scene_.epoch)
            lk.dt = scene_.interval_s(inst.ex_last_ms, mask_stamp_ms);
        lk.looked = lk.dt != 0.0;                                   // dt 0: the same capture again, or out of order: not a new look
        lk.first = not (lk.dt > 0.0);                               // first look in this epoch: no interval, no previous outcome

        const auto& bs = inst.ai2_belief.state();
        const auto span = inst.ai2_belief.params().span();
        const auto& S = inst.ai2_belief.covariance();
        lk.P << static_cast<float>(S(0, 0)), static_cast<float>(S(0, 1)), static_cast<float>(S(1, 0)), static_cast<float>(S(1, 1));
        if (not lk.P.allFinite()) lk.P.setZero();                   // a non-finite covariance: the mean alone
        lk.mean = {bs.cx, bs.cy};
        lk.det_mean = lk.mean;
        if (const auto pd = fitter.predicted_detection_frame(inst, mask_stamp_ms); pd) { lk.det_mean = pd->xy; lk.det_cov = pd->cov; }

        // ── the camera's look at this node: P_D over its pose belief, minus what nearer masks of other classes cover ─────────
        if (lk.looked)
        {
            const auto t_sil = rc::sub_stage(&rc::TickTiming::ex_silhouette);   // [timing] silhouette (the occluded share)
            const auto sil = fitter.compute_silhouette_existence(inst);
            inst.dbg_ex_sil_occ = sil.e_occ; inst.dbg_ex_sil_free = sil.e_free; inst.dbg_ex_sil_ndet = sil.n_detectable; inst.dbg_ex_sil_ntotal = sil.n_total;
            inst.dbg_ex_central = sil.central_frac();   // diagnostic only (the model no longer reads centrality)
            const int in_frustum = sil.n_detectable + sil.n_occluded;
            if (in_frustum > 0) lk.unoccluded = static_cast<float>(sil.n_detectable) / static_cast<float>(in_frustum);
        }
        pmb::View vi = v;
        vi.occluders.clear();
        for (std::size_t k = 0; k < v.occluders.size(); ++k)
            if (owner[k] != id) vi.occluders.push_back(v.occluders[k]);
        const pmb::ClassBox box{bs.w, bs.h, span.z0(bs.H), bs.H};
        // step 3: the share in the camera frame from the visibility renderer (Model.FaceObservations), else the angular share
        lk.frame = fitter.frame_share(inst, mask_stamp_ms).value_or(-1.0f);
        lk.pd = pmb::P_D_marginal(rates_, vi, box, poly, lk.mean, lk.P, lk.unoccluded, lk.frame);
        lk.pf = ex::p_false(rates_.lambda_fa, a_view, lk.P + lk.det_cov + R2 * Eigen::Matrix2f::Identity(), cfg_.tracker_gate_mahalanobis);
        // the look is judged at its VIEW CELL's own detectability (a systematic miss from one place lowers that place's P_D)
        lk.cell = ex::view_cell(v.cam, lk.mean, rates_.pd);
        lk.m_cell = ex::cell_reference_pd(rates_.pd, lk.cell);
        if (lk.cell >= 0 and lk.pd > 0.0f)
        {
            const auto it = class_cells_.find(lk.cell);
            lk.pd_pred = ex::cell_p_detect(lk.pd, lk.m_cell, it != class_cells_.end() ? &it->second : nullptr);   // what the gain priced
        }
        looks.push_back(lk);
    }

    // ── each mask is explained ONCE (PH1): the tracker's association shares among this class's nodes, and each node's emission ──
    std::vector<ex::AssocNode> an;
    std::vector<double> emission;
    for (const auto& lk : looks)
    {
        an.push_back({lk.det_mean, lk.P + lk.det_cov + R2 * Eigen::Matrix2f::Identity()});   // the tracker's innovation (3d)
        emission.push_back(static_cast<double>(lk.inst->existence.p_exists()) * lk.pd_pred);   // occupancy E × its predictive P_D, before update
    }
    const auto share = ex::association_shares(an, cfg_.tracker_gate_mahalanobis);

    // ── pass 2: predict, update, decide ──────────────────────────────────────────────────────────────────────────────
    std::vector<std::uint64_t> doomed;
    for (std::size_t n = 0; n < looks.size(); ++n)
    {
        const auto& lk = looks[n];
        if (not lk.looked) continue;
        auto& inst = *lk.inst;
        const std::uint64_t id = lk.id;
        inst.ex_last_ms = mask_stamp_ms;
        inst.ex_last_epoch = scene_.epoch;
        const bool first = lk.first;
        const double dt = lk.dt;
        const double rho = (not first and cfg_.look_acf.valid()) ? cfg_.look_acf(dt) : 0.0;
        const bool hit = inst.frames_since_detection == 0;      // a mask of this class associated to this node this frame
        const double own = share[n][n];
        const ex::Chain absent = ex::absent_chain(lk.pf, rho, ex::neighbour_leak(share, emission, static_cast<int>(n), rho));

        // ── predict, update ───────────────────────────────────────────────────────────────────────────────────────────
        const double L0 = inst.existence.logodds();
        double L = first ? L0 : ex::predict(L0, hazard_, dt);
        double pd_cell = 0.0;
        if (lk.cell >= 0 and lk.pd > 0.0f)
        {
            auto& vd = class_cells_.try_emplace(lk.cell, ex::ViewDetect{}).first->second;   // the class's (step 1c)
            pd_cell = lk.pd_pred * own;   // the predictive BEFORE this look, of a mask that reaches THIS node (logged)
            L += ex::look_log_lr_assoc(hit, lk.pd, lk.m_cell, own, absent, first ? 0 : inst.ex_run, rho, vd);
        }
        // the class factor forgets by the same hazard, towards its prior (a move replaces the object; the newcomer's class is π)
        if (not first and std::isfinite(inst.label_prior_L))
        {
            inst.class_belief.set_max(std::numeric_limits<float>::infinity());
            inst.class_belief.set(static_cast<float>(ex::predict_to_prior(inst.class_belief.logodds(), inst.label_prior_L, hazard_, dt)));
        }
        inst.ex_run = ex::next_run(hit, lk.pd);
        if (std::isfinite(L))
        {
            inst.existence.set_max(std::numeric_limits<float>::infinity());   // no clamp: the hazard bounds L (EX1)
            inst.existence.set(static_cast<float>(L));
        }
        inst.occ_delta_cycle = inst.existence.logodds() - static_cast<float>(L0);
        inst.ex_p_false = static_cast<float>(absent.q);   // P(a hit | ¬E): clutter OR a neighbour's mask (the look gain's p_f)
        inst.ex_own_share = static_cast<float>(own);
        inst.dbg_ex_pdetect = static_cast<float>(pd_cell);
        inst.ex_in_room = ex::in_room_mass(poly, lk.mean, lk.P);

        // ── the decision (owner 12-19, option 2): keep while the data favour the object, p·in-room ≥ ½ (L ≥ 0) ───────────────────────────────────────────────
        const float p_room = inst.p_exists() * inst.ex_in_room;
        if (fitter.should_log(inst))
            std::print("[{}] [existence] L={:.2f} p={:.3g} | {} P_D={:.3f} (table {:.3f}, cell {}, unoccluded {:.2f}, own share {:.3f}) "
                       "p_f={:.2e} P(hit|absent)={:.2e} rho={:.2f} dt={:.3f}s | in-room {:.2f}\n",
                       inst.node_name, inst.existence.logodds(), inst.p_exists(), hit ? "hit " : "miss", pd_cell, lk.pd, lk.cell,
                       lk.unoccluded, own, lk.pf, absent.q, rho, first ? 0.0 : dt, inst.ex_in_room);
        if (not hit)
            fitter.log_existence_cycle(inst);   // an unobserved node gets no fit row: keep its existence trajectory on record
        if (not ex::keep(p_room))
            doomed.push_back(id);
    }
    ev_g.removals     += static_cast<int>(doomed.size());   // EvidenceMonitor counters
    ev_g.removals_cum += static_cast<long>(doomed.size());
    for (const std::uint64_t id : doomed)
    {
        const auto t_rm = rc::sub_stage(&rc::TickTiming::ex_removal);   // [timing] removal + graph delete
        if (auto it = fitter.instances().find(id); it != fitter.instances().end())
        {
            std::print("{}: [existence] removing {} id={}: P(exists) x in-room = 0 (L={:.1f}, in-room {:.2f}), keeping it has no value\n",
                       cfg_.agent_name, cfg_.concept_class, id, it->second.existence.logodds(), it->second.ex_in_room);
            // Record BEFORE teardown, while the existence state that justified the kill is readable.
            if (on_remove) on_remove(id, it->second);
            it->second.affordance.remove();
            it->second.approach.remove();   // K2b: its approach node goes with it
        }
        fitter.forget_node(id);
        G_->delete_node(id);
    }
}

float CountableExistence::look_p_detect(const CountableInstance& inst, std::uint64_t id, const std::vector<Eigen::Vector2f>& poly,
                                        const Eigen::Vector2f& cam, float heading)
{
    if (not inst.ai2_initialized or not ensure_table()) return 0.0f;
    pmb::View v;
    if (view_) { v.hfov = view_->hfov; v.cam_z = view_->cam_z; }   // the same camera, at the hypothetical standpoint (same height)
    v.cam = cam;
    v.heading = heading;
    for (std::size_t k = 0; k < occluders_.size(); ++k)
        if (occluder_owner_[k] != id) v.occluders.push_back(occluders_[k]);
    const auto& bs = inst.ai2_belief.state();
    const auto span = inst.ai2_belief.params().span();
    const auto& S = inst.ai2_belief.covariance();
    Eigen::Matrix2f P;
    P << static_cast<float>(S(0, 0)), static_cast<float>(S(0, 1)), static_cast<float>(S(1, 0)), static_cast<float>(S(1, 1));
    if (not P.allFinite()) P.setZero();
    const Eigen::Vector2f mean{bs.cx, bs.cy};
    const pmb::ClassBox box{bs.w, bs.h, span.z0(bs.H), bs.H};
    const float pd = pmb::P_D_marginal(rates_, v, box, poly, mean, P);
    const int cell = ex::view_cell(cam, mean, rates_.pd);
    const auto it = class_cells_.find(cell);
    return static_cast<float>(ex::cell_p_detect(pd, ex::cell_reference_pd(rates_.pd, cell), it != class_cells_.end() ? &it->second : nullptr)
                              * std::clamp(inst.ex_own_share, 0.0f, 1.0f));   // PH1: of a mask that reaches THIS node
}

std::optional<int> CountableExistence::view_cell_at(const Eigen::Vector2f& x)
{
    if (not view_ or not ensure_table()) return std::nullopt;
    const int c = ex::view_cell(view_->cam, x, rates_.pd);
    return c >= 0 ? std::optional<int>(c) : std::nullopt;
}

float CountableExistence::look_p_false(const CountableInstance& inst, const std::vector<Eigen::Vector2f>& poly)
{
    if (inst.ex_p_false >= 0.0f) return inst.ex_p_false;
    if (not inst.ai2_initialized or not ensure_table()) return 0.0f;
    double area = 0.0;   // the room's area (shoelace)
    for (std::size_t i = 0, j = poly.empty() ? 0 : poly.size() - 1; i < poly.size(); j = i++)
        area += static_cast<double>(poly[j].x()) * poly[i].y() - static_cast<double>(poly[i].x()) * poly[j].y();
    area = 0.5 * std::abs(area);
    const auto& S = inst.ai2_belief.covariance();
    Eigen::Matrix2f P;
    P << static_cast<float>(S(0, 0)), static_cast<float>(S(0, 1)), static_cast<float>(S(1, 0)), static_cast<float>(S(1, 1));
    if (not P.allFinite()) P.setZero();
    const float R2 = cfg_.tracker_detection_noise_m * cfg_.tracker_detection_noise_m;
    return static_cast<float>(ex::p_false(rates_.lambda_fa, area, P + R2 * Eigen::Matrix2f::Identity(), cfg_.tracker_gate_mahalanobis));
}

}  // namespace rc
