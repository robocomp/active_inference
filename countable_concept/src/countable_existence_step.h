// countable_existence_step.h — the existence update's PURE half (pass 2 of CountableExistence::update_and_remove), shared by the agent
// and the tracker tape replay (tools/replay/tracker_replay.cpp), so a replay re-decides every removal with the code the agent ran.
//
// The cut (Fable step 1 instrument, 2026-12-20). Pass 1 of a mask frame computes each node's LOOK GEOMETRY: P_D over the pose belief
// (the detection table, line of sight through walls and furniture, the renderer's frame share), p_f, the view cell, the predicted
// mask centroid. It reads the graph, the camera pose, the renderer and the other nodes, so the tape RECORDS it (LookIn). Pass 2 —
// association shares, emissions, predict, update, the class factor's forgetting, keep / delete — reads only LookIn, each node's
// carried existence state and the class's pooled view-cell detectability; that is `step` below. The agent calls it on its own
// instances; the replay calls it on the state it carries forward from the tape, so a changed decision rule (or a changed step) can be
// judged on any tape recorded with this event.
//
// What the tape cannot give: pass 1 depends on the beliefs (P, the renderer's frame share), so a counterfactual that changes a belief
// replays pass 2 on the RECORDED geometry — exact for the decision rules, an approximation for engine changes (stated, as the tracker
// replay states its own limits).
#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <span>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "countable_existence_model.h"                     // rc::countable::existence (THE model)
#include "countable_wall_mount.h"                          // rc::mounted_in_room
#include "countable_class_evidence.h"                      // rc::countable::existence_p
#include "../../common/capture_clock/capture_clock.h"      // rc::capture::LookAcf
#include "../../common/existence_belief/existence_belief.h"

namespace rc::countable::existence
{

// One node's look this mask frame (pass 1's output). Recorded on the tape for every initialised node, looked or not: a node not
// looked at this frame still takes part in the others' association (its prior position) and emission.
struct LookIn
{
    std::uint64_t id = 0;
    std::string   node;
    bool   looked = false, first = false;   // a new look (dt ≠ 0); the first in this scene-time epoch (no interval, no outcome)
    double dt = -1.0;                       // scene seconds since its previous look
    bool   hit = false;                     // a mask of this class was associated to it this frame (frames_since_detection == 0)
    float  pd = 0.0f;                       // P_D over the pose belief (table × line of sight × frame share), before the view cell
    double pf = 0.0;                        // P(a clutter mask lands in its gate | ¬E)
    int    cell = -1;                       // its view cell (−1: none)
    double m_cell = 0.0;                    // that cell's reference P_D (the table's)
    Eigen::Vector2f mean = Eigen::Vector2f::Zero();      // pose belief mean (cx, cy) and its covariance
    Eigen::Matrix2f P = Eigen::Matrix2f::Zero();
    Eigen::Vector2f det_mean = Eigen::Vector2f::Zero();  // the predicted mask centroid (3d; the mean when off) and its variance
    Eigen::Matrix2f det_cov = Eigen::Matrix2f::Zero();
    float  unoccluded = 1.0f, frame = -1.0f;            // diagnostics of pd (the silhouette's unoccluded share, the frame share)
};

// What pass 2 carries per node between frames, and the class-factor inputs another channel sets.
struct NodeState
{
    rc::exist::ExistenceBelief* occ = nullptr;   // occupancy: carried by this step alone (and set at birth)
    rc::exist::ExistenceBelief* cls = nullptr;   // the class factor: moved by the shape evidence elsewhere; forgotten here
    int*  run = nullptr;                         // the detector chain's previous outcome
    bool  label_in_occupancy = false;
    float label_prior_L = 0.0f;
    // Answered by a person (ask-when-unsure, 2026-12-27): "is it there?" and "is it a <class>?". An answered factor is neither forgotten
    // nor updated here; what the look says about the occupancy goes out as LookOut::look_llr, for the answer's own ledger.
    bool  occ_answered = false, cls_answered = false;
};

struct Params
{
    double hazard = 0.0;                         // [1/s]
    double gate_chi2 = 0.0;                      // the tracker's Mahalanobis gate
    float  R2 = 0.0f;                            // the tracker's detection noise, squared
    const rc::capture::LookAcf* acf = nullptr;   // the look autocorrelation (null or invalid ⇒ ρ = 0)
    rc::WallMount mount{};                       // a class that hangs flush on a wall belongs to the room at its wall (default: not mounted)
};

// Pass 2's result per node (index-aligned with the looks).
struct LookOut
{
    bool   looked = false;
    double L0 = 0.0, L = 0.0;       // occupancy log-odds before the predict and after the update
    double pd_cell = 0.0;           // the predictive P_D of a mask that reaches THIS node (logged)
    double own = 1.0;               // its own association share
    double absent_q = 0.0;          // P(a hit | ¬E): clutter or a neighbour's mask (the look gain's p_f)
    float  in_room = 1.0f;          // the pose belief's mass inside the room
    float  p_room = 0.0f;           // P(occupied) × in-room after the update (the keep decision's number)
    bool   keep = true;             // the decision (owner 12-19 option 2)
    double rho = 0.0;               // the ρ step applied (0 on a first look or without a valid ACF)
    int    run0 = 0;                // the carried run state at the look (passed to look_log_lr_assoc when the look term applies; 0 on a first look)
    double L_pred = 0.0;            // L after the predict, before the look term (= L0 on a first look)
    double look_llr = 0.0;          // the look term itself: log P(outcome | there) / P(outcome | not there); 0 when nothing could be said
};

// One mask frame's existence step as the tape records it (countable_tracker_tape.h ExistEv): the inputs pass 2 read, each node's
// carried state before and the live result after (the replay's bit-for-bit check), and the removals the agent made.
struct NodeRec
{
    float L_occ0 = 0.0f, L_cls0 = 0.0f;          // occupancy and class log-odds when pass 2 started
    std::int32_t run0 = 0;
    bool  label_in_occupancy = false;
    float label_prior_L = 0.0f;
    float L_occ1 = 0.0f, L_cls1 = 0.0f;          // after it
    float in_room = 1.0f, p_room = 0.0f;
    bool  keep = true;
};
struct FrameRecord
{
    std::uint64_t stamp_ms = 0;
    double hazard = 0.0, gate_chi2 = 0.0;
    float  R2 = 0.0f;
    std::vector<Eigen::Vector2f> poly;
    std::vector<LookIn>  looks;
    std::vector<NodeRec> nodes;                  // index-aligned with looks
    std::vector<std::uint64_t> removed;          // the ids this frame deleted (keep == false)
};

using ClassCells = std::map<int, ViewDetect>;    // the class's pooled view-cell detectability (Fable step 1c)

// Pass 2 of one mask frame. Mutates the carried state (occ, cls, run) of the looked nodes and the class cells; returns the decisions.
inline std::vector<LookOut> step(std::span<const LookIn> looks, std::span<const NodeState> st, ClassCells& cells, const Params& prm,
                                 const std::vector<Eigen::Vector2f>& poly)
{
    const std::size_t n_looks = looks.size();
    std::vector<LookOut> out(n_looks);
    // the predictive P_D of each look at its view cell, BEFORE any update this frame (what the gain priced)
    std::vector<double> pd_pred(n_looks, 0.0);
    for (std::size_t n = 0; n < n_looks; ++n)
    {
        const auto& lk = looks[n];
        if (lk.cell >= 0 and lk.pd > 0.0f)
        {
            const auto it = cells.find(lk.cell);
            pd_pred[n] = cell_p_detect(lk.pd, lk.m_cell, it != cells.end() ? &it->second : nullptr);
        }
    }
    // each mask is explained ONCE (PH1): the tracker's association shares among this class's nodes, and each node's emission
    std::vector<AssocNode> an;
    std::vector<double> emission;
    for (std::size_t n = 0; n < n_looks; ++n)
    {
        const auto& lk = looks[n];
        an.push_back({lk.det_mean, lk.P + lk.det_cov + prm.R2 * Eigen::Matrix2f::Identity()});   // the tracker's innovation (3d)
        emission.push_back(static_cast<double>(st[n].occ->p_exists()) * pd_pred[n]);   // occupancy E × its predictive P_D, before update
    }
    const auto share = association_shares(an, prm.gate_chi2);
    const bool acf_ok = prm.acf != nullptr and prm.acf->valid();

    for (std::size_t n = 0; n < n_looks; ++n)
    {
        const auto& lk = looks[n];
        auto& o = out[n];
        o.looked = lk.looked;
        o.L0 = o.L = st[n].occ->logodds();
        if (not lk.looked) continue;
        const bool first = lk.first;
        const double dt = lk.dt;
        const double rho = (not first and acf_ok) ? (*prm.acf)(dt) : 0.0;
        const double own = share[n][n];
        const Chain absent = absent_chain(lk.pf, rho, neighbour_leak(share, emission, static_cast<int>(n), rho));

        double L = first or st[n].occ_answered ? o.L0 : predict(o.L0, prm.hazard, dt);
        o.rho = rho;
        o.run0 = first ? 0 : static_cast<int>(*st[n].run);
        o.L_pred = L;
        if (lk.cell >= 0 and lk.pd > 0.0f)
        {
            auto& vd = cells.try_emplace(lk.cell, ViewDetect{}).first->second;
            o.pd_cell = pd_pred[n] * own;   // the predictive BEFORE this look, of a mask that reaches THIS node
            o.look_llr = look_log_lr_assoc(lk.hit, lk.pd, lk.m_cell, own, absent, first ? 0 : *st[n].run, rho, vd);
            if (not st[n].occ_answered) L += o.look_llr;
        }
        // the class factor forgets by the same hazard, towards its prior (a move replaces the object; the newcomer's class is π)
        if (not first and not st[n].cls_answered and std::isfinite(st[n].label_prior_L))
        {
            st[n].cls->set_max(std::numeric_limits<float>::infinity());
            st[n].cls->set(static_cast<float>(predict_to_prior(st[n].cls->logodds(), st[n].label_prior_L, prm.hazard, dt)));
        }
        *st[n].run = next_run(lk.hit, lk.pd);
        if (std::isfinite(L))
        {
            st[n].occ->set_max(std::numeric_limits<float>::infinity());   // no clamp: the hazard bounds L (EX1)
            st[n].occ->set(static_cast<float>(L));
        }
        o.L = st[n].occ->logodds();
        o.own = own;
        o.absent_q = absent.q;
        o.in_room = rc::mounted_in_room(in_room_mass(poly, lk.mean, lk.P), poly, lk.mean, lk.P, prm.mount);
        // the decision (owner 12-19 option 2, read 12-20): keep while the OCCUPANCY data favour the object, p_occ·in-room ≥ ½ (L ≥ 0).
        // The class factor does not enter: it has its own removal on its own evidence (apply_class_factor). With the product here a
        // newborn (L_occ 0, p_label_true 0.8) started at 0.4, on the deletion side (live 12-20: "removing sofa … L=0.3").
        o.p_room = st[n].occ->p_exists() * o.in_room;
        o.keep = keep(o.p_room);
    }
    return out;
}

}  // namespace rc::countable::existence
