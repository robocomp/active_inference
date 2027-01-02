/*
 *    Copyright (C) 2026 by RoboComp CORTEX Team
 *
 *    This file is part of RoboComp
 *
 *    RoboComp is free software: you can redistribute it and/or modify
 *    it under the terms of the GNU General Public License as published by
 *    the Free Software Foundation, either version 3 of the License, or
 *    (at your option) any later version.
 *
 *    RoboComp is distributed in the hope that it will be useful,
 *    but WITHOUT ANY WARRANTY; without even the implied warranty of
 *    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *    GNU General Public License for more details.
 *
 *    You should have received a copy of the GNU General Public License
 *    along with RoboComp.  If not, see <http://www.gnu.org/licenses/>.
 */

/**
 * SpecificWorker — door_concept agent
 *
 * Implements the Active Inference loop described in ../CONCEPT_AGENT_RECIPE.md:
 *
 *  ① Read sensing attributes from DSR door nodes
 *  ② Update the historical sample queue with fresh near-surface candidates
 *  ③ Run gradient-descent steps on the 7-param generative model (SDF + FE)
 *  ④ Write updated model parameters back to DSR (RT edge + geometry attrs)
 *  ⑤ Check convergence and set model_stable_att
 *  ⑥ Compute epistemic action proposals (viewpoint → mission-controller)
 *  ⑦ Detect divergence and set request_full_sample_att
 */

#include "../../common/room_transition/startup_recall.h"   // warm start
#include "door_close_clear.h"   // close: P(clear of the leaf's swing)
#include "door_leaf_memory.h"   // the leaf side as a remembered probability; the side-weighted swept arc
#include "phantom_bridge.h"   // private phantom memory
#include "../../common/ltsm_topology/topology_decode.h"
#include "door_note_reader.h"   // remembered_door notes
#include "core/room_door_count.h"   // a room has doors: the room-level door posterior (room-door-belief spec Part A)
#include "specificworker.h"

#include "../../common/config_report/config_read.h"   // rc::cfg::Reader (SHARED)
#include "../../common/room_resolve/room_resolve.h"   // rc::room:: current_room / is_proto / is_proto_mirror
#include "../../common/room_transition/exit_fact.h"   // rc::exit_fact: the crossing chain (links 2-3)

#include "../../common/detectability/detectability.h"   // rc::detect — the YOLO inverse model
#include "../../common/contour_edge/contour_edge_check.h"   // rc::edges — classifier-free check
#include "../../common/contour_edge/contour_depth_check.h"  // rc::edges — its metric half
#include "../../common/detect_probe/detect_probe.h"   // rc::probe — the detector's truth table (SHARED)

#include "../../common/diag_log/rotating_csv.h"   // keep the previous run instead of wiping it

#include "../../common/dashboard/belief_certainty.h"   // rc::dash::fill_certainty (SHARED)

#include "../../common/obj/convergence.h"   // rc::converge::step (SHARED)

#include "../../common/dashboard/belief_series.h"   // rc::dash::publish_belief_series (SHARED)

#include "../../common/birth_surprise/residual_field_reader.h"   // rc::read_residual_field (SHARED)

#include "../../common/peripheral_channel/peripheral_channel.h"   // THE shared ricoh path
#include "../../common/exclusion/exclusion.h"   // rc::exclusion — the SHARED no-two-objects rule
#include "../../common/exclusion/exclusion.h"   // rc::exclusion:: (SHARED)

#include "../../common/footprint/footprint.h"   // rc::geom:: Footprint / overlap_ratio (SHARED)
#include "../../common/track/merge_instances.h"   // rc::track::merge_overlapping — the SHARED merge sweep
#include "../../common/instance_tracker/birth_evidence.h"   // rc::birth:: the shared CREATE policy
#include "../../common/nbv/graph_obstacles.h"   // rc::nbv::collect_graph_obstacles — shared, DSR-side
#include "door_card.h"   // make_card(): this agent's perception card
#include "../../common/perception_card/card_io.h"   // write_card_file
#include "door_dof.h"   // rc::kDoorDofs — names/units for the BeliefInspector rows
#include "door_leaf_visibility.h"   // rc::door::crossing_logodds (Task D2)
#include "../../common/graph_provenance/creation_stamp.h"   // rc::provenance::now_ms — the recorded cycle's wall clock

#include <opencv2/core/utility.hpp>   // cv::setNumThreads
#include <limits>   // numeric_limits<int>::max — the disabled tracker death counter
#include <QTimer>
#include <QSettings>   // persist the standalone dashboard window geometry
#include <QByteArray>
#include <QFont>
#include <QFontMetrics>
#include <QHBoxLayout>
#include <QPushButton>
#include <QLabel>
#include <QComboBox>
#include <QVBoxLayout>
#include <QDateTime>   // wall-clock ms for the primary-input (masks) stream gate
#include <filesystem>
#include <print>
#include <cstdlib>   // std::_Exit — crash-free terminal shutdown
#include <thread>    // brief DDS flush before _Exit
#include <chrono>
#include <fstream>   // per-cycle detection-slice diagnostic CSV
#include <ranges>
#include <charconv>  // locale-independent parsing of etc/door_identities.csv (CLAUDE.md)
#include <locale>    // classic-locale writers
#include <format>
#include <iostream>  // std::cout/cerr flush

#include <algorithm>
#include <cmath>
#include <sstream>
#include <array>
#include <vector>
#include <unordered_set>

// DSR attribute name tags — generated from dsr_attr_name.h
#include <dsr/api/dsr_api.h>

namespace {
// door-passable spec step 0: the parts of P(passable), appended to the approach and cross why-lines.
std::string passable_parts(const rc::door::InteractionState& st)
{
    const double l0 = st.p_open_logit_w0;
    const double p0 = std::isfinite(l0) ? (l0 >= 0 ? 1.0 / (1.0 + std::exp(-l0)) : std::exp(l0) / (1.0 + std::exp(l0))) : -1.0;
    return std::format(" | P(passable) parts: σ_w {:.3f} m (post {:.3f}, model {:.3f}); at σ_w 0: {:.2f}; φ curve {} pts",
                       std::sqrt(st.sigma_w_post * st.sigma_w_post + st.sigma_w_model * st.sigma_w_model),
                       st.sigma_w_post, st.sigma_w_model, p0, st.phi_curve_n);
}

// Scalar model-uncertainty readout for model_uncertainty_att / the dashboard: the sum of the belief's
// per-DOF posterior stds from the AI2 covariance Σ over the wall-frame [s,w,h] (along-wall offset + panel
// width + height). Shrinks as the robot gathers viewpoints (mostly s, as the door is localised).
float belief_uncertainty(const rc::DoorInstance& inst)
{
    if (not inst.ai2_initialized)
        return 0.0f;
    const auto& S = inst.ai2_belief.covariance();
    const auto sd = [&](int i) { return std::sqrt(std::max(0.0f, S(i, i))); };
    return sd(0) + sd(1) + sd(2);
}

// (footprint_of / footprint_overlap_ratio / point_in_quad — the merge and birth geometry — moved with the tracker
// slice into the DoorCore: src/core/door_core.cpp.)

// Tracker lifecycle event log (etc/door_events.csv) — makes birth/merge/prune/suppress visible so the
// "create then remove" churn can be diagnosed from a file, not stdout. seq gives ordering.
rc::door::DoorDecisionLog* g_decisions = nullptr;   // the worker's decision log while enabled (set in initialize())

void log_tracker_event(const char* ev, std::uint64_t id, float x, float y, const std::string& note,
                       const std::string& name = {})
{
    // The same lifecycle events into the binary decision log (decision_log.h), with the position as raw doubles.
    if (g_decisions != nullptr and g_decisions->enabled())
    {
        using K = rc::door::DoorDecisionKind;
        static const std::unordered_map<std::string_view, K> kinds{
            {"BIRTH", K::Birth}, {"SUPPRESS", K::Suppress}, {"MERGE", K::Merge}, {"REMOVE", K::Remove},
            {"REACQUIRE", K::Reacquire}, {"RELEASE", K::Release}, {"RESTORE", K::Restore}};
        if (const auto k = kinds.find(ev); k != kinds.end())
            g_decisions->record(k->second, id, name, x, y, 0, 0, note);
    }
    static std::ofstream f = [] { std::ofstream o; rc::diag::open_rotating(o, "etc/door_events.csv");
                                   o << "seq,event,id,x,y,note\n"; return o; }();
    static int seq = 0;
    f << seq++ << ',' << ev << ',' << id << ',' << x << ',' << y << ',' << note << '\n';
    f.flush();
}

}  // namespace


// ─── Constructor / Destructor ─────────────────────────────────────────────────

SpecificWorker::SpecificWorker(const ConfigLoader& configLoader,
                               TuplePrx tprx,
                               bool startup_check)
    : GenericWorker(configLoader, tprx),
      startup_check_flag(startup_check)
{
    if (startup_check_flag)
    {
        this->startup_check();
        return;
    }

    // Startup sanity check of the wall-frame [s,w,h] belief AND the aperture/leaf geometry (mirrors
    // bottle_concept). Non-fatal — but say so loudly rather than discarding the result, because a FAIL here
    // means every SDF, silhouette and projected ROI downstream is computed against the wrong panel.
    if (not rc::DoorBelief::self_test())
        std::print("door_concept: *** DoorBelief::self_test FAILED — panel geometry is NOT trustworthy ***\n");

    load_config(configLoader);

    // Registered rather than read raw, so the period appears in the startup table like every
    // other key. req() keeps the throw-if-missing behaviour: a period is not something to
    // default silently.
    int period = 0;
    rc::cfg::Reader(configLoader, "door_concept").req("Period.Compute", period,
            "GRAFCET step period (ms) for every state of this agent's state machine");

    states["Waiting"] = std::make_unique<GRAFCETStep>("Waiting", period,
        std::bind(&SpecificWorker::waiting_loop, this),
        std::bind(&SpecificWorker::waiting_enter, this));
    states["Operating"] = std::make_unique<GRAFCETStep>("Operating", period,
        std::bind(&SpecificWorker::operating_loop, this),
        std::bind(&SpecificWorker::operating_enter, this));
    states["Degraded"] = std::make_unique<GRAFCETStep>("Degraded", period,
        std::bind(&SpecificWorker::degraded_loop, this),
        std::bind(&SpecificWorker::degraded_enter, this));

    // Compute → Waiting on start
    states["Compute"]->addTransition(states["Compute"].get(), SIGNAL(entered()), states["Waiting"].get());
    // Waiting → Operating when all required peers are ready
    states["Waiting"]->addTransition(this, SIGNAL(presenceReady()), states["Operating"].get());
    // Operating → Degraded when a required peer is lost
    states["Operating"]->addTransition(this, SIGNAL(presenceLost()), states["Degraded"].get());
    // Degraded → Waiting immediately (self-kill scheduled inside degraded_enter)
    states["Degraded"]->addTransition(states["Degraded"].get(), SIGNAL(entered()), states["Waiting"].get());

    statemachine.addState(states["Waiting"].get());
    statemachine.addState(states["Operating"].get());
    statemachine.addState(states["Degraded"].get());

    statemachine.setChildMode(QState::ExclusiveStates);
    statemachine.start();

    const auto err = statemachine.errorString();
    if (err.length() > 0)
    {
        qWarning() << err;
        throw err;
    }
}

SpecificWorker::~SpecificWorker()
{
    request_shutdown();
    std::print("door_concept: SpecificWorker destroyed.\n");
}

void SpecificWorker::request_shutdown()
{
    if (shutting_down_.exchange(true))
        return;
    const auto self_scope = input_snapshot_.self_scope();

    // ★SEVER THE GRAPH CALLBACKS BEFORE ANY TEARDOWN. This agent connects del_node_signal to del_node_slot,
    // and cleanup_owned_nodes() below calls G->delete_node() — from the MAIN thread, where emitter and
    // receiver share a thread and Qt's Auto connection therefore resolves to DIRECT. So the slot re-enters
    // synchronously while the object is being torn down. bottle_concept severed the callbacks here and
    // wrote down the symptom it was fixing ("a del_node delta ... on this already-destructing object — the
    // exit segfault"); the other six kept the connection live. Dropping inner_eigen_ afterwards (while G is
    // still fully alive) also unsubscribes its internal graph signals cleanly.
    if (G)
        disconnect(G.get(), nullptr, this, nullptr);

    save_window_settings();
    save_dashboard_geometry();
    save_strip_geometry();       // …nor is the compact belief strip   // the standalone dashboard is not in `windows`, so save it explicitly

    cleanup_owned_nodes();

    // Task 8: persist the decision costs learned this run (graceful exits only; SIGKILL loses them, like the nodes).
    if (core_)
    {
        // (The costs and the detector rates are FIXED within a session and are NOT written back: etc/door_costs.csv is written offline
        //  by tools/door_costs_from_logs.py from etc/door_cost_events.csv, the rates by tools/fit_detector_envelopes.py.)
        save_identities();   // the learned change hazard + name counter to this agent's node, for ltsm (step_door_memory)
        step_phantom_save();
    }

    // Flush the diagnostics' tails (up to 63 buffered rows each): exit is std::_Exit and this worker is never
    // deleted, so no ofstream destructor runs. Same thread as compute() (Qt timer), so no write can race this.
    anchor_frames_.close();
    g_decisions = nullptr;
    decision_log_.close();
    input_snapshot_.close();   // flush the input tape (records are whole on disk already; this closes the file)
    if (anchor_log_.is_open()) anchor_log_.close();

    // Drop the InnerEigenAPI now (the fitter only holds a raw pointer and is null-guarded): letting it
    // destruct later with the rest of the object can fault inside DSR. Mirrors bottle_concept.
    inner_eigen_.reset();
}

void SpecificWorker::terminal_shutdown()
{
    static std::atomic<bool> terminating{false};
    if (terminating.exchange(true))
        return;   // _Exit is coming; never run this twice

    // SHARED (common/agent_exit) — the reasoning for every step, including why G->reset() cannot be skipped,
    // now lives with the code instead of in seven copies of the same comment block.
    rc::agent::terminal_exit([this] { request_shutdown(); },
                             [this] { if (G) G->reset(); });
}

// Persist/restore the standalone dashboard window's geometry. The generated save_window_settings()
// only covers the QMainWindow(s) in `windows`; our extracted top-level widget is separate, so we
// carry its own QSettings entry (mirrors room_concept's RoomViewer).
void SpecificWorker::restore_dashboard_geometry()
{
    if (not dashboard_window_)
        return;
    QSettings settings(QStringLiteral("RoboComp"), QStringLiteral("door_concept"));
    const QByteArray geom = settings.value(QStringLiteral("DashboardWindow_geometry")).toByteArray();
    if (not geom.isEmpty())
        dashboard_window_->restoreGeometry(geom);
    else
        dashboard_window_->resize(1180, 900);
}

void SpecificWorker::save_dashboard_geometry() const
{
    if (not dashboard_window_)
        return;
    QSettings settings(QStringLiteral("RoboComp"), QStringLiteral("door_concept"));
    settings.setValue(QStringLiteral("DashboardWindow_geometry"), dashboard_window_->saveGeometry());
    settings.sync();
}

// ─── Compact belief strip ────────────────────────────────────────────────────────────────────────

// One row per instance: the certainty channel (adequacy gap in nats, or ½·ln|Σ| when this agent
// publishes no σ*), p(existence), the FE surprise, and the node's birth stamp. The widget owns the
// history — this only pushes the current instant, on the same ~5 Hz tick as the panels above.
void SpecificWorker::refresh_belief_strip()
{
    // The loop, the REPORTED covariance, the creation-stamp birth time and update_view() are SHARED
    // (common/dashboard/belief_strip.h). What stays is what only this agent knows: where p_exists
    // comes from and which DOF table describes the belief.
    rc::dash::fill_strip(belief_strip_, fitter_->instances(), *G,
        [](rc::BeliefStripRow& r, const auto& inst)
        {
            r.p_exists = inst.belief.p();   // Task 8: THE belief
            rc::dash::fill_certainty(r, inst.ai2_belief.covariance_reported(), rc::kDoorDofs);
        });
}

void SpecificWorker::restore_strip_geometry()
{
    if (not strip_window_)
        return;
    QSettings settings(QStringLiteral("RoboComp"), QStringLiteral("door_concept"));
    const QByteArray geom = settings.value(QStringLiteral("BeliefStripWindow_geometry")).toByteArray();
    if (not geom.isEmpty())
        strip_window_->restoreGeometry(geom);
    else
        strip_window_->resize(520, 210);   // small ON PURPOSE — meant to sit in a corner, always open
}

void SpecificWorker::save_strip_geometry() const
{
    if (not strip_window_)
        return;
    QSettings settings(QStringLiteral("RoboComp"), QStringLiteral("door_concept"));
    settings.setValue(QStringLiteral("BeliefStripWindow_geometry"), strip_window_->saveGeometry());
    settings.sync();
}


// ─── Initialisation ──────────────────────────────────────────────────────────

void SpecificWorker::initialize()
{
    std::print("door_concept: initialize()\n");

    // Shadow-mode birth/death record (CONCEPT_AGENT_LIFECYCLE.md §4.2). Recording only — see
    // log_phantom_event(). Truncating: one file per run.
    phantom_log_.open("etc/door_phantom_events.csv");
    if (cfg_.decision_log)
    {
        if (decision_log_.open("etc/door_decisions.bin"))
            g_decisions = &decision_log_;
        else
            std::print("door_concept: could NOT open etc/door_decisions.bin — the decision log is off this run\n");
    }
    // Task 8 fix 3: the interaction anchor's measured cycles, truncated here (one file per run; replay_anchor_frames).
    // Final review I-4: a development instrument, DoorConcept.AnchorFrameRecord (default off).
    if (cfg_.anchor_frame_record and not anchor_frames_.open("etc/anchor_frames.bin"))
        std::print("door_concept: [anchor] could NOT open etc/anchor_frames.bin — the anchor's frame record is off this run\n");
    GenericWorker::initialize();

    // OpenCV's helper threads spin while they wait for work, and here they only get single small images (one crop, one frame's colour
    // conversion): measured 2027-01-02, 11-16 % of an object agent's CPU was that waiting. One thread, as the calls run inline then.
    cv::setNumThreads(1);
 
    // Ignore payload attributes in local graph updates to avoid unnecessary copying and processing of potentially large data
    G->set_ignored_attributes<cam_rgb_att, cam_depth_att, laser_X_att, laser_Y_att, laser_Z_att>();
    qInfo() << "Ignoring DSR RGBD payload attributes cam_rgb/cam_depth in local graph updates";


    if (not G)
    {
        qWarning() << "door_concept: DSR graph not available in initialize()";
        return;
    }
    // Input recording: latch from here (the startup sweep and the identity load below are its first events); the
    // file itself is opened at the end of initialize(), once the effective config has been published.
    if (cfg_.record_inputs)
        input_snapshot_.arm(static_cast<std::uint32_t>(agent_id));
    const auto self_scope = input_snapshot_.self_scope();   // initialize()'s deletes are ours

    // ★THE WHOLE PRESENCE PROTOCOL IS SHARED (common/concept_presence). The 134 lines that used to sit here
    // were byte-identical across hood/refrigerator/table and differed elsewhere only in comment wording — while
    // hiding two agents that had SILENTLY DROPPED a rule (chair and door swept their own live affordances on
    // every Degraded bounce). The four rules it encodes, and the gate state the transitions own
    // (operating_since_ms / stall_reported / degraded_from_input / first_operating_done), now live with the code
    // that enforces them; only the seams below are this agent's.
    presence_protocol_.wire(
        presence_coordinator_, &statemachine, this, configLoader, G, static_cast<std::uint32_t>(agent_id),
        {
            .shutting_down      = [this] { return shutting_down_.load(); },
            // This agent POLLS a graph node for its primary input (no free-running reader thread), so the
            // ingest must be pumped while Waiting or liveness never advances.
            .pump_primary_input = [this] { if (mask_ingestor_) mask_ingestor_->refresh(); },
            .primary_age_ms     = [this] { return mask_ingestor_ ? mask_ingestor_->ms_since_last_frame() : -1; },
            .primary_live       = [this] { return masks_stream_live(); },
            .primary_stalled    = [this](std::int64_t *age) { return masks_stream_stalled(age); },
            .emit_ready         = [this] { emit presenceReady(); },
            .emit_lost          = [this] { emit presenceLost(); },
            .compute            = [this] { compute(); },
            .terminal_shutdown  = [this] { terminal_shutdown(); },
            // One-shot, POST-SYNC: leftovers from a crashed previous run. The initialize() sweep can run before
            // those nodes arrive from the persistent DSR server, and this fires before the first compute().
            .on_first_operating = [this] {
                const auto self_scope = input_snapshot_.self_scope();
                const auto before = input_snapshot_.armed() ? own_node_ids() : std::vector<std::uint64_t>{};
                remove_stale_affordance_nodes();
                // Anchors a SIGKILLed previous run left hanging from the robot (they may sync in after initialize()).
                if (G) rc::interaction::sweep_stale(*G, agent_id);
                if (input_snapshot_.armed())
                {
                    const auto after = own_node_ids();
                    std::vector<std::uint64_t> removed;
                    std::ranges::set_difference(before, after, std::back_inserter(removed));
                    input_snapshot_.on_owned_swept("first-Operating sweep", std::move(removed));
                }
            },
            .on_optional_peer_lost  = [this](const std::string &name, std::uint32_t id)
                                      { on_optional_peer_lost(name, id); },
            .on_optional_peer_ready = [this](const std::string &name, std::uint32_t id)
                                      { on_optional_peer_ready(name, id); },
        });

    QObject::connect(QCoreApplication::instance(), &QCoreApplication::aboutToQuit,
                     this, &SpecificWorker::terminal_shutdown, Qt::UniqueConnection);

    rt_api_ = G->get_rt_api();
    inner_eigen_ = G->get_inner_eigen_api();
    mask_ingestor_ = std::make_unique<rc::MaskIngestor>(G);
    scene_graph_ = std::make_unique<rc::DoorSceneGraph>(
        G, rt_api_.get(), cfg_, [this] { trigger_graph_layout_twopi(); });

    // Remove any "door*" nodes left behind by a previous (crashed) run so this agent always starts
    // from a clean slate and never adopts a stale/drifted node (the instance tracker re-births them
    // data-driven from masks). Runs BEFORE the graph signals are connected: delete_node() fires
    // del_node_signal synchronously, and del_node_slot dereferences fitter_ — which does not exist yet.
    // Connecting after this sweep (and after fitter_ is built) both avoids that null-deref SIGSEGV and
    // skips a pointless self-notification for our own cleanup deletions.
    const auto own_before_sweep = input_snapshot_.armed() ? own_node_ids() : std::vector<std::uint64_t>{};
    remove_owned_door_nodes();
    // …and any passage anchor (`door_N@robot`) of ours a crashed run left under the robot, with the links our
    // affordances still hold to it. Again once on the first Operating entry (post-sync), like the affordances.
    rc::interaction::sweep_stale(*G, agent_id);
    if (input_snapshot_.armed())
    {
        const auto after = own_node_ids();
        std::vector<std::uint64_t> removed;
        std::ranges::set_difference(own_before_sweep, after, std::back_inserter(removed));
        input_snapshot_.on_owned_swept("startup stale-sweep", std::move(removed));
    }

    // Resolve room node
    if (const auto room = rc::room::current_room(*G); room.has_value())
        room_node_id_ = *room;
    else
        qWarning() << "door_concept: no room node found at startup";

    // The DSR-free decision core (src/core/door_core.h). It reads ONLY the DoorCycleInput, so the snapshot builds one
    // every cycle from here on (recording stays behind DoorConcept.RecordInputs). Its decisions reach the DDEC log and
    // etc/door_events.csv through log_tracker_event — the same writer, at the same point in the cycle, as before.
    // ★BUILT BEFORE THE FITTER: the fit lives in the core (Task 4b), and the DoorFitter (the instance map + the
    // existence probes that still need cortex) builds its instances through it and shares its room polygon.
    input_snapshot_.enable_for_core(static_cast<std::uint32_t>(agent_id));
    core_ = std::make_unique<rc::door::core::DoorCore>(rc::door::core::DoorCoreConfig{cfg_});
    // Task 8: the existence model's tables — the per-camera detector model (spec §8.4: FIXED for the session, refit offline) and the
    // decision's costs (§8.2: FIXED within a session too, written offline). Absent files => the compiled
    // defaults / the no-sample prior; the line names n for each.
    {
        // Existence.OneModel reads the table fitted on the Webots-labelled tapes (Task 5): its zed/ricoh rates differ from the table the
        // flag-off path has always read, so the flag-off decisions must not move — the old file stays the flag-off table, untouched.
        const std::string det_path = cfg_.exist_one_model and std::filesystem::exists("etc/door_detectors_fitted.csv")
                                         ? "etc/door_detectors_fitted.csv" : "etc/door_detectors.csv";
        core_->set_detectors(rc::door::core::load_detectors(det_path));
        core_->set_costs(rc::door::core::CostEstimator::load_or_default("etc/door_costs.csv"));
        const auto t = core_->detectors();
        const auto c = core_->costs().costs(cfg_.exist_max_room_s);
        std::print("door_concept: [existence] loaded {}: zed hit {:.3f} fa {:.4f} (n={:.0f}), ricoh hit {:.3f} "
                   "fa {:.4f} (n={:.0f}), fixed this session; etc/door_costs.csv: C_keep {:.1f} s (n={}), C_delete {:.1f} s (n={})\n",
                   det_path, t.zed.hit_rate, t.zed.false_alarm, t.zed.n_hit_trials, t.ricoh.hit_rate, t.ricoh.false_alarm, t.ricoh.n_hit_trials,
                   c.keep_s, core_->costs().n(rc::door::core::CostEstimator::Kind::Keep), c.delete_ordinary_s,
                   core_->costs().n(rc::door::core::CostEstimator::Kind::DeleteOrdinary));
    }

    // The DSR-bound side of the fit. Owns the instance map; collaborates with the ingestor + scene graph.
    fitter_ = std::make_unique<rc::DoorFitter>(
        G, inner_eigen_.get(), cfg_, mask_ingestor_.get(), scene_graph_.get(), core_->fit());
    {
        rc::door::core::DoorCoreSinks sinks;
        sinks.decision = [](const rc::door::DoorDecision& d)
        {
            using K = rc::door::DoorDecisionKind;
            const auto k = static_cast<K>(d.kind);
            // The per-door leaf-angle row goes to the decision log only (it never had a door_events.csv line); the core
            // stamps it with the same cycle / t_ms the log's own clock carries.
            if (k == K::Phi or k == K::Existence)   // (the per-door existence row: no door_events.csv line either)
            {
                if (g_decisions != nullptr and g_decisions->enabled()) g_decisions->append(d);
                return;
            }
            const char* ev = k == K::Birth ? "BIRTH" : k == K::Suppress ? "SUPPRESS" : k == K::Merge ? "MERGE"
                           : k == K::Reacquire ? "REACQUIRE" : k == K::Remove ? "REMOVE" : k == K::Release ? "RELEASE"
                           : k == K::Restore ? "RESTORE" : "OTHER";
            log_tracker_event(ev, d.door_id, static_cast<float>(d.a), static_cast<float>(d.b), d.note, d.name);
        };
        sinks.diag = [ai2_path = cfg_.ai2_csv_path](const rc::door::core::DiagRow& r)
        {
            if (r.stream == "stdout")
                std::print("{}", r.line);
            else if (r.stream == "door_dets_log.csv")
            {
                // DIAGNOSTIC (merged-vs-single mask), one row per "door" slice per tracker call — rows formatted by
                // the core; the file truncated once per process launch, as before.
                static std::ofstream dcsv = []
                {
                    std::ofstream f; rc::diag::open_rotating(f, "etc/door_dets_log.csv");
                    f << "cycle,n_door_slices,slice_idx,npts,conf,cx,cy,range,trunc_frac,motion_var,"
                         // mask_h: slice height SPAN (m).
                         // ★mask_z0 / mask_z1: the ABSOLUTE height band, which the span alone cannot give. It
                         // decides what a split door means: pieces at 0.0-0.92 and 0.9-2.2 TILE one panel and
                         // should be merged for association; two pieces both starting at 0.0 are competing
                         // claims about the same lower half, which would mean the segmenter can only ever see
                         // the bottom — and then downgrading them is right rather than merging them.
                         // mask_row0 / mask_row1: the ZED mask's top and bottom IMAGE row (nan: a 360 slice), for the segmentation width
                         "mask_h,mask_z0,mask_z1,mask_row0,mask_row1\n";
                    return f;
                }();
                if (dcsv) { dcsv << r.line; dcsv.flush(); }
            }
            else if (r.stream == "door_existence_log.csv")
            {
                // The existence readout (throttled 1-in-60 + forced rows), rows formatted by the core; the file opened
                // (rotating) on the first row with its header, as the old function-static stream did.
                static std::ofstream ex_csv = []{ std::ofstream f; rc::diag::open_rotating(f, "etc/door_existence_log.csv");
                                                  f << rc::door::core::kExistenceCsvHeader; return f; }();
                if (ex_csv) { ex_csv << r.line; ex_csv.flush(); }
            }
            else if (r.stream == "door_cost_events.csv")
            {
                // The offline cost estimate's input (tools/door_costs_from_logs.py --events): removals, re-births at a removed place, and
                // C_keep episodes and crossings, with wall-clock stamps, the place key and the live door's name (rc::door::core::
                // kCostEventsHeader: a C_delete sample is a re-birth whose door is later CROSSED - the tool joins them on `door`).
                static std::ofstream c_csv = []{ std::ofstream f; rc::diag::open_rotating(f, "etc/door_cost_events.csv");
                                                 f << rc::door::core::kCostEventsHeader; return f; }();
                if (c_csv) { c_csv << r.line; c_csv.flush(); }
            }
            else if (r.stream == "door_views_log.csv")
            {
                // Task 8 (ruling R8): the per-view rows tools/fit_detector_envelopes.py fits the detector envelopes on.
                static std::ofstream v_csv = []{ std::ofstream f; rc::diag::open_rotating(f, "etc/door_views_log.csv");
                                                 f << rc::door::core::kViewsCsvHeader; return f; }();
                if (v_csv) { v_csv << r.line; v_csv.flush(); }
            }
            else if (r.stream == "leaf_swing_views.csv")
            {
                // DS1: the per-view swing evidence (rc::door::core::kSwingViewsCsvHeader), beside the fit's ai2 logs.
                static std::ofstream s_csv = []{ std::ofstream f; rc::diag::open_rotating(f, "etc/leaf_swing_views.csv");
                                                 f << rc::door::core::kSwingViewsCsvHeader; return f; }();
                if (s_csv) { s_csv << r.line; s_csv.flush(); }
            }
            else if (r.stream == "ai2_log.csv" or r.stream == "ai2_log_phi.csv")
            {
                // The fit's two per-cycle logs (DoorModel.AI2CsvPath and its _phi twin): rows formatted by the core,
                // the files opened (rotating) on the first row with their header, as DoorFitter::log_*_csv did. A file
                // that cannot be opened stays closed and its rows are dropped (the old code cleared the path).
                struct Log { std::ofstream f; bool tried = false; };
                static Log ai2, phi;
                const bool is_phi = r.stream == "ai2_log_phi.csv";
                Log& L = is_phi ? phi : ai2;
                if (not L.tried)
                {
                    L.tried = true;
                    const std::string& base = ai2_path;
                    rc::diag::open_rotating(L.f, is_phi ? rc::door::core::phi_csv_path(base) : base);
                    if (L.f.is_open()) L.f << (is_phi ? rc::door::core::kPhiCsvHeader : rc::door::core::kAi2CsvHeader);
                }
                if (L.f.is_open()) { L.f << r.line; L.f.flush(); }
            }
        };
        // The input recorder's image ROIs: which frames the existence checks read this cycle and where (cropped at the
        // end of the cycle). The frames and their stamps are the ingestors' — the ones stage_images handed the core.
        sinks.image_use = [this](const rc::door::core::ImageUseNote& u)
        {
            if (not input_snapshot_.in_cycle()) return;
            input_snapshot_.note_images(u.rgb_used and rgb_ingestor_ ? &rgb_ingestor_->frame() : nullptr,
                                        rgb_ingestor_ ? rgb_ingestor_->stamp_ms() : 0, u.frame_ref,
                                        u.depth_used and depth_ingestor_ ? &depth_ingestor_->frame() : nullptr,
                                        depth_ingestor_ ? depth_ingestor_->stamp_ms() : 0,
                                        rgb_ingestor_ ? rgb_ingestor_->frame().cols : 0,
                                        rgb_ingestor_ ? rgb_ingestor_->frame().rows : 0);
        };
        sinks.image_roi = [this](const rc::door::core::ImageRoiNote& r)
        {
            if (not input_snapshot_.in_cycle()) return;
            if (r.poly.empty()) input_snapshot_.note_roi(r.point, r.extra_px, r.rgb, r.depth);
            else                input_snapshot_.note_roi(r.poly, r.extra_px, r.rgb, r.depth);
        };
        core_->connect(&core_world_, std::move(sinks));
    }

    // Subscribe to graph signals ONLY now that fitter_ (which every slot dereferences) exists, and after
    // the startup stale-sweep above. Cross-thread Auto resolves to Queued (never add DirectConnection).
    // ★NOT update_node_attr_signal. It fires for EVERY attribute change on EVERY node in the shared graph —
    // every RT pose write from robot_concept, every other agent's per-cycle attribute writes — and each
    // emission copies a std::vector<std::string> on the DDS reader thread and queues an event to this thread.
    // Under a churn burst (a peer restarting is enough) the queue drains slower than it fills, and the main
    // thread then does nothing but service slots: the timer-driven compute() is starved (its log stops
    // growing), and — the symptom that costs the most — Ctrl-C dies, because generated/main.cpp routes SIGINT
    // through a QSocketNotifier serviced by this SAME event loop. The agent can then only be killed with -9,
    // which cannot be caught, so every node it owns LEAKS into the shared graph.
    // Measured 2026-08-07 on table_concept (identical subscription): main thread pegged at 100% of a core,
    // ai2_log.csv frozen, Ctrl-C inert, right after a retina restart. CLAUDE.md already states the rule
    // this violated: if you don't need a signal, don't connect it at all (bottle_concept connects none).
    // The two things the slot did are now POLLED once per cycle in poll_affordance_protocol().
    connect(G.get(), &DSR::DSRGraph::update_node_signal,
            this, &SpecificWorker::modify_node_slot);
    connect(G.get(), &DSR::DSRGraph::del_node_signal,
            this, &SpecificWorker::del_node_slot);

    // (Part B, the localization/chain covariance on the published RT edge, is computed by the DoorCore's fit from the RT
    //  chain the input snapshot records with each mask packet — door_fit.h chain_point_cov — gated by RtCovAddChain.)

    // ★CREATED HERE, ON THE MAIN THREAD, AFTER THE GRAPH IS UP — the media-plane consumer rule. The
    // ingestor itself discovers the sensor node lazily inside pump() and stays dormant (no DDS
    // participant at all) while its precision gate is 0, so this costs nothing when switched off.
    lidar_ingestor_ = std::make_unique<rc::ConceptLidarIngestor>(G, inner_eigen_.get(),
        [this] { return rc::LidarGates{0.0f, 0.0f, cfg_.lidar_bpearl_precision, /*helios_robot=*/true}; });   // the anchor's wall above the lintel

    // Build rc::EpistemicPlanner (Σ-based D-optimal NBV) with the configured stand-off.
    epistemic_planner_ = rc::EpistemicPlanner(cfg_.obs_distance);
    // ONE detector envelope: the viewpoint the planner asks for is the argmax of the same model absence
    // should be weighted by. Replaces cfg_.min_standoff_m (DoorConcept.MinStandOffM), a hand-picked
    // stand-in for the near shoulder of exactly this curve.
    epistemic_planner_.set_detector_envelope(
        rc::detect::DetectorEnvelope{cfg_.detect_min_fill, cfg_.detect_max_fill, cfg_.detect_soft});
    epistemic_planner_.set_robot_radius(0.30f);   // Shadow's footprint radius

    // Perception card: what this agent's P(detect) really multiplies, from the config it runs with (cwd = the agent dir).
    rc::card::write_card_file(std::filesystem::current_path(), rc::make_card(cfg_));
    presence_coordinator_.publish_card_json(rc::card::graph_json(rc::make_card(cfg_)));

    // ZED RGB consumer for the contour check. Lazily brought up inside pump() once the descriptor exists
    // (media-plane consumer pattern); dormant while DoorConcept.RgbContourCheck is false.
    rgb_ingestor_ = std::make_unique<rc::RgbIngestor>(G, &cfg_.rgb_contour_check, "zed");
    depth_ingestor_ = std::make_unique<rc::DepthIngestor>(G, &cfg_.rgb_contour_check, "zed");

    // DoorControl client. The endpoint is config, not compiled in: the provider is whatever can move a
    // door here — a Webots supervisor today, home automation or a person tomorrow.
    door_actuator_.configure(cfg_.door_control_endpoint);
    door_actuator_.set_open_angle(std::min(cfg_.pragmatic.actuation_open_rad, cfg_.phi_max_rad));
    // per-door travel limits ("DOOR_0:90,…" in degrees), parsed with from_chars (locale-proof)
    for (auto part : std::views::split(std::string_view(cfg_.pragmatic.actuation_open_limits_deg), ','))
    {
        const std::string_view item(part.begin(), part.end());
        const auto c = item.find(':');
        if (c == std::string_view::npos) continue;
        auto id = item.substr(0, c);
        while (not id.empty() and id.front() == ' ') id.remove_prefix(1);
        const auto num = item.substr(c + 1);
        float deg = 0.f;
        if (std::from_chars(num.data(), num.data() + num.size(), deg).ec == std::errc{} and deg > 0.f)
        {
            door_actuator_.set_open_limit(std::string(id), deg * 0.017453293f);
            std::print("door_concept: [actuator] {} opens at most {:.0f} deg (DoorAffordance.ActuationOpenLimitsDeg)\n", id, deg);
        }
    }
    // Input recording (spec §6.6): the identity table + learned registration exactly as loaded, and the room entered.
    // (2026-11-15: no identity table is read any more — door names come back from ltsm — so the tape records none: an empty path.)
    input_snapshot_.on_identity_load("", "etc/door_world_registration.csv",
        room_node_id_ != 0 ? std::optional<std::uint64_t>{room_node_id_} : std::nullopt,
        room_node_id_ != 0 ? rc::room::name_of(*G, room_node_id_) : std::string{});
    door_registration_.load("etc/door_world_registration.csv");   // solved per request, per room

    // The camera's REAL geometry, read once (intrinsics and the zed mount are both static). BOTH FoVs: a door
    // is ~2 m tall, so the VERTICAL axis binds well before the horizontal one, and the horizontal-only model
    // this replaced was blind to it. Height from inner_eigen room->zed, NOT a body-relative constant: the room
    // floor datum is offset from the body origin and the z-span is room-frame. ts==0 on the main thread.
    // ★The camera model is read PER CYCLE at the compute site (rc::nbv::sensor_from_graph),
    // NOT once here: the zed intrinsics are published by robot_concept when frames start
    // arriving, so reading them in initialize() races the producer. Losing that race leaves
    // vfov = 0, which silently collapses the fill model to horizontal-only — the exact bug
    // rc::nbv exists to fix, and it drives the robot nose-to-nose with tall objects.

    // Stale affordance nodes are swept on entering Operating (presence hook) and on shutdown — see
    // remove_stale_affordance_nodes(), keyed on the parent object type (robust to node-name renames).

    // Which door is which across runs: a door's name comes back with ltsm's remembered_door note, the name counter and the change
    // hazard with ltsm_topology's door_memory (step_door_memory). Nothing is read from etc/door_identities.csv any more.
    if (not cfg_.names_from_ltsm) door_memory_adopted_ = true;
    load_phantoms();
    latch_recall_names();   // a warm start's start-up recall may already be there (an agent restart mid-run)
    if (room_node_id_ != 0)
        enter_room_memory(room_node_id_, true);   // the first room is a fresh entry: older runs' poses can't come back

    // ── Time-series dashboard — its OWN top-level window ──────────────────────
    // Extracted from the DSR graph dock (add_custom_widget_to_dock) into a standalone window so it shows
    // even with Agent.graph=false (this agent runs graph=false → no DSRViewer). Mirrors room_concept,
    // kinova_controller, table_concept and bottle_concept. TimeSeriesPlot is a plain QWidget (no QOpenGL
    // backing store), safe as a top-level. NOT WA_DeleteOnClose: closing must only HIDE it, or the
    // ts_*_plot_ pointers the compute() feed uses would dangle. A QApplication always exists (generated/main.cpp).
    {
        custom_widget_ = new Custom_widget("Door — Free Energy, Surprise, Belief Uncertainty & Residuals");

        // Create plot inside frame_series
        auto* series_layout = new QVBoxLayout(custom_widget_->frame_series);
        series_layout->setContentsMargins(0, 0, 0, 0);
        custom_widget_->frame_series->setLayout(series_layout);

        ts_plot_ = new rc::TimeSeriesPlot(custom_widget_->frame_series);
        ts_plot_->set_visible_window(60.f);
        series_layout->addWidget(ts_plot_, 1);

        // FE SURPRISE (attention signal) on its own panel — it lives on a much smaller scale (~0–1) than
        // the FE, so it needs the full panel height to be readable. Spikes when a door moves, decays as
        // the fit re-converges.
        ts_surprise_plot_ = new rc::TimeSeriesPlot(custom_widget_->frame_series);
        ts_surprise_plot_->set_visible_window(60.f);
        series_layout->addWidget(ts_surprise_plot_, 1);

        ts_cov_plot_ = new rc::TimeSeriesPlot(custom_widget_->frame_series);
        ts_cov_plot_->set_visible_window(60.f);
        series_layout->addWidget(ts_cov_plot_, 1);

        ts_res_plot_ = new rc::TimeSeriesPlot(custom_widget_->frame_series);
        ts_res_plot_->set_visible_window(60.f);
        series_layout->addWidget(ts_res_plot_, 1);


        // BELIEF INSPECTOR — the panel that replaced the pose-σ trace. A time-series of two variances showed
        // a slice of the belief; this shows ALL of it: every state DOF with its posterior σ, Σ as a
        // correlation heatmap (where the structure lives), and the 4-mode yaw posterior. Stretch 2.
        belief_inspector_ = new rc::BeliefInspector(QStringLiteral("belief inspector"),
                                                    custom_widget_->frame_series);
        series_layout->addWidget(belief_inspector_, 2);

        // GenericWorker::initialize() may have already started compute(), so
        // some instances can exist before the plots are constructed.
        for (const auto& [_, inst] : fitter_->instances())
        {
            ts_plot_->add_series(inst.node_name + "_fe", QColor(255, 170, 0), 1.1f);
            ts_cov_plot_->add_series(inst.node_name + "_cov", QColor(0, 190, 255), 1.1f);
            ts_res_plot_->add_series(inst.node_name + "_res", QColor(170, 80, 255), 1.1f);
        }
    }

    // ── Section 1: evidence-pipeline counter strip ────────────────────────────
    evidence_monitor_ = new rc::EvidenceMonitor(QStringLiteral("door_concept — evidence monitor"));

    // ── Combined window: counters (top) over the plots + belief inspector (bottom) ──
    // Identical three-section structure to every other concept agent. Only HIDDEN on close, never deleted
    // (compute() keeps the raw child pointers).
    dashboard_window_ = new QWidget;
    dashboard_window_->setWindowTitle(QStringLiteral("door_concept — dashboard"));
    auto* outer = new QVBoxLayout(dashboard_window_);
    outer->setContentsMargins(0, 0, 0, 0);
    // No splitter: the counter strip is two lines of text with nothing to resize, so it simply takes
    // its natural height and the plots + inspector get everything else.
    outer->addWidget(evidence_monitor_, 0);   // section 1 — natural height
    outer->addWidget(custom_widget_, 1);      // sections 2 + 3 — all remaining space

    // NOT shown at startup: the strip below is the standing display and this is its drill-down,
    // opened by the strip's "details ▸" button. Geometry is still restored, so the first click
    // puts it back where you left it. (Want it up from the start? add `->show()`.)
    restore_dashboard_geometry();

    // ── Compact belief strip — a SEPARATE, small top-level window ──────────────────────────────────
    // Not another panel inside the big window: the point is a display small enough to keep in a corner
    // while the 1180×900 dashboard stays closed until something looks wrong. One row per instance, each
    // row a 60 s trace of the certainty channel + p(existence) + FE surprise.
    strip_window_ = new QWidget;
    strip_window_->setWindowTitle(QStringLiteral("doors — beliefs"));
    auto* strip_layout = new QVBoxLayout(strip_window_);
    strip_layout->setContentsMargins(0, 0, 0, 0);
    belief_strip_ = new rc::BeliefStrip(QStringLiteral("doors"), strip_window_);
    belief_strip_->set_visible_window(60.f);
    strip_layout->addWidget(belief_strip_, 1);

    // "details ▸" — reveal the big dashboard on demand. A lambda connect needs no Q_OBJECT on either
    // side, so the moc-free widget pattern is preserved; strip_window_ is the context object, so the
    // connection dies with the window. show() alone is not enough for a minimised or buried window.
    {
        auto* bar = new QHBoxLayout;
        bar->setContentsMargins(4, 0, 4, 3);
        bar->addStretch(1);
        auto* details = new QPushButton(QStringLiteral("details ▸"), strip_window_);
        details->setToolTip(QStringLiteral("show / hide the full dashboard: evidence counters, FE/surprise/Σ "
                                           "time series, and the per-DOF belief inspector"));
        QFont bf = details->font(); bf.setPointSizeF(bf.pointSizeF() - 1.0); details->setFont(bf);
        details->setFixedHeight(QFontMetrics(bf).height() + 8);
        QObject::connect(details, &QPushButton::clicked, strip_window_, [this, details]()
        {
            if (not dashboard_window_) return;
            // TOGGLE: the button the dashboard came out of is the button it goes back into. A drill-down
            // that can only be OPENED is one that stays open — the 1180×900 window sits on top of
            // everything and the only way back to a clear screen is to hunt it down in the window list and
            // minimise it by hand (which is exactly where it was found, WM_STATE=Iconic).
            // ★A MINIMISED window counts as PUT AWAY, not as up: otherwise the first click after
            // minimising would "hide" an invisible window and it would take two clicks to see it again.
            const bool up = dashboard_window_->isVisible() and not dashboard_window_->isMinimized();
            if (up)
                dashboard_window_->hide();
            else
            {
                dashboard_window_->show();
                dashboard_window_->setWindowState((dashboard_window_->windowState() & ~Qt::WindowMinimized)
                                                  | Qt::WindowActive);
                dashboard_window_->raise();
                dashboard_window_->activateWindow();
            }
            // The label says what the NEXT click does. It can go stale if the window is closed from its
            // own title bar; the state is re-read above on every click, so the behaviour never is.
            details->setText(up ? QStringLiteral("details ▸") : QStringLiteral("◂ hide"));
        });
        bar->addWidget(details, 0);

        // ── ASK SOMEBODY TO OPEN / CLOSE A DOOR (RoboCompDoorControl) ──────────────────────────────
        // ★NOT "drive the simulator". The provider may be a Webots supervisor, home automation, or a
        // person asked over TTS — the robot asks for a door to be moved and does not know or care who
        // does it. On the real robot there is no Webots, so the dependency has to be a CAPABILITY.
        //
        // ★The button acts on the NEAREST believed door, and its label says which one. Acting on "the
        // door" when several are alive would silently pick one; naming it makes a wrong pick visible
        // before the request goes out rather than after something opens across the flat.
        //
        // ★Enabled state follows getCapabilities(), NOT peer presence. The Webots provider replies
        // canActuate=false whenever its [DoorControl] Doors list is absent — the honest answer for a
        // world whose doors are scenery — and a button that is enabled because a peer exists and then
        // always fails teaches the operator to distrust the button. The tooltip carries the reason.
        // ★WHICH PROVIDER DOOR. The interface offers two resolution paths: quote an advertised id, or
        // let the provider match by PLACE. Place-matching needs our frame and the provider's world frame
        // registered to each other, and here they are NOT — the room frame is room-local, so door_3 goes
        // out at (-373, 4440) mm against DOOR_0 at (-3583, 7166) mm, 4 m apart, and the provider
        // correctly answers UnknownDoor. That is a real gap and this combo does not close it; it routes
        // around it for the case where a human is pressing the button and knows which door they mean.
        // "(by place)" stays as the first entry so the registration path can be exercised deliberately.
        auto* door_pick = new QComboBox(strip_window_);
        door_pick->setToolTip(QStringLiteral("which door the PROVIDER should move: an advertised id, or "
                                             "'(by place)' to let it match on the pose we send"));
        door_pick->addItem(QStringLiteral("(by place)"));
        door_actuation_pick_ = door_pick;

        auto* open_btn  = new QPushButton(QStringLiteral("open"),  strip_window_);
        auto* close_btn = new QPushButton(QStringLiteral("close"), strip_window_);
        auto* act_state = new QLabel(QStringLiteral("—"), strip_window_);
        auto* phi_label = new QLabel(QStringLiteral("φ —"), strip_window_);
        phi_label->setToolTip(QStringLiteral("leaf opening angle: 0° = flush in the aperture, 90° = fully "
                                             "open. 'pinned' means it is a MODEL CONSTANT, not something "
                                             "measured — M0 does not fit phi, so the silhouette always "
                                             "predicts a shut door."));
        { QFont f = phi_label->font(); f.setPointSizeF(f.pointSizeF() - 1.0); phi_label->setFont(f); }
        door_phi_label_ = phi_label;
        for (auto* b : {open_btn, close_btn})
        {
            QFont f = b->font(); f.setPointSizeF(f.pointSizeF() - 1.0); b->setFont(f);
            b->setFixedHeight(QFontMetrics(f).height() + 8);
            b->setEnabled(false);
        }
        { QFont f = act_state->font(); f.setPointSizeF(f.pointSizeF() - 1.0); act_state->setFont(f); }
        act_state->setToolTip(QStringLiteral("state of the last door request"));
        door_act_open_btn_ = open_btn; door_act_close_btn_ = close_btn; door_act_state_ = act_state;

        // ★THE BUTTON AND THE `open` AFFORDANCE SHARE ONE REQUEST PATH (request_door_actuation). They
        // used to be one path and one lambda because there was only the button; the moment an affordance
        // could also ask, the frame resolution, the by-place refusal, the registration donation and the
        // phi anticipation all had to exist exactly once, or the autonomous path would quietly differ
        // from the one anybody had ever tested.
        const auto fire = [this](bool open)
        {
            const auto self_scope = input_snapshot_.self_scope();
            // Input recording: the press itself is the event (the core redoes the target resolution next cycle).
            if (input_snapshot_.armed())
                input_snapshot_.on_ui_request(open, door_actuation_pick_ and door_actuation_pick_->currentIndex() > 0
                                                        ? door_actuation_pick_->currentText().toStdString() : std::string{});
            const auto target = nearest_door_for_actuation();
            if (not target.has_value())
            {
                if (door_act_state_) door_act_state_->setText(QStringLiteral("no door believed"));
                return;
            }
            rc::DoorInstance* inst = nullptr;
            for (auto& [id, candidate] : fitter_->instances())
                if (candidate.node_name == target->name)
                { inst = &candidate; break; }
            if (inst == nullptr)
            {
                if (door_act_state_) door_act_state_->setText(QStringLiteral("door vanished"));
                return;
            }
            std::string provider_id;
            if (door_actuation_pick_ and door_actuation_pick_->currentIndex() > 0)
                provider_id = door_actuation_pick_->currentText().toStdString();

            std::string why;
            const bool sent = request_door_actuation(*inst, open, provider_id,
                                                      open ? "robot needs to pass through"
                                                           : "robot has passed through", why);
            if (door_act_state_)
                door_act_state_->setText(sent and door_pending_.has_value()
                    ? QString::fromStdString(inst->node_name + ": " + door_pending_->state)
                    : QString::fromStdString(why.empty() ? "no provider" : why));
        };
        QObject::connect(open_btn,  &QPushButton::clicked, strip_window_, [fire]{ fire(true);  });
        QObject::connect(close_btn, &QPushButton::clicked, strip_window_, [fire]{ fire(false); });

        bar->addWidget(door_pick, 0);
        bar->addWidget(open_btn, 0);
        bar->addWidget(close_btn, 0);
        bar->addWidget(phi_label, 0);
        bar->addWidget(act_state, 0);
        strip_layout->addLayout(bar, 0);
    }

    restore_strip_geometry();
    // [Agent] start_minimized: the strip opens iconified. The only raise()/activateWindow() in this file
    // are inside the "details" click handler, so nothing re-raises it behind the owner's back.
    if (configLoader.exists("Agent.start_minimized") and configLoader.get<bool>("Agent.start_minimized"))
        strip_window_->showMinimized();
    else
        strip_window_->show();

    // ── WHAT THIS AGENT IS ACTUALLY RUNNING ────────────────────────────────────────────────────
    //
    // ★PUBLISHED AT THE END OF initialize(), NOT WHERE THE CONFIG IS PARSED. This agent's own keys
    // are settled much earlier, but the SHARED presence unit reads its sixteen [Presence.*]/[Owns.*]
    // keys when the coordinator is configured, further down this same function. Publishing before
    // that armed the unread sweep on a registry those sixteen had not reached yet, and named every
    // one of them "in the file, read by nothing" - confident false positives from the one check whose
    // whole value is that it does not cry wolf. The rule is general: publish when the LAST reader has
    // run, which is the end of startup, not the end of parsing.
    //
    // Prints only the DELTAS - values differing from the code default, plus every A/B arm even at its
    // default - and writes the full table to etc/config_effective.csv, this run's own record of which
    // arm it was. Config is read once at startup, so a file's mtime never says which run used it.
    //
    // declare_complete() CLAIMS that every config key this agent reads goes through a Reader, and it
    // ARMS the unread sweep; check_registry_complete.sh door_concept is the grep that keeps the claim
    // honest. Re-run it whenever a config read is added.
    rc::cfg::exempt_generated_prefixes();
    rc::cfg::registry().declare_complete("door_concept");
    rc::cfg::Reader(configLoader, "door_concept").publish("etc/config_effective.csv");
    open_input_recording();
}

// DoorConcept.RecordInputs: open the DCIN tape (rotating the previous run's) with this run's effective config as the
// header's configuration snapshot (spec §3.1 "configuration snapshot (once per file)").
void SpecificWorker::open_input_recording()
{
    if (not input_snapshot_.armed())
        return;
    rc::door::core::DoorRecordingHeader h;
    h.agent_id = static_cast<std::uint64_t>(agent_id);
    h.agent_name = "door_concept";
    {
        std::ifstream f("etc/config_effective.csv", std::ios::binary);
        std::ostringstream ss;
        if (f) ss << f.rdbuf();
        h.config_text = ss.str();
    }
    h.start_steady_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count();
    h.start_wall_ms = static_cast<std::int64_t>(rc::provenance::now_ms());
    h.note = "door_concept live recording; config_text = etc/config_effective.csv";
    const auto max_bytes = static_cast<std::uint64_t>(std::max(0, cfg_.record_max_mb)) << 20;
    if (input_snapshot_.open(cfg_.record_inputs_path, h, max_bytes))
        std::print("door_concept: [record] recording every cycle's inputs to {} (cap {} MB)\n",
                   cfg_.record_inputs_path, cfg_.record_max_mb);
    else
        std::print("door_concept: [record] could NOT open {} — input recording is off this run\n", cfg_.record_inputs_path);
}

// Our own object/affordance node ids (sorted), for the sweep diffs the recording logs as OwnedNodesSwept.
std::vector<std::uint64_t> SpecificWorker::own_node_ids() const
{
    std::vector<std::uint64_t> ids;
    if (not G) return ids;
    for (const char* type : {"object", "affordance"})
        for (const auto& n : G->get_nodes_by_type(type))
            if (rc::door::core::created_by(n.id(), static_cast<std::uint32_t>(agent_id)))
                ids.push_back(n.id());
    std::ranges::sort(ids);
    return ids;
}

// ─── The ActuatorPort (ruling: an injected SYNCHRONOUS port) ─────────────────────────────────────────────────────
// Every DoorActuator call goes through one of these three, so each call and its reply land in the recorded input's
// transcript (in a cycle → that cycle; from a strip-button callback → the next). Behaviour is the bare call's.
namespace
{
rc::door::core::ActuatorPending to_core(const rc::DoorActuator::Pending& p)
{ return {p.id, p.door_name, p.opening, p.state, p.settled}; }

rc::door::core::ActuatorCaps to_core(const rc::DoorActuator::Caps& c)
{
    rc::door::core::ActuatorCaps o;
    o.available = c.available; o.continuous_angle = c.continuous_angle; o.requires_human = c.requires_human;
    o.typical_latency_s = c.typical_latency_s; o.n_doors = c.n_doors; o.note = c.note;
    for (const auto& d : c.doors) o.doors.push_back({d.id, d.xy_mm, d.angle});
    return o;
}
}  // namespace

const rc::DoorActuator::Caps& SpecificWorker::actuator_refresh_caps()
{
    const auto& c = door_actuator_.refresh_caps();
    if (input_snapshot_.armed())
    {
        rc::door::core::ActuatorCall call;
        call.kind = rc::door::core::ActuatorCallKind::RefreshCaps;
        call.caps = to_core(c);
        input_snapshot_.on_actuator_call(std::move(call));
    }
    return c;
}

std::optional<rc::DoorActuator::Pending> SpecificWorker::actuator_request(const std::string& door_name,
    const Eigen::Vector2f& xy_m, float yaw, float width_m, bool open, const Eigen::Matrix4d& world_T_room,
    const std::string& purpose, const std::string& provider_id)
{
    auto reply = door_actuator_.request(door_name, xy_m, yaw, width_m, open, world_T_room, purpose, provider_id);
    if (input_snapshot_.armed())
    {
        rc::door::core::ActuatorCall call;
        call.kind = rc::door::core::ActuatorCallKind::Request;
        call.door_name = door_name; call.xy_m = xy_m; call.yaw = yaw; call.width_m = width_m; call.open = open;
        call.world_T_room = world_T_room; call.purpose = purpose; call.provider_id = provider_id;
        if (reply.has_value()) call.pending = to_core(reply.value());
        input_snapshot_.on_actuator_call(std::move(call));
    }
    return reply;
}

void SpecificWorker::actuator_poll(rc::DoorActuator::Pending& p)
{
    std::optional<rc::door::core::ActuatorPending> in;
    if (input_snapshot_.armed()) in = to_core(p);
    door_actuator_.poll(p);
    if (in.has_value())
    {
        rc::door::core::ActuatorCall call;
        call.kind = rc::door::core::ActuatorCallKind::Poll;
        call.poll_in = std::move(in);
        call.pending = to_core(p);
        input_snapshot_.on_actuator_call(std::move(call));
    }
}

// ─── Door actuation ──────────────────────────────────────────────────────────
//
// Which door a button press means. NEAREST TO THE ROBOT, and its name is put on the button, because
// "the door" is ambiguous the moment two are alive and a silent pick can open one across the flat.
std::optional<SpecificWorker::ActuationTarget> SpecificWorker::nearest_door_for_actuation() const
{
    if (not fitter_ or not inner_eigen_)
        return std::nullopt;
    const auto rtb = inner_eigen_->get_transformation_matrix(rc::room::current_room_frame(*G), "body", 0);
    if (not rtb.has_value())
        return std::nullopt;
    const Eigen::Vector2f robot(static_cast<float>(rtb.value()(0, 3)),
                                static_cast<float>(rtb.value()(1, 3)));
    std::optional<ActuationTarget> best;
    for (const auto& [id, inst] : fitter_->instances())
    {
        if (inst.is_bearing_hypothesis)
            continue;   // a proto-object is a place to go and look, not a door to ask about
        const auto& st = inst.model.state();
        ActuationTarget t;
        t.name    = inst.node_name;
        // Task 11 fix round 1: the APERTURE, not the leaf — the leaf's centre jumps by up to a width when the hinge
        // flips (and moves w/2 with every swing); "which door is nearest" must not.
        t.xy      = Eigen::Vector2f(st.ap_cx, st.ap_cy);
        t.yaw     = st.ap_yaw;
        t.width_m = st.w;
        t.range_m = (t.xy - robot).norm();
        // ★THE LEAF ANGLE, and whether it is a MEASUREMENT. In M0 phi is PINNED at 0 — it is not fitted
        // from anything, so a UI reading "0.0°" would be an assertion the robot has never checked. That
        // pin is also why a door that really opens reads as absent: the silhouette keeps predicting a
        // flush leaf. Showing the state and its provenance together is the difference between "the door
        // is shut" and "we have assumed the door is shut".
        t.phi = st.phi;                 // DoorState::phi — the belief's leaf angle (LeafPose has no phi)
        t.phi_fitted = true;    // M1: estimated per cycle from silhouette support (DoorFitter::estimate_phi)
        if (not best.has_value() or t.range_m < best->range_m)
            best = std::move(t);
    }
    return best;
}

// Keep the buttons honest: enabled only when the provider says it can actually move a door, labelled
// with the door they would act on, and carrying the provider's own reason in the tooltip when they are
// not. Also polls any outstanding request. Called from compute(), cheap.
void SpecificWorker::refresh_door_actuation_ui()
{
    if (not door_act_open_btn_)
        return;
    // Capabilities are re-read occasionally, not per cycle: it is a remote call, and a provider that
    // comes up later must still be picked up without restarting this agent.
    static int tick = 0;
    if (++tick % 120 == 0 or door_actuator_.caps().note == "not connected yet")
        actuator_refresh_caps();
    const auto& c = door_actuator_.caps();

    // Keep the picker in step with what the provider advertises, without disturbing a live selection.
    if (door_actuation_pick_ and door_actuation_pick_->count() != static_cast<int>(c.doors.size()) + 1)
    {
        const QString keep = door_actuation_pick_->currentText();
        door_actuation_pick_->clear();
        door_actuation_pick_->addItem(QStringLiteral("(by place)"));
        for (const auto& d : c.doors)
            door_actuation_pick_->addItem(QString::fromStdString(d.id),
                                          QPointF(d.xy_mm.x(), d.xy_mm.y()));
        const int back = door_actuation_pick_->findText(keep);
        door_actuation_pick_->setCurrentIndex(back >= 0 ? back : 0);
    }

    const auto target = nearest_door_for_actuation();
    const bool on = c.available and target.has_value();
    door_act_open_btn_->setEnabled(on);
    door_act_close_btn_->setEnabled(on);
    if (door_phi_label_)
        door_phi_label_->setText(target.has_value()
            ? QString::fromStdString(std::format("φ {:.1f}° {}", target->phi * 180.0f / static_cast<float>(M_PI),
                                                 target->phi_fitted ? "(fitted)" : "(pinned)"))
            : QStringLiteral("φ —"));

    const QString who = target.has_value()
        ? QString::fromStdString(std::format("{} ({:.1f} m)", target->name, target->range_m))
        : QStringLiteral("no door believed");
    const QString tip = QString::fromStdString(c.note) + "\n" + who;
    door_act_open_btn_->setToolTip(QStringLiteral("ask a provider to OPEN — ") + tip);
    door_act_close_btn_->setToolTip(QStringLiteral("ask a provider to CLOSE — ") + tip);
    door_act_open_btn_->setText(target.has_value()
        ? QString::fromStdString("open " + target->name) : QStringLiteral("open"));
    door_act_close_btn_->setText(target.has_value()
        ? QString::fromStdString("close " + target->name) : QStringLiteral("close"));

    if (door_pending_.has_value() and not door_pending_->settled)
    {
        actuator_poll(*door_pending_);
        if (door_act_state_)
            door_act_state_->setText(QString::fromStdString(door_pending_->door_name + ": "
                                                            + door_pending_->state));
    }
    else if (door_act_state_ and not door_pending_.has_value())
        door_act_state_->setText(QString::fromStdString(c.available ? "ready" : c.note));
}

// ─── Belief inspector ────────────────────────────────────────────────────────

// Build the per-instance BELIEF snapshot (pose state, Σ, the 4-mode yaw posterior, scalar gauges) and push
// it to the bottom panel, throttled to ~5 Hz (a full card rebuild every compute cycle would waste the GUI
// thread). The door has no EvidenceMonitor to share a tick with, so the gate lives here. Main-thread.
// Section 1: push this cycle's evidence-pipeline counters, then (same tick, same data) the belief
// inspector — so the two sections can never show different cycles. Throttled to ~5 Hz.
void SpecificWorker::refresh_evidence_monitor()
{
    if (not evidence_monitor_)
        return;
    const auto tick = std::chrono::steady_clock::now();
    if (last_monitor_tp_.time_since_epoch().count() != 0
        and std::chrono::duration<float>(tick - last_monitor_tp_).count() < 0.2f)
        return;
    last_monitor_tp_ = tick;

    evidence_monitor_->update_view(ev_g_);
    refresh_belief_inspector();
    refresh_belief_strip();   // same tick, same instance pass — the views can never disagree
}

void SpecificWorker::refresh_belief_inspector()
{
    if (not belief_inspector_)
        return;
    const auto now = std::chrono::steady_clock::now();

    std::vector<rc::BeliefCard> cards;
    cards.reserve(fitter_->instances().size());
    for (const auto& [id, inst] : fitter_->instances())
    {
        rc::BeliefCard c;
        c.node = inst.node_name;

        // Σ over the wall-frame [s,w,h]: along-wall offset + panel width + panel height.
        const auto  S = inst.ai2_belief.covariance_reported();
        const auto& s = inst.ai2_belief.state();
        const std::array<float, rc::DoorBelief::kReported> v = {s.s, s.w, s.h};
        for (int j = 0; j < rc::DoorBelief::kReported; ++j)
            c.dofs.push_back({rc::kDoorDofs[j].name, rc::kDoorDofs[j].unit, v[j],
                              std::sqrt(std::max(0.0f, S(j, j))), rc::kDoorDofs[j].sigma_star});

        // Row-major copy, filled explicitly: Eigen stores column-major, and while Σ is symmetric today an
        // implicit .data() copy would silently transpose if that ever stopped being true.
        constexpr int N = rc::DoorBelief::kReported;   // the reported [s, w, h], as S
        c.cov.resize(N * N);
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                c.cov[i * N + j] = S(i, j);

        // ── THE HINGE, AS ITS OWN ROW ────────────────────────────────────────────────────────────
        // phi is not in Σ — it is the articulated coordinate, minimised in its own branch with the
        // aperture held — so it gets a DOF row with sigma 0 and no σ*, which is the honest rendering of
        // "estimated, but we do not yet publish a covariance for it". ⚠That zero is a PLACEHOLDER, not a
        // claim of certainty; when the hinge branch grows a posterior width this is where it goes.
        c.dofs.push_back({"phi", "rad", inst.phi_est, 0.0f, -1.0f});

        // ── WHICH CHANNEL CHOSE THE ANGLE, as a footer bar group ─────────────────────────────────
        // ★THE NUMBER THAT ACTUALLY DIAGNOSES THIS AGENT NOW. The leaf angle is decided by a mixture of
        // three likelihoods — LiDAR surface (SDF), semantic mask overlap, RGB contour — and which of them
        // is deciding is invisible from the angle alone. It is exactly what was needed and missing
        // tonight: a phi of 17.8 deg on a door standing open reads identically whether the SDF found the
        // leaf and was outvoted, or was silent and the mask walked the estimate back to flush. Those two
        // want opposite fixes, and one of them (a summed free energy making the SDF curve a delta, so its
        // weight was either ~0.9 or exactly 0) took a CSV column to see at all.
        // Drawn as a discrete posterior because that is what it is: the normalised contribution each
        // channel made to the winning hypothesis. All three at 0 ⇒ nothing measured the angle this cycle.
        {
            const float wsum = inst.dbg_w_sdf + inst.dbg_w_mask + inst.dbg_w_edge;
            if (wsum > 1e-9f)
            {
                c.modes.push_back({"phi evidence", "lidar", inst.dbg_w_sdf  / wsum});
                c.modes.push_back({"phi evidence", "mask",  inst.dbg_w_mask / wsum});
                c.modes.push_back({"phi evidence", "edge",  inst.dbg_w_edge / wsum});
            }
        }

        // No discrete orientation ambiguity: the containing wall fixes the door's yaw.

        // ★`model` is the card's free-text tag; the hinge branch's evidence COUNT goes here because a
        // free energy computed over zero points is not a small free energy, it is not a measurement —
        // and the gauge strip has no way to say that on its own.
        c.model = inst.dbg_leaf_pts > 0
                ? std::format("hinge: {} lidar pts", inst.dbg_leaf_pts)
                : std::string("hinge: NO lidar pts");
        c.s.fe          = inst.dbg_energy;
        c.s.fe_baseline = inst.fe_baseline;
        c.s.fe_surprise = inst.fe_surprise;
        // Un-seeded until the existence channel's first visit; leave the card's NaN so it prints "-" rather
        // than a fake 0.5 probability.
        {   // Task 8: THE belief (every door has one from its first candidate observation)
            c.s.logodds  = inst.belief.L();
            c.s.p_exists = inst.belief.p();
        }
        c.s.age_s       = inst.last_belief_touch.time_since_epoch().count() == 0
                        ? -1.0f
                        : std::chrono::duration<float>(now - inst.last_belief_touch).count();
        c.s.since_det   = inst.frames_since_detection;
        c.s.initialized = inst.ai2_initialized;
        cards.push_back(std::move(c));
    }
    belief_inspector_->update_view(cards);
}

// ─── Detector truth table (rc::probe) ────────────────────────────────────────────────────────────
//
// One row per cycle per live door: WHERE the robot stood, HOW the door projected, and what the
// detector did. door had no detectability block at all, which is why the question "is this door dying
// because the detector cannot see it, or because absence is over-charged" had no data behind it.
//
// ★WHY THE POSE IS THE POINT. Absence is integrated as if every frame were an independent trial. It is
// not: measured in retina on 2026-09-08, while the robot is stopped only 5.1% of frames carry a NEW
// image (99.6% while moving), so a parked robot does not merely repeat a viewpoint — it re-integrates
// the SAME PIXELS thousands of times. Without (rx,ry,rtheta) that cannot be seen in the file, and any
// envelope fitted over these rows without de-duplicating by viewpoint will be confident about copies.
void SpecificWorker::log_detect_probe()
{
    if (cfg_.detect_probe_csv_path.empty() or not fitter_ or not mask_ingestor_)
        return;
    if (not rc::probe::ensure_open(detect_probe_csv_, cfg_.detect_probe_csv_path))
        return;

    // Pose is REQUIRED, not optional-with-a-fallback: a row whose viewpoint silently defaulted to the
    // origin would cluster with every other failed lookup and invent a viewpoint that never existed.
    if (not inner_eigen_)
        return;
    const auto rtb = inner_eigen_->get_transformation_matrix(rc::room::current_room_frame(*G), "body", 0);
    if (not rtb.has_value())
        return;
    const auto& Tb = rtb.value();
    const float rx = static_cast<float>(Tb(0, 3)), ry = static_cast<float>(Tb(1, 3));
    const float rtheta = static_cast<float>(std::atan2(Tb(1, 0), Tb(0, 0)));
    float cam_z = static_cast<float>(Tb(2, 3));
    if (const auto rtz = inner_eigen_->get_transformation_matrix(rc::room::current_room_frame(*G), "zed", 0); rtz.has_value())
        cam_z = static_cast<float>(rtz.value()(2, 3));

    const auto& pkt = mask_ingestor_->packet();
    int n_all = 0, n_my = 0;
    if (pkt.valid)
        for (const auto& sl : pkt.slices)
        {
            if (not sl.is_zed()) continue;   // the ZED is the detector this file is about
            ++n_all;
            if (sl.label == "door") ++n_my;
        }

    for (const auto& [id, inst] : fitter_->instances())
    {
        const auto& st = inst.model.state();
        rc::probe::Sample row;
        row.cycle    = inst.processed_cycles;
        row.node     = inst.node_name;
        row.stamp_ms = inst.last_mask_timestamp_ms;
        row.rx = rx; row.ry = ry; row.rtheta = rtheta; row.cam_z = cam_z;
        row.ocx = st.cx; row.ocy = st.cy; row.ocz = st.cz;
        row.range_m       = inst.last_range;
        row.roi_fill      = inst.roi_fill;
        row.roi_fill_h    = inst.roi_fill_h;
        row.roi_fill_v    = inst.roi_fill_v;
        row.roi_valid     = inst.roi_valid;
        row.obliquity_cos = inst.dbg_obliquity_cos;
        row.trunc_frac    = inst.last_trunc_frac;
        // door's p_detect is the REAL thing: the ZED detector model's q of this frame, the number the existence update used
        // (NaN = not computed this cycle: no ZED view of the place).
        row.p_detect      = std::isfinite(inst.exist_trace.zed_q) ? inst.exist_trace.zed_q : 0.0f;
        row.p_exists_prior = inst.belief.p();
        // ★THE LABEL IS PER-CYCLE, and it is not detection_alive. That flag LATCHES (measured on hood:
        // 1 in 9432/9432 rows, still 1 at frames_since_det=6172), so as an outcome it is degenerate and
        // fit_envelope correctly refuses it. "A mask arrived THIS cycle" is the trial.
        row.fired = (inst.frames_since_detection == 0);
        row.conf  = row.fired ? inst.last_mask_confidence : 0.0f;
        row.n_my = n_my; row.n_all = n_all;
        // What ELSE the detector called the thing at this place. A door named `wall` is the detector
        // AGREEING that something is there and misnaming it — the worst case to charge as absence.
        row.sibling = rc::probe::nearest_other_label(pkt, "door", {st.cx, st.cy});
        rc::probe::append(detect_probe_csv_, row);
    }
}

// ─── Main compute loop ───────────────────────────────────────────────────────

// SHADOW-MODE birth/death recorder — CONCEPT_AGENT_LIFECYCLE.md §4.2, theory in MODEL_HISTORY.md §4.
// RECORDS ONLY; it can never alter a birth or a removal. NOTE: door has a silhouette channel, so p_detect is the real thing.
void SpecificWorker::log_phantom_event(std::string_view event, std::uint64_t id, std::string_view name,
                                       float x, float y, const rc::DoorInstance* inst, std::string_view note)
{
    if (not phantom_log_.is_open())
        return;
    rc::history::PhantomEvent e;
    e.event = event; e.id = id; e.name = name; e.x = x; e.y = y; e.note = note;
    // Observer pose → view bearing: the classifier failure is VIEWPOINT-dependent, so the eventual p_FA field
    // is keyed on (world cell × bearing), never place alone.
    // Observer pose → view bearing. SHARED (common/phantom_log/observer_pose.h): the classifier failure is
    // VIEWPOINT-dependent, so the false-alarm field is keyed on (world cell × bearing), never place alone.
    rc::history::note_observer(e, *G, inner_eigen_.get(), x, y);
    if (inst)
    {
        e.age_cycles    = inst->processed_cycles;
        e.p_detect      = std::isfinite(inst->exist_trace.zed_q) ? inst->exist_trace.zed_q : 0.0f;   // the ZED model's q of the last update

        e.exist_logodds = inst->belief.L();
    }
    phantom_log_.write(e);
}

const std::vector<rc::nbv::IdentifiedObstacle>& SpecificWorker::scene_obstacles()
{
    if (not scene_.obstacles_valid)
    {
        rc::door::CycleCost::Scope t(cost_, rc::door::CycleCost::Obstacles);
        rc::nbv::NodeCounts counts;
        scene_.obstacles = rc::nbv::collect_graph_obstacles_identified(*G, inner_eigen_.get(), 0, &counts);
        scene_.obstacles_valid = true;
        cost_.note_nodes(counts.objects, counts.boxes);
    }
    return scene_.obstacles;
}

const rc::nbv::Sensor& SpecificWorker::scene_sensor()
{
    if (not scene_.sensor_valid)
    {
        rc::door::CycleCost::Scope t(cost_, rc::door::CycleCost::Sensor);
        scene_.sensor = rc::nbv::sensor_from_graph(*G, inner_eigen_.get());
        scene_.sensor_valid = true;
    }
    return scene_.sensor;
}

void SpecificWorker::compute()
{
    const rc::door::CycleCost::Scope cycle_cost(cost_, rc::door::CycleCost::Total);
    std::optional<rc::door::CycleCost::Scope> pre_cost(std::in_place, cost_, rc::door::CycleCost::Pre);   // PF3: until the core step
    invalidate_scene();
    // Input recording: every delete this cycle causes is OURS (input_latch.h — what tells it from another agent's).
    const auto self_scope = input_snapshot_.self_scope();
    // (The SHARED mutual-exclusion rule's claim set — who else claims room space — is the DoorCore's, computed ONCE per
    //  cycle from the snapshot below and read by both its birth filter and its fit. This walk used to be a second copy.)

    if (not G or not rt_api_)
        return;

    // The decision log's clock: one tick per compute() that got past the graph guard (the cycle the replay will step).
    // ONE steady read feeds both the DDEC stamp and the recorded input (DoorCycleInput::t_ms() == the DDEC stamp).
    const std::int64_t cycle_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                      std::chrono::steady_clock::now().time_since_epoch()).count();
    decision_log_.set_clock(++dec_cycle_, cycle_ns / 1'000'000);
    // Input recording (DoorConcept.RecordInputs, default off): the graph snapshot NOW, the media parts where the code
    // below consumes them, and the record written when this cycle ends (any return path) — after the actuator calls.
    input_snapshot_.begin_cycle(*G, inner_eigen_.get(), rt_api_.get(), dec_cycle_, cycle_ns,
                                static_cast<std::int64_t>(rc::provenance::now_ms()), mask_ingestor_.get());
    struct EndRecordedCycle { rc::door::InputSnapshot& s; ~EndRecordedCycle() { s.end_cycle(); } } end_recorded_cycle{input_snapshot_};
    // The fit's clock and camera for this cycle, before anything below can build an instance (a restore, a carry).
    if (core_) core_->set_cycle_views(input_snapshot_.current());

    // Which room are we in? Follows ltsm_agent's `current` edge and LETS GO of a room we have left.
    // Must run before anything below reads room_node_id_ — births, the containment prior and every RT
    // write are all parented by it.
    step_room_following();
    step_door_memory();   // ltsm's door names' counter + hazard: adopted once before any door is named, then published on change
    step_claim_holds();      // the doors held for a claim whose claim is gone (claim_hold.h) — before the reap, which then takes them
    reap_archived_rooms();   // link 5: our doors under a room ltsm has archived
    if (room_node_id_ == 0)
    {
        // ★ NO ROOM, BUT A PASSAGE IN FLIGHT (mid room-switch): the anchor's prediction and its robot-frame LiDAR /
        //   mask update need no room, and an edge left unwritten for 1 s is read as a dead owner — the controller
        //   would fall back to the room route in the doorway. Keep it alive; only the re-init waits for a room.
        if (passage_anchor_.has_value())
        {
            if (lidar_ingestor_)   // the room-frame sweep fails here; the robot-frame one does not
            {
                lidar_ingestor_->pump();
                // ★After EVERY pump: pump() reports room freshness only; the robot-frame sweep can be fresh alone.
                input_snapshot_.capture_bpearl(*G, inner_eigen_.get(), *lidar_ingestor_);
            }
            if (mask_ingestor_)
            {
                mask_ingestor_->refresh();
                input_snapshot_.capture_masks(*G, inner_eigen_.get(), rt_api_.get(), *mask_ingestor_);
            }
            step_passage_anchor();
        }
        // ★The core's media views must not fall behind the ingestors on a cycle its decision step skips: the packet
        //   staged here is "the last packet" the next cycle's tracker reads (core/sensing.h).
        if (core_) core_->observe_media(input_snapshot_.current());
        return;
    }

    // Hang a mirror of the crossed door from every proto-room (and drop mirrors whose room or source is gone).
    step_entry_mirrors();
    // DN1: a face waiting for its remembered name takes it once no live node wears it (rename on archive).
    step_face_names();

    // Controller-owned affordance flags (claim / completion / epistemic_pending). Polled here rather than
    // pushed by update_node_attr_signal — see the connect block in initialize().
    poll_affordance_protocol();


    // Evidence-pipeline per-cycle counters (the *_cum fields persist). Producers below add to these; the
    // snapshot is pushed at the end of the cycle.
    ev_g_.births = ev_g_.merges = ev_g_.removals = 0;

    refresh_room_geometry();  // room-containment pose prior (cheap; the polygon is a nominal model)
    // Low LiDAR sweep in the ROOM frame — the hinge branch's evidence. Main thread (reads the graph).
    // (The fit reads it from the recorded sweep — core/sensing.h LeafSweep — no longer from the ingestor's storage.)
    if (lidar_ingestor_)
    {
        lidar_ingestor_->pump();
        // after EVERY pump: its return omits the robot-frame plane (make_bpearl_sweep)
        input_snapshot_.capture_bpearl(*G, inner_eigen_.get(), *lidar_ingestor_);
    }

    mask_ingestor_->refresh();
    input_snapshot_.capture_masks(*G, inner_eigen_.get(), rt_api_.get(), *mask_ingestor_);
    // The DoorCore on this cycle's input: ego-motion, merge, associate, [the existence update — old code, through
    // CoreWorld::after_association], birth — the only instance-lifecycle path — then the FIT of every door
    // (CoreWorld::fit_targets / begin_fit / after_fit = the old door loop and process_door_node) and the Phi rows.
    pre_cost.reset();   // PF3: the cycle's share before the core step ends here
    {
        rc::door::CycleCost::Scope t(cost_, rc::door::CycleCost::CoreStep);
        run_tracker_slice();
    }
    if (core_)
    {   // PF3: the core step's own split (diagnostic stamps, door_core.h StepProfile)
        using P = rc::door::core::StepProfile;
        const auto& pr = core_->profile().ms;
        cost_.add_ms(rc::door::CycleCost::CoreInfer, pr[P::Infer]);
        cost_.add_ms(rc::door::CycleCost::CoreExist, pr[P::Existence]);
        cost_.add_ms(rc::door::CycleCost::CoreWorld, pr[P::WorldFit] + pr[P::WorldAssoc]);
        core_->reset_profile();
    }
    invalidate_scene();

    // ── The three PRAGMATIC affordances: approach / open / cross ──────────────────────────────────
    // ★DELIBERATELY OUTSIDE the loop above. process_door_node() bails early on a stale or young
    // instance, and a cycle that cannot compute a precondition must SAY so rather than be skipped:
    // rc::pragmatic holds a standing offer on an unmeasured cycle and withdraws it only on a MEASURED
    // one, which is only possible if it is called on every cycle. Skipping instead would leave the
    // consumer ranking a price nobody refreshed — the frozen-gain defect the epistemic path already
    // paid for once (see common/epistemic_step's header).
    if (cfg_.pragmatic.enabled)
        for (auto& [door_id, inst] : fitter_->instances())
            step_pragmatic_affordances(inst);
    {
        rc::door::CycleCost::Scope t(cost_, rc::door::CycleCost::Remember);
        for (const auto& [door_id, inst] : fitter_->instances())
            remember_door(inst);
    }
    {
        rc::door::CycleCost::Scope t(cost_, rc::door::CycleCost::Looks);
        step_remembered_looks();
        step_doorway_hypotheses();
        step_wall_hypotheses();
        step_candidate_looks();
    }
    // The passage door hung from the robot while its approach/cross executes — AFTER the pragmatic step, so the
    // claims it reads were polled this cycle (specificworker_anchor.cpp).
    std::optional<rc::door::CycleCost::Scope> post_cost(std::in_place, cost_, rc::door::CycleCost::Post);   // PF3: to the cost print
    step_passage_anchor();

    // Overall compute()-cycle rate: counts every cycle, prints "Epoch time = …ms. Fps = N" once a
    // second (FPSCounter::print is throttled and self-counting).
    // ── Dashboard: counters + belief inspector, one throttled push ──
    ev_g_.instances  = static_cast<int>(fitter_->instances().size());
    ev_g_.mask_stale = not mask_ingestor_->packet().valid;
    {
        const auto now = std::chrono::steady_clock::now();
        if (last_compute_tp_.time_since_epoch().count() != 0)
        {
            const float dt = std::chrono::duration<float>(now - last_compute_tp_).count();
            if (dt > 1e-4f)
            {
                const float hz = 1.0f / dt;
                ev_g_.compute_hz = ev_g_.compute_hz > 0.0f ? 0.9f * ev_g_.compute_hz + 0.1f * hz : hz;
            }
        }
        last_compute_tp_ = now;
    }
    refresh_evidence_monitor();   // throttled inside; no-ops when the dashboard was not built

    // end_cycle counts THIS cycle in the window; the Total scope closes at return, so the last cycle's tail lands in the next
    // window (negligible at ~10 Hz over 1 s windows).
    post_cost.reset();
    cost_.end_cycle();
    fps_counter_.print("[door_concept Compute] " + cost_.text());
}

// Retire one instance: drop its affordance node, forget it in the fitter, delete its graph node. The single
// teardown path shared by every lifecycle exit (merge / death), keeping the affordance+fitter+graph invariant.
// ★Named to match the other four agents, which already had it — this was the same three lines written inline.
std::vector<std::string> SpecificWorker::executing_target_names() const
{
    std::vector<std::string> names;
    for (const auto& e : G->get_edges_by_type("executing"))
        if (const auto n = G->get_node(e.to()); n.has_value()) names.push_back(n->name());
    return names;
}

// THE ONE CLAIM RULE (claim_hold.h): the `executing` edges' targets, and the affordance nodes a consumer claimed with no edge —
// active ∧ epistemic_pending on the node, PragmaticAffordance::poll's own reading of a pre-rollout consumer's claim (the controller
// claims door_concept's approach/open/cross/close that way).
rc::door::ClaimNames SpecificWorker::claim_names() const
{
    rc::door::ClaimNames c;
    c.executing = executing_target_names();
    for (const auto& a : G->get_nodes_by_type("affordance"))
        if (a.name().starts_with("aff_door_")
            and G->get_attrib_by_name<active_att>(a).value_or(false) and G->get_attrib_by_name<epistemic_pending_att>(a).value_or(false))
            c.edgeless.push_back(a.name());
    return c;
}

bool SpecificWorker::door_claimed(std::uint64_t door_id) const
{
    const auto door = G->get_node(door_id);
    if (not door.has_value()) return false;
    const auto claims = claim_names();
    return rc::door::door_is_claimed(door->name(), claims.view());
}

bool SpecificWorker::hold_for_claim(std::uint64_t id, bool delete_door, const char* why)
{
    const auto door = G->get_node(id);
    if (not door.has_value() or not door_claimed(id)) return false;
    std::uint64_t cross_aff = 0;
    std::vector<std::uint64_t> kept;
    if (auto it = fitter_->instances().find(id); it != fitter_->instances().end())
    {
        log_instance_teardown(it->second, "held for a claim");
        cross_aff = it->second.aff_cross.node_id();
        // every affordance no claim stands on goes now (an offer from a door that is no longer ours must not stand);
        // aff_<door>_cross stays so the consumer's `executing` edge keeps its target, and so does any other affordance a
        // consumer claimed (THE ONE CLAIM RULE: an edgeless `close`, say) — kept in the hold, deleted at its release
        const auto claims = claim_names();
        const auto claimed_by_name = [&](const std::string& n)
        { return std::ranges::contains(claims.executing, n) or std::ranges::contains(claims.edgeless, n); };
        it->second.affordance.remove();
        for (auto* a : {&it->second.aff_approach, &it->second.aff_open, &it->second.aff_close})
        {
            if (const auto an = G->get_node(a->node_id()); an.has_value() and claimed_by_name(an->name()))
                kept.push_back(a->node_id());
            else
                a->remove();
        }
        fitter_->forget_node(id);
    }
    if (cross_aff == 0)
        if (const auto a = G->get_node("aff_" + door->name() + "_cross"); a.has_value()) cross_aff = a->id();
    held_doors_.insert(id);   // not a door of this agent's world any more: never fitted, adopted or offered (fit_targets, add_or_assign_node_slot)
    const bool first = claim_holds_.hold(id, door->name(), cross_aff, delete_door);
    for (const auto k : kept) claim_holds_.keep(id, k);
    if (first)
        std::print("door_concept: [claim] {} ({}) HELD — a claim is executing on one of its affordances; {} is deferred until the "
                   "claim ends ({})\n", door->name(), id, delete_door ? "its deletion" : "the removal of its cross affordance", why);
    return true;
}

// The deferred half: on the first cycle the claim is gone, what was kept for it goes. Event-driven — the only condition is
// the graph's `executing` edges; a hold whose consumer never ends its claim stays, and says so once (above).
void SpecificWorker::step_claim_holds()
{
    if (claim_holds_.empty()) return;
    const auto claims = claim_names();
    for (const auto& f : claim_holds_.take_free(claims.view()))
    {
        if (f.hold.cross_aff_id != 0 and G->get_node(f.hold.cross_aff_id).has_value())
            G->delete_node(f.hold.cross_aff_id);
        for (const auto k : f.hold.kept_aff_ids)
            if (G->get_node(k).has_value()) G->delete_node(k);
        const bool door_alive = G->get_node(f.door_id).has_value();
        if (door_alive and f.hold.delete_door)
        {
            held_doors_.erase(f.door_id);          // a retire, as retire_instance would have done it: no late-carry bookkeeping
            memory_published_.erase(f.door_id);
            G->delete_node(f.door_id);
            std::print("door_concept: [claim] {} ({}) REAPED — the claim on it has ended (held since its retire)\n",
                       f.hold.door_name, f.door_id);
        }
        else
            std::print("door_concept: [claim] {} ({}) released from its claim hold — the kept cross affordance is removed; the door "
                       "{}\n", f.hold.door_name, f.door_id,
                       door_alive ? "stays HELD in the room left behind and goes with that room (reap_archived_rooms)"
                                  : "node is already gone");
    }
}

void SpecificWorker::retire_instance(std::uint64_t id)
{
    if (hold_for_claim(id, /*delete_door=*/true, "retire")) return;
    if (auto it = fitter_->instances().find(id); it != fitter_->instances().end())
    {
        log_instance_teardown(it->second, "retire");
        it->second.affordance.remove();
        // ★ALL FOUR, or the pragmatic ones leak. Deleting the door node drops its RT edge but NOT its
        // affordance children, and rc::owned::remove_stale_affordances only runs at startup and shutdown
        // — so between those an orphaned `aff_door_1_open` would sit in the shared graph, offered, with
        // nothing alive behind it. Four agents already shipped exactly this (TIER B).
        it->second.aff_approach.remove();
        it->second.aff_open.remove();
        it->second.aff_cross.remove();
        it->second.aff_close.remove();
    }
    memory_published_.erase(id);
    fitter_->forget_node(id);
    G->delete_node(id);
}


// ─── The tracker slice: DoorCore (src/core/door_core.h) on this cycle's input ───────────────────────────────────
// The decisions are the core's; what stays here is the graph side of them (CoreWorld below) and where the core's
// decisions and diagnostic rows go. ★Behaviour-preserving move (Task 4 of the door-core replay plan): the core reads
// the SAME values the old run_instance_tracker read, but from the input snapshot (taken at the top of the cycle) —
// the foreign claims, the camera pose behind the ego-motion and its clock. Those three are cycle-top reads now,
// where they used to be mid-cycle ones (task-4-report.md names each).
void SpecificWorker::run_tracker_slice()
{
    core_->step(input_snapshot_.current());
}

std::uint64_t SpecificWorker::CoreWorld::room_id() const { return w_.room_node_id_; }

std::vector<Eigen::Vector2f> SpecificWorker::CoreWorld::room_polygon() const
{ return w_.fitter_ ? w_.fitter_->room_polygon() : std::vector<Eigen::Vector2f>{}; }

std::vector<std::pair<std::uint64_t, rc::DoorFitState*>> SpecificWorker::CoreWorld::fit_states() const
{
    std::vector<std::pair<std::uint64_t, rc::DoorFitState*>> out;
    if (not w_.fitter_) return out;
    out.reserve(w_.fitter_->instances().size());
    for (auto& [id, inst] : w_.fitter_->instances())   // ★the map's own order: association ties and Phi rows follow it
        out.emplace_back(id, &inst);
    return out;
}

// compute()'s old door loop, its graph half: the doors to fit, in graph order. Doors are generic `object` nodes named
// "door_*" (schema migration); filter by name prefix.
std::vector<std::uint64_t> SpecificWorker::CoreWorld::fit_targets()
{
    fit_nodes_.clear();
    std::vector<std::uint64_t> ids;
    for (const auto& node : w_.G->get_nodes_by_type("object"))
        if (node.name().starts_with("door") and not rc::room::is_proto_mirror(*w_.G, node)   // a mirror is not a belief
            and not rc::interaction::is_anchor(*w_.G, node)    // nor is the passage door's robot-relative copy
            and not w_.held_doors_.contains(node.id()))        // nor a door HELD in the room left behind (release_room)
        {
            ids.push_back(node.id());
            fit_nodes_.insert_or_assign(node.id(), node);
        }
    return ids;
}

// process_door_node's graph half, before the fit: the instance (ensure_instance), the dashboard series and the canvas.
rc::DoorFitState* SpecificWorker::CoreWorld::begin_fit(std::uint64_t id)
{
    const auto nit = fit_nodes_.find(id);
    if (nit == fit_nodes_.end()) return nullptr;
    const DSR::Node& node = nit->second;
    const bool created = w_.fitter_->ensure_instance(node, w_.room_node_id_);
    auto& inst = w_.fitter_->instances().at(node.id());

    if (created)
    {
        // Register per-instance time-series (Qt dashboards stay in the worker).
        if (w_.ts_plot_)
        {
            w_.ts_plot_->add_series(inst.node_name + "_fe",  QColor(255, 170,   0), 1.1f);
            if (w_.ts_cov_plot_) w_.ts_cov_plot_->add_series(inst.node_name + "_cov", QColor(  0, 190, 255), 1.1f);
            if (w_.ts_res_plot_) w_.ts_res_plot_->add_series(inst.node_name + "_res", QColor(170,  80, 255), 1.1f);
        }
        w_.place_door_on_canvas(node, inst);
    }

    // The RT parent is resolved lazily — a door is born hanging from the room and moves under a wall_*
    // node as soon as one is near enough. Re-place it when that happens, or the canvas keeps drawing it
    // where its FIRST parent was.
    w_.place_door_on_canvas(node, inst);
    return &inst;
}

// process_door_node's graph half, after a fit that ran: persist the belief, convergence, the epistemic step.
void SpecificWorker::CoreWorld::after_fit(std::uint64_t id, const rc::door::core::DoorObservation& obs, float free_energy)
{
    const auto nit = fit_nodes_.find(id);
    auto it = w_.fitter_->instances().find(id);
    if (nit == fit_nodes_.end() or it == w_.fitter_->instances().end()) return;
    w_.publish_door_cycle(it->second, nit->second, obs, free_energy);
}

std::optional<rc::door::core::IdentityMatch> SpecificWorker::CoreWorld::match_identity(const Eigen::Vector2f& xy) const
{
    const DoorIdentity* i = w_.match_identity(xy);
    if (i == nullptr) return std::nullopt;
    return rc::door::core::IdentityMatch{i->name, i->xy};
}


void SpecificWorker::CoreWorld::retire(std::uint64_t id) { w_.retire_instance(id); }

void SpecificWorker::CoreWorld::set_assigned_mask(std::uint64_t id, int slice)
{
    if (auto it = w_.fitter_->instances().find(id); it != w_.fitter_->instances().end())
        it->second.assigned_mask_idx = slice;
}

void SpecificWorker::CoreWorld::set_mask_responsibility(std::uint64_t id, float rho)
{
    if (auto it = w_.fitter_->instances().find(id); it != w_.fitter_->instances().end())
        it->second.mask_rho = rho;
}

// What ran between the association and the births in the old run_instance_tracker — kept in place, in order.
void SpecificWorker::CoreWorld::after_association(const rc::door::core::TrackerCycleInfo& info)
{
    // Evidence-pipeline counters (section 1 of the dashboard). Same fields every concept agent fills.
    auto& ev = w_.ev_g_;
    ev.mask_frame_id = info.mask_frame_id;
    ev.total_slices  = info.total_slices;
    ev.class_dets    = info.class_dets;
    ev.assigned      = info.assigned;
    ev.discarded     = info.class_dets - info.assigned;
    ev.births       += info.tracker_births;
    ev.births_cum   += static_cast<long>(info.tracker_births);
    ev.removals     += info.tracker_deaths;
    ev.removals_cum += static_cast<long>(info.tracker_deaths);
    ev.merges       += info.merges;       // the merge sweep's counter (common/track/merge_instances.h's rule)
    ev.merges_cum   += info.merges;
    // The remembered-door look reads this frame's detections as "seen there" (door_look.h, step_remembered_looks).
    w_.look_new_frame_ = info.new_frame;
    w_.look_dets_xy_ = info.dets_xy;

    // EXISTENCE BELIEF: continuous log-odds removal — the principled replacement for the wall-clock
    // stillbirth prune below. The prune could not kill a MATURE phantom (processed_cycles≥maturity → "furniture"
    // immunity, purely age-based) and its binary streak reset on ANY assignment, so a phantom fed a trickle of
    // clutter (door_3: 8 points at 7.4 m) never reached patience AND aged into permanence. The existence belief
    // fixes both: it integrates SUPPORT-MASS-WEIGHTED evidence (8 pts where ~130 are expected → strong negative)
    // once per sensor frame, with no age immunity — a real door stays only by continuing to be explained.
    // ★NO FALLBACK, deliberately — the five agents that retired their prune have none either.
    // OFF means NO removal, which is an honest nothing; the alternative was a fallback this
    // file's own comment documents as broken (see the note above).
    // ★BEFORE the update, deliberately: the row must carry the belief as it stood BEFORE the outcome
    // recorded on that same row was integrated. Weighting a trial by the posterior the trial produced
    // is circular, and the one-cycle offset is also what confused the August audit until the column
    // was renamed `ex_p_prior`. It also means an instance removed THIS cycle still leaves the row
    // recording the look that removed it.
    // Refresh the graded posterior ONCE per cycle, before any door samples it: it is a property of the
    // frame, not of a door, and re-reading it per instance would let two doors in the same cycle be
    // judged against different frames.
    const bool semantic_ok = w_.semantic_field_.refresh(w_.G.get(), rc::door_semantic_class_id());
    w_.input_snapshot_.capture_semantic(w_.semantic_field_, semantic_ok);
    // One RGB frame per cycle, deep-copied out of the loaned SHM view by the ingestor.
    if (w_.rgb_ingestor_)
        w_.rgb_ingestor_->pump();
    if (w_.depth_ingestor_)
        w_.depth_ingestor_->pump();
    w_.refresh_door_actuation_ui();

    w_.log_detect_probe();
    // (The existence update — Existence.Enabled — runs next, inside the DoorCore: it reads the semantic plane captured
    //  above from the input and the frames from stage_images below.)
}

// The frames the core's existence checks score, after the pump above: the ingestors' own (BGR, decoded depth).
void SpecificWorker::CoreWorld::stage_images(rc::door::core::ImageSource& images)
{
    static const cv::Mat empty;
    images.stage_live(w_.rgb_ingestor_ ? w_.rgb_ingestor_->frame() : empty,
                      w_.depth_ingestor_ ? w_.depth_ingestor_->frame() : empty,
                      w_.rgb_ingestor_ ? w_.rgb_ingestor_->stamp_ms() : 0);   // Task 8: one geometry look per RGB frame
}

// An existence REMOVE, the graph half that ran BEFORE the old REMOVE row: keep the place as a REMOVED row of the identity table
// ("no door here", the prior of any candidate there) and log the affordance withdrawals.
void SpecificWorker::CoreWorld::before_remove(std::uint64_t id)
{
    if (const auto it = w_.fitter_->instances().find(id); it != w_.fitter_->instances().end())
    {
        w_.mark_identity_removed(it->second, std::chrono::duration_cast<std::chrono::milliseconds>(
                                     std::chrono::system_clock::now().time_since_epoch()).count());
        w_.log_instance_teardown(it->second, "existence remove");
    }
}

// …and AFTER it: the shadow-mode death record, the affordance nodes, the fit state, the node.
void SpecificWorker::CoreWorld::remove_door(std::uint64_t id, float L)
{
    if (const auto it = w_.fitter_->instances().find(id); it != w_.fitter_->instances().end())
    {
        // Shadow-mode death record (§4.2), taken BEFORE teardown while the state that justified
        // the kill is readable. Low p_detect here ⇒ our removal bug, not a classifier phantom.
        w_.log_phantom_event("DEATH", id, it->second.node_name,
                             it->second.model.state().cx, it->second.model.state().cy, &it->second,
                             std::format("L {:.2f}", L));
        // ★THE QUESTION REOPENS BEFORE THE DOOR GOES (clean35, 2026-11-10). A door removed for absence leaves where this room's
        //  doors are an open question again (step_wall_hypotheses re-seeds the walls later this cycle), but the node deletion
        //  reaches the graph first: the controller read "no door, questions settled" in between and ended the tour, a cycle
        //  before door_2 was re-born where it had been. Published here, the graph never shows the room doorless and settled;
        //  step_candidate_looks settles it again at the end of the cycle if another door still stands.
        w_.publish_door_questions(true);
        if (w_.hold_for_claim(id, /*delete_door=*/true, "existence remove")) return;   // claim_hold.h: not under a claim
        it->second.affordance.remove();
        it->second.aff_approach.remove();   // and the three pragmatic siblings — see retire_instance
        it->second.aff_open.remove();
        it->second.aff_cross.remove();
        it->second.aff_close.remove();
    }
    w_.fitter_->forget_node(id);
    w_.G->delete_node(id);
}

std::uint64_t SpecificWorker::CoreWorld::create_door(const rc::door::core::BirthRequest& r)
{
    // no door is named before ltsm's counter is in (step_door_memory): 0 = not born this cycle, the evidence asks again next cycle
    if (not w_.door_names_ready()) return 0;
    const Eigen::Vector3f& c = r.centroid;
    const auto counter_before = w_.next_door_index_;
    const auto new_id = w_.scene_graph_->create_instance_from_detection(c, r.room_id, r.preferred_name, w_.next_door_index_);
    w_.persist_door_counter(counter_before);
    if (new_id != 0)
    {
        // (The birth seed — the room-frame XY the newborn's model starts at — is noted by the DoorCore itself.)
        // ★SENIORITY IS OBSERVED AT BIRTH, not inferred later (common/exclusion). Birth is the only
        // moment at which "who was here first" is actually seen: resolving it on a later cycle would
        // have a real object, standing legitimately beside a real neighbour, wake up after a RESTART,
        // find the neighbour present, and declare ITSELF the junior. Anything not created this run
        // stays senior by default — the rule can fail to catch a collision, never invent one.
        // ⚠CORRECTION (Task 4b, replaying the fit): this lookup is NOT inert. Task 4 reported the instance as built
        //  only in adopt_birth, after it; but the insert above fired modify_node_slot synchronously (same thread), so
        //  ensure_instance has ALREADY built it and resolve_at_birth runs — against the DoorCore's claim set, the SAME
        //  set the worker's own walk produced (that walk is gone). Behaviour unchanged; on tourR1/R2 the set is empty.
        if (auto it = w_.fitter_->instances().find(new_id); it != w_.fitter_->instances().end())
            it->second.exclusion.resolve_at_birth({c.x(), c.y(), w_.cfg_.door_prior_w_m, 0.10f /*leaf thickness*/, 0.0f},
                                                  w_.core_->claims(), 0.0f, w_.cfg_.door_prior_h_m);
        // Shadow-mode birth record (CONCEPT_AGENT_LIFECYCLE.md §4.2): place + viewpoint that
        // produced it, so a phantom that dies young is attributable to both.
        w_.log_phantom_event("BIRTH", new_id, "", c.x(), c.y(), nullptr, "");
    }
    return new_id;
}

std::optional<std::string> SpecificWorker::CoreWorld::adopt_birth(std::uint64_t new_id, int slice,
                                                                  const Eigen::Vector3f& c)
{
    if (const auto nopt = w_.G->get_node(new_id); nopt.has_value())
    {
        w_.fitter_->ensure_instance(nopt.value(), w_.room_node_id_);
        if (auto it = w_.fitter_->instances().find(new_id); it != w_.fitter_->instances().end())
            it->second.assigned_mask_idx = slice;
        // Write the identity down NOW, at the birth place. Waiting for removal or shutdown loses it
        // to a SIGKILL — and the fleet gets SIGKILLed (see the attr-signal starvation note); the
        // aperture is refined by the later upserts anyway.
        w_.note_identity(nopt->name(), Eigen::Vector2f(c.x(), c.y()));
    }
    if (const auto it = w_.fitter_->instances().find(new_id); it != w_.fitter_->instances().end())
        return it->second.node_name;
    return std::nullopt;
}

// Snapshot residual_concept's published residual field. Mirrors table_concept::read_residual_field — same
// node, same attribute trio — so this is one more consumer of an established channel. The field is already
// EXPLAINED-COLLAPSED by the producer (cells a modelled object accounts for are attenuated toward zero), so
// "first cell above p_occupied along a ray" means "first thing out there nothing explains" with no extra
// filtering here. Returns false (and leaves the field empty ⇒ invalid ⇒ the cascade skips this rung) whenever
// residual_concept is not up yet, which is the normal state during startup.
bool SpecificWorker::read_residual_field()
{
    return rc::read_residual_field(*G, room_node_id_, residual_field_);
}

// Load the room's delimiting polygon (a trusted NOMINAL model authored by room_concept, never fitted) into the
// fitter so it can impose the room-containment pose prior. Mirrors cabinet_concept::refresh_room_geometry.
void SpecificWorker::refresh_room_geometry()
{
    static int miss = 0;                          // throttle the "polygon still missing" diagnostic
    if (not G or room_node_id_ == 0) return;
    auto room = G->get_node(room_node_id_);
    if (not room.has_value())
    {
        // Latched room id went stale (room_concept recreated the room on relocalization). Re-resolve so the
        // containment prior recovers instead of silently reading a dead node forever.
        const auto room_opt = rc::room::current_room(*G);
        if (not room_opt.has_value()) { room_node_id_ = 0; return; }
        room_node_id_ = *room_opt;
        room = G->get_node(room_node_id_);
        if (not room.has_value()) return;
    }
    const auto px = G->get_attrib_by_name<delimiting_polygon_x_att>(room.value());
    const auto py = G->get_attrib_by_name<delimiting_polygon_y_att>(room.value());
    if (not px.has_value() or not py.has_value())
    {
        if (++miss % 120 == 1)
            std::print("door_concept: [room-prior] room node {} has NO delimiting_polygon attribute yet "
                       "(containment prior INACTIVE — out-of-room doors cannot be removed)\n", room_node_id_);
        return;
    }
    const auto& xs = px->get(); const auto& ys = py->get();
    const std::size_t n = std::min(xs.size(), ys.size());
    if (n < 3)
    {
        if (++miss % 120 == 1)
            std::print("door_concept: [room-prior] delimiting_polygon present but degenerate (n={})\n", n);
        return;
    }
    std::vector<Eigen::Vector2f> poly; poly.reserve(n);
    Eigen::Vector2f centroid = Eigen::Vector2f::Zero();
    float xmin = 1e9f, xmax = -1e9f, ymin = 1e9f, ymax = -1e9f;
    for (std::size_t i = 0; i < n; ++i)
    {
        poly.emplace_back(xs[i], ys[i]); centroid += poly.back();
        xmin = std::min(xmin, xs[i]); xmax = std::max(xmax, xs[i]);
        ymin = std::min(ymin, ys[i]); ymax = std::max(ymax, ys[i]);
    }
    centroid /= static_cast<float>(n);
    const bool first = not fitter_->has_room_polygon();
    fitter_->set_room_geometry(centroid, std::move(poly));
    if (first)
        std::print("door_concept: [room-prior] room polygon LOADED — {} verts, x∈[{:.2f},{:.2f}] y∈[{:.2f},{:.2f}] "
                   "(containment prior ACTIVE)\n", n, xmin, xmax, ymin, ymax);
}

// ─── Identity across runs (was etc/door_identities.csv; since 2026-11-15 the run's table only — see step_door_memory) ───
//
// cleanup_owned_nodes deletes every door node on the way out, so at the next launch nothing in the graph says which
// door was which. Names then fell out of
// BIRTH ORDER — the order the robot happens to sweep the room — and the same physical door was door_1 one
// run and door_2 the next. This table is the persistent memory of the places: keyed on
// the APERTURE (the hole in the wall, which is what a door IS), carrying the name and nothing else.
//
// Locale: read with std::from_chars, write through the classic locale — CLAUDE.md. These machines run
// es_ES, where strtof would silently truncate "4.61" to 4 and put every door on the wrong side of a wall.

std::string SpecificWorker::current_room_name() const
{
    if (room_node_id_ == 0) return {};
    if (const auto n = G->get_node(room_node_id_); n.has_value())
        room_name_cache_ = {room_node_id_, n->name()};
    // ltsm evicts the room left behind BEFORE release_room runs; its doors are still written under its name.
    return room_name_cache_.first == room_node_id_ ? room_name_cache_.second : std::string{};
}

void SpecificWorker::save_identities()
{
    // 2026-11-15: NOT A FILE ANY MORE. The table lives for the run; what must outlive it — the name counter and the change hazard —
    // is published to ltsm (step_door_memory), and each door's name comes back with its remembered_door note.
    if (door_memory_adopted_) step_door_memory();
}

// DOOR MEMORY THROUGH LTSM (common/ltsm_topology/door_memory.h). Once: adopt ltsm's counter and hazard from ltsm_topology (merged with
// this agent's own: both only grow), before any door is named — a counter started below a name ltsm remembers would hand that name
// out again. Then: write them on this agent's node whenever they change; ltsm keeps the merge in memory and saves it with the memory.
void SpecificWorker::step_door_memory()
{
    if (not G or not core_) return;
    if (not door_memory_adopted_)
    {
        const auto t = G->get_node("ltsm_topology");
        const auto j = t.has_value() ? G->get_attrib_by_name<ltsm_topology_att>(t.value()) : std::nullopt;
        const auto topo = j.has_value() ? rc::topo::decode_topology(j.value())
                                        : std::unexpected(std::string(t.has_value() ? "ltsm_topology has no topology attribute" : "no ltsm_topology yet"));
        if (not topo.has_value())
        {
            // DIAGNOSTIC (stab_explore3, 11-15: never adopted though ltsm published twice). Say what this graph holds: the node by
            // NAME (cortex's name index) and by TYPE (a walk that skips the index), so a lost insert and a stale index tell apart.
            // Logged when the reason changes and every 10 s while it lasts (a log period, not a model constant).
            std::string by_type = "none";
            for (const auto& n : G->get_nodes_by_type("metaconcept"))
                if (n.name() == "ltsm_topology") by_type = std::to_string(n.id());
            const auto reason = std::format("{}; by name {}, by type {}", topo.error(),
                                            t.has_value() ? std::to_string(t->id()) : std::string("none"), by_type);
            const auto now = std::chrono::steady_clock::now();
            if (reason != door_memory_wait_reason_ or now - door_memory_wait_logged_at_ > std::chrono::seconds(10))
            {
                std::print("door_concept: [names] waiting for ltsm's door memory (ltsm_topology) before naming any door ({})\n", reason);
                door_memory_wait_reason_ = reason;
                door_memory_wait_logged_at_ = now;
            }
            return;
        }
        const auto m = topo->door_memory.value_or(rc::doormem::DoorMemory{});   // an older ltsm / a fresh memory: nothing kept yet
        next_door_index_ = std::max(next_door_index_, m.next_index);
        const auto own = core_->places().hazard_state();
        const auto h = rc::doormem::merged({0, own.changes, own.sum_elapsed_s}, m);
        core_->places().set_hazard({h.changes, h.exposure_s});
        door_memory_adopted_ = true;
        std::print("door_concept: [names] ltsm's door memory adopted: next fresh name door_{}, change hazard {:.3g} changes over {:.1f} s{}\n",
                   next_door_index_, h.changes, h.exposure_s, topo->door_memory.has_value() ? "" : " (ltsm kept none yet)");
    }
    const auto hz = core_->places().hazard_state();
    const rc::doormem::DoorMemory now{next_door_index_, hz.changes, hz.sum_elapsed_s};
    const auto t = std::chrono::steady_clock::now();
    // on change at once; otherwise every 2 s re-assert (the agent node is cortex's and may be re-created: an I/O period, not a model constant)
    if (door_memory_published_ == now and t - door_memory_checked_ < std::chrono::seconds(2)) return;
    door_memory_checked_ = t;
    // this agent's node, as cortex finds it: type "agent" with agent_id (not by its "<name> <id>" name)
    std::optional<DSR::Node> n;
    for (auto& a : G->get_nodes_by_type("agent"))
        if (G->get_attrib_by_name<agent_id_att>(a).value_or(0u) == static_cast<std::uint32_t>(agent_id)) { n = std::move(a); break; }
    if (not n.has_value()) return;
    const auto had_next = G->get_attrib_by_name<door_next_index_att>(n.value());
    const auto had_hz = G->get_attrib_by_name<door_change_hazard_att>(n.value());
    const std::vector<float> hv{static_cast<float>(now.changes), static_cast<float>(now.exposure_s)};
    if (had_next == now.next_index and had_hz.has_value() and had_hz->get() == hv) { door_memory_published_ = now; return; }
    G->add_or_modify_attrib_local<door_next_index_att>(n.value(), now.next_index);
    G->add_or_modify_attrib_local<door_change_hazard_att>(n.value(), hv);
    if (G->update_node(n.value())) door_memory_published_ = now;
}

// Upsert BY PLACE WITHIN THE CURRENT ROOM: one hole in this room's walls carries one name. The same name may hold a
// row in another room — that is the doorway's other face, not a conflict.
void SpecificWorker::note_identity(const std::string& name, const Eigen::Vector2f& ap, float width_m)
{
    DoorIdentity row;
    row.name = name;
    row.xy   = ap;
    // A birth writes the NAME and the PLACE only; the door's own belief writes its existence (at shutdown and on removal). The
    // writer is this hole's door with the probability the creation line (L > 0) puts on it - at least 1/2; 1/2 is the bound.
    upsert_identity(std::move(row), width_m, 0.5f);
}

float SpecificWorker::identity_weight(const rc::DoorInstance& inst) const
{
    return inst.belief.p();   // Task 8: THE belief (a newborn carries its candidate's)
}

void SpecificWorker::upsert_identity(DoorIdentity row, float width_m, float weight)
{
    const std::string room = current_room_name();
    // ★ ONE DOORWAY, ONE NAME (2026-10-18, user). A row whose centre lies within this opening's width plus the
    //   re-acquire radius describes the SAME hole — the openings overlap once their centres are closer than the
    //   width, and the radius is the place uncertainty this agent already uses for "same door". Matching on the
    //   radius alone kept room_1's main doorway under two names 1.07 m apart (door_1 @ −1.65 from an aperture fitted
    //   on the far jamb, door_5 @ −0.58), and the next run picked whichever was closer: door_5.
    //   ⚠ SUPERSEDED 2026-10-21 (tourP9): the OLDEST name of the hole wins, and the place moves by the writer's P(exists)
    //   — see rc::door::upsert_row. width_m = 0 (a birth, before the width is fitted) keeps the old radius-only test.
    const float same_hole = identity_radius_m() + std::max(0.0f, std::isfinite(width_m) ? width_m : 0.0f);
    const std::string dec_name = row.name;
    const Eigen::Vector2f dec_xy = row.xy;
    // The yaw reach of the same gate (door_identity_table.h): a jamb on its wall's line is placed to the outline's σ
    // (Existence.BoundarySigmaM), so an aperture of half-width w/2 is turned by at most σ/(w/2) rad — at the gate's χ² reach.
    const float half_w = 0.5f * (std::isfinite(width_m) and width_m > 0.0f ? width_m : cfg_.door_prior_w_m);
    const float same_hole_yaw = cfg_.exist_boundary_sigma_m / half_w * std::sqrt(2.0f * cfg_.tracker_gate_mahalanobis);
    if (rc::door::upsert_row(identities_, room, std::move(row), same_hole, weight, same_hole_yaw))
    {
        decision_log_.record(rc::door::DoorDecisionKind::IdentityUpsert, 0, dec_name, dec_xy.x(), dec_xy.y(), width_m, weight, room);
        save_identities();
    }
}

// What a FITTED door leaves behind to be restored from: its aperture pose and size (room frame), its existence belief,
// and its leaf memory — the same quantities the crossed door carries across (EntryMirror), here in the room frame.
SpecificWorker::DoorIdentity SpecificWorker::identity_of(const rc::DoorInstance& inst, bool with_ledger) const
{
    const auto& s = inst.model.state();
    DoorIdentity row;
    row.name = inst.node_name;
    row.xy   = Eigen::Vector2f(s.ap_cx, s.ap_cy);
    if (std::isfinite(s.ap_yaw) and s.w > 0.0f and s.h > 0.0f and s.thickness > 0.0f)
        row.pose = rc::door::RestorePose{s.ap_yaw, s.w, s.h, s.thickness};
    row.exist_logodds = rc::door::remembered_logodds(inst);   // review I-1 / Task 8: the evidence, without the structural prior
    row.exist_physical = rc::door::remembered_physical(inst);
    if (inst.belief.crossed) row.crossed = true;
    if (with_ledger and not inst.belief.ledger.views().empty()) row.ledger = inst.belief.ledger.serialise();   // the views it came from (spec §3.7)
    row.visit = inst.place_visit;
    // Task D-C: the remembered belief's age. DR1: the age of its last EVIDENCE — a detection or the crossing a carried door was born with.
    row.seen_wall_ms = rc::door::remembered_seen_ms(inst.last_detection_wall_ms, inst.last_evidence_wall_ms);
    if (inst.last_detection_wall_ms > 0)
        row.sighted_ms = inst.last_detection_wall_ms;   // a SIGHTING (commands move seen_wall_ms, never this)
    if (inst.ai2_initialized)
    {
        // Task D-C round 2: how well the PLACE is known — the aperture centre s + w/2 along its wall.
        const auto S = inst.ai2_belief.covariance();
        const float v = S(0, 0) + S(0, 1) + 0.25f * S(1, 1);
        if (std::isfinite(v) and v > 0.0f) row.place_sd = std::sqrt(v);
    }
    const Eigen::Vector2f open = inst.leaf.swing * inst.aperture.across_u();
    if (inst.leaf_pose.hinge_xy.allFinite() and open.allFinite() and std::isfinite(inst.phi_est)
        and std::isfinite(inst.phi_sigma) and std::isfinite(inst.hinge_llr) and std::isfinite(inst.swing_llr))
        row.leaf = rc::door::LeafMemory{inst.leaf_pose.hinge_xy, open, inst.hinge_llr, inst.swing_llr,
                                        inst.phi_est, inst.phi_sigma};
    return row;
}

// A door removed for absence: its row stays (spec 3.7, rows are NEVER forgotten) and says "no door here" - removed_ms is
// set, and its evidence is the L the door was removed with. A restore skips it; a candidate at that place starts from it
// (the core's PlaceTable holds the same row). Written on the hole of the removed door, the oldest name first.
void SpecificWorker::mark_identity_removed(const rc::DoorInstance& inst, std::int64_t now_wall_ms)
{
    const std::string room = current_room_name();
    if (room.empty() or inst.is_bearing_hypothesis)
        return;
    const auto& s = inst.model.state();
    const Eigen::Vector2f ap(s.ap_cx, s.ap_cy);
    const float same_hole = identity_radius_m() + std::max(0.0f, std::isfinite(s.w) ? s.w : 0.0f);
    // The door's OWN row (exact name) first; failing that, the NEAREST row on the same hole - never merely the first in table order.
    auto it = std::ranges::find_if(identities_, [&](const DoorIdentity& i) { return i.room == room and i.name == inst.node_name; });
    if (it == identities_.end() and ap.allFinite())
    {
        float best = same_hole;
        for (auto j = identities_.begin(); j != identities_.end(); ++j)
            if (const float d = (j->xy - ap).norm(); j->room == room and d < best) { best = d; it = j; }
    }
    if (it == identities_.end())
        return;   // never written (a candidate that did not reach a fit): the core's table holds its removed row
    it->exist_logodds = rc::door::remembered_logodds(inst);
    it->exist_physical = rc::door::remembered_physical(inst);
    if (inst.belief.crossed) it->crossed = true;
    if (not inst.belief.ledger.views().empty()) it->ledger = inst.belief.ledger.serialise();
    it->removed_ms = now_wall_ms;
    std::print("door_concept: [identity] {} removed for absence - its row in {} is kept as a REMOVED place\n", inst.node_name, room);
    decision_log_.record(rc::door::DoorDecisionKind::IdentityForget, 0, inst.node_name, ap.x(), ap.y(), s.w, 1.0, room);
    save_identities();
}

const SpecificWorker::DoorIdentity* SpecificWorker::match_identity(const Eigen::Vector2f& xy) const
{
    const std::string room = current_room_name();
    if (room.empty())
        return nullptr;
    const DoorIdentity* best = nullptr;
    float best_d = identity_radius_m();
    for (const auto& i : identities_)
        if (i.room != room) continue;
        else if (const float d = (i.xy - xy).norm(); d < best_d) { best_d = d; best = &i; }
    return best;
}

// Shutdown: the doors still alive have never been remembered (a removal only marks its row), and
// they are about to be deleted from the graph. Write them down or the next run starts blind.
void SpecificWorker::remember_live_identities()
{
    if (not fitter_)
        return;
    for (const auto& [id, inst] : fitter_->instances())
    {
        if (not inst.ai2_initialized or inst.is_bearing_hypothesis)
            continue;
        upsert_identity(identity_of(inst), inst.model.state().w, identity_weight(inst));
    }
}

// ─── NBV decision monitor (etc/door_nbv_log.csv) ────────────────────────────────────────────────
//
// "The robot is still being sent into the door" has THREE possible authors — the four-face plan, the pose we
// publish, or the controller's own standpoint repair downstream — and no artefact could tell them apart. This
// row is the producer's full confession: where the door is, where we told the robot to stand, how far apart
// those are, and the per-face evidence behind the choice. If `dist_m` here is healthy (~the stand-off) and the
// robot still ends up at the leaf, the defect is downstream of this agent and the CSV proves it.
//
// One row per PUBLISHED proposal (i.e. per affordance refresh), so it lines up 1:1 with what the controller
// can see. Written through the classic locale — see CLAUDE.md: these machines run es_ES, and an ofstream that
// picks up a comma separator would corrupt its own columns on read-back.
void SpecificWorker::log_nbv_decision(const rc::DoorInstance& inst, const rc::nbv::Plan& plan,
                                      const rc::EpistemicProposal& prop)
{
    static std::ofstream csv = []
    {
        std::ofstream f; rc::diag::open_rotating(f, "etc/door_nbv_log.csv");
        f.imbue(std::locale::classic());
        f << "cycle,node,valid,door_cx,door_cy,door_yaw,door_w,ap_cx,ap_cy,"
             "face,standoff_m,band_min_m,band_max_m,tgt_x,tgt_y,tgt_yaw,dist_to_door_m,tgt_in_room,gain,"
             "vis_px,vis_nx,vis_py,vis_ny,reach_px,reach_nx,reach_py,reach_ny,"
             "pdet_px,pdet_nx,pdet_py,pdet_ny,exp_px,exp_nx,exp_py,exp_ny,n_obstacles\n";
        return f;
    }();
    if (not csv)
        return;

    const auto& ms = inst.model.state();
    // THE number to read first: how far the published standpoint is from the door the robot must photograph.
    // A value near 0 means we are driving it into the leaf; it should sit inside [band_min, band_max].
    const float dist = std::hypot(prop.epistemic_target_x_m - ms.cx, prop.epistemic_target_y_m - ms.cy);
    const bool in_room = fitter_->has_room_polygon()
                       ? fitter_->point_in_room(Eigen::Vector2f(prop.epistemic_target_x_m,
                                                                prop.epistemic_target_y_m), 0.0f)
                       : true;
    static const char* fn[4] = {"+x", "-x", "+y", "-y"};
    csv << inst.processed_cycles << ',' << inst.node_name << ',' << (plan.valid ? 1 : 0) << ','
        << ms.cx << ',' << ms.cy << ',' << ms.yaw << ',' << ms.w << ',' << ms.ap_cx << ',' << ms.ap_cy << ','
        << (plan.valid ? fn[plan.best_face] : "-") << ',' << plan.best_standoff_m << ','
        << plan.standoff_min_m << ',' << plan.standoff_max_m << ','
        << prop.epistemic_target_x_m << ',' << prop.epistemic_target_y_m << ','
        << prop.epistemic_target_yaw_rad << ',' << dist << ',' << (in_room ? 1 : 0) << ','
        << prop.epistemic_gain;
    for (int i = 0; i < 4; ++i) csv << ',' << plan.face_visible[i];
    for (int i = 0; i < 4; ++i) csv << ',' << (plan.face_reachable[i] ? 1 : 0);
    for (int i = 0; i < 4; ++i) csv << ',' << plan.face_p_detect[i];
    for (int i = 0; i < 4; ++i) csv << ',' << plan.face_gains[i];
    csv << ',' << nbv_obstacle_count_ << '\n';
    csv.flush();

    // Loud, once, if we ever publish a standpoint ON the door: that is the user-visible "crash into it"
    // symptom, and it must never pass silently just because a CSV recorded it.
    if (plan.valid and dist < plan.standoff_min_m * 0.5f)
    {
        static int shouted = 0;
        if (shouted++ < 5)
            std::print("door_concept: [NBV] ★PUBLISHING A STANDPOINT ON THE DOOR — {} target=({:.2f},{:.2f}) is "
                       "{:.2f} m from the leaf, band=[{:.2f},{:.2f}] face={} in_room={}\n",
                       inst.node_name, prop.epistemic_target_x_m, prop.epistemic_target_y_m, dist,
                       plan.standoff_min_m, plan.standoff_max_m, fn[plan.best_face], in_room ? 1 : 0);
    }
}

// (The existence update - one belief per door place, decided by the costs - lives in the DoorCore: src/core/door_existence.cpp.
//  Its graph half is CoreWorld::before_remove / remove_door above; its frames come from CoreWorld::stage_images.)

///////////////////////////////////////////////////////////////
// (process_door_node moved: its fit into DoorCore::fit_doors (src/core/door_core.cpp), its graph half into
//  CoreWorld::begin_fit / after_fit above.)

void SpecificWorker::publish_door_cycle(rc::DoorInstance& inst,
                                         const DSR::Node& node,
                                         const DoorObservation& observation,
                                         float free_energy)
{
    const auto node_id = node.id();
    if (not scene_graph_->persist_door_belief(inst, node_id, room_node_id_, free_energy))
        return;
    if (not assess_door_state(inst, node_id, free_energy))
        return;
    publish_door_diagnostics(inst, observation, free_energy);
    publish_door_intentions(inst, node_id, observation, free_energy);
}

bool SpecificWorker::assess_door_state(rc::DoorInstance& inst, uint64_t node_id, float free_energy)
{
    auto node_opt = G->get_node(node_id);
    if (not node_opt.has_value())
        return false;

    step_convergence(inst, node_opt.value(), free_energy);
    return true;
}

void SpecificWorker::publish_door_diagnostics(const rc::DoorInstance& inst,
                                               const DoorObservation& observation,
                                               float free_energy)
{
    rc::dash::publish_belief_series({ts_plot_, ts_surprise_plot_, ts_cov_plot_, ts_res_plot_},
                                   {.node = inst.node_name,
                                     .free_energy  = free_energy,
                                     .fe_baseline  = inst.fe_baseline,
                                     .fe_surprise  = inst.fe_surprise,
                                     .uncertainty  = belief_uncertainty(inst),
                                     .residual_pts = static_cast<float>(inst.dbg_resid_pts)});

    if (fitter_->should_log(inst))
        std::print("[{}] series: FE={:.4f} U(Σ)={:.3f} res={}\n",
                   inst.node_name, free_energy, belief_uncertainty(inst), observation.residual_pts.size());
}

void SpecificWorker::publish_door_intentions(rc::DoorInstance& inst,
                                              uint64_t node_id,
                                              const DoorObservation& observation,
                                              float free_energy)
{
    // step_epistemic now owns the propose-vs-withdraw decision via the planner's ΔH (it withdraws
    // when the expected information gain falls below threshold), so it runs unconditionally rather
    // than being gated on the legacy coverage-deficit proxy.
    if (auto node_opt = G->get_node(node_id); node_opt.has_value())
    {
        step_epistemic(inst, node_opt.value());
        log_epistemic_transition(inst);
    }
}

// ─── Initialisation helpers ──────────────────────────────────────────────────

void SpecificWorker::load_config(const ConfigLoader& cfg)
{
    cfg_ = rc::load_door_config(cfg);
}


// ─── Per-cycle steps ─────────────────────────────────────────────────────────


void SpecificWorker::step_convergence(rc::DoorInstance& inst,
                                       DSR::Node& node,
                                       float free_energy)
{
    // Convergence on STATE stability, not |ΔFE|: the free energy keeps jittering with queue
    // churn / point-count even when the fitted geometry is settled, so it never latched. Track
    // how much the accepted state moved between cycles instead.
    const auto& s = inst.model.state();
    const auto& p = inst.prev_conv_state;
    // phi is in the sum so a door SWINGING cannot read as "converged" (its centre and yaw move together
    // in a way the other terms alone under-report). Contributes exactly 0 while phi is pinned.
    const float state_delta = inst.has_prev_conv_state
        ? (std::abs(s.cx - p.cx) + std::abs(s.cy - p.cy) + std::abs(s.w - p.w) +
           std::abs(s.h - p.h) + std::abs(s.yaw - p.yaw) + std::abs(s.phi - p.phi))
        : std::numeric_limits<float>::max();
    inst.prev_conv_state = s;
    inst.has_prev_conv_state = true;

    // The convergence RULE (counter, verdict, graph writes) is shared — common/obj/convergence.h. What stays
    // here is the one per-object part: which DOFs enter state_delta, above.
    const float model_uncertainty = belief_uncertainty(inst);
    const bool stable_edge = rc::converge::step(*G, node, state_delta, model_uncertainty,
                                                inst.frames_converged, inst.model_stable,
                                                {cfg_.state_eps, cfg_.K_stable});
    if (fitter_->should_log(inst))
    {
        const auto& cs = inst.model.state();
        std::print("[{}] convergence: pos=({:.2f},{:.2f}) yaw={:.2f} Δstate={:.4f} stable={}/{} U(Σ)={:.3f}m\n",
                   inst.node_name, cs.cx, cs.cy, cs.yaw, state_delta, inst.frames_converged, cfg_.K_stable,
                   model_uncertainty);
    }

    if (stable_edge and inst.model_stable)
        std::print("door_concept: node '{}' STABLE (F={:.4f})\n", inst.node_name, free_energy);
}

void SpecificWorker::step_epistemic(rc::DoorInstance& inst, DSR::Node& node)
{
    const rc::door::CycleCost::Scope epistemic_cost(cost_, rc::door::CycleCost::Epistemic);   // nested in `core` (the fit calls it)
    // Peripheral hypothesis (Part C-birth) — GLANCE or GO-AND-CHECK, decided by whether it has a RANGE.
    //
    //   · bearing only  → ORIENT: rotate in place down the ray. There is no trustworthy (x,y) to drive to,
    //                     so proposing one would be inventing a destination. The broad along-ray Σ already
    //                     makes the gain high, and one glance usually collapses it.
    //   · with a range  → the normal Servo path: the hypothesis has a real (x,y), so the planner's viewpoint
    //                     is meaningful and the affordance becomes "GO THERE and check". This is the rung the
    //                     range cascade unlocks (door_bearing_range.h).
    //
    // Note this reads `hypothesis_range_known`, not the σ, deliberately: how MUCH the range is trusted is
    // already carried by Σ into the planner's gain and stand-off, so a second σ test here would double-count.
    const bool orient = inst.is_bearing_hypothesis and not inst.hypothesis_range_known;

    // The cycle around the planner call is SHARED (common/epistemic_step). ★For door the important part of
    // that move is the FIRST bail path: the not-yet-initialised belief used to `return` bare, leaving a
    // just-completed affordance Completed for ever. Only the is_finite path held the offer; now both do,
    // because the shared step has exactly one bail path.
    rc::epistemic::StepHooks<rc::EpistemicProposal> hooks;

    // ★D4 — A LOOK THE CONTROLLER HANDED BACK IS EVIDENCE ITS SITE IS BLOCKED (gold13: the look was offered inside Bed(1); the
    //   controller found no route and spun). The occupancy the controller plans on is not in the NBV planner's obstacle set, so the
    //   memory is the only channel. Same model as the approach (door_approach_pose.h); the sites are weighted in the planner.
    const auto look_now_ms = static_cast<std::int64_t>(rc::provenance::now_ms());
    const float look_memory_s = cfg_.pragmatic.approach_refusal_memory_s;
    inst.look_unplaceable = false;
    inst.look_memory.prune(look_now_ms, look_memory_s);
    if (const auto aid = inst.affordance.node_id(); aid != 0)
        if (const auto an = G->get_node(aid); an.has_value())
        {
            const bool active  = G->get_attrib_by_name<active_att>(an.value()).value_or(false);
            const bool pending = G->get_attrib_by_name<epistemic_pending_att>(an.value()).value_or(true);
            const auto outcome = rc::affordance::read_outcome(an.value());
            if (pending)
                inst.look_handback_taken = false;
            else if (not active and not inst.look_handback_taken and inst.look_offered_valid
                     and (outcome == rc::affordance::Outcome::Unreachable or outcome == rc::affordance::Outcome::Infeasible
                          or outcome == rc::affordance::Outcome::OutsideRoom))
            {
                const float side = (inst.look_offered_xy - inst.aperture.centre_xy()).dot(inst.aperture.across_u()) < 0.0f ? -1.0f : 1.0f;
                inst.look_memory.refuse(inst.aperture, side, G ? rc::room::current_room_frame(*G) : std::string{},
                                        inst.look_offered_xy, look_now_ms);
                inst.look_handback_taken = true;
                std::print("door_concept: [look] {} site ({:.2f},{:.2f}) handed back ({}) — remembered as blocked (decays on {:.0f} s); "
                           "the look is re-sited around it\n", inst.node_name, inst.look_offered_xy.x(), inst.look_offered_xy.y(),
                           rc::affordance::to_string(outcome), look_memory_s);
            }
        }

    hooks.compute = [&]() -> std::optional<rc::EpistemicProposal>
    {
        // Σ-based D-optimal NBV from the belief. Skip until the belief has seen its first frame (else Σ is
        // the broad prior and the proposal is moot).
        if (not inst.ai2_initialized)
            return std::nullopt;
        // Obstacles = the other fitted objects PLUS THE WALLS. The walls are what makes an edge-on view of a
        // door impossible, and without them the planner sent the affordance to a point ON the wall: the leaf's
        // ±x faces have normals lying in the wall plane, so their viewpoints sit several metres along it (live
        // 2026-08-07: `face=-x d=3.67m`). Furniture alone could never say that — `collect_graph_obstacles`
        // reads only `object`/`box` nodes. With the wall present, a grazing sightline has to traverse metres
        // of it and `visible_fraction` collapses continuously, so "view the door from a cone about its normal"
        // is a CONSEQUENCE of the geometry rather than an angular rule anyone had to write down.
        //
        // Every known aperture is punched out of the run, this door's included — otherwise the wall would
        // block the honest head-on views too, since the leaf sits inside the wall's own footprint. Other doors
        // are gaps as well: you really can see through a doorway across the room.
        auto obstacles = rc::nbv::obstacles_excluding(scene_obstacles(), inst.node_id);   // the cycle's one walk, minus this door
        if (fitter_->has_room_polygon())
        {
            std::vector<rc::nbv::WallGap> gaps;
            gaps.reserve(fitter_->instances().size());
            for (const auto& [oid, other] : fitter_->instances())
            {
                if (other.is_bearing_hypothesis or not other.ai2_initialized)
                    continue;   // no trustworthy aperture yet — punching a hole here would invent a sightline
                const auto& os = other.model.state();
                gaps.push_back({Eigen::Vector2f(os.ap_cx, os.ap_cy), 0.5f * os.w});
            }
            // Wall depth = the depth of material this aperture is cut through, i.e. the leaf's own fitted
            // thickness. A derived physical quantity, not a new knob — and occlusion by a plane is insensitive
            // to it anyway (a ray either crosses the plane or runs along it).
            const auto walls = rc::nbv::wall_obstacles(fitter_->room_polygon(),
                                                       std::max(1e-3f, inst.model.state().thickness), gaps);
            obstacles.insert(obstacles.end(), walls.begin(), walls.end());
        }
        nbv_obstacle_count_ = static_cast<int>(obstacles.size());   // 0 walls ⇒ the room polygon never arrived

        rc::nbv::Plan nbv_plan;
        const std::string look_room = G ? rc::room::current_room_frame(*G) : std::string{};
        const std::function<float(const Eigen::Vector2f&)> site_refused = [&](const Eigen::Vector2f& q)
        {
            const float side = (q - inst.aperture.centre_xy()).dot(inst.aperture.across_u()) < 0.0f ? -1.0f : 1.0f;
            return inst.look_memory.p_refused(inst.aperture, side, look_room, q, look_now_ms, look_memory_s,
                                              0.5f * cfg_.pragmatic.robot_passage_width_m + cfg_.pragmatic.passage_margin_m);
        };
        // The existence question rides in the same gain (nats): high for a door only the 360 has reported, ~0 once the ZED settled it.
        const rc::ExistenceLook exist_look{inst.belief.p(), core_->detectors().zed.hit_rate, core_->detectors().zed.false_alarm};
        rc::EpistemicProposal prop =
            epistemic_planner_.compute(inst.ai2_belief, cfg_.ai2_range_noise_lat_per_m, cfg_.ai2_sigma_base_m,
                                       scene_sensor(), obstacles,
                                       fitter_->room_polygon(), &nbv_plan, &exist_look, &site_refused);
        log_nbv_decision(inst, nbv_plan, prop);   // logs REFUSED proposals too — keep it before the check
        // ★D4: the look's offer probability is the share of its worth the hand-backs left; the same Schmitt band as the pragmatic
        //   affordances (offer above offer_prob, withdraw below withdraw_prob) — continuous in the memory, no exact-zero test.
        if (prop.valid and prop.is_finite())
        {
            const auto& pg = cfg_.pragmatic;
            inst.look_offer_on = inst.look_offer_on ? prop.offer_share >= pg.withdraw_prob : prop.offer_share > pg.offer_prob;
            if (not inst.look_offer_on)
            {
                inst.look_unplaceable = true;
                return std::nullopt;
            }
        }
        // Degenerate (non-finite) fit — retry next cycle.
        if (not prop.valid or not prop.is_finite())
            return std::nullopt;
        if (orient)
            prop.epistemic_target_yaw_rad = inst.hypothesis_azimuth;
        return prop;
    };

    // Write attributes to the door node (read by legacy consumers)
    hooks.record = [&](const rc::EpistemicProposal& published, float /*raw_gain*/)
    {
        scene_graph_->write_epistemic_proposal(node, published);
        // ★D4: the site a hand-back refers to is the one the step PUBLISHES here, not every cycle's computed proposal.
        inst.look_offered_xy = {published.epistemic_target_x_m, published.epistemic_target_y_m};
        inst.look_offered_valid = true;
    };

    hooks.on_affordance_created = [this] { trigger_graph_layout_twopi(); };

    rc::epistemic::step(inst, *G,
                        {.cooldown_cycles = cfg_.epistemic_cooldown_cycles, .orient_mode = orient},
                        hooks);

    // A look that cannot be placed anywhere is WITHDRAWN, never left offered at a site already handed back (the executing claim,
    // if any, is the controller's to finish). It returns by itself as the remembered hand-backs decay.
    if (inst.look_unplaceable and inst.affordance.node_id() != 0
        and inst.affordance.state() != rc::ObjectAffordance::State::executing)
    {
        inst.affordance.remove();
        inst.look_offered_valid = false;
        std::print("door_concept: [look] {} WITHDRAWN — every viewpoint that sees the door is a remembered hand-back "
                   "(back as they decay on {:.0f} s)\n", inst.node_name, look_memory_s);
    }
}


// ═══ THE THREE PRAGMATIC AFFORDANCES: approach / open / cross ════════════════════════════════════
//
// See door_pragmatics.h for the model and common/pragmatic_affordance for the protocol. What lives here
// is the wiring: measure the preconditions, publish them on the door node so the contracts have
// something to hold a predicate against, offer or withdraw each affordance, and — the one side effect
// this agent has on the world — ask a provider to move the leaf when the consumer claims `open`.

// Reported evidence: poll the ltom_report_* nodes (metaconcept, LTOM-owned) about doors, at most once a second, on the main thread.
// Read only: a report never creates a node here. A scored report (report_outcome) keeps folding with its survival weight until LTOM sweeps its node.
// The stamp is the node-name suffix (ltom_report_<stamp>), which is LTOM's ReportRecord::stamp and what door_report_stamp must echo.
void SpecificWorker::poll_door_reports()
{
    const auto now_ms = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::system_clock::now().time_since_epoch()).count());
    if (not G or now_ms < door_reports_polled_ms_ + 1000)
        return;
    door_reports_polled_ms_ = now_ms;
    constexpr std::string_view prefix = "ltom_report_";
    door_reports_.clear();
    for (const auto& n : G->get_nodes_by_type("metaconcept"))
    {
        if (not n.name().starts_with(prefix))
            continue;
        const auto pred = G->get_attrib_by_name<report_predicate_att>(n);
        const auto target = G->get_attrib_by_name<report_target_att>(n);
        const auto llr = G->get_attrib_by_name<report_llr_att>(n);
        const auto said = G->get_attrib_by_name<report_said_ms_att>(n);
        if (not pred or not target or not llr or not said or not std::isfinite(*llr))
            continue;
        const bool open = *pred == "door_open";
        if (not open and *pred != "door_shut")
            continue;   // an object report: LTOM's
        const std::string_view tail = std::string_view(n.name()).substr(prefix.size());
        std::uint64_t stamp = 0;
        const auto [end, ec] = std::from_chars(tail.data(), tail.data() + tail.size(), stamp);
        if (ec != std::errc{} or end != tail.data() + tail.size() or stamp == 0)
            continue;
        door_reports_[*target].push_back({.stamp = stamp, .said_ms = *said, .says_open = open, .llr = static_cast<double>(*llr),
                                       .scored = G->get_attrib_by_name<report_outcome_att>(n).has_value()});
    }
}

std::span<const rc::door::DoorReport> SpecificWorker::reports_about(const std::string& door_name) const
{
    const auto it = door_reports_.find(door_name);
    return it == door_reports_.end() ? std::span<const rc::door::DoorReport>{} : std::span<const rc::door::DoorReport>(it->second);
}

// What the agent believes about INTERACTING with one door, this cycle. Every field carries its own
// `*_known`: "could not compute" is a different fact from "computed and it is false", and conflating
// the two is how a standing offer gets withdrawn by a missing input.
rc::door::InteractionState SpecificWorker::compute_interaction_state(const rc::DoorInstance& inst) const
{
    rc::door::InteractionState st;
    const auto& pg = cfg_.pragmatic;
    // A bearing-only hypothesis has no located aperture — there is nothing to approach, open or cross
    // yet, only a direction to look in. That is the epistemic affordance's job, and it already has it.
    if (not inst.ai2_initialized or inst.is_bearing_hypothesis)
        return st;

    const auto& ap = inst.aperture;
    st.phi_rad       = inst.phi_est;
    st.phi_known     = true;
    // Task L: the span the logs and the cross precondition quote is the EXPECTATION over the whole leaf posterior (the same
    // curve P(passable) marginalises), not the span at its mean angle: a posterior split between a shut and an open leaf has
    // a mean angle at which neither is true. Without a curve (a mirror's memory) it falls back to the mean angle.
    st.clear_width_m = inst.phi_curve_log.empty() ? rc::door::clear_width(ap.w, inst.phi_est)
                                                  : rc::door::clear_width_expected(inst.phi_curve_log, ap.w);

    // ── P(passable) ──────────────────────────────────────────────────────────────────────────────
    // MARGINALISED over the leaf-angle posterior, never read off its argmax: measured 2026-09-10 the
    // phi support curve is nearly flat (peak 0.007–0.245), so its argmax is noise, and a parameter the
    // data does not identify must not be allowed to decide whether an affordance exists.
    const float needed = pg.robot_passage_width_m + pg.passage_margin_m;
    // ★Task E: …AND OVER THE APERTURE WIDTH'S OWN (reported, honest) σ: an estimate the mask disagrees with lowers P(passable)
    //   (and, in the approach offer below, the predicted P(complete)) continuously instead of reading exactly yes or no.
    const float sigma_w_rep = std::sqrt(std::max(0.0f, inst.ai2_belief.covariance_reported()(1, 1)));
    // ★ Task 11 fix round 1: IN LOG SPACE (rc::door::passable_logit over the posterior's log weights). The linear float
    //   sum underflowed every passable angle of a collapsed curve to exactly 0 — an absorbing "certainly shut" that no
    //   later evidence could move. The log-odds is kept beside p_open; p_open = σ(it).
    st.sigma_w_post  = std::sqrt(std::max(0.0f, inst.ai2_belief.covariance()(1, 1)));
    st.sigma_w_model = std::sqrt(std::max(0.0f, inst.ai2_belief.model_error_var().second));
    st.phi_curve_n   = static_cast<int>(inst.phi_curve_log.size());
    // Reported evidence: the person's latest report about THIS door is folded in as a survival-weighted mixture (door_report.h)
    // into p_open_reported, which only the offers read; p_open (door_open_prob: the open/close contracts' completion) stays
    // perception (I1, final review). Survival comes from the leaf channel's inferred push hazard (per second), the belief's own
    // open/shut volatility, so an old report fades with no new constant.
    const auto fold_door_report = [&](rc::door::InteractionState& s, const rc::DoorInstance& d)
    {
        const auto now_ms = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::system_clock::now().time_since_epoch()).count());
        rc::door::fold_door_report(s, reports_about(d.node_name), now_ms, d.leaf_channel.hazard());   // the belief's own push hazard per second (Gamma posterior), no new constant
    };
    // The opening the LiDAR measured this cycle (door_opening_edges.h): the body fits through what the beams crossed, whatever the leaf model reads.
    const float p_opening_seen = rc::door::measured_passable(inst.opening_runs, needed);
    if (const auto l0 = rc::door::passable_logit(inst.phi_curve_log, ap.w, needed, 0.0f); l0.has_value()) st.p_open_logit_w0 = rc::door::fuse_measured_opening(*l0, p_opening_seen);
    if (const auto l = rc::door::passable_logit(inst.phi_curve_log, ap.w, needed, sigma_w_rep); l.has_value())
    {
        st.p_open_logit = rc::door::fuse_measured_opening(*l, p_opening_seen);
        fold_door_report(st, inst);
        st.p_open = static_cast<float>(rc::door::sigmoid(st.p_open_logit));
        st.p_open_known = true;
        st.p_open_from_curve = true;
    }
    else if (const auto p = rc::door::passable_prob(inst.phi_curve, ap.w, needed); p.has_value())
    {
        st.p_open = *p;   // a curve carried without its log weights (a mirror's memory): the linear form
        st.p_open_logit = std::log(std::max(1e-300, double(*p))) - std::log(std::max(1e-300, 1.0 - double(*p)));
        fold_door_report(st, inst);
        st.p_open = static_cast<float>(rc::door::sigmoid(st.p_open_logit));
        st.p_open_known = true;
        st.p_open_from_curve = true;
    }
    else if (pg.phi_sigma_rad > 0.0f and not inst.phi_from_command)
    {
        // ★NOT REACHED WHILE phi_est IS OUR OWN COMMAND. See DoorInstance::phi_from_command: with no
        // curve AND an armed anticipation, marginalising over N(phi_est, sigma) would report the door
        // wide open because we ASKED for it to be, satisfy the `open` contract's own completion
        // predicate, and return Satisfied for a leaf that may not have moved. p_open_known then stays
        // false, write_interaction_state publishes the neutral 0, and `open` can only complete on a real
        // observation — or time out, which is the honest outcome when nobody ever saw the door open.
        // ★NO CURVE THIS CYCLE IS THE NORMAL CASE AT THE MOMENT IT MATTERS, which is why this branch is
        // not a fallback but part of the design. estimate_phi() clears phi_curve and refills it only from
        // a fresh mask — and this agent's own config records that the ADE20K posterior over a plainly
        // visible closed door collapses 0.995 → 0.048 as the robot CLOSES on it. So the door stops being
        // segmented exactly when the robot is in the actuation zone: read off the curve alone, `open`
        // would vanish at the only range from which it can be taken.
        // What stands in is the BELIEF about the angle, which is maintained across cycles: phi_est is a
        // rate-limited posterior mean carrying estimate_phi's own persistence prior. Its width is not
        // tracked, so it is supplied (phi_sigma_rad) and the SAME passability question is asked under a
        // discretised Gaussian about phi_est. Still a marginalisation, still no angle threshold — the
        // difference from the branch above is only where the weights come from, and the published
        // door_open_prob_from_curve flag says which so the two can never be confused in a log.
        std::vector<std::pair<float, float>> prior_curve;
        prior_curve.reserve(17);
        for (int i = -8; i <= 8; ++i)
        {
            const float z   = 0.25f * static_cast<float>(i);            // ±2σ in quarter-σ steps
            const float phi = std::clamp(inst.phi_est + z * pg.phi_sigma_rad,
                                          0.0f, static_cast<float>(M_PI) * 0.5f);
            prior_curve.emplace_back(phi, std::exp(-0.5f * z * z));
        }
        if (const auto p = rc::door::passable_prob(prior_curve, ap.w, needed); p.has_value())
        {
            st.p_open = *p;
            st.p_open_logit = std::log(std::max(1e-300, double(*p))) - std::log(std::max(1e-300, 1.0 - double(*p)));
            fold_door_report(st, inst);
            st.p_open = static_cast<float>(rc::door::sigmoid(st.p_open_logit));
            st.p_open_known = true;
            st.p_open_from_curve = false;
        }
    }

    // ── P(the robot is in the actuation zone), and which SIDE it is on ───────────────────────────
    if (not inner_eigen_)
        return st;
    const auto rtb = inner_eigen_->get_transformation_matrix(rc::room::current_room_frame(*G), "body", 0);
    if (not rtb.has_value())
        return st;   // ALWAYS check the optional (CLAUDE.md); no pose ⇒ nothing below is knowable
    const Eigen::Vector2f robot(static_cast<float>(rtb.value()(0, 3)),
                                 static_cast<float>(rtb.value()(1, 3)));
    const Eigen::Vector2f centre = ap.centre_xy();
    const Eigen::Vector2f normal = ap.across_u();
    const Eigen::Vector2f delta  = robot - centre;

    st.robot_side    = normal.dot(delta);      // signed distance to the aperture PLANE
    st.robot_range_m = delta.norm();

    // σ of that range: the door's own along-wall uncertainty projected onto the radial direction, plus
    // the robot↔door pose-chain uncertainty. The floor is what keeps this a probability rather than a
    // step function — with σ == 0, P(d ≤ R) is exactly the distance threshold this design avoids.
    const Eigen::Vector2f radial = st.robot_range_m > 1e-4f ? Eigen::Vector2f(delta / st.robot_range_m)
                                                             : normal;
    const float sigma_s  = std::sqrt(std::max(0.0f, inst.ai2_belief.covariance()(0, 0)));  // θ = [s,w,h]
    const float var_door = std::pow(radial.dot(ap.wall_u) * sigma_s, 2.0f);
    const float var_pose = radial.x() * radial.x() * inst.chain_cov_xx
                         + radial.y() * radial.y() * inst.chain_cov_yy;
    const float sigma    = std::sqrt(var_door
                                     + std::max(var_pose, pg.pose_sigma_floor_m * pg.pose_sigma_floor_m));
    // ★THE ACTUATION ZONE IS A BAND. Near edge = the leaf's own swept arc: a door hinged on the aperture
    // edge reaches a full aperture-width out from the wall plane at 90 degrees, and since `LeafState::swing`
    // is NEVER FITTED (door_fitter sets it from config and it stays there) we cannot claim it opens away
    // from us. A robot inside that arc is struck by the door it just asked to be opened. Far edge = beyond
    // it a request is not unambiguously about THIS door. Both edges are physical; the old disc modelled
    // only the far one, so `open` stayed on offer right up against the leaf — failing toward the danger.
    const float d_arc = rc::door::safe_standoff(ap.w, pg);   // the FULL swept arc: the leaf surely swings toward the robot
    // The leaf's side as the node publishes it (door_leaf_memory.h): the same probabilities the memory stores.
    {
        const bool swing_same_ = not inst.swing_llr_ref.has_value() or (*inst.swing_llr_ref > 0.f) == (inst.leaf.swing > 0.f);
        const bool hinge_same_ = not inst.hinge_llr_ref.has_value() or *inst.hinge_llr_ref == inst.leaf.hinge;
        st.leaf_into_room_prob = rc::door::leafmem::p_into_room(inst.leaf.swing, swing_same_ ? inst.swing_llr : -inst.swing_llr);
        // the node's +x end (its yaw = the aperture's) is the belief's FAR jamb iff x_node . wall_u >= 0
        const bool plus_is_far = Eigen::Vector2f(std::cos(inst.model.state().ap_yaw), std::sin(inst.model.state().ap_yaw))
                                     .dot(ap.wall_u) >= 0.0f;
        st.leaf_hinge_plus_prob = rc::door::leafmem::p_hinge_plus((inst.leaf.hinge == rc::door::HingeSide::Far) == plus_is_far,
                                                                  hinge_same_ ? inst.hinge_llr : -inst.hinge_llr);
    }
    // First pass at the FULL arc: it only picks the side of the wall to stand on.
    float d_min = d_arc;
    float d_max = std::max(pg.actuation_reach_m, d_min + 0.30f);   // a band, never empty
    st.safe_standoff_m = d_min;
    // Stand in the MIDDLE of the actuation band: furthest from both failure modes (inside the leaf's arc on
    // one side, too far to be about this door on the other) and so the most tolerant of the pose error that
    // put us there. ★NOT ApproachStandoffM when that is inside the arc — a configured distance cannot know
    // how wide this particular door is.
    st.approach_standoff_m = 0.5f * (d_min + d_max);
    // ★WHICH SIDE is a REGION question, not a half-plane one (live try25/28: the robot, inside room_1 but
    // beyond the plane of door_24's partition, was sent to (1.84,2.78) — outside the room). Stand on the side
    // whose stand-off is in the same region of the room polygon as the robot; see rc::door::approach_side.
    st.approach_side = rc::door::approach_side(ap, robot, st.robot_side, st.approach_standoff_m,
                                               fitter_->room_polygon());
    // ★THE ARC FOLLOWS THE LEAF'S SIDE (chained-actions spec, "Leaf direction in memory"): a leaf that swings AWAY from the side
    //  we stand on needs only the body's clearance; one that swings TOWARD it, its length + the swing clearance. A chance
    //  constraint on P(hit), weighted by P(toward) (door_leaf_memory.h swing_weighted_arc) — equal to the full arc when it surely
    //  swings toward us, so a door of unknown or toward leaf keeps the old standoff.
    {
        const float p_toward = rc::door::leafmem::p_leaf_toward(st.leaf_into_room_prob, st.approach_side > 0.0f ? 1.0f : 0.0f);
        d_min = rc::door::leafmem::swing_weighted_arc(d_arc, 0.5f * pg.robot_passage_width_m, sigma, p_toward,
                                                      rc::door::kCloseContactRiskMax);
        d_max = std::max(pg.actuation_reach_m, d_min + 0.30f);
        st.safe_standoff_m = d_min;
        st.approach_standoff_m = 0.5f * (d_min + d_max);
    }
    // ★AT THE DOOR INCLUDES THE VIEWING ANGLE (tourP8): range alone put the robot "in band" 58° off the normal, 0.69 m from
    //  the wall, from where the doorway could not be seen. The opening must be in front: P(w·|cos θ| ≥ body) under the same σ.
    const float cos_t = rc::door::facing_cos(delta.x(), delta.y(), normal.x(), normal.y());
    st.p_facing   = rc::door::prob_facing_opening(cos_t, ap.w, needed, sigma);
    st.facing_deg = std::acos(std::clamp(std::abs(cos_t), 0.0f, 1.0f)) * 57.2958f;
    st.p_band        = rc::door::prob_in_band(st.robot_range_m, d_min, d_max, sigma) * st.p_facing;
    // Marginalise the near edge over the door's state (see InteractionState::p_reach). Without a leaf-angle
    // posterior this cycle the door is treated as one that may need swinging: the band alone, as before.
    const float p_open_now = st.p_open_known ? std::clamp(st.p_open, 0.0f, 1.0f) : 0.0f;
    st.p_within      = rc::door::prob_within(st.robot_range_m, d_max, sigma) * st.p_facing;
    // DR3 round 2: ONE definition of the contract's measurement (door_passability.h door_reach_prob), shared with the published band
    st.p_reach       = rc::door::door_reach_prob(st.robot_range_m, d_min, d_max, sigma, st.p_facing, p_open_now);
    st.p_reach_known = true;
    st.range_sigma_m = sigma;
    // P(clear of the leaf's swing) for `close`, the swing SIDE included (door_close_clear.h): the MAP side's log-odds read as
    // the cross corridor reads them (signed against the reference they were accumulated for).
    {
        const bool swing_same = not inst.swing_llr_ref.has_value() or (*inst.swing_llr_ref > 0.f) == (inst.leaf.swing > 0.f);
        st.p_close_clear = rc::door::prob_clear_of_swing(st.robot_range_m, st.robot_side, d_arc, sigma, inst.leaf.swing,
                                                          swing_same ? inst.swing_llr : -inst.swing_llr,
                                                          0.5f * pg.robot_passage_width_m);
    }

    // ── P(the cross is executable from HERE): at the door x corridor clear of the leaf x passable ────────────────
    // The run is robot -> through-pose (the far side of the room being LEFT, the same side the cross offer latches).
    if (st.p_open_known and not inst.phi_curve_log.empty())
    {
        const float leave_side = rc::door::interior_side(ap, st.approach_standoff_m, fitter_->room_polygon(), st.approach_side);
        const float cross_standoff = std::max(pg.cross_standoff_m, 2.0f * inst.leaf_pose.half_w
                                              + 0.5f * pg.robot_passage_width_m + pg.swing_clearance_m);
        const auto thr = rc::door::through_pose(ap, leave_side, cross_standoff);
        rc::door::CrossCorridorBelief cb;
        cb.ap = ap; cb.phi_curve_log = inst.phi_curve_log;
        cb.hinge = inst.leaf.hinge; cb.swing = inst.leaf.swing;
        // the log-odds are signed against the reference they were last accumulated for (hinge_llr_ref / swing_llr_ref): read
        // them as the odds of the MAP leaf, exactly as the anchor does (specificworker_anchor.cpp)
        const bool hinge_same = not inst.hinge_llr_ref.has_value() or *inst.hinge_llr_ref == inst.leaf.hinge;
        const bool swing_same = not inst.swing_llr_ref.has_value() or (*inst.swing_llr_ref > 0.f) == (inst.leaf.swing > 0.f);
        cb.hinge_llr = hinge_same ? inst.hinge_llr : -inst.hinge_llr;
        cb.swing_llr = swing_same ? inst.swing_llr : -inst.swing_llr;
        // body half-width + the passage margin's half: the same body the passability uses; the gap's σ is the range's own
        st.p_corridor_clear = rc::door::prob_corridor_clear(cb, robot, Eigen::Vector2f(thr.x, thr.y),
                                                            0.5f * needed, sigma);
        // a measured span is a corridor the beams themselves crossed: the same evidence, the same OR
        st.p_corridor_clear = 1.0f - (1.0f - st.p_corridor_clear) * (1.0f - rc::door::measured_passable(inst.opening_runs, needed));
        st.corr_lateral_m = (robot - ap.centre_xy()).dot(ap.wall_u);
        st.corr_hinge_llr = cb.hinge_llr; st.corr_swing_llr = cb.swing_llr;
        // ★ "AT THE DOOR" FOR A CROSS IS FACING THE OPENING, NOT THE ACTUATION BAND (2026-11-01, user: "the prob of going
        //   through is too low even for really good starting positions"). p_within is P(range <= the actuation reach, 2.0 m):
        //   the question for `open`/`close`, which ask a provider to move a leaf. warm10: facing the opening at 1-5 deg from
        //   2.2-2.4 m it read 0.00-0.01 and P(cross executable) with it; farther away only takes longer to drive through.
        //   What decides whether the run can be made from here is the opening's apparent span (P(facing)) and the leaf.
        st.p_cross_exec = rc::door::cross_exec_prob(st.p_facing, st.p_corridor_clear, st.p_open);
        st.p_cross_exec_known = true;
    }

    // ── crossing progress, signed against the side latched when the claim was made ───────────────
    // "Crossed" is a CHANGE of side, not a position, so it is only defined while a claim is outstanding.
    // Outside one it stays 0 and unknown, and write_interaction_state publishes the neutral 0.
    if (std::isfinite(inst.cross_side0))
    {
        const float sgn = inst.cross_side0 < 0.0f ? -1.0f : +1.0f;
        st.crossing_progress = std::clamp(-sgn * st.robot_side
                                          / std::max(1e-3f, pg.cross_clearance_m), -1.0f, 1.0f);
        st.crossing_known = true;
    }
    return st;
}

// Decision log: the instance is being torn down — every affordance still offered is withdrawn WITH it (the node goes with
// the door), and the per-door transition memory is dropped so it cannot grow for ever.
void SpecificWorker::log_instance_teardown(const rc::DoorInstance& inst, const char* why)
{
    if (decision_log_.enabled())
    {
        using K = rc::door::DoorDecisionKind;
        const std::pair<const char*, const rc::pragmatic::PragmaticAffordance*> pr[] = {
            {"approach", &inst.aff_approach}, {"open", &inst.aff_open}, {"cross", &inst.aff_cross}, {"close", &inst.aff_close}};
        for (const auto& [kind, aff] : pr)
            if (aff->is_offered())
                decision_log_.record(K::AffWithdrawn, inst.node_id, inst.node_name, aff->epoch(), aff->last_p(), 0, 0,
                                     std::string(kind) + ":" + why);
        if (inst.affordance.node_id() != 0)
            decision_log_.record(K::AffWithdrawn, inst.node_id, inst.node_name, 0, 0, 0, 0, std::string("epistemic:") + why);
    }
    for (const char* k : {"approach", "open", "cross", "close", "epistemic"})
        aff_seen_.erase({inst.node_id, k});
}

// Decision log: the epistemic aff_door_N (ObjectAffordance) offered / withdrawn, seen after step_epistemic.
void SpecificWorker::log_epistemic_transition(const rc::DoorInstance& inst)
{
    if (not decision_log_.enabled())
        return;
    auto& seen = aff_seen_[{inst.node_id, "epistemic"}];
    const bool offered = inst.affordance.node_id() != 0;
    if (offered != seen.offered)
        decision_log_.record(offered ? rc::door::DoorDecisionKind::AffOffered : rc::door::DoorDecisionKind::AffWithdrawn,
                             inst.node_id, inst.node_name, 0, 0, 0, 0, "epistemic");
    seen.offered = offered;
}

// Decision log: an affordance's state TRANSITIONS, once each, as seen right after the cycle's update(). OFFERED/WITHDRAWN
// follow is_offered() (the node exists), EXECUTING follows claimed() (the consumer took it). a = the epoch on our node,
// b = P(precondition) last measured, c = P(claimed epoch) unused (0). Pure observation — decides nothing.
void SpecificWorker::log_affordance_transitions(const rc::DoorInstance& inst, const char* kind,
                                                const rc::pragmatic::PragmaticAffordance& aff)
{
    if (not decision_log_.enabled())
        return;
    auto& seen = aff_seen_[{inst.node_id, kind}];
    using K = rc::door::DoorDecisionKind;
    const bool offered = aff.is_offered(), claimed = aff.claimed();
    if (offered and not seen.offered)
        decision_log_.record(K::AffOffered, inst.node_id, inst.node_name, aff.epoch(), aff.last_p(), 0, 0, kind);
    if (claimed and not seen.claimed)
        decision_log_.record(K::AffExecuting, inst.node_id, inst.node_name, aff.epoch(), aff.last_p(), 0, 0, kind);
    if (not offered and seen.offered)
        decision_log_.record(K::AffWithdrawn, inst.node_id, inst.node_name, aff.epoch(), aff.last_p(), 0, 0, kind);
    seen = {offered, claimed};
}

// consume_completion() + the decision-log row (a = epoch, b = P(precondition), c = the outcome code).
bool SpecificWorker::consume_completion_logged(const rc::DoorInstance& inst, const char* kind,
                                               rc::pragmatic::PragmaticAffordance& aff)
{
    if (not aff.consume_completion())
        return false;
    decision_log_.record(rc::door::DoorDecisionKind::AffCompleted, inst.node_id, inst.node_name, aff.epoch(), aff.last_p(),
                       static_cast<double>(static_cast<int>(aff.outcome())), 0, kind);
    return true;
}

void SpecificWorker::step_pragmatic_affordances(rc::DoorInstance& inst)
{
    if (not G or not scene_graph_)
        return;
    auto node_opt = G->get_node(inst.node_id);
    if (not node_opt.has_value())
        return;   // the door node is gone this cycle; del_node_slot will reset the affordances

    poll_door_reports();
    const auto& pg = cfg_.pragmatic;
    if (not inst.pragmatic_inited)
    {
        const rc::pragmatic::PragmaticAffordance::Policy pol{.offer_prob    = pg.offer_prob,
                                                              .withdraw_prob = pg.withdraw_prob,
                                                              .stable_cycles = pg.stable_cycles};
        inst.aff_approach.init(G, inst.node_id, inst.node_name, "approach", pol);
        inst.aff_open    .init(G, inst.node_id, inst.node_name, "open",     pol);
        inst.aff_cross   .init(G, inst.node_id, inst.node_name, "cross",    pol);
        inst.aff_close   .init(G, inst.node_id, inst.node_name, "close",    pol);
        inst.pragmatic_inited = true;
    }

    // Measure once, publish once, decide on exactly what was published. The dashboard, the log and the
    // three offers therefore cannot disagree about which cycle they are describing.
    inst.interaction = compute_interaction_state(inst);
    const auto& st = inst.interaction;
    // The first fresh leaf measurement after the person spoke scores the report, once: door_report_stamp / door_report_outcome =
    // P(the reported state | perception only) go on the door node and LTOM reads them. The report keeps folding (with its survival) until LTOM sweeps its node.
    if (inst.phi_measured and st.p_open_from_curve and not inst.phi_from_command)
    {
        const auto now_ms = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::system_clock::now().time_since_epoch()).count());
        // ONE stamp/outcome slot per door node, for the latest report: it stays in it until LTOM has scored it. Committed only
        // after a successful write; a stamp no longer on the node (failed write, node recreated) is written again (M1).
        auto& slot = report_slots_[inst.node_name];
        const auto on_node = G->get_attrib_by_name<door_report_stamp_att>(*node_opt);
        if (const auto r = slot.next(reports_about(inst.node_name), now_ms,
                                     on_node.has_value() ? std::optional<std::uint64_t>{*on_node} : std::nullopt); r.has_value())
        {
            G->add_or_modify_attrib_local<door_report_stamp_att>(*node_opt, r->stamp);
            G->add_or_modify_attrib_local<door_report_outcome_att>(
                *node_opt, static_cast<float>(rc::door::report_outcome(st.p_open_logit_perception, r->says_open)));
            if (G->update_node(*node_opt)) slot.written(r->stamp);
            else std::print("door_concept: [report] {} update_node failed for report {}: retried next cycle\n", inst.node_name, r->stamp);
        }
    }
    // Task 11 fix round 1 (cost): the leaf channel scores the second jamb every cycle only while the hinge matters.
    inst.hinge_question_live = inst.aff_approach.claimed() or inst.aff_open.claimed() or inst.aff_cross.claimed()
                               or inst.aff_close.claimed()
                               or (passage_anchor_.has_value()
                                   and (passage_anchor_->door_id == inst.node_id or passage_anchor_->door_name == inst.node_name));
    scene_graph_->write_interaction_state(node_opt.value(), st);
    // The existence memory rides the same update_node, and only what CHANGED: the ledger string (O(views) formats, KBs on the wire)
    // is rebuilt only when ViewLedger::version() / its view count moved since the last write.
    if (inst.ai2_initialized and not inst.is_bearing_hypothesis)
    {
        auto& pub = memory_published_[inst.node_id];
        const auto& led = inst.belief.ledger;
        const bool ledger_moved = not pub.has_ledger_sig or pub.ledger_version != led.version() or pub.ledger_views != led.views().size();
        // covariance()(2, 2) is the height: theta = [s, w, h, d]
        auto now = rc::door::memnote::note_of(identity_of(inst, ledger_moved),
                                              std::sqrt(std::max(0.0f, inst.ai2_belief.covariance()(2, 2))));
        const auto d = rc::door::memnote::changed_since(now, pub.has_ledger_sig ? &pub.last : nullptr);
        const auto gone = rc::door::memnote::gone_since(now, pub.has_ledger_sig ? &pub.last : nullptr, ledger_moved);
        if (rc::door::memnote::any_change(d))
        {
            scene_graph_->write_memory_state(node_opt.value(), d);
            rc::door::memnote::apply_changes(pub.last, d);
        }
        if (gone.any())   // a field written before and absent now (a lost leaf, an emptied ledger): its stale attribute goes
            rc::door::memnote::erase_gone(*G, node_opt.value(), pub.last, gone);
        pub.ledger_version = led.version(); pub.ledger_views = led.views().size(); pub.has_ledger_sig = true;
    }
    G->update_node(node_opt.value());

    // The public assertion about this doorway, decided on the SAME measurement the offers below use.
    step_transitable_edge(inst, st);

    const bool located = st.phi_known and st.p_reach_known;   // a real aperture AND a robot pose

    // A node appearing or disappearing changes the graph's shape, so the viewer's layout has to be
    // recomputed — the same reason the epistemic step has an on_affordance_created hook.
    const bool had_any = inst.aff_approach.is_offered() or inst.aff_open.is_offered()
                      or inst.aff_cross.is_offered() or inst.aff_close.is_offered();

    // ── approach ─────────────────────────────────────────────────────────────────────────────────
    // ★UNCONDITIONAL (p = 1) for a located door: a door can always be walked up to. What falls away as
    // the robot arrives is its VALUE, not its availability — approaching a door you are already at is
    // worth nothing, and saying so as a value rather than as a withdrawal is what stops the
    // complete→re-offer→complete ping-pong a preconditioned version would produce at the doorway. Its
    // completion predicate is door_reach_prob. For a door believed SHUT that is the band, i.e. `open`'s own
    // precondition, so "approach succeeded" and "open became possible" are one measurement; for a door
    // believed OPEN the leaf's arc no longer matters and anywhere within reach counts (InteractionState::p_reach).
    {
        rc::pragmatic::Offer o;
        o.known = located;
        // ★D-A: the best standpoint in the actuation band on the robot's side (compute_interaction_state), given the
        // standpoints the controller has handed back — P(the contract completes)·P(inside the room)·P(not refused),
        // door_approach_pose.h. That score IS the offer's probability (fix round I-1): a band the hand-backs have used up
        // falls below WithdrawProb and the offer policy withdraws it, re-offering as the evidence decays. It does not
        // depend on where the robot is, so it cannot ping-pong at the doorway (what o.p = 1 used to guard). A changed pose
        // bumps the epoch by itself.
        const std::int64_t now_ms = static_cast<std::int64_t>(rc::provenance::now_ms());
        inst.approach_memory.prune(now_ms, pg.approach_refusal_memory_s);
        rc::door::ApproachProblem apb;
        apb.side = st.approach_side;
        apb.d_min = st.safe_standoff_m;
        apb.d_max = std::max(pg.actuation_reach_m, st.safe_standoff_m + 0.30f);
        // Fix round 2: the pose and the offer's AVAILABILITY at the NOMINAL σ (the pose floor) — independent of the live σ,
        // so no availability cliff and no argmax staircase churning the epoch; the LIVE σ AT ARRIVAL (the localiser's pose
        // covariance at the standpoint: translation + yaw × standoff — not the stale far-range mask chain) scales the VALUE.
        apb.sigma = pg.pose_sigma_floor_m;
        apb.sigma_arrival = rc::door::arrival_sigma(robot_pose_cov_in_room().value_or(Eigen::Matrix3f::Zero()),
                                                    0.5f * (apb.d_min + apb.d_max), pg.pose_sigma_floor_m);
        apb.needed_w = pg.robot_passage_width_m + pg.passage_margin_m;
        apb.sigma_w = std::sqrt(std::max(0.0f, inst.ai2_belief.covariance_reported()(1, 1)));   // Task E / DR3 r4: band AND P(complete) over the width nodes w, w ± √3σ_w
        apb.memory_s = pg.approach_refusal_memory_s;
        apb.footprint_r = 0.5f * pg.robot_passage_width_m + pg.passage_margin_m;
        apb.room = G ? rc::room::current_room_frame(*G) : std::string{};
        apb.polygon = fitter_->room_polygon();
        // ★ 2026-10-24: ON THE AXIS (door_approach_pose.h) — P(complete) mixes over the door's state, and the search runs inward
        //   to the body's reach, so a refused standpoint shortens the standoff instead of moving beside the door.
        apb.p_open = st.p_open_known ? std::clamp(st.p_open, 0.0f, 1.0f) : 0.0f;
        apb.s_floor = apb.footprint_r;
        const auto choice = rc::door::choose_approach_pose(inst.aperture, apb, inst.approach_memory, now_ms);
        const auto free_choice = rc::door::choose_approach_pose(inst.aperture, apb, rc::door::ApproachMemory{}, now_ms);
        const auto& pose = choice.pose;
        // The offer's probability: the share of the band's serviceability the hand-backs have left — the best score now
        // over the best score with no hand-back remembered. 1 with no hand-back (as before), → 0 as the band is used up.
        // ★ A DOOR THAT DOES NOT EXIST AFFORDS NOTHING (user 2026-10-31, pingpong27: the robot drove at a phantom door_1 on
        //   the other wall, existence p 0.05, while its offers stood): open and cross carry P(exists) in their offer.
        // ★ EXCEPT A DOOR RESTORED FROM MEMORY AND NOT SEEN SINCE (2026-11-13, chat_e2e15): its approach carries P(exists)
        //   in its VALUE, not its offer — going to the standpoint is the act that SETTLES whether it exists
        //   (CONCEPT_AGENT_LIFECYCLE.md, "Restored remembered doors": re-requiring a sighting made `cross door_1` fail in
        //   tourP2). door_21, restored from a 12-day-old row aged to P 0.30, offered neither an approach (below the offer
        //   line) nor a look (it is live), so `cross door_21` failed approach_not_offered 3/3 and the robot never went to
        //   see it. Seen ⇒ restored_unseen() ends and the door is an ordinary one; not seen from the standpoint ⇒ absence
        //   evidence (P(detect), wall line of sight) retires it. Its cross/open keep × P(exists): never crossed unseen.
        const bool settle_by_going = rc::door::restored_unseen(inst);
        o.p   = rc::door::approach_offer_prob(choice, free_choice) * (settle_by_going ? 1.0f : inst.belief.p());
        o.x_m = pose.x; o.y_m = pose.y; o.yaw_rad = pose.yaw;
        inst.approach_offered_xy = {pose.x, pose.y};
        inst.approach_offered_valid = true;
        inst.approach_room = apb.room;
        inst.approach_side = apb.side;
        // M-3: the pose the consumer CLAIMED (what it is driving to, after its own repairs) is the one a hand-back refers to.
        if (inst.aff_approach.claimed() and inst.aff_approach.claim().has_value())
        {
            const auto& cl = inst.aff_approach.claim().value();
            if (not inst.approach_claimed_valid or cl.epoch != inst.approach_claimed_epoch)   // a NEW claim replaces the old
                inst.approach_claimed_epoch = cl.epoch;
            inst.approach_claimed_xy = {cl.x, cl.y};
            inst.approach_claimed_valid = true;
        }
        else if (inst.approach_claimed_valid and inst.aff_approach.epoch() != inst.approach_claimed_epoch)
            inst.approach_claimed_valid = false;   // the claimed proposal was replaced and nobody claims the new one
        // VALUE (nats): the preference for being at the door (DoorAffordance.ValueApproach) times the chance the approach can
        // COMPLETE — p_complete_live: from where the localisation will put the robot AND under the door belief's REPORTED width σ
        // (apb.sigma_w, via approach_pose's width nodes — the published band below is their hull), so a poor estimate lowers it
        // instead of withdrawing the offer. ★Task E: no longer × (1 − P(reach)).
        // That factor made the value vanish on arrival ("approaching a door you are already at is worth nothing") to stop a
        // complete→re-offer ping-pong in the OPEN contest — pragmatic offers are not in the open contest any more (they are
        // selected only when a passage names them) — and in a passage it would let the door's epistemic look (a few tenths of
        // a nat) out-bid an approach that is about to complete. The value is the goal's, not the distance's; the controller
        // charges distance itself (G = λ·dist − value, the selector's own score).
        o.value    = pg.value_approach * choice.p_complete_live * (settle_by_going ? inst.belief.p() : 1.0f);   // P(exists) once
        o.contract = rc::door::approach_contract(pg);
        o.why      = std::format("P(complete at arrival σ {:.2f}) {:.2f}; P(served)={:.2f} = P(complete) {:.2f} × P(inside) {:.2f} × P(not refused) {:.2f} at standoff {:.2f} "
                                 "lateral {:+.2f} ({} hand-back(s) remembered); robot P(reach)={:.2f} = P(open) {:.2f} mix of "
                                 "P(band) {:.2f} ⇒ value {:.3f} nats; range {:.2f} m "
                                 "in band [{:.2f},{:.2f}] σ {:.2f}, w {:.2f}", apb.sigma_arrival, choice.p_complete_live, choice.score, choice.p_complete, choice.p_inside,
                                 1.0f - choice.p_refused, choice.standoff, choice.lateral, inst.approach_memory.refused.size(),
                                 st.p_reach, st.p_open_known ? st.p_open : 0.0f, st.p_band, o.value, st.robot_range_m,
                                 st.safe_standoff_m, std::max(pg.actuation_reach_m, st.safe_standoff_m + 0.30f),
                                 st.range_sigma_m, inst.aperture.w);
        o.why += std::format(" × P(exists) {:.2f}{}", inst.belief.p(),
                             settle_by_going ? " in the VALUE (restored, unseen: going there settles it)" : "");
        o.why += passable_parts(st);
        inst.aff_approach.update(o);
        log_affordance_transitions(inst, "approach", inst.aff_approach);
        // ★ C1 (controller, bedpilot4_P01; review I2): THE BAND, PUBLISHED. door_reach_prob = P(in band)·P(facing) (with P(open)) cannot
        //   tell the controller WHERE the contract would complete, so it publishes that set: the standoffs on the door axis (approach
        //   side) at which reach_prob_at — this agent's own definition, at the σ the offer predicts it is read at on arrival (DR3) — meets the approach
        //   contract's level (kApproachCompleteProb, the one constant the contract carries). On the axis P(facing) is the aperture's
        //   own (a viewing angle of 0), so the interval is the shut-door band the controller must stand in. Written on
        //   aff_<door>_approach as aff_view_standoff_min/max (existing types; object_relative is NOT set, so no viewpoint consumer
        //   reads them); lo > hi = the contract completes nowhere on the axis. The scan step is the interval's resolution, written
        //   only when the interval changes.
        if (located and G and inst.aff_approach.node_id() != 0)
        {
            // ★DR3: under the OFFER's problem (apb: the σ the contract is predicted to be read at on arrival), not the current
            //   range σ — one model for the offer and its band (door_approach_pose.h approach_band).
            const auto [lo, hi] = rc::door::approach_band(inst.aperture, apb);
            if (auto an = G->get_node(inst.aff_approach.node_id()); an.has_value())
            {
                const auto lo_old = G->get_attrib_by_name<aff_view_standoff_min_att>(an.value());
                const auto hi_old = G->get_attrib_by_name<aff_view_standoff_max_att>(an.value());
                if (not lo_old.has_value() or not hi_old.has_value() or lo_old.value() != lo or hi_old.value() != hi)
                {
                    G->add_or_modify_attrib_local<aff_view_standoff_min_att>(an.value(), lo);
                    G->add_or_modify_attrib_local<aff_view_standoff_max_att>(an.value(), hi);
                    G->update_node(an.value());
                }
            }
        }
    }

    // ── open ─────────────────────────────────────────────────────────────────────────────────────
    // Possible when the robot is believed to be IN the actuation zone AND the aperture is believed NOT
    // passable. Both halves are needed: offering "open" from across the room is a request the consumer
    // would have to chain by itself, and offering it for a door already standing open is asking for a
    // no-op. The product is the joint probability under the two independent beliefs — no gate on either.
    {
        rc::pragmatic::Offer o;
        o.known = located and st.p_open_known and not cfg_.door_control_endpoint.empty();
        // ★ THE OFFER IS AVAILABILITY: P(shut) (2026-10-29, recog_try18 — as cross_offer_prob is P(passable)). Where the
        //   robot must stand (the band, outside the leaf's arc) is the contract's pre: clause, not the offer: multiplied in,
        //   a robot that stopped 0.2 m short of the vantage (P(in band) 0.27 at the band's edge under σ) saw `open`
        //   WITHDRAWN, and nothing ever moved it back — the door route waited 600 s at a shut door.
        o.p     = std::clamp(1.0f - st.p_open_reported, 0.0f, 1.0f) * inst.belief.p();   // a phantom affords no `open`; the person's report counts (I1)
        if (inst.actuation_refused)
        {
            // ★A REFUSAL IS INFORMATION, and this kind is permanent: UnknownDoor / NotActuable mean never
            // ask again. Keeping the affordance on the wire would advertise an action that can only fail,
            // and an impossible offer with a plausible price is worse than silence.
            o.p   = 0.0f;
            o.why = "the provider cannot actuate this door: " + inst.actuation_note;
        }
        else
            o.why = std::format("P(in band)={:.2f} (incl. P(facing)={:.2f} at {:.0f} deg off the normal) × P(shut)={:.2f}{}",
                                 st.p_band, st.p_facing, st.facing_deg,
                                 1.0f - st.p_open_reported, st.p_open_from_curve ? "" : " (phi from the belief, no curve)");
        if (st.report_stamp != 0)
            o.why += std::format(" [the person's report {} folded in; perception alone P(shut)={:.2f}]", st.report_stamp, 1.0f - st.p_open);
        const auto pose = rc::door::front_pose(inst.aperture, st.approach_side, st.approach_standoff_m);
        // Orient policy: the (x,y) is informational — the consumer does not navigate, it turns to face
        // the leaf and waits for the world to change. The YAW is the part that acts.
        o.x_m = pose.x; o.y_m = pose.y; o.yaw_rad = pose.yaw;
        o.value    = pg.value_open;
        o.contract = rc::door::open_contract(pg);
        o.why += std::format(" × P(exists) {:.2f}", inst.belief.p());
        inst.aff_open.update(o);
        log_affordance_transitions(inst, "open", inst.aff_open);
    }

    // ── cross ────────────────────────────────────────────────────────────────────────────────────
    // Possible exactly while the aperture is believed passable for THIS robot's body. The target is on
    // the far side and the heading carries the robot through; completion is the change of side.
    {
        rc::pragmatic::Offer o;
        o.known = located and st.p_open_known;
        // D3: the OFFER is availability (P(passable)); the robot's pose enters only through the contract's `pre:`
        // (door_cross_exec_prob), which makes the controller re-approach. See rc::door::cross_offer_prob.
        o.p     = rc::door::cross_offer_prob(st.p_open_reported) * inst.belief.p();   // a phantom affords no `cross`; the person's report counts (I1)
        if (not inst.aff_cross.claimed() or inst.cross_side_latched == 0.0f)
            inst.cross_side_latched = rc::door::interior_side(inst.aperture, st.approach_standoff_m,
                                                              fitter_->room_polygon(), st.approach_side);   // leave THIS room
        // ★ PAST THE LEAF, NOT INTO IT (2026-10-13). A leaf swung to the FAR side stands up to its own width deep
        //   beside the doorway; a through-pose at the fixed CrossStandoffM (1.2 m) on the centre line put the
        //   robot's footprint against it — live try36: `standpoint (0.03,-1.05) occupied` by the open DOOR_1 leaf,
        //   cross unreachable, robot stuck in room_2. The leaf's own pose says how deep it reaches beyond the
        //   aperture plane: stand past its tip by half the body + the swing clearance (never nearer than configured).
        // ★THE SWEPT RADIUS, NOT THE ESTIMATED TIP (2026-10-13). The swing SIDE is never fitted (config SwingDir,
        //   one value for every face) and phi flips; try43: room_2's face of DOOR_1 modelled its leaf in room_2, so the
        //   far-side depth read 0, the target sat 1.27 m out — inside the real leaf at 104° (`standpoint (0.04,-1.27)
        //   occupied`, 6361 returns), and the robot stalled IN the doorway. What the kinematics guarantee whatever the
        //   side and the angle: the leaf never reaches past its own width from the aperture plane.
        // ★ 2026-10-24 (user): "cross should provide a point just at the other side of the door" — DoorAffordance.CrossTargetM
        //   (door_approach_pose.h cross_target_depth); unset, the swept-radius depth above.
        const float cross_standoff = rc::door::cross_target_depth(pg.cross_target_m, pg.cross_standoff_m, inst.leaf_pose.half_w,
                                                                    pg.robot_passage_width_m, pg.swing_clearance_m);
        inst.cross_standoff_m = cross_standoff;
        const auto pose = rc::door::through_pose(inst.aperture, inst.cross_side_latched, cross_standoff);
        o.x_m = pose.x; o.y_m = pose.y; o.yaw_rad = pose.yaw;
        o.value    = pg.value_cross;
        o.contract = rc::door::cross_contract(pg);
        o.why      = std::format("P(passable)={:.2f} (log-odds {:+.1f}) — clear span {:.2f} m at phi={:.2f} rad vs {:.2f} m of body"
                                 " × P(at the door)={:.2f} [actuation band; the cross uses P(facing) {:.2f} at {:.0f} deg] (range {:.2f} m ≤ {:.2f}, σ {:.2f})"
                                 " × P(corridor clear of the leaf)={:.2f} (robot {:+.2f} m along the wall, hinge llr {:+.1f}, swing llr {:+.1f}) ⇒ P(cross executable)={:.2f} [pre: only; the offer is P(passable)]",
                                 st.p_open, st.p_open_logit, st.clear_width_m, st.phi_rad,
                                 pg.robot_passage_width_m + pg.passage_margin_m, st.p_within, st.p_facing, st.facing_deg,
                                 st.robot_range_m,
                                 std::max(pg.actuation_reach_m, st.safe_standoff_m + 0.30f), st.range_sigma_m,
                                 st.p_corridor_clear, st.corr_lateral_m, st.corr_hinge_llr, st.corr_swing_llr, st.p_cross_exec);
        o.why += std::format(" × P(exists) {:.2f}", inst.belief.p());
        if (st.report_stamp != 0)
            o.why += std::format(" [offer P(passable)={:.2f} with the person's report {} folded in]", st.p_open_reported, st.report_stamp);
        o.why += passable_parts(st);
        inst.aff_cross.update(o);
        log_affordance_transitions(inst, "cross", inst.aff_cross);
    }

    // ── close ────────────────────────────────────────────────────────────────────────────────────
    // Possible while the door is believed OPEN. 2026-11-01 (user: the robot stood still after crossing): a REACH — the
    // standpoint faces the door from where the robot is CLEAR of the leaf's swing (swing side included, door_close_clear.h),
    // so the robot drives there; the close REQUEST waits for that clearance (below, where the claim is served). Closing a door
    // onto the robot is the one request this must never make. Pragmatic, so never selected by default: a mission's `close`
    // asks for it.
    {
        rc::pragmatic::Offer o;
        o.known = located and st.p_open_known and not cfg_.door_control_endpoint.empty();
        o.p     = st.p_open_reported;   // the person's report counts in the offer, never in the contract's completion (I1)
        if (inst.actuation_refused)
        {
            o.p   = 0.0f;   // never-ask-again from the provider: see `open`
            o.why = "the provider cannot actuate this door: " + inst.actuation_note;
        }
        else
            o.why = std::format("P(open)={:.2f}; P(clear of the swing)={:.2f} here (range {:.2f} m vs swept {:.2f} m, side {:+.2f} m, "
                                "swing {:+.0f} llr {:+.1f}, σ {:.2f})", st.p_open, st.p_close_clear, st.robot_range_m,
                                st.safe_standoff_m, st.robot_side, inst.leaf.swing, inst.swing_llr, st.range_sigma_m);
        // the standpoint: where the robot is if it is already clear, else the middle of the actuation band (beyond the arc)
        // clear here: stay; else far enough that the close can go out WHEREVER the robot stops (door_close_clear.h close_standoff)
        const float standoff = st.p_close_clear >= 1.0f - rc::door::kCloseContactRiskMax
                                   ? st.robot_range_m : rc::door::close_standoff(st.robot_range_m, st.safe_standoff_m, st.range_sigma_m);
        const auto pose = rc::door::front_pose(inst.aperture, st.approach_side, standoff);
        o.x_m = pose.x; o.y_m = pose.y; o.yaw_rad = pose.yaw;
        o.value    = pg.value_open;
        o.contract = rc::door::close_contract(pg);
        inst.aff_close.update(o);
        log_affordance_transitions(inst, "close", inst.aff_close);
    }

    if (const bool has_any = inst.aff_approach.is_offered() or inst.aff_open.is_offered()
                          or inst.aff_cross.is_offered() or inst.aff_close.is_offered(); has_any != had_any)
        trigger_graph_layout_twopi();

    // ── the side effects of a claim ──────────────────────────────────────────────────────────────
    // ★ONE-SHOTS, taken from the affordance rather than recomputed from the flags. `open` has a real
    // effect in the world; firing it per cycle while the claim stands would queue a request per cycle.
    // ★A CLAIM IS SERVED, NOT CONSUMED-AND-FORGOTTEN (2026-10-13). consume_claim() is a one-shot; if the claim
    // could not be acted on the cycle it landed, the request used to be lost for good and the claim timed out
    // (try43 leg 1: two timeouts, the operator had to open DOOR_1 by hand). It stays unserved until it is
    // either acted on or the consumer lets it go.
    if (inst.aff_open.consume_claim())
        inst.open_claim_unserved = true;
    if (inst.open_claim_unserved and not inst.aff_open.claimed())
        inst.open_claim_unserved = false;
    if (inst.open_claim_unserved)
    {
        // ★PROTOCOL INVARIANT 2: ACT ON WHAT THE CONSUMER IS EXECUTING, NOT ON OUR LATEST PUBLICATION.
        // A stale epoch (executing_epoch < epistemic_target_epoch) was refused outright because we could not
        // tell which doorway the robot committed to. But the epoch is only a PROXY for that question, and for
        // `open` it never resolves: the controller holds the epoch it committed to by design, while we bump
        // ours every time the front pose refines by 0.1 mm — so the claim stays stale for its whole life.
        // Ask the question itself: is the pose the consumer is actually driving to within actuation reach of
        // THIS aperture? Then the request is about this door whatever the epoch, and the provider door is
        // chosen by this door's own place (request_door_actuation), not by the robot's pose.
        // ★THE CLAIM NAMES THIS DOOR ALREADY: it is a claim on THIS instance's `open` node. The distance test that
        //   stood here (claimed pose within ActuationReachM of the aperture, else "NOT sending a door request") was a
        //   second proxy for the same question, and it answered it wrong whenever the controller's standpoint repair
        //   moved the claimed pose back: try100 leg 1 claimed (-0.69,2.42), 2.2 m from the aperture, the request was
        //   withheld for the whole 12 s claim, the open timed out and the mission failed door_wont_open — the door
        //   was opened only on the next claim. Whether the robot is close enough to pass is `cross`'s business.
        if (not pg.autonomous_actuation)
        {
            inst.open_claim_unserved = false;
            inst.actuation_note = "autonomous actuation is disabled (DoorAffordance.AutonomousActuation)";
            std::print("door_concept: [open] {} was CLAIMED but autonomous actuation is off — "
                       "the request must come from the strip button\n", inst.node_name);
        }
        else
        {
            inst.open_claim_unserved = false;   // served: one request per claim, whatever the provider says
            std::string why;
            // No provider id from here: the request path CHOOSES the provider door per door (nearest by
            // place); pg.actuation_provider_id is only its fallback when no frame resolves.
            if (request_door_actuation(inst, /*open=*/true, /*provider_id=*/std::string{},
                                        "robot needs to pass through", why)
                and (inst.open_actuated = true))
                std::print("door_concept: [open] {} claimed → asked the provider to OPEN it "
                           "(request {} of this run)\n", inst.node_name, inst.actuation_requests);
            else
            {
                inst.actuation_note = why;
                std::print("door_concept: [open] {} claimed but the request was refused LOCALLY: {}\n",
                           inst.node_name, why);
            }
        }
    }
    // `close`, served like `open` (one request per claim). No stale-epoch question: the claimed pose is where the
    // robot already stands, beside THIS door.
    if (inst.aff_close.consume_claim())
        inst.close_claim_unserved = true;
    if (inst.close_claim_unserved and not inst.aff_close.claimed())
        inst.close_claim_unserved = false;
    if (inst.close_claim_unserved and st.p_close_clear < 1.0f - rc::door::kCloseContactRiskMax)
    {
        if (not std::exchange(inst.close_wait_logged, true))
            std::print("door_concept: [close] {} claimed — the request waits until the robot is clear of the swing "
                       "(P(clear) {:.2f})\n", inst.node_name, st.p_close_clear);
    }
    else if (inst.close_claim_unserved)
    {
        inst.close_claim_unserved = false;
        inst.close_wait_logged = false;
        if (not pg.autonomous_actuation)
        {
            inst.actuation_note = "autonomous actuation is disabled (DoorAffordance.AutonomousActuation)";
            std::print("door_concept: [close] {} was CLAIMED but autonomous actuation is off\n", inst.node_name);
        }
        else if (std::string why; request_door_actuation(inst, /*open=*/false, /*provider_id=*/std::string{},
                                                          "the robot has gone through; closing the door behind it", why)
                 and (inst.close_actuated = true))
            std::print("door_concept: [close] {} claimed → asked the provider to CLOSE it (request {} of this run)\n",
                       inst.node_name, inst.actuation_requests);
        else
        {
            inst.actuation_note = why;
            std::print("door_concept: [close] {} claimed but the request was refused LOCALLY: {}\n", inst.node_name, why);
        }
    }
    // ★ A DOOR THAT CHANGES STATE ON OUR COMMAND EXISTS (2026-11-01, warm22 leg 2: door_3 opened on request, was seen open, and
    //   still read P(exists) 0.66 — its remembered evidence aged — so `cross` (P(passable)·P(exists) 0.58) was never offered).
    //   `open` is offered while the door reads SHUT and completes `satisfied` only once it is SEEN open (perceptual goal), and
    //   only after OUR request: a phantom has no leaf to swing on command. One likelihood ratio, Existence.ActuationLlr.
    const auto actuation_evidence = [&](const char* kind, bool& actuated, const rc::pragmatic::PragmaticAffordance& aff)
    {
        if (actuated and aff.outcome() == rc::affordance::Outcome::Satisfied)
        {
            // Task 8: the likelihood ratio enters the door's view ledger ONCE, at the next existence update (ViewLedger::add_actuation)
            inst.pending_actuation_llr += cfg_.exist_actuation_llr;
            std::print("door_concept: [existence] {} changed state on our {} — P(exists) {:.2f}, +{:.2f} nats at the next update\n",
                       inst.node_name, kind, inst.belief.p(), cfg_.exist_actuation_llr);
        }
        actuated = false;
    };
    if (consume_completion_logged(inst, "close", inst.aff_close))
    {
        std::print("door_concept: [close] {} finished, outcome = {} (P(passable) is now {:.2f})\n", inst.node_name,
                   rc::affordance::to_string(inst.aff_close.outcome()), st.p_open);
        actuation_evidence("close", inst.close_actuated, inst.aff_close);
    }
    if (consume_completion_logged(inst, "open", inst.aff_open))
    {
        std::print("door_concept: [open] {} finished, outcome = {} (P(passable) is now {:.2f}{})\n",
                   inst.node_name, rc::affordance::to_string(inst.aff_open.outcome()),
                   st.p_open, st.p_open_known ? "" : ", unmeasured");
        // ★ A DOOR WE TRIED TO OPEN AND THAT DID NOT OPEN (clean5: door_4, a phantom, 18 attempts, L +4.45 throughout, the tour never left the room).
        // ★owner 12-14 (tourDH_p1 door_3): a request that went out is judged against the BELIEF, with its update delay — not the
        //   controller's verdict — and stays live until this door's next actuation (core/open_attempt.h). Nothing that opens at this
        //   place (no request could go out) is the old fixed ratio against; a claim with no request made says nothing.
        if (inst.open_actuated)
        {
            const float d = inst.open_attempt.start(inst.open_due_s, st.p_open, inst.leaf_obs_s, inst.leaf_obs_interval_s, cfg_.exist_actuation_llr);
            inst.pending_actuation_llr += d;
            std::print("door_concept: [existence] {} open attempt judged against the belief: P(open) {:.2f}, {:.1f} s of leaf looks since "
                       "the swing's end (look interval {:.2f} s) — {:+.2f} nats, live until this door's next actuation\n",
                       inst.node_name, st.p_open, std::max(0.0, inst.leaf_obs_s - inst.open_due_s), inst.leaf_obs_interval_s, d);
        }
        else if (const float l = rc::door::core::open_attempt_llr(false, inst.open_request_no_door, false, cfg_.exist_actuation_llr); l < 0.0f)
        {
            inst.pending_actuation_llr += l;
            std::print("door_concept: [existence] {} did not open on our attempt (nothing that opens is at this place) — P(exists) {:.2f}, "
                       "{:.2f} nats at the next update\n", inst.node_name, inst.belief.p(), l);
        }
        inst.open_request_no_door = false;
        inst.open_actuated = false;   // judged above (the attempt term replaces the old satisfied/failed pair)
    }
    if (inst.open_attempt.live)
    {   // the attempt's term follows the belief (replaced, never accumulated) until this door's next actuation
        const float before = inst.open_attempt.applied;
        const float d = inst.open_attempt.update(st.p_open, inst.leaf_obs_s, inst.leaf_obs_interval_s, cfg_.exist_actuation_llr);
        inst.pending_actuation_llr += d;
        if (std::abs(d) > 0.0f and std::signbit(before) != std::signbit(inst.open_attempt.applied))
            std::print("door_concept: [existence] {} open attempt now {:+.2f} nats (P(open) {:.2f})\n", inst.node_name,
                       inst.open_attempt.applied, st.p_open);
    }

    if (inst.aff_cross.consume_claim())
    {
        // ★LATCH THE SIDE, ONCE, HERE. door_crossing_progress is signed against it, so re-latching per
        // cycle would make the measure its own input and read 0 for ever — the crossing could never
        // complete and the contract would always time out.
        //
        // ★AND LATCH IT AGAINST THE CONSUMER'S OWN TARGET WHERE WE HAVE IT (protocol invariant 2: the
        // producer measures progress against executing_target_*, NEVER against its own latest
        // publication). The through-pose we published says which side we EXPECT the robot to end up on;
        // the claim says which side it is actually driving to, after its own repairs. If the consumer
        // repaired our target to the opposite side of the aperture — which it may legitimately do when
        // ours is unreachable — then progress signed against our expectation would count the crossing
        // backwards and the contract could only ever time out. With no edge (a pre-rollout consumer) we
        // fall back to the robot's measured side, which is what this did before.
        inst.cross_side0 = st.robot_side;
        if (const auto& c = inst.aff_cross.claim(); c.has_value())
        {
            const Eigen::Vector2f n = inst.aperture.across_u();
            const Eigen::Vector2f centre = inst.aperture.centre_xy();
            const float target_side = n.dot(Eigen::Vector2f(c->x, c->y) - centre);
            // The robot must END on the far side of the plane from where it starts. If the consumer's
            // committed target is on the SAME side as the robot, this claim is not a crossing at all.
            if (target_side * st.robot_side > 0.0f)
                std::print("door_concept: [cross] ⚠{} claimed, but the consumer is driving to "
                           "({:.2f},{:.2f}), which is on the robot's OWN side of the aperture "
                           "(side {:+.2f} vs robot {:+.2f}) — this claim cannot complete as a crossing\n",
                           inst.node_name, c->x, c->y, target_side, st.robot_side);
        }
        std::print("door_concept: [cross] {} claimed from side {:+.2f} m — through-pose ({:.2f},{:.2f})\n",
                   inst.node_name, inst.cross_side0,
                   rc::door::through_pose(inst.aperture, inst.cross_side_latched, inst.cross_standoff_m).x,
                   rc::door::through_pose(inst.aperture, inst.cross_side_latched, inst.cross_standoff_m).y);
    }
    if (consume_completion_logged(inst, "cross", inst.aff_cross))
    {
        std::print("door_concept: [cross] {} finished, outcome = {} (progress {:+.2f})\n",
                   inst.node_name, rc::affordance::to_string(inst.aff_cross.outcome()),
                   st.crossing_progress);
        inst.cross_side0 = std::numeric_limits<float>::quiet_NaN();
    }
    if (consume_completion_logged(inst, "approach", inst.aff_approach))
    {
        const auto outcome = inst.aff_approach.outcome();
        std::print("door_concept: [approach] {} finished, outcome = {} (P(reach)={:.2f})\n",
                   inst.node_name, rc::affordance::to_string(outcome), st.p_reach);
        // ★D-A: a hand-back names a standpoint the robot could not use — remember it as decaying evidence; the next offer
        // re-solves the pose around it (door_approach_pose.h) instead of re-arming the identical one.
        // M-4: OutsideRoom too — a standpoint the consumer could not place in its room is a standpoint it cannot use.
        // M-3: the CLAIMED pose (the consumer's, after its repairs), else the one offered.
        if ((outcome == rc::affordance::Outcome::Unreachable or outcome == rc::affordance::Outcome::Infeasible
             or outcome == rc::affordance::Outcome::OutsideRoom)
            and (inst.approach_claimed_valid or inst.approach_offered_valid))
        {
            const Eigen::Vector2f xy = inst.approach_claimed_valid ? inst.approach_claimed_xy : inst.approach_offered_xy;
            inst.approach_memory.refuse(inst.aperture, inst.approach_side, inst.approach_room, xy,
                                        static_cast<std::int64_t>(rc::provenance::now_ms()));
            std::print("door_concept: [approach] {} {} standpoint ({:.2f},{:.2f}) handed back — remembered as blocked "
                       "(decays on {:.0f} s); the next offer is re-solved around it\n", inst.node_name,
                       inst.approach_claimed_valid ? "claimed" : "offered", xy.x(), xy.y(),
                       cfg_.pragmatic.approach_refusal_memory_s);
        }
        inst.approach_claimed_valid = false;   // a completion ends that claim
    }
}

// ─── ONE request path: ask a provider to move a door ─────────────────────────────────────────────
//
// Called by the strip buttons AND by the `open` affordance when the consumer claims it. Everything that
// can go wrong about frames, identity and anticipation is decided here, once.
//
// ★NOTHING IN HERE EVER CONCLUDES THAT A DOOR IS OPEN. `Delivered` means the provider did what it was
// asked, not that the world changed; that stays a perceptual question, answered by door_open_prob from
// the image. Wiring a protocol event into a belief is the mistake the affordance work spent a month
// removing.
// The single request path, wrapped so the decision log sees EVERY request, including the ones refused locally.
bool SpecificWorker::request_door_actuation(rc::DoorInstance& inst, bool open, const std::string& provider_id,
                                             const std::string& purpose, std::string& why)
{
    const bool sent = request_door_actuation_impl(inst, open, provider_id, purpose, why);
    decision_log_.record(rc::door::DoorDecisionKind::ActuatorRequest, inst.node_id, inst.node_name, open ? 1.0 : 0.0, sent ? 1.0 : 0.0,
                         double(inst.actuation_requests), 0,
                         purpose + "|" + (sent ? inst.actuation_note : why));
    return sent;
}

bool SpecificWorker::request_door_actuation_impl(rc::DoorInstance& inst, bool open,
                                                  const std::string& provider_id,
                                                  const std::string& purpose, std::string& why)
{
    why.clear();
    if (cfg_.door_control_endpoint.empty())
    { why = "no DoorControl endpoint configured"; return false; }

    // ★THE APERTURE, NOT THE LEAF. What a provider is asked to move is identified by the DOORWAY — the
    // static hole in the wall — and the leaf is the part that moves. At phi == 0 the two coincide
    // exactly, so this is identical to the previous behaviour today, and it stops the quoted pose
    // wandering by w/2 the moment a leaf actually swings, which is precisely when we ask again.
    const auto& ap        = inst.aperture;
    const Eigen::Vector2f xy = ap.centre_xy();
    const float yaw       = ap.yaw();
    const float width_m   = ap.w;

    // ── world←room: WHERE IS OUR DOOR IN THE PROVIDER'S FRAME ─────────────────────────────────────────
    // ★ROOT IS NOT A WORLD FRAME (root-caused 2026-10-12). The RT tree is root→Shadow (static identity)
    // and Shadow→room_k (room_concept writes T_robot←room on that edge), so get_transformation_matrix(
    // "root", room) is the ROBOT's pose inverse — a frame that moves with the robot. That is the "6.45 m
    // and ~90° out" measured on door_3, and it is why a world pose quoted through root wandered by metres.
    // It is no longer used.
    // ★AND THE LEARNED REGISTRATION WAS POISONED. Every request that named the CONFIGURED id
    // (ActuationProviderId = DOOR_1) recorded "this door ↔ DOOR_1" as an operator correspondence —
    // including requests for the OTHER door — and pairs from different rooms' frames were fitted together.
    // Live logs show 2-pair fits with 1.07-1.47 m residual being used anyway; door_19 went out at
    // (-5268, 10327) mm against DOOR_1's true (-4769, 9380).
    // Sources, best first:
    //   1. the simulator's witness: world←body from robot_gt_* (sim only; absent on the real robot) ∘
    //      body←room from the graph. Error = the localiser's error, centimetres, in ANY room.
    //   2. the learned registration, but only pairs recorded IN THIS ROOM by an OPERATOR pick.
    const std::string room_name = rc::room::current_room_frame(*G);
    Eigen::Matrix4d world_T_room = Eigen::Matrix4d::Identity();
    bool have_tf = false;
    std::string tf_source;
    if (inner_eigen_)
        if (const auto robots = G->get_nodes_by_type("robot"); not robots.empty())
        {
            const auto gx = G->get_attrib_by_name<robot_gt_x_att>(robots.front());
            const auto gy = G->get_attrib_by_name<robot_gt_y_att>(robots.front());
            const auto ga = G->get_attrib_by_name<robot_gt_angle_att>(robots.front());
            if (gx.has_value() and gy.has_value() and ga.has_value())
                if (const auto rtb = inner_eigen_->get_transformation_matrix(room_name, "body", 0); rtb.has_value())
                {
                    world_T_room = rc::world_T_body_from_sim_gt(gx.value(), gy.value(), ga.value())
                                 * rtb.value().matrix().inverse();
                    have_tf = true;
                    tf_source = std::format("sim witness: robot_gt ({:.3f}, {:.3f}) m ∘ body←{}", gx.value(),
                                            gy.value(), room_name);
                }
        }
    if (not have_tf)
        if (const auto& f = door_registration_.solve(room_name); f.valid)
            if (const auto reg = door_registration_.world_T_room(); reg.has_value())
            {
                world_T_room = *reg;
                have_tf = true;
                tf_source = std::format("learned registration of {} ({} pair(s), residual {:.3f} m{})", room_name,
                                        f.n_pairs, f.residual_m, f.provisional ? ", PROVISIONAL" : "");
            }

    // ── WHICH PROVIDER DOOR: operator pick > nearest by place > configured fallback ──────────────────
    // ★A CONFIGURED ID NO LONGER OVERRIDES EVERY DOOR. It used to be passed as if an operator had picked
    // it, so every door this agent opened — including the second door of room 1 — was sent to DOOR_1.
    // Now the provider door is CHOSEN PER DOOR, by world position, and the choice is logged with its
    // distance. The configured id is consulted only when there is no frame to match in at all.
    const bool operator_pick = not provider_id.empty();
    std::string chosen_id = provider_id;
    std::string id_reason = operator_pick ? "operator pick (strip)" : "";
    const Eigen::Vector2f ours_world = (world_T_room * Eigen::Vector4d(xy.x(), xy.y(), 0.0, 1.0))
                                           .head<2>().cast<float>();
    if (not operator_pick and have_tf)
    {
        if (door_actuator_.caps().doors.empty())
            actuator_refresh_caps();   // the strip UI normally refreshes these; a headless run may not have
        if (const auto m = rc::nearest_provider_door(door_actuator_.caps().doors, ours_world); m.has_value())
        {
            if (m->dist_m > cfg_.pragmatic.actuation_match_max_m)
            {
                why = std::format("nearest advertised door {} is {:.2f} m from {} at world ({:.2f}, {:.2f}) m "
                                  "(> DoorAffordance.ActuationMatchMaxM {:.2f}) — not asking to open some other "
                                  "door [{}]", m->id, m->dist_m, inst.node_name, ours_world.x(), ours_world.y(),
                                  cfg_.pragmatic.actuation_match_max_m, tf_source);
                std::println("door_concept: [actuator] REFUSED locally: {}", why);
                if (open) inst.open_request_no_door = true;
                return false;
            }
            chosen_id = m->id;
            id_reason = m->runner_up_m >= 0.0f
                ? std::format("nearest by place: {:.2f} m (runner-up {:.2f} m)", m->dist_m, m->runner_up_m)
                : std::format("nearest by place: {:.2f} m (only advertised door)", m->dist_m);
        }
        else
            id_reason = "provider advertises no ids — it resolves by the pose sent";
    }
    if (chosen_id.empty() and not have_tf)
    {
        if (cfg_.pragmatic.actuation_provider_id.empty())
        {
            why = std::format("no world←{} transform (no sim witness, no registration for this room) and no "
                              "DoorAffordance.ActuationProviderId fallback — pick a provider door in the strip",
                              room_name);
            return false;
        }
        chosen_id = cfg_.pragmatic.actuation_provider_id;
        id_reason = "⚠CONFIGURED FALLBACK (DoorAffordance.ActuationProviderId): no frame to match by place";
    }
    std::println("door_concept: [actuator] {} {} -> provider door '{}' — {}; our door at world ({:.3f}, {:.3f}) m "
                 "[{}]", open ? "OPEN" : "CLOSE", inst.node_name, chosen_id.empty() ? "(by place)" : chosen_id,
                 id_reason, ours_world.x(), ours_world.y(), have_tf ? tf_source : "no transform");

    door_pending_ = actuator_request(inst.node_name, xy, yaw, width_m, open, world_T_room,
                                     purpose, chosen_id);
    if (not door_pending_.has_value())
    { why = "no provider"; return false; }
    ++inst.actuation_requests;
    inst.actuation_note = door_pending_->state;

    // ★A REFUSAL IS INFORMATION, AND THE KINDS DIFFER (door_actuator.h). UnknownDoor / NotActuable mean
    // never ask again, and the `open` affordance reads this to stop offering an action that can only
    // fail. TemporarilyBusy and Declined are NOT latched: "later" and "a person said no this time" are
    // different beliefs from "this door cannot be actuated", and collapsing them into one would retire a
    // perfectly good affordance on a transient.
    if (door_pending_->settled)
    {
        const auto& st = door_pending_->state;
        // ★The state text is DoorActuator's refusal_text ("refused: unknown door" / "not actuable"); the
        // CamelCase enum names never appear in it, so this latch could not fire until 2026-10-12.
        if (st.find("unknown door") != std::string::npos or st.find("not actuable") != std::string::npos)
        {
            inst.actuation_refused = true;
            std::print("door_concept: [actuator] {} is NOT ACTUABLE by this provider ({}) — "
                       "the `open` affordance will stop being offered for it\n", inst.node_name, st);
        }
    }

    // ★A SUCCESSFUL BY-NAME REQUEST IS A LABELLED CORRESPONDENCE, and it is free. The operator has just
    // asserted "the door I believe here is the one you call DOOR_1" — a pair of poses in the two frames,
    // produced as a side effect of pressing a button. Two such pairs pin the rigid transform outright,
    // which is what makes the autonomous (by place) path possible at all: a robot deciding on its own to
    // open a door has nobody to pick a name from a list.
    // ★ONLY AN OPERATOR PICK IS A CORRESPONDENCE. A configured fallback id, or one this agent chose itself,
    // asserts nothing new — recording those is exactly how "door_21 ↔ DOOR_0" AND "door_21 ↔ DOOR_1" both
    // ended up in the file. And the pair is a fact about THIS room's frame only (Pair::room).
    if (operator_pick and not door_pending_->settled)
        for (const auto& d : door_actuator_.caps().doors)
            if (d.id == provider_id)
            {
                // The pair carries BOTH yaws, so a one-pair fit can recover rotation and the result is
                // identical after a restart instead of silently assuming none.
                door_registration_.add({xy, d.xy_mm / 1000.0f, inst.node_name, d.id, yaw, d.angle, room_name},
                                       "etc/door_world_registration.csv");
                const auto& f = door_registration_.solve(room_name);
                std::println("door_concept: [registration] {} pair(s) -> theta {:+.3f} rad "
                             "t ({:+.3f}, {:+.3f}) m, residual {:.3f} m{}",
                             f.n_pairs, f.theta, f.t.x(), f.t.y(), f.residual_m,
                             f.provisional ? "  ⚠PROVISIONAL (one pair: rotation from yaws)" : "");
                break;
            }

    // ★ARM THE ANTICIPATION. The request just issued is a prediction about the world: from now until the
    // swing completes, the leaf angle is a known function of time. Handing that to the estimator is what
    // stops the agent being surprised by its own action — with phi pinned, the predicted silhouette
    // stayed in the doorway the leaf had just left, all 420 samples went dark, and the existence channel
    // deleted the door BECAUSE it obeyed. The command enters as a PRIOR on phi, never as a licence to
    // suppress evidence: the estimate is still scored against the image every cycle and can refute it.
    if (not door_pending_->settled)
    {
        inst.phi_cmd_from   = inst.phi_est;
        inst.phi_cmd_to     = open ? std::min(cfg_.pragmatic.actuation_open_rad, cfg_.phi_max_rad) : 0.0f;
        inst.phi_cmd_rate   = cfg_.pragmatic.actuation_swing_rate;   // MUST match the bridge; see the config
        inst.phi_cmd_t0     = std::chrono::steady_clock::now();
        inst.phi_cmd_active = true;
        // owner 12-14 (core/open_attempt.h): a new actuation of this door ends the last open attempt's evidence window; an open
        // starts the next one's clock — the leaf, if the door is real, stands open from the swing's end
        inst.open_attempt.freeze();
        if (open)
            inst.open_due_s = std::chrono::duration<double>(inst.phi_cmd_t0.time_since_epoch()).count()
                            + (inst.phi_cmd_rate > 0.0f ? std::abs(inst.phi_cmd_to - inst.phi_cmd_from) / inst.phi_cmd_rate : 0.0f);
        std::println("door_concept: [phi] anticipating {} swing {:.2f} -> {:.2f} rad at {:.2f} rad/s",
                     inst.node_name, inst.phi_cmd_from, inst.phi_cmd_to, inst.phi_cmd_rate);
        // ★ONE PHYSICAL DOOR, ONE LEAF (warm34). The provider door id names the PHYSICAL leaf; this face is one of its faces.
        //   The command is evidence about the leaf for every OTHER face of it (door_provider_faces.h): their remembered
        //   rows move toward the commanded angle, so a face nobody has looked at since does not keep believing the old state.
        if (not chosen_id.empty())
        {
            const std::string face_room = current_room_name();
            provider_faces_.note(chosen_id, face_room, xy);
            bool changed = false;
            for (const auto& other : provider_faces_.others(chosen_id, face_room))
                if (rc::door::apply_actuation_to_face(identities_, other, inst.phi_cmd_to, cfg_.phi_max_rad,
                                                      static_cast<std::int64_t>(rc::provenance::now_ms()),
                                                      identity_radius_m(), core_->places().hazard_per_s()))
                {
                    changed = true;
                    std::println("door_concept: [phi] {} '{}' of provider door '{}' -> its other face in '{}' told: leaf commanded to "
                                 "{:.2f} rad (obeyed p={:.2f})", open ? "OPEN" : "CLOSE", inst.node_name, chosen_id, other.room,
                                 inst.phi_cmd_to, rc::door::kActuationObeyed);
                }
            if (changed)
            {
                // The core's place table follows (one source of L and age for a candidate seeded from it): same aged evidence and
                // stamp as the identity row. The last SIGHTING is untouched - the command is not one.
                for (const auto& r : identities_)
                    if (auto* pr = core_->places().find(r.room, r.name); pr != nullptr and r.seen_wall_ms.has_value()
                        and pr->last_seen_wall_ms != *r.seen_wall_ms)
                    {
                        if (r.exist_logodds.has_value()) pr->L_evidence = *r.exist_logodds;
                        if (r.exist_physical.has_value()) pr->physical = *r.exist_physical;
                        pr->last_seen_wall_ms = *r.seen_wall_ms;
                    }
                save_identities();
            }
        }
    }
    return true;
}


// ═══ WHICH ROOM ARE WE IN — follow `current`, and let go of the room we leave ════════════════════

std::optional<std::uint64_t> SpecificWorker::resolve_current_room() const
{
    if (not G) return std::nullopt;
    // `current` is ltsm_agent's ONE output into the live graph: robot --[current]--> room. Read it by
    // EDGE TYPE rather than by walking from a robot node we would have to identify by name — the robot
    // node is "Shadow" on one platform and something else on the next, and a name is a second source of
    // truth that drifts. The destination's TYPE is the check that matters.
    std::optional<std::uint64_t> found;
    int n_room_edges = 0;
    for (const auto& e : G->get_edges_by_type("current"))
    {
        const auto dst = G->get_node(e.to());
        if (not dst.has_value() or dst.value().type() != "room")
            continue;                       // a `current` edge to something that is not a room is not ours to read
        ++n_room_edges;
        found = e.to();
    }
    // ★TWO `current` EDGES IS AMBIGUOUS, AND GUESSING IS WORSE THAN WAITING. It would mean the owner is
    // mid-write or two writers exist; either way picking one at random could let go of a room we are
    // still in. Report nothing, which the caller treats as "no information", not as a release.
    if (n_room_edges > 1)
    {
        static int warned = 0;
        if (warned++ % 120 == 0)
            std::print("door_concept: [room] {} `current` edges point at rooms — ambiguous, not following "
                       "any of them until exactly one remains\n", n_room_edges);
        return std::nullopt;
    }
    return found;
}

void SpecificWorker::step_room_following()
{
    if (not G) return;
    latch_recall_names();   // BEFORE the switch below: ltsm may retire the recall the moment the room is live again
    const auto current = resolve_current_room();

    // ★ABSENCE OF A `current` EDGE IS NOT A RELEASE, and this is the whole backward-compatibility
    // contract. Nothing in today's fleet publishes that edge, so `current` is nullopt everywhere and this
    // function must behave exactly as the old latch did — otherwise shipping it would make every agent
    // let go of every room on the first cycle. "Nobody has told me where I am" and "I have been told I am
    // somewhere else" are different facts and only the second one releases anything.
    if (not current.has_value())
    {
        if (room_node_id_ == 0)                       // the legacy first-resolution path, unchanged
        {
            // ★Not rooms.front(): with a proto-room in the graph that is a coin toss (unordered_set).
            if (const auto room = rc::room::current_room(*G); room.has_value())
            {
                room_node_id_ = *room;
                decision_log_.record(rc::door::DoorDecisionKind::RoomSwitch, room_node_id_, {}, 0.0, 0.0, 0.0, 0.0, "first resolution");
                enter_room_memory(room_node_id_, true);
            }
        }
        return;
    }

    if (room_node_id_ == *current)
    {
        step_adoption();          // a rename of THIS room (same id) is followed here, never released
        step_crossing_proof();    // a crossing whose room has stood becomes proof (after the adoption: a withdrawal must be seen first)
        step_pending_restore();   // a recalled room's doors, once its polygon is loaded
        step_phantom_save();      // refuted places changed -> the private phantom file
        fitter_->seed_leaf_from_recalls();   // a recall_* child that appeared after the door was restored
        // The crossed door was HELD at the switch and has been deleted with its room since: carry it across now.
        if (carry_pending_room_ == room_node_id_ and not lost_doors_.empty())
        {
            carry_pending_room_ = 0;
            std::optional<EntryMirror> adopted_from;
            std::uint64_t adopt = 0;
            if (auto rec = recreate_lost_door(room_node_id_); rec.has_value())
            {
                adopt = rec->first;
                adopted_from = std::move(rec->second);
            }
            lost_doors_.clear();
            install_carried_door(room_node_id_, adopt, adopted_from);
        }
        return;                                        // already following it; the common case
    }

    if (room_node_id_ == 0)
    {
        room_node_id_ = *current;
        std::print("door_concept: [room] following `current` → room node {}\n", room_node_id_);
        decision_log_.record(rc::door::DoorDecisionKind::RoomSwitch, room_node_id_, {}, 0.0, 0.0, 0.0, 0.0, "follow current");
        enter_room_memory(room_node_id_, true);
        return;
    }

    // We are anchored to one room and told we are in another. LET GO.
    release_room(room_node_id_, *current);
}

// ═══ ENTRY MIRRORS — the door a proto-room was entered through ════════════════════════════════════

void SpecificWorker::step_entry_mirrors()
{
    (void)current_room_name();   // keep the room-name cache warm: the room may be evicted before release_room
    if (not G or not fitter_ or not scene_graph_ or not inner_eigen_ or not door_names_ready())
        return;

    // 1. Retire mirrors whose proto-room, source instance or own node is gone. A proto-room that was
    //    PROMOTED (edge removed) also ends its mirror: promotion is when the door becomes a real instance there.
    for (auto it = entry_mirrors_.begin(); it != entry_mirrors_.end();)
    {
        const auto& [room_id, mir] = *it;
        // ★ THE ROOM, NOT ITS `proto` EDGE (2026-10-11). `proto` is room_concept's "layout provisional" and may go
        //   before ltsm moves `current`; the mirror must survive until then, when release_room ADOPTS it as this
        //   room's door. Retiring it on promotion deleted the second face of ltsm's passage (live).
        const bool room_ok   = G->get_node(room_id).has_value();
        const bool source_ok = fitter_->instances().contains(mir.source_id) and G->get_node(mir.source_id).has_value();
        const bool mirror_ok = G->get_node(mir.node_id).has_value();
        // ★ A SOURCE THAT DIES WITH ITS ROOM DOES NOT END THE MIRROR (2026-10-12, eviction ON). ltsm moves `current`
        //   to the new room and then deletes the old one, door included; if that deletion reaches this cycle before
        //   the `current` move does, retiring here would delete the door release_room is about to adopt.
        const bool source_node_gone = not G->get_node(mir.source_id).has_value();
        if (room_ok and mirror_ok and (source_ok or source_node_gone))
        {
            ++it;
            continue;
        }
        if (mirror_ok)
            G->delete_node(mir.node_id);
        std::print("door_concept: [proto] entry mirror {} retired (proto-room {} {}, source {} {}, node {})\n",
                   mir.node_id, room_id, room_ok ? "ok" : "gone/promoted",
                   mir.source_id, source_ok ? "ok" : "gone", mirror_ok ? "deleted" : "already gone");
        it = entry_mirrors_.erase(it);
    }

    // 2. Birth: one mirror per proto-room, of the face room_concept says it was entered through (link 2), with link 3.
    for (const auto& room : G->get_nodes_by_type("room"))
    {
        if (entry_mirrors_.contains(room.id()))
            continue;
        // EVERY room entered by a crossing fact gets the mirror, new or remembered (spec Rev 3: the face exists on link 2). A
        // remembered room's restore then skips its remembered face of this hole by place (plan_restore PlaceLive: within
        // ReacquireRadius + the width), so the hole keeps ONE face — made before `current` moves, so ltsm's archive (which
        // waits for link 3) and this agent's follow never wait on each other.
        // The room this agent is IN needs no mirror: its doors are its own instances (release_room adopted the
        // entry mirror). Without this the adopted door — whose aperture holds the proto origin by construction —
        // would be mirrored into its own room. A proto stays proto until room_concept promotes its LAYOUT.
        if (room.id() == room_node_id_)
            continue;

        // ★ THE CROSSED FACE IS NAMED, NOT SEARCHED FOR (spec 2026-10-29 Rev 3, link 2 of the `exit` chain): room_concept
        //   wrote `exit` OLD_FACE -> this room when it entered it through OLD_FACE. Until then there is no mirror. (The search
        //   it replaces — the door whose aperture contains the proto origin — was a guess about the same fact.)
        const auto old_face = rc::exit_fact::entered_through(*G, room.id());
        if (not old_face.has_value() or not fitter_->instances().contains(*old_face))
            continue;
        const auto best = G->get_node(*old_face);
        if (not best.has_value())
            continue;
        // proto <- door, through the robot (both rooms hang from it): the old face carried into the new room's frame by the
        // pose chain room_concept kept continuous through the doorway (Lucas Bonilla's TFM: the exit door's pose carried by
        // odometry). ts==0 on the main-thread instance.
        const auto T_opt = inner_eigen_->get_transformation_matrix(room.name(), best->name(), 0);
        if (not T_opt.has_value() or not T_opt->matrix().allFinite())
            continue;   // the new room's RT is not written yet: next cycle
        const Mat::RTMat best_T = T_opt.value();
        const Eigen::Matrix3d R = best_T.rotation();
        // R = Rx(a)Ry(b)Rz(c) — cortex's rt_rotation_euler_xyz. Closed form, NOT Eigen::eulerAngles (see
        // room_concept/src/mount_calibrator.cpp for the decomposition it silently picks otherwise).
        const Eigen::Vector3f euler(static_cast<float>(std::atan2(-R(1, 2), R(2, 2))),
                                    static_cast<float>(std::asin(std::clamp(R(0, 2), -1.0, 1.0))),
                                    static_cast<float>(std::atan2(-R(0, 1), R(0, 0))));
        const Eigen::Vector3f t = best_T.translation().cast<float>();
        // ★DN1: THE FACE ASKS FOR THE NAME MEMORY HOLDS FOR IT. ltsm's passage pairs the crossed face with this room's face of the
        //   same hole (a name from an earlier visit or tour); a face memory has never seen takes a fresh name. A remembered name a live
        //   node still wears (the source itself, when memory named both faces alike) is taken once that node is gone.
        const auto from_room = [&]() -> std::string
        {
            if (const auto r = rc::exit_fact::room_of(*G, best->id()); r != 0)
                if (const auto rn = G->get_node(r); rn.has_value()) return rn->name();
            return current_room_name();
        }();
        const auto topo = read_topology();
        const auto plan = rc::door::facename::mirror_name_plan(topo.has_value() ? &*topo : nullptr, room.name(), from_room,
                                                               best->name(), live_door_names());
        const auto counter_before = next_door_index_;
        const auto id = scene_graph_->create_entry_mirror(room, best.value(), t, euler, next_door_index_, plan.preferred);
        persist_door_counter(counter_before);
        if (id != 0)
            note_face_name(id, plan, room.name());
        if (id != 0)
        {
            EntryMirror em{id, best->id()};
            em.name = best->name();   // the source's name (information only: the mirror keeps its own)
            const auto room_now = G->get_node(room_node_id_);
            const auto src_it = fitter_->instances().find(best->id());
            if (room_now.has_value() and src_it != fitter_->instances().end() and src_it->second.ai2_initialized)
                if (const auto Ts = inner_eigen_->get_transformation_matrix(room_now->name(), best->name(), 0); Ts.has_value())
                {
                    // room <- door, as a 2-D rigid map; its inverse takes the source's room-frame leaf into the door frame.
                    const Eigen::Matrix2f R = Ts->rotation().topLeftCorner<2, 2>().cast<float>();
                    const Eigen::Vector2f o = Ts->translation().head<2>().cast<float>();
                    const auto& si = src_it->second;
                    em.has_leaf    = true;
                    em.hinge_local = R.transpose() * (si.leaf_pose.hinge_xy - o);
                    em.open_local  = R.transpose() * (si.leaf.swing * si.aperture.across_u());
                    em.swing_into_source = si.leaf.swing >= 0.f ? 1.f : -1.f;
                    em.phi_est     = si.phi_est;
                    em.phi_sigma   = si.phi_sigma;
                    em.hinge_llr   = si.hinge_llr;
                    em.swing_llr   = si.swing_llr;
                    em.phi_curve   = si.phi_curve;
                    em.matched_frames = si.matched_frames;
                }
            if (src_it != fitter_->instances().end())
            {
                em.existence_L = src_it->second.belief.L_evidence();   // Task 8: the evidence the face carries (no prior)
                em.existence_physical = float(src_it->second.belief.Sp());
            }
            entry_mirrors_[room.id()] = std::move(em);
            // Link 3: `exit` NEW_FACE -> OLD_FACE — the mirror is the far side of the face crossed. ltsm pairs the passage
            // from it and archives the room left only once it exists.
            if (rc::exit_fact::write_twin(*G, id, best->id()))
                std::print("door_concept: [exit] link 3: {} is the twin of {} (entered '{}')\n", id, best->name(), room.name());
            else
                std::print("door_concept: [exit] could not write link 3 ({} -> {})\n", id, best->name());
            // The node-added path may have built a tracker instance at insert, BEFORE the twin edge made it a mirror
            // (rc::room::is_proto_mirror); the tracker then merged it into its source, one hole by place (pingpong6 leg 2:
            // 566 s of mirrors merged away). A mirror is not a belief: drop it. release_room adopts it as this room's door.
            if (fitter_->instances().contains(id))
                fitter_->forget_node(id);
        }
    }

    // 3. Refresh the interaction channel from the source — the one belief about this door.
    //    Re-read the mirror node every time: update_node writes the WHOLE copy, so a stale copy would erase
    //    whatever anybody else added since.
    // (Task D2: the source's existence L is refreshed here too, while the source lives — ltsm deletes it with its room.)
    for (auto& [room_id, mir] : entry_mirrors_)
        if (const auto si = fitter_->instances().find(mir.source_id); si != fitter_->instances().end())
            { mir.existence_L = si->second.belief.L_evidence(); mir.existence_physical = float(si->second.belief.Sp()); }
    for (const auto& [room_id, mir] : entry_mirrors_)
    {
        const auto src = G->get_node(mir.source_id);
        auto dst = G->get_node(mir.node_id);
        if (not src.has_value() or not dst.has_value())
            continue;
        bool changed = false;
        if (const auto v = G->get_attrib_by_name<door_open_prob_att>(src.value()); v.has_value()
            and G->get_attrib_by_name<door_open_prob_att>(dst.value()) != v)
        {
            G->add_or_modify_attrib_local<door_open_prob_att>(dst.value(), v.value());
            changed = true;
        }
        if (const auto v = G->get_attrib_by_name<door_phi_rad_att>(src.value()); v.has_value()
            and G->get_attrib_by_name<door_phi_rad_att>(dst.value()) != v)
        {
            G->add_or_modify_attrib_local<door_phi_rad_att>(dst.value(), v.value());
            changed = true;
        }
        if (changed)
            G->update_node(dst.value());
    }
}

// ═══ DN1 — A DOOR FACE KEEPS THE NAME MEMORY HOLDS FOR IT ══════════════════════════════════════════════════════════════
// The owner (12-09): names that change from tour to tour are confusing. ltsm's memory already archives each face by PLACE onto the
// face it knows ("door_26 is the hole memory already knows as r2_door_2"), so memory's names were stable while the live ones were
// not: every crossing's mirror took a fresh counter name. The mirror now asks for memory's name of its face (door_face_names.h); when
// a live node still wears that name (memory named both faces of a passage alike, or a namesake is still held in the room left), the
// face takes a fresh name now and is RENAMED in place once that node is gone (cortex keeps the id on a rename: every edge, ltsm's
// passage `match` included, follows the id). Names stay unique in the live graph at every step.

std::optional<rc::topo::Topology> SpecificWorker::read_topology() const
{
    if (not G) return std::nullopt;
    const auto t = G->get_node("ltsm_topology");
    if (not t.has_value()) return std::nullopt;
    const auto j = G->get_attrib_by_name<ltsm_topology_att>(t.value());
    if (not j.has_value()) return std::nullopt;
    auto dec = rc::topo::decode_topology(j.value());
    if (not dec.has_value()) return std::nullopt;
    return std::move(*dec);
}

std::vector<std::string> SpecificWorker::live_door_names() const
{
    std::vector<std::string> out;
    if (not G) return out;
    for (const auto& n : G->get_nodes_by_type("object"))
        if (n.name().starts_with("door_"))
            out.push_back(n.name());
    return out;
}

void SpecificWorker::note_face_name(std::uint64_t id, const rc::door::facename::NamePlan& plan, const std::string& room)
{
    if (not plan.rename_to.has_value() or not G) return;
    const auto n = G->get_node(id);
    if (not n.has_value() or n->name() == *plan.rename_to) return;
    pending_face_names_[id] = PendingFaceName{*plan.rename_to, room};
    std::print("door_concept: [names] '{}' in '{}' is the face memory names '{}', a name a live node still wears: it takes it when "
               "that node is gone\n", n->name(), room, *plan.rename_to);
}

void SpecificWorker::step_face_names()
{
    if (pending_face_names_.empty() or not G) return;
    const auto live = live_door_names();
    const auto claims = claim_names();
    const auto targets = claims.executing;
    for (auto it = pending_face_names_.begin(); it != pending_face_names_.end();)
    {
        const auto n = G->get_node(it->first);
        if (not n.has_value()) { it = pending_face_names_.erase(it); continue; }   // the face itself is gone: nothing to name
        if (n->name() == it->second.name) { it = pending_face_names_.erase(it); continue; }
        // The ownership contract decides when: the name is free (its holder was reaped with its archived room, or deleted), no claim
        // executes on this door (REAP_HOLD's rule: a consumer holds an affordance named after it), and no passage anchor names it.
        const bool held = std::ranges::contains(live, it->second.name);
        // a claim without an `executing` edge (the controller's pragmatic claims) is a claim too: the instance's own affordances say so
        std::array<bool, 5> own{};
        if (fitter_)
            if (const auto f = fitter_->instances().find(it->first); f != fitter_->instances().end())
            {
                const auto& i = f->second;
                own = {i.affordance.state() == rc::ObjectAffordance::State::executing, i.aff_approach.claimed(), i.aff_open.claimed(), i.aff_cross.claimed(), i.aff_close.claimed()};
            }
        const bool claimed = rc::door::door_is_claimed(n->name(), targets, own) or rc::door::door_is_claimed(n->name(), claims.view());
        const bool anchored = passage_anchor_.has_value() and (passage_anchor_->door_id == it->first or passage_anchor_->door_name == n->name());
        if (held or claimed or anchored) { ++it; continue; }
        const std::string old = n->name();
        if (rename_door(it->first, it->second.name))
            std::print("door_concept: [names] '{}' in '{}' RENAMED '{}' — memory's name for this face, free now\n", old, it->second.room,
                       it->second.name);
        else
            std::print("door_concept: [names] could not rename '{}' to '{}' (cortex refused the update)\n", old, it->second.name);
        it = pending_face_names_.erase(it);
    }
}

bool SpecificWorker::rename_door(std::uint64_t id, const std::string& name)
{
    auto n = G->get_node(id);
    if (not n.has_value()) return false;
    const std::string old = n->name();
    n->name(name);
    if (not G->update_node(n.value())) return false;
    // Everything this agent keeps by NAME follows the node. The affordances are named after the door (aff_<door>_<kind>): they are
    // withdrawn (no claim executes on them, checked by the caller) and re-offered under the new name by the next cycle.
    if (fitter_)
        if (auto f = fitter_->instances().find(id); f != fitter_->instances().end())
        {
            auto& inst = f->second;
            inst.affordance.remove();
            inst.aff_approach.remove();
            inst.aff_open.remove();
            inst.aff_cross.remove();
            inst.aff_close.remove();
            inst.pragmatic_inited = false;
            inst.node_name = name;
            inst.affordance.init(G, id, name, "door");
        }
    if (auto m = door_memo_.find(id); m != door_memo_.end()) m->second.name = name;
    for (auto& r : identities_)
        if (r.name == old and std::ranges::none_of(identities_, [&](const DoorIdentity& o) { return o.room == r.room and o.name == name; }))
            if (const auto rn = rc::exit_fact::room_of(*G, id); rn != 0)
                if (const auto room = G->get_node(rn); room.has_value() and room->name() == r.room)
                    r.name = name;
    return true;
}

// ─── LINK 5: THE OWNER DELETES ITS DOORS UNDER AN ARCHIVED ROOM ────────────────────────────────────────────────────────
// ltsm copies the room left into memory and writes `exit` OLD_ROOM -> NEW_ROOM (link 4, exit_fact.h); it deletes nothing
// of ours (user 2026-10-31: it used to delete the whole subtree — 133 foreign nodes per pingpong8, the door being crossed
// among them). Every door node under that room is this agent's (HELD by release_room, or a mirror it made): deleted here,
// and del_node_slot does the held-door bookkeeping (lost_doors_ ⇒ the late carry) exactly as when ltsm deleted it. Links
// 1 and 2 die with OLD_FACE. room_concept deletes the room itself once nothing of ours hangs from it.
void SpecificWorker::reap_archived_rooms()
{
    const auto archived = rc::exit_fact::archived_rooms(*G);
    if (archived.empty()) return;
    std::vector<std::uint64_t> gone;
    for (const auto& n : G->get_nodes_by_type("object"))
        if (rc::exit_fact::is_door(*G, n.id()) and not rc::interaction::is_anchor(*G, n))
            if (const auto r = rc::exit_fact::room_of(*G, n.id()); r != 0 and std::ranges::contains(archived, r))
                gone.push_back(n.id());
    const auto claims = claim_names();
    for (const auto id : gone)
    {
        // REAP_HOLD (RoomTransitionExit.tla): a door a claim is executing on is reaped only after the claim ends. This runs
        // every cycle, so a skipped door is simply tried again. THE ONE CLAIM RULE: an edgeless claim counts (claim_hold.h).
        if (const auto dn = G->get_node(id); dn.has_value() and rc::door::door_is_claimed(dn->name(), claims.view()))
        {
            hold_for_claim(id, /*delete_door=*/false, "its room was archived");
            continue;
        }
        if (G->delete_node(id))
            std::print("door_concept: [room] door {} deleted — its room was archived by ltsm (link 4)\n", id);
    }
}

void SpecificWorker::release_room(std::uint64_t old_room, std::uint64_t new_room)
{
    if (carried_crossing_ and carried_crossing_->room_id == old_room)
        confirm_carried_crossing();                // the robot left the room this crossing led into: by a crossing of its own, a withdrawal is a rename, not a release
    // `current` may move in the same cycle room_concept wrote link 2: make the entry face now, while room_node_id_ still
    // names the room left (step_entry_mirrors skips the followed room), so it is adopted below rather than guessed.
    step_entry_mirrors();
    decision_log_.record(rc::door::DoorDecisionKind::RoomSwitch, new_room, {}, double(old_room),
                       fitter_ ? double(fitter_->instances().size()) : 0.0);
    std::print("door_concept: [room] LET GO — `current` moved {} → {}. Releasing {} door(s) that belong "
               "to the room we have left; the new room's doors will be re-earned from scratch.\n",
               old_room, new_room, fitter_ ? fitter_->instances().size() : 0u);

    // Our own nodes, through our own teardown path — which drops the epistemic affordance AND the three
    // pragmatic ones, then the door node (whose RT edge goes with it). Collected first: retire_instance
    // erases from the map we would otherwise be iterating.
    // ★ THE ROOM LEFT BEHIND MAY STILL BE LIVE (2026-10-11, door crossing with ltsm eviction OFF): ltsm moves `current`
    //   and keeps the old room in the working memory. Its doors are then still true and still somebody's evidence —
    //   the crossed one is the counterpart in ltsm's passage node — so they are HELD: this agent stops fitting them
    //   (drops the instance and its four affordances) but leaves the door node and its RT under the old room's wall.
    //   They go with this agent's owned nodes on exit, or with the room if ltsm ever evicts it.
    // ★ A ROOM SWITCH DURING THE CROSS IS THE CROSS'S TERMINAL TRANSITION (fix round 1, controller ruling). The robot
    //   has gone through: ltsm moves `current` before door_concept could complete the cross, and the door released
    //   below takes its cross affordance with it. Removed HERE, first, so the affordance's link goes before its node.
    //   During approach/open the anchor is instead relinked at the end of this function.
    // ★ Task 12 Fix E (user, 10-18: "keep going inside so it can localise in the room"): the room switch is NOT the end
    //   of the cross any more. The robot is ~0.3 m past the plane when room_concept moves `current`; the controller keeps
    //   servoing the anchor until it is THROUGH (s ≥ AnchorCrossStandoffM along the normal). The anchor hangs from the
    //   robot, so the switch does not move it: it is KEPT, relinked below to the door re-identified in the new room, and
    //   published as for a claimed cross (crossing_through). It is removed by REMOVE (b) once the consumer executes
    //   something else (close-behind, the next affordance), or on exit.
    if (passage_anchor_.has_value() and passage_anchor_->cross_was_claimed)
    {
        passage_anchor_->crossing_through = true;
        std::print("door_concept: [anchor] {}@robot KEPT through the room switch — the cross goes on until the robot is through\n",
                   passage_anchor_->door_name);
    }
    const bool old_room_lives = G->get_node(old_room).has_value();
    // ★ AND THE CROSSED DOOR IS ALREADY KNOWN IN THE NEW ROOM: its entry mirror (step_entry_mirrors) sits under the
    //   new room at the exact transform of the source door. It becomes this room's door instance, so a detection of
    //   that door from inside the new room associates with it instead of being born as a duplicate (live: door_26).
    std::uint64_t adopt_mirror = 0;
    // ★ …AND IT KEEPS WHAT WE KNEW ABOUT ITS LEAF (2026-10-12). The robot just went through it, so the door is
    //   open, and from the new room an open door is the one thing door_concept cannot re-detect: the leaf is beside
    //   the doorway, there is no shut panel to fit. Live try16: the mirror sat at door_open_prob = unmeasured for the
    //   whole stay in room 2. try17: fitted from scratch, its leaf swung the config's way — INTO room 2 — when the
    //   real one opens OUT of it, so the LiDAR settled phi at 46° and P(passable) at 0. What carries over is captured
    //   when the mirror is made (EntryMirror), because ltsm deletes the source with its room before we get here.
    std::optional<EntryMirror> adopted_from;
    if (const auto it = entry_mirrors_.find(new_room); it != entry_mirrors_.end())
    {
        adopt_mirror = it->second.node_id;
        adopted_from = it->second;
        entry_mirrors_.erase(it);
    }
    // ★ NO MIRROR ⇒ RECREATE THE DOOR WE CAME THROUGH (2026-10-12). A remembered room is re-entered already promoted,
    //   so no proto ever existed for step_entry_mirrors to put a mirror under, and the crossed door was deleted with
    //   the room left behind before we got here (ltsm evicts first). Live try24: re-entered room_1 had NO door, and
    //   "cross door" had nothing to go through. The door the robot just crossed is the lost one nearest to it.
    if (adopt_mirror == 0)
        if (auto rec = recreate_lost_door(new_room); rec.has_value())
        {
            adopt_mirror = rec->first;
            adopted_from = std::move(rec->second);
        }
    lost_doors_.clear();
    // ★ …OR THE CROSSED DOOR IS STILL LIVE IN THE ROOM LEFT BEHIND (try106 leg 3). ltsm moves `current` and evicts the
    //   old room in two steps, and which one reaches us first is a race: when the move wins, the crossed door is not
    //   lost yet, so there is nothing to recreate here. It is HELD below, and when ltsm deletes it the carry happens
    //   then (step_room_following). Without this, room_1 was re-entered with no door_1 and "cross door_1" failed.
    carry_pending_room_ = (adopt_mirror == 0 and old_room_lives) ? new_room : 0;
    decision_log_.record(rc::door::DoorDecisionKind::CarryPending, new_room, {}, double(carry_pending_room_ != 0),
                       old_room_lives ? 1.0 : 0.0, double(adopt_mirror));
    // ★ OUR OWN MIRROR OF IT, NOW. Both rooms are live at this instant, so each held door's pose in the new room is a
    //   direct chain; after the switch the door is no longer fitted and its memo is never refreshed again.
    if (carry_pending_room_ != 0 and inner_eigen_ and fitter_)
        if (const auto room_n = G->get_node(new_room); room_n.has_value())
            for (const auto& [id, inst] : fitter_->instances())
                if (const auto m = door_memo_.find(id); m != door_memo_.end())
                    if (const auto Tx = inner_eigen_->get_transformation_matrix(room_n->name(), m->second.name, 0);
                        Tx.has_value() and Tx->matrix().allFinite())
                        m->second.T_in_room[new_room] = Eigen::Affine3d(Tx->matrix());
    // (Door names are opaque to every consumer, 2026-10-29. DN1, 12-09: the mirror is BORN with memory's name of its face when that
    //  name is free; a held one is taken by step_face_names once its holder is gone — never here, mid-crossing.)
    remember_live_identities();   // the room we are leaving, under ITS name: room_node_id_ has not moved yet
    const std::string left_room_name = current_room_name();   // cached: the left room may already be deleted
    entered_from_name_ = left_room_name;       // the carried door's source room, if a door is carried below
    if (fitter_)
    {
        std::vector<std::uint64_t> leaving;
        leaving.reserve(fitter_->instances().size());
        for (const auto& [id, inst] : fitter_->instances())
        {
            // The door carried across (recreated just above) is the NEW room's door, not one of the room left: its
            // node-added slot already gave it an instance, and retiring it here deleted the node we had just made
            // (live try27: recreated, then gone; a phantom born mid-room took its name).
            if (id == adopt_mirror) continue;
            leaving.push_back(id);
            // ★A door being released is NOT a door that stopped existing. Log it as a release so the
            // phantom/death record is not polluted with removals that carry no evidence about the world:
            // the existence belief that justified this door is still perfectly valid, we are simply no
            // longer the agent looking at that room.
            log_tracker_event("RELEASE", id, inst.model.state().cx, inst.model.state().cy,
                              std::format("room {} -> {}", old_room, new_room), inst.node_name);
        }
        for (const auto id : leaving)
        {
            if (not old_room_lives) { retire_instance(id); continue; }   // (a claimed door is held there: hold_for_claim)
            // ★ THE CROSSED DOOR IS STILL CLAIMED (trace S1): the consumer's `executing` edge targets its cross affordance
            //   until the crossing is over, which is after this switch. It is HELD like the others, but its cross affordance
            //   stays in the graph until the claim ends (step_claim_holds).
            if (hold_for_claim(id, /*delete_door=*/false, "release room")) continue;
            if (auto it = fitter_->instances().find(id); it != fitter_->instances().end())
            {
                log_instance_teardown(it->second, "release room");
                it->second.affordance.remove();
                it->second.aff_approach.remove();
                it->second.aff_open.remove();
                it->second.aff_cross.remove();
                it->second.aff_close.remove();
            }
            fitter_->forget_node(id);
            held_doors_.insert(id);
        }
        if (old_room_lives)
            std::print("door_concept: [room] the room left behind is still live — {} door node(s) HELD there, not "
                       "deleted\n", leaving.size());
    }

    // The identity table is room-keyed since 2026-10-13: the released room's doors were written under ITS name above
    // (before room_node_id_ moves), and the new room's rows are matched only against the new room.

    room_node_id_ = new_room;
    // ★DROP THE OLD POLYGON BEFORE PICKING UP THE NEW ONE. The containment prior is the path that can
    // remove a door without any sensor evidence, so a single cycle evaluated against the walls of the
    // room we have just left is a cycle in which every door in the new room is "outside the room".
    // Emptying it first makes has_room_polygon() false, which disables the prior rather than running it
    // on the wrong walls — the fail-safe direction.
    fitter_->set_room_geometry(Eigen::Vector2f::Zero(), {});
    refresh_room_geometry();         // and pick the new one up in the same cycle
    install_carried_door(new_room, adopt_mirror, adopted_from);
    // AFTER the carry: the crossed door is live by now (or still HELD under its name for the late carry), so the
    // restore below cannot duplicate it.
    enter_room_memory(new_room, false, left_room_name);
    step_pending_restore();          // now, if the recalled outline is already loaded; else on a later cycle
}

// ─── RESTORE ON RE-ENTRY ──────────────────────────────────────────────────────────────────────────────────────────

bool SpecificWorker::recall_node_live(const std::string& room_name) const
{
    const auto n = G->get_node("recall_" + room_name);
    return n.has_value() and G->get_attrib_by_name<object_subtype_att>(n.value()).value_or(std::string{}) == "room_recall";
}

void SpecificWorker::latch_recall_names()
{
    // ltsm_agent's room_recall.h: `recall_<room>` metaconcept, object_subtype "room_recall", RT child of a live door.
    for (const auto& n : G->get_nodes_by_type("metaconcept"))
        if (n.name().starts_with("recall_")
            and G->get_attrib_by_name<object_subtype_att>(n).value_or(std::string{}) == "room_recall")
            if (const auto room = n.name().substr(7); not room.empty())
            {
                const bool late = G->get_attrib_by_name<recall_late_att>(n).value_or(false);
                if (late)
                    recall_late_names_.insert(room);
                // WARM START: hung from the robot, not late — ltsm's start-up recall of the room the robot starts in
                if (const auto par = G->get_attrib_by_name<parent_att>(n); par.has_value())
                    if (const auto pn = G->get_node(par.value()); pn.has_value()
                        and rc::room_transition::is_startup_recall(rc::room_transition::kRecallSubtype, pn->type(), late)
                        and recall_startup_names_.insert(room).second)
                        std::print("door_concept: [restore] ltsm's START-UP recall announces '{}' — the room the robot starts in "
                                   "is a remembered one; its doors will be restored\n", room);
                if (not recall_names_seen_.insert(room).second) continue;
                std::print("door_concept: [restore] ltsm announces remembered '{}' behind a door — its doors will be "
                           "restored if the robot enters it\n", room);
            }
}

void SpecificWorker::step_adoption()
{
    const auto room = G->get_node(room_node_id_);
    if (not room.has_value())
        return;
    const std::string name = room->name();
    // The robot's newest block in this room's frame, read EVERY cycle: the blocks read under P's name are what T(K<-P)
    // is paired from when the adoption lands (rc::door::AdoptionFramePairing).
    const auto fix = robot_fix_in_room(room_node_id_);
    adoption_pairing_.observe(room_node_id_, name, fix);
    room_names_.observe(room_node_id_, name);
    if (name != followed_name_.second and followed_name_.first == room_node_id_)
        std::print("door_concept: [restore] room node {} renamed '{}' -> '{}' (same room, nothing released)\n",
                   room_node_id_, followed_name_.second, name);
    followed_name_ = {room_node_id_, name};
    step_adoption_crosscheck(name, fix);
    if (adoption_handled_.contains({room_node_id_, name}))
        return;                                  // already acted on: stop scanning the graph
    std::vector<rc::door::ProposalView> props;
    for (const auto& n : G->get_nodes_by_type("metaconcept"))
        if (n.name().starts_with("proposal_")
            and G->get_attrib_by_name<object_subtype_att>(n).value_or(std::string{}) == "room_proposal")
            props.push_back({n.name(), G->get_attrib_by_name<parent_att>(n).value_or(0),
                             G->get_attrib_by_name<state_att>(n).value_or(std::string{})});
    const auto others = room_names_.others(room_node_id_, name);
    const auto plan = rc::door::plan_adoption(props, room_node_id_, name, others, false);
    if (not plan.restore)
        return;
    // ★The frame change is the ACCEPTED T(P<-K) on the proposal NODE (Task 20): room_concept writes its fit's transform in
    //  the same update_node as "accepted", so it arrives with the verdict and reading it needs no wait. The robot-paired T(K<-P) (Task 19) is only a
    //  logged cross-check, taken when K's first robot block arrives (step_adoption_crosscheck).
    std::optional<rc::door::Rigid2> K_from_P;
    if (plan.reseat)
    {
        K_from_P = rc::door::accepted_K_from_P("accepted", proposal_P_from_K(room_node_id_, props));
        if (K_from_P.has_value())
        {
            std::print("door_concept: [restore] accepted T(K<-P) = ({:.2f},{:.2f},{:.3f}) from the proposal node (room_concept's fit)\n",
                       K_from_P->tx, K_from_P->ty, K_from_P->yaw);
            if (adoption_pairing_.has_previous())
                adoption_crosscheck_ = AdoptionCrossCheck{room_node_id_, name, *K_from_P};
            else
                std::print("door_concept: [restore] no robot pose was read under the provisional name: no robot cross-check\n");
        }
        else
            std::print("door_concept: [restore] the accepted proposal carries no T(P<-K) on its node (malformed): doors keep their frame\n");
    }
    if (not adoption_crosscheck_.has_value())
        adoption_pairing_.rebase(name);
    adoption_handled_.insert({room_node_id_, name});
    recall_names_seen_.insert(name);          // the accepted proposal IS the announcement
    recall_late_names_.insert(name);          // and the provisional name is dead: drop its rows
    std::print("door_concept: [restore] ltsm proposal ACCEPTED for room node {} — '{}' is the remembered '{}'; restoring its "
               "doors and merging the live ones by place\n", room_node_id_, others.empty() ? name : others.front(), name);
    if (K_from_P.has_value())
        reseat_doors_after_adoption(room_node_id_, *K_from_P);   // BEFORE the restore: the merge by place reads re-seated positions
    if (carried_crossing_ and carried_crossing_->room_id == room_node_id_ and rc::door::crossing_withdrawn(name, carried_crossing_->source_room))
        withdraw_carried_crossing();                              // BEFORE the restore: the crossed door must not come back from its row
    for (const auto& old : others)               // the provisional names are dead: their rows are deleted, not stripped
    {
        for (const auto& nm : rc::door::drop_room(identities_, old))
            decision_log_.record(rc::door::DoorDecisionKind::IdentityDrop, 0, nm, 0, 0, 0, 0, old);
        save_identities();
    }
    enter_room_memory(room_node_id_, false, {});
}

// A crossing whose proof is open stands once its room does: the entered room is established (not proto) and is not being adopted back as the room left
// (the rename comes before the proto edge goes and before "accepted": without the name test a withdrawal in flight would latch the proof a cycle early).
void SpecificWorker::step_crossing_proof()
{
    if (not carried_crossing_ or carried_crossing_->room_id != room_node_id_) return;
    if (rc::room::is_proto(*G, room_node_id_)) return;
    const auto room = G->get_node(room_node_id_);
    if (not room.has_value() or rc::door::crossing_withdrawn(room->name(), carried_crossing_->source_room)) return;
    confirm_carried_crossing();
}

void SpecificWorker::confirm_carried_crossing()
{
    const auto c = *std::exchange(carried_crossing_, std::nullopt);
    if (const auto it = fitter_->instances().find(c.door_id); it != fitter_->instances().end())
        it->second.belief.confirm_crossing();
    // the proof also belongs to the face of the room left (the row of the door the robot actually came through)
    const auto row = std::ranges::find_if(identities_, [&](const DoorIdentity& i) { return i.room == c.source_room and i.name == c.source_name; });
    if (row != identities_.end()) { row->crossed = true; save_identities(); }
    if (core_)
        if (auto* p = core_->places().find(c.source_room, c.source_name); p != nullptr)
        {
            p->crossed = true;
            // A crossing refutes the refutation: every "no door here" of this hole (its own row's, an older removal at the same place)
            // is lifted, so neither the restore nor the private phantom file carries it on (dm10: door_4 removed, re-born, crossed).
            // ONE-MODEL (S10): the removals the crossed door's responsibility covers (the same place under both variances), not a radius.
            const int lifted = cfg_.exist_one_model
                ? core_->places().lift_refutations_covered(c.source_room, p->xy, p->cov)
                : core_->places().lift_refutations(c.source_room, p->xy, rc::door::restore_same_hole_m(identity_radius_m(), p->width));
            if (lifted > 0)
                std::print("door_concept: [crossing] {} ('{}') crossed: {} earlier removal(s) of this place lifted\n", c.source_name, c.source_room, lifted);
        }
    std::print("door_concept: [crossing] the crossing of {} ('{}') stood: the proof is final\n", c.source_name, c.source_room);
}

void SpecificWorker::withdraw_carried_crossing()
{
    const auto c = *std::exchange(carried_crossing_, std::nullopt);
    const auto now = static_cast<std::int64_t>(rc::provenance::now_ms());
    std::print("door_concept: [crossing] WITHDRAWN: the crossing of {} ('{}') did not happen: the door is refuted and removed\n", c.source_name, c.source_room);
    if (const auto it = fitter_->instances().find(c.door_id); it != fitter_->instances().end())
    {
        it->second.belief.refute_crossing();
        const auto& b = it->second.belief;
        // the place the robot came through, in the room it never left: "no door here", and a look-alike cannot rebuild it (a candidate here starts from this row)
        if (const auto row = std::ranges::find_if(identities_, [&](const DoorIdentity& i) { return i.room == c.source_room and i.name == c.source_name; });
            row != identities_.end())
        {
            row->exist_logodds = b.L_evidence();
            row->exist_physical = float(b.Sp());
            row->crossed.reset();
            row->removed_ms = now;
            save_identities();
        }
        if (core_)
        {
            const auto& ms = it->second.model.state();
            rc::door::core::PlaceRow pr;
            pr.room = c.source_room; pr.name = c.source_name;
            pr.xy = Eigen::Vector2f(ms.ap_cx, ms.ap_cy);
            pr.cov = Eigen::Matrix2f::Identity() * cfg_.tracker_detection_noise_m * cfg_.tracker_detection_noise_m;
            pr.yaw = ms.ap_yaw; pr.width = ms.w; pr.height = ms.h; pr.depth = ms.thickness;
            pr.L_evidence = b.L_evidence();
            pr.physical = float(b.Sp());
            pr.crossed = false;
            pr.last_seen_wall_ms = now;
            pr.removed_wall_ms = now;
            core_->places().upsert(std::move(pr));
        }
    }
    decision_log_.record(rc::door::DoorDecisionKind::IdentityForget, 0, c.source_name, 0, 0, 0, 2.0, c.source_room);   // c=2: a withdrawn crossing
    retire_instance(c.door_id);                                  // the affordances, then the door node
}

// The robot-paired T(K<-P) (Task 19) as a CROSS-CHECK of the accepted one (Task 20): once K's first robot block is read,
// both are logged with their disagreement; nothing is moved. Dropped if the room changes before that block arrives.
void SpecificWorker::step_adoption_crosscheck(const std::string& name, const std::optional<rc::door::RobotFix>& fix)
{
    if (not adoption_crosscheck_.has_value()) return;
    const auto& cc = *adoption_crosscheck_;
    if (cc.room != room_node_id_ or cc.name != name)
    {
        adoption_crosscheck_.reset();
        adoption_pairing_.rebase(name);
        return;
    }
    const auto robot = adoption_pairing_.K_from_P(fix);
    if (not robot.has_value()) return;   // K's first robot block not read yet: the doors are already re-seated, nothing waits
    const auto d = rc::door::frame_discrepancy(cc.accepted, *robot);
    std::print("door_concept: [restore] cross-check: accepted T(K<-P) = ({:.2f},{:.2f},{:.3f}) USED; from the robot = "
               "({:.2f},{:.2f},{:.3f}) — {:.2f} m / {:.1f} deg apart at P's origin\n",
               cc.accepted.tx, cc.accepted.ty, cc.accepted.yaw, robot->tx, robot->ty, robot->yaw, d.d_xy, d.d_yaw_deg);
    adoption_crosscheck_.reset();
    adoption_pairing_.rebase(name);
}

// On "accepted", room_concept states the ACCEPTED T(P<-K) on the proposal NODE (rt_translation / rt_rotation_euler_xyz) in
// the SAME update_node as the state (Task 20): one DDS sample, so it arrives with the verdict. The RT edge P -> proposal is
// another DDS topic (unordered, droppable) and is NEVER read for this: an accepted proposal without the node's T is
// malformed and nothing is re-seated.
std::optional<rc::door::Rigid2> SpecificWorker::proposal_P_from_K(std::uint64_t room_id, const std::vector<rc::door::ProposalView>& props) const
{
    std::optional<rc::door::Rigid2> P_from_K;
    for (const auto& pv : props)
    {
        if (pv.parent != room_id or pv.state != "accepted") continue;
        const auto pn = G->get_node(pv.name);
        if (not pn.has_value()) continue;
        const auto tr  = G->get_attrib_by_name<rt_translation_att>(pn.value());
        const auto rot = G->get_attrib_by_name<rt_rotation_euler_xyz_att>(pn.value());
        if (const auto T = rc::door::node_P_from_K(tr.has_value() ? &tr->get() : nullptr, rot.has_value() ? &rot->get() : nullptr);
            T.has_value())
            P_from_K = T;
        else
            std::print("door_concept: [restore] MALFORMED accepted proposal '{}': no accepted T(P<-K) on the node "
                       "(rt_translation/rt_rotation_euler_xyz) — nothing re-seated, the edge is never a fallback\n", pv.name);
    }
    return P_from_K;
}

// The robot's newest RT block between it and the room, as the robot's pose in the room's frame. This fleet's room_concept
// anchors the edge robot -> room (the room in the robot frame: inverted here); room -> robot is read as it is. The newest
// block is found by scanning the stamps (the ring is overwritten in place, rc::rt::newest_twist). No stamps ⇒ nullopt.
std::optional<rc::door::RobotFix> SpecificWorker::robot_fix_in_room(std::uint64_t room_id) const
{
    if (not G or not rt_api_) return std::nullopt;
    const std::string robot = robot_node_name();
    const auto robot_n = robot.empty() ? std::nullopt : G->get_node(robot);
    if (not robot_n.has_value()) return std::nullopt;
    const auto read = [&](std::uint64_t from, std::uint64_t to, bool invert) -> std::optional<rc::door::RobotFix>
    {
        const auto e = G->get_edge(from, to, "RT");
        if (not e.has_value()) return std::nullopt;
        const auto stamps = G->get_attrib_by_name<rt_timestamps_att>(e.value());
        if (not stamps.has_value()) return std::nullopt;
        std::uint64_t newest = 0;
        for (const auto st : stamps->get()) newest = std::max(newest, st);
        if (newest == 0) return std::nullopt;
        const auto T = rt_api_->get_edge_RT_as_rtmat(e.value(), newest);
        if (not T.has_value() or not T->matrix().allFinite()) return std::nullopt;
        const rc::door::Rigid2 p{static_cast<float>(T->translation().x()), static_cast<float>(T->translation().y()),
                                 static_cast<float>(std::atan2(T->linear()(1, 0), T->linear()(0, 0)))};
        return rc::door::RobotFix{invert ? rc::door::rigid_inverse(p) : p, newest};
    };
    if (auto f = read(room_id, robot_n->id(), false); f.has_value()) return f;
    return read(robot_n->id(), room_id, true);
}

// room_concept re-expressed ITS OWN children and switched the published frame to K; the doors hung from the room (or from a
// wall that moved with it) still hold P-frame numbers under K's name. Move each such door's belief by T(K<-P) and re-publish.
// Called once per adoption (adoption_handled_), on beliefs this agent holds in P's frame: nothing here reads a door's
// graph edge, so an edge already expressed in K by someone else is never moved a second time.
void SpecificWorker::reseat_doors_after_adoption(std::uint64_t room_id, const rc::door::Rigid2& K_from_P)
{
    if (not fitter_ or not scene_graph_)
        return;
    int n = 0;
    for (auto& [id, inst] : fitter_->instances())
    {
        const auto dn = G->get_node(id);
        if (not dn.has_value()) continue;
        const auto parent_of = [&](std::uint64_t x) -> std::uint64_t
        {
            const auto xn = G->get_node(x);
            return xn.has_value() ? G->get_attrib_by_name<parent_att>(xn.value()).value_or(0) : 0;
        };
        if (not rc::door::descends_from(id, room_id, parent_of)) continue;   // door -> wall -> floor -> room, or door -> room
        auto s = inst.model.state();
        const auto leaf = rc::door::rigid_apply(K_from_P, rc::door::PublishedPose{s.cx, s.cy, s.yaw});
        const auto ap   = rc::door::rigid_apply(K_from_P, rc::door::PublishedPose{s.ap_cx, s.ap_cy, s.ap_yaw});
        s.cx = leaf.cx; s.cy = leaf.cy; s.yaw = leaf.yaw;
        s.ap_cx = ap.cx; s.ap_cy = ap.cy; s.ap_yaw = ap.yaw;
        inst.model.set_state(s);
        const auto& bp = inst.ai2_belief.params();
        for (auto& q : inst.proto_evidence_pts) q = rc::door::rigid_apply(K_from_P, q);   // kept for re-association at promotion
        if (inst.proto_evidence_cam.has_value()) inst.proto_evidence_cam = rc::door::rigid_apply(K_from_P, *inst.proto_evidence_cam);
        inst.ai2_belief.set_wall(rc::door::rigid_apply(K_from_P, bp.wall_O),
                                 Eigen::Rotation2Df(K_from_P.yaw) * bp.wall_u, bp.wall_len);
        // The belief's covariance is over [s, w, h, d] (along/across the wall): wall-relative, so a rigid frame change does not
        // rotate it. looks_ is re-derived each cycle from the identity table and the live instances; lost_doors_ belong to the
        // room left behind. Only the last-written cache is room-frame.
        const auto lw = rc::door::rigid_apply(K_from_P, rc::door::PublishedPose{inst.last_written_cx, inst.last_written_cy, inst.last_written_yaw});
        if (std::isfinite(inst.last_written_cx) and std::isfinite(inst.last_written_cy) and std::isfinite(inst.last_written_yaw))
        { inst.last_written_cx = lw.cx; inst.last_written_cy = lw.cy; inst.last_written_yaw = lw.yaw; }
        scene_graph_->write_rt_pose(room_id, inst);
        ++n;
    }
    std::print("door_concept: [restore] adoption re-seated {} door(s) hung from the room into K's frame\n", n);
}

void SpecificWorker::enter_room_memory(std::uint64_t room_id, bool first_resolution, const std::string& left_room)
{
    const auto room = G->get_node(room_id);
    const auto plan = room.has_value()
        ? rc::door::plan_room_entry(first_resolution, recall_names_seen_.contains(room->name()),
                                    recall_late_names_.contains(room->name()), left_room, room->name(),
                                    recall_startup_names_.contains(room->name()))
        : rc::door::RoomEntryPlan{};
    const bool recalled = plan.recalled;
    recalled_room_id_ = recalled ? room_id : 0;   // remembered looks are offered only in the remembered room
    notes_topo_wait_room_ = 0;   // DR1: a new visit logs its own wait for ltsm_topology
    recall_names_seen_.clear();      // a recall is evidence about ONE crossing only
    recall_late_names_.clear();
    if (not room.has_value())
        return;
    if (plan.drop_left)
        drop_phantom_room(left_room);   // its frame dies with the provisional room
    enter_phantom_room(room_id, room->name());
    if (plan.drop_left)
    {
        // RECOGNITION SWAP: the provisional room is dead and its name is never reused: rows deleted, not stripped.
        for (const auto& nm : rc::door::drop_room(identities_, left_room))
            decision_log_.record(rc::door::DoorDecisionKind::IdentityDrop, 0, nm, 0, 0, 0, 0, left_room);
        save_identities();
        std::print("door_concept: [restore] provisional '{}' dropped — ltsm recognised the room as '{}' (late recall); its "
                   "identity rows are deleted\n", left_room, room->name());
    }
    if (recalled)
    {
        std::print("door_concept: [restore] '{}' recalled{} — its remembered doors are restored from ltsm's notes once its outline loads\n",
                   room->name(), plan.drop_left ? " (late)" : "");
        return;
    }
    // A FRESH entry restores nothing: the notes ltsm posts are read only in a recalled room (restore_gate_open).
    std::print("door_concept: [restore] '{}' entered FRESH ({}) — its doors are earned from evidence\n",
               room->name(), first_resolution ? "first room resolved" : "no ltsm recall announced it");
}

// ── private phantom memory (common/phantom_memory) ─────────────────────────────────────────────────
// Refuted places are facts about this agent's sensor: a private file keyed by LTSM room_id, in the room's own frame. The place table keys
// rows by room NAME, so on entry the room's room_id (room_concept sets it) is paired with its name and the file's rows are injected as
// removed rows; on save every entered room's removed rows are written under its room_id.
void SpecificWorker::load_phantoms()
{
    if (auto m = rc::phantom::Memory::load("etc/door_phantom_memory.csv"); m.has_value())
        phantom_file_ = std::move(*m);
    else
        std::print("door_concept: [phantom] etc/door_phantom_memory.csv unreadable - starting empty\n");
    std::print("door_concept: [phantom] {} refuted place(s) remembered\n", phantom_file_.rows.size());
}

void SpecificWorker::enter_phantom_room(std::uint64_t room_node, const std::string& room_name)
{
    if (not core_) return;
    const auto room = G->get_node(room_node);
    if (not room.has_value()) return;
    const auto rid = G->get_attrib_by_name<room_id_att>(room.value());
    if (not rid.has_value()) return;   // no LTSM identity yet: nothing to key by
    phantom_rooms_[room_name] = rid.value();
    if (const int n = rc::door::phantom_bridge::inject(core_->places(), phantom_file_, rid.value(), room_name, cfg_.tracker_detection_noise_m); n > 0)
        std::print("door_concept: [phantom] '{}' (room_id {}): {} refuted place(s) injected\n", room_name, rid.value(), n);
}

void SpecificWorker::drop_phantom_room(const std::string& room_name)
{
    const auto it = phantom_rooms_.find(room_name);
    if (it == phantom_rooms_.end()) return;
    phantom_file_.set_room(it->second, {});
    phantom_rooms_.erase(it);
    phantom_table_sig_.reset();
}

void SpecificWorker::step_phantom_save()
{
    if (not core_ or not G) return;
    // Cheap guards first: the table's removed set (a signature over its rows) and LTSM's topology string. Only a change in either parses
    // the JSON or builds the Memory.
    std::size_t tsig = phantom_rooms_.size();
    for (const auto& r : core_->places().rows())
        if (r.removed_wall_ms.has_value())
            tsig = tsig * 1000003u ^ (std::hash<std::int64_t>{}(*r.removed_wall_ms) + std::hash<float>{}(r.xy.x()) + std::hash<float>{}(r.xy.y())
                                      + std::hash<float>{}(r.L_evidence) + std::hash<std::string>{}(r.room));
    bool topo_changed = false;
    if (const auto t = G->get_node("ltsm_topology"); t.has_value())
        if (const auto j = G->get_attrib_by_name<ltsm_topology_att>(t.value()); j.has_value())
            if (const std::string& js = j.value(); js != phantom_topology_json_)
            {
                phantom_topology_json_ = js;
                if (const auto topo = rc::topo::decode_topology(js); topo.has_value() and topo->room_ids.has_value())
                    ltsm_room_ids_ = topo->room_ids;
                topo_changed = true;
            }
    if (not topo_changed and phantom_table_sig_ == tsig) return;
    phantom_table_sig_ = tsig;
    auto out = rc::door::phantom_bridge::merged(core_->places(), phantom_file_, phantom_rooms_);
    // LTSM's room list, once a topology was received: rows of a room it no longer remembers are forgotten (an empty list is "not loaded
    // yet", a room entered this run is live: see phantom_bridge::forget).
    int forgot = 0;
    if (ltsm_room_ids_.has_value()) forgot = rc::door::phantom_bridge::forget(out, *ltsm_room_ids_, phantom_rooms_);
    if (out.rows == phantom_file_.rows and not forgot) return;
    phantom_file_ = std::move(out);
    if (not phantom_file_.save("etc/door_phantom_memory.csv"))
        std::print("door_concept: [phantom] could not write etc/door_phantom_memory.csv\n");
    if (forgot > 0)
        std::print("door_concept: [phantom] {} row(s) of rooms LTSM no longer remembers forgotten\n", forgot);
}

void SpecificWorker::step_pending_restore()
{
    // a note whose name is not plain takes a fresh one: not before ltsm's counter is in (only the counter: births wait for THIS)
    if (not door_memory_adopted_) return;
    step_restore_from_notes();
}

// The notes ltsm posts for the CURRENT room (remembered_door, door_note_reader.h), every cycle once the outline is loaded: a late
// note restores the cycle it lands. A note restored, or skipped because a live door already holds its place, is marked adopted
// (ltsm deletes it); door_concept never deletes one. A note that could not be recreated stays unadopted and is tried again.
void SpecificWorker::step_restore_from_notes()
{
    if (not G or not fitter_ or room_node_id_ == 0)
        return;
    // Only in a room door_concept RECALLED (enter_room_memory): in a fresh / stub room the notes are not restored. Polled every cycle inside it, so a late note still lands.
    if (not rc::door::memnote::restore_gate_open(recalled_room_id_, room_node_id_))
        return;
    if (not fitter_->has_room_polygon())
    {
        refresh_room_geometry();
        if (not fitter_->has_room_polygon())
            return;   // the recalled outline has not reached us yet: wait (the door's belief must find its wall)
    }
    const auto notes = rc::door::memnote::read_notes(*G, room_node_id_);
    const auto room = G->get_node(room_node_id_);
    if (not room.has_value())
        return;
    if (notes.empty())
    {
        // ltsm posts a note for every remembered door of the room; none can come when its topology knows no passage of it.
        if (notes_read_room_ != room_node_id_ and not room_has_remembered_passage(room->name()))
        {
            notes_read_room_ = room_node_id_;
            std::print("door_concept: [names] recalled '{}' has no remembered passage: no notes are coming, births go ahead\n", room->name());
        }
        return;
    }
    auto all_rows = rc::door::memnote::rows_of_notes(notes, room->name());
    // ★DR1 — ONE DOOR, TWO FACES: a face of a passage ltsm remembers as crossed comes back crossed, its proof's evidence re-entered
    //  unaged at restore (door_passage_proof.h, PlaceTable::restore_into). Before the refuted places are dropped: a crossing refutes a
    //  refutation (drop_refuted_places keeps a crossed row). Without the topology no proof can be applied, and consuming the notes now
    //  would restore a crossed door as uncrossed for good: the restore WAITS for it (polled every cycle) and says so, once per room.
    std::optional<rc::topo::Topology> topo;
    std::string topo_missing;
    if (const auto t = G->get_node("ltsm_topology"); not t.has_value())
        topo_missing = "no ltsm_topology node";
    else if (const auto j = G->get_attrib_by_name<ltsm_topology_att>(t.value()); not j.has_value())
        topo_missing = "ltsm_topology has no topology attribute";
    else if (auto dec = rc::topo::decode_topology(j.value()); not dec.has_value())
        topo_missing = "ltsm_topology is malformed: " + dec.error();
    else
        topo = std::move(*dec);
    if (not topo.has_value())
    {
        if (notes_topo_wait_room_ != room_node_id_)
        {
            notes_topo_wait_room_ = room_node_id_;
            std::print("door_concept: [restore] '{}': {} note(s) held: {} — a crossed passage's proof cannot be applied yet, the restore waits\n",
                       room->name(), notes.size(), topo_missing);
        }
        return;
    }
    const auto proofs = rc::door::apply_passage_proofs(all_rows, &*topo, room->name());
    for (const auto& nm : proofs.proved)
        std::print("door_concept: [restore] '{}' in '{}': its passage was crossed (ltsm topology) — restored crossed, proof {:+.2f} unaged\n",
                   nm, room->name(), rc::door::crossing_logodds(cfg_.exist_cross_passable_prior, cfg_.exist_cross_leak));
    for (const auto& nm : proofs.unmatched)
        if (restore_unmatched_logged_.insert(room->name() + "/" + nm).second)
            std::print("door_concept: [restore] '{}': ltsm says its face '{}' of a crossed passage was crossed, but no note of this room "
                       "is named so — the proof has nowhere to land (name mismatch?)\n", room->name(), nm);
    // A refuted place (a removed PlaceRow of this room, phantom-file rows included) is never restored from memory: the note is dropped
    // here and reported handled, so it is adopted and ltsm retires it.
    std::vector<rc::door::RefutedPlace> refuted;
    for (const auto& pr : core_->places().rows())
        if (pr.room == room->name() and pr.removed_wall_ms.has_value())
            refuted.push_back({pr.xy, *pr.removed_wall_ms});
    auto split = rc::door::drop_refuted_places(all_rows, refuted, identity_radius_m());
    for (const auto& nm : split.dropped)
    {
        decision_log_.record(rc::door::DoorDecisionKind::RestoreSkip, 0, nm,
                             double(static_cast<int>(rc::door::SkipReason::Removed)), 0, 0, 0, room->name());
        std::print("door_concept: [restore] '{}' NOT restored: refuted place (phantom memory)\n", nm);
    }
    auto handled = restore_rows(room_node_id_, split.kept, &*topo);
    handled.insert(handled.end(), split.dropped.begin(), split.dropped.end());
    for (const auto& n : notes)
        if (std::ranges::find(handled, rc::door::memnote::face_live_name(n.name)) != handled.end())
            rc::door::memnote::mark_adopted(*G, n.id);
    if (notes_read_room_ != room_node_id_)
    {
        notes_read_room_ = room_node_id_;
        std::print("door_concept: [names] recalled '{}': its {} note(s) read, births go ahead\n", room->name(), notes.size());
    }
}

bool SpecificWorker::room_has_remembered_passage(const std::string& room) const
{
    const auto t = G->get_node("ltsm_topology");
    const auto j = t.has_value() ? G->get_attrib_by_name<ltsm_topology_att>(t.value()) : std::nullopt;
    if (not j.has_value()) return true;   // no topology yet: assume notes may come
    const auto topo = rc::topo::decode_topology(j.value());
    if (not topo.has_value()) return true;
    return std::ranges::any_of(topo->passages, [&](const auto& p) { return p.room_a == room or p.room_b == room; });
}

/// The restore loop over `rows` (the CSV's identities_ or the notes' rows). Returns the names of the rows handled: restored (its
/// node exists) or skipped because a live door holds the place.
std::vector<std::string> SpecificWorker::restore_rows(std::uint64_t new_room, std::span<const rc::door::IdentityRow> rows,
                                                     const rc::topo::Topology* topo)
{
    std::vector<std::string> handled;
    if (not G or not fitter_ or not scene_graph_)
        return handled;
    const auto room = G->get_node(new_room);
    if (not room.has_value())
        return handled;
    const bool recalled = true;   // only reached through enter_room_memory's recall branch

    // Every door node live in the graph, with its aperture in the ENTERED room's frame when that resolves (ts==0 on the
    // main-thread instance; always check the optional), whether it is a door OF that room, and whether it is the face the room
    // was entered through (door_restore_facts.h). ★DR3: only those two hold a hole of this room (hole_holders); a face held in the
    // room left behind keeps its name (the one-model adoption reads it) but blocks no place.
    // ★One of OUR doors is placed by its BELIEF (Task 19): an adoption re-seat moved the belief and rewrote the edge this very
    //  cycle, and the ts==0 transform cache is invalidated only by a queued slot that has not run yet — the graph read returned
    //  door_43's P-frame place (0,0.01) and blocked room_2's door_19 at (0.07,0.12) in recog_proto6. (step_remembered_looks places
    //  live doors the same way.)
    const auto own_place = [&](std::uint64_t id) -> std::optional<std::optional<Eigen::Vector2f>>
    {
        const auto it = fitter_->instances().find(id);
        if (it == fitter_->instances().end()) return std::nullopt;
        const auto& s = it->second.model.state();
        if (const Eigen::Vector2f ap(s.ap_cx, s.ap_cy); ap.allFinite() and ap.norm() < rc::door::kIdentityMaxPlaceM)
            return std::optional<Eigen::Vector2f>(ap);
        return std::optional<Eigen::Vector2f>(std::nullopt);
    };
    const auto chain_place = [&](const std::string& name) -> std::optional<Eigen::Vector2f>
    {
        if (not inner_eigen_) return std::nullopt;
        if (const auto T = inner_eigen_->get_transformation_matrix(room->name(), name, 0);
            T.has_value() and T->matrix().allFinite() and T->translation().head<2>().norm() < rc::door::kIdentityMaxPlaceM)
            return T->translation().head<2>().cast<float>();
        return std::nullopt;
    };
    const auto facts = rc::door::live_door_facts(*G, new_room, own_place, chain_place);
    // ★DR3 F3: the entry hole BY FACT — the note of this room that ltsm's passage pairs with the entry face — so the entry hole is held
    //  whether or not the entry face's pose resolves, and a mis-placed entry face blocks nothing else. Without the passage in memory
    //  the entry face holds its hole by place (the fallback), and an unresolved place there is said: at most ONE second face of the
    //  entry hole can then be restored (there is one entry face), and the room's door merge is what would have to retire it.
    std::optional<rc::door::EntryHole> entry_hole;
    if (const auto ef = std::ranges::find_if(facts, [](const rc::door::LiveDoorFact& f) { return f.entry_face; }); ef != facts.end())
    {
        if (topo != nullptr)
            if (const auto note = rc::door::entry_hole_note(*topo, room->name(), ef->room, ef->name); note.has_value())
                entry_hole = rc::door::EntryHole{*note, ef->name, ef->room};
        if (not entry_hole.has_value() and not ef->of_room and not ef->xy_in_room.has_value())
            std::print("door_concept: [restore] '{}': its entry face '{}' (in '{}') has no place in this room's frame and memory names no twin "
                       "note — the entry hole is unheld: at most one second face of it may be restored\n", room->name(), ef->name, ef->room);
    }
    // ★DR3 F8: the restore of a room this agent CROSSED into relies on link 2 (exit_fact) or the mirror (link 3, a door of the room) being
    //  in the graph by now. ltsm moves `current` only after link 3 when link 2 exists (ltsm specificworker.cpp step_promotion: LINK 4
    //  WAITS FOR LINK 3), and room_concept writes link 2 before the robot->room RT edge that ltsm promotes on (dr2acc_01..04 graph_trace:
    //  link 1 < link 2 < link 3 < `current`, in all 8 switches). A crossing into this room with neither is the order broken: said loudly.
    if (((carried_crossing_.has_value() and carried_crossing_->room_id == new_room) or carry_pending_room_ == new_room) and not entry_hole.has_value()
        and std::ranges::none_of(facts, [&](const rc::door::LiveDoorFact& f)
            { return f.entry_face or (f.of_room and rc::exit_fact::twin_of(*G, f.id).has_value()); }))
        std::print("door_concept: [restore] ORDER BROKEN: '{}' was entered by a crossing but neither its entry face (link 2) nor a twin "
                   "face (link 3) is in the graph at its restore — the entry hole is unheld\n", room->name());
    const std::vector<rc::door::LiveDoor> live = rc::door::hole_holders(facts, entry_hole.has_value());
    // ONE-MODEL (S10): no same-hole radius. A note is restored as a labelled Bernoulli unless a live door already carries its
    // responsibility (its aperture takes the note place's likelihood against a new door there); that note is adopted into the live door.
    const float rn = cfg_.tracker_detection_noise_m;
    // the doors of THIS room: instances whose node descends from it (a door being crossed into it included), by node id
    std::vector<std::uint64_t> room_doors;
    for (const auto& f : facts)
        if (f.of_room and fitter_->instances().contains(f.id)) room_doors.push_back(f.id);
    const auto d = cfg_.exist_one_model and core_
        ? rc::door::plan_restore_by_responsibility(rows, room->name(), recalled, [&](const rc::door::IdentityRow& r)
          {
              // identity is memory, not evidence: a note named like a live OR held/carried door node (one the room just left still holds,
              // not a fitter instance) IS that door: adopted, as in the old path, before the responsibility test
              if (std::ranges::any_of(live, [&](const rc::door::LiveDoor& l) { return l.name == r.name; })) return true;
              if (entry_hole.has_value() and r.name == entry_hole->note) return true;   // DR3 F3: the entry hole, by fact
              const float sd = r.place_sd.value_or(rn);
              return core_->live_door_explains(fitter_->room_polygon(), fitter_->room_band(), rc::room::is_proto(*G, new_room), room_doors, r.xy, sd * sd);
          })
        : rc::door::plan_restore(rows, room->name(), recalled, live, identity_radius_m(), entry_hole);
    for (const auto& k : d.skipped)
        decision_log_.record(rc::door::DoorDecisionKind::RestoreSkip, 0, k.name, double(static_cast<int>(k.reason)), 0, 0, 0, room->name());
    for (const auto& k : d.skipped)
    {
        // DR3 F1: name what holds the hole, so a live run proves or refutes the blocker
        std::string by;
        if (k.by.has_value())
            by = k.by->by_fact ? std::format(" — held by FACT: the entry face '{}' (in '{}') is this note's twin in ltsm's passage", k.by->name, k.by->room)
                               : std::format(" — by '{}' (in '{}') at ({:.2f},{:.2f}) in this room's frame", k.by->name,
                                             k.by->room.empty() ? std::string("?") : k.by->room,
                                             k.by->xy.has_value() ? k.by->xy->x() : NAN, k.by->xy.has_value() ? k.by->xy->y() : NAN);
        std::print("door_concept: [restore] '{}' in '{}' NOT restored: {}{}\n", k.name, room->name(), rc::door::to_string(k.reason), by);
    }
    for (const auto& k : d.skipped)
        if (k.reason == rc::door::SkipReason::PlaceLive)
            handled.push_back(k.name);

    for (const auto& r : d.restore)
    {
        const auto counter_before = next_door_index_;
        // The note's revisit history (visit, sighted_ms) goes into the place table, so the first re-detection of this door after a
        // restart is a revisit sample with its real exposure. The restore itself takes no sample.
        core_->adopt_remembered_place(rc::door::core::PlaceTable::row_of(r, cfg_.tracker_detection_noise_m, cfg_.exist_geometry_may_refute, cfg_.exist_lookalike_prob, cfg_.exist_one_model));
        // Task 9: the belief comes back from the row (PlaceTable::restored_belief): its ledger, and its evidence aged by the learned change hazard.
        const auto restored = core_->places().restored_belief(
            rc::door::core::PlaceTable::row_of(r, cfg_.tracker_detection_noise_m, cfg_.exist_geometry_may_refute, cfg_.exist_lookalike_prob, cfg_.exist_one_model),
            static_cast<std::int64_t>(rc::provenance::now_ms()));
        // the remembered leaf ANGLE ages like the existence (door_identity_table.h restore_leaf_phi; warm13 DOOR_2): the node is
        // created with, and the belief seeded from, the aged angle
        const auto aged_leaf = r.leaf.has_value()
            ? std::optional<std::pair<float, float>>(rc::door::restore_leaf_phi(r.leaf->phi, r.leaf->phi_sigma, r.seen_wall_ms,
                                                       static_cast<std::int64_t>(rc::provenance::now_ms()), cfg_.phi_max_rad))
            : std::nullopt;
        // Door node origin = aperture centre on the floor, yaw = the aperture's (write_rt_pose's room-frame form).
        // only a plain door_<N> name asks for itself back; a recycled `door_5_h1` / derived `door_X_entry` gets a fresh counter name
        const auto id = scene_graph_->create_door_copy(room.value(), r.pose->width, r.pose->depth, r.pose->height,
                                                       std::nullopt, aged_leaf.has_value() ? std::optional<float>(aged_leaf->first) : std::nullopt,
                                                       Eigen::Vector3f(r.xy.x(), r.xy.y(), 0.0f),
                                                       Eigen::Vector3f(0.0f, 0.0f, r.pose->yaw), next_door_index_,
                                                       std::format("'{}' remembered in {}", r.name, room->name()),
                                                       rc::door::memnote::is_plain_door_name(r.name) ? std::string_view(r.name) : std::string_view{});
        persist_door_counter(counter_before);
        if (id == 0)
        {
            if (restore_failed_logged_.insert(r.name).second)   // once per note: it is retried every cycle
                std::print("door_concept: [restore] '{}' could not be recreated in '{}' (insert failed)\n", r.name, room->name());
            continue;
        }
        restore_failed_logged_.erase(r.name);
        handled.push_back(r.name);
        // DN1: a plain remembered name a live node still wears (another room's face of the same name) is taken once that node is gone
        if (rc::door::memnote::is_plain_door_name(r.name))
            note_face_name(id, rc::door::facename::NamePlan{r.name, r.name}, room->name());
        const auto n = G->get_node(id);
        if (not n.has_value())
            continue;
        // ★REBUILD, AS THE CARRIED DOOR DOES (tourP6): the node-added path built an instance at insert time, before
        //  the RT edge existed, so it read (0,0); ensure_instance then answered "already exists" and the old code SKIPPED
        //  the seeding — door_1 sat unfitted at (0,0) with no approach/cross for 5 minutes, and the tracker birthed a
        //  duplicate (door_4) on its real hole. Forget that instance, rebuild it now that the RT is written, and seed it.
        if (fitter_->instances().contains(id))
            fitter_->forget_node(id);
        fitter_->ensure_instance(n.value(), room_node_id_);
        const auto iit = fitter_->instances().find(id);
        if (iit == fitter_->instances().end())
            continue;
        auto& inst = iit->second;
        // ★THE BELIEF IS THE MEMORY (Task 9): not a fresh birth's prior and not certainty either — the stored ledger and the aged evidence
        //  of the row. The channels take it from here: seen => confirmed, absent where it should be visible (P(detect), wall line of
        //  sight) => removed. No seed and no hazard constant of its own: the place table's hazard is learned from revisits.
        rc::door::seed_restored_instance(inst, r, restored, std::chrono::steady_clock::now());
        // the remembered leaf ANGLE (aged above) seeds the belief
        if (r.leaf.has_value() and aged_leaf.has_value())
        {
            const auto [phi0, sd0] = *aged_leaf;
            std::print("door_concept: [restore] '{}' leaf phi {:.0f} deg σ {:.0f} remembered -> {:.0f} deg σ {:.0f} now (aged)\n",
                       n->name(), r.leaf->phi * 57.2958f, r.leaf->phi_sigma * 57.2958f, phi0 * 57.2958f, sd0 * 57.2958f);
            inst.phi_est = phi0;
            inst.phi_sigma = sd0;
        }
        log_tracker_event("RESTORE", id, r.xy.x(), r.xy.y(), std::format("remembered in {}", room->name()), n->name());
        std::print("door_concept: [restore] '{}' RESTORED in remembered '{}' at ({:.2f},{:.2f}) yaw={:.2f} w={:.2f} h={:.2f} — "
                   "restored evidence {:.2f} (P={:.2f}, {}), leaf memory {}\n",
                   n->name(), room->name(), r.xy.x(), r.xy.y(), r.pose->yaw, r.pose->width, r.pose->height, restored.L_evidence(),
                   inst.belief.p(),
                   not r.exist_logodds.has_value() ? "no remembered L: ignorance"
                   : r.seen_wall_ms.has_value() ? std::format("remembered L={:.2f}, seen {:.0f} s ago, aged toward 0, {} view(s) kept",
                                                              *r.exist_logodds, 1e-3 * double(static_cast<std::int64_t>(rc::provenance::now_ms()) - *r.seen_wall_ms),
                                                              restored.ledger.views().size())
                                                : std::string("remembered with no age: ignorance"),
                   r.leaf.has_value() ? "yes" : "no");
        // (kept for log readers: the remembered name, or a fresh one when a live node held it — names are opaque)
        std::print("door_concept: [restore] RESTORED as '{}' (remembered '{}')\n", n->name(), r.name);
    }
    return handled;
}

// ─── LOOK AT A REMEMBERED DOOR (door_look.h) ─────────────────────────────────────────────────────────────────────

void SpecificWorker::drop_looks(const char* why)
{
    for (auto& [nm, e] : looks_)
        if (e.aff.node_id() != 0)
        {
            e.aff.remove();
            decision_log_.record(rc::door::DoorDecisionKind::LookDrop, 0, nm, 0, 0, 0, 0, why);
            std::print("door_concept: [look] aff_door_look_{} withdrawn — {}\n", nm, why);
        }
    looks_.clear();
}

void SpecificWorker::step_remembered_looks()
{
    if (not G or not fitter_ or room_node_id_ == 0)
        return;
    if (cfg_.exist_one_model)   // producer (2) is replaced by the hypothesis look: a remembered door is a restored live door, a single-member question
    {
        if (not looks_.empty()) drop_looks("the hypothesis look replaces it");
        return;
    }
    const std::string room = current_room_name();
    if (room_node_id_ != looks_room_)
    {
        drop_looks("the robot is in another room now");
        looks_room_ = room_node_id_;
    }
    if (room.empty() or not fitter_->has_room_polygon())
    {
        for (auto& [nm, e] : looks_) e.aff.hold_offered();   // no polygon this cycle is not a withdrawal
        return;
    }
    const auto& poly = fitter_->room_polygon();

    // The doors that ARE instantiated (this room's instances), and the doorways their walls have open.
    std::vector<rc::door::LiveDoor> live;
    std::vector<rc::nbv::WallGap> gaps;
    for (const auto& [id, inst] : fitter_->instances())
    {
        const auto& s = inst.model.state();
        live.push_back({inst.node_name, Eigen::Vector2f(s.ap_cx, s.ap_cy)});
        if (inst.ai2_initialized and not inst.is_bearing_hypothesis)
            gaps.push_back({Eigen::Vector2f(s.ap_cx, s.ap_cy), 0.5f * s.w});
    }
    std::vector<std::string> ruled;
    for (const auto& [nm, e] : looks_) if (e.ruled_out) ruled.push_back(nm);
    const auto offer = rc::door::look::offer_rows(identities_, room, live, ruled, identity_radius_m(),
                                                       recalled_room_id_ == room_node_id_);

    // Withdraw what is no longer offered: re-born (the common, good ending). Ruled-out entries stay, inert, as the mark.
    for (auto it = looks_.begin(); it != looks_.end();)
    {
        if (it->second.ruled_out or std::ranges::any_of(offer, [&](const auto& r) { return r.name == it->first; }))
        { ++it; continue; }
        if (it->second.aff.node_id() != 0)
        {
            it->second.aff.remove();
            decision_log_.record(rc::door::DoorDecisionKind::LookDrop, 0, it->first, 0, 0, 0, 0, "re-born at its hole");
            std::print("door_concept: [look] aff_door_look_{} withdrawn — the door is live again (re-born at its hole)\n",
                       it->first);
        }
        it = looks_.erase(it);
    }
    if (offer.empty())
        return;

    const auto costs = core_->costs().costs(cfg_.exist_max_room_s);   // the same costed deletion line as a live door's
    const rc::door::look::Params prm{.robot_radius_m = 0.5f * cfg_.pragmatic.robot_passage_width_m,
                                     .clutter_prob   = core_->detectors().zed.false_alarm,
                                     .detection_prob = core_->detectors().zed.hit_rate,
                                     .prior_w_m      = cfg_.door_prior_w_m,
                                     .prior_h_m      = cfg_.door_prior_h_m,
                                     .thickness_m    = cfg_.door_thickness_m};
    const auto sensor    = scene_sensor();
    const auto furniture = rc::nbv::obstacles_excluding(scene_obstacles(), 0);
    const auto cam       = fitter_->camera_in_room();
    const auto room_node = G->get_node(room_node_id_);
    if (not room_node.has_value())
        return;

    for (const auto& r : offer)
    {
        auto it = looks_.find(r.name);
        if (it == looks_.end())
        {
            // The prior: what memory says and nothing else - the place belief's remembered evidence, aged by the place table's
            // learned hazard (an identity-only row remembers nothing: L = 0, ignorance).
            const auto remembered = core_->places().restored_belief(
                rc::door::core::PlaceTable::row_of(r, cfg_.tracker_detection_noise_m, cfg_.exist_geometry_may_refute, cfg_.exist_lookalike_prob, cfg_.exist_one_model),
                static_cast<std::int64_t>(rc::provenance::now_ms()));
            it = looks_.emplace(r.name, LookEntry{rc::door::look::Evidence(remembered.L_evidence(), float(remembered.Sp()), cfg_.exist_lookalike_prob, remembered.crossed), {}, false}).first;
            it->second.aff.init(G, room_node_id_, "door_look_" + r.name, "door");
            std::print("door_concept: [look] '{}' remembered in '{}' at ({:.2f},{:.2f}) is not in the graph — offering a "
                       "look (prior P(exists)={:.2f})\n", r.name, room, r.xy.x(), r.xy.y(), it->second.ev.p_exists());
        }
        auto& e = it->second;
        if (const auto aid = e.aff.node_id(); aid != 0)
            e.aff.on_node_modified(aid);   // the controller's protocol flags, polled (see rc::poll_protocol)

        // ── Absence / presence evidence from THIS mask frame's view of the place ──
        if (look_new_frame_ and cam.has_value())
        {
            const Eigen::Vector2f cxy(static_cast<float>(cam->coeff(0, 3)), static_cast<float>(cam->coeff(1, 3)));
            const float cyaw = static_cast<float>(std::atan2(cam->coeff(1, 1), cam->coeff(0, 1)));   // zed +y = forward
            const float pd = rc::door::look::p_detect_from(r, cxy, cyaw, poly, sensor, furniture, gaps, prm);
            const float same_hole = identity_radius_m() + (r.pose.has_value() ? r.pose->width : 0.0f);
            const bool seen = std::ranges::any_of(look_dets_xy_, [&](const Eigen::Vector2f& d) { return (d - r.xy).norm() < same_hole; });
            if (e.ev.observe(r, poly, cxy, pd, seen, core_->detectors().zed, costs, prm.prior_w_m, prm.prior_h_m))
            {
                e.ruled_out = true;
                e.aff.remove();
                decision_log_.record(rc::door::DoorDecisionKind::LookDrop, 0, r.name, e.ev.p_exists(), 0, 0, 0, "ruled out");
                std::print("door_concept: [look] '{}' RULED OUT this visit — absent where it should have been visible "
                           "(P(exists)={:.3f}); not offered again until the room is re-entered\n", r.name, e.ev.p_exists());
                continue;
            }
        }

        // ── The offer: the standpoint of highest expected information gain about this door's existence ──
        const auto plan = rc::door::look::plan(r, e.ev.p_exists(), poly, sensor, furniture, gaps, prm);
        if (not plan.valid)
        {
            e.aff.hold_offered();   // could not compute a look this cycle (camera model, polygon): not a withdrawal
            continue;
        }
        rc::AffordanceTarget tgt;
        tgt.x_m = plan.pos.x(); tgt.y_m = plan.pos.y(); tgt.yaw_rad = plan.yaw;
        tgt.gain = plan.eig;
        tgt.valid = true;
        tgt.standoff_min_m = plan.band_near_m;
        tgt.standoff_max_m = plan.band_far_m;
        tgt.framing_fill   = rc::nbv::framing_fill(sensor);
        const bool fresh = e.aff.node_id() == 0;
        e.aff.update(tgt);
        if (fresh and e.aff.node_id() != 0)
            decision_log_.record(rc::door::DoorDecisionKind::LookOffer, 0, r.name, plan.pos.x(), plan.pos.y(), plan.eig, plan.yaw);
        if (fresh and e.aff.node_id() != 0)
            std::print("door_concept: [look] aff_door_look_{} OFFERED at ({:.2f},{:.2f}) yaw={:.2f} — EIG {:.3f} nats "
                       "(p_detect {:.2f}, visible {:.2f})\n", r.name, plan.pos.x(), plan.pos.y(), plan.yaw, plan.eig,
                       plan.p_detect, plan.visible_frac);
    }
}

// ─── AN UNDECIDED CANDIDATE IS UNFINISHED BUSINESS (spec 2026-11-09-undecided-candidate-look) ───────────────────────

// ONE-MODEL: the per-wall rates and the room's door-count prior are learned from the rooms LTSM remembers (in the shared graph),
// the current room's own memory twin left out. On a room entry and then at most once a second (a slow read: it walks the graph's
// room/wall/object nodes). The current room is excluded by its room_id (the memory twin carries the live room's room_id); a fresh
// room LTSM has not recognised has no twin yet, so nothing is excluded.
void SpecificWorker::refresh_remembered_rooms()
{
    // ON ROOM ENTRY ONLY (final review 10d): the read walks the graph's room, wall and object nodes on the compute thread; once a second it was a standing cost
    // for a prior that changes when the robot changes room (the memory the rates are learned from is the rooms LTSM already holds).
    if (room_node_id_ == remembered_for_room_) return;
    remembered_for_room_ = room_node_id_;
    remembered_tp_ = std::chrono::steady_clock::now();
    std::optional<std::uint64_t> mine;
    if (const auto room = G->get_node(room_node_id_); room.has_value())
        mine = G->get_attrib_by_name<room_id_att>(room.value());
    remembered_rooms_ = rc::door::memrooms::read_remembered_rooms(*G, mine);
    core_->set_wall_rates(rc::door::memrooms::rates_from_rooms(remembered_rooms_));
}

void SpecificWorker::step_candidate_looks()
{
    if (not G or not fitter_ or room_node_id_ == 0)
        return;
    if (cfg_.exist_one_model)
        refresh_remembered_rooms();
    const auto withdraw = [&](std::uint64_t key, CandidateLook& e, const char* why)
    {
        if (e.aff.node_id() != 0)
        {
            e.aff.remove();
            std::print("door_concept: [look] aff_door_look_place_{} withdrawn — {}\n", key, why);
        }
    };
    if (room_node_id_ != candidate_looks_room_)
    {
        for (auto& [key, e] : candidate_looks_) withdraw(key, e, "the robot is in another room now");
        candidate_looks_.clear();
        candidate_looks_room_ = room_node_id_;
    }
    const std::string room = current_room_name();
    // The core has not taken this room up yet: nothing is known about its candidates, so the question is open.
    if (room.empty() or core_->room_name() != room)
    {
        publish_door_questions(true);
        return;
    }
    const auto sensor = scene_sensor();
    const bool can_plan = fitter_->has_room_polygon() and sensor.complete() and not core_->room_is_proto();
    const rc::door::look::Params prm{.robot_radius_m = 0.5f * cfg_.pragmatic.robot_passage_width_m,
                                     .clutter_prob   = core_->detectors().zed.false_alarm,
                                     .detection_prob = core_->detectors().zed.hit_rate,
                                     .prior_w_m      = cfg_.door_prior_w_m,
                                     .prior_h_m      = cfg_.door_prior_h_m,
                                     .thickness_m    = cfg_.door_thickness_m};
    std::vector<rc::nbv::WallGap> gaps;
    for (const auto& [id, inst] : fitter_->instances())
        if (const auto& s = inst.model.state(); inst.ai2_initialized and not inst.is_bearing_hypothesis)
            gaps.push_back({Eigen::Vector2f(s.ap_cx, s.ap_cy), 0.5f * s.w});
    const auto furniture = can_plan ? rc::nbv::obstacles_excluding(scene_obstacles(), 0) : std::vector<rc::nbv::Obstacle>{};

    // ★A provisional room with no known door is open before its places exist: the drive reads the promotion and this statement separately.
    const bool no_door = std::ranges::none_of(fitter_->instances(), [](const auto& kv) { return not kv.second.is_bearing_hypothesis; });
    bool any_open = core_->room_is_proto() and no_door;

    // ── THE ROOM'S DOOR BELIEF (room-door-belief spec Part A, core/room_door_count.h) ─────────────────────────────────
    // Slots: the room's born doors and its candidates. A wall seed within half a door width of a born door or of another
    // candidate gives its slot to it — the same location, seen; half a door width is the slot's own size (the seeds are
    // one door width apart), not a tuning. Each slot's odds are its own evidence with the per-wall base rate taken out:
    // the room's door-count prior replaces it (spec §3.1).
    const float half_slot = 0.5f * cfg_.door_prior_w_m;
    std::vector<Eigen::Vector2f> door_xy;
    std::vector<rc::door::core::DoorCountPlace> door_slots;
    for (const auto& [id, inst] : fitter_->instances())
        if (not inst.is_bearing_hypothesis)
        {
            const auto& s = inst.model.state();
            door_xy.emplace_back(s.ap_cx, s.ap_cy);
            door_slots.push_back({inst.belief.L() - inst.belief.prior.base_rate, 1.0f});   // Part A: a born door is found, f = 1
        }
    const std::size_t n_doors = door_slots.size();
    const auto taken = [&](const rc::door::core::DoorCore::Candidate& c)
    {
        if (not c.wall_seed) return false;
        if (std::ranges::any_of(door_xy, [&](const Eigen::Vector2f& d) { return (c.xy - d).norm() < half_slot; })) return true;
        return std::ranges::any_of(core_->candidates(), [&](const auto& o)
                                   { return o.room == room and not o.wall_seed and (c.xy - o.xy).norm() < half_slot; });
    };
    std::map<std::uint64_t, std::size_t> slot_of;   // candidate key -> its slot
    for (const auto& c : core_->candidates())
    {
        if (c.room != room or taken(c)) continue;
        const double p = std::clamp(double(core_->candidate_question_p(c)), 0.0, 1.0);   // the question's P (widest blob, clean25)
        slot_of[c.key] = door_slots.size();
        door_slots.push_back({static_cast<float>(std::log(p) - std::log1p(-p)) - c.belief.prior.base_rate, 0.0f});
    }
    // ★FLAGGED (spec §6.3): the initial count prior, geometric on n >= 1 with mean 2, P(N = 0) = 0 (§6.1); the support is
    //  capped at 8 doors (a home's room), or the slot count if smaller. Replaced by memory's counts once ltsm publishes them.
    const int n_max = std::min<int>(8, static_cast<int>(door_slots.size()));
    // One-model: the prior is the remembered rooms' door counts (the geometric mean-2 prior stays as their pseudo-count of one room).
    const auto count_prior = cfg_.exist_one_model
        ? rc::door::core::count_prior_from_rooms(rc::door::memrooms::door_counts(remembered_rooms_), 2.0, std::max(1, n_max))
        : rc::door::core::geometric_count_prior(2.0, std::max(1, n_max));
    const auto post = rc::door::core::room_door_posterior(door_slots, count_prior);

    // THE PRICE OF A LOOK (spec §3.4): VOI = C_miss · P(this look finds a door the drive cannot act on yet), in seconds, against
    // its time: the straight line from the camera over the controller's nominal speed (a lower bound) plus its dwell.
    const double c_miss = cfg_.exist_max_room_s;
    const double hit = core_->detectors().zed.hit_rate;
    std::optional<Eigen::Vector2f> at;
    if (const auto cam = fitter_->camera_in_room(); cam.has_value())
        at = Eigen::Vector2f(static_cast<float>(cam->coeff(0, 3)), static_cast<float>(cam->coeff(1, 3)));
    struct Priced { std::uint64_t key; double voi, cost; bool wall; };
    std::vector<Priced> priced;
    std::set<std::uint64_t> asking;
    // ONE-MODEL: the entities the hypothesis look's questions are made of (a pending candidate, a live door)
    std::vector<rc::door::hlook::Member> hl_members;
    const auto candidate_member = [&](const rc::door::core::DoorCore::Candidate& c, double marg)
    {
        rc::door::hlook::Member m;
        m.name = std::format("place_{}", c.key);
        m.aperture = c.theta.aperture;
        m.leaf = c.theta.leaf;
        m.leaf_born = c.leaf_born;
        // ONE L CURRENCY in a cluster (final review, minor 13): a candidate carries its BELIEF's log odds (the widest blob it ever looked, base rate from the wall's count
        // posterior), as a door member does; the room-count marginal (`marg`) prices a look elsewhere, it is not a member's evidence
        (void) marg;
        const double pm = std::clamp(static_cast<double>(core_->candidate_question_p(c)), 1e-9, 1.0 - 1e-9);   // clamp: the domain of a logit
        m.L = std::log(pm) - std::log1p(-pm);
        if (c.leaf_born)
            m.alts = core_->leaf_alternatives(c);
        else   // a place with no leaf belief: the birth prior's open share (as candidate_lidar reads it)
            m.leaf.phi = std::acos(std::clamp(1.0f - std::clamp(cfg_.ricoh_birth_p_open, 0.0f, 1.0f), -1.0f, 1.0f));
        return m;
    };

    for (const auto& c : core_->candidates())
    {
        const auto si = slot_of.find(c.key);
        if (c.room != room or si == slot_of.end())
            continue;
        if (cfg_.exist_one_model)   // producer (3) is replaced by the hypothesis look: this candidate is a member of its questions
        {
            hl_members.push_back(candidate_member(c, post.marg[si->second]));
            continue;
        }
        if (not can_plan)     // a provisional room, or no camera model yet: the question stands, no look is offered
        {
            any_open = true;
            continue;
        }
        const auto [it, fresh] = candidate_looks_.try_emplace(c.key);
        auto& e = it->second;
        if (fresh)
            e.aff.init(G, room_node_id_, std::format("door_look_place_{}", c.key), "door");
        if (const auto aid = e.aff.node_id(); aid != 0)
            e.aff.on_node_modified(aid);
        using S = rc::ObjectAffordance::State;
        asking.insert(c.key);   // keeps its entry (the tried sites are remembered) whatever the price says
        if (e.aff.state() == S::executing)      // the controller holds it: the site stands until the claim ends
        {
            any_open = true;
            e.aff.hold_offered();
            continue;
        }
        if ((e.aff.state() == S::satisfied or e.aff.state() == S::aborted) and e.site.has_value())
        {   // arrived or handed back: this site is spent, whichever it was
            core_->mark_candidate_site_tried(c, e.tried, Eigen::Vector2f(e.site->x_m, e.site->y_m));
            e.site.reset();
        }
        const auto adds_a_view = [&](const Eigen::Vector2f& q) { return core_->candidate_view_is_new(c, q) and core_->candidate_site_untried(c, e.tried, q); };
        if (e.site.has_value() and not adds_a_view(Eigen::Vector2f(e.site->x_m, e.site->y_m)))
            e.site.reset();                     // it got the view on the way, or the ledger moved
        if (not e.site.has_value())
        {
            rc::door::IdentityRow r;
            r.room = room; r.name = std::format("place_{}", c.key); r.xy = c.xy;
            const std::function<bool(const Eigen::Vector2f&)> admissible = adds_a_view;
            // the standpoint: p_detect · EIG(p) is maximised by the same standpoint whatever p is (EIG(p) is one number per place)
            const auto plan = rc::door::look::plan(r, static_cast<float>(post.marg[si->second]), fitter_->room_polygon(), sensor, furniture, gaps, prm, &admissible);
            if (not plan.valid)                 // no standpoint adds a view: this candidate has told everything it can
            {
                if (e.aff.node_id() != 0) withdraw(c.key, e, "no standpoint adds a view");
                if (not std::exchange(e.exhausted, true))
                    std::print("door_concept: [look] place_{} at ({:.2f},{:.2f}) stays not born: {} view(s), L={:+.2f}, no standpoint adds a view\n",
                               c.key, c.xy.x(), c.xy.y(), c.belief.ledger.views().size(), c.belief.L());
                continue;
            }
            rc::AffordanceTarget tgt;
            tgt.x_m = plan.pos.x(); tgt.y_m = plan.pos.y(); tgt.yaw_rad = plan.yaw;
            tgt.gain = plan.eig; tgt.valid = true;
            tgt.standoff_min_m = plan.band_near_m; tgt.standoff_max_m = plan.band_far_m;
            tgt.framing_fill = rc::nbv::framing_fill(sensor);
            e.site = tgt;
            e.p_detect = plan.p_detect;
            e.exhausted = false;
        }
        const double voi = rc::door::core::look_value_s(c_miss, post.marg[si->second], door_slots[si->second].found, hit, e.p_detect);
        const double dist = at.has_value() ? double((Eigen::Vector2f(e.site->x_m, e.site->y_m) - *at).norm()) : 0.0;
        priced.push_back({c.key, voi, dist / std::max(1e-3, double(cfg_.exist_look_speed_mps)) + double(cfg_.exist_look_dwell_s), c.wall_seed});
    }

    if (cfg_.exist_one_model)
    {
        for (const auto& [id, inst] : fitter_->instances())
        {
            if (inst.is_bearing_hypothesis or not inst.ai2_initialized) continue;
            rc::door::hlook::Member m;
            m.name = inst.node_name; m.aperture = inst.aperture; m.leaf = inst.leaf; m.L = inst.belief.L();
            if (const auto origin = core_->door_origin(id); origin != 0) m.key_name = std::format("place_{}", origin);   // the question the candidate was carries on under its identity
            m.restored_unseen = rc::door::restored_unseen(inst);
            hl_members.push_back(std::move(m));
        }
        const std::set<std::string> open_cands = [&]
        {
            std::set<std::string> s;
            for (const auto& c : core_->candidates())
                if (c.room == room and core_->candidate_is_open(c)) s.insert(std::format("place_{}", c.key));
            return s;
        }();
        const std::function<bool(const rc::door::hlook::Member&)> undecided = [&](const rc::door::hlook::Member& m)
        { return m.name.starts_with("place_") ? open_cands.contains(m.name) : m.restored_unseen; };
        std::vector<std::pair<std::string, std::string>> competing;   // the core's competition graph, by member name
        {
            std::map<std::uint64_t, std::string> door_name;
            for (const auto& [id, inst] : fitter_->instances()) door_name[id] = inst.node_name;
            const auto name_of = [&](const rc::door::core::DoorCore::NodeRef& n) -> std::string
            {
                if (n.first == 'c') return std::format("place_{}", n.second);
                const auto it = door_name.find(n.second);
                return it != door_name.end() ? it->second : std::string{};
            };
            for (const auto& [a, b] : core_->competing())
                if (const auto na = name_of(a), nb = name_of(b); not na.empty() and not nb.empty()) competing.emplace_back(na, nb);
        }
        any_open = step_hypothesis_looks(hl_members, competing, undecided, sensor, furniture, can_plan) or any_open;
    }

    // A look is offered iff it pays (VOI > its time). Among the wall slots only the best-paying one holds a node: a room's walls are
    // many places, one affordance at a time keeps the graph quiet.
    std::optional<std::uint64_t> best_wall;
    double best_wall_margin = 0.0;
    for (const auto& q : priced)
        if (q.wall and q.voi - q.cost > best_wall_margin) { best_wall_margin = q.voi - q.cost; best_wall = q.key; }
    wall_look_key_ = best_wall.value_or(0);
    const Priced* best = nullptr;
    for (const auto& q : priced)
    {
        auto& e = candidate_looks_.at(q.key);
        const bool pays = q.voi > q.cost;
        if (pays and (best == nullptr or q.voi - q.cost > best->voi - best->cost)) best = &q;
        if (not pays or (q.wall and q.key != wall_look_key_))
        {
            if (e.aff.node_id() != 0) e.aff.remove();
            any_open = any_open or pays;
            continue;
        }
        if (e.aff.node_id() == 0)
            std::print("door_concept: [look] aff_door_look_place_{} OFFERED at ({:.2f},{:.2f}) yaw={:.2f} — P(door) {:.2f} in the room's belief, "
                       "worth {:.0f} s against {:.0f} s (p_detect {:.2f})\n", q.key, e.site->x_m, e.site->y_m, e.site->yaw_rad,
                       post.marg[slot_of.at(q.key)], q.voi, q.cost, e.p_detect);
        e.aff.update(*e.site);
        any_open = true;
    }
    for (auto it = candidate_looks_.begin(); it != candidate_looks_.end();)
    {
        if (asking.contains(it->first)) { ++it; continue; }
        withdraw(it->first, it->second, "the question is answered (born or refused)");
        it = candidate_looks_.erase(it);
    }
    if (std::abs(post.p_more - room_p_more_logged_) > 0.05 or any_open != room_open_logged_)   // ★log cadence only, decides nothing
    {
        room_p_more_logged_ = post.p_more;
        room_open_logged_ = any_open;
        std::print("door_concept: [room-doors] '{}': P(a door not found yet) {:.3f} over {} slot(s) ({} door(s) found); best look {} — questions {}\n",
                   room, post.p_more, door_slots.size(), n_doors,
                   best != nullptr ? std::format("place_{} worth {:.0f} s against {:.0f} s", best->key, best->voi, best->cost) : std::string("none pays"),
                   any_open ? "open" : "settled");
    }
    publish_door_questions(any_open);
}

// ─── THE HYPOTHESIS LOOK (one-model, spec §4; door_hypothesis_look.h) ────────────────────────────────────────────────────
// One affordance per open question, at the pose of largest expected information gain about WHICH hypothesis holds; the controller
// ranks them by gain minus travel (AffordanceManager), so a question the look cannot help (gain ~ 0) is outranked by itself.
// Run at the look step's own rate (every cycle): the room's poses are a 0.6 m grid with 8 headings (~350 for a 20 m2 room); the time is logged.
bool SpecificWorker::step_hypothesis_looks(std::span<const rc::door::hlook::Member> members,
                                           std::span<const std::pair<std::string, std::string>> competing,
                                           const std::function<bool(const rc::door::hlook::Member&)>& undecided,
                                           const rc::nbv::Sensor& sensor, std::span<const rc::nbv::Obstacle> furniture, bool can_plan)
{
    namespace hl = rc::door::hlook;
    if (room_node_id_ != hyp_looks_room_)
    {
        for (auto& [k, e] : hyp_looks_) if (e.aff.node_id() != 0) e.aff.remove();
        hyp_looks_.clear();
        hyp_looks_room_ = room_node_id_;
    }
    const auto questions = hl::questions_from(members, competing, undecided);
    std::set<std::string> asking;
    bool standing = false;
    const auto withdraw = [&](const std::string& key, HypLook& e, const char* why)
    {
        if (e.aff.node_id() != 0)
        {
            e.aff.remove();
            std::print("door_concept: [look] aff_door_look_q_{} withdrawn — {}\n", key, why);
        }
    };
    if (not can_plan)
    {
        for (const auto& q : questions) standing = standing or not hl::settled(q);
        for (auto& [k, e] : hyp_looks_) e.aff.hold_offered();   // no camera model / polygon this cycle is not a withdrawal
        return standing;
    }
    const auto& polygon = fitter_->room_polygon();
    const float radius = 0.5f * cfg_.pragmatic.robot_passage_width_m;
    const hl::Model model{sensor, polygon, furniture, core_->detectors().zed, core_->detectors().lidar, std::max(1e-3f, cfg_.door_thickness_m), radius};
    const auto poses = hl::room_poses(polygon, furniture, radius);
    // ★WHICH ENTRY EACH QUESTION CONTINUES (final review 8): a question's key can change while the question is the same (a candidate born as a door, a pair
    //  forming or dropping), and the entry (the affordance node, the sites already tried) follows the question: its own key, else the entry whose reference
    //  aperture stands at the same slot. Entries stay under the key they were made with.
    const auto reference_of = [](const hl::Question& q) -> std::optional<rc::door::Aperture>
    {
        const auto heaviest = std::ranges::max_element(q.hyps, {}, [](const hl::Hyp& h) { return h.apertures.empty() ? -1.0 : h.w; });
        if (heaviest != q.hyps.end() and not heaviest->apertures.empty()) return heaviest->apertures[0];
        return std::nullopt;
    };
    std::vector<std::pair<std::string, rc::door::Aperture>> existing, asked;
    std::vector<const hl::Question*> open_qs;
    for (const auto& [k, e] : hyp_looks_) existing.emplace_back(k, e.ref);
    for (const auto& q : questions)
    {
        if (hl::settled(q)) continue;
        open_qs.push_back(&q);
        asked.emplace_back(q.key, reference_of(q).value_or(rc::door::Aperture{}));
    }
    const std::vector<std::string> entry_key = hl::resolve_keys(existing, asked);
    double table_budget = hl::kTableBudgetCells;   // ONE budget for the cycle, shared by every question (a per-question one left the total uncapped)
    for (std::size_t qi = 0; qi < open_qs.size(); ++qi)
    {
        const auto& q = *open_qs[qi];
        standing = true;
        const auto [it, fresh] = hyp_looks_.try_emplace(entry_key[qi]);
        auto& e = it->second;
        if (fresh)
            e.aff.init(G, room_node_id_, "door_look_q_" + q.key, "door");
        if (const auto aid = e.aff.node_id(); aid != 0)
            e.aff.on_node_modified(aid);
        asking.insert(entry_key[qi]);
        using S = rc::ObjectAffordance::State;
        if (e.aff.state() == S::executing) { e.aff.hold_offered(); continue; }   // the controller holds it: the pose stands until the claim ends
        // the first aperture of the heaviest hypothesis is the ledger's reference for "is this a new view"
        if (const auto ref = reference_of(q); ref.has_value()) e.ref = *ref;
        const auto view_r = [&] { return 0.5f * std::hypot(e.ref.w, e.ref.h); };
        if ((e.aff.state() == S::satisfied or e.aff.state() == S::aborted) and e.site.has_value())
        {   // arrived or handed back: this site is spent, whichever it was
            e.tried.observe(Eigen::Vector2f(e.site->x_m, e.site->y_m), e.ref.centre_xy(), e.ref.across_u(), view_r(), 0.0f, 0);
            e.site.reset();
        }
        std::vector<hl::Pose> admissible;   // a pose that adds no view buys nothing: the ledger pools it with a view already taken
        admissible.reserve(poses.size());
        for (const auto& p : poses)
            if (e.tried.find_view(p.xy, e.ref.centre_xy(), e.ref.across_u(), view_r(), 0.0f, 0) == rc::door::core::ViewLedger::npos) admissible.push_back(p);
        const auto t0 = std::chrono::steady_clock::now();
        // the pose last published is HELD while it is among the admissible ones: it moves only to a pose with a larger EIG under the current weights
        const hl::Pose held{e.site.has_value() ? Eigen::Vector2f(e.site->x_m, e.site->y_m) : Eigen::Vector2f::Zero(), e.site.has_value() ? e.site->yaw_rad : 0.f};
        const hl::Best best = hl::best_look(q, admissible, model, &e.cache, e.site.has_value() ? &held : nullptr, &table_budget);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        hyp_look_ms_sum_ += ms; hyp_look_ms_max_ = std::max(hyp_look_ms_max_, ms); hyp_look_hits_ += e.cache.hit ? 1 : 0;
        if (++hyp_look_n_ % 100 == 0)   // ★log cadence only, decides nothing
        {
            std::print("door_concept: [look] best_look {:.2f} ms mean, {:.2f} ms max over {} evaluations ({} reused the outcome tables; {} poses)\n",
                       hyp_look_ms_sum_ / hyp_look_n_, hyp_look_ms_max_, hyp_look_n_, hyp_look_hits_, admissible.size());
        }
        if (not best.valid or not (best.eig_nats > 0.0))   // nothing any reachable pose could tell: no look to offer
        {
            withdraw(q.key, e, "no pose can tell the hypotheses apart");
            continue;
        }
        rc::AffordanceTarget tgt;
        tgt.x_m = best.pose.xy.x(); tgt.y_m = best.pose.xy.y(); tgt.yaw_rad = best.pose.yaw;
        tgt.gain = static_cast<float>(best.eig_nats); tgt.valid = true;
        tgt.framing_fill = rc::nbv::framing_fill(sensor);
        const bool was_offered = e.aff.node_id() != 0;
        e.site = tgt;
        e.aff.update(tgt);
        if (not was_offered and e.aff.node_id() != 0)
        {
            decision_log_.record(rc::door::DoorDecisionKind::LookOffer, 0, q.key, best.pose.xy.x(), best.pose.xy.y(), static_cast<float>(best.eig_nats), best.pose.yaw);
            std::print("door_concept: [look] aff_door_look_q_{} OFFERED at ({:.2f},{:.2f}) yaw={:.2f} — EIG {:.3f} nats over {} hypotheses\n",
                       q.key, best.pose.xy.x(), best.pose.xy.y(), best.pose.yaw, best.eig_nats, q.hyps.size());
        }
    }
    // ★NEVER REMOVE A NODE THE CONTROLLER IS DRIVING TO (final review 8): an entry no question continues is held while its claim runs and withdrawn after
    std::vector<std::string> all_keys, kept(asking.begin(), asking.end());
    for (const auto& [k, e] : hyp_looks_) all_keys.push_back(k);
    const std::function<bool(const std::string&)> is_executing = [&](const std::string& k) { return hyp_looks_.at(k).aff.state() == rc::ObjectAffordance::State::executing; };
    for (const auto& k : hl::to_withdraw(all_keys, kept, is_executing))
    {
        withdraw(k, hyp_looks_.at(k), "the question is settled");
        hyp_looks_.erase(k);
    }
    for (const auto& k : all_keys)
        if (not asking.contains(k) and hyp_looks_.contains(k)) hyp_looks_.at(k).aff.hold_offered();   // executing and unasked: held until the claim ends
    return standing;
}

// A promoted room with no known door is unfinished: the robot got here, and a room with no way out is very unlikely. Each wall is asked,
// a place per door width; the existing belief answers: a good mask makes the door, an empty view closes the place, MaxRoomS bounds it.
void SpecificWorker::step_wall_hypotheses()
{
    if (not G or not fitter_ or room_node_id_ == 0) return;
    const std::string room = current_room_name();
    if (room.empty() or core_->room_name() != room or core_->room_is_proto() or not fitter_->has_room_polygon()) return;
    // ★THE WALLS ARE THE SLOTS (room-door-belief spec §3.3). The room's door-count posterior needs ONE fixed set of the
    //  locations a door could be, so the seeds are made once per promoted room and KEPT while a door stands: a found door
    //  takes the slot it stands in (step_candidate_looks), and the others are where a second door is looked for. (They used
    //  to be retired as soon as any door existed, and re-seeded when it was removed — clean31.)
    if (wall_seeded_room_ == room_node_id_) return;
    wall_seeded_room_ = room_node_id_;
    const auto& poly = fitter_->room_polygon();
    int seeded = 0;
    for (std::size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++)
    {
        const Eigen::Vector2f e = poly[i] - poly[j];
        const int n = static_cast<int>(e.norm() / cfg_.door_prior_w_m);
        for (int k = 0; k < n; ++k)
            seeded += core_->hypothesise_place(room, poly[j] + e * ((static_cast<float>(k) + 0.5f) / static_cast<float>(n)), true) ? 1 : 0;
    }
    std::print("door_concept: [look] '{}' is promoted: {} place(s) along its walls are its door slots\n", room, seeded);
}

void SpecificWorker::step_doorway_hypotheses()
{
    if (not G or room_node_id_ == 0) return;
    if (room_node_id_ != doorway_seeded_room_) { doorway_seeded_.clear(); doorway_seeded_room_ = room_node_id_; }
    const auto n = G->get_node("room_doorways");
    if (not n.has_value() or G->get_attrib_by_name<parent_att>(n.value()).value_or(0) != room_node_id_) return;
    const auto xs = G->get_attrib_by_name<delimiting_polygon_x_att>(n.value());
    const auto ys = G->get_attrib_by_name<delimiting_polygon_y_att>(n.value());
    if (not xs.has_value() or not ys.has_value() or xs->get().size() != ys->get().size()) return;
    const std::string room = current_room_name();
    for (std::size_t i = 0; i + 1 < xs->get().size(); i += 2)
    {
        const Eigen::Vector2f m(0.5f * (xs->get()[i] + xs->get()[i + 1]), 0.5f * (ys->get()[i] + ys->get()[i + 1]));
        const std::pair<int, int> key{static_cast<int>(std::lround(m.x() * 10.f)), static_cast<int>(std::lround(m.y() * 10.f))};
        if (not doorway_seeded_.contains(key) and core_->hypothesise_place(room, m))
        {
            doorway_seeded_.insert(key);
            std::print("door_concept: [look] the outline of '{}' hypothesises a door at ({:.2f},{:.2f})\n", room, m.x(), m.y());
        }
    }
}

void SpecificWorker::publish_door_questions(bool open)
{
    const std::string state = open ? "open" : "settled";
    if (door_questions_room_ == room_node_id_ and door_questions_state_ == state and G->get_node("door_questions").has_value())
        return;
    auto node = G->get_node("door_questions");
    if (not node.has_value())
    {
        DSR::Node n;
        n.type("metaconcept");
        n.name("door_questions");
        G->add_or_modify_attrib_local<object_subtype_att>(n, std::string("door_questions"));
        G->add_or_modify_attrib_local<state_att>(n, state);
        G->add_or_modify_attrib_local<parent_att>(n, room_node_id_);
        G->add_or_modify_attrib_local<level_att>(n, 4);
        G->add_or_modify_attrib_local<pos_x_att>(n, 360.f);
        G->add_or_modify_attrib_local<pos_y_att>(n, 240.f);
        if (not G->insert_node(n).has_value())
            return;
    }
    else
    {
        G->add_or_modify_attrib_local<state_att>(node.value(), state);
        G->add_or_modify_attrib_local<parent_att>(node.value(), room_node_id_);
        if (not G->update_node(node.value()))
            return;
    }
    door_questions_room_ = room_node_id_;
    door_questions_state_ = state;
    std::print("door_concept: [look] door questions of room node {}: {}\n", room_node_id_, state);
}

// The door carried across a room switch becomes the new room's door: its instance rebuilt against the room we are in,
// the leaf it remembers from the crossing, and the passage anchor relinked to it. Called by release_room, and LATE by
// step_room_following when the crossed door was still live in the room left behind at the switch (carry_pending_room_).
void SpecificWorker::install_carried_door(std::uint64_t new_room, std::uint64_t adopt_mirror,
                                          const std::optional<EntryMirror>& adopted_from)
{
    decision_log_.record(rc::door::DoorDecisionKind::CarryInstall, adopt_mirror,
                       adopted_from.has_value() ? adopted_from->name : std::string{}, double(new_room),
                       adopted_from.has_value() and adopted_from->has_leaf ? 1.0 : 0.0);
    // A door recreated just above was inserted while room_node_id_ still named the room LEFT: our own node-added slot
    // already built an instance for it against that (deleted) room, which reads its RT as (0,0) and makes the
    // adoption below see "already exists" and skip (live try25: no leaf memory, the door lost, a phantom picked
    // instead). Rebuild it against the room we are in.
    if (adopt_mirror != 0 and fitter_->instances().contains(adopt_mirror))
        fitter_->forget_node(adopt_mirror);
    if (adopt_mirror != 0)
        if (const auto n = G->get_node(adopt_mirror); n.has_value() and fitter_->ensure_instance(n.value(), room_node_id_))
        {
            std::print("door_concept: [room] the entry mirror {} is now this room's door (the crossed door, seen from "
                       "inside)\n", n->name());
            const auto room_n = G->get_node(new_room);
            if (adopted_from.has_value() and adopted_from->has_leaf and room_n.has_value())
                if (auto it = fitter_->instances().find(adopt_mirror); it != fitter_->instances().end())
                    if (const auto Tm = inner_eigen_->get_transformation_matrix(room_n->name(), n->name(), 0); Tm.has_value())
                    {
                        auto& dst = it->second;
                        const auto& em = *adopted_from;
                        const Eigen::Matrix2f R = Tm->rotation().topLeftCorner<2, 2>().cast<float>();
                        const Eigen::Vector2f o = Tm->translation().head<2>().cast<float>();
                        dst.leaf_side_hint = std::make_pair(Eigen::Vector2f(R * em.hinge_local + o),
                                                            Eigen::Vector2f(R * em.open_local));
                        // the swing, frame-free: the room entered is on the other side of the same opening
                        if (em.swing_into_source != 0.f) dst.leaf_swing_hint = -em.swing_into_source;
                        dst.phi_est   = em.phi_est;
                        dst.phi_sigma = em.phi_sigma;
                        dst.hinge_llr = em.hinge_llr;   // the hinge hint is the source's MAP jamb; this is how sure it was
                        dst.swing_llr = em.swing_llr;   // Task 13: the swing hint is the source's MAP side; likewise
                        dst.phi_curve = em.phi_curve;
                        dst.phi_last_t = std::chrono::steady_clock::now();
                        // The robot's body just went through the aperture: an observation that it was passable, not
                        // merely our own request.
                        dst.phi_from_command = false;
                        // ★ AND IT IS A CONFIRMED DOOR, so it is FITTED. process_door_node skips an instance with no
                        //   fresh detection and fewer than 5 matched frames — from this side an open door gives neither.
                        dst.matched_frames = em.matched_frames;
                        std::print("door_concept: [room] {} remembers its leaf from the crossing: phi={:.0f} deg "
                                   "sigma={:.0f} deg, curve {} pts\n", n->name(), dst.phi_est * 57.2958f,
                                   dst.phi_sigma * 57.2958f, dst.phi_curve.size());
                    }
            // ★Task 9 — THE CROSSED DOOR IS BORN IN THE NEW ROOM CARRYING ITS EVIDENCE PLUS THE CROSSING (gold12: door_1 was re-made at
            //   BirthLogodds 1.0, forgetting its L = +1.83 and the fact that the robot's body had just passed through it, and died 5 s later).
            //   belief = carried_belief(source face's row, crossing_logodds): carried = the face's L_evidence, crossing = ln(CrossPassablePrior /
            //   CrossLeak) nats (door_leaf_visibility.h), an EMPTY ledger (views are per room), prior entered by the first update. A face never
            //   known (no existence_L) carries nothing: the crossing stands alone. The door's own door_open_prob is NOT read (circular). The
            //   exit fact backs the door (backed_faces), so its role is BeingCrossed and no view can delete it. The row is upserted in the
            //   new room's place table, so a restore of this room finds it.
            if (adopted_from.has_value())
                if (auto it = fitter_->instances().find(adopt_mirror); it != fitter_->instances().end())
                {
                    auto& dst = it->second;
                    const float dLx = rc::door::crossing_logodds(cfg_.exist_cross_passable_prior, cfg_.exist_cross_leak);
                    rc::door::core::PlaceRow src;
                    if (adopted_from->existence_L.has_value()) { src.L_evidence = *adopted_from->existence_L; src.physical = adopted_from->existence_physical; }
                    dst.belief = rc::door::core::carried_belief(adopted_from->existence_L.has_value() ? &src : nullptr, dLx, {}, cfg_.exist_lookalike_prob);
                    // DR1: the carried evidence and the crossing are evidence of NOW: they date the row the mirror's memory is written as
                    dst.last_evidence_wall_ms = static_cast<std::int64_t>(rc::provenance::now_ms());
                    carried_crossing_ = CarriedCrossing{.door_id = adopt_mirror, .room_id = new_room, .source_name = adopted_from->name, .source_room = entered_from_name_};
                    if (core_ and room_n.has_value())
                    {
                        const auto& ms = dst.model.state();
                        rc::door::core::PlaceRow row;
                        row.room = room_n->name(); row.name = n->name();
                        row.xy = Eigen::Vector2f(ms.ap_cx, ms.ap_cy);
                        row.cov = Eigen::Matrix2f::Identity() * cfg_.tracker_detection_noise_m * cfg_.tracker_detection_noise_m;
                        row.yaw = ms.ap_yaw; row.width = ms.w; row.height = ms.h; row.depth = ms.thickness;
                        row.L_evidence = dst.belief.memory_evidence();   // DR1: the crossing is the latch, not part of the memory
                        row.physical = dst.belief.memory_physical();
                        row.crossed = dst.belief.crossed;
                        row.last_seen_wall_ms = static_cast<std::int64_t>(rc::provenance::now_ms());
                        core_->places().upsert(std::move(row));
                    }
                    std::print("door_concept: [room] {} is born in this room carrying the crossed face's evidence: carried {:.2f}{} + crossing {:.2f} "
                               "(prior {:.2f}, leak {:.2f}) -> L {:.2f}\n", n->name(), dst.belief.L_evidence() - dst.belief.crossing,
                               adopted_from->existence_L.has_value() ? "" : " (face never known)", dLx, cfg_.exist_cross_passable_prior,
                               cfg_.exist_cross_leak, dst.belief.L());
                }
        }
    // ★ THE PASSAGE ANCHOR IS NOT A DOOR OF EITHER ROOM. It hangs from the robot, so nothing above touched it; the
    //   one thing the room switch owes it (during approach/open, and since Task 12 Fix E during the cross as well) is its
    //   ORIGINAL: when the door carried across is the anchored one (same source node, or the name the anchored node
    //   wore — a name is never recycled, so it names that node, not a doorway), the anchor now names that door.
    if (passage_anchor_.has_value() and adopt_mirror != 0 and adopted_from.has_value()
        and (adopted_from->source_id == passage_anchor_->door_id or adopted_from->name == passage_anchor_->door_name))
        relink_passage_anchor(adopt_mirror, "room switch: the crossed door, re-identified in the new room");
}


// Put the door on the 2-D graph canvas NEXT TO ITS ACTUAL RT PARENT, and keep it there when the parent
// changes. ★The canvas is a picture of the structure, so it must be anchored to the same node the
// structure is: this used to place every door relative to the ROOM while the RT edge came from a WALL,
// which drew the door floating beside the room with its single edge disappearing off-screen toward a
// wall somewhere else in the layout. It reads as "the door is not connected to the room" — and the only
// way to find out otherwise is to trace the RT chain by hand, which nobody should have to do to trust a
// diagram. No-op unless the anchor actually changed, so it costs one attribute read per cycle.
void SpecificWorker::place_door_on_canvas(const DSR::Node& node, rc::DoorInstance& inst)
{
    if (not G) return;
    // The RT parent, as the graph states it — not as we remember it.
    std::uint64_t anchor = 0;
    for (const auto& e : G->get_edges_to_id(node.id()))
        if (e.type() == "RT") { anchor = e.from(); break; }
    if (anchor == 0)
        anchor = room_node_id_;            // pre-wall: a door is born hanging from the room
    if (anchor == 0 or anchor == inst.canvas_anchor_id)
        return;

    float px = 200.f, py = 200.f;
    if (const auto an = G->get_node(anchor); an.has_value())
    {
        px = G->get_attrib_by_name<pos_x_att>(an.value()).value_or(200.f);
        py = G->get_attrib_by_name<pos_y_att>(an.value()).value_or(200.f);
    }
    auto n_mut = node;
    G->add_or_modify_attrib_local<pos_x_att>(n_mut, px + 90.f);
    G->add_or_modify_attrib_local<pos_y_att>(n_mut, py + 60.f);
    G->update_node(n_mut);
    inst.canvas_anchor_id = anchor;
    trigger_graph_layout_twopi();
}


// ─── door --[transitable]--> door ────────────────────────────────────────────────────────────────
//
// A SELF-EDGE on the door's own node, present exactly while this agent believes the robot can get
// through. It exists so a consumer can ask the GRAPH whether a doorway is passable instead of fetching
// the door's geometry, the leaf angle and the robot's own width and re-deriving the answer — which is
// three transforms and a model each, and three chances to derive it differently from us.
//
// ★WHY A SELF-EDGE AND NOT AN ATTRIBUTE. An attribute would ride on `update_node`, which is a WHOLE-NODE
// REPLACE on both sync engines: any writer refreshing this node from a stale copy silently reverts — or
// destroys — a flag another writer had just set. That is the same reasoning that put the affordance
// protocol's execution claim on an edge rather than on the affordance node, and it applies here for the
// same mechanical reason. An edge is its own object with its own key, so asserting and retracting it
// cannot race the door's per-cycle geometry republish.
//
// ★"transitable", NOT "open". The belief is P(clear span >= THIS ROBOT'S passage width), so the edge says
// "this body fits", not "the leaf has moved". A door ajar by 20 cm is open and not transitable. Naming it
// after the quantity actually computed is what stops a consumer reading it as a claim about the mechanism.
//
// ★UNMEASURED HOLDS. p_open_known == false means nothing measured the aperture this cycle — a different
// fact from "measured, and it is shut", and the two must not share a code path. Neither streak advances
// and the edge is left exactly as it is. Today's sentinel work is the same lesson from the other end:
// door_open_prob publishes -1 for NOT MEASURED precisely because 0 is a real answer ("believed shut"),
// and an absence encoded as a legitimate value is indistinguishable from that value.
void SpecificWorker::step_transitable_edge(rc::DoorInstance& inst, const rc::door::InteractionState& st)
{
    if (not G)
        return;
    const auto& pg = cfg_.pragmatic;

    // HOLD on an unmeasured cycle — see the header comment. Not a gate on the belief: a gate on whether
    // there IS one this cycle.
    if (not st.p_open_known)
        return;

    // Inside the Schmitt band NEITHER streak grows, so a probability hovering at the boundary holds
    // whatever was last decided rather than flapping a public edge at the compute rate.
    // ★NO ASSERTION ON PREDICTION ALONE (tourP8 D5): the streak toward asserting advances only on a cycle a leaf /
    //  aperture likelihood contributed to (phi_measured); the command anticipation is a prior, not evidence.
    rc::door::TransitableStreaks sk{inst.transitable_streak, inst.not_transitable_streak};
    const auto dec = rc::door::transitable_step(sk, inst.transitable_asserted, st.p_open, inst.phi_measured,
                                                pg.transitable_prob, pg.not_transitable_prob,
                                                pg.transitable_stable_cycles);
    inst.transitable_streak     = sk.yes;
    inst.not_transitable_streak = sk.no;

    if (dec.assert_now)
    {
        auto edge = DSR::Edge::create<transitable_edge_type>(inst.node_id, inst.node_id);
        if (G->insert_or_assign_edge(edge))
        {
            inst.transitable_asserted = true;
            std::print("door_concept: [transitable] {} ASSERTED — P(passable)={:.3f} held {} measured "
                       "cycles (clear span {:.2f} m at phi={:.1f} deg vs {:.2f} m of body)\n",
                       inst.node_name, st.p_open, inst.transitable_streak, st.clear_width_m,
                       st.phi_rad * 180.0f / static_cast<float>(M_PI),
                       pg.robot_passage_width_m + pg.passage_margin_m);
        }
        else
            std::print("door_concept: [transitable] {} could NOT assert the edge (node {} missing?)\n",
                       inst.node_name, inst.node_id);
    }
    else if (dec.retract_now)
    {
        G->delete_edge(inst.node_id, inst.node_id, "transitable");
        inst.transitable_asserted = false;
        std::print("door_concept: [transitable] {} RETRACTED — P(passable)={:.3f} held {} measured "
                   "cycles below {:.2f} (clear span {:.2f} m at phi={:.1f} deg)\n",
                   inst.node_name, st.p_open, inst.not_transitable_streak, pg.not_transitable_prob,
                   st.clear_width_m, st.phi_rad * 180.0f / static_cast<float>(M_PI));
    }
}

// ─── DSR helpers ─────────────────────────────────────────────────────────────


void SpecificWorker::trigger_graph_layout_twopi()
{
    // SHARED (common/graph_layout) — pure viewer plumbing. See the header for why the layout runs twice.
    rc::gui::trigger_layout_twopi(graph_viewers);
}
// ─── DSR signal slots ────────────────────────────────────────────────────────

void SpecificWorker::modify_node_slot(std::uint64_t id, const std::string& type)
{
    // Doors are generic `object` nodes named "door_*" (schema migration).
    if (type != "object")
        return;

    const auto node_opt = G->get_node(id);
    if (not node_opt.has_value())
        return;
    if (not node_opt.value().name().starts_with("door"))
        return;
    if (rc::room::is_proto_mirror(*G, node_opt.value()))
        return;   // an entry mirror under a proto-room — never a fitted instance (see step_entry_mirrors)
    if (rc::interaction::is_anchor(*G, node_opt.value()))
        return;   // `door_N@robot`: the passage door's robot-relative copy, never a fitted instance
    if (held_doors_.contains(id))
        return;   // a door of the room left behind: HELD there, not this room's (try106: re-adopted against the wrong room)

    input_snapshot_.on_door_upserted(*G, inner_eigen_.get(), node_opt.value());   // recorded if FOREIGN (latch)
    fitter_->ensure_instance(node_opt.value(), room_node_id_);
}

// Poll the controller-owned protocol flags once per cycle. This REPLACES the update_node_attr_signal
// subscription (see the connect block in initialize() for the starvation it caused). Both things it did are
// pure reads of the CURRENT graph state, so polling gives the same answer — a controller claim or completion
// simply lands on the next cycle instead of within the emitting DDS callback.
//
// Cost is bounded by OUR instance count (typically 1–3), not by the graph's global write rate, which is the
// whole point: the old path did work proportional to what every other agent was writing.
void SpecificWorker::poll_affordance_protocol()
{
    if (not fitter_ or not G)
        return;   // may be called before the fit core exists — the guard every graph reader here needs
    // SHARED (common/object_affordance): see rc::poll_protocol for why this is POLLED and not driven by
    // update_node_attr_signal, and for what happened to the one agent that had neither.
    rc::poll_protocol(fitter_->instances(), *G);
}
void SpecificWorker::del_node_slot(std::uint64_t id)
{
    input_snapshot_.on_node_deleted(id);   // recorded if FOREIGN (latch); delivered in the next cycle's input
    for (auto& [nm, e] : looks_)
        if (e.aff.node_id() == id)
        {
            e.aff.on_node_deleted(id);
            decision_log_.record(rc::door::DoorDecisionKind::LookDrop, 0, nm, 0, 0, 0, 0, "node deleted by another agent");
        }
    // Notify affordance in case its own DSR node was deleted externally
    for (auto& [door_id, inst] : fitter_->instances())
    {
        if (inst.affordance.node_id() == id)
            inst.affordance.on_node_deleted(id);
        // The three pragmatic siblings, same reason: a node deleted by anybody else (the startup sweep,
        // an operator, the LTSM let-go rule) must leave this agent believing it is absent, or update()
        // keeps refreshing an id that is gone and the affordance is never re-offered.
        inst.aff_approach.on_node_deleted(id);
        inst.aff_open.on_node_deleted(id);
        inst.aff_cross.on_node_deleted(id);
        inst.aff_close.on_node_deleted(id);
        // Decision log: an affordance node deleted by somebody else is a withdrawal the producer now believes in.
        log_affordance_transitions(inst, "approach", inst.aff_approach);
        log_affordance_transitions(inst, "open", inst.aff_open);
        log_affordance_transitions(inst, "cross", inst.aff_cross);
        log_affordance_transitions(inst, "close", inst.aff_close);
        log_epistemic_transition(inst);
    }

    if (auto it = fitter_->instances().find(id); it != fitter_->instances().end())
    {
        // ★ THE DOOR'S AFFORDANCES GO WITH IT. They are not RT children (nobody else's sweep reaches them), so a door
        //   deleted by another agent — ltsm evicting the room it was in (2026-10-12, live: aff_door_19, _approach,
        //   _cross left floating after room_1 was removed) — left them in the graph with nothing alive behind them.
        log_instance_teardown(it->second, "node deleted by another agent");
        it->second.affordance.remove();
        it->second.aff_approach.remove();
        it->second.aff_open.remove();
        it->second.aff_cross.remove();
        it->second.aff_close.remove();
        std::print("door_concept: node {} removed from DSR, destroying instance and its affordances\n", id);
        // ★WRITE DOWN WHAT IT WAS, NOW (tourP4, 2026-10-20). An instance still in the map here was deleted by SOMEBODY
        //  ELSE — our own removals (retire_instance) forget the instance before deleting the node. The usual somebody is
        //  ltsm evicting the room we are leaving, and it does so BEFORE `current` reaches us, so release_room's
        //  remember_live_identities found 0 instances and the fitted doors' pose rows were never written: on re-entry
        //  every row of room_1 was identity-only and nothing could be restored. room_node_id_ is still that room here
        //  (or its name is cached), so the row lands under the right room.
        if (it->second.ai2_initialized and not it->second.is_bearing_hypothesis)
            upsert_identity(identity_of(it->second), it->second.model.state().w, identity_weight(it->second));
        memory_published_.erase(id);
        fitter_->instances().erase(it);
        if (const auto m = door_memo_.find(id); m != door_memo_.end())
        {
            lost_doors_.push_back(std::move(m->second));
            door_memo_.erase(m);
        }
    }
    // A door HELD in the room left behind, deleted now with that room: lost, and carried across by step_room_following
    // if it is the one the robot just went through.
    if (held_doors_.erase(id) > 0)
        if (const auto m = door_memo_.find(id); m != door_memo_.end())
        {
            lost_doors_.push_back(std::move(m->second));
            door_memo_.erase(m);
        }
}

// ─── Lifecycle stubs ─────────────────────────────────────────────────────────

void SpecificWorker::emergency()
{
    std::print("door_concept: emergency()\n");
}

void SpecificWorker::restore()
{
    std::print("door_concept: restore()\n");
}

int SpecificWorker::startup_check()
{
    std::print("door_concept: startup_check()\n");
    return 0;
}





// ─── Doors carried across a room change ─────────────────────────────────────────────────────────────────────
void SpecificWorker::remember_door(const rc::DoorInstance& inst)
{
    if (not G or not inner_eigen_ or not inst.ai2_initialized or inst.is_bearing_hypothesis) return;
    const auto node = G->get_node(inst.node_id);
    const auto room = G->get_node(room_node_id_);
    const auto roots = G->get_nodes_by_type("root");
    if (not node.has_value() or not room.has_value() or roots.empty()) return;
    const auto Tr = inner_eigen_->get_transformation_matrix(room->name(), node->name(), 0);
    const auto Tw = inner_eigen_->get_transformation_matrix(roots.front().name(), node->name(), 0);
    if (not Tr.has_value() or not Tw.has_value()) return;
    EntryMirror em;
    const Eigen::Matrix2f R = Tr->rotation().topLeftCorner<2, 2>().cast<float>();
    const Eigen::Vector2f o = Tr->translation().head<2>().cast<float>();
    em.has_leaf       = true;
    em.hinge_local    = R.transpose() * (inst.leaf_pose.hinge_xy - o);
    em.open_local     = R.transpose() * (inst.leaf.swing * inst.aperture.across_u());
    em.swing_into_source = inst.leaf.swing >= 0.f ? 1.f : -1.f;
    em.phi_est        = inst.phi_est;
    em.phi_sigma      = inst.phi_sigma;
    em.hinge_llr      = inst.hinge_llr;
    em.swing_llr      = inst.swing_llr;
    em.phi_curve      = inst.phi_curve;
    em.matched_frames = inst.matched_frames;
    em.existence_L = inst.belief.L_evidence();   // Task 8
    em.existence_physical = float(inst.belief.Sp());
    em.T_root_door    = Eigen::Affine3d(Tw->matrix());
    em.width  = G->get_attrib_by_name<width_m_att>(node.value()).value_or(cfg_.door_prior_w_m);
    em.depth  = G->get_attrib_by_name<depth_m_att>(node.value()).value_or(cfg_.door_thickness_m);
    em.height = G->get_attrib_by_name<height_m_att>(node.value()).value_or(cfg_.door_prior_h_m);
    if (const auto v = G->get_attrib_by_name<door_open_prob_att>(node.value()); v.has_value()) em.open_prob = v.value();
    if (const auto v = G->get_attrib_by_name<door_phi_rad_att>(node.value()); v.has_value())   em.phi_rad = v.value();
    em.name = node->name();
    em.room = current_room_name();   // DN1: the face's room, the key (with its name) of memory's passage
    for (const auto& r : G->get_nodes_by_type("room"))
        if (r.id() != room_node_id_)
            if (const auto Tx = inner_eigen_->get_transformation_matrix(r.name(), node->name(), 0);
                Tx.has_value() and Tx->matrix().allFinite())
                em.T_in_room[r.id()] = Eigen::Affine3d(Tx->matrix());
    door_memo_[inst.node_id] = std::move(em);
}

std::optional<std::pair<std::uint64_t, SpecificWorker::EntryMirror>> SpecificWorker::recreate_lost_door(std::uint64_t new_room)
{
    if (lost_doors_.empty() or not inner_eigen_ or not scene_graph_ or not door_names_ready()) return std::nullopt;
    const auto room = G->get_node(new_room);
    const auto roots = G->get_nodes_by_type("root");
    if (not room.has_value() or roots.empty()) return std::nullopt;
    const auto Trb = inner_eigen_->get_transformation_matrix(roots.front().name(), "body", 0);
    const auto Tnr = inner_eigen_->get_transformation_matrix(room->name(), roots.front().name(), 0);
    if (not Trb.has_value() or not Tnr.has_value()) return std::nullopt;
    const Eigen::Vector2d robot = Trb->translation().head<2>();
    const auto best = std::ranges::min_element(lost_doors_, {}, [&](const EntryMirror& m)
                                               { return (m.T_root_door.translation().head<2>() - robot).norm(); });
    // Prefer the pose measured directly in this room while the door still lived; the root route is stale by however
    // far the robot drove between the crossing and the eviction.
    const auto direct = best->T_in_room.find(new_room);
    const Eigen::Affine3d T = direct != best->T_in_room.end() ? direct->second
                                                              : Eigen::Affine3d(Tnr->matrix()) * best->T_root_door;
    std::print("door_concept: [room] recreating '{}' from its pose {} \n", best->name,
               direct != best->T_in_room.end() ? "measured in this room before it was deleted" : "via root (fallback)");
    // A room just born has no valid robot↔room link yet (room_concept retires it at a birth): its chain can resolve to
    // garbage (live try35: t = (3.7e13, 5.2e12) m). A door recreated there would be wrong for ever — refuse it; the
    // next room change, or the tracker, will bring the door back from evidence.
    if (not T.matrix().allFinite() or T.translation().head<2>().norm() > 1.0e3)
    {
        std::print("door_concept: [room] NOT recreating '{}' in '{}': the room<-root transform is not valid yet "
                   "(|t| = {:.3g} m)\n", best->name, room->name(), T.translation().head<2>().norm());
        return std::nullopt;
    }
    const Eigen::Matrix3d R = T.rotation();
    const Eigen::Vector3f euler(static_cast<float>(std::atan2(-R(1, 2), R(2, 2))),
                                static_cast<float>(std::asin(std::clamp(R(0, 2), -1.0, 1.0))),
                                static_cast<float>(std::atan2(-R(0, 1), R(0, 0))));
    // DN1: the face of this room asks for memory's name of it, as an entry mirror does; with no passage in memory it asks for the
    // crossed face's own name (that face is gone, so the hole keeps one name, as before DN1).
    const auto topo = read_topology();
    const auto plan = rc::door::facename::mirror_name_plan(topo.has_value() ? &*topo : nullptr, room->name(), best->room, best->name,
                                                           live_door_names());
    const auto counter_before = next_door_index_;
    const auto id = scene_graph_->create_door_copy(room.value(), best->width, best->depth, best->height, best->open_prob,
                                                   best->phi_rad, T.translation().cast<float>(), euler, next_door_index_,
                                                   std::format("'{}' (deleted with the room left behind)", best->name),
                                                   plan.preferred);
    persist_door_counter(counter_before);
    if (id == 0) return std::nullopt;
    note_face_name(id, plan, room->name());
    std::print("door_concept: [room] recreated the door just crossed ('{}', {:.2f} m from the robot) in '{}'\n",
               best->name, (best->T_root_door.translation().head<2>() - robot).norm(), room->name());
    return std::make_pair(id, *best);
}
