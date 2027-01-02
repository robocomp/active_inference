// door_concept SpecificWorker core: lifecycle, startup initialize(), main compute(), room geometry, and DSR slots.
#include "specificworker.h"
#include "specificworker_internal.h"
#include "door_card.h"
#include "../../common/config_report/config_read.h"
#include "../../common/room_resolve/room_resolve.h"
#include "../../common/room_transition/startup_recall.h"
#include "../../common/detectability/detectability.h"
#include "../../common/diag_log/rotating_csv.h"
#include "../../common/birth_surprise/residual_field_reader.h"
#include "../../common/exclusion/exclusion.h"
#include "../../common/nbv/graph_obstacles.h"
#include "../../common/perception_card/card_io.h"
#include "../../common/graph_provenance/creation_stamp.h"
#include <opencv2/core/utility.hpp>
#include <QComboBox>
#include <QFont>
#include <QFontMetrics>
#include <QHBoxLayout>
#include <QLabel>
#include <QPushButton>
#include <QVBoxLayout>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <print>
#include <ranges>
#include <sstream>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>
#include <dsr/api/dsr_api.h>

namespace {
// Tracker lifecycle event log (etc/door_events.csv) — makes birth/merge/prune/suppress visible so the
// "create then remove" churn can be diagnosed from a file, not stdout. seq gives ordering.
rc::door::DoorDecisionLog* g_decisions = nullptr;   // the worker's decision log while enabled (set in initialize())
}  // namespace

namespace rc::door_worker_detail {
void log_tracker_event(const char* ev, std::uint64_t id, float x, float y, const std::string& note,
                       const std::string& name)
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
}  // namespace rc::door_worker_detail

using namespace rc::door_worker_detail;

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

// Disconnect DSR signals before teardown: cleanup_owned_nodes() calls delete_node() on the main thread,
    // where Qt Auto connections resolve to Direct and del_node_slot would re-enter synchronously during
    // destruction. Drop inner_eigen_ while G is still alive to unsubscribe its internal signals cleanly.
    if (G)
        disconnect(G.get(), nullptr, this, nullptr);

    save_window_settings();
    save_dashboard_geometry();
    save_strip_geometry();       // …nor is the compact belief strip   // the standalone dashboard is not in `windows`, so save it explicitly

    cleanup_owned_nodes();

    // Persist learned identity/change hazard state on graceful exit (SIGKILL loses them).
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

    // Shared exit sequence (common/agent_exit): runs request_shutdown() then G->reset().
    rc::agent::terminal_exit([this] { request_shutdown(); },
                             [this] { if (G) G->reset(); });
}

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
    // Development instrument recording anchor cycles (DoorConcept.AnchorFrameRecord, default off).
    if (cfg_.anchor_frame_record and not anchor_frames_.open("etc/anchor_frames.bin"))
        std::print("door_concept: [anchor] could NOT open etc/anchor_frames.bin — the anchor's frame record is off this run\n");
    GenericWorker::initialize();

    // Run OpenCV single-threaded so its worker pool does not spin-wait between small single-frame calls.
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

    // Shared presence protocol (common/concept_presence) owns the state transitions and gate state;
    // the callbacks below supply this agent's seams.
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

    // Build DoorCore before DoorFitter: the fit lives in core_ and DoorFitter shares its fit state and room polygon.
    // Core reads DoorCycleInput snapshots; its decisions route through log_tracker_event.
    input_snapshot_.enable_for_core(static_cast<std::uint32_t>(agent_id));
    core_ = std::make_unique<rc::door::core::DoorCore>(rc::door::core::DoorCoreConfig{cfg_});
    // Existence model tables: per-camera detector rates and decision costs are fixed for the session
    // (refit offline). Absent files fall back to compiled defaults / no-sample prior.
    {
        // Existence.OneModel uses the fitted detector table when present; flag-off keeps reading etc/door_detectors.csv.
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
                // Per-view rows for offline detector envelope fitting (tools/fit_detector_envelopes.py).
                static std::ofstream v_csv = []{ std::ofstream f; rc::diag::open_rotating(f, "etc/door_views_log.csv");
                                                 f << rc::door::core::kViewsCsvHeader; return f; }();
                if (v_csv) { v_csv << r.line; v_csv.flush(); }
            }
            else if (r.stream == "leaf_swing_views.csv")
            {
                // Per-view swing evidence (rc::door::core::kSwingViewsCsvHeader).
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

    // Subscribe to graph signals only after fitter_ exists and the startup stale-sweep has run.
    // Cross-thread Auto resolves to Queued (never add DirectConnection).
    // Do NOT connect update_node_attr_signal: it fires on every attribute write in the shared graph,
    // queuing enough events under peer churn to starve compute() and SIGINT handling on the main thread.
    // Affordance protocol flags are polled once per cycle in poll_affordance_protocol().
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
    // Detector envelope shared between the NBV planner and absence weighting.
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
    // Input recording: record the learned registration path and initial room (door names come from ltsm, so no identity CSV).
    input_snapshot_.on_identity_load("", "etc/door_world_registration.csv",
        room_node_id_ != 0 ? std::optional<std::uint64_t>{room_node_id_} : std::nullopt,
        room_node_id_ != 0 ? rc::room::name_of(*G, room_node_id_) : std::string{});
    door_registration_.load("etc/door_world_registration.csv");   // solved per request, per room

    // Camera intrinsics and mount are read per cycle in scene_sensor() (rc::nbv::sensor_from_graph), not cached
    // here: zed intrinsics arrive from robot_concept after startup, and reading early leaves vfov = 0.

    // Stale affordance nodes are swept on entering Operating (presence hook) and on shutdown — see
    // remove_stale_affordance_nodes(), keyed on the parent object type (robust to node-name renames).

    // Door names come from ltsm's remembered_door notes; the name counter and change hazard come from ltsm_topology.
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


        // Belief inspector: per-DOF posterior sigma, correlation heatmap, and phi evidence bars.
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
            // Toggle the dashboard window; treat a minimised window as hidden so one click restores it.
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

        // Door actuation UI (RoboCompDoorControl): acts on the nearest believed door, enabled only when
        // getCapabilities() reports canActuate=true. Picker selects an advertised provider id or "(by place)".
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

        // Strip buttons and the `open` affordance share request_door_actuation() for uniform frame resolution,
        // provider selection, registration updates, and phi anticipation.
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

    // Publish effective config at the end of initialize() so all readers (including presence_protocol_)
    // have registered their keys before declare_complete() runs the unread-key check.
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
        for (const auto& n : G->get_nodes_info_by_type(type))
            if (rc::door::core::created_by(n.id(), static_cast<std::uint32_t>(agent_id)))
                ids.push_back(n.id());
    std::ranges::sort(ids);
    return ids;
}

void SpecificWorker::compute()
{
    const rc::door::CycleCost::Scope cycle_cost(cost_, rc::door::CycleCost::Total);
    std::optional<rc::door::CycleCost::Scope> pre_cost(std::in_place, cost_, rc::door::CycleCost::Pre);   // PF3: until the core step
    invalidate_scene();
    // Input recording: every delete this cycle causes is OURS (input_latch.h — what tells it from another agent's).
    const auto self_scope = input_snapshot_.self_scope();
    // Mutual-exclusion claims are computed once per cycle by DoorCore from the snapshot below.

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

    // Run outside the fit loop: pragmatic offers must update every cycle (holding on unmeasured cycles and
    // withdrawing only on measured ones) rather than skipping when a fit bails early.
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

void SpecificWorker::load_config(const ConfigLoader& cfg)
{
    cfg_ = rc::load_door_config(cfg);
}

// Place the door on the 2-D graph canvas next to its current RT parent (re-anchoring when it moves from
// room to wall). No-op unless the anchor id changed.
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

void SpecificWorker::trigger_graph_layout_twopi()
{
    // SHARED (common/graph_layout) — pure viewer plumbing. See the header for why the layout runs twice.
    rc::gui::trigger_layout_twopi(graph_viewers);
}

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
        return;   // held in the room left behind; do not re-adopt into the current room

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
        // Remove the door's affordances with it (they are not RT children, so external deletion leaves them orphaned).
        log_instance_teardown(it->second, "node deleted by another agent");
        it->second.affordance.remove();
        it->second.aff_approach.remove();
        it->second.aff_open.remove();
        it->second.aff_cross.remove();
        it->second.aff_close.remove();
        std::print("door_concept: node {} removed from DSR, destroying instance and its affordances\n", id);
        // Save the identity row now when deleted externally (e.g. ltsm room eviction arriving before `current`
        // moves), while room_node_id_ / room_name_cache_ still names the room it belonged to.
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
