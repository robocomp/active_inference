// door_concept dashboard and probes: window geometry, belief strip/inspector/monitor refresh, actuation UI, and detection probes.
#include "specificworker.h"
#include "door_dof.h"
#include "../../common/room_resolve/room_resolve.h"
#include "../../common/detect_probe/detect_probe.h"
#include "../../common/dashboard/belief_certainty.h"
#include <QByteArray>
#include <QComboBox>
#include <QLabel>
#include <QPushButton>
#include <QSettings>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <format>
#include <vector>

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
            r.p_exists = inst.belief.p();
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

        // Normalised contribution of each likelihood channel (LiDAR SDF, semantic mask, RGB edge) to the
        // winning phi hypothesis. All zero means nothing measured phi this cycle.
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
        {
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

// Detector truth table (rc::probe): one row per cycle per live door with observer pose (rx, ry, rtheta),
// door projection, and detector outcome, so offline envelope fits can deduplicate repeated static viewpoints.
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
        // Per-cycle trial outcome: true iff a mask arrived this cycle (not a latched alive flag).
        row.fired = (inst.frames_since_detection == 0);
        row.conf  = row.fired ? inst.last_mask_confidence : 0.0f;
        row.n_my = n_my; row.n_all = n_all;
        // What ELSE the detector called the thing at this place. A door named `wall` is the detector
        // AGREEING that something is there and misnaming it — the worst case to charge as absence.
        row.sibling = rc::probe::nearest_other_label(pkt, "door", {st.cx, st.cy});
        rc::probe::append(detect_probe_csv_, row);
    }
}

// SHADOW-MODE birth/death recorder — CONCEPT_AGENT_LIFECYCLE.md §4.2, theory in MODEL_HISTORY.md §4.
// RECORDS ONLY; it can never alter a birth or a removal. NOTE: door has a silhouette channel, so p_detect is the real thing.
void SpecificWorker::log_phantom_event(std::string_view event, std::uint64_t id, std::string_view name,
                                       float x, float y, const rc::DoorInstance* inst, std::string_view note)
{
    if (not phantom_log_.is_open())
        return;
    rc::history::PhantomEvent e;
    e.event = event; e.id = id; e.name = name; e.x = x; e.y = y; e.note = note;
    // Observer pose -> view bearing (common/phantom_log/observer_pose.h): classifier false alarms depend on
    // viewpoint, so the field is keyed on (world cell x bearing).
    rc::history::note_observer(e, *G, inner_eigen_.get(), x, y);
    if (inst)
    {
        e.age_cycles    = inst->processed_cycles;
        e.p_detect      = std::isfinite(inst->exist_trace.zed_q) ? inst->exist_trace.zed_q : 0.0f;   // the ZED model's q of the last update

        e.exist_logodds = inst->belief.L();
    }
    phantom_log_.write(e);
}
