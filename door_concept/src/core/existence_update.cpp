// existence_update.cpp — see existence_update.h.
#include "existence_update.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>

#include "../door_geometry.h"
#include "../door_model.h"
#include "../door_phi_posterior.h"   // door_wall_extent: the wall segment that carries the aperture (the extent prior)
#include <tuple>
#include "../../../common/contour_edge/contour_edge_project.h"
#include "../door_frame_evidence.h"
#include "frame_depth_model.h"
#include "../door_identity_table.h"

namespace rc::door::core
{
namespace
{
// Is a detection of this camera from an inadmissible frame inside the place's association gate?
bool inadmissible_near(std::span<const FrameDetection> dets, int sensor, const Vec2f& xy, float var, const rc::DoorConfig& cfg)
{
    if (cfg.exist_one_model)
    {   // the detections arrive already weighted by this place's responsibility (no gate): the frame is no trial when what this place
        // explains of the camera's masks comes mostly from frames the fit would refuse (a comparison of two sums, not a radius)
        double bad = 0.0, good = 0.0;
        for (const auto& d : dets)
            if ((d.sensor != 0) == (sensor != 0)) (d.admissible ? good : bad) += d.w;
        return bad > good;
    }
    const float rn2 = cfg.tracker_detection_noise_m * cfg.tracker_detection_noise_m;
    for (const auto& d : dets)
        if ((d.sensor != 0) == (sensor != 0) and not d.admissible
            and (d.xy - xy).squaredNorm() / std::max(1e-9f, var + (d.xy_var >= 0.0f ? d.xy_var : rn2)) <= cfg.tracker_gate_mahalanobis)
            return true;
    return false;
}

float nan() { return std::numeric_limits<float>::quiet_NaN(); }

// ★fix 2: ci = the mean, over the door's predicted (visible) pixel samples, of the prior mean of the panel-front mask covering each (0 where none)
float image_confusion(const std::vector<cv::Point2f>& samples, const std::unordered_map<std::int64_t, float>& panel)
{
    if (samples.empty() or panel.empty()) return 0.0f;
    double c = 0.0;
    for (const auto& p : samples)
        if (const auto it = panel.find(MaskCells::key(p.x, p.y)); it != panel.end()) c += it->second;
    return static_cast<float>(c / static_cast<double>(samples.size()));
}

Vec2f xy_of(const Mat4d& T) { return {static_cast<float>(T(0, 3)), static_cast<float>(T(1, 3))}; }

// The door's own scale (the view kernel's width): its half-diagonal (spec §3.5, a flagged kernel width).
float half_diag(const rc::DoorFitState& t) { return 0.5f * std::hypot(t.aperture.w, t.aperture.h); }

// One camera's Bernoulli channel for one frame. Returns the view index (npos when the camera has no pixel of θ).
struct CamResult { std::size_t v = ViewLedger::npos, log_view = ViewLedger::npos; float q = 0.f, hit = 0.f, kappa = 0.f; ViewGeometry g; };

CamResult observe_camera(PlaceBelief& b, const rc::DoorFitState& th, const ExistenceFrame& fr, const CameraSpec& spec,
                         const Mat4d& room_T_cam, std::span<const Vec2f> windows, bool windows_known, Channel ch,
                         const DetectorModel& m_cam, int sensor, int visit, int self_sensor, float self_w, float p_open)
{
    CamResult r;
    // one-model: what the detector reports of a door depends on its leaf's state (the leaf-open hit rate); flag off: the camera's model as is
    const DetectorModel m = fr.cfg.exist_one_model ? with_leaf_state(m_cam, p_open) : m_cam;
    const Vec2f door_xy = th.aperture.centre_xy();
    const float R = half_diag(th);
    const PoseOverlap po = pose_overlap_factor(fr.rt_cov, room_T_cam, door_xy, R);
    const float kappa = po.kappa * fr.rotation_w;
    r.kappa = kappa;
    const float pos_var = th.ai2_initialized ? std::max(0.0f, th.ai2_belief.covariance()(0, 0)) : 0.0f;
    // ★A frame the fit may not use may not judge the place either (fix round 1, review I-1): a detection of this camera that lands on
    //  the place from a truncated / motion-smeared frame makes this camera's frame NO TRIAL — neither a hit nor a miss.
    if (inadmissible_near(fr.dets, sensor, door_xy, pos_var + th.chain_cov_xx, fr.cfg))
        return r;
    // the mask's image extent against the one this door predicts in THIS camera (mask_extent_lr); occluders from the ZED packet's masks
    const auto extent = [&](const FrameDetection& d)
    { return mask_extent_lr(d, th, room_T_cam, spec, sensor == 0 ? &fr.zed_cells() : nullptr, fr.cfg.door_prior_h_std, fr.cfg.exist_boundary_sigma_m,
                            fr.cfg.exist_mask_seg_sigma_px, fr.cfg.exist_mask_fragment_prob); };
    r.hit = sensor == self_sensor ? kappa * self_w
                                  : association_weight(fr.dets, sensor, door_xy, pos_var + th.chain_cov_xx, kappa, fr.cfg, extent);
    // ★Ruling R4: a 360 frame whose processed strips are unknown looked at NOTHING (no miss), but a detection of THIS door
    //  proves the look at its bearing: a window spanning the door's own angular extent from the camera.
    std::array<Vec2f, 1> hit_window{};
    if (not windows_known and r.hit > 0.0f and spec.model != Projection::Pinhole)
    {
        const Vec2f d = door_xy - xy_of(room_T_cam);
        const float az = std::atan2(d.y(), d.x()), hw = std::atan2(R, std::max(1e-3f, d.norm()));
        hit_window[0] = {az - hw, az + hw};
        windows = hit_window;
        windows_known = true;
    }
    const CameraView view{spec, room_T_cam, windows, windows_known};
    r.g = door_view(view, fr.scene, th);
    r.q = detect_prob(m, r.g, kappa);
    // (the modelled objects on this camera's sightlines are NOT applied here: the ledger keeps the door's own q and re-prices every view,
    //  past ones included, against the current claims — ViewLedger::apply_cover, observe_place; owner 12-13 fix 1)
    if (not (r.q > 0.0f) and not (r.hit > 0.0f))
        return r;   // nothing reportable and nothing reported: no trial, no view (unseen is not evidence)
    if (ch == Channel::Ricoh and not (r.hit > 0.0f) and not fr.cfg.exist_one_model)   // (one-model: the ricoh's miss is a trial like the ZED's, scored by its fitted model) ★RICOH IS HITS ONLY: a frame with no detection touches no view. Logged only, against the view it would have joined, for the offline detector fit
    {
        r.log_view = b.ledger.find_view(xy_of(room_T_cam), door_xy, th.aperture.across_u(), R, po.spread_m, visit);
        return r;
    }
    r.v = b.ledger.observe(xy_of(room_T_cam), door_xy, th.aperture.across_u(), R, po.spread_m, visit);
    const float ci = fr.cfg.exist_object_confusion ? image_confusion(r.g.samples, fr.panel_cells(sensor == 0)) : 0.0f;
    b.ledger.add_bernoulli(r.v, ch, r.q, m, r.hit, static_cast<float>(room_T_cam(2, 3)), ci);
    return r;
}
}  // namespace

rc::edges::ContourSet leaf_contour(const ExistenceScene& sc, const rc::DoorFitState& inst)
{
    if (not inst.ai2_initialized or not camera_usable(sc.cam) or not sc.room_T_zed.has_value())
        return {};
    const Eigen::Matrix4d zed_T_room = sc.room_T_zed->inverse();
    // (the old silhouette probe's contour block, unchanged: the four leaf-face corners projected with the cycle's pose,
    //  the controls slid ±1/±1.6 widths along the leaf's OWN plane in 3-D, all-or-nothing when a corner is behind the camera.)
    const auto project = [&](const Eigen::Vector3d& Pr) -> std::optional<rc::edges::ProjectedVertex>
    {
        const Eigen::Vector4d Pc = zed_T_room * Pr.homogeneous();
        if (Pc.y() <= 0.20) return std::nullopt;
        const Eigen::Vector2d uv = camera_project(sc.cam, Eigen::Vector3d(Pc.x(), Pc.y(), Pc.z()));
        if (not std::isfinite(uv.x()) or not std::isfinite(uv.y())) return std::nullopt;
        rc::edges::ProjectedVertex v;
        v.px = cv::Point2f(static_cast<float>(uv.x()), static_cast<float>(uv.y()));
        v.depth_m = static_cast<float>(Pc.y());
        return v;
    };
    const float hw = inst.leaf_pose.half_w, half_h = inst.leaf_pose.half_h, cz = inst.leaf_pose.centre_z;
    const auto corner = [&](float lx, float lz) -> Eigen::Vector3d
    { return door::leaf_point(inst.leaf_pose, lx, 0.0f, lz).cast<double>(); };
    const std::array<Eigen::Vector3d, 4> quad{corner(-hw, cz - half_h), corner(hw, cz - half_h),
                                              corner(hw, cz + half_h), corner(-hw, cz + half_h)};
    const Eigen::Vector3d along = corner(1.0f, cz) - corner(0.0f, cz);
    return rc::edges::project_quad(quad, along, 2.0f * hw, project);
}

double mask_extent_lr_of(double y, double s2, double image_h, double fragment_prob)
{
    const double s = std::sqrt(std::max(s2, 1e-12));
    const double whole = std::exp(-0.5 * y * y / (s * s)) / (s * std::sqrt(2.0 * std::numbers::pi));
    // ∫_{−∞}^{0} e^{t} N(y − t; 0, σ²) dt  (t = ln u, u ~ U(0, 1]: the fragment's share of the visible extent), in the log domain
    const double lfrag = y + 0.5 * s * s + std::log(std::max(1e-300, 0.5 * std::erfc((y + s * s) / (s * std::numbers::sqrt2))));
    const double phi = std::clamp(fragment_prob, 0.0, 1.0);   // clamp: a probability
    const double p_door = (1.0 - phi) * whole + phi * std::exp(lfrag);
    const double p_clutter = 1.0 / std::log(std::max(image_h, 2.0));
    return std::max(p_door, 1e-300) / p_clutter;
}

float mask_extent_lr(const FrameDetection& d, const rc::DoorFitState& th, const Mat4d& room_T_cam, const CameraSpec& spec,
                     const MaskCells* cells, float h_sd_m, float boundary_sigma_m, float seg_sigma_px, float fragment_prob)
{
    if (not std::isfinite(d.row_top) or not std::isfinite(d.row_bottom) or spec.height == 0 or not (th.aperture.h > 0.0f))
        return 1.0f;
    const Mat4d cam_T_room = room_T_cam.inverse();
    const Vec2f c = th.aperture.centre_xy();
    const auto px = [&](double z) { return project(spec, (cam_T_room * Eigen::Vector4d(c.x(), c.y(), z, 1.0)).head<3>()); };
    const auto top = px(th.aperture.h), bot = px(0.0);
    if (not top or not bot) return 1.0f;
    const double v_top = std::min(top->y(), bot->y()), v_bot = std::max(top->y(), bot->y());
    const double px_per_m = (v_bot - v_top) / th.aperture.h;
    if (not (px_per_m > 0.0)) return 1.0f;
    // the predicted VISIBLE extent: inside the image, and not behind a nearer masked object (the rows of the door's centre column it hides)
    const double r0 = std::max(0.0, v_top), r1 = std::min(static_cast<double>(spec.height) - 1.0, v_bot);
    double e_pred = 0.0;
    const float u = static_cast<float>(0.5 * (top->x() + bot->x()));
    for (double r = r0; r <= r1; r += 1.0)
        if (cells == nullptr or not cells->hides(u, static_cast<float>(r))) e_pred += 1.0;
    if (not (e_pred >= 1.0)) return 1.0f;
    const double e_obs = std::max(1.0, static_cast<double>(d.row_bottom) - d.row_top + 1.0);
    const double s_px = boundary_sigma_m * px_per_m, rh = h_sd_m / th.aperture.h;
    const double s2 = rh * rh + (s_px * s_px + 2.0 * double(seg_sigma_px) * seg_sigma_px) * (1.0 / (e_pred * e_pred) + 1.0 / (e_obs * e_obs));
    return static_cast<float>(mask_extent_lr_of(std::log(e_obs / e_pred), s2, static_cast<double>(spec.height), fragment_prob));
}

float association_weight(std::span<const FrameDetection> dets, int sensor, const Vec2f& xy, float var, float kappa,
                         const rc::DoorConfig& cfg, const std::function<float(const FrameDetection&)>& extent)
{
    // the extent's likelihood ratio turns the detection's weight (a prior responsibility) into the posterior one: w Λ / (w Λ + 1 − w)
    const auto post = [&](float w, const FrameDetection& d)
    {
        if (not extent or not (w > 0.0f)) return w;
        const double L = extent(d), wd = std::min(1.0, double(w));
        return static_cast<float>(wd * L / (wd * L + (1.0 - wd)));
    };
    if (cfg.exist_one_model)
    {   // one-model: d.w is the detection's reliability times THIS place's responsibility for it (door_mask_causes.h); the gate that
        // used to stand here (the tracker's Mahalanobis radius) is the cause's likelihood, so the weight is just the best of them
        float best = 0.0f;
        for (const auto& d : dets)
            if ((d.sensor != 0) == (sensor != 0) and d.admissible) best = std::max(best, post(d.w, d));
        return kappa * best;
    }
    const float rn2 = cfg.tracker_detection_noise_m * cfg.tracker_detection_noise_m;
    float best = 0.0f;
    for (const auto& d : dets)
    {
        if ((d.sensor != 0) != (sensor != 0) or not d.admissible) continue;
        const float S = std::max(1e-9f, var + (d.xy_var >= 0.0f ? d.xy_var : rn2));
        const float m2 = (d.xy - xy).squaredNorm() / S;
        if (m2 <= cfg.tracker_gate_mahalanobis)   // the tracker's own association gate (squared, 3σ)
            best = std::max(best, post(d.w * std::exp(-0.5f * m2), d));
    }
    return kappa * best;
}

ExistenceTrace observe_place(PlaceBelief& b, const rc::DoorFitState& th, const ExistenceFrame& fr, int visit,
                             float actuation_llr, std::vector<ViewRow>* rows, int self_sensor, float self_w, std::optional<FitSupport> support,
                             std::optional<LidarOpening> lidar)
{
    ExistenceTrace t;
    std::vector<std::size_t> touched;
    // the model flags first: a ledger scored under other flags is re-scored whole (configure), before anything is measured against its sums
    b.ledger.configure(fr.cfg.exist_one_model, fr.cfg.exist_one_model, fr.cfg.exist_view_rate_model, fr.geometry_may_refute);
    const float sum0 = b.ledger.sum();
    // ★every view re-priced against the CURRENT modelled objects (owner 12-13, fix 1): an object born after the frames explains them too
    //  (and again after each camera's frame, so a view opened this frame carries its cover from its first frame)
    const bool cover_on = fr.cfg.exist_object_confusion and not fr.objects.empty();
    // the place's along-wall sd: the localisation chain's (the robot's pose posterior, which moves every view of the place with it). The
    // fit's own s-variance is NOT added: a candidate place (typical_door_at) carries the belief's default identity Σ (1 m), which is no
    // posterior, and would smear every candidate's cover over a metre. The claims' own covariance is the other posterior integrated over.
    const float along_sd = std::sqrt(std::max(0.0f, th.chain_cov_xx));
    // ★THE RE-PRICING IS A CHANNEL OF ITS OWN (owner 2026-12-14, tourDY door_25: L moved by 2.5 nats on alternate cycles with no channel's dl
    //  showing it). Its ledger change is cover_dl and its change of L's evidence cover_dL; the camera channels' dl exclude it.
    t.cover_dl = 0.0f; t.cover_dL = 0.0f;
    const auto reprice = [&]() -> float
    {
        const float s0 = b.ledger.sum();
        const std::uint64_t v0 = b.ledger.version();
        const float e0 = b.L_evidence();
        b.ledger.apply_cover(th.aperture.centre_xy(), th.aperture.across_u(), fr.geometry_may_refute, [&](const Eigen::Vector3d& cam)
        {
            if (not cover_on) return std::pair{0.0f, 0.0f};
            const ObjectCover oc = object_cover(cam, th.aperture, fr.objects, along_sd);
            return std::pair{oc.hidden, oc.confusion};
        });
        const float ds = b.ledger.sum() - s0;
        t.cover_dl += ds;
        if (b.ledger.version() != v0) t.cover_dL += b.L_evidence() - e0;
        return ds;
    };
    reprice();
    t.n_claims = static_cast<int>(fr.objects.size());
    // ★PASSAGE OCCUPANCY (object_confusion.h passage_occupancy; owner 2026-12-14): a place-level term of the prior, recomputed every cycle
    //  against the current claims (replaced, never accumulated), beside band / base rate / size / extent.
    {
        const PassageTerm pt = passage_occupancy(th.aperture, fr.objects, along_sd, fr.cfg.exist_passage_eps_immovable, fr.cfg.exist_passage_eps_movable);
        b.prior.passage = pt.ell;
        t.passage_p = pt.p_max;
    }
    b.lookalike = fr.cfg.exist_lookalike_prob;   // (the sensor-model constant travels with the belief so L() needs no argument)
    // P(the leaf is open): the door's leaf posterior (the one leaf_mixture reports); a place with no leaf belief yet takes the prior the birth model uses
    float p_open = 0.0f;
    if (fr.cfg.exist_one_model)
    {
        const double po = th.ai2_initialized ? th.ai2_belief.leaf_p_open(th.leaf_channel, fr.cfg.phi_max_rad) : std::numeric_limits<double>::quiet_NaN();
        // (no leaf belief: Birth.RicohOpenPrior is the prior P(open) of the place for BOTH cameras; it is the only open-prior the code has)
        p_open = std::isfinite(po) ? static_cast<float>(po) : fr.cfg.ricoh_birth_p_open;
    }
    float zed_view_kappa = 0.0f, zed_vis = 0.0f;
    std::size_t zed_v = ViewLedger::npos;
    const auto row = [&](int cam, const CamResult& r)
    {
        if (rows == nullptr or r.v == ViewLedger::npos) return;
        rows->push_back({cam, static_cast<int>(r.v), r.q, r.g.fill_h, r.g.fill_v, r.g.vis, r.kappa, r.g.aspect, r.hit, true});
    };
    // ── the ZED ──
    if (fr.zed_ran and fr.zed_spec.has_value() and fr.scene.room_T_zed.has_value())
    {
        const float before = b.ledger.sum();
        const CamResult r = observe_camera(b, th, fr, *fr.zed_spec, *fr.scene.room_T_zed, {}, false, Channel::Zed, fr.det.zed,
                                           0, visit, self_sensor, self_w, p_open);
        const float rz = r.v != ViewLedger::npos ? reprice() : 0.0f;
        t.zed_q = r.q; t.zed_hit = r.hit; t.kappa = r.kappa;
        if (cover_on)
        {   // the cover of the place from THIS frame's camera (door_existence_log.csv cover_o / cover_c)
            const ObjectCover oc = object_cover(fr.scene.room_T_zed->block<3, 1>(0, 3), th.aperture, fr.objects, along_sd);
            t.cover_o = oc.hidden; t.cover_c = oc.confusion;
        }
        else { t.cover_o = 0.0f; t.cover_c = 0.0f; }
        zed_view_kappa = r.kappa; zed_vis = r.g.vis; zed_v = r.v;
        if (r.v != ViewLedger::npos)
        {
            b.ledger.recompute(r.v, fr.geometry_may_refute);
            touched.push_back(r.v);
            t.zed_view = static_cast<int>(r.v);
            row(0, r);
        }
        t.zed_dl = b.ledger.sum() - before - rz;
    }
    // ── the ricoh ──
    if (fr.ricoh_ran and fr.ricoh_spec.has_value() and fr.room_T_ricoh.has_value())
    {
        const float before = b.ledger.sum();
        const auto& w = fr.scene.pkt.ricoh_windows;
        const CamResult r = observe_camera(b, th, fr, *fr.ricoh_spec, *fr.room_T_ricoh, w, not w.empty(), Channel::Ricoh,
                                           fr.det.ricoh, 1, visit, self_sensor, self_w, p_open);
        const float rr = r.v != ViewLedger::npos ? reprice() : 0.0f;
        t.ric_q = r.q; t.ric_hit = r.hit;
        if (r.v != ViewLedger::npos)
        {
            b.ledger.recompute(r.v, fr.geometry_may_refute);
            touched.push_back(r.v);
            t.ric_view = static_cast<int>(r.v);
            row(1, r);
        }
        else if (rows != nullptr and r.q > 0.0f and not (r.hit > 0.0f))   // a miss frame: no belief change, one log row (view_id -1: no view yet)
            rows->push_back({1, r.log_view == ViewLedger::npos ? -1 : static_cast<int>(r.log_view), r.q, r.g.fill_h, r.g.fill_v, r.g.vis, r.kappa, r.g.aspect, r.hit, true});
        t.ric_dl = b.ledger.sum() - before - rr;
    }
    else if (fr.ricoh_hits_only and fr.room_T_ricoh.has_value())
    {
        const float before = b.ledger.sum();
        const Vec2f door_xy = th.aperture.centre_xy();
        const PoseOverlap po = pose_overlap_factor(fr.rt_cov, fr.room_T_ricoh, door_xy, half_diag(th));
        const float pos_var = th.ai2_initialized ? std::max(0.0f, th.ai2_belief.covariance()(0, 0)) : 0.0f;
        const float kappa = po.kappa * fr.rotation_w;
        const float hit = inadmissible_near(fr.dets, 1, door_xy, pos_var + th.chain_cov_xx, fr.cfg) ? 0.0f
                        : self_sensor == 1 ? kappa * self_w
                                           : association_weight(fr.dets, 1, door_xy, pos_var + th.chain_cov_xx, kappa, fr.cfg);
        t.ric_hit = hit;
        if (hit > 0.0f)
        {
            // q unknown but positive: its limit q → 0⁺ (the smallest positive float) keeps the hit's ratio and makes the miss part 0.
            const std::size_t v = b.ledger.observe(xy_of(*fr.room_T_ricoh), door_xy, th.aperture.across_u(), half_diag(th), po.spread_m, visit);
            b.ledger.add_bernoulli(v, Channel::Ricoh, std::numeric_limits<float>::min(), fr.det.ricoh, hit);
            b.ledger.recompute(v, fr.geometry_may_refute);
            touched.push_back(v);
            t.ric_view = static_cast<int>(v);
            if (rows) rows->push_back({1, static_cast<int>(v), 0.f, 0.f, 0.f, 0.f, po.kappa, 0.f, hit, false});
        }
        t.ric_dl = b.ledger.sum() - before;
    }
    // ── geometry: the leaf contour against the same frame's controls (an RGB frame, mask or not) ──
    if (fr.rgb != nullptr and fr.rgb->valid() and fr.scene.room_T_zed.has_value())
    {
        const auto contour = leaf_contour(fr.scene, th);
        if (contour.face.valid() and contour.controls.size() >= 2)
        {
            if (fr.note_poly)
            {
                fr.note_poly(contour.face.px);
                for (const auto& c : contour.controls) fr.note_poly(c.px);
            }
            const auto s_true = rc::edges::contour_edge_support(*fr.rgb, contour.face.px, {});
            std::vector<double> sk;
            for (const auto& c : contour.controls)
                if (const auto sc = rc::edges::contour_edge_support(*fr.rgb, c.px, {}); sc.n_samples > 0) sk.push_back(sc.s_true);
            const float ref = fr.rgb->frame_ref;
            if (s_true.n_samples > 0 and sk.size() >= 2 and ref > 0.0f)
            {
                double mean = 0.0, var = 0.0;
                for (const double v : sk) mean += v;
                mean /= static_cast<double>(sk.size());
                for (const double v : sk) var += (v - mean) * (v - mean);
                var /= static_cast<double>(sk.size() - 1);
                const float x = s_true.s_true / ref, mu0 = static_cast<float>(mean) / ref, s2 = static_cast<float>(var) / (ref * ref);
                t.geo_x = x; t.geo_mu0 = mu0; t.geo_s = std::sqrt(s2); t.geo_mu1 = mu0 + fr.geo_mu1_sd * t.geo_s;
                // The ZED's view of θ (the camera the contour is drawn in); a geometry-only cycle still opens/joins it.
                std::size_t v = zed_v;
                float kappa = zed_view_kappa, vis = zed_vis;
                if (v == ViewLedger::npos)
                {
                    const PoseOverlap po = pose_overlap_factor(fr.rt_cov, fr.scene.room_T_zed, th.aperture.centre_xy(), half_diag(th));
                    kappa = po.kappa;
                    if (fr.zed_spec.has_value())
                        vis = door_view({*fr.zed_spec, *fr.scene.room_T_zed, {}, false}, fr.scene, th).vis;
                    if (kappa * vis > 0.0f)
                        v = b.ledger.observe(xy_of(*fr.scene.room_T_zed), th.aperture.centre_xy(), th.aperture.across_u(),
                                             half_diag(th), po.spread_m, visit);
                }
                const float before = b.ledger.sum();
                if (v != ViewLedger::npos and s2 > 0.0f)
                {
                    // ★DR2: each frame scored with ITS OWN controls (Student-t, k − 1 dof), flag on and off: the legacy aggregate re-priced the
                    //  whole view with the last frame's s as if known (dr1acc: −150 nats in one cycle). Flag off keeps its one-sided view term
                    //  (ViewLedger::geometry_one_sided, GeometryMayRefute false).
                    b.ledger.geometry_one_sided = not fr.cfg.exist_one_model and not fr.geometry_may_refute;
                    b.ledger.add_geometry_t(v, x, vis * kappa, mu0, s2, fr.geo_mu1_sd, static_cast<int>(sk.size()), fr.geometry_may_refute);
                    b.ledger.recompute(v, fr.geometry_may_refute);
                    touched.push_back(v);
                }
                t.geo_dl = b.ledger.sum() - before;
            }
        }
    }
    // ── the leaf depth (frame_depth_model.h): the predicted doorway frame's depth step, inside the hole against the wall beside it. A door
    //    predicts a hole (a shut leaf in the reveal, or the space beyond an open one) at or behind the wall face; a wall predicts no step; an
    //    object in front of the wall predicts the hole side NEARER. One frame = one term (the mean of its samples' ℓ), joined to the ZED's view.
    //    Occlusion holds: another wall (wall_pass_weight, the door's own wall excluded), a non-door mask, the door's own leaf swung toward the
    //    camera — each takes the sample's weight, so a hidden frame is no trial. ──
    if (fr.depth != nullptr and not fr.depth->empty() and fr.depth->type() == CV_32F and fr.scene.room_T_zed.has_value()
        and camera_usable(fr.scene.cam))
    {
        const auto& cam = fr.scene.cam;
        const Eigen::Matrix4d zed_T_room = fr.scene.room_T_zed->inverse();
        const rc::edges::PointProjector project = [&](const Eigen::Vector3d& Pr) -> std::optional<rc::edges::ProjectedVertex>
        {
            const Eigen::Vector4d Pc = zed_T_room * Pr.homogeneous();
            if (Pc.y() <= 0.20) return std::nullopt;
            const Eigen::Vector2d uv = camera_project(cam, Eigen::Vector3d(Pc.x(), Pc.y(), Pc.z()));
            if (not uv.allFinite()) return std::nullopt;
            rc::edges::ProjectedVertex v;
            v.px = cv::Point2f(static_cast<float>(uv.x()), static_cast<float>(uv.y()));
            v.depth_m = static_cast<float>(Pc.y());
            return v;
        };
        const Vec2f cam_xy = xy_of(*fr.scene.room_T_zed);
        const Eigen::Vector3f O = fr.scene.room_T_zed->block<3, 1>(0, 3).cast<float>();
        const auto own = own_wall_edges(th, fr.scene.polygon);
        const bool has_poly = fr.scene.polygon.size() >= 3;
        const MaskCells& cells = fr.zed_cells();   // the ZED's own masks (review I3: a ricoh mask's pixels are not this image's)
        // a WALL between the camera and the read hides it (the weight); a masked object and the leaf are mixture terms (frame_depth_model.h)
        const rc::door::PointVisibility visible = [&](const Eigen::Vector3f& P) -> float
        { return has_poly ? wall_pass_weight(cam_xy, Vec2f(P.x(), P.y()), fr.scene.polygon, own, fr.scene.band.sigma_m) : 1.0f; };
        // P(open) of the door's leaf NOW: the fit's leaf posterior, aged by the leaf's move hazard since the door was last seen
        // (leaf_p_open_aged); a place with no leaf belief yet takes the prior the birth model uses.
        const double po_fit = th.ai2_initialized ? th.ai2_belief.leaf_p_open(th.leaf_channel, fr.cfg.phi_max_rad)
                                                 : std::numeric_limits<double>::quiet_NaN();
        const double dt_leaf = th.last_detection_wall_ms > 0 and fr.t_wall_ms > 0 ? double(fr.t_wall_ms - th.last_detection_wall_ms) * 1e-3
                                                                                 : std::numeric_limits<double>::quiet_NaN();
        const float p_open_leaf = std::isfinite(po_fit)
            ? static_cast<float>(leaf_p_open_aged(po_fit, dt_leaf, kLeafRestoreHazardPerS, fr.cfg.phi_max_rad)) : fr.cfg.ricoh_birth_p_open;
        // the leaf AT ITS POSE stands in front of the read (0/1, geometry); whether it is open is the model's P_open
        const rc::door::PointVisibility clear = [&](const Eigen::Vector3f& P) -> float
        { return th.ai2_initialized and rc::door::leaf_blocks_sightline(th.leaf_pose, O, P) ? 0.0f : 1.0f; };
        const float sigma_s = th.ai2_initialized ? std::sqrt(std::max(0.0f, th.ai2_belief.covariance()(0, 0))) : 0.0f;
        const auto probe = rc::door::build_frame_probe(th.aperture, project, visible, clear, static_cast<int>(cam.width),
                                                       static_cast<int>(cam.height), fr.cfg.frame_casing_m,
                                                       fr.cfg.exist_boundary_sigma_m, sigma_s);
        rc::edges::ContourDepthParams dp;
        dp.depth_scale_x = fr.depth_scale_x; dp.depth_scale_y = fr.depth_scale_y;
        auto steps = rc::door::frame_depth_steps(probe, *fr.depth, dp);
        // a read under a ZED non-door mask: the object may stand in front of it. ρ = ½, the mean of an uninformative U(0, 1) over the share
        // of masked reads whose object is nearer (a wall-mounted object or a spilled mask is not) — ★NOT MEASURED; measure it in piso_orbits.
        for (auto& st : steps) st.rho = cells.hides(st.px.x, st.px.y) ? 0.5f : 0.0f;
        if (fr.note_depth_point)
            for (const auto& s : probe.samples)
                fr.note_depth_point(s.px, dp.offset_px_max + static_cast<int>(std::lround(s.side_window_px)));
        const FrameDepthTerm term = frame_depth_frame_term(steps, p_open_leaf, fr.cfg.exist_wall_thickness_m, fr.cfg.frame_casing_m, th.aperture.w);
        if (term.w > 0.0)
        {
            std::size_t v = zed_v;
            float kappa = zed_view_kappa;
            const PoseOverlap po = pose_overlap_factor(fr.rt_cov, fr.scene.room_T_zed, th.aperture.centre_xy(), half_diag(th));
            if (v == ViewLedger::npos)
            {
                kappa = po.kappa;
                v = b.ledger.observe(cam_xy, th.aperture.centre_xy(), th.aperture.across_u(), half_diag(th), po.spread_m, visit);
            }
            // the trial's weight: the share of the frame that was measured (visible samples over the whole frame's) × κ
            const float measured = probe.n_total > 0 ? static_cast<float>(term.w) / static_cast<float>(probe.n_total) : 0.0f;
            const float w = measured * kappa;
            const float before = b.ledger.sum();
            b.ledger.add_frame_depth(v, static_cast<float>(term.l), w, static_cast<float>(term.lk));
            b.ledger.recompute(v, fr.geometry_may_refute);
            touched.push_back(v);
            t.fd_dl = b.ledger.sum() - before;
            t.fd_l = static_cast<float>(term.l);
            t.fd_w = w;
        }
    }
    // ── the fit's own support (channel sup): x, the clutter share of THIS door's fit, one ℓ per view (view_ledger). A place the
    //    fit explains none of cannot be the door the support came from. No fit this cycle (std::nullopt): no term, no default. ──
    if (support.has_value())
    {
        const std::optional<Mat4d>& origin = support->sensor != 0 and fr.room_T_ricoh.has_value() ? fr.room_T_ricoh : fr.scene.room_T_zed;
        if (origin.has_value())
        {
            const Vec2f door_xy = th.aperture.centre_xy();
            const float R = half_diag(th);
            const PoseOverlap po = pose_overlap_factor(fr.rt_cov, origin, door_xy, R);
            if (po.kappa > 0.0f)   // no pose overlap: this fit cannot say anything about this place (Review Focus 1), as the other channels
            {
                const float before = b.ledger.sum();
                const std::size_t v = b.ledger.observe(xy_of(*origin), door_xy, th.aperture.across_u(), R, po.spread_m, visit);
                // the trial is worth the share of the opening the mask sampled (aperture_coverage): a sliver on the jamb says little
                const float untrunc = fr.cfg.exist_one_model ? std::clamp(1.0f - support->trunc, 0.0f, 1.0f) : 1.0f;   // clamp: domain of a share
                // one-model: the mask is worth P(genuine | score), once, as in its hit: a mask the hit channel calls noise cannot bear a place on support alone
                const float genuine = fr.cfg.exist_one_model ? confidence_reliability(support->confidence, fr.det.confidence) : 1.0f;
                b.ledger.add_support(v, support->x, po.kappa * std::clamp(support->coverage, 0.0f, 1.0f) * untrunc * genuine, fr.det.support, support->overlap);   // clamp: domain of a share
                b.ledger.recompute(v, fr.geometry_may_refute);
                touched.push_back(v);
                t.sup_x = support->x;
                t.sup_c = support->coverage;
                t.sup_q = support->overlap;
                t.sup_dl = b.ledger.sum() - before;
                if (rows)
                {
                    ViewRow r;
                    r.camera = 2; r.view_id = static_cast<int>(v); r.q = std::numeric_limits<float>::quiet_NaN(); r.q_known = false;
                    r.fill_h = r.fill_v = r.vis = r.aspect = r.hit = std::numeric_limits<float>::quiet_NaN(); r.kappa = po.kappa;
                    r.sup_x = support->x; r.sup_l = support_llr(support->x, fr.det.support);
                    rows->push_back(r);
                }
            }
        }
    }
    // ── the LiDAR opening (one-model, spec §3.3): a sweep that read the aperture's span (through or blocked) is one trial of its view. Its term
    //    arrives already weighted by the line of sight to the span (0 bins observed = exactly 0 = no trial: nothing is added, a miss with p_D 0
    //    changes nothing). The view is the sweep's standpoint's, found with the same kernel as every channel's. ──
    if (lidar.has_value() and lidar->llr != 0.0f and std::isfinite(lidar->llr))
    {
        const float before = b.ledger.sum();
        const std::size_t v = b.ledger.observe(lidar->origin_xy, th.aperture.centre_xy(), th.aperture.across_u(), half_diag(th), 0.0f, visit);
        b.ledger.add_lidar(v, lidar->llr);
        b.ledger.recompute(v, fr.geometry_may_refute);
        t.lid_dl = b.ledger.sum() - before;   // (not `touched`: the actuation below keeps joining the camera's view, as before)
    }
    // ── actuation: once per satisfied command, into the view current now ──
    if (actuation_llr != 0.0f)
    {
        std::size_t v = touched.empty() ? ViewLedger::npos : touched.front();
        if (v == ViewLedger::npos and fr.scene.room_T_zed.has_value())
            v = b.ledger.observe(xy_of(*fr.scene.room_T_zed), th.aperture.centre_xy(), th.aperture.across_u(), half_diag(th),
                                 0.0f, visit);
        if (v != ViewLedger::npos)   // no view and no ZED pose: the evidence stays pending (act_dl NaN tells the caller)
        {
            const float before = b.ledger.sum();
            b.ledger.add_actuation(v, actuation_llr);
            b.ledger.recompute(v, fr.geometry_may_refute);
            t.act_dl = b.ledger.sum() - before;
        }
    }
    (void) sum0;
    return t;
}

PlacePrior prior_of(const rc::DoorFitState& th, const std::vector<Vec2f>& polygon, bool proto, const rc::door::RoomBand& band,
                    int doors_on_wall_before, float width_sd, float height_sd, bool size_resolved, const SizePrior& size, float aperture_sd,
                    float jamb_sd_lo, float jamb_sd_hi, float height_meas, const WallRates* rates, std::span<const float> r_others)
{
    PlacePriorInput in{polygon, proto, band, th.aperture.centre_xy(), th.aperture.wall_u, th.aperture.w,
                       std::isfinite(height_meas) ? height_meas : th.aperture.h,
                       width_sd, height_sd, size_resolved, doors_on_wall_before, size, aperture_sd};
    in.rates = rates;
    in.r_others = r_others;
    // The wall that carries θ (the fit's own definition, door_wall_extent) — a proto outline is a frontier: no wall end is known.
    if (not proto and polygon.size() >= 3)
    {
        const rc::DoorBelief::FieldNuisance depth_band{};
        std::tie(in.wall_support.lo, in.wall_support.hi) = rc::door::door_carrying_wall(th.aperture, polygon, depth_band.depth_lo, depth_band.depth_hi);
        in.wall_support.sigma = band.sigma_m;
        in.along_s = th.aperture.s;
        in.jamb_sd_lo = jamb_sd_lo;
        in.jamb_sd_hi = jamb_sd_hi;
    }
    return place_prior(in);
}

int wall_of(const Vec2f& xy, const std::vector<Vec2f>& polygon, const std::vector<int>& groups)
{
    const std::size_t n = polygon.size();
    if (n < 3 or groups.size() != n)
        return -1;
    float best = std::numeric_limits<float>::max();
    int g = -1;
    for (std::size_t i = 0; i < n; ++i)
    {
        const Vec2f a = polygon[i], ab = polygon[(i + 1) % n] - a;
        const float len2 = ab.squaredNorm();
        const float u = len2 > 1e-12f ? std::clamp((xy - a).dot(ab) / len2, 0.0f, 1.0f) : 0.0f;   // clamp: the parameter of the closest point ON a segment (geometry), not a threshold
        if (const float d = (xy - (a + u * ab)).squaredNorm(); d < best) { best = d; g = groups[i]; }
    }
    return g;
}

rc::DoorFitState typical_door_at(const Vec2f& xy, float width, float height, const std::vector<Vec2f>& polygon)
{
    // The wall the blob is on: the nearest polygon edge's direction (no polygon: +x, an unknown wall).
    Vec2f u(1.0f, 0.0f);
    const std::size_t n = polygon.size();
    float best = std::numeric_limits<float>::max();
    for (std::size_t i = 0; n >= 3 and i < n; ++i)
    {
        const Vec2f a = polygon[i], ab = polygon[(i + 1) % n] - a;
        const float len2 = ab.squaredNorm();
        if (len2 < 1e-12f) continue;
        const float t = std::clamp((xy - a).dot(ab) / len2, 0.0f, 1.0f);   // clamp: the parameter of the closest point ON a segment (geometry), not a threshold
        if (const float d = (xy - (a + t * ab)).squaredNorm(); d < best) { best = d; u = ab / std::sqrt(len2); }
    }
    rc::DoorFitState th;
    th.node_id = 0;
    th.node_name = "candidate";
    rc::DoorState ms;
    ms.cx = xy.x(); ms.cy = xy.y(); ms.cz = 0.0f;
    ms.yaw = std::atan2(u.y(), u.x());
    ms.w = width; ms.h = height; ms.thickness = 0.05f;   // height: the fit's height prior (the one size prior, place_prior.h)
    ms.phi = 0.0f;
    const rc::PreBeliefGeometry g = rc::pre_belief_geometry(ms);
    th.leaf_pose = g.leaf_pose; th.leaf = g.leaf; th.aperture = g.aperture;
    rc::read_back_leaf(ms, th.leaf_pose, th.leaf);
    th.model.set_state(ms);
    th.ai2_initialized = true;   // a resolved hypothesis: θ is fully specified, so door_view may render it
    return th;
}
const std::unordered_map<std::int64_t, float>& ExistenceFrame::panel_cells(bool zed) const
{
    auto& cache = zed ? panel_zed_cache : panel_ricoh_cache;
    if (cache) return *cache;
    cache.emplace();
    const auto& pkt = scene.pkt;
    if (not pkt.valid) return *cache;
    for (const auto& sl : pkt.slices)
    {
        if ((sl.source == 0) != zed or not is_panel_front(sl.label)) continue;
        const float mean = confusion_prior(sl.label).mean();
        const std::size_t b = std::min<std::size_t>(sl.pixel_begin, pkt.mask_pixels.size()), e = std::min<std::size_t>(sl.pixel_end, pkt.mask_pixels.size());
        for (std::size_t i = b; i < e; ++i)
        {
            float& v = (*cache)[MaskCells::key(pkt.mask_pixels[i].x(), pkt.mask_pixels[i].y())];
            v = std::max(v, mean);
        }
    }
    return *cache;
}
}  // namespace rc::door::core
