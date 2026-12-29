// countable_replay.h — the replay tap (shared-engine plan, revision 2, Task R1).
//
// Every engine change (offer cache, volatility, birth covariance, wall latent, …) must be checked before and after on REAL
// live input. A live tour cannot be the baseline (the bed's σ depends on the birth view), so the fitter can record, per
// instance, every call that changes the persistent belief — the birth seed and its params, the birth position covariance,
// the room interior, each update's complete CountableFrame, predict, inflate_for_age, a step-bound restore and the front
// resolver — and an offline tool (tools/replay/replay.cpp) rebuilds the belief from the seed and re-runs the same calls
// through the CURRENT engine. With the engine unchanged the replay is bit-identical to the live run (tests/replay_test.cpp).
//
// File: one stream per instance birth, `etc/replay/<node>_<run>_<serial>.bin` (Model.ReplayDump; off by default).
//   header  : 8 bytes magic "RCRPLAY\0", u32 version
//   events  : u32 event type, u64 payload length, payload
//   payload : one NAMED record — u32 field count, then per field u16 name length, name, u64 value length, value.
// Values are fixed-width little-endian (float32 / float64 / int32 / int64 / u8 bool), raw IEEE bytes (no text, no locale);
// Eigen fixed matrices column-major; a vector is u64 count + elements; an optional is u8 + value; a struct is a nested
// named record. A reader looks fields up BY NAME: a field the current code has and the dump lacks keeps its default
// (reported as "missing"), a field the dump has and the code lacks is skipped (reported as "unknown"), so a dump stays
// replayable after the params or the frame gain or lose a member. A field whose stored size disagrees with its type is an
// error ("bad"). The tests check, with Boost.PFR, that every member of each recorded struct is listed below — a new member
// with no line here fails replay_test, not a live run. A member that cannot be stored (a function) and is REBUILT by the reader
// from recorded fields is listed with rebuilt(v, name): it counts as listed, but is neither written nor read.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <locale>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>
#include <Eigen/Dense>

#include "countable_belief.h"

namespace rc::replay
{
static_assert(std::endian::native == std::endian::little, "the replay format is little-endian; add byte swapping first");
static_assert(sizeof(int) == 4 and sizeof(long) == 8 and sizeof(float) == 4 and sizeof(double) == 8);

inline constexpr char          kMagic[8] = {'R', 'C', 'R', 'P', 'L', 'A', 'Y', '\0'};
// Bump kVersion when a field's MEANING or UNIT changes (or an event's semantics do). Adding or removing a field needs no
// bump: the by-name reader handles it (missing / unknown). A reader refuses a dump newer than the kVersion it was built with.
inline constexpr std::uint32_t kVersion  = 1;

// ── The recorded structs' fields (one line per member; the tests check the count against Boost.PFR) ─────────────────────
// A member the dump does not hold because the reader rebuilds it (rebuild_complement): only field_count's member counter sees it.
template <class V> void rebuilt(V& v, const char* name) { if constexpr (requires { v.rebuilt(name); }) v.rebuilt(name); }

template <class V> void fields(V& v, CountableBeliefState& x)
{ v("cx", x.cx); v("cy", x.cy); v("H", x.H); v("w", x.w); v("h", x.h); v("yaw", x.yaw); }

template <class V> void fields(V& v, rc::ai::beam::StudentT& x)
{
    v("p0", x.p0); v("c", x.c); v("nu", x.nu); v("scale2", x.scale2); v("half_p0c2", x.half_p0c2);
    v("log_norm", x.log_norm); v("lgab", x.lgab);
}
template <class V> void fields(V& v, rc::ai::beam::GaussLegendre01& x) { v("u", x.u); v("w", x.w); }
template <class V> void fields(V& v, rc::ai::beam::BeamConfig& x)
{ v("st", x.st); v("gl", x.gl); v("gl_t", x.gl_t); v("z_levels", x.z_levels); v("e_levels", x.e_levels); }

template <class V> void fields(V& v, rc::manifest::ShapePart& x)
{
    v("name", x.name); v("x_f", x.x_f); v("y_f", x.y_f); v("w_f", x.w_f); v("h_f", x.h_f); v("z0_f", x.z0_f); v("z1_f", x.z1_f);
    v("z0_ref", x.z0_ref); v("z1_ref", x.z1_ref); v("z0_off", x.z0_off); v("z1_off", x.z1_off);
    v("region", x.region);   // TB1 (an older dump lacks it: a solid part, as it was)
    v("outline_variant", x.outline_variant);   // NI1 F1 (an older dump lacks it: a box outline, as it was)
    v("transmission", x.transmission);         // dining free space (an older dump lacks it: opaque, as it was)
}
// Dining free space: the mask complement. Its two functions (the camera projection and the mask's signed distance) cannot be stored;
// the dump holds their INPUTS (source: the camera pose, the delivered image size, the camera's intrinsics, the slice's mask pixels)
// and the occluders' walls, and the reader rebuilds project, signed_px and the occluders' neighbours (= the frame's foreign_boxes,
// recorded once there) with rebuild_complement before each replayed update (object replay bench, Task 1b).
// An OLDER dump (recorded before Task 1b) has the scalars only: "complement.occluders" and "complement.source" are reported MISSING
// (so tools/replay/replay exits 1 unless --allow-defaults), source.camera.model stays unknown, nothing is rebuilt, and the term is
// OFF on that replay although it was on live — the replay is then not the live run, which is why the missing fields fail it.
template <class V> void fields(V& v, rc::image::CameraIntrinsics& x)
{
    v("width", x.width); v("height", x.height); v("focal_x", x.focal_x); v("focal_y", x.focal_y); v("centre_x", x.centre_x);
    v("centre_y", x.centre_y); v("model", x.model);
}
template <class V> void fields(V& v, rc::complement::ComplementSource& x)
{
    v("zed_T_room", x.zed_T_room); v("cols", x.cols); v("rows", x.rows); v("camera", x.camera); v("mask_pixels", x.mask_pixels);
    v("probe_cam", x.probe_cam); v("probe_uv", x.probe_uv);   // the probe guard (fix round 1); absent ⇒ none, nothing checked
}
template <class V> void fields(V& v, rc::ai::beam::RoomWall& x) { v("a", x.a); v("b", x.b); v("sigma", x.sigma); }
template <class V> void fields(V& v, rc::ai::beam::RoomSurfaces& x)
{
    v("floor", x.floor); v("floor_z", x.floor_z); v("floor_sigma", x.floor_sigma); v("walls", x.walls);
    rebuilt(v, "neighbours");   // = the frame's foreign_boxes (build_complement's argument), not stored twice
}
template <class V> void fields(V& v, rc::vis::Opening& x)
{ v("wall", x.wall); v("c", x.c); v("u", x.u); v("half_w", x.half_w); v("z0", x.z0); v("height", x.height); v("p_open", x.p_open); v("sigma", x.sigma); }
template <class V> void fields(V& v, rc::complement::MaskComplement& x)
{
    v("origin", x.origin); rebuilt(v, "project"); rebuilt(v, "signed_px"); v("f_px", x.f_px); v("stride_px", x.stride_px);
    v("sigma_range_m", x.sigma_range_m); v("sigma_chain_m", x.sigma_chain_m); v("mot_pos_var_m2", x.mot_pos_var_m2); v("eps", x.eps);
    v("px_per_point", x.px_per_point); v("occluders", x.occluders); v("source", x.source);
    v("openings", x.openings);   // step 3 (an older dump lacks it: no doors, every wall solid — as it ran)
}
template <class V> void fields(V& v, rc::manifest::SizeComponent& x)
{ v("weight", x.weight); v("mean", x.mean); v("std", x.std); v("round_frac", x.round_frac); }   // round_frac: NI1 F1 (missing ⇒ 0)
template <class V> void fields(V& v, rc::manifest::ShapeProportion& x)
{ v("name", x.name); v("lo", x.lo); v("hi", x.hi); v("source", x.source); }

template <class V> void fields(V& v, CountableBeliefParams& x)
{
    v("sigma_base_m", x.sigma_base_m); v("range_noise_lat_per_m", x.range_noise_lat_per_m);
    v("clutter_frac", x.clutter_frac); v("clutter_scale_m", x.clutter_scale_m); v("model_sigma_m", x.model_sigma_m);
    v("prior_pos_std", x.prior_pos_std); v("prior_size_std", x.prior_size_std); v("prior_yaw_std", x.prior_yaw_std);
    v("prior_footprint_m", x.prior_footprint_m); v("prior_footprint_std", x.prior_footprint_std); v("prior_depth_std", x.prior_depth_std);
    v("vertical_extent_m", x.vertical_extent_m); v("vertical_extent_var", x.vertical_extent_var);   // var: 12-28 (missing ⇒ 0, a class constant)
    // OF1: the per-instance base (an older dump lacks them: missing ⇒ false / 0 / 0, the floor span it was recorded with)
    v("rests_on_support", x.rests_on_support); v("support_base_m", x.support_base_m); v("support_base_var", x.support_base_var);
    v("support_contact_sigma_m", x.support_contact_sigma_m);   // OF1 Task 7 (older dumps: missing ⇒ 0, unread off rests_on)
    v("shape_parts", x.shape_parts); v("solid_parts", x.solid_parts); v("shape_proportions", x.shape_proportions);
    v("size_mixture", x.size_mixture); v("camera_visibility", x.camera_visibility);
    v("face_observations", x.face_observations); v("face_occlusion", x.face_occlusion); v("face_resolved", x.face_resolved); v("lidar_face_observations", x.lidar_face_observations); v("size_from_prior", x.size_from_prior); v("room_axis_quarter", x.room_axis_quarter);   // step 3b (an older dump lacks it: the point term, as it was)   // TB1 (an older dump lacks it: the single Gaussian size prior, as it was)
    v("prior_depth_m", x.prior_depth_m); v("prior_height_m", x.prior_height_m); v("prior_height_std", x.prior_height_std);
    v("depth_unobs_precision", x.depth_unobs_precision); v("depth_obs_band_m", x.depth_obs_band_m);
    v("headboard_h_m", x.headboard_h_m); v("headboard_t_m", x.headboard_t_m);
    v("class_p_label_true", x.class_p_label_true);
    v("class_fit_H_m", x.class_fit_H_m); v("class_fit_w_m", x.class_fit_w_m); v("class_fit_h_m", x.class_fit_h_m);
    v("class_alt_std_m", x.class_alt_std_m); v("birth_height_noise_m", x.birth_height_noise_m);
    v("birth_height_outlier_frac", x.birth_height_outlier_frac);
    v("top_no_float_precision", x.top_no_float_precision); v("top_no_float_margin_m", x.top_no_float_margin_m);
    v("plaus_aspect_scale", x.plaus_aspect_scale); v("plaus_size_scale", x.plaus_size_scale);
    v("plaus_height_min", x.plaus_height_min); v("plaus_height_soft", x.plaus_height_soft);
    v("plaus_fe_ref", x.plaus_fe_ref); v("plaus_fe_scale", x.plaus_fe_scale);
    v("plaus_height_prior_gain", x.plaus_height_prior_gain);
    v("wall_precision", x.wall_precision); v("wall_reach_m", x.wall_reach_m); v("wall_flush_prior", x.wall_flush_prior); v("symmetric", x.symmetric);
    v("room_axis_std", x.room_axis_std); /* WD3: wall_parallel_precision retired (an older dump's field is skipped as unknown) */
    v("wall_no_cross_precision", x.wall_no_cross_precision); v("wall_no_cross_margin_m", x.wall_no_cross_margin_m);
    v("wall_standoff_m", x.wall_standoff_m); v("wall_standoff_std_m", x.wall_standoff_std_m);
    v("move_rate_per_day", x.move_rate_per_day); v("move_scale_m", x.move_scale_m); v("move_scale_rad", x.move_scale_rad);
    v("replace_share", x.replace_share); v("frame_outlier_rate", x.frame_outlier_rate); v("frame_outlier_spread_m", x.frame_outlier_spread_m);   // GF2; absent ⇒ 1, 0, 0 (BASE)
    v("capped_move_discount", x.capped_move_discount);   // GF2 test hook; absent ⇒ true (a dump recorded before GF2 replays with it ON)
    v("predict_period_s", x.predict_period_s);
    v("door_clearance_gain", x.door_clearance_gain); v("placement_p_against_wall", x.placement_p_against_wall);
    v("volatility_infer", x.volatility_infer); v("volatility_lr", x.volatility_lr);
    v("volatility_sigma", x.volatility_sigma); v("volatility_omega_min", x.volatility_omega_min);
    v("wall_explain_frac", x.wall_explain_frac); v("wall_explain_sigma_m", x.wall_explain_sigma_m);
    v("process_std_m", x.process_std_m); v("process_std_yaw", x.process_std_yaw);
    v("common_mode_pos_std", x.common_mode_pos_std); v("common_mode_size_std", x.common_mode_size_std);
    v("common_mode_yaw_std", x.common_mode_yaw_std);
    v("persistent", x.persistent); v("layer_spread_m", x.layer_spread_m); v("beam", x.beam);
    v("non_interpenetration", x.non_interpenetration); v("concept_class", x.concept_class);   // NI1; absent ⇒ false, "" (BASE)
    v("gn_iters", x.gn_iters); v("gn_iters_max", x.gn_iters_max); v("gn_tol_m", x.gn_tol_m); v("gn_tol_rad", x.gn_tol_rad);
    v("gn_tol_sigma", x.gn_tol_sigma); v("gn_reject_all_for_test", x.gn_reject_all_for_test); v("gn_trace", x.gn_trace);
    v("fd_eps", x.fd_eps); v("jac_slope_clamp", x.jac_slope_clamp);
    v("top_thickness", x.top_thickness); v("leg_radius", x.leg_radius); v("pixel_sigma_over_f", x.pixel_sigma_over_f);
    v("depth_sigma0_m", x.depth_sigma0_m); v("depth_sigma_range_coef", x.depth_sigma_range_coef);
    v("footprint_residual", x.footprint_residual); v("depth_bias_std", x.depth_bias_std);
    v("depth_scale_std", x.depth_scale_std); v("coverage_precision", x.coverage_precision);
    v("coverage_robust_c_m", x.coverage_robust_c_m); v("free_space_precision", x.free_space_precision);
    v("footprint_moment_precision", x.footprint_moment_precision);
    v("footprint_moment_completeness_gain", x.footprint_moment_completeness_gain);
    v("footprint_moment_min_completeness", x.footprint_moment_min_completeness);
    v("cylinder", x.cylinder); v("prior_radius_m", x.prior_radius_m); v("prior_radius_std", x.prior_radius_std);   // cylinder primitive (an older dump lacks them: a box class, as it was)
    rebuilt(v, "diag_cam");   // replay-only diagnostic: the replay tool sets it, a dump never holds it
}

template <class V> void fields(V& v, WallRef& x)
{
    v("ok", x.ok); v("p", x.p); v("n", x.n); v("sigma_m", x.sigma_m); v("length_m", x.length_m); v("room", x.room); v("edge", x.edge);
    // WD1: the wall latent's (offset, direction) prior; a dump recorded before WD1 lacks them (−1, −1, 0: derived, see WallRef)
    v("sigma_off_m", x.sigma_off_m); v("sigma_dir_rad", x.sigma_dir_rad); v("along_m", x.along_m);
}

template <class V> void fields(V& v, rc::ai::LidarRays& x)
{
    v("origin", x.origin); v("endpoints", x.endpoints); v("weights", x.weights); v("precision", x.precision);
    v("robust_c_m", x.robust_c_m); v("surf_eps_m", x.surf_eps_m); v("max_range_m", x.max_range_m);
    v("max_steps", x.max_steps); v("first_crossing", x.first_crossing); v("surface_sigma_m", x.surface_sigma_m);
}

template <class V> void fields(V& v, rc::ai::beam::BeamRays& x)
{
    v("origin", x.origin); v("endpoints", x.endpoints); v("m", x.m); v("kappa", x.kappa); v("q_sum", x.q_sum);
    v("rho_max", x.rho_max); v("sigma_s", x.sigma_s); v("p_f", x.p_f);
    v("q", x.q);   // task 3: the unfloored labels (an older dump lacks it: empty)
}

template <class V> void fields(V& v, rc::ai::beam::NeighbourSolid& x)
{ v("parts", x.parts); v("solid_is_parts", x.solid_is_parts); v("panel_h_m", x.panel_h_m); v("panel_t_m", x.panel_t_m);
  v("hangs", x.hangs); v("known", x.known);
  v("size_mixture", x.size_mixture); }   // size_mixture: NI1 F1 (an older dump lacks it: no outline variant, the box)   // hangs: NI1 final-review I2 (an older dump reads it as false: a fixed base)
template <class V> void fields(V& v, rc::ai::beam::ForeignBox& x)
{
    v("c", x.c); v("H", x.H); v("w", x.w); v("h", x.h); v("yaw", x.yaw); v("std", x.std); v("z0", x.z0); v("cls", x.cls);
    v("solid", x.solid);   // NI1 (an older dump lacks it: missing ⇒ unknown, the object-object term inert)
    v("id", x.id);         // NI1 (an older dump lacks it: missing ⇒ 0)
    v("belief_size", x.belief_size);   // NI1 F1/F2 (an older dump lacks it: zeros ⇒ the published size)
}

template <class V> void fields(V& v, rc::ai::view::Viewpoint& x) { v("phi", x.phi); v("z", x.z); }
template <class V> void fields(V& v, rc::ai::view::ViewAnchor& x) { v("set", x.set); v("a", x.a); v("m_phi", x.m_phi); v("m_z", x.m_z); v("lo", x.lo); v("hi", x.hi); }
template <class V> void fields(V& v, rc::ai::view::ViewState& x)
{
    v("on", x.on); v("cam", x.cam); v("L", x.L); v("cam_xy", x.cam_xy); v("L_xy", x.L_xy);
    v("a_cam", x.a_cam); v("a_lat", x.a_lat); v("a_H", x.a_H);
}

template <class V> void fields(V& v, LidarSensor& x)
{ v("ring_elev_rad", x.ring_elev_rad); v("az_step_rad", x.az_step_rad); v("range_sigma_floor_m", x.range_sigma_floor_m);
  v("range_k_rel", x.range_k_rel); }

template <class V> void fields(V& v, CountableFrame& x)
{
    v("points", x.points); v("R", x.R); v("cam_origin", x.cam_origin); v("has_rays", x.has_rays);
    v("point_azim", x.point_azim); v("chain_cov_xx", x.chain_cov_xx); v("chain_cov_yy", x.chain_cov_yy);
    v("chain_cov_yaw", x.chain_cov_yaw); v("chain_cov_size", x.chain_cov_size); v("moment_extra_var", x.moment_extra_var);
    v("z_top_obs", x.z_top_obs); v("top_censor", x.top_censor); v("wall", x.wall); v("room_axis_ok", x.room_axis_ok); v("room_axis", x.room_axis);
    v("room_polygon", x.room_polygon);
    v("lidar", x.lidar); v("lidar_extra", x.lidar_extra); v("lidar_only", x.lidar_only);
    v("rho_cam", x.rho_cam); v("rho_L", x.rho_L); v("rho_chain", x.rho_chain); v("sigma_pose", x.sigma_pose);
    v("chain_dr", x.chain_dr); v("robot_xy", x.robot_xy); v("camera_xy", x.camera_xy); v("view", x.view);
    v("sig2_cam", x.sig2_cam); v("sig2_L", x.sig2_L); v("fresh_cam", x.fresh_cam); v("fresh_L", x.fresh_L);
    v("fresh_cam_xy", x.fresh_cam_xy); v("run_cam", x.run_cam);
    v("beam", x.beam); v("foreign_boxes", x.foreign_boxes); v("mask_error_rate", x.mask_error_rate);
    v("lidar_sensor", x.lidar_sensor);   // task 3 (an older dump lacks it: not ok ⇒ no SensorModel on the frame)
    v("dt_s", x.dt_s);   // ET1; a dump recorded before ET1 lacks it ⇒ −1, one nominal period (the replay tool warns)
    v("look_weight", x.look_weight);   // FX1; a dump recorded before FX1 lacks it ⇒ 1, one nominal look (BASE)
    v("lidar_look_weight", x.lidar_look_weight);   // FX2; absent ⇒ 1 (BASE)
    v("noise_scale", x.noise_scale);               // GF2: the learned noise scale λ̂ the update ran with; absent ⇒ 1 (BASE)
    v("view_cam", x.view_cam);                     // dining free space: per-pixel neighbour ownership (absent ⇒ the constant ε)
    v("complement", x.complement);                 // dining free space: rebuilt on replay (rebuild_complement; see its fields())
}

template <class V> void fields(V& v, FrontCue& x)
{ v("bearing_rad", x.bearing_rad); v("confidence", x.confidence); v("view_bearing_rad", x.view_bearing_rad); }

// ── Events: one per call that changes the belief ─────────────────────────────────────────────────────────────────────────
// Seed: CountableBelief(state, params) — the fitter's birth (run_inference's lazy init).
struct SeedEv        { std::string node; CountableBeliefState state; CountableBeliefParams params; };
struct BirthPosCovEv { Eigen::Matrix2f excess = Eigen::Matrix2f::Zero(); };   // set_birth_position_cov
struct RoomInteriorEv{ Eigen::Vector2f c = Eigen::Vector2f::Zero(); };        // set_room_interior (written when it changes)
// update(frame); cycle and gated are the fitter's (the ai2 log's `cycle` and `gated`), not read by the belief.
struct UpdateEv      { std::int64_t cycle = 0; bool gated = false; CountableFrame frame; };
// What the LIVE update left: θ, the joint P's diagonal, the GN step count and update()'s return. Not an input: the replay
// tool compares against it (a self-check that the stream holds every call), the test asserts on it.
struct ResultEv      { CountableBeliefState theta; std::vector<double> p_diag; std::int32_t gn_it = 0; float fe = 0.0f; };
struct PredictEv     { float dt_s = -1.0f; };                                  // predict(dt_s) (ET1; absent in older dumps ⇒ −1)
struct InflateEv     { float dt_s = 0.0f, dt_nominal_s = 0.0f; };             // inflate_for_age(dt_s, dt_nominal_s)
struct RestoreEv     {};   // the step bound rejected the last update: the belief goes back to its state before it
struct ResolveFrontEv{ FrontCue cue; float weight = 1.0f; };                   // resolve_front(cue, weight)
struct ModePriorEv   { Eigen::Vector4f logodds = Eigen::Vector4f::Zero(); };  // set_birth_mode_logodds (WF1 round 1)
// OF1 Task 8: a rests_on instance's staged base (the support mixture's moment match, countable_support_stager.h) — set_support_base.
// Written when it changes, before the update that reads it; never for a floor-anchored or hanging class.
struct SpanEv        { float base_m = 0.0f, base_var = 0.0f; };
// 12-28: the learned own height of a hanging object (countable_own_height.h) — set_own_height. Written like SpanEv.
struct OwnHeightEv   { float extent_m = 0.0f, extent_var = 0.0f; };

template <class V> void fields(V& v, SeedEv& x)         { v("node", x.node); v("state", x.state); v("params", x.params); }
template <class V> void fields(V& v, BirthPosCovEv& x)  { v("excess", x.excess); }
template <class V> void fields(V& v, RoomInteriorEv& x) { v("c", x.c); }
template <class V> void fields(V& v, UpdateEv& x)       { v("cycle", x.cycle); v("gated", x.gated); v("frame", x.frame); }
template <class V> void fields(V& v, ResultEv& x)       { v("theta", x.theta); v("p_diag", x.p_diag); v("gn_it", x.gn_it); v("fe", x.fe); }
template <class V> void fields(V& v, PredictEv& x)      { v("dt_s", x.dt_s); }
template <class V> void fields(V& v, InflateEv& x)      { v("dt_s", x.dt_s); v("dt_nominal_s", x.dt_nominal_s); }
template <class V> void fields(V&, RestoreEv&)          {}
template <class V> void fields(V& v, ResolveFrontEv& x) { v("cue", x.cue); v("weight", x.weight); }
template <class V> void fields(V& v, ModePriorEv& x)    { v("logodds", x.logodds); }
template <class V> void fields(V& v, SpanEv& x)         { v("base_m", x.base_m); v("base_var", x.base_var); }
template <class V> void fields(V& v, OwnHeightEv& x)    { v("extent_m", x.extent_m); v("extent_var", x.extent_var); }

using Event = std::variant<SeedEv, BirthPosCovEv, RoomInteriorEv, UpdateEv, ResultEv, PredictEv, InflateEv, RestoreEv,
                           ResolveFrontEv, ModePriorEv, SpanEv, OwnHeightEv>;
// The on-disk event type is the variant index + 1 (0 is never written). Append new events at the END only.
template <class E, std::size_t I = 0> constexpr std::uint32_t event_type()
{
    if constexpr (std::is_same_v<std::variant_alternative_t<I, Event>, E>) return static_cast<std::uint32_t>(I) + 1u;
    else return event_type<E, I + 1>();
}

// ── Encoding ────────────────────────────────────────────────────────────────────────────────────────────────────────────
namespace detail
{
struct Counter { int n = 0; template <class T> void operator()(const char*, T&) { ++n; } };   // the STORED fields (the encoder's count)
// Every listed member, the rebuilt ones included (field_count, the completeness check against Boost.PFR).
struct MemberCounter : Counter { void rebuilt(const char*) { ++n; } };
template <class T> concept Record = requires(Counter& c, T& t) { fields(c, t); };
template <class T> concept Scalar = std::is_arithmetic_v<T>;
template <class T> struct is_fixed_eigen : std::false_type {};
template <class S, int R, int C, int O, int MR, int MC>
struct is_fixed_eigen<Eigen::Matrix<S, R, C, O, MR, MC>> : std::bool_constant<(R > 0 and C > 0 and std::is_arithmetic_v<S>)> {};
template <class T> concept FixedEigen = is_fixed_eigen<T>::value;
template <class T> concept Raw = Scalar<T> or FixedEigen<T>;     // stored as its bytes
template <class T> struct is_std_array : std::false_type {};
template <class T, std::size_t N> struct is_std_array<std::array<T, N>> : std::true_type {};

struct Out
{
    std::string b;
    void bytes(const void* p, std::size_t n) { b.append(static_cast<const char*>(p), n); }
    template <class T> void pod(const T& v) { bytes(&v, sizeof v); }
};

template <class T> void enc(Out& o, const T& v);

template <Record T> void enc_record(Out& o, const T& rec)
{
    T& r = const_cast<T&>(rec);   // fields() takes a non-const reference; the encoder only reads
    Counter c;
    fields(c, r);
    o.pod(static_cast<std::uint32_t>(c.n));
    const auto field = [&o]<class F>(const char* name, F& f)
    {
        const std::uint16_t nl = static_cast<std::uint16_t>(std::strlen(name));
        o.pod(nl);
        o.bytes(name, nl);
        const std::size_t at = o.b.size();
        o.pod(std::uint64_t{0});                             // the value's length, patched below
        enc(o, f);
        const std::uint64_t len = o.b.size() - at - sizeof(std::uint64_t);
        std::memcpy(o.b.data() + at, &len, sizeof len);
    };
    fields(field, r);
}

template <class T> void enc(Out& o, const T& v)
{
    if constexpr (std::is_same_v<T, bool>) o.pod(static_cast<std::uint8_t>(v ? 1 : 0));
    else if constexpr (Scalar<T>) o.pod(v);
    else if constexpr (FixedEigen<T>) o.bytes(v.data(), sizeof(typename T::Scalar) * T::RowsAtCompileTime * T::ColsAtCompileTime);
    else if constexpr (std::is_same_v<T, std::string>) { o.pod(static_cast<std::uint64_t>(v.size())); o.bytes(v.data(), v.size()); }
    else if constexpr (is_std_array<T>::value) { for (const auto& e : v) enc(o, e); }
    else if constexpr (Record<T>) enc_record(o, v);
    else
    {   // std::vector<E> or std::optional<E>
        if constexpr (requires { v.has_value(); })
        {
            o.pod(static_cast<std::uint8_t>(v.has_value() ? 1 : 0));
            if (v.has_value()) enc(o, *v);
        }
        else
        {
            o.pod(static_cast<std::uint64_t>(v.size()));
            using E = typename T::value_type;
            if constexpr (Raw<E> and not std::is_same_v<E, bool>)
                o.bytes(v.data(), v.size() * sizeof(E));
            else
                for (const auto& e : v) enc(o, e);
        }
    }
}

// What a reader noticed (dotted paths): fields the code has but the dump lacks (default kept), fields the dump has but
// the code lacks (skipped), and fields whose stored size or shape disagrees with the code's type (left at default).
struct Diag { std::set<std::string> missing, unknown, bad; };

struct In
{
    const char* p = nullptr;
    const char* end = nullptr;
    bool ok = true;
    bool take(void* dst, std::size_t n)
    {
        if (not ok or std::size_t(end - p) < n) { ok = false; return false; }
        std::memcpy(dst, p, n);
        p += n;
        return true;
    }
    template <class T> bool pod(T& v) { return take(&v, sizeof v); }
};

template <class T> void dec(In& in, T& v, Diag& d, const std::string& path);

template <Record T> void dec_record(In& in, T& r, Diag& d, const std::string& path)
{
    std::uint32_t n = 0;
    if (not in.pod(n)) return;
    struct Slot { std::string name; const char* p; std::uint64_t len; bool used = false; };
    std::vector<Slot> entries;
    entries.reserve(n);
    for (std::uint32_t i = 0; i < n and in.ok; ++i)
    {
        std::uint16_t nl = 0;
        if (not in.pod(nl)) return;
        std::string name(nl, '\0');
        if (not in.take(name.data(), nl)) return;
        std::uint64_t len = 0;
        if (not in.pod(len) or std::uint64_t(in.end - in.p) < len) { in.ok = false; return; }
        entries.push_back({std::move(name), in.p, len});
        in.p += len;
    }
    const auto field = [&]<class F>(const char* name, F& f)
    {
        const std::string sub = path.empty() ? std::string(name) : path + "." + name;
        for (auto& s : entries)
            if (s.name == name)
            {
                s.used = true;
                In fin{s.p, s.p + s.len};
                F tmp = f;
                dec(fin, tmp, d, sub);
                if (fin.ok and fin.p == fin.end) f = std::move(tmp);
                else d.bad.insert(sub);
                return;
            }
        d.missing.insert(sub);
    };
    fields(field, r);
    for (const auto& s : entries)
        if (not s.used) d.unknown.insert(path.empty() ? s.name : path + "." + s.name);
}

template <class T> void dec(In& in, T& v, Diag& d, const std::string& path)
{
    if constexpr (std::is_same_v<T, bool>) { std::uint8_t b = 0; in.pod(b); v = b != 0; }
    else if constexpr (Scalar<T>) in.pod(v);
    else if constexpr (FixedEigen<T>) in.take(v.data(), sizeof(typename T::Scalar) * T::RowsAtCompileTime * T::ColsAtCompileTime);
    else if constexpr (std::is_same_v<T, std::string>)
    {
        std::uint64_t n = 0;
        if (not in.pod(n) or std::uint64_t(in.end - in.p) < n) { in.ok = false; return; }
        v.assign(in.p, n);
        in.p += n;
    }
    else if constexpr (is_std_array<T>::value) { for (auto& e : v) dec(in, e, d, path); }
    else if constexpr (Record<T>) dec_record(in, v, d, path);
    else if constexpr (requires { v.has_value(); })
    {
        std::uint8_t has = 0;
        if (not in.pod(has)) return;
        if (has == 0) { v.reset(); return; }
        typename T::value_type e{};
        dec(in, e, d, path);
        v = std::move(e);
    }
    else
    {
        std::uint64_t n = 0;
        if (not in.pod(n)) return;
        using E = typename T::value_type;
        if constexpr (Raw<E> and not std::is_same_v<E, bool>)
        {
            if (std::uint64_t(in.end - in.p) / sizeof(E) < n) { in.ok = false; return; }
            v.resize(n);
            in.take(v.data(), n * sizeof(E));
        }
        else
        {
            v.clear();
            for (std::uint64_t i = 0; i < n and in.ok; ++i) { E e{}; dec(in, e, d, path); v.push_back(std::move(e)); }
        }
    }
}
}   // namespace detail

// The number of fields() lines of a recorded struct (the tests compare it with Boost.PFR's member count).
template <detail::Record T> int field_count() { T t{}; detail::MemberCounter c; fields(c, t); return c.n; }

// One event's payload, encoded / decoded alone (the tests use these to exercise the by-name reader).
template <detail::Record T> std::string encode(const T& rec) { detail::Out o; detail::enc_record(o, rec); return std::move(o.b); }
template <detail::Record T> bool decode(std::string_view bytes, T& rec, detail::Diag& d)
{
    detail::In in{bytes.data(), bytes.data() + bytes.size()};
    detail::dec_record(in, rec, d, "");
    return in.ok and in.p == in.end;
}
using Diag = detail::Diag;

// ── Writer: the fitter's tap, one per instance birth ────────────────────────────────────────────────────────────────────
class Writer
{
public:
    // nullptr when the file cannot be created (the caller logs once and runs without a dump).
    static std::shared_ptr<Writer> open(const std::string& path)
    {
        auto w = std::shared_ptr<Writer>(new Writer);
        w->f_.open(path, std::ios::binary | std::ios::trunc);
        w->f_.imbue(std::locale::classic());   // binary, but never a locale on a data file
        if (not w->f_) return nullptr;
        w->path_ = path;
        w->f_.write(kMagic, sizeof kMagic);
        w->f_.write(reinterpret_cast<const char*>(&kVersion), sizeof kVersion);
        w->f_.flush();
        w->check();   // a full or read-only target fails here already: the writer is inert from the start
        return w;
    }
    void seed(const std::string& node, const CountableBeliefState& s, const CountableBeliefParams& p) { put(SeedEv{node, s, p}); }
    void birth_pos_cov(const Eigen::Matrix2f& excess) { put(BirthPosCovEv{excess}); }
    void mode_prior(const Eigen::Vector4f& lo) { put(ModePriorEv{lo}); }
    void support_base(float base_m, float base_var)
    {
        if (base_ and base_->first == base_m and base_->second == base_var) return;   // unchanged: the same belief either way
        base_ = std::pair{base_m, base_var};
        put(SpanEv{base_m, base_var});
    }
    void own_height(float extent_m, float extent_var)
    {
        if (own_ and own_->first == extent_m and own_->second == extent_var) return;
        own_ = std::pair{extent_m, extent_var};
        put(OwnHeightEv{extent_m, extent_var});
    }
    void room_interior(const Eigen::Vector2f& c)
    {
        if (room_ and *room_ == c) return;   // unchanged: the belief's state is the same with or without the call
        room_ = c;
        put(RoomInteriorEv{c});
    }
    // A harness hook (tools/multiview, MV_CYL): called with every frame the fitter hands the belief, before the dump encodes it. Unset in
    // the agent and everywhere else; setting it changes nothing the writer writes.
    static inline std::function<void(const CountableFrame&)> tap;   // static: the first frame is written inside the birth call that opens the writer
    void update(std::int64_t cycle, bool gated, const CountableFrame& f)
    {
        if (tap) tap(f);
        if (dead_) return;
        // Encoded in place (a bed's frame is ~35k points): the event is written without copying the frame.
        detail::Out o;
        o.b.reserve(64 + f.points.size() * 16 + f.beam.endpoints.size() * 40);
        UpdateEv head{cycle, gated, {}};
        const auto field = [&]<class F>(const char* name, const F& v)
        {
            const std::uint16_t nl = static_cast<std::uint16_t>(std::strlen(name));
            o.pod(nl); o.bytes(name, nl);
            const std::size_t at = o.b.size();
            o.pod(std::uint64_t{0});
            detail::enc(o, v);
            const std::uint64_t len = o.b.size() - at - sizeof(std::uint64_t);
            std::memcpy(o.b.data() + at, &len, sizeof len);
        };
        detail::Counter c;
        fields(c, head);
        o.pod(static_cast<std::uint32_t>(c.n));
        field("cycle", head.cycle);
        field("gated", head.gated);
        field("frame", f);
        write(event_type<UpdateEv>(), o.b);
    }
    void result(const CountableBelief& b, float fe)
    {
        ResultEv r;
        r.theta = b.state();
        const auto& P = b.joint_covariance();
        r.p_diag.resize(static_cast<std::size_t>(P.rows()));
        for (int i = 0; i < P.rows(); ++i) r.p_diag[static_cast<std::size_t>(i)] = P(i, i);
        r.gn_it = b.last_gn_iters();
        r.fe = fe;
        put(r);
    }
    void predict(float dt_s = -1.0f) { put(PredictEv{dt_s}); }
    void inflate(float dt_s, float dt_nominal_s) { put(InflateEv{dt_s, dt_nominal_s}); }
    void restore() { put(RestoreEv{}); }
    void resolve_front(const FrontCue& cue, float weight) { put(ResolveFrontEv{cue, weight}); }

    const std::string& path() const { return path_; }
    // A write failed (disk full, read-only, I/O error): the dump is TRUNCATED at the last whole event before failure(), every
    // later call is a no-op, and the failure was logged once. The belief is never affected.
    bool dead() const { return dead_; }
    const std::string& failure() const { return failure_; }
    int failure_logs() const { return failure_logs_; }
    std::uint64_t bytes_written() const { return bytes_; }
    std::uint64_t last_event_bytes() const { return last_; }
    // Whole events written so far (the seed included): the tracker tape records it per cycle, so a replay steps this stream to
    // exactly the point the live tracker saw (countable_tracker_tape.h, TR1). A count, not a format change.
    std::uint64_t events() const { return events_; }

private:
    Writer() = default;
    template <class E> void put(const E& e) { write(event_type<E>(), encode(e)); }
    void write(std::uint32_t type, const std::string& payload)
    {
        if (dead_) return;
        const std::uint64_t len = payload.size();
        f_.write(reinterpret_cast<const char*>(&type), sizeof type);
        f_.write(reinterpret_cast<const char*>(&len), sizeof len);
        f_.write(payload.data(), static_cast<std::streamsize>(payload.size()));
        f_.flush();   // a crashed agent leaves a dump that replays up to its last whole event
        if (not check()) return;
        last_ = sizeof type + sizeof len + len;
        bytes_ += last_;
        ++events_;
    }
    // After every write + flush: on a stream failure go inert and log ONCE (path, errno), so a truncated dump is visible in
    // the agent's log and cannot pass for a complete one.
    bool check()
    {
        if (f_) return true;
        const int err = errno;
        dead_ = true;
        failure_ = "Model.ReplayDump: write to " + path_ + " FAILED (errno " + std::to_string(err) + ": " + std::strerror(err)
                   + ") after " + std::to_string(bytes_) + " bytes; the dump is TRUNCATED there and no further events are written";
        std::printf("%s\n", failure_.c_str());
        std::fflush(stdout);
        ++failure_logs_;
        return false;
    }
    std::ofstream f_;
    std::string path_;
    std::optional<Eigen::Vector2f> room_;
    std::optional<std::pair<float, float>> base_;   // the last SpanEv written (support_base)
    std::optional<std::pair<float, float>> own_;    // the last OwnHeightEv written (own_height)
    std::uint64_t bytes_ = 0, last_ = 0, events_ = 0;
    bool dead_ = false;
    std::string failure_;
    int failure_logs_ = 0;
};

// ── Reader: one event at a time (a tour's dump can be large) ─────────────────────────────────────────────────────────────
class Reader
{
public:
    // false (with error()) when the file is missing, not a replay dump, or of an unknown version (only 1..kVersion).
    bool open(const std::string& path)
    {
        f_.open(path, std::ios::binary | std::ios::ate);
        if (not f_) { err_ = "cannot open " + path; return false; }
        size_ = static_cast<std::uint64_t>(f_.tellg());
        f_.seekg(0);
        char magic[8]{};
        std::uint32_t ver = 0;
        f_.read(magic, sizeof magic);
        f_.read(reinterpret_cast<char*>(&ver), sizeof ver);
        if (not f_ or std::memcmp(magic, kMagic, sizeof kMagic) != 0) { err_ = path + " is not a replay dump"; return false; }
        if (ver < 1 or ver > kVersion) { err_ = path + " has format version " + std::to_string(ver) + ", this reader knows up to "
                                     + std::to_string(kVersion); return false; }
        version_ = ver;
        return true;
    }
    // The next whole event; false at the end (a truncated last event — a crashed agent — ends the stream, error() says so).
    bool next(Event& e)
    {
        std::uint32_t type = 0;
        for (;;)   // skip event types newer than this reader (iteratively)
        {
            std::uint64_t len = 0;
            if (not f_.read(reinterpret_cast<char*>(&type), sizeof type)) return false;   // a clean end
            if (not f_.read(reinterpret_cast<char*>(&len), sizeof len)) { err_ = "truncated event header"; return false; }
            const std::uint64_t at = static_cast<std::uint64_t>(f_.tellg());
            if (len > size_ - std::min(at, size_))
            {
                err_ = "truncated last event (" + std::to_string(len) + " bytes announced, "
                       + std::to_string(size_ - std::min(at, size_)) + " left in the file)";
                return false;
            }
            buf_.resize(len);
            if (not f_.read(buf_.data(), static_cast<std::streamsize>(len))) { err_ = "truncated last event"; return false; }
            if (type >= 1 and type <= std::variant_size_v<Event>) break;
            ++skipped_;
        }
        bool ok = false;
        const auto decode_as = [&]<std::size_t I>(std::integral_constant<std::size_t, I>)
        {
            if (type != I + 1) return;
            std::variant_alternative_t<I, Event> v{};
            ok = decode(buf_, v, diag_);
            e = std::move(v);
        };
        [&]<std::size_t... Is>(std::index_sequence<Is...>)
        { (decode_as(std::integral_constant<std::size_t, Is>{}), ...); }(std::make_index_sequence<std::variant_size_v<Event>>{});
        if (not ok) { err_ = "malformed event of type " + std::to_string(type); return false; }
        return true;
    }
    const Diag& diag() const { return diag_; }
    const std::string& error() const { return err_; }
    std::uint32_t version() const { return version_; }
    int skipped_events() const { return skipped_; }

private:
    std::ifstream f_;
    std::string buf_, err_;
    Diag diag_;
    std::uint32_t version_ = 0;
    std::uint64_t size_ = 0;
    int skipped_ = 0;
};

// ── The camera mask complement's functions, rebuilt from the recorded inputs (object replay bench, Task 1b) ───────────────────
// project = rc::image::project_room_to_frame (project_to_zed's arithmetic, the agent's own function) over the recorded pinhole
// camera (rc::image::pinhole_project, CameraAPI::project's pinhole branch); signed_px = MaskMembership::build(the recorded mask
// pixels) — the same calls build_complement makes on the same values, so the term replays bit for bit; the occluders' neighbours
// = the frame's foreign_boxes, as build_complement stages them. true when rebuilt. false (the term stays OFF on replay) when the
// frame has no complement, when the dump predates the recorded inputs (camera model unknown: see fields(MaskComplement)), or for
// a 360 camera (not rebuilt: its CameraAPI projection is not copied here; the ZED is a pinhole).
inline bool rebuild_complement(CountableFrame& f)
{
    if (not f.complement) return false;
    auto& mc = *f.complement;
    const auto& src = mc.source;
    if (src.camera.model != rc::image::kModelPinhole) return false;
    auto mm = rc::MaskMembership::build(std::span<const Eigen::Vector2f>(src.mask_pixels));
    if (mm.empty()) return false;
    mc.project = [T = src.zed_T_room, cols = int(src.cols), rows = int(src.rows), cam = src.camera](const Eigen::Vector3f& p)
    {
        return rc::image::project_room_to_frame(T, p, cols, rows, cam.width, cam.height,
                                                [&cam](const Eigen::Vector3d& q) { return rc::image::pinhole_project(cam, q); });
    };
    mc.signed_px = [mm = std::move(mm)](float c, float r) { return mm.signed_distance_px(c, r); };
    mc.occluders.neighbours = f.foreign_boxes;
    return true;
}

// The probe guard: how many of the recorded live CameraAPI::project samples the replay's pinhole copy does NOT reproduce bit for
// bit (0 when none were recorded, or for a frame without a complement). Non-zero = libdsr's projection drifted from the copy in
// countable_image_projection.h: the complement replays, but not as it ran live — the tools say so loudly.
inline int complement_probe_mismatches(const CountableFrame& f)
{
    if (not f.complement) return 0;
    const auto& src = f.complement->source;
    int bad = int(src.probe_cam.size() != src.probe_uv.size());
    for (std::size_t i = 0; i < std::min(src.probe_cam.size(), src.probe_uv.size()); ++i)
    {
        const Eigen::Vector2d uv = rc::image::pinhole_project(src.camera, src.probe_cam[i]);
        bad += std::memcmp(uv.data(), src.probe_uv[i].data(), 2 * sizeof(double)) != 0;
    }
    return bad;
}

// ── Player: rebuilds the belief from the seed and re-runs every call through the CURRENT engine ──────────────────────────
// on_update(const UpdateEv&, const CountableBelief& after, float fe) runs after each replayed update; on_result(const
// ResultEv& live, const CountableBelief& replayed) after each recorded live result (the same update's). Returns false on
// a stream error (reader.error()) or an event before the seed. on_change(const CountableBelief&), when given, runs after
// EVERY event that changes the belief (predicts, ageing and restores included), e.g. to track σ between updates.
// on_frame(CountableFrame&), when given, may rewrite each recorded frame BEFORE it is replayed (a tool re-staging an input
// whose rule changed since the dump was recorded; the live result then measures that change). After on_frame, each frame's mask
// complement is rebuilt (rebuild_complement), so its neighbours are the frame's foreign_boxes as on_frame left them.
struct NoChange { void operator()(const CountableBelief&) const {} };
struct NoFrame  { void operator()(CountableFrame&) const {} };
struct NoSeed   { void operator()(SeedEv&) const {} };
// on_seed(SeedEv&), when given, may rewrite the recorded seed (its params) before the belief is built from it.
// on_restore(const CountableBelief&), when given, runs after a RestoreEv (the last update was rejected and undone).
// on_seeded(CountableBelief&), when given, runs once on the belief just built from the seed (before any other event): a tool that
// re-derives the birth (CB1's counterfactual rebirth) sets the birth position covariance the recorded stream does not hold.
struct NoSeeded { void operator()(CountableBelief&) const {} };
template <class OnUpdate, class OnResult, class OnChange = NoChange, class OnFrame = NoFrame, class OnSeed = NoSeed,
          class OnRestore = NoChange, class OnSeeded = NoSeeded>
bool play(Reader& reader, CountableBelief& b, OnUpdate&& on_update, OnResult&& on_result, OnChange&& on_change = {},
          OnFrame&& on_frame = {}, OnSeed&& on_seed = {}, OnRestore&& on_restore = {}, OnSeeded&& on_seeded = {})
{
    bool seeded = false;
    CountableBelief pre;   // the belief before the last update (RestoreEv)
    Event e;
    while (reader.next(e))
    {
        if (auto* s = std::get_if<SeedEv>(&e)) { on_seed(*s); b = CountableBelief(s->state, s->params); on_seeded(b); seeded = true; continue; }
        if (not seeded) return false;
        std::visit([&]<class E>(E& ev)
        {
            if constexpr (std::is_same_v<E, BirthPosCovEv>) b.set_birth_position_cov(ev.excess);
            else if constexpr (std::is_same_v<E, RoomInteriorEv>) b.set_room_interior(ev.c);
            else if constexpr (std::is_same_v<E, UpdateEv>)
            {
                pre = b;
                on_frame(ev.frame);
                rebuild_complement(ev.frame);
                const float fe = b.update(ev.frame);
                on_update(ev, std::as_const(b), fe);
            }
            else if constexpr (std::is_same_v<E, ResultEv>) on_result(ev, std::as_const(b));
            else if constexpr (std::is_same_v<E, PredictEv>) b.predict(ev.dt_s);
            else if constexpr (std::is_same_v<E, InflateEv>) b.inflate_for_age(ev.dt_s, ev.dt_nominal_s);
            else if constexpr (std::is_same_v<E, RestoreEv>) { b = pre; on_restore(std::as_const(b)); }
            else if constexpr (std::is_same_v<E, ResolveFrontEv>) b.resolve_front(ev.cue, ev.weight);
            else if constexpr (std::is_same_v<E, ModePriorEv>) b.set_birth_mode_logodds(ev.logodds);
            else if constexpr (std::is_same_v<E, SpanEv>) b.set_support_base(ev.base_m, ev.base_var);
            else if constexpr (std::is_same_v<E, OwnHeightEv>) b.set_own_height(ev.extent_m, ev.extent_var);
            if constexpr (not std::is_same_v<E, ResultEv>) on_change(std::as_const(b));
        }, e);
    }
    return seeded and reader.error().empty();
}

// One stream stepped event by event (the tracker replay, TR1: tools/replay/tracker_replay.cpp): play()'s calls without its
// callbacks, so the belief can be read at any recorded point of the stream (Writer::events()). Each live ResultEv is checked
// against the replayed belief bit for bit (result_mismatches).
class Stepper
{
public:
    // on_seed, when set, may rewrite the recorded seed (its params) before the belief is built from it: a test's stand-in for a
    // code change to the engine (tracker replay, final fix C1: an engine-VALUE-only change).
    std::function<void(SeedEv&)> on_seed;
    bool open(const std::string& path) { return reader_.open(path); }
    // Read and apply events until `n` whole events have been read (the seed is the first). false when the stream ends or fails
    // before that (reader().error()) or an event precedes the seed.
    bool advance_to(std::uint64_t n)
    {
        Event e;
        while (at_ < n)
        {
            if (not reader_.next(e)) return false;
            ++at_;
            if (auto* s = std::get_if<SeedEv>(&e))
            {
                if (on_seed) on_seed(*s);
                b_ = CountableBelief(s->state, s->params);
                seeded_ = true;
                continue;
            }
            if (not seeded_) return false;
            std::visit([&]<class E>(E& ev)
            {
                if constexpr (std::is_same_v<E, BirthPosCovEv>) b_.set_birth_position_cov(ev.excess);
                else if constexpr (std::is_same_v<E, RoomInteriorEv>) b_.set_room_interior(ev.c);
                else if constexpr (std::is_same_v<E, UpdateEv>)
                {
                    pre_ = b_;
                    if (ev.frame.complement)
                    {
                        ++complements_;
                        complements_unrecorded_ += ev.frame.complement->source.camera.model == rc::image::kModelUnknown;
                        complements_rebuilt_ += rebuild_complement(ev.frame);
                        complement_probe_frames_ += complement_probe_mismatches(ev.frame) > 0;
                    }
                    b_.update(ev.frame);
                    ++updates_;
                    if (not ev.frame.points.empty()) rho_cam_ = ev.frame.rho_cam[0];   // the camera measured
                }
                else if constexpr (std::is_same_v<E, ResultEv>)
                {
                    if (std::memcmp(&ev.theta, &b_.state(), sizeof ev.theta) != 0) ++result_mismatches_;
                    ++results_;
                }
                else if constexpr (std::is_same_v<E, PredictEv>) b_.predict(ev.dt_s);
                else if constexpr (std::is_same_v<E, InflateEv>) b_.inflate_for_age(ev.dt_s, ev.dt_nominal_s);
                else if constexpr (std::is_same_v<E, RestoreEv>) b_ = pre_;
                else if constexpr (std::is_same_v<E, ResolveFrontEv>) b_.resolve_front(ev.cue, ev.weight);
                else if constexpr (std::is_same_v<E, ModePriorEv>) b_.set_birth_mode_logodds(ev.logodds);
                else if constexpr (std::is_same_v<E, SpanEv>) b_.set_support_base(ev.base_m, ev.base_var);
                else if constexpr (std::is_same_v<E, OwnHeightEv>) b_.set_own_height(ev.extent_m, ev.extent_var);
            }, e);
        }
        return true;
    }
    bool seeded() const { return seeded_; }
    const CountableBelief& belief() const { return b_; }
    CountableBelief& belief_mut() { return b_; }   // between events: a scripted answer (countable_answer_script.h). The address is the Stepper's
    std::uint64_t at() const { return at_; }
    int updates() const { return updates_; }
    // The camera's viewpoint correlation in the updates since the last call (1: no camera update), as CountableInstance::dbg_rho_cam.
    float take_rho_cam() { return std::exchange(rho_cam_, 1.0f); }
    int results() const { return results_; }
    int result_mismatches() const { return result_mismatches_; }
    // Updates whose frame carried a mask complement, and how many of those were rebuilt (the rest replay with the term OFF).
    int complements() const { return complements_; }
    int complements_rebuilt() const { return complements_rebuilt_; }
    // ... and how many failed the probe guard (complement_probe_mismatches > 0: libdsr drifted from the replay's pinhole copy).
    int complement_probe_frames() const { return complement_probe_frames_; }
    // ... and how many carry no recorded inputs (camera model unknown: a dump from before Task 1b, whose complement can never be
    // rebuilt — the term replays OFF there, as a property of the TAPE, not of this build)
    int complements_unrecorded() const { return complements_unrecorded_; }
    const Reader& reader() const { return reader_; }

private:
    Reader reader_;
    CountableBelief b_, pre_;
    float rho_cam_ = 1.0f;
    bool seeded_ = false;
    std::uint64_t at_ = 0;
    int updates_ = 0, results_ = 0, result_mismatches_ = 0, complements_ = 0, complements_rebuilt_ = 0;
    int complement_probe_frames_ = 0, complements_unrecorded_ = 0;
};

// The first camera frame's points of a dump (a stand-in for the birth cloud, which the dump does not record: the birth happens
// before the stream opens). Empty when the dump has none. F1 round 6.2's seed-H rule replays through it.
inline std::vector<Eigen::Vector3f> first_camera_points(const std::string& path)
{
    Reader r;
    if (not r.open(path)) return {};
    Event e;
    while (r.next(e))
        if (const auto* u = std::get_if<UpdateEv>(&e); u and not u->frame.points.empty()) return u->frame.points;
    return {};
}

}   // namespace rc::replay
