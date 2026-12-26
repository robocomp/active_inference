// countable_belief_params.h — the ONE builder of a countable class's CountableBeliefParams from its loaded config (UB1, 12-09).
//
// Lifted verbatim out of CountableFitter (it used to be built inline there) so that a synthetic test builds the belief EXACTLY as the
// agent does: a hand-copied builder in a test silently drops fields (the potted-plant diagnosis found one that left symmetric,
// depth_obs_band_m, clutter_scale_m, camera_visibility and gn_iters at their struct defaults). Two inputs are agent state, not config:
//   have_room_geometry — whether a room polygon was pushed this session (the wall explain-away component is OFF without one);
//   beam               — the beam model of the persistent rays (built from the graph's sensor model in the fitter's constructor).
#pragma once
#include "countable_belief.h"   // rc::CountableBeliefParams
#include "countable_config.h"   // rc::CountableConfig
#include "countable_model.h"    // CountableModel::TOP_THICKNESS / LEG_RADIUS

namespace rc
{
inline CountableBeliefParams countable_belief_params(const CountableConfig& cfg, bool have_room_geometry,
                                                     const rc::ai::beam::BeamConfig& beam)
{
    CountableBeliefParams p;
    p.sigma_base_m    = cfg.ai2_sigma_base_m;
    p.range_noise_lat_per_m = cfg.ai2_range_noise_lat_per_m;
    p.clutter_frac    = cfg.ai2_clutter_frac;
    p.clutter_scale_m = cfg.ai2_clutter_scale_m;
    p.prior_size_std  = cfg.ai2_prior_size_std;
    p.prior_footprint_m   = cfg.ai2_prior_footprint_m;
    p.prior_footprint_std = cfg.ai2_prior_footprint_std;
    p.prior_depth_std     = cfg.ai2_prior_depth_std;
    p.prior_depth_m       = cfg.ai2_prior_depth_m;
    p.set_span(cfg.birth_span());   // the class's BIRTH span (K1, OF1): floor-anchored, hanging or rests_on (extent, rests, base_m, base_var);
                                    // an existing instance overrides it with its own span (CountableFitter::run_inference)
    // OF1 Task 7: the bottom face's contact σ (Model.SupportContactSigmaM), read only by a rests_on span; 0 (the default) otherwise
    if (cfg.support_block.has_value()) p.support_contact_sigma_m = cfg.support_contact_sigma_m;
    p.wall_flush_prior    = cfg.ai2_wall_flush_prior;
    p.symmetric           = cfg.shape_symmetric;   // K2c: [shape] symmetry = "c2v" (a table: the four yaw modes are one body)
    p.room_axis_std       = cfg.ai2_room_axis_std_deg * 0.017453293f;
    p.headboard_h_m       = cfg.ai2_headboard_h_m;
    p.headboard_t_m       = cfg.ai2_headboard_t_m;
    p.shape_parts         = cfg.shape_parts;   // the solid: one table for the SDF, the beam parts and the carve (K2a)
    p.solid_parts         = cfg.solid_parts;
    p.shape_proportions   = cfg.shape_proportions;   // the class proportions, ρ = 1 latents (K2a-L)
    p.face_observations   = cfg.face_observations;   // step 3b
    p.face_occlusion      = cfg.face_occlusion;      // step 3
    p.face_resolved       = cfg.face_resolved;       // 2026-12-20
    p.lidar_face_observations = cfg.lidar_face_observations;   // 2026-12-20
    p.room_axis_quarter   = cfg.room_axis_quarter;   // 2026-12-21
    p.size_from_prior     = cfg.size_from_prior;     // 2026-12-21
    p.camera_visibility   = cfg.camera_visibility;   // TB1 r1 (C1): the camera scores the surface its rays see
    p.size_mixture        = cfg.size_mixture;        // TB1: the class size prior as a type × swap mixture (empty = one Gaussian)
    p.prior_height_m      = cfg.ai2_prior_height_m;
    p.prior_height_std    = cfg.ai2_prior_height_std;
    p.cylinder            = cfg.cylinder;            // Task 6: [model] shape = "cylinder"
    p.prior_radius_m      = cfg.prior_radius_m;
    p.prior_radius_std    = cfg.prior_radius_std;
    p.depth_unobs_precision = cfg.ai2_depth_unobs_precision;
    p.depth_obs_band_m      = cfg.ai2_depth_obs_band_m;
    p.top_no_float_precision = cfg.ai2_top_no_float_precision;
    p.top_no_float_margin_m  = cfg.ai2_top_no_float_margin_m;
    p.wall_precision          = cfg.ai2_wall_precision;
    p.wall_reach_m            = cfg.ai2_wall_reach_m;
    p.wall_no_cross_precision = cfg.ai2_wall_no_cross_precision;
    p.wall_no_cross_margin_m  = cfg.ai2_wall_no_cross_margin_m;
    p.wall_standoff_m         = cfg.wall_standoff_m;       // [prior.attachment] standoff (F1.4; the persistent path's flush prior)
    p.wall_standoff_std_m     = cfg.wall_standoff_std_m;
    p.move_rate_per_day       = cfg.move_rate_per_day;     // [prior.permanence] (F1 round 6): the volatility's hyperprior
    p.move_scale_m            = cfg.move_scale_m;
    p.move_scale_rad          = cfg.move_scale_rad;
    p.replace_share           = cfg.replace_share;         // GF2: [prior.permanence].replace_share (1 when absent)
    p.frame_outlier_rate      = cfg.frame_outlier_rate;    // GF2: GF1's π_o, so the engine's move posterior is three-way
    p.frame_outlier_spread_m  = cfg.tracker_gate_fallback_m;   // GF1's σ_o (the association gate's radius), as the fitter passes it
    if (cfg.ai2_age_nominal_dt_s > 0.0f) p.predict_period_s = cfg.ai2_age_nominal_dt_s;
    // The wall may only explain away mask points to the extent the room itself is trusted: with no room
    // polygon pushed this session there is nothing to explain away with, so the component is OFF and the
    // mixture is box+clutter exactly as before. (When room_concept publishes a map-trust scalar, multiply
    // here — a poorly-localized room must return the bed hypothesis its freedom, not silently veto it.)
    p.wall_explain_frac    = have_room_geometry ? cfg.ai2_wall_explain_frac : 0.0f;
    p.wall_explain_sigma_m = cfg.ai2_wall_explain_sigma_m;
    p.door_clearance_gain  = cfg.ai2_door_clearance_gain;
    // CB1: the class's P(against a wall) for the yaw-mode prior ([prior.placement]; −1 when the class declares none: BASE's weight)
    p.placement_p_against_wall = cfg.placement_p_against_wall.value_or(-1.0f);
    p.volatility_infer     = cfg.ai2_volatility_infer;
    p.volatility_lr        = cfg.ai2_volatility_lr;
    p.volatility_sigma     = cfg.ai2_volatility_sigma;
    p.pixel_sigma_over_f     = cfg.pixel_sigma_over_f;
    p.depth_sigma0_m         = cfg.depth_sigma0_m;
    p.depth_sigma_range_coef = cfg.depth_sigma_range_coef;
    p.model_sigma_m          = cfg.model_sigma_m;
    p.footprint_residual     = cfg.footprint_residual;   // a1′+a2′: 2-D footprint residual + shared depth-affine
    p.depth_bias_std         = cfg.depth_bias_std;
    p.depth_scale_std        = cfg.depth_scale_std;
    p.process_std_m   = cfg.ai2_process_std_m;
    p.process_std_yaw = cfg.ai2_process_std_yaw;
    p.common_mode_pos_std  = cfg.ai2_common_mode_pos_std;
    p.common_mode_size_std = cfg.ai2_common_mode_size_std;
    p.common_mode_yaw_std  = cfg.ai2_common_mode_yaw_std;
    p.gn_iters        = cfg.ai2_gn_iters;
    p.coverage_precision  = cfg.coverage_precision;
    p.coverage_robust_c_m = cfg.coverage_robust_c_m;
    p.free_space_precision = cfg.free_space_precision;
    p.footprint_moment_precision = cfg.footprint_moment_precision;
    p.footprint_moment_completeness_gain = cfg.footprint_moment_completeness_gain;
    p.footprint_moment_min_completeness  = cfg.footprint_moment_min_completeness;
    p.top_thickness   = CountableModel::TOP_THICKNESS;
    p.leg_radius      = CountableModel::LEG_RADIUS;
    // "Is this really a bed?" plausibility + short-height prior parameters (mis-detection filter).
    p.plaus_aspect_scale      = cfg.plaus_aspect_scale;
    p.plaus_size_scale        = cfg.plaus_size_scale;
    p.plaus_height_min        = cfg.plaus_height_min;
    p.plaus_height_soft       = cfg.plaus_height_soft;
    p.plaus_fe_ref            = cfg.plaus_fe_ref;
    p.plaus_fe_scale          = cfg.plaus_fe_scale;
    p.plaus_height_prior_gain = cfg.countable_filter_enabled ? cfg.plaus_height_prior_gain : 0.0f;
    p.persistent = cfg.lidar_measures_on_gated;   // persistent shared errors + class prior once (spec §7c.1–7c.2)
    if (p.persistent) p.beam = beam;       // the beam model of the persistent rays (spec 7c.8; built in the constructor)
    p.non_interpenetration = cfg.non_interpenetration;   // NI1: the object-object term (Model.NonInterpenetration)
    p.concept_class = cfg.concept_class;                  // NI1: which neighbours are this class (ni_pair)
    p.layer_spread_m = cfg.layer_spread_m;        // the class's layer spread Δ (manifest; the persistent path's shape latent)
    p.gn_trace = cfg.gn_trace;                    // diagnostic only (Model.GnTrace)
    return p;
}
}  // namespace rc
