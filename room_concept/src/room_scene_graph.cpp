// RoomSceneGraph core: per-cycle update, robot-room RT/pose publishing, body calibration, and graph validation.
#include "room_scene_graph.h"
#include "status_reporter.h"
#include "../../common/status_stream/status_sink.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <string>
#include <thread>
#include <vector>
#include <QDateTime>
#include <QString>
#include <QtCore/qdebug.h>

namespace rc
{
///////////////////////////////////////////////////////////////////////////////
void RoomSceneGraph::update(const rc::RoomConcept::UpdateResult& res, float adv, float side, float rot,
                           bool write_rt, const std::vector<RtTail>* tail)
{
    last_pose_write_ = {};
    last_adv_  = adv;
    last_side_ = side;
    last_rot_  = rot;

    // The estimator's one-shot re-anchor, absorbed into every published frame BEFORE anything below
    // writes in one (see absorb_reanchor).
    absorb_reanchor(res.robot_pose);
    last_int_pose_ = res.robot_pose;
    last_int_cov_  = res.covariance;
    have_last_int_pose_ = true;

    if (step_proposal(res)) return;   // ltsm's recognition proposal: P adopted as K in place (room_scene_graph_late_recall.cpp)

    // Start-up proto-room: born on the localiser thread on the first update when an estimating
    // agent has no room, regardless of map_ready. Promotion waits for map_ready and explorer finish.
    if (not room_node_created_ and params_->STARTUP_PROTO_ENABLED and room_concept_->estimating())
    {
        std::string why;
        if (not birth_startup_proto(res, why))
        {
            // One row per update on EVERY path, including "not born yet" — see ProtoRow.
            ProtoRow row;
            row.reason = "not_born:" + why;
            write_proto_row(res, row);
        }
    }

    const float sdf_mse = res.sdf_mse;
    const float cov_tt  = (res.covariance.rows() > 2 && res.covariance.cols() > 2)
                          ? res.covariance(2, 2) : 1.f;
    // Stability gate:
    // - Frozen learnt layout: stable by construction (polygon closed, corners passed publish_corner_sigma,
    //   and the map was built from this pose trajectory).
    // - Estimating: shape readiness comes from map_ready, not SDF (scans include other rooms through doorways),
    //   so only pose heading variance cov_tt is checked.
    // - File-given layout: require zero solver iterations, low SDF MSE, and low heading variance.
    const bool stable   = room_concept_->layout_frozen()
                          ? true
                          : (room_concept_->estimating()
                             ? (cov_tt < params_->STABLE_COV_TT_MAX)
                             : ((res.iterations_used == 0)
                                && sdf_mse < params_->STABLE_SDF_MSE_MAX
                                && cov_tt  < params_->STABLE_COV_TT_MAX));

    // Steady-state stability, for the object-anchor pin guard. Maintained on EVERY frame — unlike
    // stable_frames_ below, which stops being updated the moment the room node exists.
    anchor_stable_frames_ = stable ? anchor_stable_frames_ + 1 : 0;

    if (!room_node_created_)
    {
        stable_frames_ = stable ? stable_frames_ + 1 : 0;
        if (not stability_configured_) { stability_.configure(params_->STABLE_FRAMES_REQUIRED); stability_configured_ = true; }
        const bool stability_decisive = stability_.update(stable);
        // Estimate mode: also wait for the learnt polygon to close and be re-anchored (map_ready).
        // ...unless the start-up proto owns creation (estimating + StartupProto.Enabled): its birth may wait
        // one update after sweeping leftovers, and this path must not slip a surveyed-looking room in between.
        const bool proto_owns_creation = params_->STARTUP_PROTO_ENABLED and room_concept_->estimating();
        if (not proto_owns_creation and stability_decisive and room_concept_->map_ready())
            dsr_create_room_and_reparent(res);
        // Do not publish pose to root->robot before the room node exists: the estimate is in the room
        // frame, and writing to root->robot then stopping leaves a permanently ageing timestamped ring
        // on an edge in every transform chain. Consumers handle its absence until the room is created.
    }
    else
    {
        // Estimate mode, after publication: a structure change (a wall born after closure) changes
        // the polygon's vertex count. Republish the contract attribute so consumers see the new
        // shape, and move the wall nodes onto it in place (rule 1, sync_walls_to_polygon).
        if (prop_judged_.has_value())
        {
            // A recognition proposal is being judged (step_proposal): the given layout is K's, placed in the internal
            // frame, and P's published state (polygon, walls, survey) must not move until the verdict — a reject has
            // to leave P exactly as it was. The robot's RT is still published below, in P's frame.
        }
        else if (startup_proto_ and not startup_promoted_)
        {
            // The start-up proto's polygon is CONFIRMED FREE SPACE, not the learnt layout — see
            // step_startup_proto, which also promotes it when the layout becomes publishable.
            step_startup_proto(res, startup_reason_);
        }
        else if (startup_promoted_ and room_concept_->map_layout_adopted())
        {
            // The promoted room is GIVEN; the shadow SLAM's map keeps judging it (layout_refiner.h).
            step_layout_refiner(res);
        }
        else if (room_concept_->estimating())
        {
            // After a door crossing the learnt polygon belongs to the crossing proto (in its frozen frame)
            // and is written only once map_ready is true; the proto starts with no polygon on purpose.
            // Otherwise write to this agent's room in the published frame (T_pub_int_).
            const bool to_proto = room_rt_retired_ and proto_room_id_ != 0;
            const auto poly_int = room_concept_->nominal_room_polygon();
            const Eigen::Affine2f T = to_proto ? T_room_proto_.inverse() : T_pub_int_;
            auto& last_verts = to_proto ? proto_polygon_verts_ : published_polygon_verts_;
            const std::uint64_t target = to_proto ? proto_room_id_ : dsr_room_id_;
            if (poly_int.size() >= 3 and poly_int.size() != last_verts
                and (not to_proto or room_concept_->map_ready()))
            {
                if (auto rn = G_->get_node(target); rn.has_value())
                {
                    std::vector<float> px, py;
                    std::vector<Eigen::Vector2f> written; written.reserve(poly_int.size());
                    for (const auto& v0 : poly_int) { const Eigen::Vector2f v = T * v0; written.push_back(v); px.push_back(v.x()); py.push_back(v.y()); }
                    rn->attrs()[delimiting_polygon_x_str.data()] = DSR::Attribute{px, 0, 0};
                    rn->attrs()[delimiting_polygon_y_str.data()] = DSR::Attribute{py, 0, 0};
                    G_->add_or_modify_attrib_local<delimiting_polygon_cov_att>(rn.value(), polygon_cov_attr(written, T));
                    G_->update_node(rn.value());
                    qInfo() << "[room][wall-slam] structure change: republished delimiting_polygon on"
                            << QString::fromStdString(rn->name()) << "with"
                            << static_cast<int>(poly_int.size()) << "vertices (was" << static_cast<int>(last_verts)
                            << ")";
                    last_verts = poly_int.size();
                    // The crossing proto has no walls of its own yet (its frame is frozen; its build is
                    // dsr_create_wall_nodes's); this agent's room does.
                    if (not to_proto)
                    {
                        std::vector<Eigen::Vector2f> poly_pub; poly_pub.reserve(px.size());
                        for (std::size_t i = 0; i < px.size(); ++i) poly_pub.emplace_back(px[i], py[i]);
                        sync_walls_to_polygon(poly_pub);
                    }
                }
            }
        }
        // The ceiling can only be measured once the robot has seen enough of it, which may be after
        // the room node was born. Republish when the measurement and the published value disagree by
        // more than 5 cm, and only after the disagreement has held for a while: an attribute rewritten
        // every frame is how a CRDT dot cloud grows without bound.
        if (const float mz = room_concept_->measured_ceiling(); mz > 1.5f)
        {
            if (std::abs(mz - published_room_height_) > 0.05f) ++ceiling_disagree_frames_;
            else ceiling_disagree_frames_ = 0;
            if (ceiling_disagree_frames_ >= 60)
            {
                if (auto rn = G_->get_node(dsr_room_id_); rn.has_value())
                {
                    G_->add_or_modify_attrib_local<room_height_att>(rn.value(), mz);
                    // Publish the ceiling width alongside the height as a prior for downstream refinement.
                    // Note: this is the plane's spread, not a standard error (see LidarIngestor::update_ceiling_cap:
                    // the histogram is leaky, so its count is a weight rather than an independent sample size).
                    G_->add_or_modify_attrib_local<room_height_sigma_att>(
                        rn.value(), room_concept_->measured_ceiling_sigma());
                    G_->update_node(rn.value());
                    qInfo() << "[room] room_height republished:" << published_room_height_ << "m ->" << mz
                            << "m +/-" << room_concept_->measured_ceiling_sigma()
                            << "m (the LiDAR's ceiling, value AND width; every agent reading the"
                            << "attributes follows)";
                    published_room_height_ = mz;
                }
                ceiling_disagree_frames_ = 0;
            }
        }
        if (params_->PROTO_ROOM_ENABLED or startup_proto_)
            step_proto_room(res);   // crossing evidence → recovery weighting, the crossing proto's birth, the CSV row
        // `is_lost` on the agent's room: pose is undecided (P(rival) >= 0.5 or held relocalisation).
        // Written on change only so the CRDT does not grow without bound.
        if (const bool lost = room_concept_->pose_undecided(); published_is_lost_ != lost)
            if (auto rn = G_->get_node(dsr_room_id_); rn.has_value())
            {
                G_->add_or_modify_attrib_local<is_lost_att>(rn.value(), lost);
                if (G_->update_node(rn.value())) published_is_lost_ = lost;
            }
        if (write_rt)
            dsr_update_pose(res, tail);   // robot->room RT (skipped when the odometry publisher owns it)
        if (params_->PUBLISH_AFFORDANCE)
            dsr_update_affordance(res); // publish epistemic target affordance (off ⇒ room never competes)
        // ★NOT GATED ON PUBLISH_AFFORDANCE, and not gated on CalibPivotEnabled either. The PASSIVE
        // half of this — watching how well the odometry's rotation scale is known — commands nothing
        // and costs one window per second; free data is free whether or not anyone acts on it, and a
        // run that never offers the manoeuvre still ends knowing whether it should have.
        dsr_update_calibration(res);
    }
    // The learnt body is a property of the robot, not of the room: published whether or not a room is.
    dsr_publish_body_calibration(res);
}

void RoomSceneGraph::dsr_publish_body_calibration(const rc::RoomConcept::UpdateResult& res)
{
    if (G_ == nullptr or dsr_robot_id_ == 0) return;
    // The estimate only changes when an episode is offered and the window re-solves; the episode count
    // is that event. Re-writing an unchanged value every cycle would only churn the CRDT.
    if (res.calib_episodes == published_calib_episodes_) return;
    auto node = G_->get_node(dsr_robot_id_);
    if (not node.has_value()) return;
    std::string names;
    std::vector<float> values(rc::calib::P_COUNT), sigmas(rc::calib::P_COUNT);
    for (int i = 0; i < rc::calib::P_COUNT; ++i)
    {
        if (i > 0) names += ',';
        names += rc::calib::param_name(i);
        values[i] = res.calib_value[i];
        sigmas[i] = res.calib_sigma[i];
    }
    G_->add_or_modify_attrib_local<body_calib_names_att>(node.value(), names);
    G_->add_or_modify_attrib_local<body_calib_values_att>(node.value(), std::move(values));
    G_->add_or_modify_attrib_local<body_calib_sigmas_att>(node.value(), std::move(sigmas));
    G_->add_or_modify_attrib_local<body_calib_informed_att>(node.value(), res.calib_informed);
    G_->add_or_modify_attrib_local<body_calib_applied_att>(node.value(), res.calib_applied);
    G_->add_or_modify_attrib_local<body_calib_episodes_att>(node.value(), res.calib_episodes);
    G_->add_or_modify_attrib_local<body_calib_timestamp_att>(node.value(),
                                                             static_cast<std::uint64_t>(res.timestamp_ms));
    if (G_->update_node(node.value()))
        published_calib_episodes_ = res.calib_episodes;
}

void RoomSceneGraph::dsr_update_pose(const rc::RoomConcept::UpdateResult& res, const std::vector<RtTail>* tail)
{
    // The NEWEST correction rewrites the ring from its earliest block — itself, the spread blocks before it and the
    // re-integrated tail after it, built by PosePublisher (pose_propagator.h plan_correction) — in ONE publish
    // (RT_API::rewrite_edge_RT_since), so a reader never sees a prediction made from the previous correction after t_c,
    // nor a correction half-written. ORDER GUARD: an out-of-order (older) correction is a plain insert, or it would drop
    // a newer correction from the ring; so is a correction without a tail (RoomConcept.RtRewriteTail = false).
    const auto t_c = static_cast<std::uint64_t>(res.timestamp_ms);
    const bool newest_correction = t_c > last_correction_ts_;
    last_correction_ts_ = std::max(last_correction_ts_, t_c);
    const std::vector<RtTail>* rewrite = newest_correction ? tail : nullptr;
    last_pose_write_.written = write_robot_room_rt(res.robot_pose, res.covariance, t_c, 0, rewrite, &last_room_pose_);
    last_pose_write_.rewrote = last_pose_write_.written and rewrite != nullptr;
}

// High-rate predicted pose (dead-reckoned between lidar corrections): same RT edge, same frame/cov
// conversion as a corrected pose — only the source, the validity stamp and the twist at that instant differ.
bool RoomSceneGraph::dsr_publish_predicted_pose(const Eigen::Affine2f& robot_pose,
                                                const Eigen::Matrix3f& covariance,
                                                std::uint64_t timestamp_ms, float adv, float side, float rot)
{
    last_adv_ = adv; last_side_ = side; last_rot_ = rot;
    return write_robot_room_rt(robot_pose, covariance, timestamp_ms);
}

// Shared writer for the robot↔room RT edge. `robot_pose`/`covariance` are the room←robot estimate
// (room frame); when the room is a child of the robot we invert to robot→room (pose AND cov Jacobian)
// before the timestamped ring-buffer write. Called by both the corrected and predicted paths.
bool RoomSceneGraph::write_robot_room_rt(const Eigen::Affine2f& robot_pose_int,
                                         const Eigen::Matrix3f& covariance_int,
                                         std::uint64_t timestamp_ms,
                                         std::uint64_t child_override,
                                         const std::vector<RtTail>* tail_int,
                                         RoomFramePose* written_pose)
{
    if (!G_ || !rt_api_) return false;
    // `robot_pose_int`/`covariance_int` are in the estimator's INTERNAL frame for child_override == 0, and
    // already in the child's frame otherwise. The two names below are what gets WRITTEN.
    Eigen::Affine2f robot_pose = robot_pose_int;
    Eigen::Matrix3f covariance = covariance_int;
    // The tail blocks (if any) are in the same frame as robot_pose and go through every map below with it. Both maps
    // are LEFT compositions and the propagation is a RIGHT one (a body increment), so mapping a propagated pose is the
    // same as propagating the mapped correction; the twist is body-frame and does not change.
    const auto map_tail = [](const std::vector<RtTail>& in, const Eigen::Affine2f& T, const Eigen::Matrix3f& A)
    {
        std::vector<RtTail> out;
        out.reserve(in.size());
        for (const auto& b : in)
            out.push_back({T * b.pose, A * b.covariance * A.transpose(), b.timestamp_ms, b.adv, b.side, b.rot});
        return out;
    };
    std::vector<RtTail> tail_mapped;
    const std::vector<RtTail>* tail = tail_int;

    // Safety barrier: refuse to publish non-finite poses or covariances so NaN/Inf cannot poison the
    // RT tree or reach motion control; leave the last good edge in place so consumers see it age.
    // After a crossing, the proto-room is the primary child: re-dispatch onto proto_room_id_ because
    // robot_pose is in the new space and the old room's RT edge is retired (valid=false).
    if (child_override == 0 and room_rt_retired_)
    {
        if (proto_room_id_ == 0 or not G_->has_node(proto_room_id_))
        {
            // Losing the proto-room after retiring the room leaves nowhere truthful to publish. Say so
            // loudly and write NOTHING: an aged edge is a condition consumers already handle, whereas a
            // fresh pose in the wrong frame is one they cannot detect.
            static std::int64_t last_ms = 0;
            const auto now = QDateTime::currentMSecsSinceEpoch();
            if (now - last_ms > 2000)
            {
                last_ms = now;
                qCritical() << "[room][proto] the room's RT is retired but the proto-room node is gone —"
                            << "publishing no pose at all rather than one in a frame nobody can name."
                            << "proto_id=" << proto_room_id_;
            }
            return false;
        }
        const Eigen::Affine2f T_proto_room = T_room_proto_.inverse();
        Eigen::Matrix3f A = Eigen::Matrix3f::Identity();
        A.topLeftCorner<2, 2>() = T_proto_room.linear();
        if (tail_int != nullptr) tail_mapped = map_tail(*tail_int, T_proto_room, A);
        return write_robot_room_rt(T_proto_room * robot_pose, A * covariance * A.transpose(), timestamp_ms,
                                   proto_room_id_, tail_int != nullptr ? &tail_mapped : nullptr, written_pose);
    }

    // The start-up proto's published frame is frozen at the robot's initial pose. Map internal pose
    // and covariance through T_pub_int_ (which absorbs internal re-anchors) so the published frame
    // never jumps; a constant rotation leaves theta variance unchanged and rotates the xy block.
    if (child_override == 0 and pub_gauge_frozen_)
    {
        Eigen::Matrix3f A = Eigen::Matrix3f::Identity();
        A.topLeftCorner<2, 2>() = T_pub_int_.linear();
        robot_pose = T_pub_int_ * robot_pose_int;
        covariance = A * covariance_int * A.transpose();
        if (tail_int != nullptr) { tail_mapped = map_tail(*tail_int, T_pub_int_, A); tail = &tail_mapped; }
    }

    const bool pose_finite = robot_pose.matrix().allFinite() and covariance.allFinite();
    if (not pose_finite)
    {
        static std::uint64_t nan_rt_k = 0;
        if ((nan_rt_k++ % 20) == 0)
            qCritical() << "[SAFETY] refusing to publish NON-FINITE robot RT (pose_finite="
                        << robot_pose.matrix().allFinite() << "cov_finite=" << covariance.allFinite()
                        << ") — keeping the last good edge; localizer is diverged, count=" << nan_rt_k;
        return false;
    }

    const auto describe_node = [this](uint64_t id) -> QString
    {
        if (id == 0)
            return "0:<unset>";
        if (const auto node = G_->get_node_info(id); node.has_value())
            return QString::number(id) + ":" + QString::fromStdString(node->name());
        return QString::number(id) + ":<missing>";
    };

    const auto log_cached_ids = [this, &describe_node](const char *reason, uint64_t missing_child_id)
    {
        const char *missing_child_kind = "other";
        if (missing_child_id == dsr_room_id_)
            missing_child_kind = "room";
        else if (missing_child_id == dsr_robot_id_)
            missing_child_kind = "robot";
        else if (missing_child_id == dsr_world_id_)
            missing_child_kind = "world";

        qWarning() << "dsr_update_pose:" << reason
                   << "missing_child_kind=" << missing_child_kind
                   << "missing_child_id=" << missing_child_id
                   << "world=" << describe_node(dsr_world_id_)
                   << "robot=" << describe_node(dsr_robot_id_)
                   << "room=" << describe_node(dsr_room_id_);
    };

    if ((dsr_world_id_ == 0 || !G_->has_node(dsr_world_id_)) ||
        (dsr_robot_id_ == 0 || !G_->has_node(dsr_robot_id_)))
    {
        check_init_graph_is_valid();
    }

    if (child_override == 0 && room_node_created_ && !G_->has_node(dsr_room_id_))
    {
        qWarning() << "dsr_update_pose: cached room node missing, resetting room state"
                   << "room_id=" << dsr_room_id_;
        log_cached_ids("cached room node missing", dsr_room_id_);
        forget_room("cached room node missing");
    }

    // Always robot->room: this writer requires an existing room node and never writes to root->robot.
    if (!room_node_created_)
    {
        qWarning() << "dsr_update_pose called before the room node exists — this agent no longer has a"
                   << "pre-room publication mode; skipping rather than writing to root->robot.";
        return false;
    }
    const uint64_t parent_id = dsr_robot_id_;
    const uint64_t child_id  = child_override != 0 ? child_override : dsr_room_id_;

    auto parent_opt = G_->get_node(parent_id);
    if (!parent_opt.has_value()) return false;

    if (!G_->has_node(child_id))
    {
        qWarning() << "dsr_update_pose: destination node missing, skipping RT update"
                   << "parent_id=" << parent_id
                   << "child_id=" << child_id
                   << "room_node_created=" << room_node_created_;
        log_cached_ids("destination node missing", child_id);
        if (room_node_created_ && child_id == dsr_room_id_)
            forget_room("destination node missing");
        return false;
    }

    // What is being written, as the room's own frame sees it: the name of the node the edge hangs from and the pose
    // in that node's frame (robot_pose is room <- robot here, after every map above).
    if (written_pose != nullptr)
        *written_pose = rc::make_room_frame_pose(G_->get_node(child_id)->name(), robot_pose);

    // ── ONE RING BLOCK PER POSE ──────────────────────────────────────────────────────────────────
    // Everything below that depends on the pose — the robot->room inversion, the covariance Jacobian, the
    // twist adjoint (its lever arm is the pose's translation) — is one function of the pose, because a
    // CORRECTION writes several blocks: itself, the spread blocks before it and the re-integrated tail after it (the
    // rewrite below). All go through this same code. `pose`/`cov` are room<-robot in the WRITTEN frame; adv/side/rot
    // the body twist at that block's instant.
    const auto rt_block_of = [&](const Eigen::Affine2f& pose, const Eigen::Matrix3f& cov,
                                 float adv, float side, float rot) -> DSR::RT_API::RTBlock
    {
        const Eigen::Matrix2f R = pose.linear();
        const Eigen::Vector2f t = pose.translation();
        const float theta_room_to_robot = std::atan2(R(1, 0), R(0, 0));

        // Convert room->robot estimate into robot->room when the room is a child of the robot.
        const Eigen::Vector2f t_robot_to_room = -(R.transpose() * t);
        const float theta_robot_to_room = -theta_room_to_robot;

        const float x     = t_robot_to_room.x();
        const float y     = t_robot_to_room.y();
        const float theta = theta_robot_to_room;

        // ── Covariance (SE2 3×3 packed into 6×6 flat row-major) ───────────────
        Eigen::Matrix3f cov_se2 = Eigen::Matrix3f::Identity();
        if (cov.rows() >= 3 && cov.cols() >= 3)
            cov_se2 = cov.topLeftCorner<3, 3>();

        if (room_node_created_)
        {
            const float c = std::cos(theta_room_to_robot);
            const float s = std::sin(theta_room_to_robot);
            Eigen::Matrix3f J = Eigen::Matrix3f::Zero();
            J(0, 0) = -c;  J(0, 1) = -s;  J(0, 2) =  s * t.x() - c * t.y();
            J(1, 0) =  s;  J(1, 1) = -c;  J(1, 2) =  c * t.x() + s * t.y();
            J(2, 2) = -1.f;
            cov_se2 = J * cov_se2 * J.transpose();
        }

        // Pack SE(2) (x, y, theta) into 6x6 row-major SE(3) [x, y, z, rx, ry, rz] at rows/cols {0, 1, 5},
        // preserving xy<->theta cross terms (yaw variance is at (5,5), not (2,2) which is var_z).
        static constexpr int se3_of_se2[3] = {0, 1, 5};
        std::vector<float> cov_flat(36, 0.f);
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                cov_flat[se3_of_se2[r] * 6 + se3_of_se2[c]] = cov_se2(r, c);

        // Body-frame twist covariance in axis order: robot body frame is +Y forward (adv), +X lateral (side),
        // +Z yaw (rot). Packed into the RTBlock ring slot below.
        Eigen::Matrix3f body_vel_cov = Eigen::Matrix3f::Zero();
        if (params_)
        {
            body_vel_cov(0, 0) = params_->ROBOT_VEL_COV_SIDE;   // var of the LATERAL rate
            body_vel_cov(1, 1) = params_->ROBOT_VEL_COV_ADV;    // var of the ADVANCE rate (+Y forward)
            body_vel_cov(2, 2) = params_->ROBOT_VEL_COV_ROT;    // var of the yaw rate
        }

        // RT API contract: twist_linear/twist_angular describe the CHILD's motion in CHILD axes because
        // TimeQuery::Extrapolated right-composes T <- T * exp(xi*dt). This edge is parent=ROBOT, child=ROOM
        // (T_robot<-room), so convert the robot body twist via the SE(2) adjoint:
        //   xi_child = -Ad_{T_room<-robot}(v_b, w),  Ad_(R,t)(v,w) = (R*v + w*(t_y, -t_x), w)
        // The lever-arm term w*(t_y, -t_x) accounts for turning at distance t from the room origin.
        // Covariance transforms by the same adjoint (Ad * Sigma * Ad^T), producing a dense 3x3 block.
        const Eigen::Vector2f v_body{side, adv};          // axis order: x lateral, y forward
        Eigen::Matrix3f adjoint = Eigen::Matrix3f::Identity();
        adjoint.topLeftCorner<2, 2>() = R;
        adjoint(0, 2) =  t.y();
        adjoint(1, 2) = -t.x();
        const Eigen::Vector2f v_child = -(R * v_body + rot * Eigen::Vector2f{t.y(), -t.x()});
        const float           w_child = -rot;
        const Eigen::Matrix3f child_vel_cov = adjoint * body_vel_cov * adjoint.transpose();

        // Pack the SE(2) block into the 6x6 row-major SE(3) layout [x, y, z, rx, ry, rz]: rows/cols
        // 0, 1, 5. Cross terms come along -- the adjoint produced them and they are the whole point.
        static constexpr int se3_of_se2_vel[3] = {0, 1, 5};
        std::vector<float> vel_cov(36, 0.f);
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                vel_cov[se3_of_se2_vel[r] * 6 + se3_of_se2_vel[c]] = child_vel_cov(r, c);

        return DSR::RT_API::RTBlock{
            .translation     = {x, y, 0.f},
            .rotation_euler  = {0.f, 0.f, theta},
            .covariance      = cov_flat,
            // The CHILD's motion in CHILD axes -- the adjoint above, NOT the robot's body twist. See the note there.
            .twist_linear    = std::vector<float>{v_child.x(), v_child.y(), 0.f},
            .twist_angular   = std::vector<float>{0.f, 0.f, w_child},
            .twist_covariance = vel_cov};
    };

    // Deprecated loose twist attributes kept for the two independent verifiers (controller_obstacle_tracker
    // and common/rt_query_probe). Ordering hazard: must run BEFORE the timestamped RT write below, because
    // get_edge + insert_or_assign_edge snapshots and writes back the ring buffer state.
    // Convention: robot body twist in array order [adv, side, 0] (+Y forward, +X lateral), unlike the ring
    // block which stores the room (child) twist in child axis order; invert via rc::rt::newest_twist_of_parent.
    if (auto edge = G_->get_edge(parent_opt.value().id(), child_id, "RT"); edge.has_value())
    {
        G_->add_or_modify_attrib_local<rt_translation_velocity_att>(
            edge.value(), std::vector<float>{last_adv_, last_side_, 0.f});
        G_->add_or_modify_attrib_local<rt_rotation_euler_xyz_velocity_att>(
            edge.value(), std::vector<float>{0.f, 0.f, last_rot_});
        G_->insert_or_assign_edge(edge.value());
    }

    // Timestamped RT write: pose, covariance, and child-frame axis-order twist share one ring slot
    // stamped with timestamp_ms so interpolation and extrapolation use a consistent timestamped state.
    // When `tail` is provided (newest correction), rewrite_edge_RT_since atomically replaces every block
    // stamped >= the earliest provided block with {(t_c, correction)} + tail. Tail blocks carry the
    // correction's covariance (cortex's Extrapolated read grows covariance via the stored twist covariance)
    // and each block's own twist. Out-of-order corrections, RtRewriteTail=false, and predicted ticks use
    // plain insert_or_assign_edge_RT.
    try
    {
        // TooOld: every pose in the history is newer, so this one was NOT stored. Say so once per change and report
        // "not written". The newest correction rewrites the history and cannot be too old; only a late insert can.
        DSR::RT_API::WriteResult result = DSR::RT_API::WriteResult::Stored;
        if (tail == nullptr)
            result = rt_api_->insert_or_assign_edge_RT(parent_opt.value(), child_id,
                                                       rt_block_of(robot_pose, covariance, last_adv_, last_side_, last_rot_), timestamp_ms);
        else
        {
            std::vector<std::pair<std::uint64_t, DSR::RT_API::RTBlock>> blocks;
            blocks.reserve(1 + tail->size());
            blocks.emplace_back(timestamp_ms, rt_block_of(robot_pose, covariance, last_adv_, last_side_, last_rot_));
            for (const auto& b : *tail)
                blocks.emplace_back(b.timestamp_ms, rt_block_of(b.pose, b.covariance, b.adv, b.side, b.rot));
            result = rt_api_->rewrite_edge_RT_since(parent_opt.value(), child_id, std::move(blocks));
        }
        if (result == DSR::RT_API::WriteResult::TooOld)
        {
            if (rt_write_too_old_children_.insert(child_id).second)
            {
                qWarning() << "dsr_update_pose: RT write discarded as TooOld — the ring is full of newer poses, so the"
                           << "edge still holds the previous blocks and NOT this estimate"
                           << "child_id=" << child_id << " ts=" << timestamp_ms;
            }
            if (written_pose != nullptr)
                *written_pose = {};   // nothing was written: the last-pose record must not claim this estimate
            return false;
        }
        if (rt_write_too_old_children_.erase(child_id) > 0)
            qWarning() << "dsr_update_pose: RT writes stored again — TooOld cleared" << " child_id=" << child_id;
    }
    catch (const std::exception &error)
    {
        qWarning() << "dsr_update_pose: insert_or_assign_edge_RT failed:" << error.what();
        log_cached_ids("insert_or_assign_edge_RT failed", child_id);
        if (room_node_created_ && child_id == dsr_room_id_)
            forget_room("insert_or_assign_edge_RT failed");
        return false;
    }

    // ── THE PROTO-ROOM RIDES ON THE SAME POSE ─────────────────────────────────────────────────────
    // Its frame is a CONSTANT transform of this room's (T_room_proto_), so the robot's pose in it is that
    // constant composed with this very estimate, and its covariance is this one rotated into its axes
    // (theta is unchanged by a fixed rotation). Same timestamp, same writer: the two edges can never
    // disagree about when or where the robot was.
    if (child_override == 0 and proto_room_id_ != 0)
    {
        if (not G_->has_node(proto_room_id_))
        {
            qWarning() << "[room][proto] proto-room node" << proto_room_id_ << "vanished — forgetting it";
            proto_room_id_ = 0;
        }
        else
        {
            const Eigen::Affine2f T_proto_room = T_room_proto_.inverse();
            Eigen::Matrix3f A = Eigen::Matrix3f::Identity();
            A.topLeftCorner<2, 2>() = T_proto_room.linear();
            // From the INTERNAL pose: T_room_proto_ is the crossing proto in the internal frame. Same blocks, same publish shape.
            std::vector<RtTail> tail_proto;
            if (tail_int != nullptr) tail_proto = map_tail(*tail_int, T_proto_room, A);
            write_robot_room_rt(T_proto_room * robot_pose_int, A * covariance_int * A.transpose(), timestamp_ms,
                                proto_room_id_, tail_int != nullptr ? &tail_proto : nullptr);
        }
    }
    return true;
}

///////////////////////////////////////////////////////////////////////////////
void RoomSceneGraph::load_robot_body_dimensions_from_graph()
{
    if (!G_)
        return;

    std::optional<DSR::Node> body_node = std::nullopt;

    const auto body_nodes = G_->get_nodes_by_type("body");
    if (!body_nodes.empty())
        body_node = body_nodes.front();
    else
        body_node = G_->get_node("body");

    if (!body_node.has_value())
    {
        qWarning() << "dsr_init_graph: no 'body' node found; keeping default robot dimensions"
                   << params_->ROBOT_WIDTH << params_->ROBOT_LENGTH << params_->ROBOT_HEIGHT;
        return;
    }

    dsr_body_id_ = body_node->id();

    if (const auto width_value = G_->get_attrib_by_name<width_m_att>(body_node.value()); width_value.has_value())
        params_->ROBOT_WIDTH = width_value.value();
    if (const auto depth_value = G_->get_attrib_by_name<depth_m_att>(body_node.value()); depth_value.has_value())
        params_->ROBOT_LENGTH = depth_value.value();
    if (const auto height_value = G_->get_attrib_by_name<height_m_att>(body_node.value()); height_value.has_value())
        params_->ROBOT_HEIGHT = height_value.value();

    if (epistemic_)
        epistemic_->set_robot_footprint(params_->ROBOT_WIDTH, params_->ROBOT_LENGTH);

    qInfo() << "Robot dimensions from body node: width depth height ="
            << params_->ROBOT_WIDTH << params_->ROBOT_LENGTH << params_->ROBOT_HEIGHT;
}

///////////////////////////////////////////////////////////////////////////////
// Resolve platform and scenario overlays from the robot node. Must be called BEFORE the SVG layout
// is loaded so scenario overlays set RoomLayoutSvg in time; idempotent.
void RoomSceneGraph::resolve_overlays_from_graph()
{
    if (overlays_resolved_) return;
    if (!G_ or params_ == nullptr) return;

    // ── WAIT, then refuse. "Not yet" is not "never" ────────────────────────────────────────────
    // The robot node arrives over DDS and robot_concept writes `scenario_name` onto it on its first
    // cycle, so a room_concept that starts a second earlier sees a graph that is merely INCOMPLETE.
    // Refusing on that is a startup-order race dressed up as a configuration error, and it sends the
    // reader to edit a config file that was already correct. So poll for a bounded time first; only
    // a timeout is evidence that the attribute is genuinely absent.
    // Blocking here is safe and needs no Qt event loop: the CRDT store is written by the FastDDS
    // reader threads themselves, and the graph API serialises reads with its own shared_mutex. It is
    // the queued SIGNALS that need the loop, and we are not waiting on one.
    constexpr int  kPollMs    = 100;
    constexpr auto kWaitMs    = 5000;
    const bool     need_scen  = not params_->scenario_overlays.empty();
    std::vector<DSR::Node> robot_nodes;
    bool announced = false;
    for (int waited = 0; ; waited += kPollMs)
    {
        robot_nodes = G_->get_nodes_by_type("robot");
        const bool have_node = not robot_nodes.empty();
        const bool have_scen = have_node and not need_scen ? true
                             : have_node and G_->get_attrib_by_name<scenario_name_att>(robot_nodes.front())
                                   .transform([](const auto& s) { return not s.get().empty(); })
                                   .value_or(false);
        if (have_node and have_scen) break;
        if (waited >= kWaitMs)
        {
            if (not have_node)
                qWarning() << "[room] no type-\"robot\" node after" << kWaitMs
                           << "ms: platform/scenario overlays not applied. The agent would run the"
                              " shared values, which is wrong for anything physical.";
            break;   // the scenario case is reported by the refusal below, which names the node
        }
        if (not announced)
        {
            announced = true;
            qInfo() << "[room] waiting up to" << kWaitMs << "ms for"
                    << (robot_nodes.empty() ? "the robot node" : "`scenario_name` on the robot node")
                    << "— start robot_concept first if this times out";
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(kPollMs));
    }
    if (robot_nodes.empty()) return;
    overlays_resolved_ = true;
    const std::string robot_name = robot_nodes.front().name();
    overlay_robot_name_ = robot_name;
        // Apply scenario overlay (refuse to start if `scenario_name` is missing or unknown, so the agent
        // never loads the wrong floor plan) and platform overlay (announce applied or unmatched sections).
        if (not params_->scenario_overlays.empty())
        {
            const auto sc = G_->get_attrib_by_name<scenario_name_att>(robot_nodes.front());
            if (not sc.has_value() or sc.value().get().empty())
            {
                qCritical() << "[room] REFUSING TO START: robot node"
                            << QString::fromStdString(robot_name) << "carries no `scenario_name`"
                            << "after waiting" << kWaitMs << "ms,"
                            << "and this config defines scenario overlays. room_concept AUTHORS the"
                            << "room polygon that every other agent reads, so guessing the layout"
                            << "would put the whole fleet in the wrong building. Set `scenario` in"
                            << "the robot_concept config THAT IS ACTUALLY RUNNING — check its command"
                            << "line, not the config you expect it to use — and restart it.";
                rc::StatusReporter::fatal("REFUSING TO START: robot node " + robot_name + " carries no "
                                          "`scenario_name` and this config defines scenario overlays. Set "
                                          "`scenario` in the robot_concept config that is actually running.");
                std::exit(EXIT_FAILURE);
            }
            const std::string scen = sc.value().get();
            overlay_scenario_name_ = scen;
            if (not params_->scenario_overlays.contains(scen))
            {
                qCritical() << "[room] REFUSING TO START: scenario" << QString::fromStdString(scen)
                            << "has no section in this config. Add [Scenario."
                            << QString::fromStdString(scen) << "] naming its RoomLayoutSvg, or the"
                            << "agent would load some other building's floor plan.";
                rc::StatusReporter::fatal("REFUSING TO START: scenario " + scen + " has no [Scenario."
                                          + scen + "] section in this config.");
                std::exit(EXIT_FAILURE);
            }
            const auto changed = params_->apply_scenario(scen);
            QStringList l;
            for (const auto& c : changed) l << QString::fromStdString(c);
            qInfo() << "[room] scenario" << QString::fromStdString(scen)
                    << (changed.empty() ? "matched; its section equals the shared values"
                                        : QString("applied: %1").arg(l.join(", ")).toUtf8().constData());
        }

        if (not params_->platform_overlays.empty())
        {
            const auto changed = params_->apply_platform(robot_name);
            if (changed.empty())
            {
                const bool have = params_->platform_overlays.contains(robot_name);
                qInfo() << "[room] platform overlay:" << QString::fromStdString(robot_name)
                        << (have ? "matched, nothing to change (its section equals the shared values)"
                                 : "has NO section — running the shared defaults, which is correct only"
                                   " if none of the physical constants differ on this machine");
            }
            else
            {
                QStringList l;
                for (const auto& c : changed) l << QString::fromStdString(c);
                qInfo() << "[room] platform overlay for" << QString::fromStdString(robot_name)
                        << "applied:" << l.join(", ");
            }
        }
}

void RoomSceneGraph::check_init_graph_is_valid()
{
    if (!G_) { qWarning() << "dsr_init_graph: DSR graph not available"; return; }

    // Resolve the root/world node by type (name may vary, e.g. "root", "world")
    const auto root_nodes = G_->get_nodes_by_type("root");
    if (!root_nodes.empty())
        dsr_world_id_ = root_nodes.front().id();
    else { qWarning() << "dsr_init_graph: no 'root' type node found in graph"; return; }

    // Resolve the robot node by type
    const auto robot_nodes = G_->get_nodes_by_type("robot");
    if (!robot_nodes.empty())
        dsr_robot_id_ = robot_nodes.front().id();
    else { qWarning() << "dsr_init_graph: no 'robot' type node found in graph"; return; }

    // Optimise in the SAME frame we publish the robot↔room RT onto — the type-"robot" node itself.
    // The RT edge is written parent=<robot node>→child=room, so the SDF must fit the lidar in THAT
    // node's frame; otherwise the published pose is off by the fixed <robot>→base offset (e.g. Shadow→
    // body ≈ 4.5 cm z here) — a z-only error today, but wrong to publish. Deriving the frame from the
    // robot node (instead of a hardcoded "body") locks the optimisation frame to the write target so
    // they can never drift. Empty LIDAR_ROBOT_FRAME = auto-derive; a non-empty config value overrides.
    if (params_ != nullptr)
    {
        const std::string robot_name = robot_nodes.front().name();
        if (params_->LIDAR_ROBOT_FRAME.empty())
        {
            params_->LIDAR_ROBOT_FRAME = robot_name;
            qInfo() << "[room] optimisation/lidar frame derived from robot node ="
                    << QString::fromStdString(robot_name)
                    << "(robot↔room RT now published in this frame — no base offset)";
        }
        else if (params_->LIDAR_ROBOT_FRAME != robot_name)
            qWarning() << "[room] LIDAR_ROBOT_FRAME =" << QString::fromStdString(params_->LIDAR_ROBOT_FRAME)
                       << "differs from the robot node" << QString::fromStdString(robot_name)
                       << "— the published robot↔room RT will carry that frame's offset. Set it empty to auto-derive.";

        resolve_overlays_from_graph();   // idempotent: normally already done before the SVG load
    }

    load_robot_body_dimensions_from_graph();
}
}  // namespace rc
