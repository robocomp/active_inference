/*
 *    Copyright (C) 2026 by YOUR NAME HERE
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
#include <array>
#include <charconv>
#include <iomanip>
#include <limits>
#include <locale>
#include <fstream>
#include <QDateTime>
#include <map>
#include <QtMath>
#include "specificworker.h"
#include "mount_overlay.h"

#include "../../common/config_report/config_read.h"   // rc::cfg::Reader (SHARED)
#include "../../common/robot_footprint/robot_footprint.h"

#include "../../common/agent_presence_coordinator/agent_presence_coordinator.h"
#include "../../common/media_transport/media_transport.h"

#include <dsr/gui/viewers/graph_viewer/graph_viewer.h>
#include "media_stream_viewers.h"
#include "graph_attr_viewers.h"
#include "battery_viewer.h"
#include "graph_safe.h"   // rc::safe_update_node — guard update_node against exceptions
#include <QTimer>
#include <QLabel>
#include <QSettings>
#include <QVBoxLayout>

#include <ConfigLoader/ConfigLoader.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstring>
#include <iterator>
#include <iostream>
#include <print>
#include "../../common/room_resolve/room_resolve.h"   // rc::room::current_room_frame — the room is room_1/room_2/…

// ── SVD48VBase config reader ──────────────────────────────────────────────────────────────────
// The base component owns its own kinematics and geometry, and it is the SAME file on the real
// robot as in simulation — which is the whole point: a capability read from the base is true for
// both, while a number copied into an agent's config is true only until someone swaps the base.
//
// Format is flat `key=value` with optional quotes and a trailing `#comment` (no space required:
// `port="/dev/Driver_base"#Direcion`). Values are mm and mm/s; callers convert to SI.
//
// ★ std::from_chars, NOT stod/stof/strtod. These machines run LANG=es_ES.UTF-8 and Qt calls
// setlocale(LC_ALL,"") at startup, so the C library reads a decimal COMMA: `axesLength=518.0`
// would parse as 518 (harmless here) but `maxRotSpeed=1.5` would parse as **1**, a third of the
// real limit, silently and with no error flag. See CLAUDE.md "Parsing numbers from files".
namespace
{
std::map<std::string, std::string> read_flat_config(const std::string &path)
{
    std::map<std::string, std::string> kv;
    std::ifstream f(path);
    if (not f) return kv;
    std::string line;
    while (std::getline(f, line))
    {
        const auto eq = line.find('=');
        if (eq == std::string::npos or line.find_first_not_of(" \t") == std::string::npos) continue;
        if (line[line.find_first_not_of(" \t")] == '#') continue;
        std::string key = line.substr(0, eq);
        std::string val = line.substr(eq + 1);
        auto trim = [](std::string &v)
        {
            const auto a = v.find_first_not_of(" \t\r\n");
            const auto b = v.find_last_not_of(" \t\r\n");
            v = (a == std::string::npos) ? std::string{} : v.substr(a, b - a + 1);
        };
        trim(key);
        trim(val);
        if (not val.empty() and val.front() == '"')            // quoted: take to the closing quote
        {
            const auto close = val.find('"', 1);
            val = (close == std::string::npos) ? val.substr(1) : val.substr(1, close - 1);
        }
        else if (const auto h = val.find('#'); h != std::string::npos)   // else strip the comment
        {
            val = val.substr(0, h);
            trim(val);
        }
        if (not key.empty()) kv.emplace(std::move(key), std::move(val));
    }
    return kv;
}

std::optional<float> num(const std::map<std::string, std::string> &kv, const char *key)
{
    const auto it = kv.find(key);
    if (it == kv.end()) return std::nullopt;
    const char *b = it->second.data();
    float out{};
    if (const auto [p, ec] = std::from_chars(b, b + it->second.size(), out); ec == std::errc{})
        return out;
    return std::nullopt;
}
} // namespace


namespace
{
// Read + normalize + validate a media source selector ("auto" | "ice" | "dds").
// Unknown values warn once and fall back to "auto".
std::string read_media_source(const ConfigLoader& cfg, const char* key)
{
	std::string s = "auto";
	rc::cfg::Reader(cfg, "robot_concept").opt(key, s,
	        "per-sensor media source selector: auto | ice | dds");
	std::ranges::transform(s, s.begin(), ::tolower);
	if (s != "auto" and s != "ice" and s != "dds")
	{
		qWarning() << "[Media] unknown" << key << "="
		           << QString::fromStdString(s) << "— falling back to 'auto'";
		s = "auto";
	}
	return s;
}
}  // namespace

SpecificWorker::SpecificWorker(const ConfigLoader& configLoader, TuplePrx tprx, bool startup_check) : GenericWorker(configLoader, tprx)
{
	this->startup_check_flag = startup_check;
	if(this->startup_check_flag)
	{
		this->startup_check();
	}
	else
	{
		#ifdef HIBERNATION_ENABLED
			hibernationChecker.start(500);
		#endif

		int period = 0;
		rc::cfg::Reader(configLoader, "robot_concept").req("Period.Compute", period,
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

		states["Compute"]->addTransition(states["Compute"].get(), SIGNAL(entered()), states["Waiting"].get());
		states["Waiting"]->addTransition(this, SIGNAL(presenceReady()), states["Operating"].get());
		states["Operating"]->addTransition(this, SIGNAL(presenceLost()), states["Degraded"].get());
		states["Degraded"]->addTransition(states["Degraded"].get(), SIGNAL(entered()), states["Waiting"].get());

		statemachine.addState(states["Waiting"].get());
		statemachine.addState(states["Operating"].get());
		statemachine.addState(states["Degraded"].get());

		statemachine.setChildMode(QState::ExclusiveStates);
		statemachine.start();

		auto error = statemachine.errorString();
		if (error.length() > 0)
		{
			qWarning() << error;
			throw error;
		}
	}
}

SpecificWorker::~SpecificWorker()
{
	qInfo() << "Destroying SpecificWorker";
	request_shutdown();
}

// QSettings group for one graph's window: windows/<agent id>/<graph name>. The id keys it so two agents
// sharing a config file (different Agent.id) do not fight over one geometry; the empty graph name — the
// single-graph case, which is ours — is spelled "default", matching what the rest of the fleet writes.
QString SpecificWorker::settings_group_name(const std::string& graph_name, int agent_id)
{
	const QString graph_suffix = graph_name.empty() ? QStringLiteral("default")
	                                                : QString::fromStdString(graph_name);
	return QStringLiteral("windows/%1/%2").arg(agent_id).arg(graph_suffix);
}

// Restore is deliberately tolerant: an absent key leaves Qt's own placement alone, so a first run (or a
// wiped config) is not a special case. `state` carries the dock/toolbar layout and is versioned — bump
// kWindowStateVersion if the viewer's dock composition ever changes, and Qt then ignores the stale blob
// instead of restoring a layout whose widgets no longer exist.
void SpecificWorker::restore_window_settings()
{
	QSettings settings(QStringLiteral("RoboComp"), QString::fromStdString(agent_name));

	for (const auto& [name, window] : windows)
	{
		if (window == nullptr)
			continue;

		settings.beginGroup(settings_group_name(name, agent_id));

		if (const QByteArray geometry = settings.value(QStringLiteral("geometry")).toByteArray();
		    not geometry.isEmpty())
			window->restoreGeometry(geometry);

		if (const QByteArray state = settings.value(QStringLiteral("state")).toByteArray();
		    not state.isEmpty())
			window->restoreState(state, kWindowStateVersion);

		settings.endGroup();
	}
}

void SpecificWorker::save_window_settings() const
{
	QSettings settings(QStringLiteral("RoboComp"), QString::fromStdString(agent_name));

	for (const auto& [name, window] : windows)
	{
		if (window == nullptr)
			continue;

		settings.beginGroup(settings_group_name(name, agent_id));
		settings.setValue(QStringLiteral("geometry"), window->saveGeometry());
		settings.setValue(QStringLiteral("state"), window->saveState(kWindowStateVersion));
		settings.endGroup();
	}

	settings.sync();   // the process may be seconds from exit; do not leave the write to QSettings' timer
}

void SpecificWorker::request_shutdown()
{
	if (shutting_down_.exchange(true))
		return;

	// FIRST, while the windows still exist: this runs on aboutToQuit (graceful SIGTERM/SIGINT path) and
	// again from ~SpecificWorker, and the exchange above makes the second call a no-op. A kill -9 saves
	// nothing — same contract as the owned-node cleanup below.
	save_window_settings();

	stop_imu_thread = true;
	stop_lidar_thread = true;
	stop_rgbd_thread = true;
	stop_ricoh_thread = true;

	if (imu_thread.joinable())
		imu_thread.join();
	if (lidar_thread.joinable())
		lidar_thread.join();
	if (rgbd_thread.joinable())
		rgbd_thread.join();
	if (ricoh_thread.joinable())
		ricoh_thread.join();

	// The measured camera mounts, while the graph is still up and readable. GRACEFUL ONLY, which is
	// the whole contract: a kill -9 never reaches this and the overlay simply keeps its last version.
	persist_mount_overlay();

	// Tear down DDS endpoints after producer threads are fully stopped.
	media_.shutdown();

	cleanup_owned_nodes();
}


void SpecificWorker::initialize()
{
	qInfo() << "initialize robot_concept worker";
	GenericWorker::initialize();

	// ── Robot identity (name + canonical node id) — config-driven, never hard-coded ──────────────
	// Every robot-node lookup in this agent (mount dump, identity check, pose writes from
	// FullPoseEstimationPub) keys off robot_name. It comes from Agent.robot_name in the live config
	// (etc/config_beta.toml), so pointing the agent at a different Agent.configFile / different robot
	// needs no code change. If the key is absent we fall back to the single node of type "robot"
	// already in the graph rather than guessing a name.
	// Every read below registers its key, its CODE DEFAULT and a one-line description, so the
	// startup table can say where each value came from - not just what it is.
	rc::cfg::Reader cfgr(configLoader, "robot_concept");
	cfgr.opt("Agent.robot_name", robot_name,
	           "name of this robot's node; every robot-node lookup keys off it. Empty = fall back to the single node of type 'robot'");
	// The MESH's frame, not the robot's shape — see the declaration. P3Bot needs 90.
	// ★Loaded as double: ConfigLoader's variant carries no float alternative, and asking it for one is a
	// static_assert, not a conversion.
	{
		double yaw_deg = mesh_yaw_deg;
		cfgr.opt("Agent.mesh_yaw_deg", yaw_deg,
	           "yaw (deg) of the display MESH's own frame, NOT the robot's - P3Bot's proto wraps the machine in a 90 deg rotation");
		mesh_yaw_deg = static_cast<float>(yaw_deg);
	}
	cfgr.opt<std::uint64_t, int>("Agent.robot_node_id", canonical_robot_id_,
	           "canonical robot node id, used by the identity check");
	cfgr.opt("Agent.graph_layout", graph_layout_,
	           "Graphviz engine for the graph view: twopi|sfdp|dot|neato|fdp|circo");
	if (robot_name.empty())
	{
		if (const auto robots = G->get_nodes_by_type("robot"); not robots.empty())
		{
			robot_name = robots.front().name();
			qWarning() << "[Agent] robot_name absent from config — using the graph's robot node"
			           << QString::fromStdString(robot_name);
		}
		else
			qWarning() << "[Agent] robot_name absent from config and no node of type 'robot' in the graph"
			              " — robot pose updates and the identity check have no node to address.";
	}
	else
		qInfo() << "[Agent] robot node =" << QString::fromStdString(robot_name)
		        << "(canonical id" << canonical_robot_id_ << ")";

	// ── WHERE the robot is, published for everyone ───────────────────────────────────────────────
	// A robot is not a place: the same P3Bot runs in the WAF room and in the apartment, and the same
	// apartment hosts P3Bot and Shadow. This agent owns the robot's identity, and it is also the one
	// component that exists in simulation AND on the real robot — the bridge knows the world too,
	// but only in simulation — so the scenario belongs here beside robot_name.
	// room_concept consumes it to pick its layout, and REFUSES TO START without it: it authors the
	// room polygon every other agent reads, so a wrong floor plan puts the whole fleet in the wrong
	// building while every number downstream stays self-consistent.
	cfgr.opt("Agent.scenario", scenario_name_,
	           "WHERE the robot is; published as scenario_name on its node - room_concept REFUSES to start without it");
	// WHAT this base can do, as opposed to where it is — read from the BASE COMPONENT's own config,
	// which is the same file on the real robot as in simulation. An earlier version of this declared
	// `Agent.holonomic` here by hand; that was a second copy of `baseType`, which SVD48VBase already
	// states, so it is gone. One fact, one file, owned by the component that owns the hardware.
	// The base's LINEAR velocity unit. Webots bridge: m/s. Real SVD48VBase: mm/s -- found 2026-10-02 by
	// reading its publisher (wheel radius and track in mm, so adv/side come out in mm/s while rot is
	// rad/s). Unconverted, the real robot would have reported every forward speed 1000x too large.
	{
		std::string units = "m";
		cfgr.opt("Odometry.linear_units", units,
		         "unit of adv/side in the base's FullPoseEuler: \"m\" (Webots bridge) or \"mm\" (real SVD48VBase)");
		if (units == "mm")      odom_linear_scale_ = 1e-3f;
		else if (units == "m")  odom_linear_scale_ = 1.f;
		else qFatal("[Odometry] linear_units must be \"m\" or \"mm\", got \"%s\"", units.c_str());
		qInfo().nospace() << "[Odometry] base linear velocity in " << QString::fromStdString(units)
		                  << "/s -> scale " << odom_linear_scale_ << " to m/s";
	}
	std::string base_config_path;
	cfgr.opt("Agent.base_config_file", base_config_path,
	         "the BASE component's own config - the one file that states what this hardware CAN do");
	if (base_config_path.empty())
		qWarning() << "[Agent] Agent.base_config_file is not set: no base capability or geometry will"
		              " be published. Consumers keep whatever constants they hold today.";
	else if (const auto kv = read_flat_config(base_config_path); kv.empty())
		qWarning() << "[Agent] could not read base config"
		           << QString::fromStdString(base_config_path) << "— nothing published.";
	else
	{
		// Holonomy is DERIVED from baseType rather than declared: the base component already says
		// which it is, and a second declaration is a second thing to get wrong.
		if (const auto it = kv.find("baseType"); it != kv.end())
			holonomic_ = (it->second == "Omnidirectional");
		else
			qWarning() << "[Agent] base config has no `baseType`, so `robot_holonomic` stays absent.";

		// mm and mm/s in that file; SI on the graph. Absent stays absent — never defaulted.
		if (const auto v = num(kv, "maxLinSpeed"))    max_linear_speed_ = *v / 1000.f;
		if (const auto v = num(kv, "maxRotSpeed"))    max_rot_speed_    = *v;            // already rad/s
		if (const auto v = num(kv, "maxAcceleration")) max_linear_accel_ = *v / 1000.f;
		if (const auto v = num(kv, "maxDeceleration")) max_linear_decel_ = *v / 1000.f;
		if (const auto v = num(kv, "wheelRadius"))    wheel_radius_     = *v / 1000.f;
		if (const auto v = num(kv, "axesLength"))     axes_length_      = *v / 1000.f;
		// Only the omnidirectional file carries it: a mecanum IK needs track AND wheelbase, a
		// differential one only the track, so on Shadow it stays absent.
		if (const auto v = num(kv, "distAxes"))       wheel_base_       = *v / 1000.f;

		qInfo() << "[Agent] base" << QString::fromStdString(base_config_path)
		        << ": holonomic=" << (holonomic_.has_value() ? (*holonomic_ ? "true" : "false") : "?")
		        << " v_max=" << (max_linear_speed_ ? *max_linear_speed_ : -1.f) << "m/s"
		        << " w_max=" << (max_rot_speed_ ? *max_rot_speed_ : -1.f) << "rad/s"
		        << " track=" << (axes_length_ ? *axes_length_ : -1.f) << "m"
		        << " wheelbase=" << (wheel_base_ ? *wheel_base_ : -1.f) << "m";
	}
	// The base DEADBAND — measured, so it lives HERE rather than in the base's file (which states what the hardware is
	// built to do, not what a given base/simulator executes). -1 = ABSENT (unknown), the sentinel outside the range:
	// a 0 would read as "moves at any speed", which is a claim, not an absence.
	{
		double v_min = -1.0, w_min = -1.0;
		cfgr.opt("Agent.base_min_linear_speed", v_min, "m/s: smallest |v| the base executes (measure_deadband.py); -1 = absent");
		cfgr.opt("Agent.base_min_rot_speed", w_min, "rad/s: smallest |w| the base executes (measure_deadband.py); -1 = absent");
		if (v_min > 0.0) min_linear_speed_ = static_cast<float>(v_min);
		if (w_min > 0.0) min_rot_speed_ = static_cast<float>(w_min);
#ifndef RC_HAVE_ROBOT_DEADBAND_ATTRS
		if (min_linear_speed_ or min_rot_speed_)
			qWarning() << "[Agent] base deadband configured but cortex has no robot_min_* attributes yet — NOT published"
			              " until cortex is reinstalled (then reconfigure + rebuild robot_concept).";
#endif
	}
	if (scenario_name_.empty())
		qWarning() << "[Agent] Agent.scenario is not set, so `scenario_name` will not be published."
		              " room_concept will refuse to start if its config defines scenario overlays.";

	cfgr.opt("Camera.dsr_rgb_fps", params.DSR_RGB_FPS,
	           "legacy DSR rgb blob upload rate (fps); 0 = every frame, <0 = disabled (the media plane is the real path)");
	cfgr.opt("Camera.dsr_depth_fps", params.DSR_DEPTH_FPS,
	           "legacy DSR depth blob upload rate (fps); <0 = disabled");
	cfgr.opt("Lidar.dsr_lidar_fps", params.DSR_LIDAR_FPS,
	           "legacy DSR lidar blob upload rate (fps); <0 = disabled, the media plane carries it");
	cfgr.opt("Lidar.decimation_factor", params.LIDAR_DECIMATION_FACTOR,
	           "keep 1 point in N on the legacy DSR lidar upload path");
	cfgr.opt("Transforms.interpolate_rt", params.TRANSFORMS_INTERPOLATE_RT,
	           "interpolate RT edges to the query timestamp instead of taking the latest");
	cfgr.opt("Debug.verbose", verbose_debug_,
	           "verbose logging", rc::cfg::diagnostic);
	cfgr.opt("Component.Debug.Verbose", verbose_debug_,
	           "verbose logging (the [Component.Debug] spelling; read after Debug.verbose, so it wins)", rc::cfg::diagnostic);

	cfgr.opt("Media.domain_id", params.MEDIA_DOMAIN_ID,
	           "DDS domain for the media plane (7), deliberately isolated from the DSR domain (0)");
	cfgr.opt("Media.rgb_topic", params.MEDIA_RGB_TOPIC,
	           "media-plane topic carrying the zed rgb frames");
	cfgr.opt("Media.depth_topic", params.MEDIA_DEPTH_TOPIC,
	           "media-plane topic carrying the zed depth frames");
	cfgr.opt("Media.ricoh_topic", params.MEDIA_RICOH_TOPIC,
	           "media-plane topic carrying the ricoh panorama");
	cfgr.opt("Media.lidar_topic", params.MEDIA_LIDAR_TOPIC,
	           "media-plane topic carrying the 3-D lidar cloud");
	cfgr.opt("Media.imu_topic", params.MEDIA_IMU_TOPIC,
	           "media-plane topic carrying the imu samples");
	cfgr.opt("Media.enable_zed", params.ENABLE_ZED,
	           "publish the zed rgb+depth streams on the media plane");
	cfgr.opt("Media.enable_ricoh", params.ENABLE_RICOH,
	           "publish the ricoh panorama on the media plane");
	cfgr.opt<float, double>("Transforms.boresight_yaw_zed", params.BORESIGHT_YAW_ZED,
	           "measured zed boresight yaw correction (rad)");
	cfgr.opt<float, double>("Transforms.boresight_yaw_ricoh", params.BORESIGHT_YAW_RICOH,
	           "measured ricoh boresight yaw correction (rad)");
	cfgr.opt<bool>("Transforms.persist_mounts_on_stop", params.PERSIST_MOUNTS_ON_STOP,
	           "write the sensor mount corrections back to etc/mount_calib_<robot>_<world>.txt on a graceful stop");
	cfgr.opt("Transforms.world", params.TRANSFORMS_WORLD,
	           "webots | real: selects etc/mount_calib_<robot>_<world>.txt; a file tagged with another world is refused");
	cfgr.opt("Media.enable_lidar", params.ENABLE_LIDAR,
	           "publish the 3-D lidar cloud on the media plane");
	cfgr.opt("Media.enable_imu", params.ENABLE_IMU,
	           "publish the imu samples on the media plane");
	cfgr.opt("Media.odom_topic", params.MEDIA_ODOM_TOPIC,
	           "media-plane topic carrying the wheel odometry");
	cfgr.opt("Media.enable_odom", params.ENABLE_ODOM,
	           "publish/advertise the wheel odometry on the media plane (descriptor on the robot node)");
	cfgr.opt("Media.data_sharing", params.MEDIA_DATA_SHARING,
	           "DataSharing topology for true zero-copy loans; advertised in the descriptor so consumers can match it");
	init_battery();   // [Battery]: sim | real | off (specificworker_battery.cpp)
	// Per-sensor source selector ("auto" | "ice" | "dds"), normalized+validated by read_media_source().
	// Forced modes seed the runtime gate up front: "dds" starts already bypassing (monitor-only),
	// "ice"/"auto" start bridging. negotiate() then honours or re-checks it each tick.
	params.ZED_SOURCE   = read_media_source(configLoader, "Media.zed_source");
	params.RICOH_SOURCE = read_media_source(configLoader, "Media.ricoh_source");
	params.LIDAR_SOURCE = read_media_source(configLoader, "Media.lidar_source");
	params.IMU_SOURCE   = read_media_source(configLoader, "Media.imu_source");
	params.ODOM_SOURCE  = read_media_source(configLoader, "Media.odom_source");
	bridge_zed_.store(  params.ZED_SOURCE   != "dds", std::memory_order_relaxed);
	bridge_ricoh_.store(params.RICOH_SOURCE != "dds", std::memory_order_relaxed);
	bridge_lidar_.store(params.LIDAR_SOURCE != "dds", std::memory_order_relaxed);
	bridge_imu_.store(  params.IMU_SOURCE   != "dds", std::memory_order_relaxed);
	bridge_odom_.store( params.ODOM_SOURCE  != "dds", std::memory_order_relaxed);
	qInfo() << "[Media] sources: zed =" << QString::fromStdString(params.ZED_SOURCE)
	        << "| ricoh =" << QString::fromStdString(params.RICOH_SOURCE)
	        << "| lidar =" << QString::fromStdString(params.LIDAR_SOURCE)
	        << "| imu =" << QString::fromStdString(params.IMU_SOURCE)
	        << "| odom =" << QString::fromStdString(params.ODOM_SOURCE)
	        << "(auto=negotiate, ice=always bridge, dds=always monitor external)";

	qInfo() << "[DSR Upload Rates] rgb=" << params.DSR_RGB_FPS
	        << "depth=" << params.DSR_DEPTH_FPS
	        << "lidar=" << params.DSR_LIDAR_FPS
	        << "(Hz; 0=every frame, <0=disabled)";

	// Seed body node dimensions (read from the graph as loaded from Agent.configFile; write defaults if absent).
	if (auto body_node = G->get_node("body"); body_node.has_value())
	{
		// Re-write pos_x / pos_y with their current values to force a full node update.
		const float px = G->get_attrib_by_name<pos_x_att>(body_node.value()).value_or(0.f);
		const float py = G->get_attrib_by_name<pos_y_att>(body_node.value()).value_or(0.f);
		G->add_or_modify_attrib_local<pos_x_att>(body_node.value(), px);
		G->add_or_modify_attrib_local<pos_y_att>(body_node.value(), py);

		bool seeded = false;
		if (!G->get_attrib_by_name<width_m_att>(body_node.value()).has_value())
		{ G->add_or_modify_attrib_local<width_m_att>(body_node.value(), 0.47f); seeded = true; }
		if (!G->get_attrib_by_name<depth_m_att>(body_node.value()).has_value())
		{ G->add_or_modify_attrib_local<depth_m_att>(body_node.value(), 0.47f); seeded = true; }
		if (!G->get_attrib_by_name<height_m_att>(body_node.value()).has_value())
		{ G->add_or_modify_attrib_local<height_m_att>(body_node.value(), 1.6f); seeded = true; }

		// ── ★MEASURE THE ROBOT INSTEAD OF DECLARING IT ───────────────────────────────────────────
		// The 0.47 / 0.47 above are a PLACEHOLDER, and provably so: they are byte-identical in
		// shadow.json and p3bot.json, i.e. the same numbers for two robots of different shapes. Whoever
		// reads them plans against a robot that does not exist — room_concept's epistemic planner takes
		// 0.5*hypot(w, d) = 0.332 m as its collision radius, against P3Bot's true 0.371 m.
		// This agent is the ONE that knows which robot this is (Agent.robot_name / configFile), and the
		// mesh named by the robot node's own `path` is the only per-robot statement of its shape. So
		// measure it here, once, and let every existing consumer of width_m/depth_m read the truth
		// without changing a line — one producer, rather than a mesh loader in every agent.
		// ★HEIGHT IS DELIBERATELY NOT TOUCHED. Despite its name, `height_m` is consumed as room_concept's
		// OBSTACLE CLOUD CEILING (RoomConfig::ROBOT_HEIGHT, "m, obstacle cloud ceiling"), not as the
		// robot's stature. Setting it to the mesh's true 1.31 m would silently change which LiDAR returns
		// that agent treats as obstacles — a perception change wearing a geometry change's clothes.
		const auto robot_node = G->get_node(robot_name);
		if (const auto path_attr = robot_node.has_value()
		        ? G->get_attrib_by_name<path_att>(robot_node.value())
		        : std::optional<std::reference_wrapper<const std::string>>{};
		    path_attr.has_value())
		{
			rc::RobotFootprint::MeshReport rep;
			const float yaw = mesh_yaw_deg * static_cast<float>(M_PI) / 180.f;
			if (const auto body = rc::RobotFootprint::from_obj(path_attr.value().get(), yaw, rep);
			    body.has_value())
			{
				const float w = 2.f * rep.x_max, d = 2.f * rep.y_max;
				const float w_old = G->get_attrib_by_name<width_m_att>(body_node.value()).value_or(0.f);
				const float d_old = G->get_attrib_by_name<depth_m_att>(body_node.value()).value_or(0.f);
				G->add_or_modify_attrib_local<width_m_att>(body_node.value(), w);
				G->add_or_modify_attrib_local<depth_m_att>(body_node.value(), d);
				qInfo().nospace() << "[body] dimensions MEASURED from '"
				                  << QString::fromStdString(path_attr.value().get()) << "' (yaw "
				                  << mesh_yaw_deg << " deg): width " << w_old << " -> " << w
				                  << " m, depth " << d_old << " -> " << d
				                  << " m. height_m left at its declared value (it is an obstacle-cloud "
				                     "ceiling, not the robot's stature).";
			}
			else
				qWarning().nospace() << "[body] could NOT measure the robot from its mesh ("
				                     << QString::fromStdString(rep.reason)
				                     << ") — the declared dimensions stand, and they may be a placeholder.";
		}

		rc::safe_update_node(*G, body_node.value());
		if (seeded)
			qInfo() << __FUNCTION__ << "Seeded body node with default dimensions (width=0.47, depth=0.47, height=1.6)";
		else
			qInfo() << __FUNCTION__ << "Body node dimensions already present in graph";
	}
	else
		qWarning() << __FUNCTION__ << "Body node not found in DSR graph";

	// ── This robot's own camera boresights, written into the SHARED extrinsic ─
	// ★ Applied HERE and not in each consumer. The body->camera RT edge is the authoritative
	//   description every agent reads; correcting it once means room_concept, retina and anything
	//   else all agree, instead of each keeping a private offset that can drift apart.
	// ★ IDEMPOTENT, and that matters because the graph is persistent: the value is SET, never added,
	//   so a restart re-applies the same angle rather than compounding it. Both robots' JSONs carry a
	//   nominal camera rotation of exactly [0,0,0], so setting the yaw component loses nothing; the
	//   x and y components are preserved regardless.
	// ⚠ Nothing is written when the configured angle already matches the edge — an unmeasured
	//   boresight (Shadow's, 0) must not cost an RT write and a graph signal on every start.
	if (auto rt = G->get_rt_api())
	{
		const std::pair<const char*, float> boresights[] = {
			{"zed",   params.BORESIGHT_YAW_ZED},
			{"ricoh", params.BORESIGHT_YAW_RICOH}};
		for (const auto& [cam, yaw] : boresights)
		{
			auto cn = G->get_node(cam);
			auto bn = G->get_node("body");
			if (not cn.has_value() or not bn.has_value()) continue;   // ALWAYS check (CLAUDE.md)
			const auto e = G->get_edge(bn.value().id(), cn.value().id(), "RT");
			if (not e.has_value()) continue;
			auto rot = G->get_attrib_by_name<rt_rotation_euler_xyz_att>(e.value());
			auto tr  = G->get_attrib_by_name<rt_translation_att>(e.value());
			if (not rot.has_value() or not tr.has_value() or rot.value().get().size() < 3) continue;
			const float cur = rot.value().get()[2];
			if (std::abs(cur - yaw) < 1e-9f) continue;                // already right: touch nothing
			// ⚠ A CONFIGURED ZERO MEANS "NEVER MEASURED", NOT "MEASURED AND FOUND TO BE ZERO", so it
			//   must not overwrite a non-zero edge. room_concept's camera self-calibration can now
			//   publish its converged mount into this same edge (ImageEdge.mountPublish), and with
			//   the old test this function reverted it on every robot_concept start: Shadow's
			//   configured boresight is 0, the edge held the measured value, they differed, and the
			//   measurement lost to a placeholder. The asymmetry is deliberate — a REAL configured
			//   value still wins, because that is the persisted nominal and this is where it is
			//   applied from.
			if (yaw == 0.f)
			{
				qInfo().noquote() << QString::asprintf(
					"[mount] %s boresight: config says 0 (never measured) and body->%s holds "
					"%+.5f rad (%+.3f deg) — LEAVING IT. A measured mount is not overwritten by a "
					"placeholder; if that value is wrong, clear it in the graph or configure the "
					"number you mean.", cam, cam, cur, cur * 180.0 / M_PI);
				continue;
			}
			std::vector<float> r = rot.value().get();
			r[2] = yaw;
			const std::vector<float> tvec = tr.value().get();
			// ★STATIC, NOT TIMESTAMPED: this is a camera EXTRINSIC — a fixed physical mount whose
			// estimate is being refined, not a state that varies with time. The newest estimate is
			// the best answer for EVERY frame, including ones captured before it was computed, so
			// there is nothing a history could usefully answer: an old frame fetching the old
			// boresight would fetch the WORSE number on purpose.
			// ★AND A RING HERE POISONS EVERY CHAIN THIS EDGE SITS IN. A timestamped write stamps the
			// blocks with the moment of calibration, so from then on every timestamped query through
			// body->cam falls outside the ring — for ever, by a margin growing one second per second
			// — and reports a clamp it did not earn. Measured on this robot in room_concept's camera
			// path: one creation-stamped mount produced a 64% Stale share and stale_edges=2, drowning
			// the ~25% real clamp rate of the live edge beside it.
			rt->insert_or_assign_edge_RT_static(bn.value(), cn.value().id(), tvec, r);
			qInfo().noquote() << QString::asprintf(
				"[mount] %s boresight yaw %+.5f rad (%+.3f deg) written into body->%s "
				"(was %+.5f) — this is the SHARED extrinsic, every agent now reads it",
				cam, yaw, yaw * 180.0 / M_PI, cam, cur);
		}
	}

	// The measured mounts, over the ones the JSON just seeded. AFTER the boresight block, because a
	// full mount supersedes a single angle: if both describe the same camera the overlay is the later
	// and more complete measurement.
	apply_mount_overlay();

	// ── One-shot dump of the static mount edges (both directions) ─────────────
	// Prints <robot>->room and body->kinova_arm_r once at startup so they can be
	// eyeballed against the Webots scene. get_RT_pose_from_parent(child) is the
	// parent->child transform; the inverse (child->parent) is what the DSR viewer
	// tends to display, so we print both. Planar mounts → translation + yaw is enough.
	if (auto rt = G->get_rt_api())
	{
		auto yaw_deg = [](const Eigen::Affine3d &M)
		{ const auto R = M.linear(); return std::atan2(R(1, 0), R(0, 0)) * 180.0 / M_PI; };
		auto dump = [&](const char *child, const char *parent)
		{
			const auto cn = G->get_node(child);
			if (!cn.has_value()) { qInfo() << "[mount]" << parent << "->" << child << ": node missing"; return; }
			const auto pose = rt->get_RT_pose_from_parent(cn.value());
			if (!pose.has_value()) { qInfo() << "[mount]" << parent << "->" << child << ": no RT edge"; return; }
			const Eigen::Affine3d T = pose.value();
			const Eigen::Affine3d Ti = T.inverse();
			const Eigen::Vector3d t = T.translation();
			const Eigen::Vector3d ti = Ti.translation();
			qInfo().noquote() << QString::asprintf(
				"[mount] %s->%s t=(%.4f, %.4f, %.4f) yaw=%.2f deg | inv %s->%s t=(%.4f, %.4f, %.4f) yaw=%.2f deg",
				parent, child, t.x(), t.y(), t.z(), yaw_deg(T),
				child, parent, ti.x(), ti.y(), ti.z(), yaw_deg(Ti));
		};
		// The room is `room_1`, `room_2`, … — ask the graph which one, never the literal (rc::room).
		const std::string room_frame = rc::room::current_room_frame(*G);
		dump(room_frame.c_str(), robot_name.c_str());
		dump("kinova_arm_r", "body");
	}

	// Media plane: zero-copy DDS publishers carrying the raw sensor streams OUT of
	// the DSR/CRDT graph — RGB + depth images, the LiDAR scan and the IMU sample,
	// each stamped per-frame so consumers can realign them upstream. The DSR
	// cam_rgb/cam_depth/laser_* blob writes below remain governed by the DSR_*_FPS
	// knobs (<0 disables them once consumers migrate to the plane). Registering
	// another image-like stream is one extra StreamSpec — see SensorMediaPublisher.
	{
		SensorMediaPublisher::Config mcfg;
		mcfg.domain_id     = static_cast<std::uint32_t>(params.MEDIA_DOMAIN_ID);
		mcfg.history_depth = 8;
		mcfg.data_sharing  = params.MEDIA_DATA_SHARING;   // zero-copy SHM loans (static topology only)
		// Each stream is registered only when its [Media].enable_* gate is on.
		if (params.ENABLE_ZED)
			mcfg.image_streams = {{"rgb",   params.MEDIA_RGB_TOPIC,   rc::media::STREAM_ZED_RGB},
			                      {"depth", params.MEDIA_DEPTH_TOPIC, rc::media::STREAM_ZED_DEPTH}};
		// The RGBD_360 panorama rides its OWN wide Image360Frame plane (5.5 MB buffer),
		// kept separate from the ZED ImageFrame so its small buffer is not enlarged.
		if (params.ENABLE_RICOH)
			mcfg.image360_stream = {{"rgb360", params.MEDIA_RICOH_TOPIC, rc::media::STREAM_RICOH_RGB}};
		if (params.ENABLE_LIDAR)
			mcfg.lidar_stream  = {{"lidar", params.MEDIA_LIDAR_TOPIC, rc::media::STREAM_LIDAR}};
		if (params.ENABLE_IMU)
			mcfg.imu_stream    = {{"imu",   params.MEDIA_IMU_TOPIC,   rc::media::STREAM_IMU}};
		if (params.ENABLE_ODOM)
			mcfg.odom_stream   = {{"odom",  params.MEDIA_ODOM_TOPIC,  rc::media::STREAM_ODOM}};
		media_.init(mcfg);
		qInfo() << "[Media] stream gates — zed:" << params.ENABLE_ZED << "ricoh:" << params.ENABLE_RICOH
		        << "lidar:" << params.ENABLE_LIDAR << "imu:" << params.ENABLE_IMU
		        << "| data_sharing:" << params.MEDIA_DATA_SHARING;
	}

	// Advertise the plane PER SENSOR NODE so ANY agent can discover and subscribe
	// without hardcoding topic/domain/QoS — consumers read it generically via
	// rc::media::descriptor_from_graph(G, "<node>"). Each node carries only its own
	// stream(s): rgb+depth on "zed", lidar on "helios", imu on "imu". Only these
	// small JSON strings live in the graph; the heavy frames stay out-of-band on the
	// zero-copy plane. (Registering a new stream = one more (node, keys) line here.)
	struct { const char* node; std::vector<std::string> keys; bool enabled; } media_ads[] = {
		{"zed",     {"rgb", "depth"}, params.ENABLE_ZED},
		{"ricoh",   {"rgb360"},       params.ENABLE_RICOH},
		{"helios",  {"lidar"},        params.ENABLE_LIDAR},
		{"imu",     {"imu"},          params.ENABLE_IMU},
		{robot_name.c_str(), {"odom"}, params.ENABLE_ODOM},   // odometry has no sensor node: the robot's own
	};
	for (const auto& ad : media_ads)
	{
		if (not ad.enabled)
			continue;                                    // gated OFF: no publisher, no descriptor
		// Cold start: no driver has spoken yet, so there is no model to carry and the sensor
		// fields stay ABSENT — which the schema defines as "unknown, keep your own constant",
		// not as zero. They fill in as soon as a driver advertises one.
		if (G->get_node(ad.node).has_value())
		{
			write_media_descriptor(ad.node, media_.descriptor_json(ad.keys));
			qInfo() << "[Media] descriptor advertised on" << ad.node << ":"
			        << QString::fromStdString(media_.descriptor_json(ad.keys));
		}
		else
			qWarning() << "[Media]" << ad.node << "node not found at init — media descriptor NOT advertised";
	}

	// Build the media-negotiation table now that the generated proxies are wired.
	build_media_groups();

	// One bounded negotiation round before starting the bridge threads: if a producer is
	// already publishing its plane on DDS, adopt its descriptor now and start with bridging
	// OFF (compute() then re-checks — non-blocking — at low rate to follow producers up/down).
	prime_media_groups();

	// Start only the reader threads whose stream is enabled — a gated-off sensor
	// spins up no Ice proxy traffic at all.
	if (params.ENABLE_LIDAR) lidar_thread = std::thread(&SpecificWorker::read_lidar_thread, this);
	if (params.ENABLE_ZED)   rgbd_thread  = std::thread(&SpecificWorker::read_rgbd_thread,  this);
	if (params.ENABLE_IMU)   imu_thread   = std::thread(&SpecificWorker::read_imu_thread,   this);
	if (params.ENABLE_RICOH) ricoh_thread = std::thread(&SpecificWorker::read_ricoh_thread, this);
	qInfo() << __FUNCTION__ << "Started reader threads (enabled sensors only)";

	presence_coordinator_.configure(configLoader, G, static_cast<std::uint32_t>(agent_id));
	// Colour this agent's node in the graph view by its live health: the coordinator already
	// publishes the presence lifecycle; this adds the external FSM axis (Initialize/Compute/
	// Emergency/Restore). Generic discovery via objectName(), so genericworker regeneration
	// cannot break it.
	presence_coordinator_.attach_state_machine(&statemachine);
	presence_coordinator_.set_transition_hooks({
		.request_presence_ready = [this]() { emit presenceReady(); },
		.request_presence_lost  = [this]() { emit presenceLost(); },
	});
	presence_coordinator_.set_peer_hooks({
		.on_peer_restarted = [](std::uint32_t id)
		{
			qInfo() << "[Presence] peer" << id << "restarted";
		},
		.on_optional_peer_lost = [this](const std::string &name, std::uint32_t id)
		{
			on_optional_peer_lost(name, id);
		},
		.on_optional_peer_ready = [this](const std::string &name, std::uint32_t id)
		{
			on_optional_peer_ready(name, id);
		},
	});
	presence_coordinator_.set_lifecycle_hooks({
		.on_waiting_enter = [this]()
		{
			qInfo() << "[SM] -> Waiting";
			const auto missing = presence_coordinator_.missing_required_names();
			if (!missing.empty())
			{
				QString m;
				for (const auto &label : missing)
					m += " " + QString::fromStdString(label);
				qInfo() << "  missing:" << m;
			}
		},
		.on_operating_enter = [this]()
		{
			qInfo() << "[SM] -> Operating: all required constraints satisfied";
			// Post-sync check (once): a stale robot node from an unclean previous exit may have
			// synced in AFTER initialize() ran; flag an unexpected id so a lingering illegal
			// robot node is visible rather than silently colliding on the next update_node.
			check_robot_identity();
		},
		.on_operating_loop = [this]()
		{
			compute();
			if (auto it = graph_viewers.find(""); it != graph_viewers.end() && it->second)
				it->second->set_external_fps(states.at("Operating")->getActualFps());
		},
		.on_degraded_enter = []()
		{
			qInfo() << "[SM] -> Degraded: a required peer or node is no longer available";
		},
	});
	presence_coordinator_.start();

	QObject::connect(QCoreApplication::instance(), &QCoreApplication::aboutToQuit,
	                 this, &SpecificWorker::request_shutdown, Qt::UniqueConnection);

	// Debounced relayout timer: a burst of node arrivals (e.g. residual_concept spawning several obstacles,
	// or a peer joining) collapses into ONE twopi instead of one-per-node. Single-shot, restarted on each
	// structural change; fires on the main thread.
	relayout_timer_ = new QTimer(this);
	relayout_timer_->setSingleShot(true);
	QObject::connect(relayout_timer_, &QTimer::timeout, this, [this]()
	{
		if (not shutting_down_.load())
			trigger_graph_layout();
	});

	// Seed the known-node set with the graph as loaded, then relayout the DSR viewer whenever a NODE is
	// added or removed — so late arrivals (the residual_concept agent node id=14, its residual_* obstacles,
	// any joining peer) re-tidy the tree, not just the startup snapshot. QUEUED, never DirectConnection:
	// these signals fire on the FastDDS reader threads and the slot must run on the main thread (CLAUDE.md).
	for (const auto& n : G->get_nodes())
		known_node_ids_.insert(n.id());
	QObject::connect(G.get(), &DSR::DSRGraph::update_node_signal, this, &SpecificWorker::modify_node_slot,
	                 Qt::QueuedConnection);
	QObject::connect(G.get(), &DSR::DSRGraph::del_node_signal, this, &SpecificWorker::del_node_slot,
	                 Qt::QueuedConnection);

	// One-shot radial (twopi) relayout once the bootstrap graph has been ingested by the viewer, so the DSR
	// tree is well organized in the UI at startup. Delayed on the main-thread event loop so it runs after the
	// initial node/edge update signals have been processed (graph access stays on the main thread).
	QTimer::singleShot(1500, this, [this]()
	{
		if (shutting_down_.load())
			return;
		trigger_graph_layout();
		wire_view_data_signal();   // enable right-click "View data" → live FPS viewer on media-plane nodes
		wire_agent_status_overlay();   // colour every agent node by its live health (green/orange/red/grey)
		check_robot_identity();   // flag a stale/mismatched robot node ingested during bootstrap
	});

	// Put the viewer window back where the user left it. Queued at the head of the event loop rather than
	// called inline: GenericWorker::initialize() has created the window, but a geometry set before the
	// window manager has mapped it is silently overridden by some WMs.
	QTimer::singleShot(0, this, [this]() { restore_window_settings(); });

	// ── WHAT THIS AGENT IS ACTUALLY RUNNING ────────────────────────────────────────────────────
	//
	// ★PUBLISHED AT THE END OF initialize(), NOT WHERE THE CONFIG IS PARSED. This agent's own keys
	// are settled much earlier, but the SHARED presence unit reads its sixteen [Presence.*]/[Owns.*]
	// keys when the coordinator is configured, further down this same function. Publishing before
	// that armed the unread sweep on a registry those sixteen had not reached yet, and named every
	// one of them "in the file, read by nothing" - sixteen confident false positives from the one
	// check whose whole value is that it does not cry wolf. The rule is general: publish when the
	// LAST reader has run, which is the end of startup, not the end of parsing. (An agent with
	// [Platform.*]/[Scenario.*] overlays must also publish after those are applied.)
	//
	// Prints only the DELTAS - values differing from the code default, plus every A/B arm even at its
	// default - and writes the full table to etc/config_effective.csv, this run's own record of which
	// arm it was. Config is read once at startup, so a file's mtime never says which run used it.
	//
	// declare_complete() is a CLAIM - that every config key this agent reads goes through a Reader -
	// and it ARMS the unread sweep. It became true once the shared readers
	// (common/agent_presence_monitor, concept_manifest::resolve) were migrated; before that the sweep
	// reported INCONCLUSIVE rather than an empty list, because an empty list reads as a clean bill of
	// health. common/config_report/check_registry_complete.sh robot_concept is the grep that stops the claim
	// from rotting into a lie - re-run it whenever a config read is added.
	rc::cfg::exempt_generated_prefixes();
	rc::cfg::registry().declare_complete("robot_concept");
	rc::cfg::Reader(configLoader, "robot_concept").publish("etc/config_effective.csv");
}

// A node was inserted OR an attribute was updated (update_node_signal covers both). Relayout only when the id
// is genuinely NEW — attribute churn (residual writes its box + Σ every cycle) must NOT trigger a relayout.
void SpecificWorker::modify_node_slot(std::uint64_t id, const std::string& /*type*/)
{
	if (shutting_down_.load())
		return;
	if (known_node_ids_.insert(id).second)   // .second == true ⇒ this id was not present ⇒ a NEW node
		schedule_graph_relayout();
}

// A node was removed → drop it from the set and re-tidy.
void SpecificWorker::del_node_slot(std::uint64_t id)
{
	if (shutting_down_.load())
		return;
	if (known_node_ids_.erase(id) > 0)
		schedule_graph_relayout();
}

// Coalesce a burst of structural changes into a single relayout: (re)start the single-shot debounce timer.
void SpecificWorker::schedule_graph_relayout()
{
	if (relayout_timer_)
		relayout_timer_->start(400);
}

// One-shot diagnostic: verify the robot node (Agent.robot_name) carries the canonical id declared in
// Agent.configFile. A stale robot node left by an unclean previous exit (which no peer reaps while
// etc/robot_concept.toml is absent) surfaces here as an unexpected id — the same mismatch that makes
// update_node(robot_name) throw. We only WARN: DSR keeps names unique, so this is the sole robot node and
// deleting it would be worse than the leak.
void SpecificWorker::check_robot_identity()
{
	if (robot_identity_checked_ or shutting_down_.load() or robot_name.empty())
		return;
	robot_identity_checked_ = true;
	if (auto s = G->get_node(robot_name); s.has_value() and s->id() != canonical_robot_id_)
		qWarning() << "[graph] robot node" << QString::fromStdString(robot_name) << "has unexpected id"
		           << s->id() << "(expected" << canonical_robot_id_
		           << ") — likely a stale node from an unclean previous exit; stop agents with SIGTERM, "
		              "not kill -9, and ensure etc/robot_concept.toml exists so peers reap it.";

	// Publish WHERE this robot is, once, alongside the identity check that already runs here — same
	// node, same one-shot timing, and it needs the graph to be up for exactly the same reason.
	// ⚠ update_node is a WHOLE-NODE write: an attribute absent from the copy is ERASED (see
	//   dsr-node-attr-erasure-hazard). Re-fetch, add, write back — never write a stale copy.
	// Any ONE parsed value is reason to write: gating on a single key would silently drop the rest
	// whenever that key was missing from the base file.
	if (not scenario_name_.empty() or holonomic_.has_value() or max_linear_speed_.has_value()
	    or max_rot_speed_.has_value() or max_linear_accel_.has_value() or max_linear_decel_.has_value()
	    or wheel_radius_.has_value() or axes_length_.has_value() or wheel_base_.has_value()
	    or min_linear_speed_.has_value() or min_rot_speed_.has_value())
	{
		if (auto n = G->get_node(robot_name); n.has_value())
		{
			if (not scenario_name_.empty())
				G->add_or_modify_attrib_local<scenario_name_att>(n.value(), scenario_name_);
			// WHAT this base can do. A differential base cannot move sideways, and nothing in the
			// graph said so: the controller issues setSpeedBase(side, adv, rot) unconditionally and
			// room_concept's odometry carries a dx_local = side*dt term, so on the differential Shadow both were
			// describing motion the robot cannot make. Published on the SAME one-shot write as
			// scenario_name — same node, same reason to wait for the graph.
			if (holonomic_.has_value())
				G->add_or_modify_attrib_local<robot_holonomic_att>(n.value(), *holonomic_);
			// Base CAPABILITY, not policy. A consumer's own speed limit is a preference and must
			// assert itself <= these; substituting one for the other is what let the pose clamp
			// rate-limit real motion by a comfort setting.
			if (max_linear_speed_) G->add_or_modify_attrib_local<robot_max_linear_speed_att>(n.value(), *max_linear_speed_);
			if (max_rot_speed_)    G->add_or_modify_attrib_local<robot_max_rot_speed_att>(n.value(), *max_rot_speed_);
			if (max_linear_accel_) G->add_or_modify_attrib_local<robot_max_linear_accel_att>(n.value(), *max_linear_accel_);
			if (max_linear_decel_) G->add_or_modify_attrib_local<robot_max_linear_decel_att>(n.value(), *max_linear_decel_);
			if (wheel_radius_)     G->add_or_modify_attrib_local<robot_wheel_radius_att>(n.value(), *wheel_radius_);
			if (axes_length_)      G->add_or_modify_attrib_local<robot_axes_length_att>(n.value(), *axes_length_);
			if (wheel_base_)       G->add_or_modify_attrib_local<robot_wheel_base_att>(n.value(), *wheel_base_);
#ifdef RC_HAVE_ROBOT_DEADBAND_ATTRS
			if (min_linear_speed_) G->add_or_modify_attrib_local<robot_min_linear_speed_att>(n.value(), *min_linear_speed_);
			if (min_rot_speed_)    G->add_or_modify_attrib_local<robot_min_rot_speed_att>(n.value(), *min_rot_speed_);
#endif
			if (rc::safe_update_node(*G, n.value()))
				qInfo() << "[graph] scenario_name =" << QString::fromStdString(scenario_name_)
				        << "| robot_holonomic ="
				        << (holonomic_.has_value() ? (*holonomic_ ? "true" : "false") : "(absent)")
				        << "published on" << QString::fromStdString(robot_name);
			else
				qWarning() << "[graph] could NOT publish scenario_name — room_concept will refuse to"
				              " start if its config defines scenario overlays.";
		}
	}
}


void SpecificWorker::compute()
{
	// robot_concept's compute() is intentionally minimal: sensor reading runs in
	// background threads. We only turn their atomic frame counters into a 3 Hz
	// rate readout here (unconditional qInfo, so no Verbose/DSR/DDS log flood).
	static FPSCounter compute_fps;
	compute_fps.print("Compute (void)", 5000);

	publish_battery();   // own period, [Battery] publish_period_ms

	static auto   last      = std::chrono::steady_clock::now();
	static std::uint64_t last_rgbd = 0, last_imu = 0, last_ricoh = 0;
	static std::uint64_t last_helios = 0, last_bpearl = 0, last_fullpose = 0;
	const auto    now = std::chrono::steady_clock::now();
	const double  dt  = std::chrono::duration<double>(now - last).count();
	// The raw estimate is (integer frame delta / dt): over a short window this quantises
	// hard — at a ~0.4s window one missed/extra frame is ±2.5Hz, and the ext-DDS streams
	// count in wait_and_poll() batches whose boundaries alias against the window, so the
	// readout jitters even though the source rate is stable. Fix = a longer window (finer
	// quantum: at 2s, ±1 frame is only ±0.5Hz) + a light EWMA to absorb the residual
	// batch aliasing. This measures reception precisely; it is NOT DDS propagation noise.
	constexpr double kRateWindowS = 2.0;
	if (dt >= kRateWindowS)   // long window + EWMA below; only PRINT when the smoothed rate moves
	{
		const std::uint64_t r = rgbd_frames_.load(std::memory_order_relaxed);
		const std::uint64_t i = imu_frames_.load(std::memory_order_relaxed);
		const std::uint64_t c = ricoh_frames_.load(std::memory_order_relaxed);
		const std::uint64_t hl = helios_frames_.load(std::memory_order_relaxed);
		const std::uint64_t bp = bpearl_frames_.load(std::memory_order_relaxed);
		const std::uint64_t fp = fullpose_frames_.load(std::memory_order_relaxed);
		// Instantaneous window rate → EWMA. Seed on first sample; alpha 0.5 settles in a few
		// windows after a real rate change while erasing per-window quantisation wobble.
		constexpr double kAlpha = 0.5;
		static double ema_rgbd = -1.0, ema_helios = -1.0, ema_bpearl = -1.0, ema_imu = -1.0, ema_ricoh = -1.0,
		              ema_fullpose = -1.0;
		const auto ewma = [](double& s, double inst)
		{ s = (s < 0.0) ? inst : kAlpha * inst + (1.0 - kAlpha) * s; return s; };
		const double f_rgbd   = ewma(ema_rgbd,   static_cast<double>(r  - last_rgbd)   / dt);
		const double f_imu    = ewma(ema_imu,    static_cast<double>(i  - last_imu)    / dt);
		const double f_ricoh  = ewma(ema_ricoh,  static_cast<double>(c  - last_ricoh)  / dt);
		const double f_helios = ewma(ema_helios, static_cast<double>(hl - last_helios) / dt);
		const double f_bpearl = ewma(ema_bpearl, static_cast<double>(bp - last_bpearl) / dt);
		const double f_fullpose = ewma(ema_fullpose, static_cast<double>(fp - last_fullpose) / dt);
		// Per-thread heartbeat, one table row each. src label: "off" when the whole path is
		// gated out (no reader thread), "local" while robot_concept bridges Ice→media itself,
		// "ext-DDS" once negotiation hands the plane to the external producer (bridge off) — which
		// now includes the IMU, whose producer is imu_dds. Adding a sensor is one row here. Print
		// only when a rate moves >= kHzPrintDelta or a src label flips, so steady-state jitter
		// doesn't reprint every sample.
		const auto src_label = [](bool enabled, const std::atomic<bool>* bridge) -> const char*
		{
			if (not enabled)         return "off";
			if (bridge == nullptr)   return "local";   // no external producer (IMU)
			return bridge->load(std::memory_order_relaxed) ? "local" : "ext-DDS";
		};
		struct FpsField { const char* label; double hz; const char* src; };
		const FpsField fields[] = {
			{ "ZEDThread",      f_rgbd,   src_label(params.ENABLE_ZED,   &bridge_zed_)   },
			{ "HeliosThread",   f_helios, src_label(params.ENABLE_LIDAR, &bridge_lidar_) },
			{ "BpearlThread",   f_bpearl, src_label(params.ENABLE_LIDAR, &bridge_lidar_) },
			{ "IMUThread",      f_imu,    src_label(params.ENABLE_IMU,   &bridge_imu_)   },
			{ "Ricoh360Thread", f_ricoh,  src_label(params.ENABLE_RICOH, &bridge_ricoh_) },
			// Odometry (FullPoseEstimationPub). Not a thread of ours and not on the media plane: it is
			// pushed by the producer's Ice callback, so the src is always "ice" — 0.0 Hz here means the
			// publisher (webots-bridge / base) is silent, not that a reader of ours stalled.
			{ "FullPoseSub",    f_fullpose, "ice" },
		};
		constexpr int NFIELDS = static_cast<int>(std::size(fields));
		// Print every rate window (~2 s) so the per-stream Hz table is always visible in the terminal,
		// not only when a rate happens to move.
		{
			QString line;
			for (int k = 0; k < NFIELDS; ++k)
				line += QString::asprintf("%s[%s:%s] %5.1f Hz",
				                          k ? " | " : "", fields[k].label, fields[k].src, fields[k].hz);
			qInfo().noquote() << line;
		}
		last = now; last_rgbd = r; last_imu = i; last_ricoh = c;
		last_helios = hl; last_bpearl = bp; last_fullpose = fp;

			// Publish live media-plane throughput onto each sensor's descriptor node (main thread, so
			// the graph write is safe). The frames travel over zero-copy DDS SHM and never hit the wire,
			// so this self-reported media_bps is the only way the mind network view can show real
			// per-stream media bandwidth.
			//
			// media_bps = LOCAL publish rate (SensorMediaPublisher, while robot_concept bridges) +
			// EXTERNAL received rate (bytes summed by the DDS monitor, while a hardware producer owns
			// the plane). Only one side is active per stream at a time, so the sum is the true rate
			// either way. External-only nodes (bpearl) carry no local publisher (keys empty). "helios" carries
			// BOTH: our own publisher while bridging, the external producer otherwise.
			const struct { const char* node; std::vector<std::string> keys;
			               std::atomic<std::uint64_t>* ext; bool enabled; } media_nodes[] = {
				{"zed",     {"rgb", "depth"}, &zed_bytes_,    params.ENABLE_ZED},
				{"ricoh",   {"rgb360"},       &ricoh_bytes_,  params.ENABLE_RICOH},
				{"helios",  {"lidar"},        &helios_bytes_, params.ENABLE_LIDAR},
				{"bpearl",  {},               &bpearl_bytes_, params.ENABLE_LIDAR},
				{"imu",     {"imu"},          &imu_bytes_,    params.ENABLE_IMU},
			};
			static std::map<std::string, std::uint64_t> last_ext_bytes;
			for (const auto& mn : media_nodes)
			{
				if (not mn.enabled)
					continue;
				double bps = mn.keys.empty() ? 0.0 : media_.current_bps(mn.keys);
				if (mn.ext != nullptr)
				{
					const std::uint64_t cur = mn.ext->load(std::memory_order_relaxed);
					auto [it, inserted] = last_ext_bytes.try_emplace(mn.node, cur);   // seed → no first-tick spike
					if (not inserted)
					{
						bps += static_cast<double>(cur - it->second) / dt;
						it->second = cur;
					}
				}
				if (auto n = G->get_node(mn.node); n.has_value())
				{
					G->add_or_modify_attrib_local<media_bps_att>(n.value(), static_cast<float>(bps));
					rc::safe_update_node(*G, n.value());
				}
			}

			// Publish the node→ICE-port map (constant; written only when missing/changed to avoid CRDT
			// churn) so the mind view can merge each SHM producer with its mediaplanedds endpoint.
			for (const auto& [pnode, pport] : media_ice_ports_)
				if (auto n = G->get_node(pnode); n.has_value())
				{
					const std::string val = std::to_string(pport);
					const auto it = n->attrs().find("media_ice_port");
					if (it == n->attrs().end() or it->second.str() != val)
					{
						G->add_or_modify_attrib_local<media_ice_port_att>(n.value(), val);
						rc::safe_update_node(*G, n.value());
					}
				}
	}

	// Low-rate media-source negotiation (~every 3 s): are zed_camera / ricoh_omni_dds
	// publishing their planes on DDS? Relay each descriptor + stop bridging if so; fall
	// back to bridging if not. Both run on the same timer, each gated by its own selector.
	static auto last_neg = std::chrono::steady_clock::now();
	if (std::chrono::duration<double>(now - last_neg).count() >= 3.0)
	{
		for (auto& g : media_groups_)
			negotiate(g);
		last_neg = now;
	}
}

////////////////////////////////////////////////////////////////////////////////////////////////
void SpecificWorker::emergency()
{
	qInfo() << "Emergency worker";
    //emergencyCODE
    //
    //if (SUCCESSFUL) //The componet is safe for continue
    //  emmit goToRestore()
}

void SpecificWorker::restore()
{
	qInfo() << "Restore worker";
    //restoreCODE
    //Restore emergency component
}

int SpecificWorker::startup_check()
{
	qInfo() << "Startup check";
	QTimer::singleShot(200, QCoreApplication::instance(), SLOT(quit()));
	return 0;
}


void SpecificWorker::read_lidar_thread()
{
	bool empty_lidar_logged = false;
	// Normalize a source timestamp (ns or ms) to epoch ms; see read_rgbd_thread.
	constexpr auto to_epoch_ms = [](long long t) -> std::uint64_t
	{
		return t > 1'000'000'000'000'000LL
		           ? static_cast<std::uint64_t>(t / 1'000'000)   // ns -> ms
		           : static_cast<std::uint64_t>(t);              // already ms
	};
	std::vector<float> lidar_xyz;   // reused interleaved xyz scratch for the media plane
	// Start fast so the loop oversamples the source and the EMA below can measure the TRUE source
	// period (starting slow would lock the loop to its own rate); it then converges up to ~1× period.
	auto wait_period = std::chrono::milliseconds(5);
	std::uint64_t last_lidar_stamp_ms = 0;   // self-sync: dedup by source stamp
	double lidar_src_period_ms = -1.0;       // self-sync: source period from stamp deltas (NOT wall clock)
	const bool lidar_upload_enabled = params.DSR_LIDAR_FPS >= 0;
	const auto lidar_interval_ms = params.DSR_LIDAR_FPS > 0
		? std::chrono::milliseconds(1000 / params.DSR_LIDAR_FPS)
		: std::chrono::milliseconds(0);
	auto last_lidar_upload = std::chrono::steady_clock::time_point{};
	// DDS monitors for the two external lidar planes (created on demand once their
	// descriptors are relayed onto the helios/bpearl nodes); reset when we bridge again.
	std::unique_ptr<rc::media::LidarSubscriber> helios_sub, bpearl_sub;
	// Retry cadence for bringing those monitors up. Once ONE of them is live this loop paces on its
	// 100 ms wait_and_poll (~10 Hz), and the sleep below only fires when NEITHER exists — so an
	// un-throttled retry re-asks the factory ten times a second for a plane whose producer simply is
	// not up yet, and each miss speaks. Throttle to ~1 Hz, matching LidarPlaneReader's own discovery.
	auto next_sub_attempt = std::chrono::steady_clock::time_point{};
	while (!stop_lidar_thread && !shutting_down_.load())
	{
		if (not bridge_lidar_.load(std::memory_order_relaxed))
		{
			// lidar3d_dds owns the planes. Don't bridge — SUBSCRIBE to helios+bpearl only to
			// report their FPS ([HeliosThread]/[BpearlThread] in compute()).
			if (const auto now = std::chrono::steady_clock::now();
			    (not helios_sub or not bpearl_sub) and now >= next_sub_attempt)
			{
				next_sub_attempt = now + std::chrono::seconds(1);
				if (not helios_sub) helios_sub = rc::media::make_lidar_subscriber_from_graph(*G, "helios", "lidar");
				if (not bpearl_sub) bpearl_sub = rc::media::make_lidar_subscriber_from_graph(*G, "bpearl", "lidar");
			}
			// Sum received bytes (count × stride × 4) so compute() can report each lidar's real SHM
			// throughput as media_bps, not only its frame rate.
			if (helios_sub)   // wait_and_poll paces the loop (blocks up to 100 ms)
				helios_frames_.fetch_add(
					helios_sub->wait_and_poll([this](const rc::media::LidarFrame& f, std::int64_t)
						{ helios_bytes_.fetch_add(static_cast<std::uint64_t>(f.count()) * f.stride() * sizeof(float),
						                          std::memory_order_relaxed); }, 100),
					std::memory_order_relaxed);
			if (bpearl_sub)
				bpearl_frames_.fetch_add(
					bpearl_sub->poll([this](const rc::media::LidarFrame& f, std::int64_t)
						{ bpearl_bytes_.fetch_add(static_cast<std::uint64_t>(f.count()) * f.stride() * sizeof(float),
						                          std::memory_order_relaxed); }),
					std::memory_order_relaxed);
			if (not helios_sub and not bpearl_sub)
				std::this_thread::sleep_for(std::chrono::milliseconds(200));   // descriptors not ready yet
			continue;
		}
		if (helios_sub) helios_sub.reset();   // producing/bridging again -> stop monitoring
		if (bpearl_sub) bpearl_sub.reset();
		RoboCompLidar3D::TData data;
		try
		{
			data = lidar3d_proxy->getLidarData(
				"", 0.f, static_cast<float>(M_PI) * 2.f, params.LIDAR_DECIMATION_FACTOR);
		}
		catch (const Ice::Exception& e)
		{
			qWarning() << "[read_lidar] getLidarData failed:" << e.what() << "retrying...";
			std::this_thread::sleep_for(std::chrono::milliseconds(100));
			continue;
		}

		if (data.points.empty())
		{
			if (!empty_lidar_logged)
			{
				std::print(stderr, "[read_lidar] Empty LiDAR stream received. Waiting for points...\n");
				empty_lidar_logged = true;
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(100));
			continue;
		}
		else if (empty_lidar_logged)
		{
			std::print("[read_lidar] LiDAR stream recovered.\n");
			empty_lidar_logged = false;
		}

		// Self-synchronize with the source: advance only on a genuinely new scan (dedup by timestamp)
		// and poll at ~2× the source period — derived from the SOURCE stamp deltas, not our own loop
		// timing (using wall-clock between our ingests is circular and death-spirals the rate down).
		const std::uint64_t stamp_ms = to_epoch_ms(data.timestamp);
		if (stamp_ms != 0 && stamp_ms == last_lidar_stamp_ms)
		{
			std::this_thread::sleep_for(wait_period);   // duplicate: wait one poll period, re-check
			continue;
		}
		if (stamp_ms != 0)
		{
			if (last_lidar_stamp_ms != 0)
			{
				const double src_dt = static_cast<double>(stamp_ms - last_lidar_stamp_ms);   // source period (ms)
				if (src_dt > 0.5 && src_dt < 2000.0)
				{
					lidar_src_period_ms = (lidar_src_period_ms < 0.0) ? src_dt : 0.8 * lidar_src_period_ms + 0.2 * src_dt;
					wait_period = std::chrono::milliseconds(std::max<long>(1, static_cast<long>(0.5 * lidar_src_period_ms + 0.5)));
				}
			}
			last_lidar_stamp_ms = stamp_ms;
		}

		// --- Media plane: publish the full-rate LiDAR scan (interleaved xyz, metres) ---
		// Carried OUT of the DSR graph, stamped per-frame. Independent of the throttled
		// DSR laser_* upload below (which may be decimated/disabled via DSR_LIDAR_FPS).
		if (media_.lidar_ready())
		{
			const std::size_t n = data.points.size();
			lidar_xyz.resize(n * 3);
			for (std::size_t i = 0; i < n; ++i)
			{
				lidar_xyz[3 * i + 0] = data.points[i].x * 0.001f;
				lidar_xyz[3 * i + 1] = data.points[i].y * 0.001f;
				lidar_xyz[3 * i + 2] = data.points[i].z * 0.001f;
			}
			SensorMediaPublisher::LidarFrameView v;
			v.stamp_ms = to_epoch_ms(data.timestamp);
			v.points   = lidar_xyz.data();
			v.count    = static_cast<std::uint32_t>(n);
			v.stride   = 3;
			v.format   = rc::media::LIDAR_FORMAT_XYZ_F32;
			media_.publish_lidar(v);
		}
		media_.maybe_report_stats(SensorMediaPublisher::StatsGroup::Lidar, std::chrono::seconds(5));

		const auto  now_steady_lidar  = std::chrono::steady_clock::now();
		const bool do_lidar_upload = lidar_upload_enabled && ((lidar_interval_ms.count() == 0)
			|| (now_steady_lidar - last_lidar_upload >= lidar_interval_ms));
		if (do_lidar_upload)
		{
			last_lidar_upload = now_steady_lidar;
			const auto n = data.points.size();
			std::vector<float> xs(n), ys(n), zs(n);
			for (std::size_t i = 0; i < n; ++i)
			{
				xs[i] = data.points[i].x * 0.001f;
				ys[i] = data.points[i].y * 0.001f;
				zs[i] = data.points[i].z * 0.001f;
			}
			if (auto laser_node = G->get_node("helios"); laser_node.has_value())
			{
				G->add_or_modify_attrib_local<laser_X_att>(laser_node.value(), std::move(xs));
				G->add_or_modify_attrib_local<laser_Y_att>(laser_node.value(), std::move(ys));
				G->add_or_modify_attrib_local<laser_Z_att>(laser_node.value(), std::move(zs));
				G->add_or_modify_attrib_local<laser_timestamp_att>(laser_node.value(), static_cast<uint64_t>(data.timestamp));
				// Last use of laser_node: move it in so the (multi-MB) laser blobs are
				// moved into the engine instead of deep-copied under the graph write lock.
				rc::safe_update_node(*G, std::move(laser_node.value()));
			}
			else if (!shutting_down_.load())
				qWarning() << "Laser node not found in DSR graph";
		}

		lidar_frames_.fetch_add(1, std::memory_order_relaxed);
		std::this_thread::sleep_for(wait_period);
	}
}

template <class Frame, class Sub>
void SpecificWorker::monitor_external_image_plane(std::unique_ptr<Sub>& sub,
                                                  const std::type_identity_t<std::function<std::unique_ptr<Sub>()>>& make_sub,
                                                  std::atomic<std::uint64_t>& frame_counter,
                                                  std::atomic<std::uint64_t>& byte_counter,
                                                  std::uint64_t& mon_frames,
                                                  std::chrono::steady_clock::time_point& report_at,
                                                  const char* producer, const char* stream_label)
{
	if (not sub)
	{
		sub = make_sub();          // descriptor relayed onto its DSR node -> bind the subscriber
		mon_frames = 0;
		report_at = std::chrono::steady_clock::now();
	}
	if (not sub)
	{
		std::this_thread::sleep_for(std::chrono::milliseconds(200));   // descriptor not ready yet
		return;
	}
	// Accumulate the received payload bytes (size() = valid image bytes) so compute() can report the
	// external stream's real SHM throughput as media_bps, not just its frame rate.
	const int n = sub->wait_and_poll([&byte_counter](const Frame& f, std::int64_t)
		{ byte_counter.fetch_add(static_cast<std::uint64_t>(f.size()), std::memory_order_relaxed); }, 200);
	mon_frames += static_cast<std::uint64_t>(n);
	// Feed the compute() heartbeat with the external rate: while bypassing, the producer path
	// never runs, so this counter only ever counts DDS frames — the heartbeat reads the live
	// topic instead of a misleading 0.0 Hz.
	frame_counter.fetch_add(static_cast<std::uint64_t>(n), std::memory_order_relaxed);
	const auto now = std::chrono::steady_clock::now();
	const double dt = std::chrono::duration<double>(now - report_at).count();
	if (dt >= 5.0)
	{
		// ALIVE rate meter dropped (redundant with the compute() heartbeat); keep only the
		// exceptional SILENT stall warning per the stream-stall logging rule.
		if (mon_frames == 0)
			std::print("[Media] {} external DDS publisher SILENT — no {} frames on domain 7 in {:.0f}s\n",
			           producer, stream_label, dt);
		mon_frames = 0;
		report_at = now;
	}
}

void SpecificWorker::read_rgbd_thread()
{
	bool empty_rgbd_logged = false;
	// Start fast so the loop oversamples the camera and the EMA below measures the TRUE frame period
	// (starting slow would lock it to its own rate); it then converges up to ~1.1× the camera rate.
	auto wait_period = std::chrono::milliseconds(5);
	const bool rgb_upload_enabled = params.DSR_RGB_FPS >= 0;
	const bool depth_upload_enabled = params.DSR_DEPTH_FPS >= 0;
	const auto rgb_interval_ms = params.DSR_RGB_FPS > 0
		? std::chrono::milliseconds(1000 / params.DSR_RGB_FPS)
		: std::chrono::milliseconds(0);
	const auto depth_interval_ms = params.DSR_DEPTH_FPS > 0
		? std::chrono::milliseconds(1000 / params.DSR_DEPTH_FPS)
		: std::chrono::milliseconds(0);
	auto last_rgb_upload   = std::chrono::steady_clock::time_point{};
	auto last_depth_upload = std::chrono::steady_clock::time_point{};
	std::uint64_t last_rgbd_stamp_ms = 0;   // self-sync: dedup by source stamp
	double rgbd_src_period_ms = -1.0;       // self-sync: source period from stamp deltas (NOT wall clock)
	// External-publisher monitor (only used while zed_camera owns the plane).
	std::unique_ptr<rc::media::MediaSubscriber> ext_rgb_sub;
	std::uint64_t ext_frames = 0;
	auto ext_report_at = std::chrono::steady_clock::now();
	while (!stop_rgbd_thread && !shutting_down_.load())
	{
		if (not bridge_zed_.load(std::memory_order_relaxed))
		{
			// zed_camera is the external DDS producer (descriptor relayed into DSR by
			// negotiate()). Don't pull/publish; SUBSCRIBE to its rgb stream just to report
			// "external publish" + the observed frame rate (fed to the [ZEDThread] heartbeat).
			monitor_external_image_plane<rc::media::ImageFrame>(
				ext_rgb_sub, [this]{ return rc::media::make_image_subscriber_from_graph(*G, "zed", "rgb"); },
				rgbd_frames_, zed_bytes_, ext_frames, ext_report_at, "zed_camera", "rgb");
			continue;
		}
		if (ext_rgb_sub) ext_rgb_sub.reset();   // we are producing again -> stop monitoring
		const auto loop_start = std::chrono::steady_clock::now();
		try
		{
			RoboCompCameraRGBDSimple::TRGBD frame;
			try
			{
				frame = camerargbdsimple_proxy->getAll("camera");
			}
			catch (const Ice::Exception& e)
			{
				qWarning() << "[read_rgbd] getAll failed:" << e.what() << "retrying...";
				std::this_thread::sleep_for(std::chrono::milliseconds(100));
				continue;
			}

			const bool empty_rgb = frame.image.width <= 0 || frame.image.height <= 0 || frame.image.image.empty();
			const bool empty_depth = frame.depth.width <= 0 || frame.depth.height <= 0 || frame.depth.depth.empty();
			// Point cloud is disabled in the webots_bridge (unused now); gate on rgb+depth only.
			if (empty_rgb || empty_depth)
			{
				if (!empty_rgbd_logged)
				{
					std::print("[read_rgbd] Empty RGBD stream received. Waiting for RGB and depth data...\n");
					empty_rgbd_logged = true;
				}
				std::this_thread::sleep_for(std::chrono::milliseconds(100));
				continue;
			}
			else if (empty_rgbd_logged)
			{
				std::print("[read_rgbd] RGBD stream recovered.\n");
				empty_rgbd_logged = false;
			}

			// Self-synchronize with the source: advance only on a genuinely new frame (dedup by the RGB
			// capture stamp) and poll at just above the source rate (~1.1×) — derived from the SOURCE stamp
			// deltas, not our own loop timing (wall-clock between ingests is circular and death-spirals the
			// rate down). getAll() ships a full image even for a DUPLICATE, so every extra poll is a full
			// wasted RGBD transfer over Ice; keep the poll factor just above 1× to not miss frames while
			// minimizing double-pulls. The dedup below only stops RE-PUBLISHING — the Ice payload already
			// crossed the wire — so the poll factor, not the dedup, is what bounds zed->robot_concept flow.
			{
				const long long rgb_t = frame.image.alivetime;
				const std::uint64_t stamp_ms = rgb_t > 1'000'000'000'000'000LL
					? static_cast<std::uint64_t>(rgb_t / 1'000'000) : static_cast<std::uint64_t>(rgb_t);
				if (stamp_ms != 0 && stamp_ms == last_rgbd_stamp_ms)
				{
					std::this_thread::sleep_for(wait_period);   // duplicate: wait one poll period, re-check
					continue;
				}
				if (stamp_ms != 0)
				{
					if (last_rgbd_stamp_ms != 0)
					{
						const double src_dt = static_cast<double>(stamp_ms - last_rgbd_stamp_ms);   // source period (ms)
						if (src_dt > 0.5 && src_dt < 2000.0)
						{
							rgbd_src_period_ms = (rgbd_src_period_ms < 0.0) ? src_dt : 0.8 * rgbd_src_period_ms + 0.2 * src_dt;
							// Poll at ~1.1× the source rate (wait 0.9× the source period): fast enough to
							// never miss a frame, but avoids the ~2× full-image over-pull that 0.5× caused.
							wait_period = std::chrono::milliseconds(std::max<long>(1, static_cast<long>(0.9 * rgbd_src_period_ms + 0.5)));
						}
					}
					last_rgbd_stamp_ms = stamp_ms;
				}
			}

			// --- Media plane: publish full-rate RGB + depth pixels via zero-copy DDS ---
			// This carries the heavy payload OUT of the DSR graph. SensorMediaPublisher
			// copies into the loaned SHM slot, leaving the source buffers intact for the
			// (optional) DSR writes below, which can still std::move them.
			if (media_.ready())
			{
				// Normalize the camera alivetime to epoch MILLISECONDS so the media
				// stamp matches the rest of the system (joints, lidar timestamp_ms).
				// The ZED SDK reports epoch ns (~1.7e18); a Webots bridge may already
				// report ms (~1.7e12). Scale down only ns-magnitude values, so this is
				// correct whichever source is live (and a no-op if already ms).
				constexpr auto to_epoch_ms = [](long long t) -> std::uint64_t
				{
					return t > 1'000'000'000'000'000LL
					           ? static_cast<std::uint64_t>(t / 1'000'000)   // ns -> ms
					           : static_cast<std::uint64_t>(t);              // already ms
				};
				const auto &img = frame.image;
				// Tag the TRUE channel order: the webots-bridge component (our live CameraRGBDSimple source)
				// delivers RGB-ordered bytes, so publish them as FORMAT_RGB8. Consumers with an RGB8 path
				// (retina RGB2BGR, the room/robot viewers no-swap) then get correct colours without the
				// per-consumer BGR8 workaround. If a real ZED emitting true BGR is ever bridged here, tag
				// FORMAT_BGR8 for that source instead (drive it from config rather than hard-coding).
				media_.publish_image("rgb", {
					.stamp_ms = to_epoch_ms(img.alivetime),
					.width    = static_cast<std::uint32_t>(img.width),
					.height   = static_cast<std::uint32_t>(img.height),
					.step     = static_cast<std::uint32_t>(img.width) * 3u,
					.format   = rc::media::FORMAT_RGB8,
					.data     = reinterpret_cast<const std::uint8_t*>(img.image.data()),
					.nbytes   = img.image.size()});

				const auto &dep = frame.depth;
				const std::size_t dep_pix = static_cast<std::size_t>(dep.width) * static_cast<std::size_t>(dep.height);
				if (dep_pix > 0)
				{
					const std::size_t bpp = dep.depth.size() / dep_pix;
					const bool f32 = (bpp == 4);
					media_.publish_image("depth", {
						.stamp_ms = to_epoch_ms(dep.alivetime),
						.width    = static_cast<std::uint32_t>(dep.width),
						.height   = static_cast<std::uint32_t>(dep.height),
						.step     = static_cast<std::uint32_t>(dep.width) * (f32 ? 4u : 2u),
						.format   = f32 ? rc::media::FORMAT_DEPTH_F32 : rc::media::FORMAT_Z16,
						.data     = reinterpret_cast<const std::uint8_t*>(dep.depth.data()),
						.nbytes   = dep.depth.size()});
				}
			}
			media_.maybe_report_stats(SensorMediaPublisher::StatsGroup::Image, std::chrono::seconds(5));

			const auto now_steady = std::chrono::steady_clock::now();
			const bool do_rgb   = rgb_upload_enabled && ((rgb_interval_ms.count()   == 0) || (now_steady - last_rgb_upload   >= rgb_interval_ms));
			const bool do_depth = depth_upload_enabled && ((depth_interval_ms.count() == 0) || (now_steady - last_depth_upload >= depth_interval_ms));
			if (auto cam_node = G->get_node("zed"); cam_node.has_value())
			{
				if (do_rgb)
				{
					last_rgb_upload = now_steady;
					G->add_or_modify_attrib_local<cam_rgb_width_att>(cam_node.value(), frame.image.width);
					G->add_or_modify_attrib_local<cam_rgb_height_att>(cam_node.value(), frame.image.height);
					G->add_or_modify_attrib_local<cam_rgb_focalx_att>(cam_node.value(), frame.image.focalx);
					G->add_or_modify_attrib_local<cam_rgb_focaly_att>(cam_node.value(), frame.image.focaly);
					G->add_or_modify_attrib_local<cam_rgb_depth_att>(cam_node.value(), 3);
					G->add_or_modify_attrib_local<cam_rgb_cameraID_att>(cam_node.value(), 0);
					G->add_or_modify_attrib_local<cam_rgb_att>(cam_node.value(), std::move(frame.image.image));
					G->add_or_modify_attrib_local<cam_rgb_alivetime_att>(cam_node.value(), static_cast<std::uint64_t>(frame.image.alivetime));
					rc::safe_update_node(*G, cam_node.value());
				}

				if (do_depth)
				{
					last_depth_upload = now_steady;
					G->add_or_modify_attrib_local<cam_depth_width_att>(cam_node.value(), frame.depth.width);
					G->add_or_modify_attrib_local<cam_depth_height_att>(cam_node.value(), frame.depth.height);
					G->add_or_modify_attrib_local<cam_depth_focalx_att>(cam_node.value(), frame.depth.focalx);
					G->add_or_modify_attrib_local<cam_depth_focaly_att>(cam_node.value(), frame.depth.focaly);
					G->add_or_modify_attrib_local<cam_depthFactor_att>(cam_node.value(), frame.depth.depthFactor);
					G->add_or_modify_attrib_local<cam_depth_att>(cam_node.value(), std::move(frame.depth.depth));
					// Last use of cam_node in this block: move it in so the camera blobs are
					// moved into the engine instead of deep-copied under the graph write lock.
					rc::safe_update_node(*G, std::move(cam_node.value()));
				}
			}
			else if (!shutting_down_.load())
				qWarning() << "Camera node not found in DSR graph";

			rgbd_frames_.fetch_add(1, std::memory_order_relaxed);
			const auto loop_elapsed = std::chrono::steady_clock::now() - loop_start;
			if (loop_elapsed < wait_period)
				std::this_thread::sleep_for(wait_period - loop_elapsed);
		}
		catch (const Ice::Exception& e)
		{
			qWarning() << "[read_rgbd] Ice exception:" << e.what();
		}
	}
}

void SpecificWorker::build_media_groups()
{
	// One entry per sensor plane group. The proxy pointers bind to the generated members:
	//   mediaplanedds_proxy   Proxies.MediaPlaneDDS   zed_camera      port 12002
	//   mediaplanedds1_proxy  Proxies.MediaPlaneDDS1  ricoh_omni_dds  port 10099
	//   mediaplanedds2_proxy  Proxies.MediaPlaneDDS2  lidar3d_dds helios  port 11890
	//   mediaplanedds3_proxy  Proxies.MediaPlaneDDS3  lidar3d_dds bpearl  port 11889 (Shadow only)
	// The lidar group holds the physical lidars under a single shared bridge_lidar_: it only stops
	// bridging once EVERY plane in the group relays a descriptor (see negotiate()). advertise_node/
	// -streams is what robot_concept re-advertises as its own plane while it is the producer (bridging).
	//
	// A plane whose DSR node is ABSENT is not added at all. The graph loaded from Agent.configFile is
	// what says which sensors this robot actually carries: shadow.json has helios + bpearl, p3bot.json
	// has helios only. Registering a plane the robot does not have would leave `p.present` false for
	// ever, so negotiate()'s all_up could never become true and "auto" would bridge over Ice for ever
	// while the real helios DDS producer was ignored — a silent, permanent half-failure. Skipping it
	// keeps the group honest: it waits for exactly the producers this robot has.
	//
	// Built imperatively (not a braced initializer_list): MediaPlane holds a std::future and is
	// therefore move-only, which an initializer_list can't hold.
	const auto add_plane = [this](MediaGroup& g, std::string node,
	                              const RoboCompMediaPlaneDDS::MediaPlaneDDSPrxPtr* prx)
	{
		if (not G->get_node(node).has_value())
		{
			qInfo() << "[MediaNeg]" << QString::fromStdString(g.tag) << ": no"
			        << QString::fromStdString(node)
			        << "node in the graph — this robot has no such sensor; plane not registered";
			return;
		}
		auto& p = g.planes.emplace_back();
		p.node = std::move(node);
		p.proxy = prx;
	};

	media_groups_.clear();
	media_groups_.reserve(5);

	auto& zed = media_groups_.emplace_back();
	zed.tag = "ZED"; zed.bridge = &bridge_zed_; zed.source = &params.ZED_SOURCE;
	zed.enabled = &params.ENABLE_ZED; zed.advertise_node = "zed"; zed.advertise_streams = {"rgb", "depth"};
	add_plane(zed, "zed", &mediaplanedds_proxy);

	auto& ricoh = media_groups_.emplace_back();
	ricoh.tag = "360"; ricoh.bridge = &bridge_ricoh_; ricoh.source = &params.RICOH_SOURCE;
	ricoh.enabled = &params.ENABLE_RICOH; ricoh.advertise_node = "ricoh"; ricoh.advertise_streams = {"rgb360"};
	add_plane(ricoh, "ricoh", &mediaplanedds1_proxy);

	auto& lidar = media_groups_.emplace_back();
	lidar.tag = "LiDAR"; lidar.bridge = &bridge_lidar_; lidar.source = &params.LIDAR_SOURCE;
	lidar.enabled = &params.ENABLE_LIDAR; lidar.advertise_node = "helios"; lidar.advertise_streams = {"lidar"};
	add_plane(lidar, "helios", &mediaplanedds2_proxy);
	add_plane(lidar, "bpearl", &mediaplanedds3_proxy);

	// IMU. That day came: imu_dds (Proxies.MediaPlaneDDS4, port 11891) is the external producer, so
	// this plane negotiates exactly like the others — "auto" adopts it as soon as it relays a
	// descriptor, and read_imu_thread then stops pulling over Ice and only subscribes to report the
	// observed rate. Point MediaPlaneDDS4 at a dead port (or force "ice") to go back to bridging.
	auto& imu = media_groups_.emplace_back();
	imu.tag = "IMU"; imu.bridge = &bridge_imu_; imu.source = &params.IMU_SOURCE;
	imu.enabled = &params.ENABLE_IMU; imu.advertise_node = "imu"; imu.advertise_streams = {"imu"};
	add_plane(imu, "imu", &mediaplanedds4_proxy);

	// Wheel odometry. The producer is the base: shadow_bridge_dds in simulation (Proxies.MediaPlaneDDS5,
	// port 11892). The descriptor goes on the ROBOT node, since odometry has no sensor node of its own.
	// While nobody answers, FullPose_newFullPose publishes each Ice sample, so the real robot (whose
	// base speaks only Ice) still has the stream, at the base's own rate.
	auto& odom = media_groups_.emplace_back();
	odom.tag = "Odom"; odom.bridge = &bridge_odom_; odom.source = &params.ODOM_SOURCE;
	odom.enabled = &params.ENABLE_ODOM; odom.advertise_node = robot_name; odom.advertise_streams = {"odom"};
	add_plane(odom, robot_name, &mediaplanedds5_proxy);

	// Resolve each plane's MediaPlaneDDS ICE port from its proxy string ("… -p 12002 …") so the mind
	// view can fuse the SHM producer node with its mediaplanedds:<port> endpoint. Parsed once here.
	media_ice_ports_.clear();
	for (auto& g : media_groups_)
		for (auto& p : g.planes)
			if (p.proxy and *p.proxy)
			{
				const std::string s = (*p.proxy)->ice_toString();
				if (const auto pos = s.find("-p "); pos != std::string::npos)
					try { media_ice_ports_[p.node] = std::stoi(s.substr(pos + 3)); } catch (...) {}
			}
}

void SpecificWorker::prime_media_groups()
{
	// One bounded round at startup so adoption is near-immediate instead of waiting for the
	// first ~3 s compute() tick: fire every plane's async query concurrently, wait a short
	// bounded time for the in-flight results (down peers fail fast on localhost), then run a
	// normal negotiate() pass to harvest + decide. Bounded blocking here only, once.
	for (auto& g : media_groups_)
		if (*g.enabled and *g.source != "ice")
			for (auto& p : g.planes)
				if (p.proxy and *p.proxy)
					try { p.pending = (*p.proxy)->getMediaDescriptorAsync(); }
					catch (const Ice::Exception&) { p.present = false; }
	for (auto& g : media_groups_)
		for (auto& p : g.planes)
			if (p.pending.valid())
				p.pending.wait_for(std::chrono::milliseconds(300));   // concurrent -> total ~= max, not sum
	for (auto& g : media_groups_)
		negotiate(g);
}

void SpecificWorker::negotiate(MediaGroup& g)
{
	if (not *g.enabled)
		return;   // whole path disabled — nothing to negotiate

	// Forced "ice": never defer to an external DDS producer — stay bridging via Ice RPC.
	if (*g.source == "ice")
	{
		g.bridge->store(true, std::memory_order_relaxed);
		return;
	}

	// Non-blocking per plane: harvest a completed async query (if ready), relay its descriptor,
	// then relaunch. p.present carries the last completed result across ticks so the compute()
	// thread never blocks on getMediaDescriptor(). all_up gates the group's bridge: EVERY plane the
	// group registered must have its producer up. build_media_groups() only registers planes whose
	// DSR sensor node exists, so on a robot without a bpearl the lidar group is helios alone and
	// all_up means exactly that. An EMPTY group registered nothing (the robot has none of these
	// sensors) — treat that as "no external producer found" and keep bridging, rather than letting a
	// vacuous all-of-nothing hand the plane to a DDS producer that does not exist.
	bool all_up = not g.planes.empty();
	for (auto& p : g.planes)
	{
		if (p.pending.valid() and p.pending.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
		{
			std::string desc;
			try { desc = p.pending.get(); }
			catch (const Ice::Exception&) { desc.clear(); }   // peer down/hung -> absent
			// A descriptor only counts as an adoption signal when the producer says its stream is
			// actually LIVE. ready=false means "plane advertised, no data flowing" — adopting that
			// stops our bridge and hands the sensor to a silent producer, taking it dark. Seen for
			// real: an imu_dds pointed at the wrong IMU port had its DDS writer up (so it answered
			// with a descriptor) while every getDataImu() was refused. Unparseable JSON is treated
			// the same as absent, which keeps us bridging — the safe side.
			p.present = false;
			if (not desc.empty())
				if (const auto d = rc::media::MediaDescriptor::from_json(desc); d.has_value())
				{
					p.present = d->ready;
					// Latch the physics whenever the driver states it, INDEPENDENTLY of `ready`.
					// A producer that is up but not yet streaming still knows its own geometry and
					// noise, and that fact does not expire when the stream does.
					if (not d->model.empty())
						p.model = d->model;
				}
			if (p.present and desc != p.last_relayed)
			{
				write_media_descriptor(p.node, desc);
				p.last_relayed = desc;
			}
		}
		if (not p.pending.valid() and p.proxy and *p.proxy)
		{
			try { p.pending = (*p.proxy)->getMediaDescriptorAsync(); }
			catch (const Ice::Exception&) { p.present = false; }   // couldn't even dispatch
		}
		if (not p.present)
			all_up = false;   // peer absent -> keep/resume bridging
	}

	// Forced "dds": always treat the external producer(s) as authoritative (never bridge).
	// Relays above still ran so the monitor's subscriber can bind to the plane.
	if (*g.source == "dds")
	{
		g.bridge->store(false, std::memory_order_relaxed);
		return;
	}

	// auto: hand the plane(s) to DDS once every producer is up; resume bridging if any drops.
	if (all_up)
	{
		if (g.bridge->exchange(false))
			qInfo().noquote() << QString::asprintf(
				"[MediaNeg] %s: all producers publishing on DDS — relaying descriptors; robot_concept stops bridging",
				g.tag.c_str());
	}
	else
	{
		if (not g.bridge->exchange(true))
			qInfo().noquote() << QString::asprintf(
				"[MediaNeg] %s: a producer is absent — robot_concept resumes bridging", g.tag.c_str());
		// coverage dropped: re-advertise our own plane and forget the relays.
		bool had_relay = false;
		for (auto& p : g.planes)
			if (not p.last_relayed.empty()) { p.last_relayed.clear(); had_relay = true; }
		if (had_relay)
		{
			// Carry the physics across the transport switch: our own bridged descriptor
			// re-states whatever model this node's driver last advertised, so geometry and
			// noise do not blink out of the graph at the moment the sensor path degrades.
			const rc::media::SensorModel* m = nullptr;
			for (const auto& p : g.planes)
				if (p.node == g.advertise_node and not p.model.empty()) { m = &p.model; break; }
			write_media_descriptor(g.advertise_node,
			                       media_.descriptor_json(g.advertise_streams, m));
		}
	}
}

void SpecificWorker::write_media_descriptor(const std::string& node_name, const std::string& descriptor_json)
{
	auto node = G->get_node(node_name);
	if (not node.has_value())
	{
		qWarning() << "[MediaNeg]" << QString::fromStdString(node_name)
		           << "node not found — cannot relay media descriptor";
		return;
	}
	G->add_or_modify_attrib_local<media_descriptor_att>(node.value(), descriptor_json);
	rc::safe_update_node(*G, node.value());
}

// body<-sensor from the sensor's incoming RT edge. Returns identity (and says so) when the edge or
// its attributes are missing, which is the safe answer: the viewer then shows the device frame, the
// way it always did, instead of silently drawing a wrong pose.
QMatrix4x4 SpecificWorker::body_from_sensor(const std::string& sensor)
{
	QMatrix4x4 m;   // Qt default-constructs to the identity
	const auto node = G->get_node(sensor);
	if (not node.has_value()) { qWarning() << "[view-data] no node" << QString::fromStdString(sensor); return m; }
	const auto parent_id = G->get_attrib_by_name<parent_att>(node.value());
	if (not parent_id.has_value()) { qWarning() << "[view-data] no parent for" << QString::fromStdString(sensor); return m; }
	const auto edge = G->get_edge(parent_id.value(), node->id(), "RT");
	if (not edge.has_value()) { qWarning() << "[view-data] no RT edge for" << QString::fromStdString(sensor); return m; }
	const auto rot = G->get_attrib_by_name<rt_rotation_euler_xyz_att>(edge.value());
	const auto tr  = G->get_attrib_by_name<rt_translation_att>(edge.value());
	if (not rot.has_value() or not tr.has_value() or rot->get().size() != 3 or tr->get().size() != 3)
	{
		qWarning() << "[view-data] RT edge for" << QString::fromStdString(sensor) << "has no rt_* attributes";
		return m;
	}
	// Same composition the rest of the fleet uses for rt_rotation_euler_xyz: Rx * Ry * Rz, then translate.
	m.translate(tr->get()[0], tr->get()[1], tr->get()[2]);
	m.rotate(qRadiansToDegrees(rot->get()[0]), 1, 0, 0);
	m.rotate(qRadiansToDegrees(rot->get()[1]), 0, 1, 0);
	m.rotate(qRadiansToDegrees(rot->get()[2]), 0, 0, 1);
	qInfo().noquote() << QString::asprintf("[view-data] %s body<-sensor: euler (%.3f %.3f %.3f) rad, t (%.3f %.3f %.3f) m",
	                                       sensor.c_str(), rot->get()[0], rot->get()[1], rot->get()[2],
	                                       tr->get()[0], tr->get()[1], tr->get()[2]);
	return m;
}

void SpecificWorker::trigger_graph_layout()
{
	// Re-run the DSR graph viewer's automatic layout with the Graphviz engine from Agent.graph_layout
	// so the node/edge graph is legible at startup. No-op when the graph view is disabled
	// (Agent.graph=false) or not yet created. Main-thread only (graph/GUI access).
	const auto it = graph_viewers.find("");
	if (it == graph_viewers.end() || !it->second)
		return;

	QWidget* graph_widget = it->second->get_widget(DSR::DSRViewer::view::graph);
	auto* graph_viewer = qobject_cast<DSR::GraphViewer*>(graph_widget);
	if (!graph_viewer)
		return;

	// Run now and once more queued, so the layout also happens after any pending node/edge
	// update signals have been processed by the viewer.
	const std::string alg = graph_layout_;
	graph_viewer->compute_layout(alg.c_str());
	QMetaObject::invokeMethod(graph_viewer,
	                          [graph_viewer, alg]() { graph_viewer->compute_layout(alg.c_str()); },
	                          Qt::QueuedConnection);
}

void SpecificWorker::wire_view_data_signal()
{
	// Right-clicking a node whose raw stream lives on the media plane (no inline blob in the graph)
	// makes dsr_gui emit GraphViewer::view_data_signal(id, type). robot_concept is the one agent with
	// the graph up AND subscribed to every stream, so it answers with a live per-node FPS viewer.
	// Main-thread only (graph/GUI access); no-op when the graph view is disabled (Agent.graph=false).
	const auto it = graph_viewers.find("");
	if (it == graph_viewers.end() || !it->second)
		return;
	auto* graph_viewer = qobject_cast<DSR::GraphViewer*>(it->second->get_widget(DSR::DSRViewer::view::graph));
	if (!graph_viewer)
		return;
	// QueuedConnection + UniqueConnection: the source signal originates on the GUI thread, but keep the
	// CLAUDE.md discipline uniform, and make a second call (re-init) idempotent rather than double-wire.
	QObject::connect(graph_viewer, &DSR::GraphViewer::view_data_signal, this,
	                 &SpecificWorker::open_stream_viewer,
	                 static_cast<Qt::ConnectionType>(Qt::QueuedConnection | Qt::UniqueConnection));
}

void SpecificWorker::wire_agent_status_overlay()
{
	// Every agent already paints its own node under "mind" (rc::AgentStatePublisher writes
	// agent_fsm_state/agent_presence_state/color on it). The one state nobody can self-report is
	// death: a crashed agent's node just freezes on its last colour. Since robot_concept is the agent
	// that displays the complete graph, it is the natural observer — it ages each agent's heartbeat
	// and greys out the ones that stopped beating, so "everything green" actually means everything is
	// alive AND working. Main-thread only; no-op when the graph view is disabled (Agent.graph=false).
	const auto it = graph_viewers.find("");
	if (it == graph_viewers.end() || !it->second)
		return;
	auto* graph_viewer = qobject_cast<DSR::GraphViewer*>(it->second->get_widget(DSR::DSRViewer::view::graph));
	if (!graph_viewer)
		return;
	// Display-only horizon, INTENTIONALLY decoupled from Presence.heartbeat_timeout_ms. That one is
	// deliberately long (15-25 s across the fleet) because acting on a short silence — declaring a
	// required peer lost and shutting down — proved hypersensitive to graph-publish stalls and to the
	// retina's restart window. Greying a node early costs nothing and is undone the moment the
	// heartbeat resumes, so the display gets its own, much shorter knob.
	// Registered like every other key. If this setup runs AFTER the table is published the row simply
	// does not appear in that run's printout; it cannot be mis-reported as unread, because the sweep
	// stays INCONCLUSIVE until the shared [Presence.*] reader is migrated too.
	int stale_after_ms = 3000;
	rc::cfg::Reader(configLoader, "robot_concept").opt("Presence.stale_display_ms", stale_after_ms,
	        "display-only: grey a peer's node after this silence (ms), decoupled from heartbeat_timeout_ms",
	        rc::cfg::diagnostic);
	agent_status_overlay_.start(G, graph_viewer, stale_after_ms);
}

void SpecificWorker::open_stream_viewer(std::uint64_t node_id, const std::string &type)
{
	// Map the clicked DSR node to its media-plane stream and open the matching viewer. Names are the
	// media descriptor node names authored in initialize() (zed/ricoh/helios/imu) plus the per-device
	// lidar nodes (helios/bpearl). Each viewer builds its OWN subscriber via the shared factory here on
	// the main thread (the required consumer pattern) and polls it itself.
	std::string node_name;
	if (auto n = G->get_node(node_id); n.has_value())
		node_name = n->name();
	qInfo() << "[view-data] request for node" << QString::fromStdString(node_name)
	        << "id" << node_id << "type" << QString::fromStdString(type);

	// One live viewer per node id: re-clicking raises the existing one instead of stacking windows.
	if (auto existing = stream_viewers_.find(node_id); existing != stream_viewers_.end() and existing->second)
	{
		existing->second->show();
		existing->second->raise();
		existing->second->activateWindow();
		return;
	}

	QWidget *viewer = nullptr;
	if (node_name == "zed")
	{
		if (auto sub = rc::media::make_image_subscriber_from_graph(*G, "zed", "rgb"))
			viewer = new rc::viewers::ImageStreamViewer(std::move(sub), "zed — RGB (media plane)");
	}
	else if (node_name == "ricoh")
	{
		if (auto sub = rc::media::make_image360_subscriber_from_graph(*G, "ricoh", "rgb360"))
			viewer = new rc::viewers::Image360Viewer(std::move(sub), "ricoh — 360 panorama (media plane)");
	}
	else if (node_name == "helios" or node_name == "bpearl")
	{
		// each node shows its own ring.
		std::unique_ptr<rc::media::LidarSubscriber> helios, bpearl;
		if (node_name != "bpearl") helios = rc::media::make_lidar_subscriber_from_graph(*G, "helios", "lidar");
		if (node_name != "helios") bpearl = rc::media::make_lidar_subscriber_from_graph(*G, "bpearl", "lidar");
		// Draw in the ROBOT frame, not the sensor's. A cloud arrives in the DEVICE frame, and for an
		// INVERTED sensor that frame is the body turned over — so an untransformed window shows the
		// room x-flipped and two differently-mounted lidars disagree on screen while both are
		// correct. Read here, on the main thread, from the RT edge (static mounts, so once is enough).
		const QMatrix4x4 hx = body_from_sensor("helios"), bx = body_from_sensor("bpearl");
		if (helios or bpearl)
			viewer = new rc::viewers::LidarStreamViewer(std::move(helios), std::move(bpearl),
			                                            QString::fromStdString(node_name + " — points (media plane, ROBOT frame)"),
			                                            hx, bx);
	}
	else if (node_name == "imu")
	{
		if (auto sub = rc::media::make_imu_subscriber_from_graph(*G, "imu", "imu"))
			viewer = new rc::viewers::ImuStreamViewer(std::move(sub), "imu — data (media plane)");
	}
	else if (type == "room")
	{
		// Data lives in the graph node (delimiting_polygon_x/y), not the media plane → read from G.
		viewer = new rc::viewers::RoomPolygonViewer(G, node_id, "room — delimiting polygon (graph)");
	}
	else if (type == "battery")
	{
		// battery_* attributes written by this agent (specificworker_battery.cpp) → drawn battery + values.
		viewer = new rc::viewers::BatteryNodeViewer(G, node_id, "battery — state (graph)");
	}
	else if (type == "robot")
	{
		// 3D OpenGL view of the .obj mesh named in the node's `path` attribute.
		viewer = new rc::viewers::RobotMeshViewer(G, node_id, "robot — mesh (path attr)");
	}
	else if (node_name == "semantic")
	{
		// Dense ADE20K-150 label map lives as attributes on the node (semantic_labels/width/height),
		// published low-freq by the retina → colourise + hover-readout from G, no media plane.
		// NB: the retina's semantic/skeleton/masks nodes all share type "semantic_grid", so these
		// branch on node NAME, not type.
		viewer = new rc::viewers::SemanticGridViewer(G, node_id, "semantic — ADE20K label map (graph)");
	}
	else if (node_name == "skeleton")
	{
		// BODY_18 human poses live as attributes on the node (skeleton_count + skeleton_kp_xyz,
		// count*18*3 floats, ZED camera frame) → 3D OpenGL skeleton view read from G.
		viewer = new rc::viewers::SkeletonNodeViewer(G, node_id, "skeleton — BODY_18 poses (graph)");
	}
	else if (node_name == "residual")   // node renamed "grid"→"residual" (type stays "grid")
	{
		// residual_concept's Beta occupancy belief field (grid_occupancy_prob/var + meta) + occupied/
		// border cell layers → 3D risk-column field, mirroring the retina residual display.
		viewer = new rc::viewers::GridNodeViewer(G, node_id, "residual — belief field (graph)");
	}

	if (viewer == nullptr)
	{
		qInfo() << "[view-data] node" << QString::fromStdString(node_name)
		        << "(type" << QString::fromStdString(type)
		        << ") has no media-plane stream to view (producer not up yet, or unsupported type)";
		return;
	}

	// Drop the map entry when the window is closed (WA_DeleteOnClose) so a later click re-creates it.
	QObject::connect(viewer, &QObject::destroyed, this, [this, node_id](QObject *)
	{
		stream_viewers_.erase(node_id);
	});
	stream_viewers_[node_id] = viewer;
	viewer->show();
}

void SpecificWorker::read_ricoh_thread()
{
	if (camera360rgb_proxy == nullptr)
	{
		qWarning() << "[read_ricoh] no Camera360RGB proxy configured — ricoh media stream disabled";
		return;
	}
	// Bridge Ice → media plane: pull the RAW stitched 360 panorama straight from the
	// Camera360RGB source (the webots-bridge component) and republish it on the zero-copy
	// DDS plane (rc/ricoh/rgb). This bypasses RGBD_360's lidar-fusion hop, which caps the
	// rate at ~12 Hz; the raw panorama runs at the bridge's full rate. RGB only (no depth).
	bool empty_logged = false;
	// Start fast so the loop oversamples the source; the EMA converges the poll
	// period up to ~1× the source period (see read_rgbd_thread for the rationale).
	auto wait_period = std::chrono::milliseconds(5);
	std::uint64_t last_stamp_ms = 0;        // self-sync: dedup by source stamp
	double src_period_ms = -1.0;            // self-sync: source period from stamp deltas
	// getROI can throw / return empty while the Camera360RGB source is not yet up. Treat
	// that as peer-not-ready: back off and log only the first failure + a periodic
	// heartbeat instead of flooding at 10 Hz.
	std::uint64_t getroi_fail = 0;
	constexpr std::uint64_t GETROI_LOG_EVERY = 50;   // ~ every 50 backoff cycles
	constexpr auto to_epoch_ms = [](long long t) -> std::uint64_t
	{
		return t > 1'000'000'000'000'000LL
		           ? static_cast<std::uint64_t>(t / 1'000'000)   // ns -> ms
		           : static_cast<std::uint64_t>(t);              // already ms
	};
	// External-publisher monitor (only used while ricoh_omni_dds owns the 360 plane).
	std::unique_ptr<rc::media::Image360Subscriber> ext_ricoh_sub;
	std::uint64_t ext_ricoh_frames = 0;
	auto ext_ricoh_report_at = std::chrono::steady_clock::now();
	while (!stop_ricoh_thread && !shutting_down_.load())
	{
		if (not bridge_ricoh_.load(std::memory_order_relaxed))
		{
			// ricoh_omni_dds is the external DDS producer (descriptor relayed into DSR by
			// negotiate()). Don't pull/publish; SUBSCRIBE to its 360 stream just to report
			// "external publish" + the observed frame rate. Mirror of the ZED monitor branch.
			monitor_external_image_plane<rc::media::Image360Frame>(
				ext_ricoh_sub, [this]{ return rc::media::make_image360_subscriber_from_graph(*G, "ricoh", "rgb360"); },
				ricoh_frames_, ricoh_bytes_, ext_ricoh_frames, ext_ricoh_report_at, "ricoh_omni_dds", "360");
			continue;
		}
		if (ext_ricoh_sub) ext_ricoh_sub.reset();   // we are producing again -> stop monitoring
		const auto loop_start = std::chrono::steady_clock::now();
		try
		{
			RoboCompCamera360RGB::TImage frame;
			try
			{
				// Full panorama: getROI(-1,…) returns the whole stitched image.
				frame = camera360rgb_proxy->getROI(-1, -1, -1, -1, -1, -1);
			}
			catch (const Ice::Exception& e)
			{
				if (getroi_fail++ % GETROI_LOG_EVERY == 0)
					qWarning() << "[read_ricoh] Camera360RGB getROI unavailable (source not up"
					           << "yet?) — backing off. err:" << e.what();
				std::this_thread::sleep_for(std::chrono::milliseconds(500));   // peer-not-ready backoff
				continue;
			}
			if (getroi_fail != 0)
			{
				qInfo() << "[read_ricoh] getROI recovered after" << getroi_fail << "failed attempts";
				getroi_fail = 0;
			}

			const bool empty_rgb = frame.width <= 0 || frame.height <= 0 || frame.image.empty();
			if (empty_rgb)
			{
				if (!empty_logged)
				{
					std::print("[read_ricoh] Empty 360 stream received. Waiting for Camera360RGB data...\n");
					empty_logged = true;
				}
				std::this_thread::sleep_for(std::chrono::milliseconds(100));
				continue;
			}
			else if (empty_logged)
			{
				std::print("[read_ricoh] 360 stream recovered.\n");
				empty_logged = false;
			}

			// Self-synchronize with the source: advance only on a genuinely new frame
			// (dedup by capture stamp) and pace at ~2× the source period, derived from
			// SOURCE stamp deltas (not wall clock — that death-spirals the rate).
			{
				const std::uint64_t stamp_ms = to_epoch_ms(frame.timestamp);
				if (stamp_ms != 0 && stamp_ms == last_stamp_ms)
				{
					std::this_thread::sleep_for(wait_period);
					continue;
				}
				if (stamp_ms != 0)
				{
					if (last_stamp_ms != 0)
					{
						const double src_dt = static_cast<double>(stamp_ms - last_stamp_ms);
						if (src_dt > 0.5 && src_dt < 2000.0)
						{
							src_period_ms = (src_period_ms < 0.0) ? src_dt : 0.8 * src_period_ms + 0.2 * src_dt;
							wait_period = std::chrono::milliseconds(std::max<long>(1, static_cast<long>(0.5 * src_period_ms + 0.5)));
						}
					}
					last_stamp_ms = stamp_ms;
				}
			}

			// Keep the ricoh node's image geometry equal to what the source actually delivers, as the zed
			// path does for its node. Written ONLY ON CHANGE (a frame size is constant for a run, so this
			// is one update, not one per frame). cam_fov / cam_projection are NOT touched: an
			// equirectangular panorama's projection is fixed by the projection, not by the frame.
			if (auto ricoh_node = G->get_node("ricoh"); ricoh_node.has_value())
			{
				const auto w = G->get_attrib_by_name<cam_rgb_width_att>(ricoh_node.value());
				const auto h = G->get_attrib_by_name<cam_rgb_height_att>(ricoh_node.value());
				if (not w.has_value() or not h.has_value() or w.value() != frame.width or h.value() != frame.height)
				{
					G->add_or_modify_attrib_local<cam_rgb_width_att>(ricoh_node.value(), static_cast<int>(frame.width));
					G->add_or_modify_attrib_local<cam_rgb_height_att>(ricoh_node.value(), static_cast<int>(frame.height));
					rc::safe_update_node(*G, ricoh_node.value());
					qInfo() << "[read_ricoh] ricoh node image size ->" << frame.width << "x" << frame.height;
				}
			}

			// Publish the RGB panorama on the wide Image360Frame plane. The Camera360RGB source is
			// webots-derived and delivers RGB-ordered bytes (same as the ZED path above), so tag the
			// TRUE order IMG360_FORMAT_RGB8. Consumers' RGB8 path (retina RGB2BGR) then yields correct
			// colours without the BGR8 workaround. Tag BGR8 only for a source that emits genuine BGR.
			if (media_.image360_ready())
			{
				media_.publish_image360({
					.stamp_ms = to_epoch_ms(frame.timestamp),
					.width    = static_cast<std::uint32_t>(frame.width),
					.height   = static_cast<std::uint32_t>(frame.height),
					.step     = static_cast<std::uint32_t>(frame.width) * 3u,
					.format   = rc::media::IMG360_FORMAT_RGB8,
					.data     = reinterpret_cast<const std::uint8_t*>(frame.image.data()),
					.nbytes   = frame.image.size()});
			}
			media_.maybe_report_stats(SensorMediaPublisher::StatsGroup::Image360, std::chrono::seconds(5));

			ricoh_frames_.fetch_add(1, std::memory_order_relaxed);
			const auto loop_elapsed = std::chrono::steady_clock::now() - loop_start;
			if (loop_elapsed < wait_period)
				std::this_thread::sleep_for(wait_period - loop_elapsed);
		}
		catch (const Ice::Exception& e)
		{
			qWarning() << "[read_ricoh] Ice exception:" << e.what();
		}
	}
}

void SpecificWorker::read_imu_thread()
{
	// A null IMU proxy no longer kills this thread — it only rules out BRIDGING. When imu_dds owns
	// the plane the monitor branch below needs no proxy at all, and reporting that external rate is
	// precisely what this thread is for then.
	if (imu_proxy == nullptr)
		qWarning() << "[read_imu] no IMU proxy configured — Ice bridging disabled (external DDS producer only)";
	bool error_logged = false;
	// Pace by the measured IMU interval (NOT the Compute period, which hard-capped it). Start small
	// so it ramps up to the source rate rather than down from a slow 10 Hz.
	auto wait_period = std::chrono::milliseconds(5);
	std::uint64_t last_imu_stamp_ms = 0;   // self-sync: dedup by source stamp
	double imu_src_period_ms = -1.0;       // self-sync: source period from stamp deltas (NOT wall clock)
	// Normalize a source timestamp (ns or ms) to epoch ms; see read_rgbd_thread.
	constexpr auto to_epoch_ms = [](long long t) -> std::uint64_t
	{
		return t > 1'000'000'000'000'000LL
		           ? static_cast<std::uint64_t>(t / 1'000'000)   // ns -> ms
		           : static_cast<std::uint64_t>(t);              // already ms
	};
	// External-publisher monitor (only used while imu_dds owns the plane).
	std::unique_ptr<rc::media::ImuSubscriber> ext_imu_sub;
	// Throttle the discovery retry to ~1 Hz. Once the subscriber is live the loop paces on its
	// wait_and_poll; the sleep below only fires while it does NOT exist, so an un-throttled retry
	// would re-ask the factory five times a second and each miss speaks. Mirrors the lidar monitor.
	auto next_imu_sub_attempt = std::chrono::steady_clock::time_point{};
	while (!stop_imu_thread && !shutting_down_.load())
	{
		if (not bridge_imu_.load(std::memory_order_relaxed))
		{
			// imu_dds is the external DDS producer (its descriptor was relayed onto the "imu" node by
			// negotiate()). Don't pull over Ice and don't publish — the samples pass straight through
			// from imu_dds to the consumers. SUBSCRIBE only to note the observed frequency, so the
			// [IMUThread] heartbeat reads the live topic instead of a misleading 0.0 Hz.
			if (const auto now = std::chrono::steady_clock::now();
			    not ext_imu_sub and now >= next_imu_sub_attempt)
			{
				next_imu_sub_attempt = now + std::chrono::seconds(1);
				ext_imu_sub = rc::media::make_imu_subscriber_from_graph(*G, "imu", "imu");
			}
			if (ext_imu_sub)   // wait_and_poll paces the loop (blocks up to 100 ms)
				imu_frames_.fetch_add(
					ext_imu_sub->wait_and_poll([this](const rc::media::ImuFrame&, std::int64_t)
						{
							// ImuFrame is bounded+plain (is_plain()==true), so its sizeof IS the
							// per-sample wire cost — no length field to read like the image/lidar planes.
							imu_bytes_.fetch_add(sizeof(rc::media::ImuFrame), std::memory_order_relaxed);
						}, 100),
					std::memory_order_relaxed);
			else
				std::this_thread::sleep_for(std::chrono::milliseconds(200));   // descriptor not ready yet
			continue;
		}
		if (ext_imu_sub)
		{
			ext_imu_sub.reset();       // we are bridging again -> stop monitoring
			last_imu_stamp_ms = 0;     // the monitoring gap is not a source period; don't feed the EMA
			imu_src_period_ms = -1.0;
		}
		if (imu_proxy == nullptr)
		{
			std::this_thread::sleep_for(std::chrono::milliseconds(500));   // nothing to bridge from
			continue;
		}
		RoboCompIMU::DataImu data;
		try
		{
			data = imu_proxy->getDataImu();
		}
		catch (const Ice::Exception& e)
		{
			if (!error_logged)
			{
				qWarning() << "[read_imu] getDataImu failed:" << e.what() << "retrying...";
				error_logged = true;
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(200));
			continue;
		}
		if (error_logged)
		{
			std::print("[read_imu] IMU stream recovered.\n");
			error_logged = false;
		}

		// Self-synchronize with the source: advance only on a genuinely new sample (dedup by stamp) and
		// poll at ~2× the source period — derived from the SOURCE stamp deltas, not our own loop timing
		// (wall-clock between ingests is circular and death-spirals the rate down; the old fixed
		// Compute-period sleep also hard-capped it at ~10 Hz).
		const std::uint64_t stamp_ms = to_epoch_ms(data.acc.timestamp);
		if (stamp_ms != 0 && stamp_ms == last_imu_stamp_ms)
		{
			std::this_thread::sleep_for(wait_period);   // duplicate: wait one poll period, re-check
			continue;
		}
		if (stamp_ms != 0)
		{
			if (last_imu_stamp_ms != 0)
			{
				const double src_dt = static_cast<double>(stamp_ms - last_imu_stamp_ms);   // source period (ms)
				if (src_dt > 0.5 && src_dt < 2000.0)
				{
					imu_src_period_ms = (imu_src_period_ms < 0.0) ? src_dt : 0.8 * imu_src_period_ms + 0.2 * src_dt;
					wait_period = std::chrono::milliseconds(std::max<long>(1, static_cast<long>(0.5 * imu_src_period_ms + 0.5)));
				}
			}
			last_imu_stamp_ms = stamp_ms;
		}

		// The IMU is NOT mirrored into the graph. It used to be: six attribute writes per sample on one
		// shared node at ~125 Hz, CRDT-replicated to every agent and waking every peer's attribute slot
		// whether it wanted the IMU or not. It now rides the media plane only (rc/imu/data), which is
		// what that plane exists for — a dedicated DDS domain isolated from the DSR domain precisely so
		// high-rate churn cannot perturb cortex resync.
		// ★ And it is what the real robot does: the IMU component publishes to that topic directly, so a
		// consumer's code is now identical in simulation and on hardware.
		// The two fields the graph carried that a naive frame would drop — the SIM clock and the gyro
		// variance — are in ImuFrame, so nothing was lost with the attributes.

		// --- Media plane: publish the IMU sample (tiny fixed payload), stamped per-frame ---
		// bridge_imu_ false ⇒ an external component owns rc/imu/data (Media.imu_source = "dds").
		// Publishing anyway would put two producers on one topic, and a consumer cannot tell which
		// sample it got — the failure would look like an intermittently wrong IMU, not a duplicate.
		if (media_.imu_ready() and bridge_imu_.load(std::memory_order_relaxed))
		{
			SensorMediaPublisher::ImuFrameView v;
			// The acc substruct carries the freshest capture stamp; all substructs
			// share a clock, so use it as the frame timestamp.
			v.stamp_ms = to_epoch_ms(data.acc.timestamp);
			v.acc[0]  = data.acc.XAcc;  v.acc[1]  = data.acc.YAcc;  v.acc[2]  = data.acc.ZAcc;
			v.gyro[0] = data.gyro.XGyr; v.gyro[1] = data.gyro.YGyr; v.gyro[2] = data.gyro.ZGyr;
			v.mag[0]  = data.mag.XMag;  v.mag[1]  = data.mag.YMag;  v.mag[2]  = data.mag.ZMag;
			v.rpy[0]  = data.rot.Roll;  v.rpy[1]  = data.rot.Pitch; v.rpy[2]  = data.rot.Yaw;
			v.temperature = data.temperature;
			// The two fields a media-plane consumer cannot reconstruct and must not have to guess.
			// simTimestamp is 0 on a real IMU, which is exactly the "not simulated" signal the
			// consumer needs; the gyro covariance is diagonal and isotropic, so m22 is its variance.
			v.sim_stamp_ms = static_cast<std::uint64_t>(std::max<long>(0, data.gyro.simTimestamp));
			v.gyro_var     = data.gyro.cov.m22;
			// The accelerometer covariance is diagonal and isotropic like the gyro's; m00 is the
			// horizontal variance, which is the pair a consumer integrates for a velocity change.
			v.acc_var      = data.acc.cov.m00;
			media_.publish_imu(v);
		}
		media_.maybe_report_stats(SensorMediaPublisher::StatsGroup::Imu, std::chrono::seconds(5));

		imu_frames_.fetch_add(1, std::memory_order_relaxed);
		std::this_thread::sleep_for(wait_period);
	}
}


/////////////////////////////////////////////////////////////////////////
//SUBSCRIPTION to newFullPose method from FullPoseEstimationPub interface
/////////////////////////////////////////////////////////////////////////
void SpecificWorker::FullPoseEstimationPub_newFullPose(RoboCompFullPoseEstimation::FullPoseEuler pose)
{
	if (shutting_down_.load())
		return;

	// Count the ARRIVAL, before any graph work: this measures the producer's publication rate, so a
	// sample that finds no robot node still counts as received.
	fullpose_frames_.fetch_add(1, std::memory_order_relaxed);

	// Fallback producer of rc/odom/data while no external one is adopted (see build_media_groups()).
	// SI on the wire whatever the base's unit, like the graph attributes below.
	if (params.ENABLE_ODOM and media_.odom_ready() and bridge_odom_.load(std::memory_order_relaxed))
	{
		const std::scoped_lock lock(odom_pub_mtx_);
		const std::uint64_t own_ms = pose.simulated ? static_cast<std::uint64_t>(pose.simTimestamp)
		                                            : static_cast<std::uint64_t>(pose.timestamp);
		const std::uint64_t prev = std::exchange(odom_prev_stamp_ms_, own_ms);
		const float s2 = odom_linear_scale_ * odom_linear_scale_;
		const auto lin_var = [s2](float v) { return v >= 0.f ? std::max(v * s2, 1e-12f) : -1.f; };
		SensorMediaPublisher::OdomFrameView v;
		v.stamp_ms     = static_cast<std::uint64_t>(pose.timestamp);
		v.sim_stamp_ms = pose.simulated ? static_cast<std::uint64_t>(pose.simTimestamp) : 0;
		// The interval since the previous sample on its own clock; 0 (unknown) on the first or after a gap.
		v.period_ms    = (prev != 0 and own_ms > prev and own_ms - prev < 1000) ? static_cast<float>(own_ms - prev) : 0.f;
		v.adv  = pose.adv  * odom_linear_scale_;
		v.side = pose.side * odom_linear_scale_;
		v.rot  = pose.rot;
		v.adv_var  = lin_var(pose.velCov.m11);   // forward = body +Y, see the variance note below
		v.side_var = lin_var(pose.velCov.m00);
		v.rot_var  = pose.velCov.m55 >= 0.f ? std::max(pose.velCov.m55, 1e-12f) : -1.f;
		media_.publish_odom(v);
	}

	// The battery simulator integrates the robot's own motion on the producer's clock (simulation time in
	// Webots). The ground-truth pose is only for "is the robot on the charger pad", a simulator fact.
	if (battery_)
		battery_->observe_motion({.stamp_ms = pose.simulated ? static_cast<std::uint64_t>(pose.simTimestamp)
		                                                     : static_cast<std::uint64_t>(pose.timestamp),
		                          .v_mps = pose.adv * odom_linear_scale_, .w_radps = pose.rot,
		                          .gt_x = pose.x, .gt_y = pose.y, .has_gt = pose.simulated});

	// we do not add any noise here. It is up to the users.
	if (auto pose_node = G->get_node(robot_name); pose_node.has_value())
	{
		// Linear speeds in m/s whatever the producer's unit (see odom_linear_scale_); rot is rad/s on both.
		G->add_or_modify_attrib_local<robot_current_advance_speed_att>(pose_node.value(), pose.adv * odom_linear_scale_);
		G->add_or_modify_attrib_local<robot_current_side_speed_att>(pose_node.value(), pose.side * odom_linear_scale_);
		G->add_or_modify_attrib_local<robot_current_angular_speed_att>(pose_node.value(), pose.rot);
		G->add_or_modify_attrib_local<robot_current_speed_timestamp_att>(pose_node.value(), static_cast<unsigned long>(pose.timestamp));
		// Carry the producer's simulation clock through as well. The velocities above are per
		// SIMULATION second when they come from a simulator, so a consumer integrating them -- a
		// high-rate propagation between optimized poses, say -- has to integrate over this clock, not
		// over the wall stamp, or it over-counts by however far the sim is running behind real time.
		// The wall stamp stays authoritative for latency and staleness. Passing the flag rather than a
		// config setting means each consumer reads the answer off the sample itself.
		G->add_or_modify_attrib_local<robot_current_speed_sim_timestamp_att>(pose_node.value(), static_cast<unsigned long>(pose.simTimestamp));
		G->add_or_modify_attrib_local<robot_current_speed_simulated_att>(pose_node.value(), pose.simulated);

		// ── Per-sample velocity VARIANCE, as the producer states it ───────────────────────────────
		// FullPoseEuler has always carried this in velCov and this function used to DROP it, which is
		// why every consumer downstream falls back on an asserted constant. Forwarding it is what lets
		// a preintegrator weight a segment by the noise the sensor actually has rather than by a config
		// value that may describe a different robot — and it is the only channel through which a FASTER
		// odometry stream can tighten anything at all, because a noise DENSITY is invariant to sample
		// rate: only a smaller per-sample variance, or a shorter dt_sample, moves it.
		//
		// ★ FRAME, AND IT IS THE TRAP HERE. velCov is a BODY-frame quantity, and it could not be
		// anything else: it is written by the base driver, a component that has no notion of a room or
		// a world at all. It cannot express a covariance in a frame it does not know exists. (The same
		// conclusion from the physics: a world-frame velocity covariance would rotate with the robot and
		// fold the heading's own uncertainty into what is meant to be a property of the SENSOR.)
		// So its linear block is indexed on the BODY axes (m00 = x, m11 = y, m55 = yaw rate).
		// ⚠ The `// vx` / `// vy` labels beside the writes in webots-bridge are cosmetic and prove
		// nothing either way — it stores one nominal value into both slots, so they never disagree.
		//
		// ★★ AND THE INDICES CROSS OVER, because this robot's forward axis is +Y:
		//        adv  = forward = body +Y  ⇒  var_adv  = m11
		//        side = lateral = body +X  ⇒  var_side = m00
		// Verified against the producer, which builds the same pair the same way (webots-bridge:
		// `adv = velocity_local(1)` i.e. y, `side = -velocity_local(0)` i.e. -x; the sign is irrelevant
		// to a variance). Writing m00 into adv would silently hand the forward channel the lateral
		// channel's noise — which on a mecanum, where roller slip makes lateral much the worse of the
		// two, is precisely the swap that would go unnoticed while quietly mis-weighting every segment.
		//
		// A negative entry means "this producer does not know" for that channel, matching the .idsl's
		// m00 = -1 convention and ImuFrame's gyro_var/acc_var. Each channel is independent: a producer
		// may know its yaw rate noise and not its linear noise. When NOTHING is known the attribute is
		// not written at all, so "never published" stays distinguishable from "published as unknown" —
		// a zero would read downstream as INFINITE CONFIDENCE, which is the trap the .idsl warns about.
		{
			const auto stated = [](float v) { return v >= 0.f ? v : -1.f; };   // NaN also reads as unknown
			const float s2 = odom_linear_scale_ * odom_linear_scale_;   // a variance scales with the square
			const float var_adv  = pose.velCov.m11 >= 0.f ? pose.velCov.m11 * s2 : -1.f;   // forward, body +Y
			const float var_side = pose.velCov.m00 >= 0.f ? pose.velCov.m00 * s2 : -1.f;   // lateral, body +X
			const float var_rot  = stated(pose.velCov.m55);   // yaw rate, frame-independent
			if (var_adv >= 0.f or var_side >= 0.f or var_rot >= 0.f)
			{
				const std::vector<float> vel_var{ var_adv, var_side, var_rot };
				G->add_or_modify_attrib_local<robot_current_speed_variance_att>(pose_node.value(), vel_var);
			}
		}

		// ── GROUND TRUTH, SIMULATION ONLY ────────────────────────────────────────────────────────
		// pose.x/y/rz come straight off the Webots supervisor node (robotNode->getPosition() /
		// getOrientation() in the bridge), so in simulation they ARE the truth. Everything above is
		// odometry; this is the only thing on this message that no estimator produced. Published so
		// a localiser can be graded against a witness OUTSIDE itself: a wrong pose fitted well
		// scores exactly like a right one on the residual, which is how a 0.35 rad yaw error sat
		// behind an SDF of 0.009 for a whole session (2026-08-22).
		//
		// The GATE IS THE DATA, not a config key: written only while the producer says simulated.
		// On the real robot these attributes are never written at all, so a consumer reads nothing
		// rather than something plausible and stale — and there is no flag anyone can forget to
		// flip. ⚠ For validation only. Feeding this back into an estimator would make every
		// accuracy number self-fulfilling.
		if (pose.simulated)
		{
			G->add_or_modify_attrib_local<robot_gt_x_att>(pose_node.value(), pose.x);
			G->add_or_modify_attrib_local<robot_gt_y_att>(pose_node.value(), pose.y);
			G->add_or_modify_attrib_local<robot_gt_angle_att>(pose_node.value(), pose.rz);
			G->add_or_modify_attrib_local<robot_gt_timestamp_att>(pose_node.value(),
			                                                     static_cast<std::uint64_t>(pose.timestamp));
		}
		// pose_node is not read after this; move it so update_node forwards
		// the rvalue into the engine (no deep blob copy under the graph mutex).
		rc::safe_update_node(*G, std::move(pose_node.value()));
	}
	else if (!shutting_down_.load())
		qWarning() << "FullPose node not found in DSR graph";
}

// ── THE MOUNT OVERLAY ────────────────────────────────────────────────────────────────────────────
// Agent.configFile seeds the WHOLE graph on every start, so the sensor mounts in it are restored each
// time and a measured correction would be reverted. etc/mount_calib_<robot>_<world>.txt is what survives
// that: one CORRECTION per head sensor (helios, bpearl, zed, ricoh), composed over the seeded nominal
// edge at startup. Format, convention and world check live in mount_overlay.h (pure, unit-tested).
//
// ★★★ AN OVERLAY AND NOT AN EDIT OF THE JSON, deliberately. The JSON's failure mode is "the graph
//     does not seed", i.e. the fleet does not start. Recovery here is `rm` one file, and the original
//     mount stays in the JSON by construction. shadow.json stays the WEBOTS description: real-robot
//     values live in the `_real` file and are never written into it.
// ★ A CORRECTION, NEVER AN ABSOLUTE MOUNT: nominal ∘ correction, so re-applying the same file is
//   idempotent against a freshly seeded graph and a changed nominal moves the result with it.
// ★ ONE WRITER: robot_concept is the only writer of body->sensor RT edges; later calibration proposals
//   are committed through this same path.
// ⚠ Locale: written through std::locale::classic and read with std::from_chars (CLAUDE.md).
std::string SpecificWorker::mount_overlay_path() const
{
	return "etc/mount_calib_" + (robot_name.empty() ? std::string("unknown") : robot_name) + "_"
	       + (params.TRANSFORMS_WORLD.empty() ? std::string("unset") : params.TRANSFORMS_WORLD) + ".txt";
}

void SpecificWorker::apply_mount_overlay()
{
	namespace mo = rc::mount;
	if (not G->get_node("body").has_value()) { qWarning() << "[mount] overlay: no body node"; return; }
	// ★ The callables are STORED (persist reuses them at shutdown): they capture `this` only and re-fetch
	//   the body node and the RT api on every call. Never capture a stack local here.
	const mo::EdgeIO io{
		[this](const std::string& s) -> std::optional<mo::Mount>
		{
			auto bn = G->get_node("body");
			if (not bn.has_value()) return std::nullopt;
			auto cn = G->get_node(s);
			if (not cn.has_value()) return std::nullopt;                // ALWAYS check (CLAUDE.md)
			const auto e = G->get_edge(bn.value().id(), cn.value().id(), "RT");
			if (not e.has_value()) return std::nullopt;
			const auto rot = G->get_attrib_by_name<rt_rotation_euler_xyz_att>(e.value());
			const auto tr  = G->get_attrib_by_name<rt_translation_att>(e.value());
			if (not rot.has_value() or not tr.has_value()
			    or rot.value().get().size() < 3 or tr.value().get().size() < 3) return std::nullopt;
			mo::Mount m;
			for (int i = 0; i < 3; ++i) { m.t[i] = tr.value().get()[i]; m.rpy[i] = rot.value().get()[i]; }
			return m;
		},
		[this](const std::string& s, const mo::Mount& m)
		{
			auto bn = G->get_node("body");
			auto cn = G->get_node(s);
			auto rt = G->get_rt_api();
			if (not bn.has_value() or not cn.has_value() or not rt) return;
			// STATIC, NOT TIMESTAMPED: an extrinsic, not a state (see the boresight block above).
			rt->insert_or_assign_edge_RT_static(bn.value(), cn.value().id(),
				std::vector<float>{float(m.t[0]), float(m.t[1]), float(m.t[2])},
				std::vector<float>{float(m.rpy[0]), float(m.rpy[1]), float(m.rpy[2])});
			qInfo().noquote() << QString::asprintf("[mount] overlay composed over body->%s: t [%+.5f %+.5f %+.5f]"
				" euler [%+.6f %+.6f %+.6f]", s.c_str(), m.t[0], m.t[1], m.t[2], m.rpy[0], m.rpy[1], m.rpy[2]);
		}};
	mount_io_ = io;
	const std::string path = mount_overlay_path();
	std::optional<std::string> text;
	if (std::ifstream f(path); f.is_open()) text = std::string(std::istreambuf_iterator<char>(f), {});
	else
	{
		// The pre-world file held ABSOLUTE zed/ricoh mounts, a different semantic: never read as a correction.
		const std::string legacy = "etc/mount_calib_" + robot_name + ".txt";
		if (std::ifstream(legacy).is_open())
			qWarning().noquote() << "[mount] legacy" << QString::fromStdString(legacy)
			                     << "(absolute mounts, no world tag) is IGNORED; nominal mounts stand";
	}
	for (const std::string& w : mo::apply_overlay(text, robot_name, params.TRANSFORMS_WORLD, io, mount_state_))
		qWarning().noquote() << "[mount]" << QString::fromStdString(w) << "(" << QString::fromStdString(path) << ")";
}

void SpecificWorker::persist_mount_overlay()
{
	namespace mo = rc::mount;
	if (not params.PERSIST_MOUNTS_ON_STOP or not mount_io_.read) return;
	if (params.TRANSFORMS_WORLD != "webots" and params.TRANSFORMS_WORLD != "real") return;
	std::vector<std::string> warn;
	const auto out = mo::persist_overlay(robot_name, params.TRANSFORMS_WORLD, mount_io_, mount_state_,
	                                     QDateTime::currentDateTime().toString(Qt::ISODate).toStdString(), warn);
	for (const std::string& w : warn) qWarning().noquote() << "[mount]" << QString::fromStdString(w);
	if (not out) return;
	const std::string path = mount_overlay_path(), tmp = path + ".tmp";
	{   // ATOMIC: temp + rename, so a stop interrupted mid-write leaves the previous overlay intact.
		std::ofstream f(tmp, std::ios::out | std::ios::trunc);
		if (not f.is_open()) { qWarning() << "[mount] cannot write" << QString::fromStdString(tmp); return; }
		f.imbue(std::locale::classic());
		f << *out;
		f.flush();
		if (not f.good()) { qWarning() << "[mount] write of" << QString::fromStdString(tmp) << "FAILED — overlay unchanged"; return; }
	}
	if (std::rename(tmp.c_str(), path.c_str()) != 0)
	{ qWarning() << "[mount] rename of" << QString::fromStdString(tmp) << "FAILED — overlay unchanged"; return; }
	qInfo().noquote() << "[mount] overlay written:" << QString::fromStdString(path);
}
