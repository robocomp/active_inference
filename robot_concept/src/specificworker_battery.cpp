// ── THE BATTERY NODE PUBLISHER ───────────────────────────────────────────────────────────────────────
// The `battery` node (type battery, child of `body`) is SEEDED from shadow.json like every sensor, so it
// lives and dies with the Shadow subtree this agent owns: no runtime insert, no stale sweep. This file
// only writes its attributes, from whatever BatterySource [Battery] source selects:
//   "sim"  : src/battery_sim.h, the Webots battery integrated from the robot's own motion and load.
//   "real" : a stub that says once that no readout exists and writes nothing.
// Attributes (cortex dsr_attr_name.h):
//   battery_load   state of charge in PERCENT, 0..100 — the unit the real robot's shadow_dsr has always
//                  written (100·percentage), kept so existing readers do not change.
//   battery_V      pack voltage, V          battery_A   current, A (+ discharging, − charging)
//   battery_P      drain power, W (what the robot draws; not net of the charger)
//   battery_TTG    time to empty at the drain averaged over [Battery] ttg_average_s, s (−1 = no drain)
//   battery_charging / battery_source  — NEW, present only once cortex carries them
//                  (RC_HAVE_BATTERY_ATTRS, detected by src/CMakeLists.txt).
// battery_CE is NOT written: its meaning is undocumented in cortex and no producer or consumer uses it.
// ★ Nothing of SimTruth is published: those coefficients are what a later drain learner must recover.

#include "specificworker.h"
#include "graph_safe.h"
#include "../../common/config_report/config_read.h"

#include <fstream>
#include <sstream>
#include <thread>

void SpecificWorker::init_battery()
{
	rc::cfg::Reader cfgr(configLoader, "robot_concept");
	std::string source = "sim";
	cfgr.opt("Battery.source", source, "battery readout: sim (Webots simulator in this agent) | real (stub, publishes nothing) | off");
	cfgr.opt("Battery.publish_period_ms", battery_publish_period_ms_, "period of the battery node attribute writes (ms)");
	double ttg_tau_s = 300.0;
	cfgr.opt("Battery.ttg_average_s", ttg_tau_s, "time constant (s) of the drain average that battery_TTG divides by; battery_P stays instantaneous");

	// SIMULATOR TRUTH. Read here and handed to the simulator only; never published (see battery_sim.h).
	rc::battery::SimTruth t;
	cfgr.opt("Battery.sim_capacity_wh", t.capacity_wh, "SIM TRUTH: usable pack energy (Wh)");
	cfgr.opt("Battery.sim_initial_soc", t.initial_soc, "SIM TRUTH: state of charge at agent start, 0..1");
	cfgr.opt("Battery.sim_p_idle_w", t.p_idle_w, "SIM TRUTH: idle power, robot still (W)");
	cfgr.opt("Battery.sim_k_v_w_per_mps", t.k_v_w_per_mps, "SIM TRUTH: extra W per m/s of advance speed");
	cfgr.opt("Battery.sim_k_w_w_per_radps", t.k_w_w_per_radps, "SIM TRUTH: extra W per rad/s of turn rate");
	cfgr.opt("Battery.sim_p_core_w", t.p_core_w, "SIM TRUTH: W per busy CPU core (/proc/stat)");
	cfgr.opt("Battery.sim_charge_power_w", t.charge_power_w, "SIM TRUTH: charger power while docked (W)");
	cfgr.opt("Battery.sim_v_empty", t.v_empty, "SIM TRUTH: open-circuit voltage at soc 0 (V)");
	cfgr.opt("Battery.sim_v_full", t.v_full, "SIM TRUTH: open-circuit voltage at soc 1 (V)");
	rc::battery::Pad pad;
	cfgr.opt("Battery.sim_pad_x", pad.x, "charger contact pad centre x, WEBOTS WORLD frame (m)");
	cfgr.opt("Battery.sim_pad_y", pad.y, "charger contact pad centre y, WEBOTS WORLD frame (m)");
	cfgr.opt("Battery.sim_pad_yaw", pad.yaw, "charger contact pad yaw, WEBOTS WORLD frame (rad)");
	cfgr.opt("Battery.sim_pad_size_x", pad.size_x, "charger contact pad physical length along its x (m)");
	cfgr.opt("Battery.sim_pad_size_y", pad.size_y, "charger contact pad physical length along its y (m)");

	if (source == "sim")
		battery_ = std::make_unique<rc::battery::SimBatterySource>(t, pad, ttg_tau_s);
	else if (source == "real")
		battery_ = std::make_unique<rc::battery::RealBatterySource>();
	else if (source != "off")
		qWarning() << "[Battery] unknown source" << QString::fromStdString(source) << "— battery OFF (sim | real | off)";

	if (battery_)
		qInfo() << "[Battery] source =" << QString::fromStdString(source)
		        << (source == "sim" ? QString(" capacity %1 Wh, start soc %2, pad (%3, %4) world")
		                                  .arg(t.capacity_wh).arg(t.initial_soc).arg(pad.x).arg(pad.y)
		                            : QString());
}

void SpecificWorker::publish_battery()
{
	if (not battery_)
		return;
	const auto now = std::chrono::steady_clock::now();
	if (now - battery_last_publish_ < std::chrono::milliseconds(battery_publish_period_ms_))
		return;
	battery_last_publish_ = now;

	// The machine's load, as busy cores over the last publish period.
	{
		std::ifstream f("/proc/stat");
		std::stringstream ss;
		ss << f.rdbuf();
		if (const auto cur = rc::battery::parse_proc_stat(ss.str()); cur.has_value())
		{
			if (battery_cpu_prev_.has_value())
				battery_->observe_load(rc::battery::busy_cores(*battery_cpu_prev_, *cur,
				                                               std::max(1u, std::thread::hardware_concurrency())));
			battery_cpu_prev_ = cur;
		}
	}

	const auto r = battery_->read();
	if (not r.has_value())
		return;
	auto node = G->get_node("battery");
	if (not node.has_value())
	{
		static bool warned = false;
		if (not std::exchange(warned, true))
			qWarning() << "[Battery] no `battery` node in the graph (is it in the robot's JSON?) — nothing published";
		return;
	}
	G->add_or_modify_attrib_local<battery_load_att>(node.value(), 100.f * r->soc);
	G->add_or_modify_attrib_local<battery_V_att>(node.value(), r->voltage_v);
	G->add_or_modify_attrib_local<battery_A_att>(node.value(), r->current_a);
	G->add_or_modify_attrib_local<battery_P_att>(node.value(), r->drain_w);
	G->add_or_modify_attrib_local<battery_TTG_att>(node.value(), r->ttg_s);
#ifdef RC_HAVE_BATTERY_ATTRS
	G->add_or_modify_attrib_local<battery_charging_att>(node.value(), r->charging);
	G->add_or_modify_attrib_local<battery_source_att>(node.value(), std::string(battery_->name()));
#endif
	rc::safe_update_node(*G, std::move(node.value()));

	// A low-rate trace line (every 10 s), so a run can be checked from the log alone.
	static auto last_log = std::chrono::steady_clock::time_point{};
	if (now - last_log >= std::chrono::seconds(10))
	{
		last_log = now;
		qInfo().noquote() << QString("[Battery] soc %1 %  drain %2 W  V %3  A %4  ttg %5 h%6")
		                         .arg(100.0 * r->soc, 0, 'f', 3).arg(r->drain_w, 0, 'f', 1)
		                         .arg(r->voltage_v, 0, 'f', 2).arg(r->current_a, 0, 'f', 2)
		                         .arg(r->ttg_s / 3600.0, 0, 'f', 2).arg(r->charging ? "  CHARGING" : "");
	}
}
