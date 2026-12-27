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

/**
	\brief
	@author authorname
*/

#ifndef SPECIFICWORKER_H
#define SPECIFICWORKER_H

// If you want to reduce the period automatically due to lack of use, you must uncomment the following line
//#define HIBERNATION_ENABLED

#include "mission_room_hold.h"
#include "mission_approach_hold.h"
#include "mission_door_relation.h"
#include "stall_giveup.h"
#include <set>
#include <genericworker.h>
#include <Eigen/Dense>
#include <atomic>
#include <string_view>
#include <condition_variable>
#include <expected>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "controller_display.h"
#include "controller_camera_masks.h"
#include "controller_motion_commander.h"
#include "controller_obstacle_tracker.h"
#include "controller_runtime_types.h"
#include "controller_session.h"
#include "controller_world_model.h"
#include "chat_inbox.h"
#include "mission_node.h"
#include "chained_action.h"
#include "controller_relative_motion.h"
#include "controller_base_probe.h"
#include "../../common/mission/mission_interpreter.h"
#include "../../common/episodic/em_journal.h"
#include "journal_node.h"
#include "tour_journal.h"
#include "../../common/affordance_manager/affordance_manager.h"
#include "../../common/agent_presence_coordinator/agent_presence_coordinator.h"
#include "trajectory_controller.h"
#include "exploration_drive.h"

#include <chrono>
#include <cstdint>
#include <memory>

class FPSCounter;
namespace rc::media { class LidarPlaneReader; }  // shared zero-copy media-plane LiDAR consumer (keeps fastdds out of MOC)

/**
 * \brief Class SpecificWorker implements the core functionality of the component.
 */
class SpecificWorker : public GenericWorker
{
Q_OBJECT
public:
    /**
     * \brief Constructor for SpecificWorker.
     * \param configLoader Configuration loader for the component.
     * \param tprx Tuple of proxies required for the component.
     * \param startup_check Indicates whether to perform startup checks.
     */
	SpecificWorker(const ConfigLoader& configLoader, TuplePrx tprx, bool startup_check);

	/**
     * \brief Destructor for SpecificWorker.
     */
	~SpecificWorker();
	bool is_shutting_down() const noexcept { return shutting_down_.load(); }


public slots:

	/**
	 * \brief Initializes the worker one time.
	 */
	void initialize();

	/**
	 * \brief Main compute loop of the worker.
	 */
	void compute();

	/**
	 * \brief Handles the emergency state loop.
	 */
	void emergency();

	/**
	 * \brief Restores the component from an emergency state.
	 */
	void restore();

    /**
     * \brief Performs startup checks for the component.
     * \return An integer representing the result of the checks.
     */
	int startup_check();

	void modify_node_slot(std::uint64_t, const std::string &type);
	void modify_node_attrs_slot(std::uint64_t id, const std::vector<std::string>& att_names){};
	void modify_edge_slot(std::uint64_t from, std::uint64_t to,  const std::string &type);
	void modify_edge_attrs_slot(std::uint64_t from, std::uint64_t to, const std::string &type, const std::vector<std::string>& att_names){};
	void del_edge_slot(std::uint64_t from, std::uint64_t to, const std::string &edge_tag){};
	void del_node_slot(std::uint64_t from){};     
private:
	using Polygon = ControllerPolygon;
	using Polygons = ControllerPolygons;
	using PathPlan = ControllerPathPlan;
	using Params = ControllerParams;
	using TargetInfo = ControllerTargetInfo;
	using RobotPose = ControllerRobotPose;
	using PlanningStep = ControllerPlanningStep;

	Params params;

	/**
     * \brief Flag indicating whether startup checks are enabled.
     */
	bool startup_check_flag;
	std::unique_ptr<DSR::InnerEigenAPI> inner_eigen_api_;
	ControllerWorldModel world_model_;
	/// What run_mission_command decided. `kind` = "cross" | "stop" | "uncross" | "move" | "" (not understood / refused).
	struct MissionResult
	{
		bool accepted = false;
		std::string kind;
		std::string door;     ///< cross: the door the passage was started through
		std::string reason;   ///< refused: why, in words a person can act on
		std::uint64_t motion_id = 0;   ///< move: RelativeMotion::View::id of the run started
		std::string object;            ///< approach: the object
		std::uint64_t approach_id = 0; ///< approach: ApproachOrder::View::id of the order started
	};
	MissionResult run_mission_command(const std::string &text, const char *source);
	/// run_mission_command's grammar itself; run_mission_command adds the episodic journal's record of what it did.
	MissionResult dispatch_mission_command(const std::string &text, const char *source);
	/// The Stop button's abort (mission, click target, route/plan/trace; base output disarmed). Control thread only.
	void abort_all(const char *source);
	/// The door-passage start shared by `cross door_N` and a mission's cross / open (the door must exist).
	MissionResult start_door_passage(const std::string &door, rc::DoorPassage::Step stop_after, const char *source, bool then_affordances = false);
	MissionResult start_door_close(const std::string &door, const char *source, std::optional<rc::chain::NextGoal> next = std::nullopt);   ///< a mission's `close <door>`: the Close step alone
	/// `approach <object> [from <side>]` and a mission's approach: the object must offer its approach and list the side.
	MissionResult start_approach(const std::string &object, const std::string &side, const char *source, rc::ApproachOrder::After after,
	                             const std::string &kind = "approach");   // which of its affordances: approach, track
	/// The relative-motion start shared by `move` / `turn` and a mission's move (text in RelativeMotion's grammar).
	MissionResult start_relative_motion(const std::string &text, const char *source);

	// ── GROUNDED MISSIONS (common/mission/, language_agent/docs/mission_language_2026-10-13.md) ──
	// The interpreter owns the control flow (seq, repeat, on_fail, until, budgets, anchors); this Host maps each leaf
	// to what the controller already does. Everything runs on the control thread (specificworker_mission.cpp).
	class MissionHost final : public rc::mission::Host
	{
	public:
		explicit MissionHost(SpecificWorker &w) : w_(w) {}
		std::optional<std::string> start(const rc::mission::Step &leaf) override;
		std::optional<std::string> start_now(const rc::mission::Step &leaf);   ///< the start itself (after the room-hold)
		rc::mission::LeafStatus poll(const rc::mission::Step &leaf) override;
		void explore_while_waiting(const std::string &room);   ///< a relation with no door yet keeps exploring its room
		void cancel(const rc::mission::Step &leaf) override;
		void say(const std::string &text) override;
		void halt() override;
		std::optional<rc::mission::Pose> pose() override;
		std::optional<std::string> current_room() override;
		void on_bind(const std::string &name, const std::string &room) override;
		std::optional<double> eval(const rc::mission::Pred &p) override;
		/// seen(what): the object nodes of that class (object_subtype) or with that name present now (triggers 2026-11-14).
		std::vector<std::string> matches(const rc::mission::Pred &p) override;
		/// A door passage (cross/open/close) may be interrupted only before it is past its approach (room review I1).
		bool interruptible(const rc::mission::Step &leaf, bool restart) override;
		/// The mission's steps, for the look-ahead of ONE step (chained_action.h): set by start_mission before the first tick.
		void set_plan(std::vector<rc::mission::Step> steps) { plan_ = std::move(steps); }
		/// The step AFTER `leaf` that has a standpoint (a `close` runs on the way and is skipped), as a goal in the current room's
		/// frame; nullopt = unknown / unresolvable -> every step behaves as before.
		std::optional<rc::chain::NextGoal> next_goal_of(const rc::mission::Step &leaf);
	private:
		std::vector<rc::mission::Step> plan_;   ///< the running mission's step tree (look-ahead)
		bool chain_target_ = false;        ///< close: a click target to the next goal is standing (cleared when the step ends)
		SpecificWorker &w_;
		rc::RoomHold hold_;                ///< a room-scoped step waiting for current_room to resolve (mission_room_hold.h)
		rc::RelationHold relation_hold_;   ///< a cross <room>/new waiting for its door to resolve (mission_door_relation.h)
		rc::ApproachHold approach_hold_;   ///< a handed-back approach waiting for door_concept's re-offer (mission_approach_hold.h)
		std::string door_;                 ///< cross / open: the door the passage runs through
		std::uint64_t target_epoch_ = 0;   ///< go_to: ControllerSession::manual_target_status().epoch it set
		std::uint64_t motion_id_ = 0;      ///< move: RelativeMotion::View::id it started
		std::uint64_t approach_id_ = 0;   // approach: the ApproachOrder this leaf started
		std::string room_;                 ///< explore: the room it explores (its name when the step started; may be renamed since)
		std::uint64_t room_id_ = 0;        ///< explore: that room's NODE ID — the identity; leaving it (an id change) ends the step
		std::uint64_t survey_room_id_ = 0; ///< cross: the provisional room entered and being surveyed until promoted
		/// The episodic journal's StepStart text for what start() resolved (R3): {"target","grounding"}.
		void ground(const rc::mission::Step &leaf, const std::string &target, const QJsonObject &grounding);
	};
	MissionHost mission_host_{*this};
	rc::mission::Interpreter interpreter_{mission_host_};
	std::string mission_source_;           ///< who started the running mission: "chat" | "remote"
	std::string mission_ir_json_;          ///< the running (or last) mission's IR, as published on controller_mission
	rc::MissionNode mission_node_;         ///< controller_mission: the mission, its steps' states, its step history
	std::uint64_t mission_poll_ms_ = 0;
	/// Validate and start a mission (it supersedes a running one). The refusal, or nullopt when it runs.
	std::optional<rc::mission::Error> start_mission(rc::mission::Mission m, const char *source);
	/// Cancel the running mission (no-op otherwise), reporting `outcome`. hold = the base is then held, still armed;
	/// false when the caller is about to give the base to something else (a new command, Stop's own disarm).
	void cancel_mission(const std::string &outcome, bool hold = true);
	/// One step of the running mission (10 Hz) + its log lines; holds the base when it ends. Control thread.
	void service_mission();
	// ── EXPLORATION TOUR (exploration_drive.h; spec docs/superpowers/specs/2026-11-05-exploration-tour-design.md) ──
	/// `explore_tour on|off` (remote_cmd.txt). On: AffordancesOnly + the drive; its CSV is etc/exploration_drive.csv.
	void set_explore_tour(bool on);
	/// One step of the exploration drive (control thread): build its inputs, act through start_door_passage.
	void service_explore_tour();
	std::vector<rc::explore::DoorCand> explore_doors(const std::string &topo_json);   ///< the drive's door inputs, this cycle
	rc::explore::DoorEvidence explore_evidence(const std::string &door);               ///< a door's discrete belief (exploration_drive.h)
	std::string explore_after_failure_;        ///< a door whose passage just failed: the next decision is logged as what the robot does next
	std::string explore_stuck_room_;           ///< the room a Stuck was last logged in (logged once; the drive stays on)
	/// The door a crossing through `crossed` enters by: any door whose `exit` edge points at `crossed` (door_concept's entry
	/// mirror, exit_fact link 3), else the other face of a live passage_* that `match`es it. "" when neither resolves — never
	/// a guess (final review I2: the nearest door could be the wrong one, marked crossed and never explored).
	std::string entry_mirror_of(const std::string &crossed);
	std::optional<rc::explore::Drive> explore_drive_;
	std::ofstream explore_csv_;
	std::string explore_in_flight_;            ///< the door whose passage the drive started ("" = none)
	struct ExploreLastCross { std::string door, entry, from_room, into_room; std::uint64_t into_id = 0; };
	std::optional<ExploreLastCross> explore_last_cross_;   ///< the last crossing, until the robot leaves it (a withdrawn crossing renames the room: service_explore_tour)
	std::string explore_mirror_;               ///< the in-flight door's entry mirror, captured while the old face still lives
	std::string explore_from_room_;            ///< the room the in-flight passage started in (a room change = it crossed)
	bool explore_in_flight_return_ = false;    ///< the in-flight passage is a Return (a door found later may supersede it)
	std::string explore_pending_crossed_;      ///< a crossed door whose entry face is not resolved yet ("" = none)
	std::string explore_pending_room_;         ///< …and the room it entered
	double explore_pending_since_s_ = 0.0;     ///< when it was entered (the hold is bounded by ExploreTour.MaxRoomS)
	std::uint64_t explore_poll_ms_ = 0;
	/// Nothing drives and the base stays still, armed: Target mode with no target (a finished `move` does the same).
	void hold_base();
	/// The live door a door reference names now: a node by name, or the face of a passage in the current room.
	bool robot_in_named_room(const std::string &name);   ///< by node id: a room renamed in place is still itself
	std::expected<std::string, std::string> resolve_door(const rc::mission::Ref &r);
	std::vector<rc::DoorFacts> door_facts();   ///< the live doors of the current room, with their relations (mission_door_relation.h)
	std::set<std::string> door_looked_;        ///< doors a door_concept look has ever targeted
	// ── language_agent's command channel (chat_inbox.h): polled on the control thread, never signalled ──
	rc::ChatInbox chat_inbox_;
	rc::ChatInbox::Tracked chat_tracked_;
	std::uint64_t chat_poll_ms_ = 0;
	void service_chat_inbox();
	// ── THE EPISODIC JOURNAL (common/episodic/em_journal.h, docs/superpowers/specs/2026-10-17-episodic-memory-design.md
	// §6): every operator command as a mission, each step attempt, each affordance claim and the drive mode, published
	// as `em_journal` on our own `em_journal` node (journal_node.h — NOT the agent node, which the AgentInfo heartbeat
	// rewrites) so episodic_agent can rebuild what was asked and what happened. Missions are "m<interpreter serial>";
	// single commands (cross/move/turn/uncross/stop) are one-step missions "c<n>"; panel tours "p<n>" (tour_journal.h).
	// ★ Control thread only: every writer (run_mission_command — the remote timer enqueues it —, start_mission, the
	//   interpreter, the claim observer, service_journal) runs there. journal_mx_ is a cheap guard, not a licence.
	rc::em::Journal journal_{current_time_ms()};   ///< epoch = this process's start, so a restart is visible
	std::mutex journal_mx_;
	std::string journal_mission_;                  ///< the interpreter mission open in the journal ("m3"); "" = none
	struct JournalCommand
	{
		std::string id;
		rc::ChatInbox::Tracked tracked;
		std::string failure;   ///< cross: the passage's last failed step ("cross_unreachable"), seen while it ran
	};
	std::optional<JournalCommand> journal_command_;   ///< the single command open in the journal
	std::uint64_t journal_commands_ = 0;              ///< "c<n>" counter
	std::optional<rc::DriveMode> journal_drive_mode_;
	std::map<std::string, std::string, std::less<>> journal_grounding_;   ///< step id → StepStart text (MissionHost)
	rc::JournalNode journal_node_;   ///< em_journal: the node the wire is published on (written only on change)
	rc::TourJournal journal_tours_;  ///< panel tours → MissionStart / MissionEnd, source "panel"
	void journal_push(rc::em::JournalEntry e);                  ///< journal_mx_ held
	void journal_steps();                                       ///< journal_mx_ held: interpreter transitions, MissionEnd
	void journal_check_command(bool superseded);                ///< journal_mx_ held: close the command if it ended
	void journal_command(const MissionResult &r, const std::string &text, const char *source);
	void journal_mission_started(const char *source, const std::string &ir);
	void journal_claim(const rc::AffordanceManager::ClaimEvent &e);
	/// Once per control-loop pass: step transitions, the command's end, the drive mode, then `em_journal` if dirty.
	void service_journal();
	// ── "move <m>" / "turn <deg>": short robot-relative motions (controller_relative_motion.h). Owns the base while
	// active (compute() steps it BEFORE the planner); cancelled by Stop, a click, Run and a door passage. ──
	rc::RelativeMotion relative_motion_;
	/// One control cycle of the relative motion; false when none is active (compute() then plans as usual).
	bool step_relative_motion(std::uint64_t now_ms);
	/// Cancel a running relative motion (no-op otherwise), logging who superseded it.
	void cancel_relative_motion(const char *why);
	// ── LA1 fix round 1: THE ENTRY LOOK (room_look.h EntryLook; ControllerSession::room_entry_next). Owed at a crossing (the mission's
	// cross leaf when its passage is Done, the exploration drive's crossing); a short sequence of in-place turns through
	// relative_motion_, started WITHOUT the side effects of a move order (no passage/mission stop, no drive-mode change). ──
	enum class EntryLookState { Idle, Owed, Running, Done };
	struct EntryLook { std::uint64_t room_id = 0; EntryLookState state = EntryLookState::Idle; std::uint64_t motion_id = 0; double order = 0.0; };
	EntryLook entry_look_;
	/// A crossing into the current room completed: a look is owed for this entry (idempotent within the entry).
	void owe_entry_look(const char *who);
	/// Step the entry look; true while it owns the base (the caller waits: the mission's cross leaf, the exploration drive).
	bool step_entry_look(const char *who);
	/// End the entry look now (its turn cancelled if running); it is not restarted for this entry.
	void cancel_entry_look(const char *why);
	/// Start one look turn (rad, + = left) with the move order's safety and arming checks; the refusal reason, or nullopt.
	std::optional<std::string> start_look_turn(double rad);
	// ── `probe <v> <w> <s>` (controller_base_probe.h, Task 7): the open-loop measuring command of
	// tools/measure_deadband.py. Owns the base while active, like a relative motion; one base_probe.csv row per probe. ──
	rc::BaseProbe base_probe_;
	struct ProbeStart { Eigen::Vector2f pos = Eigen::Vector2f::Zero(); float theta = 0.f; };
	ProbeStart probe_start_;
	void start_base_probe(const std::string &text);
	bool step_base_probe(std::uint64_t now_ms);
	ControllerObstacleTracker obstacle_tracker_;
	ControllerMotionCommander motion_commander_;
	ControllerDisplay display_;
	ControllerSession session_;
	rc::AffordanceManager affordance_manager_;
	// The camera picture + YOLO masks shown in the affordance panel. Owns its own rgb subscriber and a
	// MaskIngestor; pumped from the control loop and pushed into the display as a finished image.
	// See controller_camera_masks.h for why the controller reads masks at all.
	std::unique_ptr<rc::ControllerCameraMasks> camera_masks_;
	std::string last_selected_affordance_;   // most recent distinct selection (for the "prev" label)
	std::string prev_selected_affordance_;   // the one selected before it
	// Driving is ON by default. The old Start/Stop toggle duplicated the mission bar's Stop and could
	// disagree with it, so there is now ONE halt control: Stop halts whatever is driving (mission, click or
	// affordance) and the next Run / target click / drive-mode change resumes.
	bool driving_enabled_ = false;
	// PAUSE is a SEPARATE axis from Run/Stop, not a third value of one.
	//   driving_enabled_  = the user pressed Run and has not aborted   (owns the route + mission)
	//   paused_           = the user pressed Pause                     (owns nothing; purely a hold)
	// The robot drives iff driving_enabled_ and not paused_. Keeping them separate is what lets Pause
	// resume exactly where it stopped while Stop cannot: Stop clears the first flag AND the route.
	bool paused_ = false;
	bool stop_sent_when_halted_ = false;
	bool compute_debug_logged_ = false;
	bool owned_nodes_cleaned_ = false;
	rc::TrajectoryController path_controller_;

	void load_params();
	void log_first_compute_once();
	std::uint64_t current_time_ms() const;
	bool sync_world_state(std::uint64_t timestamp_ms);
	std::optional<PlanningStep> build_planning_step(std::uint64_t timestamp_ms);
	bool ensure_current_plan(const PlanningStep &step);
	void update_custom_widget(const std::optional<RobotPose> &robot_pose);
	// Push the mission library into the dropdown. Called after load and after a recording is saved.
	void refresh_mission_list();
	// Push the mission/drive state to the panel. Called from the control loop EVERY iteration, not from
	// compute(): compute() returns early on any cycle without a target — which is precisely the state Stop
	// creates — so a push at its tail cannot report the thing the user just did.
	void push_mission_view();
	// Where recorded missions live. Alongside the agent's other config, so a tour is versioned with the
	// settings it was recorded under.
	std::string missions_path_ = "etc/missions.toml";
	static void log_compute_perf(FPSCounter &counter, ControllerDisplay *display);
	// Worst compute() period inside the current 1 s reporting window. The MEAN hides the problem — it sits at
	// ~105 ms against a 100 ms target and looks healthy while the tail runs past a second.
	static float worst_compute_period_ms_;
	void set_manual_target(const QPointF &point);
	void clear_manual_target();
	void execute_plan(const RobotPose &robot_pose);
	void stop_robot();

        // State machine
        void waiting_enter();
        void waiting_loop();
        void operating_enter();
        void operating_loop();
        void degraded_enter();
        void degraded_loop();

        void cleanup_owned_nodes();
		void request_shutdown();
        void on_optional_peer_lost(const std::string &name, std::uint32_t id);
        void on_optional_peer_ready(const std::string &name, std::uint32_t id);

		AgentPresenceCoordinator presence_coordinator_;

		// ─── Control thread: runs compute() off the GUI / presence-SM thread ───
		// The planning + tracking pipeline in compute() can take hundreds of ms to seconds.
		// Running it here keeps the presence heartbeat loop and the Qt event loop
		// responsive. The GUI thread only renders (display_.present()) and feeds
		// user commands through command_queue_.
		std::thread control_thread_;
		std::atomic<bool> control_running_{false};
		std::atomic<bool> control_operating_{false};
		// LATCHED "we are in Operating", as opposed to control_operating_ which is an edge consumed by
		// the legacy timer path. Data-driven mode needs the STATE, not each tick.
		std::atomic<bool> operating_latched_{false};
		std::mutex control_mutex_;
		std::condition_variable control_cv_;
		std::mutex command_mutex_;
		std::vector<std::function<void()>> command_queue_;
		std::atomic<bool> command_pending_{false};
		QTimer *render_timer_ = nullptr;
		std::function<void(int, bool)> remote_run_;   ///< the Run button's callback, for remote_cmd.txt
		std::function<void()>           remote_stop_;  ///< the Stop button's callback, for remote_cmd.txt
		std::atomic<bool> shutting_down_{false};

		void control_loop();
		void stop_control_thread();
		void enqueue_command(std::function<void()> command);

		// ★ WHY poll_lidar_media() returned nothing. It has FOUR distinct exits and they used to
		// collapse into one bool, so `fresh_lidar=false` could mean "no subscriber", "the graph has
		// not named the robot yet", "no sweep arrived" or "the tracker rejected this stamp" — which
		// need completely different fixes. Rejected is the NORMAL one: a 20 Hz loop against a ~9.4 Hz
		// LiDAR sees no new sweep on about half its cycles, so a bare false is not a fault at all.
		// Conflating that with a dead subscriber cost a long diagnosis on 2026-08-18.
		enum class LidarPoll { Fresh, NoReader, NoRobotName, NoSweep, Rejected };
		[[nodiscard]] static std::string_view to_string(LidarPoll r)
		{
			switch (r)
			{
				case LidarPoll::Fresh:       return "fresh";
				case LidarPoll::NoReader:    return "NO SUBSCRIBER (lidar_reader_ is null)";
				case LidarPoll::NoRobotName: return "graph has not named the robot yet";
				case LidarPoll::NoSweep:     return "no sweep from the media plane";
				case LidarPoll::Rejected:    return "sweep rejected by the tracker (stamp not advanced)";
			}
			return "?";
		}
		LidarPoll last_lidar_poll_ = LidarPoll::NoReader;

		// ─── LiDAR stream watchdog ────────────────────────────────────────────
		// If the LiDAR media stream stops producing while operating,
		// hold the robot in a local emergency state until it recovers — never plan on
		// stale perception. Transitions are logged so the user sees what happened.
		std::chrono::steady_clock::time_point last_lidar_rx_{};
		bool lidar_ever_received_ = false;
		std::uint64_t last_hold_log_ms_ = 0;   // throttle for the [hold] line
		// ── THE HOLD RECORD, ON DISK ─────────────────────────────────────────────────────────
		// ★A DIAGNOSTIC ONLY ON STDOUT NEEDS SOMEONE WATCHING THE TERMINAL AT THE MOMENT IT
		// HAPPENS, and holds are exactly the events nobody is watching for. This writes one row
		// per hold EPISODE — begin, a heartbeat while it lasts, and end with its duration — so
		// the question "what was it holding on, where, and for how long" is answerable
		// afterwards from the file instead of from memory. Flushed per row: a record that only
		// reaches disk when the process exits is no record of a fault that is still running.
		std::ofstream hold_csv_;
		bool          hold_csv_open_ = false;
		bool          holding_ = false;
		std::uint64_t hold_started_ms_ = 0;
		std::uint64_t hold_hb_ms_ = 0;
		std::string   hold_started_reason_;
		void log_hold(const char *event, const std::string &why, const RobotPose *pose);
		bool lidar_stalled_ = false;
		std::chrono::steady_clock::time_point lidar_stall_since_{};
		// ── WHY IS THE ROBOT NOT MOVING (motion_verdict.h) ── observability only: nothing that drives reads it.
		// One verdict per control pass, selected after compute() from the session's evidence plus what only the worker
		// knows (presence, the LiDAR watchdog, Run/Pause, the output arm). Shown in the toolbar, logged `[why]` on
		// change (+ every 10 s while stopped), appended to why_log.jsonl beside base_commands.jsonl (same steady clock).
		rc::why::Tracker why_tracker_;
		// CD2 (stall_giveup.h): how long the running mission step has had no eligible action, fed by the verdict above;
		// MissionHost::poll fails the step "deadlock: …" once the measured recovery hazard says waiting is worth less.
		rc::stall::StallClock stall_clock_;
		std::ofstream    why_log_;
		bool             why_log_open_ = false;
		std::mutex       presence_why_mx_;
		std::string      presence_why_ = "presence: not Operating yet";   // under presence_why_mx_ (set on the GUI thread)
		void finish_why_cycle(std::uint64_t steady_ms);
		// ── BOUNDED RECOVERY OF THE MEDIA READER ─────────────────────────────────────────────
		// ★A LIVE-BUT-SILENT SUBSCRIBER IS NEVER REPLACED. LidarPlaneReader::ensure_subscribers
		// only builds a plane when `not p.sub`, so once a subscriber exists it stays for the life
		// of the process however long it has been delivering nothing. That is right for discovery
		// and wrong for recovery, and it is why a stall never ended on its own.
		// ★WHY REBUILDING CAN HELP, and it is a mechanism rather than a hope: the media readers are
		// RELIABLE, so a consumer that stops draining backs up the SHM pool until the PRODUCER's
		// loan_sample() fails and it silently stops publishing to everyone. Destroying the reader
		// releases its loans — the destructor drops every subscriber — which drains the pool and
		// lets the producer publish again.
		// ⚠IT CANNOT FIX A PRODUCER THAT DIED. This addresses the consumer-side half only, which is
		// why it is BOUNDED: three attempts, then stop and stay in emergency rather than reconnect
		// for ever and mask a fault that needs a person.
		static constexpr int kMaxLidarRecoveries = 3;
		int lidar_recoveries_ = 0;
		std::chrono::steady_clock::time_point last_lidar_recovery_{};
		void recover_lidar_media();
		std::int64_t last_stall_log_ms_ = 0;

		// Grace period before a Degraded (required-peer-lost) state actually tears down.
		// A transient flap during startup handshake / DSR churn must NOT delete our own
		// node and exit — debounce and only shut down if a peer is STILL missing.
		static constexpr int kRequiredLossGraceMs = 3000;

		// ─── Zero-copy media-plane LiDAR source ───────────────────────────────
		// Shared multi-plane reader (the same one every agent uses). It prefers the two
		// per-device planes — "helios" (high) + "bpearl" (low), published in the DEVICE
		// frame — transforms each to the robot frame via the DSR RT tree and MERGES them
		// into one scan; robot_concept publishes onto those same nodes while it is
		// bridging. Subscribers come up lazily inside poll() (throttled), so this is safe
		// from the Operating control thread. The merged robot-frame scan is fed once per
		// cycle to the obstacle tracker (which then applies the dynamic room<-robot pose).
		std::unique_ptr<rc::media::LidarPlaneReader> lidar_reader_;
		void init_lidar_media();
		LidarPoll poll_lidar_media();

signals:
        void presenceReady();
        void presenceLost();
};

#endif
