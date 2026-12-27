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

/** SpecificWorker — language_agent. See specificworker.h. */

#include "specificworker.h"

#include "../../common/config_report/config_read.h"   // rc::cfg::Reader (SHARED)

#include <QCoreApplication>
#include <QTimer>
#include <chrono>
#include <cstdlib>   // std::_Exit — crash-free terminal shutdown
#include <iostream>
#include <print>
#include <thread>

#include <dsr/api/dsr_api.h>

// ─── Constructor / Destructor ─────────────────────────────────────────────────

SpecificWorker::SpecificWorker(const ConfigLoader& configLoader, TuplePrx tprx, bool startup_check)
    : GenericWorker(configLoader, tprx), startup_check_flag(startup_check)
{
    if (startup_check_flag)
    {
        this->startup_check();
        return;
    }

    session_cfg_ = load_session_config(configLoader);

    int period = 0;
    rc::cfg::Reader(configLoader, "language_agent").req("Period.Compute", period,
            "GRAFCET step period (ms) for every state of this agent's state machine");
    em_.peer = "episodic_agent";
    em_.tag = "EM";
    em_.domain = rc::cfg::Reader(configLoader, "language_agent").i("EM.domain", 4,
            "DDS domain of episodic_agent's memory graph; joined read-only while episodic_agent is present");
    em_.hand_to_session = [this](std::shared_ptr<DSR::DSRGraph> g) { session_->set_em_graph(std::move(g)); };
    ltom_.peer = "ltom_agent";
    ltom_.tag = "LTOM";
    ltom_.domain = rc::cfg::Reader(configLoader, "language_agent").i("LTOM.domain", 5,
            "DDS domain of ltom_agent's memory graph; joined read-only while ltom_agent is present");
    ltom_.hand_to_session = [this](std::shared_ptr<DSR::DSRGraph> g) { session_->set_ltom_graph(std::move(g)); };

    states["Waiting"] = std::make_unique<GRAFCETStep>("Waiting", period,
        std::bind(&SpecificWorker::waiting_loop, this), std::bind(&SpecificWorker::waiting_enter, this));
    states["Operating"] = std::make_unique<GRAFCETStep>("Operating", period,
        std::bind(&SpecificWorker::operating_loop, this), std::bind(&SpecificWorker::operating_enter, this));
    states["Degraded"] = std::make_unique<GRAFCETStep>("Degraded", period,
        std::bind(&SpecificWorker::degraded_loop, this), std::bind(&SpecificWorker::degraded_enter, this));

    states["Compute"]->addTransition(states["Compute"].get(), SIGNAL(entered()), states["Waiting"].get());
    states["Waiting"]->addTransition(this, SIGNAL(presenceReady()), states["Operating"].get());
    states["Operating"]->addTransition(this, SIGNAL(presenceLost()), states["Degraded"].get());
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
    std::print("language_agent: SpecificWorker destroyed.\n");
}

void SpecificWorker::request_shutdown()
{
    if (shutting_down_.exchange(true))
        return;
    save_window_settings();
    session_.reset();          // cancels the request in flight, closes the log, destroys the window
    em_.graph.reset();         // leave the memory domains (nothing of ours lives there)
    ltom_.graph.reset();
    cleanup_owned_nodes();     // chat_intention + our agent node, through the shared coordinator ([Owns])
}

void SpecificWorker::terminal_shutdown()
{
    static std::atomic<bool> terminating{false};
    if (terminating.exchange(true))
        return;
    // Crash-free terminal exit (matches the fleet): cleanup, clean DDS teardown, then _Exit instead of returning
    // into the Ice communicator teardown + static destruction, whose cross-TU order aborts.
    request_shutdown();
    if (G)
    {
        try { G->reset(); }
        catch (...) {}
    }
    std::cout.flush();
    std::cerr.flush();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));   // let the del-deltas reach peers
    std::_Exit(EXIT_SUCCESS);
}

rc::chat::SessionConfig SpecificWorker::load_session_config(const ConfigLoader& cfg) const
{
    rc::cfg::Reader r(cfg, "language_agent");
    rc::chat::SessionConfig c;
    c.llm.url = QString::fromStdString(r.s("LLM.url", "http://localhost:11434", "ollama server base URL"));
    c.llm.model = QString::fromStdString(r.s("LLM.model", "qwen3:8b", "ollama model tag (must be pulled)"));
    c.llm.num_ctx = r.i("LLM.num_ctx", 8192, "context window passed to ollama (options.num_ctx)");
    c.llm.temperature = r.d("LLM.temperature", 0.2, "sampling temperature (low: grounded, repeatable answers)");
    c.llm.first_token_timeout_ms = r.i("LLM.first_token_timeout_ms", 60000,
            "abort a request with no token/tool call after this long (cold model load is the usual cause)");
    c.llm.transfer_timeout_ms = r.i("LLM.transfer_timeout_ms", 120000, "transport gives up after this long with no bytes");
    c.llm.keep_alive = QString::fromStdString(r.s("LLM.keep_alive", "30m", "how long ollama keeps the model loaded"));
    c.llm.num_predict = r.i("LLM.num_predict", -1,
            "cap on generated tokens per request (options.num_predict); <= 0 = no cap (a runaway answer is cut, not stopped)");
    c.llm.planner_model = QString::fromStdString(r.s("LLM.planner_model", c.llm.model.toStdString(),
            "model of plan_mission's planner request (missions from the skills); default = LLM.model"));
    c.llm_backend = QString::fromStdString(r.s("LLM.backend", "ollama",
            "chat backend: \"ollama\" (local model, the keys above) or \"anthropic\" (Claude API, the anthropic_* keys below)"));
    c.claude.model = QString::fromStdString(r.s("LLM.anthropic_model", "claude-sonnet-5-5", "anthropic backend: chat model id"));
    c.claude.planner_model = QString::fromStdString(r.s("LLM.anthropic_planner_model", "",
            "anthropic backend: model of plan_mission's planner request; empty = anthropic_model"));
    c.claude.max_tokens = r.i("LLM.anthropic_max_tokens", 4096, "anthropic backend: max_tokens per request");
    c.claude.effort = QString::fromStdString(r.s("LLM.anthropic_effort", "low",
            "anthropic backend: output_config.effort (low | medium | high); empty = not sent"));
    c.claude.base_url = QString::fromStdString(r.s("LLM.anthropic_url", "https://api.anthropic.com", "anthropic backend: API base URL"));
    c.claude.first_token_timeout_ms = c.llm.first_token_timeout_ms;
    c.claude.transfer_timeout_ms = c.llm.transfer_timeout_ms;
    c.max_history = r.i("Chat.max_history", 16, "messages of history sent with each request (tool pairs kept together)");
    c.history_trim_to = r.i("Chat.history_trim_to", c.max_history / 2,
            "a history over max_history is cut down to this many messages AT ONCE, so the prompt prefix (and ollama's cache) changes only every max_history - history_trim_to messages");
    c.history_token_budget_frac = r.d("Chat.history_token_budget_frac", 0.75,
            "estimated request tokens above this share of LLM.num_ctx drop a block of history from the front (ollama would silently truncate the prompt)");
    c.digest_period_ms = r.i("Chat.digest_period_ms", 500, "period of the graph STATE digest (main thread poll)");
    c.status_period_ms = r.i("Chat.status_period_ms", 250, "period of the chat_intention state poll");
    c.log_dir = r.s("Chat.log_dir", "logs", "directory for logs/chat_<date>.jsonl");
    c.test_inbox = r.s("Chat.test_inbox", "", "TEST ONLY: lines appended to this file are delivered as if typed in the chat ('' = off)");
    c.test_transcript = r.s("Chat.test_transcript", "", "TEST ONLY: the chat transcript as plain lines, for a test to read ('' = off)");
    c.system_prompt_path = r.s("Chat.system_prompt_path", "etc/system_prompt.md",
            "robot description prepended to the system message (read once at start; missing => built-in)");
    c.skills_dir = r.s("Skills.dir", "etc/skills", "markdown skills the model reads on demand (use_skill); missing => none");
    c.limits.max_move_m = r.d("Chat.max_move_m", 3.0, "move_relative: longer distances are refused (controller cap 3 m)");
    c.default_step_m = r.d("Chat.default_step_m", 0.3, "\"advance a bit\": the step the model is told to use");
    c.robot_radius_m = r.d("Chat.robot_radius_m", 0.35, "the robot's disc on the side canvas: half the body width");
    c.objects_nearest = r.i("Chat.objects_nearest", 6, "OBJECTS section of the STATE: how many nearest objects are listed");
    c.look_wait_s = r.d("LTOM.look_wait_s", 2.0, "going to a remembered object in this room: wait after turning to it before the approach (s)");
    c.question_cost_ask = static_cast<float>(r.d("Questions.CostAsk", 0.4,
            "moved object: the cost of asking the person; with CostWrong 1 one 'yes' tips it to reporting (P 2/3 -> 0.33 < 0.4; none -> 0.5 > 0.4)"));
    c.question_cost_wrong = static_cast<float>(r.d("Questions.CostWrong", 1.0, "moved object: the cost of a wrong 'I assume you moved it'"));
    c.object_change_period_ms = r.i("Chat.object_change_period_ms", 2000,
            "object births/removals are shown in the window at most this often (flaps inside the window cancel)");
    c.look_max_side = r.i("Chat.look_max_side", 1280,
            "look(): the front (ZED) frame is shrunk so its longest side is at most this (px) before JPEG "
            "(ollama resizes to ~1 Mpx itself: ~1050 tokens at <=1280 px, ~1800 at 1920)");
    c.look_max_side_360 = r.i("Chat.look_max_side_360", 1280,
            "look(): the same for the 2:1 Ricoh panorama (1280x640 ~1070 tokens; 1920x960 ~1800 and saw no more)");
    c.look_jpeg_quality = r.i("Chat.look_jpeg_quality", 80, "look(): JPEG quality 1..100 of the attached frame");
    c.canvas_dir = r.s("Canvas.dir", "canvas", "side canvas: bootstrap.py, rcanvas.py, stock/ and library/ scripts");
    c.canvas_library_dir = r.s("Canvas.library_dir", "~/.local/share/robocomp/canvas_library",
            "side canvas: where saved drawing scripts live; outside any checkout so every worktree shares one library");
    c.canvas_timeout_ms = r.i("Canvas.timeout_ms", 10000, "side canvas: a drawing script is killed after this long");
    c.canvas_live_period_ms = r.i("Canvas.live_period_ms", 100,
            "side canvas: a live drawing redraws at most this often (a redraw still in flight skips the tick)");
    c.canvas_memory_max = r.s("Canvas.memory_max", "1G", "side canvas: MemoryMax of the script's systemd scope");
    c.fleet_dir = r.s("Fleet.dir", c.fleet_dir, "agent_control: the directory holding <agent>/bin/<agent>");
    c.fleet_agents = r.s("Fleet.agents", c.fleet_agents, "agent_control: agents the chat may start / stop (comma list)");
    c.fleet_confirm = r.s("Fleet.confirm", c.fleet_confirm, "agent_control: stopping these needs the person's yes");
    c.fleet_lock = r.s("Fleet.lock", c.fleet_lock,
            "agent_control: tour lock file (\"\" = $XDG_RUNTIME_DIR/ai_fleet_tour.lock); refused while its PID lives");
    c.fleet_log_dir = r.s("Fleet.log_dir", c.fleet_log_dir, "agent_control: agents started by the chat log here");
    c.motion_reference_speed_mps = static_cast<float>(r.d("Motion.reference_speed_mps", 0.6, "mirrors the controller's MaxAdvSpeed: the card says a stated speed above it cannot be done"));
    c.motion_reference_turn_rps = static_cast<float>(r.d("Motion.reference_turn_rps", 1.0, "mirrors the controller's MaxRotSpeed"));
    c.motion_slower_fraction = static_cast<float>(r.d("Motion.slower_fraction", 0.5, "\"go slower\" with no number: this fraction of the reference (shown on the card)"));
    c.motion_slow_near_radius_m = static_cast<float>(r.d("Motion.slow_near_radius_m", 1.0, "slow_near with no radius said: the distance over which the slow-down fades (m, shown on the card)"));
    c.sim_door_endpoint = r.s("SimDoor.endpoint", c.sim_door_endpoint,
            "sim_door: the simulator's DoorControl proxy (\"\" = no sim_door tool; it also needs robot_gt_* on the robot node)");
    c.sim_door_script = r.s("SimDoor.script", c.sim_door_script, "sim_door: the helper that talks to DoorControl");
    c.sim_door_match_max_m = r.d("SimDoor.match_max_m", c.sim_door_match_max_m,
            "sim_door: the nearest Webots door farther than this from our door is refused (m)");
    auto& cl = c.concept_cfg;
    cl.enabled = r.b("ConceptLoop.Enabled", cl.enabled,
            "concept-creation loop: raise a stable unexplained residual, ask the owner, look, ask the VLM, create + install + start a concept agent");
    cl.confirm_timeout_s = r.i("ConceptLoop.ConfirmTimeoutS", cl.confirm_timeout_s,
            "after the new agent starts: how long the graph has to show its object over the cluster and the residual dissolved (s)");
    cl.runs_dir = r.s("ConceptLoop.RunsDir", cl.runs_dir, "one folder per run (residual.json, crop.jpg, frame.jpg, vlm.json, create.log, install.json, verdict.json)");
    cl.python = r.s("ConceptLoop.Python", cl.python, "interpreter of tools/class_gen/create_concept.py and install_concept.py");
    cl.repo = r.s("ConceptLoop.Repo", cl.repo, "the active_inference checkout holding tools/class_gen (and the registry the install writes)");
    cl.retina_config = r.s("ConceptLoop.RetinaConfig", cl.retina_config, "retina's config.toml: its [Yolo] accepted_labels is the VLM's vocabulary");
    cl.driver_timeout_s = r.i("ConceptLoop.DriverTimeoutS", cl.driver_timeout_s,
            "a create / install driver not ended after this long is terminated and the stage reports failed (s)");
    cl.accept_failed_fit = r.b("ConceptLoop.AcceptFailedFit", cl.accept_failed_fit,
            "TEST ONLY: install a card whose synthetic-fit gate failed (flagged in its REVIEW.md); default false = the gate blocks");
    cl.box_only = r.b("ConceptLoop.BoxOnly", cl.box_only,
            "TEST ONLY: create_concept --box-only (one solid box over the sourced envelope, no part priors)");
    cl.confirm_window_s = r.i("ConceptLoop.ConfirmWindowS", cl.confirm_window_s,
            "seconds a yes still counts after the concept question; 0 = open until the person's next message (owner 12-19)");
    return c;
}

// ─── Initialisation ──────────────────────────────────────────────────────────

void SpecificWorker::initialize()
{
    std::print("language_agent: initialize()\n");
    GenericWorker::initialize();
    if (not G)
    {
        qWarning() << "language_agent: DSR graph not available in initialize()";
        return;
    }
    // Heavy payloads are never read here.
    G->set_ignored_attributes<cam_rgb_att, cam_depth_att, laser_X_att, laser_Y_att, laser_Z_att>();

    presence_coordinator_.configure(configLoader, G, static_cast<std::uint32_t>(agent_id));
    presence_coordinator_.attach_state_machine(&statemachine);
    presence_coordinator_.set_transition_hooks({
        .request_presence_ready = [this]() { emit presenceReady(); },
        .request_presence_lost  = [this]() { emit presenceLost(); },
    });
    presence_coordinator_.set_peer_hooks({
        .on_peer_restarted = [this](std::uint32_t id) { on_peer_restarted(id); },
        .on_optional_peer_lost  = [this](const std::string& n, std::uint32_t i) { on_optional_peer_lost(n, i); },
        .on_optional_peer_ready = [this](const std::string& n, std::uint32_t i) { on_optional_peer_ready(n, i); },
    });
    presence_coordinator_.set_lifecycle_hooks({
        .on_waiting_enter = [this]()
        {
            const auto missing = presence_coordinator_.missing_required_names();
            if (missing.empty()) qInfo("[SM] -> Waiting");
            else
            {
                QString m;
                for (const auto& label : missing) m += " " + QString::fromStdString(label);
                qInfo() << "[SM] -> Waiting (missing:" << m.trimmed() << ")";
            }
        },
        .on_operating_enter = [this]()
        {
            qInfo("[SM] -> Operating");
            // ★Second stale-sweep, once: the initialize() pass can run before a crashed run's leftovers have
            // synced from the persistent server (CLAUDE.md).
            if (not operating_sweep_done_ and session_)
            {
                operating_sweep_done_ = true;
                session_->sweep_stale();
            }
        },
        .on_operating_loop  = [this]() { compute(); },
        .on_degraded_enter  = [this]()
        {
            if (shutting_down_) return;
            // Debounce (CLAUDE.md): with required = [] this should never fire, but if [Presence] ever gains a
            // required peer, a transient flap must not tear the agent down.
            qInfo("[SM] -> Degraded: required peer lost — %d ms grace before shutdown", REQUIRED_LOSS_GRACE_MS);
            QTimer::singleShot(REQUIRED_LOSS_GRACE_MS, this, [this]()
            {
                if (shutting_down_) return;
                if (presence_coordinator_.all_required_ready())
                { qInfo("[SM] required peers recovered during grace — staying alive"); return; }
                qWarning("[SM] required peer still missing after grace — shutting down cleanly");
                terminal_shutdown();
            });
        },
    });
    presence_coordinator_.start();

    QObject::connect(QCoreApplication::instance(), &QCoreApplication::aboutToQuit,
                     this, &SpecificWorker::terminal_shutdown, Qt::UniqueConnection);

    // NO update_node/update_edge signal connects (CLAUDE.md): the session polls on the main thread.
    session_ = std::make_unique<rc::chat::ChatSession>(G, session_cfg_);
    session_->set_em_graph(em_.graph);       // nullptr until its owner is seen (sync_memory)
    session_->set_ltom_graph(ltom_.graph);
    session_->sweep_stale();   // a crashed run's chat_intention, before ours is born
    session_->start();

    // Every config key this agent reads goes through rc::cfg::Reader (check_registry_complete.sh language_agent).
    rc::cfg::exempt_generated_prefixes();
    rc::cfg::registry().declare_complete("language_agent");
    rc::cfg::Reader(configLoader, "language_agent").publish("etc/config_effective.csv");
}

void SpecificWorker::compute()
{
    // Everything runs on the session's QTimers (main thread); the GRAFCET loop only keeps the presence protocol —
    // and notices episodic_agent's node vanishing or being replaced (no presence hook fires after a stale period).
    sync_memory(em_, false);
    sync_memory(ltom_, false);
}

void SpecificWorker::emergency() { std::print("language_agent: emergency()\n"); }
void SpecificWorker::restore()   { std::print("language_agent: restore()\n"); }
int SpecificWorker::startup_check()
{
    std::print("language_agent: startup_check()\n");
    return 0;
}
