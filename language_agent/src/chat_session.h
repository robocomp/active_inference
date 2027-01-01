#pragma once
/*
 * chat_session.h — one conversation between a person and the robot, grounded in the graph.
 *
 * THE FLOW OF ONE USER MESSAGE (on_user_text):
 *   1. `stop` fast path (^(stop|para|detente|alto)\b) → the `stop` command is written at once, no model involved.
 *      1d. pause / continue / cancel the mission → the controller's own word, no model, but only where the words mean
 *          the mission (mission_plan.h mission_control_action); otherwise ("sigue recto") on to the normal path.
 *      1a/1c. a plain yes to agent_control's question / to a mission card → carried out here; any other message
 *      drops the card.
 *   2. text already in the controller grammar (cross door / cross door_N / uncross / move / turn) → CommandGate → sent.
 *   3. otherwise → the model, with ONE system message rebuilt this turn (robot description
 *      from etc/system_prompt.md + interface rules + the STATE digest) and the last
 *      ~16 history messages (a tool call and its results are never split by the trim).
 *
 * MISSIONS (plan_mission, 2026-10-24): the model passes the request; AFTER its turn's on_done a second request to the
 * same OllamaClient (the planner: the three mission skills as the system prompt, the request, the STATE; no tools,
 * temperature 0) writes the mission text. It is checked (mission_plan.h check_planned: fence, parse, validate, names);
 * an error goes back to the planner at most kMaxPlanFixes times, then REJECTED. A checked mission is shown as a CARD
 * and waits: only the person's NEXT message, if it is a plain yes, sends it (fast path 1c) — never the model.
 *
 * MISSION PROGRESS (2026-10-24): every controller_mission snapshot becomes fixed chat lines (mission_plan.h
 * progress_lines), whoever started the mission. A mission started FROM THE CHAT also wakes the model (WakeQueue, a
 * user-role message marked as a robot event, delivered only while neither the model nor the planner is busy): at a
 * `report` step (its topic + the objects of the room the robot is in at that instant), on a failure (what failed, what
 * is left: the model proposes a fix through plan_mission, whose card then carries `fixes`), and once on completion.
 *
 * TOOLS: cross_door(door ∈ current doors ∪ {nearest}), stop(), cancel_passage(), move_relative(distance_m, turn_deg),
 * find_objects(subtype?), where_is(name), look(camera?), and the episodic-memory queries episodes(since?, until?,
 * author?, kind?, target?), episode(id), outcome_stats(kind, target?), last_episode(target) (em_answers.h).
 * Each call goes through CommandGate; a rejection returns to the model as a role:"tool" message with the reason.
 * An accepted call is sent at once: no confirmation card since 2026-10-18 (command_gate.h); "stop" halts the robot.
 * Read-only queries, answered here from the digest without the controller:
 * find_objects(subtype?) and where_is(name) (object_facts.h).
 * show(name) / draw(script) put a picture on the side canvas for the PERSON (canvas_runner.h runs the script against
 * a snapshot, canvas_snapshot.h); a failed script returns its stderr and the model gets up to two re-asks WITH tools
 * to fix it. "show me the zed camera / the room / the plan" never reach the model (canvas_commands.h).
 * look(camera?) is read-only too: the newest frame of the front (ZED) or 360 (Ricoh) camera is shrunk, JPEG-encoded
 * and attached to its tool result; the follow-up request, always made then, shows it to the model (look_messages.h
 * has the message layout and the one-turn lifetime of an image; camera_grabber.h the media-plane side).
 *
 * OBJECT CHANGES: births/removals of the current room's objects are diffed (by node id) against two baselines — one
 * shown in the window at most every object_change_period_ms, one put into the NEXT request's STATE ("changes in
 * objects since the last message"). The model is never called because of them. A room change resets both silently. If a tool round produced no text, one follow-up request (without tools) lets the
 * model say what happened.
 *
 * ROBOT STATUS: the controller mirrors the command's progress into chat_intention (state / bt_state); this polls it
 * every 250 ms and prints transitions as robot status lines; completion/failure is appended to the history as a
 * role:"tool" message so the model knows how the last command ended.
 *
 * EPISODIC MEMORY: episodic_agent's domain-4 graph, joined LAZILY by SpecificWorker while that agent is present
 * (set_em_graph; nullptr = not joined). The memory tools and the STATE's "today:" line read it with
 * rc::em::load_store on demand; absent or empty ⇒ "episodic memory is not available" (em_answers.h).
 *
 * Main (GUI) thread only — graph reads use the main thread's InnerEigenAPI (CLAUDE.md ts==0 ownership rule).
 */

#include <deque>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <QJsonArray>
#include <QJsonObject>
#include <QObject>
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QPointer>
#include <QProcess>
#include <QString>
#include <QTimer>
#include <limits>

#include <dsr/api/dsr_api.h>
#include <dsr/api/dsr_inner_eigen_api.h>

#include "skills.h"
#include "remembered_goto.h"
#include "passage_refs.h"
#include "verbatim_reply.h"
#include "camera_grabber.h"
#include "canvas_commands.h"
#include "canvas_lidar.h"
#include "canvas_runner.h"
#include "chat_log.h"
#include "chat_window.h"
#include "command_gate.h"
#include "fleet_control.h"
#include "concept_loop.h"     // the concept-creation loop (state machine) + residual_watch.h
#include "residual_facts.h"  // ResidualReader: the clusters of the residual grid node
#include "../../common/mask_ingestor/mask_ingestor.h"   // retina's labels on the clusters
#include "../../common/episodic/em_answers.h"
#include "intention_node.h"
#include "human_claim.h"
#include "question_policy.h"   // changed object: ask or report a moved object
#include "human_refs.h"
#include "mission_plan.h"
#include "mission_watch.h"
#include "system_reader.h"
#include "llm_factory.h"
#include "topology.h"
#include "whereabouts.h"
#include "world_digest.h"

namespace rc::chat
{

/// [ConceptLoop] (etc/config.toml): the concept-creation loop's wiring. Off by default.
struct ConceptConfig
{
    bool enabled = false;
    int confirm_timeout_s = 180;                    ///< how long the graph has to show the new object + the dissolved residual
    std::string runs_dir = "etc/concept_runs";      ///< one folder per run: residual.json, crop.jpg, frame.jpg, vlm.json, create.log, ...
    std::string python = "python3";                 ///< runs tools/class_gen/create_concept.py and install_concept.py
    std::string repo = "..";                        ///< the active_inference checkout: tools/class_gen/ lives here
    std::string retina_config = "../retina/etc/config.toml";   ///< its [Yolo] accepted_labels is the VLM's vocabulary
    /// A driver that has not ended after this long is terminated and the stage reports failed. 3600 s: create = Gemma draft
    /// + web search + up to kMaxReviewRounds (3) Claude reviews with reruns + the 20-seed fit gate; install only links
    /// the agent folder and writes files. The create driver takes minutes to tens of minutes, so this only has to be above the slowest honest run.
    int driver_timeout_s = 3600;
    /// Seconds a yes still counts after the question; 0 = the question stays open until the person's next message.
    int confirm_window_s = 0;
};

struct SessionConfig
{
    OllamaConfig llm;
    QString llm_backend = "ollama";   ///< [LLM] backend: "ollama" | "anthropic"
    ClaudeConfig claude;              ///< used when llm_backend == "anthropic"
    ConceptConfig concept_cfg;
    int max_history = 16;
    int history_trim_to = 0;                 ///< a full history is cut down to this many messages at once (<= 0 ⇒ max_history/2)
    double history_token_budget_frac = 0.75; ///< request estimate above this share of num_ctx ⇒ drop a block from the front
    int digest_period_ms = 500;
    int status_period_ms = 250;
    std::string log_dir = "logs";
    /// TEST ONLY: a file whose newly appended lines are delivered as if typed in the chat ("" = off), and a file that
    /// receives the transcript as plain lines ("you: ...", "robot: ...", "system: ...") so a test can read the answers.
    std::string test_inbox;
    std::string test_transcript;
    std::string system_prompt_path = "etc/system_prompt.md";   ///< robot description; empty/missing ⇒ built-in
    std::string skills_dir = "etc/skills";   ///< *.md skills the model reads on demand (use_skill); missing ⇒ none
    GateLimits limits;                 ///< move_relative ranges
    double default_step_m = 0.3;       ///< "advance a bit"
    double robot_radius_m = 0.35;      ///< the robot disc on the side canvas: half the body width (0.70 m)
    int objects_nearest = 6;
    /// Going to a remembered object in the robot's room: after turning to it, how long to wait for the tracker to see it
    /// again before the approach (remembered_goto.h view_steps). ★ A fixed time until `wait until=seen(NODE)` exists.
    double look_wait_s = 2.0;
    int object_change_period_ms = 2000;
    float question_cost_ask = 0.4f;    ///< changed object: the cost of asking the person (relative to cost_wrong)
    float question_cost_wrong = 1.0f;  ///< changed object: the cost of a wrong "I assume you moved it"
    int look_max_side = 1280;          ///< look(): front frame shrunk to this longest side (px); see image_prep.h
    int look_max_side_360 = 1280;      ///< look(): the same for the 2:1 panorama
    int look_jpeg_quality = 80;
    std::string canvas_dir = "canvas";   ///< bootstrap.py, rcanvas.py, stock/ (canvas_runner.h)
    std::string canvas_library_dir = "~/.local/share/robocomp/canvas_library";   ///< saved scripts, SHARED by every checkout
    int canvas_timeout_ms = 10000;       ///< a canvas script is killed after this long
    int canvas_live_period_ms = 100;     ///< live drawings redraw at most this often (a redraw in flight skips a tick)
    std::string canvas_memory_max = "1G";
    int gpu_period_ms = 2000;            ///< status bar's GPU memory poll (nvidia-smi takes ~50 ms; 2 s is plenty to watch)
    // agent_control (fleet_control.h): the agents the chat may start / stop, each as <fleet_dir>/<agent>/bin/<agent>
    std::string fleet_dir = "..";
    std::string fleet_agents = "room_concept,residual_concept,retina,door_concept,table_concept,chair_concept,"
                               "bottle_concept,cabinet_concept,hood_concept,human_concept,refrigerator_concept,nightstand_concept,"
                               "bed_concept,toilet_concept,controller,"
                               "ltsm_agent,episodic_agent";
    std::string fleet_confirm = "controller,retina";
    std::string fleet_lock;               ///< "" ⇒ $XDG_RUNTIME_DIR/ai_fleet_tour.lock (the tour scripts hold it)
    std::string fleet_log_dir = "logs/agents";
    // sim_door (sim_door.h): the simulator's DoorControl; "" = no sim_door tool (the real robot)
    std::string sim_door_endpoint = "doorcontrol:tcp -h localhost -p 10017";
    std::string sim_door_script = "tools/sim_door.py";
    // switch_lamp: the simulator's LightControl; "" = no switch_lamp tool
    std::string sim_light_endpoint = "lightcontrol:tcp -h localhost -p 10018";
    std::string sim_light_script = "tools/sim_light.py";
    float motion_reference_speed_mps = 0.6f;   ///< [Motion] mirrors the controller's MaxAdvSpeed
    float motion_reference_turn_rps = 1.0f;    ///< [Motion] mirrors the controller's MaxRotSpeed
    float motion_slower_fraction = 0.5f;       ///< "go slower" with no number: this fraction of the reference
    float motion_slow_near_radius_m = 1.0f;    ///< slow_near with no radius (shown on the card)
    double sim_door_match_max_m = 1.0;   ///< nearest Webots door farther than this ⇒ refused (doors are >= 2.5 m apart)
};

class ChatSession
{
public:
    ChatSession(std::shared_ptr<DSR::DSRGraph> G, SessionConfig cfg);
    ~ChatSession();

    void start();                                  ///< window up, timers running, ollama pinged + warmed
    void set_controller_present(bool present);
    /// Startup / first-Operating sweep of a crashed run's chat_intention.
    void sweep_stale() { intention_.sweep_stale(); }
    /// episodic_agent's domain-4 graph (joined by SpecificWorker while it is present); nullptr = not joined.
    void set_em_graph(std::shared_ptr<DSR::DSRGraph> em) { em_G_ = std::move(em); }
    void set_ltom_graph(std::shared_ptr<DSR::DSRGraph> ltom) { ltom_G_ = std::move(ltom); }

private:
    // ── the three entry points from the window ──
    void on_user_text(const QString& text);

    /// offer_tools=false only for the retry of a follow-up that answered with a call instead of words.
    void ask_model(bool followup, bool offer_tools = true);
    /// Runs every call, pushes the tool results. Returns true if one of them attached an image (look()).
    bool handle_tool_calls(const QJsonArray& calls);
    QJsonArray tools_json() const;
    QString system_prompt() const;   ///< fixed for the whole run: description + interface rules
    QString state_message() const;   ///< "STATE:\n" + digest + this turn's extras: the LAST message of a request
    static QString load_robot_description(const std::string& path);   ///< "" on failure (logged)
    void push_history(QJsonObject m);
    QJsonArray messages_for_request() const;

    /// Run a gated call: accepted ⇒ sent now (no confirmation, 2026-10-18). Returns the tool-result text
    /// (for a role:"tool" message); `reply`, if given, gets the same outcome as a plain sentence for the person —
    /// what the history records when no model was involved (a raw tool-result string there is parroted back).
    QString dispatch(const ToolCall& call, const char* origin, QString* reply = nullptr);
    bool send_command(const std::string& command, const char* origin);

    void tick_digest();
    void track_object_changes();
    /// find_objects / where_is → the tool-result text; "" if `name` is not a query tool.
    QString answer_query(const QString& name, const QJsonObject& args);
    /// ltsm_agent's published memory summary (node ltsm_topology); nullopt when absent or unreadable.
    std::optional<rc::chat::Topology> remembered_topology() const;
    /// where_was(ago_min | at): where the robot was then (whereabouts.h; tense spec 2026-11-14 §3).
    [[nodiscard]] QString answer_where_was(const QJsonObject& args) const;
    /// look(camera?) → the tool-result text; on success the JPEG is left in look_jpeg_ for the tool message.
    QString do_look(const QJsonObject& args);
    /// show(name, args?, live?) / draw(script, title, live?) → the tool-result text; the picture goes to the canvas.
    QString do_draw(const QString& tool, const QJsonObject& args);
    QString do_table(const QJsonObject& args);   ///< the table tool: stock/table.py with the model's rows
    /// Run `job` now and put its picture on the canvas; "" on success, else why (also shown on the canvas).
    QString draw_now(CanvasJob job, bool savable);
    void show_request(const ShowRequest& r, const QString& text);   ///< the canvas fast path
    QString show_model(const std::string& what);   ///< the 3-D page (canvas_model.h); "OK: …" or "ERROR: …"
    QString show_lidar(const std::string& which);  ///< the point-cloud page (canvas_lidar.h): helios | bpearl | both
    void canvas_stop();   ///< stop whatever the canvas keeps live: a script worker, the camera, the lidars
    std::optional<CanvasJob> library_job(const QString& name, const QStringList& args) const;
    QStringList canvas_library() const;   ///< stock + saved script names
    void write_canvas_inputs(const CanvasJob& job);
    void tick_canvas();                   ///< live re-run
    QString save_canvas_script(const QString& name);   ///< the outcome line (also shown in the chat)
    [[nodiscard]] QString canvas_library_dir() const;   ///< canvas_library_dir with ~ expanded, absolute
    /// Write the current canvas script to the library as `name`. replace=false: an identical script already there is just
    /// marked used, a different one gets name_2, _3, ... Returns the name written ("" if the file could not be written).
    QString write_library_script(const QString& name, bool replace);
    void auto_save_canvas_script();   ///< after a model-written drawing ran: keep it under its title
    [[nodiscard]] bool is_reserved_canvas_name(const QString& name) const;
    /// plan_mission(request): queue the planner request (run_planner, after this turn's on_done); "" = queued, else
    /// the tool result at once (a refusal).
    QString queue_planner(const QJsonObject& args);
    void run_planner();                          ///< one planner request (the first, or a fix round)
    void on_planned(const QString& reply);       ///< ask / fix round / REJECTED / card
    void finish_planner(const QString& result, bool speak = true);   ///< the deferred tool result, then the follow-up
    /// Abandon the job now (the person spoke, Esc): cancel its request, push `result` as its tool message, no follow-up.
    void drop_planner(const QString& result);
    [[nodiscard]] QString planner_state() const;   ///< state_message() + the `ways from here` line (planner only)
    /// After a tool round of the model: re-ask to fix a failed draw, or one follow-up when it said nothing / saw a picture.
    void after_tool_round(bool had_words, bool image);
    /// The words just shown claim a mission or action (planned / starts on yes / started / sent) that has no card and
    /// sent nothing (verdict from mission_plan.h check_mission_claim, not Fine): ask the model once more (Repair), then
    /// say so plainly (Correct). The history already holds kUnbackedClaimNote in place of the words.
    void handle_claimed_mission(const QString& content, MissionClaim verdict);
    [[nodiscard]] bool name_exists(std::string_view name) const;   ///< a node of the live graph or a remembered passage
    /// An object ltom remembers and the live graph does NOT have now: its last pose and the steps that bring it into view.
    [[nodiscard]] std::optional<rc::chat::RememberedPlace> remembered_place(std::string_view name) const;
    /// "go to <name>" for a remembered object: the recipe built in code (remembered_goto.h) and shown as a card.
    /// False when `name` is not such an object or its room cannot be reached from here (the model then reads the words).
    bool remembered_goto_card(const std::string& name, const QString& text);
    /// approach_object: pick the object, put a standpoint short of it, send a one-step go_to mission (approach.h).
    QString do_approach(const QJsonObject& args);
    // ── the human at the chat (spec 2026-11-11-human-model) ──
    QString do_human_claim(const QJsonObject& args);   ///< resolves, shows a read-back card; never stores
    void check_claim_answer();                         ///< LTOM's answer to the posted claim, or its absence
    // ── Changed object (spec 2026-11-15-changed-object) ──
    void track_questions();                            ///< LTOM's open questions: raise one, re-raise once, drop closed ones
    void answer_question(rc::chat::Reply r, const QString& text);   ///< the person's yes/no/don't-know, as a `moved` claim
    void say_now(const std::string& text);             ///< the robot speaks on its own (not a model reply)
    [[nodiscard]] std::string place_of(const rc::chat::OpenQuestion& q, rc::chat::P2 xy) const;
    [[nodiscard]] QString answer_what_i_learned() const;
    /// "my chair" / "mine" in an object argument → the one owned object's name; an error sentence when there is none
    /// or more than one (the caller refuses with it, and the model asks). nullopt when the words do not say "my".
    std::optional<std::expected<RefCandidate, std::string>> resolve_mine(const std::string& what) const;
    std::vector<std::string> recent_object_names() const;   ///< object names in the last turns, newest first
    double front_half_fov_deg() const;                       ///< the front camera's half field of view (intrinsics)
    /// track_person: keep a person in view by turning in place (the person's own aff_<name>_track), as a one-step mission.
    QString do_track_person(const QJsonObject& args);
    bool watching_now() const;   ///< some person's track is being executed (its affordance is active)
    /// go_around_object: a loop of go_to stops around an object, back to the start (approach.h go_around_mission).
    QString do_go_around(const QJsonObject& args);
    /// sim_door: the door's world pose through the sim witness → tools/sim_door.py, async; told by on_sim_door_done.
    QString do_sim_door(const QJsonObject& args);
    QString do_imagine_view(const QJsonObject& args);   ///< imagine_view: sample → render → canvas (imagine_view.h)
    QString do_imagine(const QJsonObject& args);   ///< imagine: fit / see / succeed on an imagined copy (imagine_*.h)
    void load_robot_body();   ///< the controller's body (body_model.h) into body_half_width_ / robot_height_m_ / body_note_, cached on success
    QString do_can_see(const QJsonObject& args);   ///< can_see: the perception cards answer (perception_world.h, can_see.h)
    void on_sim_door_done(int code);
    /// switch_lamp: the bedside lamps on / off → tools/sim_light.py, async; told by on_sim_light_done.
    QString do_switch_lamp(const QJsonObject& args);
    void on_sim_light_done(int code);
    [[nodiscard]] bool sim_light_available() const;
    [[nodiscard]] bool sim_door_available() const;   ///< endpoint configured AND robot_gt_* on the robot node (sim)
    /// episodes / episode / outcome_stats / last_episode → the tool-result text; "" if `name` is not one of them.
    QString answer_memory(const QString& name, const QJsonObject& args) const;
    /// Today's records + the all-time stats from the domain-4 graph; nullopt when it is not joined.
    std::optional<rc::em::Store> em_store() const;
    void tick_status();
    /// A new controller_mission snapshot: its progress lines, and the wakes of a chat mission.
    void on_mission_progress(rc::mission::Progress now);
    void rewrite_passages(rc::mission::Mission& m);   ///< before a card: passage refs into remembered rooms → room refs
    void drain_wakes();   ///< a held person message, else the oldest robot event, to the model if it is idle
    /// The room the robot is physically in: the one its pose is published in (live robot RT), else the current room.
    [[nodiscard]] std::string physical_room() const;
    [[nodiscard]] std::string sent_title() const;   ///< the title of the mission JSON last sent ('the mission' if none)
    /// Fast path 1d: send mission_control_action's word (if any) and answer with its fixed reply.
    void mission_control(const MissionControl& act, const QString& text);
    void ping_llm();
    void refresh_status_bar();
    void poll_gpu();   ///< start an nvidia-smi query unless one is still running; its result lands in gpu_label_
    void setup_vlm_status();   ///< decide local vs remote ollama from [LLM] url; remote ⇒ resolve its ip + host name
    void poll_vlm();   ///< GET <url>/api/ps asynchronously (none stacked); its result lands in gpu_label_
    /// agent_control: start / stop / restart a fleet agent (fleet_control.h); the outcome is told later by tick_fleet.
    QString do_agent_control(const QJsonObject& args);
    struct FleetEnd { bool ok = false; std::string note; std::string agent; };   ///< how a start / stop / restart ended, for the model
    /// One look at the start / stop / restart in progress; when it has ended, whether it worked and the robot-event
    /// note telling the model (fleet::control_done_note). The timer's ticks queue the note as a wake;
    /// do_agent_control's first tick returns it as the tool result instead.
    std::optional<FleetEnd> tick_fleet();
    bool launch_agent(const std::string& agent);   ///< `cd <agent> && setsid bin/<agent> etc/config.toml`, detached
    [[nodiscard]] QString agent_log(const std::string& agent) const;

    std::shared_ptr<DSR::DSRGraph> G_;
    std::optional<float> body_half_width_;   ///< load_robot_body()'s cache (the mesh and the controller's config do not change)
    std::optional<float> robot_height_m_;
    std::string body_note_;
    std::shared_ptr<DSR::DSRGraph> em_G_;   ///< episodic memory (domain 4), nullptr = not joined
    std::shared_ptr<DSR::DSRGraph> ltom_G_; ///< long-term object memory (domain 5), nullptr = not joined
    /// What ltom remembers of objects that are not on the live graph now; empty when it is not joined.
    Remembered remembered_now() const;
    SessionConfig cfg_;
    std::unique_ptr<DSR::InnerEigenAPI> inner_;
    WorldDigest digest_builder_;
    Digest digest_;
    rc::chat::Whereabouts whereabouts_;   ///< where the robot has been since this chat started (fed by tick_digest)
    IntentionNode intention_;
    MissionWatch mission_watch_;   ///< the controller's controller_mission node → the plan window
    rc::mission::Progress mission_progress_;   ///< its last progress (the STATE's "controller mission now" line)
    rc::mission::Mission mission_ir_;          ///< the IR that progress is about (progress_lines' step names)
    bool mission_primed_ = false;              ///< the first snapshot of a run is a baseline unless it began after start
    std::uint64_t start_ms_ = 0;               ///< when this session started (wall clock, the controller's ms)
    WakeQueue wakes_;                          ///< robot events waiting for the model
    std::string fix_key_;                      ///< "m<serial>" of the failed mission whose wake was delivered last
    std::uint64_t fix_turn_ = 0;               ///< user_turn_ at that delivery (fix_still_open)
    HeldMessages held_;                        ///< the person typed while the model was busy: answered next
    bool wake_turn_ = false;                   ///< the model's current turn answers a robot event, not the person
    std::unique_ptr<LlmClient> llm_;
    std::unique_ptr<ChatWindow> window_;
    ChatLog log_;
    CameraGrabber cameras_;
    SystemReader system_{G_, cameras_};   ///< agents / sensors / graph / inspect (after cameras_: it reads their rates)
    CanvasRunner canvas_runner_;
    CanvasJob canvas_job_;          ///< what the canvas shows now (re-run while live)
    std::optional<Camera> canvas_camera_;   ///< the stock camera drawing: frames shown directly, no script
    LidarGrabber lidars_{G_};               ///< the point-cloud page's subscribers (made only while it shows)
    bool canvas_lidar_ = false;             ///< the point-cloud page is up: the canvas timer polls lidars_
    bool lidar_logged_ = false;             ///< its first frame has been logged
    bool canvas_live_ = false;
    bool canvas_savable_ = false;
    int draw_repairs_ = 0;          ///< model re-asks after a failed draw, this user message (cap kMaxDrawRepairs)
    int lost_answers_ = 0;          ///< model answers this user message that came back empty (one is re-asked)
    // A mission is never claimed without a card or a sent command (mission_plan.h check_mission_claim); per person turn:
    bool followup_plan_taken_ = false;   ///< a follow-up's plan_mission ran (followup_plan_runs: at most once)
    bool claim_repaired_ = false;        ///< the model was asked once more after claiming a mission it did not plan
    bool sent_this_turn_ = false;        ///< a command reached the controller since the person's message
    bool draw_failed_ = false;      ///< a draw in the current tool round failed
    rc::chat::VerbatimReply verbatim_;   ///< refusals of this tool round: the reply is these texts, not a model paraphrase
    int round_calls_ = 0;                ///< tool calls of the current round (all_refused compares against it)
    QString refusal(QString text) { verbatim_.add(text.toStdString()); return text; }   ///< a tool's refusal site
    /// An answer about REMEMBERED objects: said as it is, like a refusal (live 2026-11-10: the model's rewording moved
    /// chair_39 to another room and dropped "it may have moved").
    QString said_as_is(QString text) { verbatim_.add(text.toStdString()); return text; }
    QTimer canvas_timer_;
    QByteArray look_jpeg_;   ///< set by do_look(), attached to that call's role:"tool" message
    QObject ctx_;
    QTimer digest_timer_, status_timer_, ping_timer_;

    // object change tracking (current room only; node id → fact)
    std::map<std::uint64_t, ObjectFact> objects_now_, window_baseline_, turn_baseline_;
    std::vector<std::string> turn_doors_;   ///< the current room's doors at the last request (doors_gone)
    std::uint64_t objects_room_ = 0;
    bool objects_init_ = false;
    std::int64_t window_flush_ms_ = 0;
    QString state_extra_;          ///< lines appended to the STATE for THIS request (changes, last move)
    std::string last_relative_;    ///< last move/turn command this chat sent ("" = none)

    std::vector<rc::chat::Skill> skills_;   ///< etc/skills/*.md, read once; listed in the system prompt, served by use_skill
    QString robot_description_;   ///< etc/system_prompt.md, read once; empty ⇒ the built-in fallback
    std::deque<QJsonObject> history_;
    struct Turn
    {
        QString content;
        QJsonArray tool_calls;
        bool followup = false;
        bool offer_tools = true;
        bool streaming = false;
        bool carries_image = false;   ///< this request sent an image ⇒ strip it from the history when it ends
    } turn_;


    // last command written and what the controller last said about it
    std::string sent_command_;
    std::uint64_t sent_stamp_ = 0;
    std::string seen_state_, seen_step_, seen_event_;
    bool warned_unarmed_ = false, warned_unacked_ = false, reported_end_ = false;

    bool controller_present_ = false;
    bool ollama_ok_ = false;
    QString ollama_msg_ = "checking…";
    QString gpu_label_ = QStringLiteral("GPU n/a");   ///< whole-GPU memory, from gpu_memory.h
    QTimer gpu_timer_;
    QProcess gpu_proc_;   ///< the async nvidia-smi query (never waited on in the GUI thread)
    bool vlm_remote_ = false;   ///< [LLM] url points at another machine ⇒ the status bar shows ITS memory (vlm_status.h)
    std::string vlm_ip_, vlm_host_;   ///< that machine's address and (reverse-looked-up) name; name may stay empty
    QNetworkAccessManager vlm_nam_;
    QPointer<QNetworkReply> vlm_reply_;   ///< the /api/ps request in flight, if any
    fleet::Policy fleet_policy_;
    fleet::Confirmations fleet_confirmations_;
    std::optional<fleet::Op> fleet_op_;   ///< the start / stop / restart in progress
    QTimer fleet_timer_;

    // ── the concept-creation loop (concept_loop.h; wiring in chat_session_concept.cpp) ──────────────────────────────
    void tick_concept();                                       ///< every digest tick: residuals -> watch -> candidate; graph poll
    bool concept_consume_message(const QString& text);         ///< a NEW message while the question is open (true = consumed)
    void concept_handle(const ConceptLoop::Action& act);       ///< carry out the next action
    enum class ConceptDriver { create, install, conclude };
    /// The ZED frame with the cluster's unexplained cells (red), its box (green) and the crop (yellow) on the canvas; save =
    /// also overlay.jpg in the run folder. Shown when the question is asked and again on the look.
    void concept_show_overlay(const cv::Mat& frame, bool save);
    /// The candidate the camera sees most of from here (seen pixels of the depth check); nullopt = nothing visible to ask about.
    std::optional<ResidualObs> concept_pick_visible();
    bool concept_select_dirty_ = false;   ///< a new grid stamp since the last ranking
    std::string concept_where_;
    void poll_test_inbox();          ///< TEST ONLY ([Chat] test_inbox): new lines are delivered as typed messages
    qint64 inbox_offset_ = -1;       ///< bytes of the inbox already delivered (-1 = not opened yet: skip what is there)
    bool concept_overlay_pending_ = false;   ///< the question is out, its overlay not drawn yet (no front frame yet)
    bool concept_overlay_logged_ = false;    ///< the wait was logged once   ///< "in front of me" / ... as the question said it
    void concept_capture();                                    ///< frame + crop + residual.json, then on_look_done
    void concept_send_vlm();                                   ///< the VLM question (waits while the chat model is busy)
    void concept_on_vlm_reply(const QString& reply);
    void concept_run_driver(ConceptDriver which, const QStringList& args);
    void concept_driver_finished(const std::string& line);
    void concept_vote();                                       ///< retina's labels on the clusters, one vote per new masks frame
    [[nodiscard]] std::vector<LabelledPoints> concept_mask_points() const;   ///< the front camera's instance masks of the last packet, room frame
    [[nodiscard]] ConceptLoop::Action concept_requested(const std::string& label);   ///< "create a concept for the mirror"
    /// Where the box lies from the robot, in the words a person uses ("in front of me"); empty when it cannot be placed.
    [[nodiscard]] std::string_view concept_where(const ResidualObs& box) const;
    /// Retina's name for a cluster, when a concept can be made for it and the developer has not rejected it.
    [[nodiscard]] std::optional<std::string> concept_retina_label(std::uint64_t id);
    void concept_resume();                                     ///< once, at start: the rejected labels and a trial left open
    [[nodiscard]] std::filesystem::path fleet_lock_path() const;
    [[nodiscard]] bool concept_fleet_free() const;
    void concept_start_agent();
    void concept_stop_agent();
    std::optional<bool> concept_fleet(const char* action);
    void concept_fleet_done(std::optional<bool> ok);
    struct ConceptObject   ///< the new class's object; its origin is the centre of its base
    {
        std::uint64_t id = 0;   ///< its graph node: a new one each time the agent starts the object again
        std::string name, room;
        Eigen::Transform<double, 3, Eigen::Affine> room_from_object;
        SizeSeen size;
        [[nodiscard]] bool covers(double x, double y) const
        {
            const Eigen::Vector3d p = room_from_object.inverse() * Eigen::Vector3d(x, y, room_from_object.translation().z());
            return std::abs(p.x()) <= 0.5 * size.w and std::abs(p.y()) <= 0.5 * size.d;
        }
    };
    [[nodiscard]] std::optional<ConceptObject> concept_object(const DSR::Node& n, const std::string& room) const;   ///< nullopt: no size or no pose there
    [[nodiscard]] std::optional<ConceptObject> concept_trial_object() const;
    [[nodiscard]] ConceptLoop::Action concept_named(const std::string& msg);   ///< "sofa_1 is an armchair"
    void concept_send_claim(const std::string& target);                         ///< the `is_a` report, to LTOM
    QJsonObject concept_named_;                ///< the object named, and its two claims (handover.json)
    std::string concept_named_words_;          ///< the person's own words
    [[nodiscard]] TrialFacts concept_trial_facts(const std::optional<ConceptObject>& o);
    void concept_show_model(const std::optional<ConceptObject>& o);
    void concept_report(const std::string& text);
    void concept_write(const char* file, const QByteArray& bytes) const;
    [[nodiscard]] std::vector<std::string> concept_accepted_labels();
    /// concept_accepted_labels() filtered to the labels create_concept can build and that have no manifest yet (read fresh each call).
    [[nodiscard]] std::vector<std::string> concept_vocabulary();
    ResidualWatch residual_watch_;
    ResidualReader residual_reader_;           ///< clusters of the `residual` grid node + their persistent ids (main thread)
    ConceptLoop concept_loop_{static_cast<std::int64_t>(cfg_.concept_cfg.confirm_timeout_s) * 1000};
    ResidualObs concept_obs_;                  ///< the residual the loop is about
    ResidualObs concept_box_;                  ///< the same thing with the box of the whole object (concept_box.h): only for the drawing, the crop and the words
    std::unique_ptr<rc::MaskIngestor> concept_masks_;
    std::map<std::uint64_t, LabelVotes> concept_votes_;      ///< per cluster id
    std::map<std::uint64_t, ResidualObs> concept_boxes_;     ///< per cluster id: the last box a mask gave it
    TrialViews concept_views_;                 ///< where the new object has been seen from
    std::set<std::uint64_t> concept_starts_;   ///< the graph nodes of the class seen there
    std::string concept_vlm_label_;
    bool concept_resumed_ = false, concept_start_waits_ = false, concept_open_said_ = false;
    std::int64_t concept_model_asked_ms_ = -1; ///< the question whose drawing has been put on the canvas
    /// An unanswered question holds the loop until user_turn_ reaches this (the person wrote again): without it the loop
    /// asked about a new cluster every confirm window, once a minute (live 12-19). The surprise trigger replaces it.
    std::uint64_t concept_quiet_until_turn_ = 0;
    std::uint64_t concept_ask_turn_ = 0;       ///< user_turn_ when asked: only a LATER message answers (fleet's notion)
    std::int64_t concept_asked_ms_ = 0;
    QString concept_run_dir_;                  ///< absolute; renamed to <ts>_<label> once the label is known
    QByteArray concept_frame_jpeg_, concept_crop_jpeg_;
    enum class ConceptPhase { none, vlm_wait, vlm_sent } concept_phase_ = ConceptPhase::none;
    QString concept_vlm_reply_, concept_description_;
    std::vector<std::string> concept_accepted_;
    QProcess concept_proc_;                    ///< the create / install driver: asynchronous, never waited on
    QTimer concept_proc_timer_;                ///< ConceptConfig::driver_timeout_s
    QByteArray concept_proc_out_;
    ConceptDriver concept_driver_ = ConceptDriver::create;
    bool concept_proc_timed_out_ = false;
    QProcess sim_door_proc_;     ///< the sim_door.py request in flight (never waited on in the GUI thread)
    QString sim_door_what_;      ///< "open door_1" — what the in-flight request is for
    QProcess sim_light_proc_;    ///< the sim_light.py request in flight (never waited on in the GUI thread)
    QString sim_light_what_;     ///< "left lamp off"
    /// The tool round that switched a lamp, open until the simulator answers (at most ~5 s, tools/sim_light.py): asked
    /// before that, the model said "I have switched it off" of a switch that then failed (live 2027-01-01).
    struct LampRound { bool had_words = false; bool image = false; };
    std::optional<LampRound> lamp_round_;
    std::uint64_t user_turn_ = 0;          ///< messages typed by the person: a yes must come in a later one
    QString last_user_text_;               ///< the person's last message: Mission::request of what it leads to

    struct PlannerJob   ///< plan_mission's planner request, queued or in flight (one at a time)
    {
        QString request;           ///< what the conversation model asked to plan
        QString request_text;      ///< the person's message that led to it (Mission::request), taken at queue time
        std::uint64_t turn = 0;    ///< user_turn_ at queue time: any later message drops the job (plan_still_wanted)
        QJsonArray rounds;         ///< earlier replies and why each was refused (assistant + user pairs)
        QString reply;             ///< the reply being received
        int fixes = 0;             ///< fix rounds done (cap kMaxPlanFixes)
        bool image = false;        ///< the calling round attached a picture (look): its follow-up must show it
        bool from_wake = false;    ///< queued in a robot event's turn: request_text is not about it (planner_request)
    };
    std::optional<PlannerJob> planner_;
    struct MissionCard   ///< a checked mission shown to the person, waiting for their yes
    {
        rc::mission::Mission mission;
        std::uint64_t serial = 0;   ///< counts the cards of this run (logs)
        std::uint64_t turn = 0;     ///< user_turn_ when it was shown: card_still_valid
    };
    std::optional<MissionCard> pending_mission_;
    HumanFacts human_;                 ///< ltom's human_1, refreshed every digest tick (empty when ltom is absent)
    struct ClaimCard                   ///< a read-back shown to the person, waiting for their yes
    {
        HumanClaim claim;
        std::string readback;
        std::string object_name;       ///< "" for a name claim
        std::uint64_t serial = 0;      ///< shares card_serial_ with mission cards: the newer card takes a yes
        std::uint64_t turn = 0;        ///< user_turn_ when shown: card_still_valid
    };
    std::optional<ClaimCard> pending_claim_;
    struct PostedClaim                 ///< said yes to and posted on chat_intention, waiting for LTOM's answer
    {
        HumanClaim claim;
        std::string readback;
        std::string object_name;
        std::uint64_t stamp = 0;
        std::int64_t posted_ms = 0;
    };
    std::optional<PostedClaim> posted_claim_;
    std::vector<rc::chat::OpenQuestion> questions_;    ///< LTOM's open questions, refreshed every digest tick
    std::vector<rc::chat::BeliefFacts> beliefs_;       ///< what LTOM learned from the person's answers
    std::vector<rc::chat::ReportFact> reports_;   ///< what the person told me about the world (ltom_report_*)
    std::vector<rc::pref::PlacePreference> prefs_;     ///< the person's place preferences (ltom_pref_* on the working graph)
    std::optional<rc::chat::RaiseState> raised_;       ///< the question said in the chat, waiting for an answer
    std::set<std::uint64_t> done_questions_;           ///< stamps already raised this run (never raised again)
    bool reraise_due_ = false;                         ///< the person wrote something else: raise it once more after the reply
    std::optional<std::string> last_approach_target_;   ///< the last object approach_object was sent to ("that")
    std::uint64_t card_serial_ = 0;
};

}   // namespace rc::chat
