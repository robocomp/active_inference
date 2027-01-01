#include "../../common/preferences/preference_graph.h"   // the person's place preferences (ltom_pref_*)
#include "chat_session.h"
#include "verbatim_reply.h"
#include "history_trim.h"

#include <chrono>
#include <charconv>
#include <csignal>
#include <expected>
#include <format>
#include <filesystem>
#include <cmath>
#include <numbers>
#include <print>
#include <random>
#include <ranges>
#include <utility>
#include <vector>

#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <cstdlib>
#include <QJsonDocument>
#include <QRegularExpression>

#include "../../common/episodic/em_query_dsr.h"            // rc::em::load_store
#include "ltom_query_dsr.h"                                 // load_remembered
#include "../../common/graph_provenance/creation_stamp.h"   // rc::provenance::now_ms
#include "../../common/room_resolve/room_resolve.h"
#include <opencv2/imgcodecs.hpp>

#include "approach.h"
#include "name_norm.h"
#include "body_model.h"
#include "concept_view.h"
#include "canvas_model.h"
#include "canvas_snapshot.h"
#include "controller_facts.h"
#include "gpu_memory.h"
#include "vlm_status.h"
#include <QHostAddress>
#include <QHostInfo>
#include <QNetworkInterface>
#include <QNetworkRequest>
#include <QUrl>
#include "image_prep.h"
#include "look_messages.h"
#include "mission_plan.h"
#include "perception_world.h"
#include "imagine_view.h"
#include "imagine_fit.h"
#include "imagine_see.h"
#include "imagine_succeed.h"
#include "../../common/robot_footprint/robot_footprint.h"
#include "../../common/perception_card/card_io.h"
#include "sim_door.h"
#include "topology.h"

namespace rc::chat
{

namespace
{
std::string norm(const QString& t) { return t.trimmed().toLower().toStdString(); }
QString q(const std::string& s) { return QString::fromStdString(s); }

std::vector<std::string> split_bar(const std::string& s)
{
    std::vector<std::string> parts;
    for (auto&& p : s | std::views::split('|')) parts.emplace_back(p.begin(), p.end());
    return parts;
}

// qwen3 may still wrap a (here empty) reasoning block around the answer; it must not reach the history.
QString strip_think(QString s)
{
    static const QRegularExpression re(QStringLiteral("<think>.*?</think>"), QRegularExpression::DotMatchesEverythingOption);
    return s.remove(re).trimmed();
}

QJsonObject tool_def(const QString& name, const QString& description, QJsonObject properties, QJsonArray required)
{
    QJsonObject params{{"type", "object"}, {"properties", properties}};
    if (not required.isEmpty()) params.insert("required", required);
    return QJsonObject{{"type", "function"},
                       {"function", QJsonObject{{"name", name}, {"description", description}, {"parameters", params}}}};
}
}   // namespace

ChatSession::ChatSession(std::shared_ptr<DSR::DSRGraph> G, SessionConfig cfg)
    : G_(std::move(G)), cfg_(std::move(cfg)), inner_(G_->get_inner_eigen_api()), digest_builder_(G_, "body", cfg_.objects_nearest),
      intention_(G_), mission_watch_(G_), llm_(make_llm_client(cfg_.llm_backend, cfg_.llm, cfg_.claude)), cameras_(G_),
      canvas_runner_(CanvasRunConfig{.canvas_dir = q(cfg_.canvas_dir), .timeout_ms = cfg_.canvas_timeout_ms,
                                     .memory_max = q(cfg_.canvas_memory_max)})
{
    robot_description_ = load_robot_description(cfg_.system_prompt_path);
    if (not cfg_.skills_dir.empty()) skills_ = rc::chat::load_skills(cfg_.skills_dir);
    fleet_policy_ = fleet::Policy{.agents = fleet::split_names(cfg_.fleet_agents),
                                  .confirm = fleet::split_names(cfg_.fleet_confirm)};
    if (not log_.open(cfg_.log_dir)) std::println("[language_agent] WARNING: cannot open a log under '{}'", cfg_.log_dir);
    else std::println("[language_agent] logging to {}", log_.path());
    log_.write("start", QJsonObject{{"backend", cfg_.llm_backend}, {"model", llm_->model()}, {"url", cfg_.llm.url}, {"num_ctx", cfg_.llm.num_ctx},
                                    {"temperature", cfg_.llm.temperature},
                                    {"system_prompt", q(cfg_.system_prompt_path)},
                                    {"system_prompt_loaded", not robot_description_.isEmpty()}});
}

ChatSession::~ChatSession()
{
    QObject::disconnect(&gpu_proc_, nullptr, nullptr, nullptr);   // its destructor may still finish a query: no callback then
    llm_->cancel();
    QObject::disconnect(&concept_proc_, nullptr, nullptr, nullptr);
    if (concept_proc_.state() != QProcess::NotRunning) concept_proc_.terminate();   // SIGTERM; never waited on
    log_.write("stop");
}

void ChatSession::start()
{
    concept_loop_.set_confirm_window_ms(cfg_.concept_cfg.confirm_window_s > 0
                                            ? static_cast<std::int64_t>(cfg_.concept_cfg.confirm_window_s) * 1000
                                            : std::numeric_limits<std::int64_t>::max() / 2);   // open until the next message

    start_ms_ = rc::provenance::now_ms();
    window_ = std::make_unique<ChatWindow>(ChatWindow::Callbacks{
        .on_send = [this](const QString& t) { on_user_text(t); },
        .on_cancel = [this]()
        {
            if (llm_->busy()) { llm_->cancel(); }   // the planner's own request ends in its on_error ("cancelled")
            else if (planner_.has_value())        // Esc in the gap before the planner request starts
            {
                window_->append_system(QStringLiteral("(planning cancelled)"));
                drop_planner(QStringLiteral("REJECTED: the person cancelled the planning"));
            }
        },
        .on_new = [this]()
        {
            lamp_round_.reset();         // the lamp still switches; the new conversation is not told
            planner_.reset();            // before cancel(): its error callback then has no job to answer
            pending_mission_.reset();
            fix_key_.clear();            // a failure's fix, and the robot events still queued, belong to the
            wakes_.clear();              // conversation that was cleared: never delivered into the new one
            held_.clear();
            llm_->cancel();
            window_->set_busy(false);
            history_.clear();
            look_jpeg_.clear();
            last_relative_.clear();   // "a bit more" has nothing to repeat in a new conversation
            window_->clear_transcript();
            window_->append_system("New conversation.");
            log_.write("new_conversation");
        },
        .canvas = CanvasPanel::Callbacks{
            .on_close = [this]()
            {
                canvas_stop();
                window_->hide_canvas();
            },
            .on_save = [this](const QString& name) { save_canvas_script(name); },
        },
    });
    window_->show();
    if (not cfg_.test_transcript.empty()) window_->set_transcript_log(q(cfg_.test_transcript));
    // The canvas is open from the start (× closes it; any drawing reopens it), with a hint until the first drawing.
    window_->show_canvas();
    window_->canvas()->show_message(QStringLiteral("Canvas"),
        QStringLiteral("Ask me to show or draw something here:\n\"show me the zed camera\", \"show me the room\", "
                       "\"show me the plan\", or anything else, e.g. \"plot how far each object is\"."));
    window_->append_system("Robot chat ready. I answer from the robot's live map only. Type \"stop\" to stop it at once.");

    QObject::connect(&digest_timer_, &QTimer::timeout, &ctx_, [this]() { tick_digest(); });
    QObject::connect(&status_timer_, &QTimer::timeout, &ctx_, [this]() { tick_status(); });
    QObject::connect(&ping_timer_, &QTimer::timeout, &ctx_, [this]() { ping_llm(); });
    QObject::connect(&canvas_timer_, &QTimer::timeout, &ctx_, [this]() { tick_canvas(); });
    QObject::connect(&gpu_timer_, &QTimer::timeout, &ctx_, [this]() { poll_gpu(); });
    QObject::connect(&fleet_timer_, &QTimer::timeout, &ctx_, [this]()
    {
        // ★ The tool answered "starting" before the outcome was known: the model hears how it ended (live 2026-10-24:
        //   only the window heard "no executable", and the model told the person the agent was starting).
        if (auto end = tick_fleet(); end.has_value())
        {
            // The concept loop's own start or stop: its outcome is the loop's next event, and the loop tells the person.
            if (cfg_.concept_cfg.enabled and end->agent == concept_loop_.agent() and
                (concept_loop_.stage() == ConceptLoop::Stage::starting or concept_loop_.stage() == ConceptLoop::Stage::concluding))
            {
                concept_fleet_done(end->ok);
                return;
            }
            log_.write("wake_queued", QJsonObject{{"kind", "agent_control"}, {"note", q(end->note)}});
            wakes_.push(std::move(end->note));
        }
    });
    // The concept loop's driver process: output teed to create.log by the handlers; a hung driver is ended by the timer.
    // Plain (queued-safe, same-thread) connections only.
    QObject::connect(&concept_proc_, &QProcess::readyReadStandardOutput, &ctx_, [this]()
    {
        const QByteArray b = concept_proc_.readAllStandardOutput();
        concept_proc_out_ += b;
        concept_write("create.log", b);
    });
    QObject::connect(&concept_proc_, &QProcess::readyReadStandardError, &ctx_,
                     [this]() { concept_write("create.log", concept_proc_.readAllStandardError()); });
    QObject::connect(&concept_proc_, &QProcess::finished, &ctx_, [this](int code, QProcess::ExitStatus status)
    {
        concept_proc_timer_.stop();
        concept_proc_out_ += concept_proc_.readAllStandardOutput();
        std::string line = rc::chat::concept_view::last_line(concept_proc_out_.toStdString());
        if (concept_proc_timed_out_)
            line = QJsonDocument(QJsonObject{{"status", "failed"}, {"stage", "driver"},
                                             {"reason", QStringLiteral("the driver did not end within %1 s and was terminated")
                                                            .arg(cfg_.concept_cfg.driver_timeout_s)}}).toJson(QJsonDocument::Compact).toStdString();
        else if (status != QProcess::NormalExit and line.empty())
            line = QJsonDocument(QJsonObject{{"status", "failed"}, {"stage", "driver"}, {"reason", "the driver crashed"}})
                       .toJson(QJsonDocument::Compact).toStdString();
        else if (line.empty())
            line = QJsonDocument(QJsonObject{{"status", "failed"}, {"stage", "driver"},
                                             {"reason", QStringLiteral("the driver exited with code %1 and printed no result").arg(code)}})
                       .toJson(QJsonDocument::Compact).toStdString();
        concept_driver_finished(line);
    });
    QObject::connect(&concept_proc_, &QProcess::errorOccurred, &ctx_, [this](QProcess::ProcessError e)
    {
        if (e != QProcess::FailedToStart) return;   // the other errors end in finished() too
        concept_proc_timer_.stop();
        concept_driver_finished(QJsonDocument(QJsonObject{{"status", "failed"}, {"stage", "driver"},
                                                          {"reason", "the driver could not be started: " + concept_proc_.errorString()}})
                                    .toJson(QJsonDocument::Compact).toStdString());
    });
    concept_proc_timer_.setSingleShot(true);
    QObject::connect(&concept_proc_timer_, &QTimer::timeout, &ctx_, [this]()
    {
        if (concept_proc_.state() == QProcess::NotRunning) return;
        concept_proc_timed_out_ = true;
        concept_proc_.terminate();   // SIGTERM first; a driver that ignores it is killed after a short grace
        QTimer::singleShot(10000, &ctx_, [this]() { if (concept_proc_.state() != QProcess::NotRunning) concept_proc_.kill(); });
    });
    QObject::connect(&gpu_proc_, &QProcess::finished, &ctx_, [this](int code, QProcess::ExitStatus status)
    {
        const auto m = (status == QProcess::NormalExit and code == 0)
                           ? parse_gpu_memory(gpu_proc_.readAllStandardOutput().toStdString()) : std::nullopt;
        gpu_label_ = q(gpu_memory_label(m));
        refresh_status_bar();
    });
    QObject::connect(&sim_door_proc_, &QProcess::finished, &ctx_,
                     [this](int code, QProcess::ExitStatus status) { on_sim_door_done(status == QProcess::NormalExit ? code : -1); });
    QObject::connect(&sim_door_proc_, &QProcess::errorOccurred, &ctx_, [this](QProcess::ProcessError e)
    {
        if (e == QProcess::FailedToStart) on_sim_door_done(-1);   // the other errors end in finished() too
    });
    QObject::connect(&sim_light_proc_, &QProcess::finished, &ctx_,
                     [this](int code, QProcess::ExitStatus status) { on_sim_light_done(status == QProcess::NormalExit ? code : -1); });
    QObject::connect(&sim_light_proc_, &QProcess::errorOccurred, &ctx_, [this](QProcess::ProcessError e)
    {
        if (e == QProcess::FailedToStart) on_sim_light_done(-1);
    });
    QObject::connect(&gpu_proc_, &QProcess::errorOccurred, &ctx_, [this](QProcess::ProcessError e)
    {
        if (e != QProcess::FailedToStart) return;   // the other errors end in finished() too
        gpu_label_ = q(gpu_memory_label(std::nullopt));   // no nvidia-smi on this machine
        refresh_status_bar();
    });
    canvas_timer_.start(cfg_.canvas_live_period_ms);
    setup_vlm_status();
    gpu_timer_.start(cfg_.gpu_period_ms);
    poll_gpu();
    digest_timer_.start(cfg_.digest_period_ms);
    status_timer_.start(cfg_.status_period_ms);
    ping_timer_.start(30000);
    tick_digest();
    ping_llm();
    refresh_status_bar();

    // TEST HOOK: CHAT_AGENT_SCRIPT=<file> types each non-empty line into the window, one every 12 s (first at 5 s),
    // so the session can be exercised end to end without a person or an X automation tool. Unset = no effect.
    if (const char* script = std::getenv("CHAT_AGENT_SCRIPT"); script != nullptr)
    {
        QFile f(QString::fromUtf8(script));
        if (f.open(QIODevice::ReadOnly | QIODevice::Text))
        {
            int k = 0;
            for (const QString& line : QString::fromUtf8(f.readAll()).split('\n', Qt::SkipEmptyParts))
                QTimer::singleShot(5000 + 12000 * k++, &ctx_, [this, line]() { on_user_text(line.trimmed()); });
            std::println("[language_agent] TEST SCRIPT '{}': {} lines", script, k);
        }
    }
}

void ChatSession::set_controller_present(bool present)
{
    if (present == controller_present_) return;
    controller_present_ = present;
    log_.write("controller_presence", QJsonObject{{"present", present}});
    if (window_) window_->append_system(present ? "The controller is present." : "The controller has gone away.");
    refresh_status_bar();
}

void ChatSession::ping_llm()
{
    llm_->ping([this](const LlmClient::PingResult& r)
    {
        const bool was_ok = ollama_ok_;
        ollama_ok_ = r.server_up and r.model_present;
        if (r.message != ollama_msg_)
        {
            log_.write("ollama_ping", QJsonObject{{"up", r.server_up}, {"model_present", r.model_present},
                                                  {"version", r.version}, {"msg", r.message}});
            if (window_ and not ollama_ok_) window_->append_system(r.message);
        }
        ollama_msg_ = r.message;
        if (ollama_ok_ and not was_ok) llm_->warmup();   // load the model before the first question pays for it
        refresh_status_bar();
    });
}

void ChatSession::refresh_status_bar()
{
    if (window_)
        window_->set_status(llm_->model(), ollama_ok_ ? llm_->backend_name() + QStringLiteral(" ok") : ollama_msg_, ollama_ok_,
                            controller_present_, gpu_label_);
}

void ChatSession::poll_gpu()
{
    if (vlm_remote_) { poll_vlm(); return; }   // the model is not on this GPU: ask the server what it holds
    if (gpu_proc_.state() != QProcess::NotRunning) return;   // a slow query is not stacked on
    gpu_proc_.start(QStringLiteral("nvidia-smi"), {QStringLiteral("--query-gpu=memory.used,memory.total"),
                                                   QStringLiteral("--format=csv,noheader,nounits")});
}

void ChatSession::setup_vlm_status()
{
    if (cfg_.llm_backend != "ollama") return;   // a hosted API: no remote GPU to report on
    const QUrl url(cfg_.llm.url);
    const QString host = url.host();
    std::vector<std::string> mine;
    for (const auto& a : QNetworkInterface::allAddresses()) mine.push_back(a.toString().toStdString());
    vlm_remote_ = not is_local_host(host.toStdString(), mine);
    if (not vlm_remote_) return;
    vlm_ip_ = host.toStdString();   // until the lookups answer (an ip literal is already final)
    // QHostInfo::lookupHost is asynchronous; a name resolves forward, an address resolves in reverse (/etc/hosts counts).
    const auto reverse = [this](const QString& ip)
    {
        QHostInfo::lookupHost(ip, &ctx_, [this, ip](const QHostInfo& info)
        {
            vlm_host_ = (info.error() == QHostInfo::NoError and info.hostName() != ip) ? info.hostName().toStdString() : "";
        });
    };
    if (QHostAddress(host).isNull())
        QHostInfo::lookupHost(host, &ctx_, [this, host, reverse](const QHostInfo& info)
        {
            if (info.error() != QHostInfo::NoError or info.addresses().isEmpty()) return;
            vlm_ip_ = info.addresses().first().toString().toStdString();
            reverse(QString::fromStdString(vlm_ip_));
        });
    else
        reverse(host);
}

void ChatSession::poll_vlm()
{
    if (vlm_reply_) return;   // a slow request is not stacked on
    QNetworkRequest req(QUrl(cfg_.llm.url + QStringLiteral("/api/ps")));
    req.setTransferTimeout(1500);
    vlm_reply_ = vlm_nam_.get(req);
    QObject::connect(vlm_reply_, &QNetworkReply::finished, &ctx_, [this, r = vlm_reply_]()
    {
        std::optional<VlmMemory> mem;
        if (r->error() == QNetworkReply::NoError)
            mem = parse_ollama_ps(r->readAll().toStdString(), cfg_.llm.model.toStdString());
        r->deleteLater();
        gpu_label_ = q(vlm_status_label(cfg_.llm.model.toStdString(), vlm_ip_, vlm_host_, mem));
        refresh_status_bar();
    });
}

// ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
void ChatSession::tick_digest()
{
    intention_.ensure();
    cameras_.discover();   // self-throttled; subscribers appear once the camera nodes + descriptors exist
    cameras_.refresh(Camera::front);   // keeps the measured frame rates current for sensors() (camera_grabber.h)
    cameras_.refresh(Camera::pano);
    human_ = ltom_G_ ? rc::chat::load_human(*ltom_G_) : HumanFacts{};
    digest_ = digest_builder_.build(*inner_, controller_present_, intention_.read(), today_digest_line(em_store()), human_);
    {   // the robot's own past (tense spec §3): sample, then one STATE line
        const std::int64_t wall = rc::chat::wall_now_ms();
        whereabouts_.add({.t_ms = wall, .room = digest_.facts.room, .has_pose = digest_.has_pose, .x = digest_.pose_x,
                          .y = digest_.pose_y, .yaw_deg = digest_.pose_yaw_deg});
        digest_.text += whereabouts_.state_line(wall);
    }
    track_object_changes();
    check_claim_answer();
    track_questions();
    poll_test_inbox();
    tick_concept();   // concept-creation loop (off unless [ConceptLoop] Enabled)
}

// Births/removals of the current room's objects. Two baselines: the window's (flushed at most every
// object_change_period_ms, so a tracker flap inside that window cancels out) and the next model turn's (consumed in
// ask_model). Entering another room is not a change of the world: both baselines are reset without a report.
void ChatSession::track_object_changes()
{
    objects_now_.clear();
    for (const auto& o : digest_.objects)
        if (o.in_current_room) objects_now_.emplace(o.id, o);
    const std::int64_t now = static_cast<std::int64_t>(rc::provenance::now_ms());
    if (not objects_init_ or digest_.room_id != objects_room_)
    {
        if (objects_init_ and digest_.room_id != 0)
            log_.write("objects_room", QJsonObject{{"room", q(digest_.facts.room)}, {"n", static_cast<int>(objects_now_.size())}});
        objects_init_ = true;
        objects_room_ = digest_.room_id;
        window_baseline_ = turn_baseline_ = objects_now_;
        turn_doors_ = digest_.facts.doors;
        window_flush_ms_ = now;
        return;
    }
    if (now - window_flush_ms_ < cfg_.object_change_period_ms) return;
    window_flush_ms_ = now;
    const ObjectChanges c = diff_objects(window_baseline_, objects_now_);
    window_baseline_ = objects_now_;
    if (c.empty()) return;
    const std::string line = changes_line(c);
    log_.write("objects_changed", QJsonObject{{"room", q(digest_.facts.room)}, {"changes", q(line)}});
    if (window_) window_->append_system(QStringLiteral("objects — ") + q(line));
}

void ChatSession::on_user_text(const QString& text)
{
    window_->append_user(text);
    const std::string t = norm(text);
    log_.write("user", QJsonObject{{"text", text}});
    ++user_turn_;
    last_user_text_ = text;
    const bool wake_in_flight = wake_turn_;   // restored if this message is held: the robot event's turn goes on
    wake_turn_ = false;
    // ★ The person spoke while a plan was being written: the plan is for a conversation that has moved on. Resolved
    //   FIRST, so its tool result lands right after its call in the history (a call and its results are never split
    //   by this message's turns) and a late reply can never become a card (stop, then a card, is an anti-goal).
    if (planner_.has_value() and not plan_still_wanted(planner_->turn, user_turn_))
        drop_planner(QStringLiteral("REJECTED: the person spoke again before the plan was ready"));
    // A mission card lives for exactly one message: taken here, so whatever this message is, the card is gone after
    // it. It survives only as this message's yes (1a, an agent_control yes, goes first and takes the yes).
    std::optional<MissionCard> card = std::exchange(pending_mission_, std::nullopt);
    if (card.has_value())
    {
        const bool fleet_yes = fleet_confirmations_.pending().has_value() and fleet::is_yes(text.toStdString());
        if (not card_still_valid(card->turn, user_turn_) or not fleet::is_yes(text.toStdString()) or fleet_yes)
        {
            log_.write("mission_card_dropped", QJsonObject{{"card", static_cast<qint64>(card->serial)}});
            window_->append_system(QStringLiteral("(the planned mission was not started)"));
            card.reset();
        }
    }
    // A claim card (human_claim) lives for one message too, and binds ONLY a plain yes. With a mission card also
    // waiting, the NEWER card takes the yes and the other is dropped: never both (spec 2026-11-11-human-model).
    std::optional<ClaimCard> claim = std::exchange(pending_claim_, std::nullopt);
    const auto drop_claim = [&](const char* why)
    {
        log_.write("claim_card_dropped", QJsonObject{{"card", static_cast<qint64>(claim->serial)}, {"why", why}});
        window_->append_system(QStringLiteral("(nothing was stored)"));
        claim.reset();
    };
    if (claim.has_value())
    {
        const bool fleet_yes = fleet_confirmations_.pending().has_value() and fleet::is_yes(text.toStdString());
        if (not card_still_valid(claim->turn, user_turn_) or not fleet::is_yes(text.toStdString()) or fleet_yes)
            drop_claim("not a yes");
    }
    if (claim.has_value() and card.has_value())
    {
        if (newer_card_takes_the_yes(card->serial, claim->serial) == YesGoesTo::claim)
        {
            log_.write("mission_card_dropped", QJsonObject{{"card", static_cast<qint64>(card->serial)}, {"why", "a newer claim card took the yes"}});
            window_->append_system(QStringLiteral("(the planned mission was not started)"));
            card.reset();
        }
        else drop_claim("a newer mission card took the yes");
    }
    tick_digest();   // decide on the freshest facts
    draw_repairs_ = 0;
    lost_answers_ = 0;
    followup_plan_taken_ = claim_repaired_ = sent_this_turn_ = false;

    // 1. stop — at once, without the model, whatever else is going on.
    if (is_stop(t))
    {
        log_.write("fast_path", QJsonObject{{"kind", "stop"}});
        dispatch({.name = "stop"}, "fast_path");
        push_history({{"role", "user"}, {"content", text}});
        push_history({{"role", "assistant"}, {"content", "Stopping the robot now."}});
        return;
    }
    // 1d. pause / continue / cancel the running mission: the person's alone, never the model's (spec §5.6) — and only
    //     where the words mean the mission: otherwise ("sigue recto", "espera, ¿qué ves?") on to the normal path.
    if (const auto act = mission_control_action(t, mission_progress_.status, running_op(mission_progress_)); act.has_value())
    {
        mission_control(*act, text);
        return;
    }
    // 1a. a plain yes to agent_control's question: carried out here, not by the model (which answered "yes" by saying
    //     the agent was stopped without calling the tool, eval 2026-10-19).
    if (const auto& pend = fleet_confirmations_.pending(); pend.has_value() and fleet::is_yes(text.toStdString()))
    {
        const QJsonObject args{{"action", q(std::string(fleet::to_string(pend->action)))}, {"agent", q(pend->agent)}};
        log_.write("fast_path", QJsonObject{{"kind", "agent_control_yes"}, {"args", args}});
        const QString result = do_agent_control(args);
        if (not result.startsWith(QStringLiteral("OK"))) window_->append_system(QStringLiteral("agents — ") + result);
        push_history({{"role", "user"}, {"content", text}});
        push_history({{"role", "assistant"}, {"content", result.startsWith(QStringLiteral("OK"))
                                                             ? QStringLiteral("Doing it: ") + result.mid(4)
                                                             : result}});
        return;
    }
    // 1g. the concept-creation loop's two questions (create, validate), and "create a concept for a ...". A mission or claim card still waiting
    //     for ITS yes keeps it (cards are resolved above).
    if (not card.has_value() and not claim.has_value() and concept_consume_message(text)) return;
    // 1f. a plain yes to a claim card: posted here for ltom_agent, never by the model (anti-goal: nothing about the person
    //     is stored without their yes). LTOM's answer is told when it comes (check_claim_answer).
    if (claim.has_value())
    {
        if (posted_claim_.has_value()) intention_.clear_claim();   // one claim at a time: the newer one replaces it
        posted_claim_.reset();
        const auto stamp = intention_.post_claim(claim->claim);
        log_.write("fast_path", QJsonObject{{"kind", "claim_yes"}, {"card", static_cast<qint64>(claim->serial)},
                                            {"claim", q(claim->claim.kind)}, {"posted", stamp.has_value()}});
        if (stamp.has_value())
            posted_claim_ = PostedClaim{.claim = claim->claim, .readback = claim->readback, .object_name = claim->object_name,
                                        .stamp = *stamp, .posted_ms = static_cast<std::int64_t>(rc::provenance::now_ms())};
        const QString reply = stamp.has_value() ? QStringLiteral("Keeping it in my long-term memory…")
                                                : QStringLiteral("I could not write it to the graph; nothing was stored.");
        window_->begin_assistant();
        window_->append_token(reply);
        window_->end_assistant();
        push_history({{"role", "user"}, {"content", text}});
        push_history({{"role", "assistant"}, {"content", reply}});
        return;
    }
    // 1c. a plain yes to a mission card: sent here, never by the model (anti-goal: a mission without the person's yes).
    if (card.has_value())
    {
        const std::string title = card->mission.title.empty() ? std::string("the mission") : card->mission.title;
        log_.write("fast_path", QJsonObject{{"kind", "mission_yes"}, {"card", static_cast<qint64>(card->serial)},
                                            {"title", q(title)}});
        const bool sent = send_command(rc::mission::encode_json(card->mission), "mission_card");
        // "Sent", not "Starting": the controller may still refuse it (that is told as its own line); `→ 1/N` is the start.
        const QString reply = sent ? QStringLiteral("Sent to the controller: ") + q(title)
                                   : QStringLiteral("I could not send the mission '%1' to the controller.").arg(q(title));
        window_->begin_assistant();
        window_->append_token(reply);
        window_->end_assistant();
        push_history({{"role", "user"}, {"content", text}});
        push_history({{"role", "assistant"}, {"content", reply}});
        return;
    }
    // 1b. "show me the zed camera / the room / the plan", "close the canvas": a stock drawing, without the model.
    if (const auto show = parse_show(t); show.has_value())
    {
        show_request(*show, text);
        return;
    }
    // 1e. "go to chair_34" for an object only the long-term memory has: the skill's recipe, built here and shown as a
    //     card (remembered_goto.h). Left to the models it failed both ways live (2026-11-10).
    if (const auto name = rc::chat::go_to_object_name(text.toStdString()); name.has_value())
        if (remembered_goto_card(*name, text))
        {
            log_.write("fast_path", QJsonObject{{"kind", "remembered_goto"}, {"name", q(*name)}});
            return;
        }
    // 1f. "go to the reading chair": a name the person gave (LTOM) for an object only the long-term memory has; the
    //     same card as 1e. A live one is left to the model, whose approach_object argument resolves the name.
    {
        std::string t = text.trimmed().toLower().toStdString();
        while (not t.empty() and (t.back() == '.' or t.back() == '!' or t.back() == '?')) t.pop_back();
        for (const std::string_view head : {"go to ", "go back to ", "ve a ", "vuelve a "})
            if (t.starts_with(head))
            {
                if (const auto g = rc::chat::resolve_given(t.substr(head.size()), human_, digest_.objects, remembered_now().objects);
                    g.has_value() and not g->starts_with("room_") and remembered_goto_card(*g, text))
                {
                    log_.write("fast_path", QJsonObject{{"kind", "remembered_goto"}, {"name", q(*g)}, {"via", "given_name"}});
                    return;
                }
                break;
            }
    }
    // 1g. "go to my chair" for an owned object only the long-term memory has: the same card as 1e.
    if (const auto mine = rc::chat::go_to_mine(text.toStdString()); mine.has_value())
        if (const auto r = resolve_mine(*mine); r.has_value() and r->has_value())
            if (const auto goto_name = rc::chat::mine_goto_name(**r, digest_.objects);
                goto_name.has_value() and remembered_goto_card(*goto_name, text))
            {
                log_.write("fast_path", QJsonObject{{"kind", "remembered_goto"}, {"name", q(*goto_name)}, {"via", q(*mine)}});
                return;
            }
    // 2. already in the controller's grammar.
    if (const auto call = parse_direct(t); call.has_value())
    {
        log_.write("fast_path", QJsonObject{{"kind", "grammar"}, {"tool", q(call->name)}, {"door", q(call->door)},
                                            {"distance_m", call->distance_m}, {"turn_deg", call->turn_deg}});
        push_history({{"role", "user"}, {"content", text}});
        // The history records what happened as a plain reply, so a later question about it can be answered.
        QString reply;
        dispatch(*call, "grammar", &reply);
        push_history({{"role", "assistant"}, {"content", reply}});
        return;
    }
    // 2q. an answer to the moved-object question in the chat (changed object): posted for LTOM here, never by the
    //     model — the question itself was the read-back. Anything else goes on as usual, and the question is raised
    //     once more after the reply (then the robot stays silent about it).
    if (raised_.has_value())
    {
        if (const auto r = rc::chat::classify_reply(text.toStdString()); r != rc::chat::Reply::other)
        {
            answer_question(r, text);
            return;
        }
        if (raised_->raised == 1) reraise_due_ = true;
        else raised_.reset();
    }
    // 3. the model.
    // ★ Busy (the person's previous message, or a robot event's turn): HOLD it, never drop it. drain_wakes answers
    //   it as soon as the model is free, before any robot event.
    if (llm_->busy() or planner_.has_value() or lamp_round_.has_value() or not held_.empty())
    {
        held_.hold(text.toStdString());
        wake_turn_ = wake_in_flight;
        log_.write("user_held", QJsonObject{{"text", text}, {"queued", static_cast<qint64>(held_.size())}});
        window_->append_system(QStringLiteral("(answering this as soon as the current reply ends)"));
        return;
    }
    if (not ollama_ok_) ping_llm();
    push_history({{"role", "user"}, {"content", text}});
    ask_model(false);
}

// The robot description (etc/system_prompt.md: who Shadow is, its body, senses, abilities and the honesty/language
// rules) is read once at startup. These interface rules stay in code because they are coupled to it: the tool names
// (tools_json, dispatch) and the bearing convention (world_digest.cpp bearing_words).
// If the file is missing, a minimal built-in description takes its place.
namespace
{
constexpr int kMaxDrawRepairs = 2;   ///< re-asks after a failed draw script, per user message

const QString kFallbackDescription = QStringLiteral(
    "You are the voice of Shadow, a mobile robot in a home, talking with a person through a chat window.\n"
    "Rules:\n"
    "- Answer ONLY from the STATE (the last system message): it is the robot's live knowledge, rebuilt for this turn. "
    "If the STATE does not contain the answer, say you do not know.\n"
    "- Never invent doors, rooms, objects, distances or events.\n"
    "- Reply in the language the person writes in. Be brief: one to three sentences.\n");

const QString kInterfaceRules = QStringLiteral(
    "\n## Tools and STATE conventions\n"
    "- Use names exactly as written in the STATE (e.g. door_19).\n"
    "- cross_door and move_relative start at once when you call them; the person can stop the robot at any time. "
    "Never say the robot is moving or has crossed until the STATE or a tool result says so.\n"
    "- A shut door is no reason not to call cross_door: the crossing itself approaches the door, has it opened and "
    "plans its own path there, whatever a short move ran into. Nobody has to confirm anything: never ask the person "
    "to confirm a crossing, a move or the opening of a door. When they ask for an action, or answer yes to one you "
    "offered, call its tool now. The one question you do ask is the one agent_control returns as NOT DONE.\n"
    "- plan_mission answers OK: tell the person in one sentence what the plan does and that it starts when they say "
    "yes. ASK: put its question to the person. REJECTED: say why it cannot be done.\n"
    "- What the STATE says a door or object \"offers\" (affordances, approach sides) is the controller's current opinion, "
    "not a reason to refuse: when the person asks to go through a door or to approach an object (from whichever side "
    "they name), call cross_door / approach_object with what they said; if it cannot, the tool replies and says why. "
    "Never answer \"I cannot\" to such a request without calling the tool.\n"
    "- Pass the argument the person named: when they name a door, an object, a class, a node or a room, put exactly "
    "that in the call (the node to zoom a graph on, the object whose model to show); never leave it empty or default.\n"
    "- \"Open door_1\" / \"close the door\" ALONE is sim_door (when you have it): the simulator moves the door and the "
    "robot stays where it is. cross_door only when the person wants to go THROUGH the door.\n"
    "- 'robot motion now' in the STATE is the MEASURED velocity: if it is not zero you ARE moving (the controller "
    "also drives on its own: exploring, a mission, a joystick), whatever your last command says.\n"
    "- stop() halts the robot at once. cancel_passage() abandons a door crossing in progress.\n"
    "- Directions: bearing 0 deg = straight ahead of the robot, positive = to its left, negative = to its right.\n"
    "- P(open) is a probability, not a fact: near 0 = probably shut, near 1 = probably open, in between = unsure.\n"
    "- move_relative: turn first (turn_deg, + left / - right), then drive (distance_m, + forward / - backward). "
    "'A bit' = %1 m unless a number is given; 'back up' = negative; 'turn around' = 180; 'turn left/right' = +90/-90. "
    "'A bit more' / 'more' REPEATS the last move/turn in the STATE with the SAME signs (after a backward move, "
    "distance_m stays negative).\n"
    "- Objects: you know only the OBJECTS lines of the STATE (current room) and the read-only tools find_objects and "
    "where_is. If none of a kind is listed say \"I have not perceived any\", never \"there is none\". What those tools "
    "list as remembered you are NOT perceiving now: say \"I last saw it in room_1, 25 min ago\", never that it is there.\n"
    "- The person at the chat: when they tell their name (\"my name is Pablo\": call human_claim, do not only greet them), or say an object is or is not theirs (\"that's my chair\", "
    "\"chair_1 is mine\", \"that is not my chair\"), call human_claim. It only shows them a question; it is kept only if "
    "they answer yes, so never say it is stored. To USE what is theirs (\"go to my chair\", \"where is my chair?\") "
    "pass \"my chair\" as the object to the ordinary tool. Naming an object (\"call it the reading chair\") is NOT a "
    "claim. Objects the STATE marks with their name (\"Pablo's\") or \"yours\" are theirs.\n"
    "- look(camera) shows you the current picture of a camera: 'front' (default, what is ahead) or '360' (all around, "
    "a panorama whose centre is straight ahead and whose left and right edges are behind you). The STATE has NO "
    "appearance: when the person asks what you see, to look, or about colours, materials or what something looks "
    "like, CALL look() first and answer from the picture; never say you cannot see colours. Use '360' for what is "
    "behind or around you. What you say about a picture is a visual impression, not a measurement: for how many, how "
    "far and where, use the STATE and find_objects/where_is. Lines, dots, grids and labels drawn over a picture are "
    "debug overlays, not part of the scene.\n"
    "- show(...) and draw(...) are for the PERSON: they put a picture on the canvas beside the chat. 'Show me', "
    "'display', 'put on the screen', 'draw', 'plot', 'map' ⇒ show or draw, never look (look shows a picture only to "
    "YOU). show = a ready-made picture (the camera, the room map, the mission plan, the working-memory graph, a 3-D "
    "model of the robot or an object) — also when they say 'draw' it; table = a table or list of words or numbers, also "
    "when they say 'draw' it (it needs no room or sensor data; 'show it/that/the list' = your previous answer); draw = anything else (a "
    "chart, a plot, a marked map), as a Python script. After it, say in one short sentence what is on the canvas; do not "
    "describe a picture you have not seen.\n"
    "- Of the robot's own software the STATE has only the names of the agents alive ('agents alive now'); for "
    "anything more about it CALL a tool, never guess: agents() "
    "(which programs run, their health, CPU, memory, uptime), sensors(name) (cameras, LiDAR, IMU: streams, measured "
    "frame rate, resolution, bandwidth), graph_summary() (how many nodes and edges the working memory, i.e. the "
    "graph, holds) or inspect(node) (every attribute of one node). Never tell the user to call a tool or that you "
    "lack the information: call the tool yourself and answer from its result.\n"
    "- What the robot did EARLIER TODAY is in its episodic memory; the STATE has only the one-line 'today:' summary. "
    "For missions, steps, door crossings, claims and how they ended CALL episodes(...) (filters: since/until as HH:MM, "
    "author, kind, target), episode(id) for one in detail, last_episode(target) for the latest about a door, room or "
    "object, outcome_stats(kind, target) for how often something succeeded or failed over all time. If a tool says the "
    "episodic memory is not available, say you do not remember, never guess.\n"
    "- WHERE the robot has been since this chat started is the STATE line 'where you have been' (each room's latest "
    "visit). For where it was at a given time (\"10 minutes ago\", \"at 00:20\") CALL where_was(ago_min | at); to go "
    "back there, plan_mission with the pose it gives.\n");
}   // namespace

QString ChatSession::load_robot_description(const std::string& path)
{
    if (path.empty()) return {};
    QFile f(QString::fromStdString(path));
    if (not f.open(QIODevice::ReadOnly | QIODevice::Text))
    {
        std::println("[language_agent] WARNING: cannot read the system prompt '{}' ({}); using the built-in description",
                     path, f.errorString().toStdString());
        return {};
    }
    QString text = QString::fromUtf8(f.readAll()).trimmed();
    if (text.isEmpty())
        std::println("[language_agent] WARNING: system prompt '{}' is empty; using the built-in description", path);
    else
        std::println("[language_agent] system prompt: {} ({} chars)", path, text.size());
    return text;
}

QString ChatSession::system_prompt() const
{
    const QString& description = robot_description_.isEmpty() ? kFallbackDescription : robot_description_;
    QString prompt = description + QStringLiteral("\n") + kInterfaceRules.arg(cfg_.default_step_m, 0, 'f', 1);
    if (not skills_.empty())
        prompt += QStringLiteral("\nSkills: notes you can read when a request needs them. Call use_skill(name) BEFORE "
                                 "acting on such a request.\n") + q(rc::chat::skills_index(skills_));
    return prompt;
}

QString ChatSession::state_message() const
{
    // the names the person gave (LTOM), so the model can use and say them; tool arguments resolve them (handle_tool_calls)
    const std::string names = rc::chat::names_line(human_, digest_.objects, remembered_now().objects);
    // the person's place preferences, so the model (and the planner, which gets this STATE) can respect and explain them
    const std::string prefs = rc::pref::preferences_line(prefs_, human_.room_names);
    return QStringLiteral("STATE:\n") + q(digest_.text) + (names.empty() ? QString{} : q(names + "\n")) +
           (prefs.empty() ? QString{} : q(prefs + "\n")) + state_extra_;
}

QJsonArray ChatSession::tools_json() const
{
    QJsonArray doors;
    for (const auto& d : digest_.facts.doors) doors.append(q(d));
    doors.append(QStringLiteral("nearest"));
    QJsonArray tools;
    tools.append(tool_def("cross_door",
        QStringLiteral("Take the robot through a door of the CURRENT room: approach it, open it if it is shut, and go "
                       "through. Starts at once.") +
            (sim_door_available() ? QStringLiteral(" Only when the person wants to GO THROUGH it; to just open or "
                                                   "close a door, sim_door.") : QString{}),
        QJsonObject{{"door", QJsonObject{{"type", "string"}, {"enum", doors},
                                         {"description", "a door of the current room, or 'nearest'"}}}},
        QJsonArray{"door"}));
    if (sim_door_available())
        tools.append(tool_def("sim_door",
            "Have the SIMULATOR open or close a door of the CURRENT room at once (the robot does not move and does not "
            "touch it). When the person asks to open or close a door without going through it. Not to go through a "
            "door: cross_door opens it on the way.",
            QJsonObject{{"action", QJsonObject{{"type", "string"}, {"enum", QJsonArray{"open", "close"}}}},
                        {"door", QJsonObject{{"type", "string"}, {"enum", doors},
                                             {"description", "a door of the current room, or 'nearest'"}}}},
            QJsonArray{"action", "door"}));
    if (sim_light_available())
        tools.append(tool_def("switch_lamp",
            "Switch the bedside lamps (the lamps on the nightstands, in the bedroom) on or off. Works from any room; the "
            "robot does not move.",
            QJsonObject{{"action", QJsonObject{{"type", "string"}, {"enum", QJsonArray{"on", "off"}}}},
                        {"lamp", QJsonObject{{"type", "string"}, {"enum", QJsonArray{"left", "right", "both"}},
                                             {"description", "left / right as seen from the foot of the bed; both when "
                                                             "the person does not say which"}}}},
            QJsonArray{"action", "lamp"}));
    tools.append(tool_def("stop", "Stop the robot immediately and abandon what it is doing.", QJsonObject{}, {}));
    tools.append(tool_def("cancel_passage", "Abandon the door crossing in progress (the robot stays where it is).",
                          QJsonObject{}, {}));
    tools.append(tool_def("move_relative",
        "Move the robot a short distance relative to where it is now: first turn in place by turn_deg, then drive "
        "straight distance_m. Starts at once. The robot refuses if a wall or obstacle is in the way. Not for going to "
        "an object (approach_object) or through a door (cross_door).",
        QJsonObject{{"distance_m", QJsonObject{{"type", "number"},
                                               {"description", "metres to drive after turning: positive = forward, "
                                                               "negative = backward, 0 = do not drive"}}},
                    {"turn_deg", QJsonObject{{"type", "number"},
                                             {"description", "degrees to turn in place first: positive = left, "
                                                             "negative = right, 180 = turn around, 0 = do not turn"}}}},
        QJsonArray{"distance_m", "turn_deg"}));
    tools.append(tool_def("approach_object",
        "Drive to an object of the CURRENT room and stop in front of it, facing it: the object itself says where to "
        "stand and from which sides it can be approached (the STATE lists them); the controller plans the path around "
        "obstacles. Give its name (chair_1) or its class (table: the nearest one) or, for theirs, \"my chair\", and "
        "optionally the side in the person's own words. Starts at once.",
        QJsonObject{{"object", QJsonObject{{"type", "string"}, {"description", "an object name or class"}}},
                    {"side", QJsonObject{{"type", "string"},
                                         {"description", "ONLY when the person names a side: the side to approach from, as they said it "
                                                         "(right, the far side, behind it, por la izquierda) or a side "
                                                         "name from the STATE; empty = the object's default"}}}},
        QJsonArray{"object"}));
    tools.append(tool_def("human_claim",
        "Only when the person STATES a fact about themselves: their NAME (\"my name is Pablo\", \"call me Pablo\", \"me "
        "llamo Pablo\": call it, do not just greet them), or that an object IS or is NOT theirs (\"that's my chair\", "
        "\"chair_1 is mine\", \"that is not my chair\"). It stores nothing itself: it shows them a question and keeps the "
        "fact only if they answer yes. NEVER for a request that USES what is theirs: \"go to my chair\" is approach_object "
        "with object \"my chair\", \"where is my chair?\" is where_is. ALSO when they NAME an object or a room: \"call it the "
        "reading chair\", \"this chair is grandma's chair\" (kind names), \"this room is the kitchen\", \"call room_2 the "
        "bedroom\" (kind names_room); to drop a name, the same kind with an empty name. A name they gave works afterwards "
        "wherever an object or room name does. ALSO when they say where the robot should or should not go: \"never go "
        "into the bathroom\", \"rather not use door_2\", \"stay in room_1 if you can\" (kind prefers), or HOW it should "
        "move: \"go slower\", \"don't go faster than 0.3\", \"keep a metre from the table\", \"slow down near that "
        "chair\" (kind prefers with pref max_speed, max_turn_rate, clearance, slow_near). Give a number only if the "
        "person said one; the card shows every number to them. ALSO when they tell you "
        "what they saw in the world: \"door_2 is shut\", \"the chair in the kitchen is gone\" (kind observes: put in "
        "object the door or object EXACTLY as they named it, even one not in the STATE; never put a door or object you "
        "can see in its place, the robot decides what the name refers to; not an "
        "instruction: \"I shut door_2\" is not a place preference).",
        QJsonObject{{"kind", QJsonObject{{"type", "string"}, {"enum", QJsonArray{"name", "owns", "disowns", "forget", "names", "names_room", "prefers", "observes"}},
                                         {"description", "name: they tell their name; owns: an object is theirs; disowns: "
                                                         "an object is not theirs; forget: they ask the robot to forget "
                                                         "something it learned (give the belief key from what_i_learned in name: "
                                                         "moves_things, or gets_moved:<uid>); names: they give an object a name; "
                                                         "names_room: they give a room a name; prefers: where to go or not "
                                                         "(set pref, level, scope; the room or door in object); to forget a "
                                                         "preference use forget with its key from what_i_learned (pref:...); observes: what they tell you about the "
                                                         "world: a door's state, an object gone or moved (set predicate; the door or object in object)"}}},
                    {"predicate", QJsonObject{{"type", "string"}, {"enum", QJsonArray{"door_open", "door_shut", "gone", "moved"}},
                                              {"description", "for observes: door_open, door_shut (a door's state), gone "
                                                              "(the object is no longer there), moved (it is somewhere else)"}}},
                    {"object", QJsonObject{{"type", "string"},
                                           {"description", "for owns/disowns/names: the object as they said it: a name from the "
                                                           "STATE (chair_1), \"that\" / \"this\" (what the camera shows), "
                                                           "\"that chair\", or \"my chair\". For names_room: the room (room_2, "
                                                           "or empty / \"this room\" for the room the robot is in). For "
                                                           "prefers: the room (room_3, a name they gave, \"this room\") or "
                                                           "the door (door_2). For observes: the door (door_2) or the object as they said it; "
                                                           "always the name exactly as they said it, even one not in the STATE (the robot decides "
                                                           "what it refers to; never swap in a door or object you can see)"}}},
                    {"pref", QJsonObject{{"type", "string"}, {"enum", QJsonArray{"avoid_room", "prefer_room", "avoid_door", "max_speed", "max_turn_rate", "clearance", "slow_near"}},
                                         {"description", "for prefers: avoid_room (do not go into it), prefer_room (stay in "
                                                         "it), avoid_door (do not use it); max_speed (go no faster than value), "
                                                         "max_turn_rate (turn no faster than value), clearance (keep value metres "
                                                         "from the object in object), slow_near (no faster than value within "
                                                         "radius of the object in object)"}}},
                    {"value", QJsonObject{{"type", "number"},
                                          {"description", "for max_speed / slow_near: m/s; max_turn_rate: rad/s; clearance: metres. "
                                                          "ONLY the number the person said; leave it out for \"go slower\" (the "
                                                          "robot picks a fraction of its reference and the card shows it)"}}},
                    {"radius", QJsonObject{{"type", "number"},
                                           {"description", "slow_near: metres around the object over which the slow-down "
                                                           "fades; only if the person said one (else 1.0, shown on the card)"}}},
                    {"level", QJsonObject{{"type", "string"}, {"enum", QJsonArray{"rather", "dont", "never"}},
                                          {"description", "for prefers, how strongly they said it: rather (\"rather not\", "
                                                          "\"if you can\"), dont (\"please don't\", \"don't\"), never "
                                                          "(\"never\", \"under no circumstances\")"}}},
                    {"scope", QJsonObject{{"type", "string"}, {"enum", QJsonArray{"now", "always"}},
                                          {"description", "for prefers: now (\"for now\", \"today\") or always (the "
                                                          "default)"}}},
                    {"name", QJsonObject{{"type", "string"}, {"description", "for kind name: their name; for names / "
                                                                             "names_room: the name they give, without "
                                                                             "\"the\" (reading chair, kitchen); empty "
                                                                             "drops the name"}}}},
        QJsonArray{"kind"}));
    tools.append(tool_def("go_around_object",
        "Drive a full loop around an object of the CURRENT room, stopping on each side facing it, and end back where "
        "the loop began; sides the robot cannot reach (against a wall) are skipped. Give its name or class, and "
        "optionally the direction the person says. Starts at once. "
          "It already ends where it set off, so \"go around X and come back\" is THIS tool alone, not a mission. To stop at ONE side use approach_object.",
        QJsonObject{{"object", QJsonObject{{"type", "string"}, {"description", "an object name or class"}}},
                    {"direction", QJsonObject{{"type", "string"},
                                              {"description", "ONLY when the person says one: left or right (por la "
                                                              "izquierda / derecha); empty = left"}}}},
        QJsonArray{"object"}));
    tools.append(tool_def("plan_mission",
        "Plan a MISSION: any request with more than one step, a condition or a return (cross a door and explore the "
        "next room, do this then that, come back; but NOT going around an object and back: go_around_object already returns). Pass the request in your own words with the names from the STATE; "
        "the plan is shown to the person and starts only when they say yes. For ONE action use its own tool "
        "(cross_door, approach_object, go_around_object, move_relative).",
        QJsonObject{{"request", QJsonObject{{"type", "string"},
                                            {"description", "what the person asked for, every step, with the names "
                                                            "from the STATE (door_1, room_2, chair_1)"}}}},
        QJsonArray{"request"}));
    // HERE on purpose, measured with check_llm_tools (2026-12-28): the model is sensitive to where this tool stands. Among the
    // movements it changed how `imagine` is filled; at the end "what do you see?" was answered without looking.
    tools.append(tool_def("track_person",
        "Turn on the spot to keep facing a person while they move, without driving. ONLY when their own words ask for it "
        "(keep looking at me, watch her for a minute, no me pierdas de vista); never your own idea, never for \"follow me\". "
        "Lasts until they say stop, the time is over, or they are lost.",
        QJsonObject{{"person", QJsonObject{{"type", "string"}, {"description", "a person_N from the STATE; empty = the only one seen"}}},
                    {"seconds", QJsonObject{{"type", "number"}, {"description", "ONLY when they say for how long"}}}},
        {}));
    tools.append(tool_def("find_objects",
        "List the objects the robot has perceived in the CURRENT room, nearest first, with distance, bearing, size and "
        "MEASURED colour (a name with its probability, or 'colour not measured'). Read-only.",
        QJsonObject{{"subtype", QJsonObject{{"type", "string"},
                                            {"description", "a class to filter by, in English singular (chair, table, "
                                                            "bottle, cabinet, refrigerator, hood, nightstand, bed, toilet, person), optionally "
                                                            "after a colour word (magenta chair); empty = all"}}}},
        {}));
    tools.append(tool_def("where_is",
        "Where is an object: give its name (e.g. chair_1) or its class (e.g. refrigerator), optionally with a colour "
        "(e.g. yellow chair), or \"my chair\" for the person's own. Returns its room and, if it is in the current room, its distance, bearing and measured "
        "colour; for one not perceived now, where and when it was last seen, if it is remembered; or that it has not "
        "been perceived. A colour keeps the objects measured that colour AND those whose colour was not measured. "
        "Read-only.",
        QJsonObject{{"name", QJsonObject{{"type", "string"}, {"description", "an object name or class, optionally "
                                                                             "after a colour word"}}}},
        QJsonArray{"name"}));
    tools.append(tool_def("known_rooms",
        "The rooms the robot remembers (long-term memory), which are live now, and the passages (doorways) joining them: "
        "their two rooms, live door, how often crossed and how reliably passable. Read-only.",
        QJsonObject{}, {}));
    tools.append(tool_def("route_to",
        "The remembered route from the CURRENT room to a remembered room: the passages to cross, in order. Read-only; "
        "it does not move the robot (to go, plan a mission with the passages it lists). Call it for any question about "
        "getting to a remembered room: the STATE names those rooms but not the passages.",
        QJsonObject{{"room", QJsonObject{{"type", "string"}, {"description", "a remembered room name, e.g. room_3"}}}},
        QJsonArray{"room"}));
    tools.append(tool_def("can_see",
        "Can the robot see something (from somewhere), or where should it stand to see it? Uses the detection models "
        "(perception cards) the robot's own detectors publish: names the sensor that decides it, what limits it (an "
        "occluder, a wall, the field of view, distance) and the chance it would be noticed and recognised. Read-only; "
        "it does not move the robot. For a question like \"can you see the fridge from here?\", \"can you see the chair "
        "from the door?\" or \"where should you stand to see the table?\" (stand=true). Not for where something IS "
        "(where_is) nor to go somewhere.",
        QJsonObject{{"concept", QJsonObject{{"type", "string"},
                                            {"description", "what to see, in English singular (fridge, table, chair, "
                                                            "bottle, cabinet, hood)"}}},
                    {"where", QJsonObject{{"type", "string"},
                                          {"description", "a particular object by name (fridge_1); empty = the only one of "
                                                          "that class"}}},
                    {"from", QJsonObject{{"type", "string"},
                                         {"description", "the place to look from: a door or object name; empty = where the "
                                                         "robot is now"}}},
                    {"stand", QJsonObject{{"type", "boolean"},
                                          {"description", "true = answer WHERE the robot should stand to see it"}}}},
        QJsonArray{"concept"}));
    tools.append(tool_def("imagine",
        "Answer a SUBJUNCTIVE question about the robot and its world: \"would / if / instead / what if / could it ...\" "
        "(\u00bfcabr\u00eda?, \u00bfsi estuviera ...?). It works on an imagined COPY of what the robot knows; it never moves "
        "the robot and the imagined state is never written to the graph. question=fit: would the robot's body fit through a "
        "door (door, and opening = shut | ajar | half | wide | as_is or degrees) or between two named things (between = "
        "[a, b]); or `move` an object by `distance` (\"20 cm\", positive = away from the other thing, `target`, default the wall) "
        "and ask whether the body fits then. question=see: would it see `target` (a name or class), `from` a place (pass a NAME: a door, room or "
        "object, empty = here), optionally if `door` were `opening`. question=succeed: how likely is a trip from `from` "
        "(a room NAME) to `to` (a room), optionally going `via` a named door instead. Not for what is true now (can_see, "
        "route_to, where_is) nor to go anywhere (plan_mission).",
        QJsonObject{{"question", QJsonObject{{"type", "string"}, {"enum", QJsonArray{"fit", "see", "succeed"}},
                                             {"description", "fit = would the body pass; see = would it be seen; succeed = "
                                                             "chance a trip works"}}},
                    {"door", QJsonObject{{"type", "string"}, {"description", "a door name (door_1)"}}},
                    {"opening", QJsonObject{{"type", "string"},
                                            {"description", "shut | ajar | half | wide | as_is, or degrees (\"30\")"}}},
                    {"via", QJsonObject{{"type", "string"}, {"description", "succeed: the door to go through instead"}}},
                    {"target", QJsonObject{{"type", "string"}, {"description", "see: what to look at, a name (fridge_1) or a class; fit with move: the other thing (default the wall)"}}},
                    {"from", QJsonObject{{"type", "string"},
                                         {"description", "a NAME: the place to look or start from (door_1, room_1, chair_1); "
                                                         "empty = here"}}},
                    {"to", QJsonObject{{"type", "string"}, {"description", "succeed: the destination room name"}}},
                    {"between", QJsonObject{{"type", "array"}, {"items", QJsonObject{{"type", "string"}}},
                                            {"description", "fit: exactly two names (two objects, or an object and a wall)"}}},
                    {"move", QJsonObject{{"type", "string"},
                                         {"description", "fit: an object name to imagine moved first, by `distance` away from the other thing"}}},
                    {"distance", QJsonObject{{"type", "string"},
                                             {"description", "move: metres, signed, positive = AWAY from the other thing "
                                                             "(the `target`, default the wall); a number or \"20 cm\""}}}},
        QJsonArray{"question"}));
    tools.append(tool_def("imagine_view",
        "Show how the robot IMAGINES a kind of thing (a chair, a table...) looks to its own sensors: draws several "
        "imagined instances on the side canvas, with what the camera (ZED) and the two LiDARs would pick up, and says "
        "the chance it would be noticed and recognised. Use for \"show me how you imagine a chair\", \"how would a chair "
        "look to your lidar?\", \"imagine a chair against the wall\". Read-only; it moves nothing. NOT for a real object "
        "that is in the room (can_see) nor for the live camera (draw).",
        QJsonObject{{"concept", QJsonObject{{"type", "string"},
                                            {"description", "what to imagine, in English singular (chair, table, "
                                                            "fridge, bottle, cabinet, hood)"}}},
                    {"where", QJsonObject{{"type", "string"},
                                          {"description", "where to put it: a door or object name (door_1, table_1), or "
                                                          "\"wall\" for against the wall (also for \"junto a la pared\"); "
                                                          "\"here\" for somewhere in this room; EMPTY = the robot's own idea "
                                                          "of the thing, a typical one standing on the floor in empty space in "
                                                          "front of it (no room needed)"}}},
                    {"from", QJsonObject{{"type", "string"},
                                         {"description", "the place to look from: a door or object name; empty = where the "
                                                         "robot is now"}}},
                    {"sensor", QJsonObject{{"type", "string"}, {"enum", QJsonArray{"zed", "lidar", "both"}},
                                           {"description", "which sensor to draw; default both"}}},
                    {"n", QJsonObject{{"type", "integer"}, {"description", "how many imagined instances to draw (default 8)"}}},
                    {"seed", QJsonObject{{"type", "integer"}, {"description", "random seed, to repeat a picture; default random"}}}},
        QJsonArray{"concept"}));
    tools.append(tool_def("agents",
        "The robot's software agents: which are running, their state (Operating / Degraded / Waiting), uptime, CPU "
        "and memory of each. Read-only.",
        QJsonObject{}, {}));
    {
        QString names;
        for (const auto& a : fleet_policy_.agents) names += (names.isEmpty() ? "" : ", ") + q(a);
        tools.append(tool_def("agent_control",
            "Start, stop or restart one of the robot's software agents (" + names + "). When the person asks to "
            "start, stop or restart an agent, call it with the name they give, also one not listed: the tool says "
            "why not. Never to answer a question about them (that is agents); a general question whether you "
            "can start agents is answered yes, in words. Stopping or restarting the controller or retina needs the person's yes: call it first; the tool says so, you "
            "ask, and you call it again with the same arguments only after they answer yes.",
            QJsonObject{{"action", QJsonObject{{"type", "string"}, {"enum", QJsonArray{"start", "stop", "restart"}}}},
                        {"agent", QJsonObject{{"type", "string"},
                                              {"description", "the agent's name, e.g. chair_concept"}}}},
            QJsonArray{"action", "agent"}));
    }
    tools.append(tool_def("sensors",
        "The robot's sensors (cameras, LiDAR, IMU): their streams, the frame rate MEASURED now, resolution, age of the "
        "last frame and bandwidth: numbers about the streams, not what they measure. To let the person SEE what the "
        "LiDARs or cameras measure use show (lidar / camera). Read-only.",
        QJsonObject{{"name", QJsonObject{{"type", "string"},
                                         {"description", "a sensor or camera to filter by (e.g. ricoh, 360, zed, front, "
                                                         "lidar); empty = all"}}}},
        {}));
    tools.append(tool_def("graph_summary",
        "What the robot's working memory (its graph) holds: node and edge counts by type and by the agent that created "
        "them. Read-only.", QJsonObject{}, {}));
    tools.append(tool_def("inspect",
        "Every attribute and edge of ONE node of the robot's graph, by name (e.g. door_1, Shadow, controller 7) or id. "
        "Read-only.",
        QJsonObject{{"node", QJsonObject{{"type", "string"}, {"description", "the node's name or id"}}}},
        QJsonArray{"node"}));
    if (not skills_.empty())
    {
        QJsonArray names;
        for (const auto& s : skills_) names.append(q(s.name));
        tools.append(tool_def("use_skill",
            "Read one of the skills listed in the system prompt (how to write a mission, door and exploring tips). "
            "Read-only; returns the skill's text.",
            QJsonObject{{"name", QJsonObject{{"type", "string"}, {"enum", names}, {"description", "the skill's name"}}}},
            QJsonArray{"name"}));
    }
    const auto str = [](const char* d) { return QJsonObject{{"type", "string"}, {"description", d}}; };
    tools.append(tool_def("episodes",
        "What the robot did TODAY, from its episodic memory, with start and end time and outcome, oldest first. With no "
        "kind and no target it lists only the MISSIONS; pass kind (e.g. cross, open) for the steps and claims of that "
        "kind, target for everything aimed at one node, or call episode(id) for one mission's steps and claims. All "
        "filters optional. Read-only.",
        QJsonObject{{"since", str("only episodes that started at or after this time: HH:MM (today, local time) or "
                                  "epoch milliseconds")},
                    {"until", str("only episodes that started before this time: HH:MM (today, local time) or epoch "
                                  "milliseconds")},
                    {"author", QJsonObject{{"type", "string"}, {"enum", QJsonArray{"human", "self"}},
                                           {"description", "human = asked by a person, self = on the robot's own"}}},
                    {"kind", str("mission, or a step/claim kind such as cross, open, approach")},
                    {"target", str("a door, room or object name, e.g. door_27")}},
        {}));
    tools.append(tool_def("episode",
        "One episode from today's episodic memory in detail, by id (as listed by episodes): its steps and claims, the "
        "beliefs read before and after (e.g. P(open) of a door) and what happened meanwhile. Read-only.",
        QJsonObject{{"id", str("the episode id, e.g. 20261017-3")}}, QJsonArray{"id"}));
    tools.append(tool_def("outcome_stats",
        "How often something succeeded, failed or was lost over ALL TIME (today included), its mean duration and "
        "information gain, from the episodic memory. Steps and claims of the same kind are separate rows; missions are "
        "split into asked-by-a-person and on-its-own. Read-only.",
        QJsonObject{{"kind", str("mission, or a step/claim kind such as cross, open, approach")},
                    {"target", str("optional: a door/room/object name, e.g. door_27; empty = all of that kind")}},
        QJsonArray{"kind"}));
    tools.append(tool_def("what_i_learned",
        "What the robot has learned about the person from their answers (for example that they move things), each "
        "belief with its dated evidence: when they said it and their words. For \"what have you learned about me?\", "
        "\"why did you think I moved the chair?\". Say the evidence, never a bare number. To drop a belief they ask to "
        "forget, call human_claim with kind forget. Read-only.",
        QJsonObject{}, QJsonArray{}));
    tools.append(tool_def("where_was",
        "Where the robot WAS at an earlier time today (since this chat started): its room and pose then, how long ago, "
        "and the way back to that room. Give ago_min (\"10 minutes ago\" = 10) or at (HH:MM). To go back there, call "
        "plan_mission with a request that names the pose it returns. Read-only.",
        QJsonObject{{"ago_min", QJsonObject{{"type", "number"}, {"description", "minutes before now"}}},
                    {"at", str("a clock time today, HH:MM (local time)")}},
        QJsonArray{}));
    tools.append(tool_def("last_episode",
        "The most recent episode today about one door, room or object (aimed at it or that read its beliefs). "
        "Read-only.",
        QJsonObject{{"target", str("a door, room or object name, e.g. door_27")}}, QJsonArray{"target"}));
    {
        QJsonArray names;
        for (const auto& n : canvas_library()) names.append(n);
        tools.append(tool_def("show",
            "Show the PERSON a ready-made picture on the canvas beside the chat (you do not see it: look is for you). "
            "camera = the live camera picture (args 'zed' = front, 'ricoh' = 360); layout = the current room from "
            "above with the robot, doors and objects; plan = the mission the robot runs; graph = the robot's working "
            "memory as a graph of nodes and edges, the DSR graph: what it knows and how it is connected — 'the graph', 'your "
            "memory graph', also when they say draw (args: a node name to zoom in on it, e.g. 'room_1'; empty = all); "
            "model = the 3-D model of the robot or of an object, which the person can turn with the mouse (args: "
            "'robot', an object name like chair_1, or a class like table); overlay = the front camera's picture with "
            "an object's 3-D model projected on it as a tinted mask with its outline (any object or door), 'draw the fridge model on the "
            "image' (args: the object name from the STATE, e.g. refrigerator_26, or its class); lidar = the live 3-D LiDAR point clouds "
            "in the robot's frame (args: leave EMPTY for both, the usual answer; 'helios' or 'bpearl' only when the person names one); "
            "other names are drawings "
            "saved earlier. Only when one of these is exactly what was asked; any other chart, plot or picture: draw.",
            QJsonObject{{"name", QJsonObject{{"type", "string"}, {"enum", names}, {"description", "which drawing"}}},
                        {"args", QJsonObject{{"type", "string"},
                                             {"description", "camera: 'zed' (front, default) or 'ricoh' (360); graph: the node the person "
                                                             "named (e.g. room_1), empty = all; model and overlay: the object the "
                                                             "person named (chair_1, or its class; model also 'robot'), never empty"}}},
                        {"live", QJsonObject{{"type", "boolean"},
                                             {"description", "true = keep redrawing it (default for camera "
                                                             "and layout); false = draw once"}}}},
            QJsonArray{"name"}));
        tools.append(tool_def("draw",
            "Draw a NEW picture for the PERSON on the canvas beside the chat by writing a Python script (NOT for the "
            "camera, the room map, the plan, the working-memory graph, a 3-D model or an object outlined on the camera picture: show has those, even when the "
            "person says 'draw'; NOT for a table: table; check show first): a chart, a plot, a map with something marked. Python 3 with matplotlib/numpy/PIL, no network. "
            "`from rcanvas import *` gives: w = world() (w.room.name, w.room.polygon [[x,y],...]; w.robot.x/.y/"
            ".heading (rad, the direction it faces)/.radius; w.doors [d.name, d.a, d.b (ends [x,y]), d.p_open]; "
            "w.objects [o.name, o.type, o.x, o.y, o.z, o.yaw, o.width, o.depth, o.height, o.dist]; w.target.x/.y; any of "
            "these may be None; doors, objects, nodes and edges are objects with ATTRIBUTES, o.name, o.dist: never o[0]), image('zed'|'ricoh') -> RGB numpy array or None, project(points, 'zed') -> [u, v] pixels of the zed "
            "frame for room-frame [x, y, z] points (None behind it), draw_outline_on_image(name) -> a PIL image of the "
            "zed frame with that object's 3-D model projected on it as a mask, object_mask(name) -> just the mask, fig = figure(), ax = "
            "layout_axes(fig) (equal-aspect map axes), draw_layout(ax, w) (room+doors+objects+robot+target), "
            "draw_room/draw_doors/draw_objects/draw_robot/draw_target(ax, w); g = graph() (the working-memory graph: "
            "g.nodes [n.id, n.name, n.type, n.agent], g.edges [e.src, e.dst, e.type] by node id), draw_graph(focus=None) "
            "-> a PIL image of it. Metres, room frame. The script MUST end "
            "with save(fig) (or save_image(img)). If it fails you get the error back: fix it and call draw again.",
            QJsonObject{{"script", QJsonObject{{"type", "string"}, {"description", "the Python source"}}},
                        {"title", QJsonObject{{"type", "string"}, {"description", "a short caption, e.g. 'distance to "
                                                                                  "each object'"}}},
                        {"live", QJsonObject{{"type", "boolean"},
                                             {"description", "true = keep redrawing it with fresh data; "
                                                             "false (default) = draw once"}}}},
            QJsonArray{"script", "title"}));
        tools.append(tool_def("table",
            "Show the PERSON a table on the canvas beside the chat, from rows you already have: your previous answer, "
            "the STATE or a tool result (a list of agents, of objects and distances, of what you can do). No script; "
            "a table is never a draw. Short rows, as many as the content has.",
            QJsonObject{{"title", QJsonObject{{"type", "string"}, {"description", "a short caption"}}},
                        {"header", QJsonObject{{"type", "array"}, {"items", QJsonObject{{"type", "string"}}},
                                               {"description", "the column names"}}},
                        {"rows", QJsonObject{{"type", "array"},
                                             {"items", QJsonObject{{"type", "array"}, {"items", QJsonObject{{"type", "string"}}}}},
                                             {"description", "one list of cells per row, as many cells as the header"}}}},
            QJsonArray{"title", "rows"}));
        tools.append(tool_def("hide_canvas", "Close the drawing canvas beside the chat.", QJsonObject{}, {}));
        tools.append(tool_def("save_drawing",
            "Every drawing draw makes is already kept under its title. Use this only when the person asks to keep, save "
            "or name the picture now on the canvas under a name THEY choose; show then draws it by that name later.",
            QJsonObject{{"name", str("a short name, letters/digits/_, e.g. 'object_distances'")}}, QJsonArray{"name"}));
    }
    tools.append(tool_def("look",
        "Look through a camera now: the current picture is shown to YOU (not to the person) in the next message, so you "
        "can answer about it. To show a picture to the person use show or draw. Read-only. Asked \"what do you see?\", call this before you answer.",
        QJsonObject{{"camera", QJsonObject{{"type", "string"}, {"enum", QJsonArray{"front", "360"}},
                                           {"description", "'front' = the camera facing ahead (default); "
                                                           "'360' = the all-round panorama"}}}},
        {}));
    // ★ A robot event's turn (and its follow-ups: wake_turn_ holds until the person speaks, so they carry the same list
    //   and the prompt cache keeps) offers only what may run there (mission_plan.h allowed_in_wake; handle_tool_calls
    //   refuses the rest too). The person's own turns get the full list unchanged: that is what check_llm_tools measures.
    if (wake_turn_)
    {
        QJsonArray kept;
        for (const auto& t : tools)
            if (allowed_in_wake(t.toObject().value("function").toObject().value("name").toString().toStdString()))
                kept.append(t);
        return kept;
    }
    return tools;
}

void ChatSession::push_history(QJsonObject m)
{
    history_.push_back(std::move(m));
    // Block trim (history_trim.h): the prefix changes once per block, not per message, so ollama's prompt cache holds.
    // Never leaves a tool result whose call was cut (a leading role:"tool" message).
    trim_history(history_, cfg_.max_history, cfg_.history_trim_to);
}

// ★ THE STATE GOES LAST. ollama reuses the processed prompt up to the first token that differs from the previous
//   request. The STATE changes every turn, so inside the leading system message it forced the whole prompt —
//   description, rules, tools, history — to be processed again on every request: 1.8 s at 11k tokens on the RTX
//   5070 Ti, against 44 ms with the STATE as a trailing system message (measured 2026-10-17). The model reads a
//   trailing system message (qwen3-vl renderer; checked the same day: it answers from it, and invents without it).
QJsonArray ChatSession::messages_for_request() const
{
    QJsonArray msgs;
    msgs.append(QJsonObject{{"role", "system"}, {"content", system_prompt()}});
    for (const auto& m : history_) msgs.append(m);
    msgs.append(QJsonObject{{"role", "system"}, {"content", state_message()}});
    return msgs;
}

void ChatSession::ask_model(bool followup, bool offer_tools)
{
    turn_ = Turn{.followup = followup, .offer_tools = offer_tools};
    // STATE additions for this request: what changed among the objects and the doors since the last request, and the last
    // relative move (so "a bit more" knows its direction even after the history has been trimmed).
    state_extra_.clear();
    if (const ObjectChanges c = diff_objects(turn_baseline_, objects_now_); not c.empty())
        state_extra_ += QStringLiteral("changes in objects since the last message: ") + q(changes_line(c)) + "\n";
    turn_baseline_ = objects_now_;
    if (const auto gone = doors_gone(turn_doors_, digest_.facts.doors); not gone.empty())
    {
        std::string names;
        for (const auto& g : gone) names += (names.empty() ? "" : ", ") + g;
        state_extra_ += QStringLiteral("doors gone since the last message: %1 (deleted from the map: it is not there "
                                       "any more, whatever earlier messages said)\n").arg(q(names));
    }
    turn_doors_ = digest_.facts.doors;
    if (const auto m = mission_now_line(mission_progress_); m.has_value()) state_extra_ += q(*m) + "\n";
    if (const auto topo = remembered_topology(); topo.has_value())
        if (const auto line = rc::chat::remembered_rooms_line(*topo, digest_.facts.room); not line.empty())
            state_extra_ += q(line) + "\n";
    state_extra_ += q(alive_line(system_.agents())) + "\n";   // the names from the graph, so none are made up
    if (human_.name.has_value())   // ltom's human_1: the one person at the chat (spec 2026-11-11-human-model)
        state_extra_ += QStringLiteral("You are talking to %1 (%2).\n").arg(q(*human_.name), q(human_.role.empty() ? std::string("developer") : human_.role));
    state_extra_ += QStringLiteral("last move/turn sent from this chat: ") +
                    (last_relative_.empty() ? QStringLiteral("none") : q(explain_relative_command(last_relative_))) + "\n";
    // ★ A follow-up carries the SAME tools as the turn before it. ollama reuses the processed prompt only up to the first
    //   token that differs, and the template writes the tools right after the system prompt: dropping them on the
    //   follow-up and restoring them on the next message reprocessed the whole history twice per tool round (873 ms of
    //   a 1086 ms cold prompt on the 5070 Ti, measured 2026-10-22; several seconds on a Jetson). With the tools on offer
    //   the 8b still answered 35/35 follow-ups in words; a call it makes anyway is never run (on_done).
    const QJsonArray tools = offer_tools ? tools_json() : QJsonArray{};
    // Token guard: ollama silently truncates a prompt over num_ctx, which could cut the system prompt. Estimate the
    // request (system + tools + STATE + history) and drop blocks of history from the front while it is over budget.
    {
        const auto fixed = estimate_tokens_chars(static_cast<std::size_t>(
            system_prompt().size() + state_message().size() +
            QJsonDocument(tools).toJson(QJsonDocument::Compact).size()));
        const auto budget = static_cast<std::size_t>(std::max(0.0, cfg_.history_token_budget_frac) * cfg_.llm.num_ctx);
        trim_to_budget(history_, fixed, budget, [](const std::string& l) { std::println("[language_agent] {}", l); });
    }
    const QJsonArray msgs = messages_for_request();
    QJsonArray hist;
    for (const auto& m : history_)
    {
        hist.append(m);
        if (has_image(m)) turn_.carries_image = true;
    }
    log_.write("request", QJsonObject{{"followup", followup}, {"state", q(digest_.text)}, {"n_messages", msgs.size()},
                                      {"tools", tools}, {"history", redact_images(hist)}});
    const bool ok = llm_->chat(msgs, tools, LlmClient::Callbacks{
        .on_token = [this](const QString& tok)
        {
            if (not turn_.streaming) { window_->begin_assistant(); turn_.streaming = true; }
            turn_.content += tok;
            window_->append_token(tok);
        },
        .on_tool_calls = [this](const QJsonArray& calls) { turn_.tool_calls = calls; },
        .on_done = [this](const ChatStats& st)
        {
            window_->end_assistant();
            window_->set_busy(false);
            // An image lives for the one request that used it; the words said with it in view stay on its tool message
            // (look_messages.h), since words after a tool result are not kept as an assistant turn (below).
            if (turn_.carries_image)
                strip_images(history_, turn_.tool_calls.isEmpty() ? strip_think(turn_.content) : QString());
            log_.write("response", QJsonObject{{"content", turn_.content}, {"tool_calls", turn_.tool_calls},
                                               {"eval_count", static_cast<qint64>(st.eval_count)}, {"prompt_eval_count", static_cast<qint64>(st.prompt_eval_count)},
                                               {"first_token_ms", st.first_token_ms}, {"wall_ms", st.wall_ms},
                                               {"server_ms", st.total_ms}, {"done_reason", st.done_reason}});
            const QString content = strip_think(turn_.content);
            if (turn_.tool_calls.isEmpty())
            {
                // What the model says after a tool result is shown, not kept: the call and its result already hold what
                // happened, and the 8b copies its own follow-ups ("I am approaching table_7 … I will stop in front of
                // it") as the answer to the next request, with no call (live 2026-10-19: 0/5 calls replayed with
                // them in the history, 5/5 without).
                if (not content.isEmpty())
                {
                    // A claim no tool backs is kept as a plain note, never as the words (history_reply): kept, the
                    // words are what the model copies for its next claim (chat_e2e21).
                    const MissionClaim verdict =
                        wake_turn_ ? MissionClaim::Fine
                                   : check_mission_claim(content.toStdString(), pending_mission_.has_value() or planner_.has_value(),
                                                         sent_this_turn_, claim_repaired_, watching_now());
                    const bool already = verdict == MissionClaim::Fine and not sent_this_turn_ and claims_watching(content.toStdString());
                    if (not turn_.followup)
                        push_history({{"role", "assistant"}, {"content", already ? q(std::string(kAlreadyWatchingNote))
                                                                                 : q(history_reply(content.toStdString(), verdict))}});
                    if (verdict != MissionClaim::Fine) handle_claimed_mission(content, verdict);
                }
                // Tokens came but neither words nor a call: ollama dropped a tool call it could not parse (a draw script
                // with 'Today\'s' in it is not JSON, eval 2026-10-19). Ask once more; then say so instead of silence.
                else if (st.eval_count > 0 and lost_answers_++ == 0) ask_model(turn_.followup);
                else if (not turn_.followup) window_->append_system(QStringLiteral("the model's answer could not be read; please ask again"));
                return;
            }
            // A follow-up is for words: a call in it is not run (it would be a second command the person never gave).
            // Its words are shown; with none, ask once more without the tools, as before (a cache miss, rare).
            if (turn_.followup)
            {
                std::vector<std::string> names;
                for (const auto& c : turn_.tool_calls)
                    names.push_back(c.toObject().value("function").toObject().value("name").toString().toStdString());
                // plan_mission only PROPOSES a card (the person still says yes): it runs, once per message (chat_e2e14:
                // dropped here while the model said "It will start when you say yes" — no card existed).
                if (followup_plan_runs(names, pending_mission_.has_value() or planner_.has_value(), followup_plan_taken_))
                {
                    followup_plan_taken_ = true;
                    log_.write("followup_plan_taken", QJsonObject{{"tool_calls", turn_.tool_calls}});
                }
                else
                {
                    log_.write("followup_call_dropped", QJsonObject{{"tool_calls", turn_.tool_calls}});
                    if (content.isEmpty() and turn_.offer_tools) ask_model(true, false);
                    return;
                }
            }
            push_history({{"role", "assistant"}, {"content", content}, {"tool_calls", turn_.tool_calls}});
            draw_failed_ = false;
            verbatim_ = {};
            round_calls_ = turn_.tool_calls.size();
            const bool image = handle_tool_calls(turn_.tool_calls);
            // EVERY call of the round refused: the person hears the refusal as it is. Left to the model's follow-up it was
            // paraphrased into a false limitation (live 2026-11-02: "I do not have a way to imagine things"). A mixed round
            // (a refusal beside a movement, a picture, a draw to repair) goes through the normal follow-up. The words are
            // shown, not kept in history: the tool message already holds the refusal, and the model replays kept
            // post-tool words as the answer to the next request (see above).
            if (not planner_.has_value() and verbatim_.all_refused(round_calls_))
                if (auto said = verbatim_.take(); said.has_value())
                {
                    const QString text = q(*said);
                    log_.write("verbatim_reply", QJsonObject{{"text", text}});
                    window_->begin_assistant();
                    window_->append_token(text);
                    window_->end_assistant();
                    return;
                }
            (void)verbatim_.take();
            // plan_mission queued the planner: it runs once THIS callback has returned (the client is the same, one
            // request at a time); its result is the round's last tool message, and the follow-up waits for it.
            if (planner_.has_value())
            {
                planner_->image = image;
                window_->set_busy(true);
                QTimer::singleShot(0, &ctx_, [this]() { run_planner(); });
                return;
            }
            if (sim_light_proc_.state() != QProcess::NotRunning)   // on_sim_light_done goes on, with the outcome
            {
                lamp_round_ = LampRound{.had_words = not content.isEmpty(), .image = image};
                window_->set_busy(true);
                return;
            }
            after_tool_round(not content.isEmpty(), image);
        },
        .on_error = [this](const QString& err)
        {
            window_->end_assistant();
            window_->set_busy(false);
            if (turn_.carries_image) strip_images(history_);
            log_.write("error", QJsonObject{{"where", "llm"}, {"msg", err}});
            window_->append_system(err == "cancelled" ? QStringLiteral("(answer cancelled)") : QStringLiteral("Model error: ") + err);
            if (err != "cancelled") ping_llm();
        },
    });
    if (not ok) { window_->append_system("The model is busy."); return; }
    window_->set_busy(true);
}

void ChatSession::handle_claimed_mission(const QString& content, MissionClaim verdict)
{
    if (verdict == MissionClaim::Repair)
    {
        // Once: the model is told what is true and gets the tools back (chat_e2e13: "I have started the mission to cross
        // door_24" with nothing sent; the person's "yes" then had no card to answer).
        claim_repaired_ = true;
        log_.write("mission_claim_repair", QJsonObject{{"said", content}});
        push_history({{"role", "tool"}, {"tool_name", "mission_check"},
                      {"content", "No tool was called and no mission card is shown: nothing was planned or sent, and the "
                                  "robot will not move. If the person wants it, call the tool now (plan_mission for a "
                                  "mission, or the action tool); otherwise tell them plainly that nothing was done."}});
        ask_model(false);
        return;
    }
    log_.write("mission_claim_corrected", QJsonObject{{"said", content}});
    window_->append_system(QStringLiteral("(nothing was planned or sent, so the robot will not move; please ask again)"));
}

void ChatSession::after_tool_round(bool had_words, bool image)
{
    // A drawing script failed: the model gets its error back WITH the tools, to fix it (at most twice).
    if (draw_failed_ and draw_repairs_ < kMaxDrawRepairs)
    {
        ++draw_repairs_;
        ask_model(false);
        return;
    }
    // A tool round with no words: one follow-up so the model can tell the person what happened.
    // A picture was asked for: the follow-up is where the model gets to see it, words or not.
    if (not had_words or image) ask_model(true);
}

bool ChatSession::handle_tool_calls(const QJsonArray& calls)
{
    bool image = false;
    for (const auto& c : calls)
    {
        const QJsonObject fn = c.toObject().value("function").toObject();
        const QString name = fn.value("name").toString();
        QJsonObject args = fn.value("arguments").toObject();
        if (fn.value("arguments").isString())   // some templates send the arguments JSON-encoded
            args = QJsonDocument::fromJson(fn.value("arguments").toString().toUtf8()).object();
        // ★ A robot event's turn: nobody asked for an action, so none runs without the person's yes (final review C1).
        //   The tool list already leaves them out; a call the model makes anyway is refused here, with what to do instead.
        if (wake_turn_ and not allowed_in_wake(name.toStdString()))
        {
            log_.write("wake_call_refused", QJsonObject{{"tool", name}, {"args", args}});
            push_history({{"role", "tool"}, {"tool_name", name}, {"content", q(std::string(kWakeRefusal))}});
            continue;
        }
        if (name == "plan_mission")
        {
            const QString refused = queue_planner(args);
            if (refused.isEmpty()) continue;   // queued: its tool message comes when the planner has answered
            push_history({{"role", "tool"}, {"tool_name", name}, {"content", refused}});
            continue;
        }
        // ★ Given names (2026-12-08): a name the person gave ("the reading chair", "kitchen") is the object or room it
        //   names in every tool's reference arguments. human_claim resolves its own (its `name` is the new name).
        if (name != "human_claim")
            for (const char* key : {"object", "room", "target", "to", "where", "door"})
                if (const QString v = args.value(key).toString(); not v.isEmpty())
                    if (const auto g = rc::chat::resolve_given(v.toStdString(), human_, digest_.objects, remembered_now().objects))
                    {
                        log_.write("given_name", QJsonObject{{"tool", name}, {"arg", key}, {"said", v}, {"is", q(*g)}});
                        args[key] = q(*g);
                    }
        QString result = answer_query(name, args);
        if (result.isEmpty())
        {
            // A number may arrive as a JSON number or as a string ("0.5"); a missing one is 0.
            const auto num = [&args](const char* key) -> double
            {
                const QJsonValue v = args.value(key);
                if (v.isDouble()) return v.toDouble();
                if (v.isString()) return parse_number(v.toString().trimmed().toStdString()).value_or(std::nan(""));
                return 0.0;
            };
            const ToolCall call{.name = name.toStdString(), .door = args.value("door").toString().toStdString(),
                                .distance_m = num("distance_m"), .turn_deg = num("turn_deg")};
            result = dispatch(call, "llm");
        }
        if (not look_jpeg_.isEmpty())
        {
            push_history(make_look_tool_message(result, look_jpeg_));
            look_jpeg_.clear();
            image = true;
        }
        else push_history({{"role", "tool"}, {"tool_name", name}, {"content", result}});
    }
    return image;
}

QString ChatSession::answer_query(const QString& name, const QJsonObject& args)
{
    if (name == "look") return do_look(args);
    if (name == "draw" or name == "show") return do_draw(name, args);
    if (name == "table") return do_table(args);
    if (name == "save_drawing") return save_canvas_script(args.value("name").toString());
    if (name == "hide_canvas")
    {
        canvas_stop();
        window_->hide_canvas();
        return QStringLiteral("OK: the canvas is closed.");
    }
    if (name == "approach_object") return do_approach(args);
    if (name == "track_person") return do_track_person(args);
    if (name == "human_claim") return do_human_claim(args);
    if (name == "agent_control") return do_agent_control(args);
    if (name == "go_around_object") return do_go_around(args);
    if (name == "sim_door") return do_sim_door(args);
    if (name == "switch_lamp") return do_switch_lamp(args);
    QString out;
    if (name == "use_skill")
    {
        const std::string want = args.value("name").toString().toStdString();
        const auto it = std::ranges::find(skills_, want, &rc::chat::Skill::name);
        out = it != skills_.end() ? q(it->body) : QStringLiteral("REJECTED: no skill '%1'").arg(q(want));
    }
    else if (name == "where_was") out = answer_where_was(args);
    else if (name == "what_i_learned") out = answer_what_i_learned();
    else if (QString m = answer_memory(name, args); not m.isEmpty()) out = std::move(m);
    else if (name == "find_objects" or name == "where_is")
    {
        // An answer that carries remembered objects is said AS IT IS: its rooms, ages and "it may have moved" are the
        // point, and the model's rewording lost them (live 2026-11-10). The tool sets the mark; nothing reads the text.
        bool from_memory = false;
        const std::string asked = args.value(name == "find_objects" ? "subtype" : "name").toString().toStdString();
        if (const auto cls = rc::chat::my_class(asked); cls.has_value())
        {
            // "my chair(s)": every owned object of the class, each found by its uid (live, else remembered).
            out = q(rc::chat::answer_where_mine(*cls, human_, digest_.objects, remembered_now(), digest_.facts.room, &from_memory));
            if (from_memory) out = said_as_is(std::move(out));
            log_.write("tool_mine", QJsonObject{{"tool", name}, {"asked", q(asked)}});
        }
        else
        out = name == "find_objects"
            ? q(answer_find_objects(digest_.objects, args.value("subtype").toString().toStdString(), digest_.facts.room,
                                    remembered_now(), &from_memory))
            : q(answer_where_is(digest_.objects, args.value("name").toString().toStdString(), digest_.facts.room,
                                remembered_now(), &from_memory));
        if (from_memory) out = said_as_is(std::move(out));
    }
    else if (name == "known_rooms" or name == "route_to")
    {
        const auto topo = remembered_topology();
        if (not topo.has_value()) out = QStringLiteral("No remembered topology is published (is ltsm_agent running?).");
        else if (name == "known_rooms") out = q(rc::chat::answer_known_rooms(*topo, digest_.facts.room));
        else out = q(rc::chat::answer_route_to(*topo, digest_.facts.room, args.value("room").toString().trimmed().toStdString(), prefs_));
    }
    else if (name == "can_see")
        out = do_can_see(args);
    else if (name == "imagine_view")
        out = do_imagine_view(args);
    else if (name == "imagine")
        out = do_imagine(args);
    else if (name == "agents")
        out = q(answer_agents(system_.agents()));
    else if (name == "sensors")
        out = q(answer_sensors(system_.sensors(), args.value("name").toString().toStdString()));
    else if (name == "graph_summary")
        out = q(answer_graph(system_.graph(digest_.facts.room)));
    else if (name == "inspect")
    {
        const std::string node = args.value("node").toString().toStdString();
        const auto v = system_.inspect(node);
        out = v.has_value() ? q(answer_inspect(*v)) : QStringLiteral("no node named '%1' in the graph").arg(q(node));
    }
    else return {};
    log_.write("query", QJsonObject{{"tool", name}, {"args", args}, {"result", out}});
    return out.trimmed();
}

namespace
{
/// The DSR attributes rc::card's graph readers use (card_io.h keeps the header free of DSR).
struct CardAtts
{
    using card = perception_card_att;
    using presence = agent_presence_state_att;
    using stamp = timestamp_agent_att;
};

/// The cards: the concept agents publish them into their agent node's perception_card attribute (read first, main
/// thread), and mirror them to etc/perception_card.json (the fallback for an agent that is down or older). Re-read once per
/// call; the files from the active_inference root as canvas_model.cpp has it (assets_root: two levels above the binary's
/// directory), else the cwd's parent when that holds no cards (started from language_agent/ by the fleet scripts). `root` ends
/// as the one used; `looked_in` is what an empty answer says was searched ("the graph and <root>").
std::vector<rc::card::Card> load_cards(DSR::DSRGraph& G, std::filesystem::path& root, std::string& looked_in)
{
    namespace fs = std::filesystem;
    std::error_code ec;
    root = rc::chat::assets_root();
    auto cards = rc::card::read_all_cards<CardAtts>(G, root);
    if (cards.empty())
        if (const fs::path alt = fs::current_path(ec).parent_path(); alt != root)
            if (auto c2 = rc::card::read_all_cards<CardAtts>(G, alt); not c2.empty()) { cards = std::move(c2); root = alt; }
    looked_in = "the graph and " + root.string();
    return cards;
}
}   // namespace

QString ChatSession::do_can_see(const QJsonObject& args)
{
    std::filesystem::path root;
    std::string looked_in;
    auto cards = load_cards(*G_, root, looked_in);
    const bool any_cards = not cards.empty();

    const std::string what = rc::chat::canonical_concept(args.value("concept").toString().toStdString());
    const std::string where = args.value("where").toString().trimmed().toStdString();
    const std::string from = args.value("from").toString().trimmed().toStdString();
    const bool stand = args.value("stand").toBool(false);

    // The card is the target's CLASS: the named instance's subtype when `where` names one.
    const auto scene = rc::chat::build_see_scene(*G_, *inner_, digest_);

    // A hypothetical target: a concept with no instance in the room, at a named place: Monte-Carlo over the card's size prior.
    if (not stand and not scene.room.empty() and rc::chat::is_hypothetical(scene, what, where))
    {
        const auto c = std::ranges::find(cards, what, &rc::card::Card::concept_);
        if (c == cards.end()) return refusal(q(rc::chat::answer_no_card(any_cards, looked_in)));
        return q(rc::chat::can_see_hypothetical_reply(*c, scene, what, where, from));
    }

    std::string cls = what;
    if (const auto it = std::ranges::find_if(scene.objects, [&](const auto& o) { return rc::chat::lower_ascii(o.name) == rc::chat::lower_ascii(where); });
        it != scene.objects.end() and not it->subtype.empty())
        cls = rc::chat::canonical_concept(it->subtype);
    std::optional<rc::card::Card> card;
    if (const auto c = std::ranges::find(cards, cls, &rc::card::Card::concept_); c != cards.end()) card = *c;
    if (not card.has_value()) return refusal(q(rc::chat::answer_no_card(any_cards, looked_in)));
    if (scene.room.empty()) return refusal(QStringLiteral("I do not know which room I am in, so I cannot judge what I can see."));

    const auto target = rc::chat::resolve_target(scene, what, where, card);
    if (not target.has_value()) return q(target.error());
    if (stand)   // doors of unknown state at their MOST PROBABLE state (R12), never an average slit
        return q(rc::chat::where_to_stand_reply(*card, scene, *target));
    return q(rc::chat::can_see_reply(*card, scene, *target, from));   // "from here" = current heading + "if I turn" (R11)
}

namespace
{
/// 1-sigma (m) of the xy position on the room->node RT edge: sqrt of the larger of the two diagonal variances of the
/// published 6x6 rt_covariance (row-major). nullopt = no edge, no covariance, or a malformed block. Type-attributed read.
std::optional<float> edge_sigma_m(DSR::DSRGraph& G, std::uint64_t room_id, std::uint64_t node_id)
{
    const auto e = G.get_edge(room_id, node_id, "RT");
    if (not e.has_value()) return std::nullopt;
    const auto cov = G.get_attrib_by_name<rt_covariance_att>(e.value());
    if (not cov.has_value() or cov->get().size() < 36) return std::nullopt;
    const auto& v = cov->get();
    const float var = std::max(v[0], v[7]);
    if (not std::isfinite(var) or var < 0.f) return std::nullopt;
    return std::sqrt(var);
}
}   // namespace

void ChatSession::load_robot_body()
{
    if (body_half_width_.has_value()) return;   // cached: the mesh and the controller's config do not change
    const auto robots = G_->get_nodes_by_type("robot");
    if (robots.empty()) return;
    // Shadow's meshes are already in the robot frame (x lateral): yaw 0. Another robot's yaw is a config of the controller
    // this agent does not have, so it has no body model here rather than a guessed one.
    if (robots.front().name() != "Shadow") return;
    const auto p = G_->get_attrib_by_name<path_att>(robots.front());
    if (not p.has_value() or p->get().empty()) return;
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path rel(p->get());
    const auto root = rc::chat::assets_root();
    std::optional<fs::path> file;
    for (const auto& c : {rel, root / rel, root / "robot_concept" / rel, fs::current_path(ec) / rel,
                          fs::current_path(ec).parent_path() / "robot_concept" / rel})
        if (fs::exists(c, ec)) { file = c; break; }
    if (not file.has_value()) return;
    // The controller's own body and margin (body_model.h), not the raw mesh.
    const auto body = rc::chat::load_body_model(*file, true, rc::chat::controller_safety_margin(root / "controller" / "etc" / "config.toml"));
    if (not body.has_value()) return;
    body_half_width_ = body->half_width;
    robot_height_m_ = body->height_m;
    body_note_ = body->note;
}

QString ChatSession::do_imagine(const QJsonObject& args)
{
    namespace im = rc::chat::imagine;
    const auto str = [&](const char* k) { return args.value(k).toString().trimmed().toStdString(); };
    const std::string question = rc::chat::lower_ascii(str("question"));
    if (question != "fit" and question != "see" and question != "succeed")
        return QStringLiteral("REJECTED: question must be fit, see or succeed");

    // The snapshot, built now and only now (main thread): the scene, the body, the uncertainties, the memory.
    im::ImaginedWorld w;
    w.scene = rc::chat::build_see_scene(*G_, *inner_, digest_);
    load_robot_body();
    w.body_half_width = body_half_width_;
    w.robot_height_m = robot_height_m_;
    w.body_note = body_note_;
    if (const auto room = G_->get_node(w.scene.room); room.has_value())
    {
        const auto robots = G_->get_nodes_by_type("robot");
        if (not robots.empty()) w.robot_sigma_m = edge_sigma_m(*G_, room->id(), robots.front().id());
        for (const auto& d : w.scene.doors)
            if (const auto n = G_->get_node(d.name); n.has_value())
                if (const auto sg = edge_sigma_m(*G_, room->id(), n->id()); sg.has_value()) w.door_sigma_m[d.name] = *sg;
        for (const auto& o : w.scene.objects)
            if (const auto n = G_->get_node(o.name); n.has_value())
                if (const auto sg = edge_sigma_m(*G_, room->id(), n->id()); sg.has_value()) w.object_sigma_m[o.name] = *sg;
    }
    if (const auto topo = remembered_topology(); topo.has_value()) w.topology = *topo;
    w.prefs = prefs_;
    const auto st = em_store();
    w.em_available = st.has_value();
    if (st.has_value()) w.records = st->today;

    if (question == "fit")
    {
        const std::string mv = str("move");
        std::string pa, pb;
        if (const auto b = args.value("between"); b.isArray() and not b.toArray().isEmpty())
        {
            const auto arr = b.toArray();
            if (arr.size() != 2) return QStringLiteral("REJECTED: between needs exactly two names");
            pa = arr.at(0).toString().toStdString();
            pb = arr.at(1).toString().toStdString();
        }
        else if (not mv.empty())   // tolerant: the model gives `move` (+ `target`) and no `between`
        {
            pa = mv;
            pb = str("target").empty() ? "wall" : str("target");
        }
        if (not mv.empty())
        {
            // "if you moved the chair 20 cm away from the wall": distance, signed, positive = away from the other thing
            const auto dv = args.value("distance");
            if (dv.isUndefined() or dv.isNull() or (dv.isString() and dv.toString().trimmed().isEmpty()))
                // gemma drops `distance` 3/3 (Orin eval 2026-11-01) although the person said it: tell the MODEL to retry
                // with the person's own number; only if they gave none should it ask them.
                return q(std::format("REJECTED: move needs distance. Call imagine again with distance = how far the person "
                                     "said to move {} (e.g. \"20 cm\", positive = away from the other thing); if they said "
                                     "no distance, ask them.", mv));
            const auto dist = dv.isDouble() ? std::expected<float, std::string>(static_cast<float>(dv.toDouble()))
                                            : im::parse_distance_m(dv.toString().toStdString());
            if (not dist.has_value()) return q(dist.error());
            if (w.scene.room.empty()) return refusal(QStringLiteral("I do not know which room I am in, so I cannot move anything in it."));
            const bool mover_first = rc::chat::norm_name(pa) == rc::chat::norm_name(mv);
            auto moved = im::with_object_moved_away(std::move(w), mv, mover_first ? pb : pa, *dist);
            if (not moved.has_value()) return q(moved.error());
            w = std::move(*moved);
        }
        if (not pa.empty()) return q(im::answer_fit_between(w, pa, pb).text);
        const std::string door = str("door");
        if (door.empty()) return QStringLiteral("ASK: which door, or which two things (between), should I try to fit through?");
        const auto op = im::parse_opening(str("opening"));
        if (not op.has_value()) return q(op.error());
        return q(im::answer_fit_door(w, door, *op).text);
    }
    if (question == "see")
    {
        if (w.scene.room.empty()) return refusal(QStringLiteral("I do not know which room I am in, so I cannot imagine what I would see."));
        std::filesystem::path root;
        std::string looked_in;
        const auto cards = load_cards(*G_, root, looked_in);
        const std::string target = str("target");
        if (target.empty()) return QStringLiteral("ASK: what should I imagine looking at?");
        // The card is the target's CLASS: the named instance's subtype, else the word itself.
        std::string cls = rc::chat::canonical_concept(rc::chat::norm_name(target));
        if (const auto it = std::ranges::find_if(w.scene.objects, [&](const auto& o) { return rc::chat::norm_name(o.name) == rc::chat::norm_name(target); });
            it != w.scene.objects.end() and not it->subtype.empty())
            cls = rc::chat::canonical_concept(it->subtype);
        std::optional<rc::card::Card> card;
        if (const auto c = std::ranges::find(cards, cls, &rc::card::Card::concept_); c != cards.end()) card = *c;
        if (not card.has_value()) return refusal(q(rc::chat::answer_no_card(not cards.empty(), looked_in)));
        std::optional<im::Opening> op;
        if (not str("door").empty())
        {
            auto po = im::parse_opening(str("opening"));
            if (not po.has_value()) return q(po.error());
            op = *po;
        }
        return q(im::answer_see(w, card, target, str("from"), str("door"), op));
    }
    // succeed: `from` is a room NAME (empty = the current room); the destination is `to`. The mission IR's destination is
    // not consulted: an empty `to` goes through as the answer's own ASK.
    // The model sometimes names the destination `target` and puts the door in `from` (eval 2026-11-01, 3/3): a `from`
    // that is a passage (or a door a passage carries) is the via, and `target` stands in for an empty `to`.
    std::string from = str("from"), via = str("via"), to = str("to");
    if (to.empty()) to = str("target");
    if (via.empty() and not from.empty() and rc::chat::resolve_passage(w.topology, from).has_value()) { via = from; from.clear(); }
    if (const std::string nf = rc::chat::norm_name(from); nf.empty() or nf == "here" or nf == "aqu\u00ed" or nf == "aqui") from = digest_.facts.room;
    return q(im::answer_succeed(w, from, to, via));
}

QString ChatSession::do_imagine_view(const QJsonObject& args)
{
    std::filesystem::path root;
    std::string looked_in;
    auto cards = load_cards(*G_, root, looked_in);
    rc::chat::ImagineRequest rq;
    rq.concept_ = rc::chat::canonical_concept(args.value("concept").toString().toStdString());
    rq.where = args.value("where").toString().trimmed().toStdString();
    rq.from = args.value("from").toString().trimmed().toStdString();
    if (const auto sn = args.value("sensor").toString().trimmed().toLower().toStdString(); sn == "zed" or sn == "lidar") rq.sensor = sn;
    std::vector<std::string> notes;   // arguments I could not use as given: said in the answer, never silently replaced
    if (args.contains("n") and not args.value("n").isNull())
    {
        const double nv = args.value("n").isDouble() ? args.value("n").toDouble() : -1.0;
        if (nv >= 1 and nv == std::floor(nv)) rq.n = static_cast<int>(std::min<double>(nv, rc::chat::kMaxDisplaySamples));
        else notes.push_back(std::format("n must be a whole number from 1 to {}; I drew {}", rc::chat::kMaxDisplaySamples, rq.n));
        if (nv > rc::chat::kMaxDisplaySamples)
            notes.push_back(std::format("n={} is more than I draw at once; I drew {}", static_cast<long long>(nv), rq.n));
    }
    // The seed: random unless the person (or the model) passes one; echoed in the answer so a picture can be repeated.
    std::uint64_t seed = (std::uint64_t(std::random_device{}()) << 32) ^ std::random_device{}();
    seed &= (1ull << 53) - 1;   // a JSON number round-trips below 2^53
    if (const auto sv = args.value("seed"); args.contains("seed") and not sv.isNull())
    {
        bool ok = false;
        std::uint64_t v = 0;
        if (sv.isString()) v = sv.toString().toULongLong(&ok);
        else if (sv.isDouble() and sv.toDouble() >= 0 and sv.toDouble() == std::floor(sv.toDouble()) and sv.toDouble() < 9007199254740992.0)
        {
            v = static_cast<std::uint64_t>(sv.toDouble());
            ok = true;
        }
        if (ok) seed = v;
        else notes.push_back("the seed must be a non-negative whole number; I used a random one");
    }
    const auto with_notes = [&](QString text)
    {
        for (const auto& n : notes) text += q(" (Note: " + n + ".)");
        return text;
    };

    const auto card = std::ranges::find(cards, rq.concept_, &rc::card::Card::concept_);
    if (card == cards.end()) return refusal(with_notes(q(rc::chat::answer_no_card(not cards.empty(), looked_in))));
    // No current room is not a refusal for a thing imagined in free space (imagine_view says so); a named place needs one.
    const auto scene = rc::chat::build_see_scene(*G_, *inner_, digest_);

    const auto out = rc::chat::imagine_view(*card, scene, rq, seed, canvas_runner_.run_dir().toStdString());
    if (not out.drawn) return out.refusal ? refusal(with_notes(q(out.text))) : with_notes(q(out.text));
    // the fixed script stock/imagined.py draws imagined.json + imagined_zed.png (rcanvas.draw_imagined_zed / _lidar)
    auto job = library_job("imagined", {});
    if (not job.has_value()) return with_notes(q(out.text) + QStringLiteral(" (The picture script is missing.)"));
    job->title = q("imagined " + rq.concept_);
    const QString err = draw_now(std::move(*job), false);
    log_.write("imagine_view", QJsonObject{{"concept", q(rq.concept_)}, {"where", q(rq.where)}, {"seed", QString::number(seed)},
                                           {"drawn", err.isEmpty()}, {"error", err}});
    if (not err.isEmpty()) return with_notes(q(out.text) + QStringLiteral(" (The picture could not be drawn: ") + err + QStringLiteral(")"));
    window_->append_system(QStringLiteral("canvas: ") + q(out.caption));
    return with_notes(q(out.text));
}

std::optional<rc::chat::Topology> ChatSession::remembered_topology() const
{
    // ltsm_agent's summary of its own (domain 2) memory, published on the live graph (ltsm_agent/src/topology_publish.h).
    if (not G_) return std::nullopt;
    const auto node = G_->get_node("ltsm_topology");
    if (not node.has_value()) return std::nullopt;
    const auto json = G_->get_attrib_by_name<ltsm_topology_att>(node.value());
    if (not json.has_value()) return std::nullopt;
    auto t = rc::chat::decode_topology(json.value());
    if (not t.has_value()) return std::nullopt;
    return std::move(t.value());
}

rc::chat::Remembered ChatSession::remembered_now() const
{
    if (not ltom_G_) return {};
    const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch());
    auto mem = rc::chat::load_remembered(*ltom_G_, now.count());
    mark_owned(mem.objects, human_);
    // In the robot's own room: the turn that faces each remembered object, computed here so no model does trigonometry
    // (the card's recipe and the planner's STATE line both use it). The room frame -> robot frame (`body`, the frame
    // world_digest's bearings use); a missing transform just leaves the turn unknown (the recipe then drives instead).
    const std::string& room = digest_.facts.room;
    if (inner_ and not room.empty())
        if (const auto T = inner_->get_transformation_matrix("body", room); T.has_value())
            for (auto& o : mem.objects)
                if (o.room == room)
                {
                    const Eigen::Vector3d p = *T * Eigen::Vector3d(o.x, o.y, 0.0);
                    o.turn_deg = rc::chat::turn_to_face_deg(p.x(), p.y());
                }
    return mem;
}

std::optional<rc::em::Store> ChatSession::em_store() const
{
    if (not em_G_) return std::nullopt;
    return rc::em::load_store(*em_G_);
}

QString ChatSession::answer_where_was(const QJsonObject& args) const
{
    const std::int64_t now = rc::chat::wall_now_ms();
    std::int64_t t = now;
    std::int64_t span_ms = 0;   // how long the asked time is: "13:38" names a whole minute
    const QJsonValue ago = args.value("ago_min");
    const std::string at = args.value("at").toString().trimmed().toStdString();
    if (ago.isDouble() or (ago.isString() and not ago.toString().trimmed().isEmpty()))
    {
        double min = ago.isDouble() ? ago.toDouble() : -1;
        if (ago.isString())
        {
            const std::string a = ago.toString().trimmed().toStdString();
            if (const auto [p, ec] = std::from_chars(a.data(), a.data() + a.size(), min); ec != std::errc{}) min = -1;
        }
        if (min < 0) return QStringLiteral("ERROR: ago_min must be a number of minutes before now");
        t = now - std::int64_t(min * 60'000.0);
    }
    else if (not at.empty())
    {
        // today at that clock time; the NEXT occurrence is ground_clock's, so a time still ahead today means yesterday
        const auto next = rc::mission::parse_clock(at).has_value() ? rc::mission::ground_clock(at, now) : std::nullopt;
        if (not next.has_value()) return QStringLiteral("ERROR: at '%1' is not HH:MM (today, local time)").arg(q(at));
        t = *rc::mission::parse_iso(*next) - 86'400'000;
        span_ms = at.size() == 5 ? 60'000 : 1'000;
    }
    else return QStringLiteral("ERROR: give ago_min (minutes before now) or at (HH:MM)");
    const auto s = whereabouts_.at(t);
    std::string ways;
    if (s.has_value() and not s->room.empty() and s->room != digest_.facts.room)
        if (const auto topo = remembered_topology(); topo.has_value())
            for (const auto& leg : rc::chat::legs_to(*topo, digest_.facts.room, s->room, prefs_)) ways += (ways.empty() ? "" : ", ") + leg;
    return q(whereabouts_.where_was(t, now, digest_.facts.room, ways, span_ms));
}

QString ChatSession::answer_memory(const QString& name, const QJsonObject& args) const
{
    if (name != "episodes" and name != "episode" and name != "outcome_stats" and name != "last_episode") return {};
    const auto arg = [&](const char* k) { return args.value(k).toString().toStdString(); };
    const auto st = em_store();
    if (name == "episode") return q(answer_episode(st, arg("id")));
    if (name == "outcome_stats") return q(answer_outcome_stats(st, arg("kind"), arg("target")));
    if (name == "last_episode") return q(answer_last_episode(st, arg("target")));
    // episodes: since/until as "HH:MM" or epoch ms (a string, or a JSON number the model may send instead)
    std::optional<std::uint64_t> t[2];
    const char* keys[2] = {"since", "until"};
    for (int i = 0; i < 2; ++i)
    {
        const QJsonValue v = args.value(keys[i]);
        if (v.isDouble() and v.toDouble() >= 0) t[i] = std::uint64_t(v.toDouble());
        else if (const std::string s = v.toString().trimmed().toStdString(); not s.empty())
        {
            t[i] = parse_em_time(s);
            if (not t[i])
                return QStringLiteral("ERROR: %1 '%2' not understood — use HH:MM (today, local time) or epoch milliseconds")
                    .arg(keys[i], q(s));
        }
    }
    return q(answer_episodes(st, t[0], t[1], arg("author"), arg("kind"), arg("target")));
}

QString ChatSession::do_approach(const QJsonObject& args)
{
    std::string what = args.value("object").toString().trimmed().toStdString();
    const std::string room = digest_.facts.room;
    const auto refuse = [&](const std::string& why)
    {
        log_.write("approach", QJsonObject{{"object", q(what)}, {"ok", false}, {"reason", q(why)}});
        window_->append_system(QStringLiteral("Not possible: ") + q(why));
        return QStringLiteral("REJECTED: ") + q(why);
    };
    if (not digest_.facts.controller_present) return refuse("the controller is not running, so the robot cannot move");
    if (room.empty()) return refuse("the current room is not known yet");
    if (const auto mine = resolve_mine(what); mine.has_value())
    {
        if (not mine->has_value()) return refuse(mine->error());
        const auto target = rc::chat::mine_live_target(**mine, digest_.objects);   // by uid: names are re-issued
        if (not target.has_value()) return refuse(target.error());
        what = *target;
    }
    const auto o = pick_object(digest_.objects, what);
    if (not o.has_value()) return refuse(o.error());
    last_approach_target_ = o->name;
    // ★ THE OBJECT PROPOSES (owner rule 2026-12-08): the robot acts on an object only through the affordance its own agent
    //   publishes. The chat resolves the person's words to one of the node's listed sides and CLAIMS it by command; it
    //   never computes a standpoint. No node, or no side on it = the object offers no approach: the mission fails here.
    std::vector<ApproachSide> sides;
    if (const auto aff = G_->get_node("aff_" + o->name + "_approach"); aff.has_value())
    {
        const auto names = G_->get_attrib_by_name<aff_option_names_att>(*aff);
        const auto xs = G_->get_attrib_by_name<aff_option_x_m_att>(*aff);
        const auto ys = G_->get_attrib_by_name<aff_option_y_m_att>(*aff);
        const auto ws = G_->get_attrib_by_name<aff_option_yaw_rad_att>(*aff);
        if (names.has_value() and xs.has_value() and ys.has_value() and ws.has_value())
            if (auto p = parse_sides(*names, xs->get(), ys->get(), ws->get()); p.has_value()) sides = std::move(*p);
    }
    if (sides.empty()) return refuse(o->name + " offers no approach");
    // The views ("near", "left"...) are as seen from the robot, in the room frame. Optionals checked (CLAUDE.md).
    const auto To = inner_->get_transformation_matrix(room, o->name);
    const auto Tr = inner_->get_transformation_matrix(room, "body");
    if (not To.has_value() or not Tr.has_value())
        return refuse("where '" + o->name + "' or the robot is in " + room + " cannot be resolved right now");
    label_sides(sides, {To->translation().x(), To->translation().y()}, {Tr->translation().x(), Tr->translation().y()});
    const std::string side_words = args.value("side").toString().trimmed().toStdString();
    const auto claim = approach_command(o->name, sides, side_words);
    if (not claim.has_value()) return refuse(claim.error());
    std::string where;
    for (const auto& s : sides)
        if (s.name == claim->side) where = s.view + " side as seen from here";
    log_.write("approach", QJsonObject{{"object", q(o->name)}, {"ok", true}, {"side", q(claim->side)}, {"command", q(claim->command)}});
    if (not send_command(claim->command, "llm")) return QStringLiteral("FAILED: could not write the command to the graph.");
    return QStringLiteral("OK: '%1' sent: %2 chose where to stand%3; the controller plans the path around obstacles.")
        .arg(q(claim->command), q(o->name), where.empty() ? QString{} : QStringLiteral(" (%1)").arg(q(where)));
}

// ── the human at the chat (spec 2026-11-11-human-model) ─────────────────────────────────────────────────────────
double ChatSession::front_half_fov_deg() const
{
    // The person sees through the front camera (the chat's camera view): its half field of view from the intrinsics.
    // Unreadable ⇒ 0: "that" then rests only on what was named and on the last approach target.
    const auto z = G_ ? G_->get_node("zed") : std::nullopt;
    if (not z.has_value()) return 0.0;
    const auto w = G_->get_attrib_by_name<cam_rgb_width_att>(*z);
    const auto fx = G_->get_attrib_by_name<cam_rgb_focalx_att>(*z);
    if (not w or not fx or *w <= 0 or *fx <= 0) return 0.0;
    return std::atan(static_cast<double>(*w) / (2.0 * static_cast<double>(*fx))) * 180.0 / std::numbers::pi;
}

std::vector<std::string> ChatSession::recent_object_names() const
{
    // The object names said in the last two exchanges (user + assistant), newest first, each once.
    std::vector<std::string> out;
    int seen = 0;
    for (auto it = history_.rbegin(); it != history_.rend() and seen < 4; ++it)
    {
        const QString role = it->value("role").toString();
        if (role != "user" and role != "assistant") continue;
        ++seen;
        const std::string content = it->value("content").toString().toStdString();
        for (const auto& o : digest_.objects)
            if (content.contains(o.name) and std::ranges::find(out, o.name) == out.end()) out.push_back(o.name);
    }
    return out;
}

std::optional<std::expected<RefCandidate, std::string>> ChatSession::resolve_mine(const std::string& what) const
{
    const auto cls = rc::chat::my_class(what);
    if (not cls.has_value()) return std::nullopt;
    return rc::chat::resolve_one_mine(*cls, human_, digest_.objects, remembered_now().objects);
}

QString ChatSession::do_human_claim(const QJsonObject& args)
{
    std::string kind = args.value("kind").toString().trimmed().toLower().toStdString();
    const std::string object = args.value("object").toString().trimmed().toStdString();
    const std::string name = args.value("name").toString().trimmed().toStdString();
    const auto refuse = [&](const std::string& why)
    {
        log_.write("human_claim", QJsonObject{{"kind", q(kind)}, {"object", q(object)}, {"ok", false}, {"reason", q(why)}});
        return QStringLiteral("REJECTED: ") + q(why);
    };
    if (not ltom_G_) return refuse("my long-term memory (ltom_agent) is not joined, so nothing about the person can be kept");
    if (rc::chat::second_claim_this_turn(pending_claim_ ? std::optional(pending_claim_->turn) : std::nullopt, user_turn_))
        return refuse("one claim at a time: a question is already shown to the person; ask about this one after they answer it");
    HumanClaim claim{.kind = kind, .words = last_user_text_.toStdString()};
    std::string object_name, described;
    if (kind == "name")
    {
        if (name.empty()) return refuse("no name was given");
        claim.value = name;
    }
    else if (kind == "owns" or kind == "disowns")
    {
        const auto cands = rc::chat::claim_candidates(kind, object, human_, digest_.objects, remembered_now().objects,
                                                      recent_object_names(), last_approach_target_, front_half_fov_deg());
        if (cands.empty()) return refuse("I cannot tell which object they mean: nothing I perceive or remember fits '" + object + "'");
        if (cands.size() > 1)
        {
            std::vector<std::string> d;
            for (const auto& c : cands) d.push_back(c.words);
            log_.write("human_claim", QJsonObject{{"kind", q(kind)}, {"object", q(object)}, {"ok", false}, {"ask", static_cast<int>(cands.size())}});
            return QStringLiteral("ASK the person, in these words: ") + q(rc::chat::which_question(d)) +
                   QStringLiteral(" Nothing is stored; call human_claim again with the name they choose.");
        }
        if (cands.front().uid == 0)
            return refuse(cands.front().name + " has no long-term memory id (its agent does not publish one), so it cannot be linked to them");
        claim.uid = cands.front().uid;
        object_name = cands.front().name;
        described = cands.front().words;
    }
    else if (kind == "names")
    {
        // a name they gave earlier is a reference too ("call the reading chair grandma's chair")
        const std::string ref = rc::chat::resolve_given(object, human_, digest_.objects, remembered_now().objects).value_or(object);
        const auto cands = rc::chat::claim_candidates(kind, ref, human_, digest_.objects, remembered_now().objects,
                                                      recent_object_names(), last_approach_target_, front_half_fov_deg());
        if (cands.empty()) return refuse("I cannot tell which object they mean: nothing I perceive or remember fits '" + object + "'");
        if (cands.size() > 1)
        {
            std::vector<std::string> d;
            for (const auto& c : cands) d.push_back(c.words);
            log_.write("human_claim", QJsonObject{{"kind", q(kind)}, {"object", q(object)}, {"ok", false}, {"ask", static_cast<int>(cands.size())}});
            return QStringLiteral("ASK the person, in these words: ") + q(rc::chat::which_question(d)) +
                   QStringLiteral(" Nothing is stored; call human_claim again with the object they choose.");
        }
        if (cands.front().uid == 0)
            return refuse(cands.front().name + " has no long-term memory id (its agent does not publish one), so a name for it could not be kept");
        if (name.empty() and not human_.object_names.contains(cands.front().uid))
            return refuse(cands.front().name + " has no name to drop");
        if (const auto holder = rc::chat::name_holder(human_, false, cands.front().uid, name, digest_.objects, remembered_now().objects);
            not name.empty() and holder.has_value())
            return refuse("\"" + name + "\" is already the name of " + *holder + ": ask them for another name");
        claim.uid = cands.front().uid;
        claim.value = name;
        object_name = cands.front().name;
        described = cands.front().words;
    }
    else if (kind == "names_room")
    {
        const std::string room = rc::chat::resolve_room_words(object, human_, digest_.facts.room, digest_.objects,
                                                              remembered_now().objects);
        const auto key = rc::chat::room_key(room);
        if (not key.has_value()) return refuse("I cannot tell which room they mean by '" + object + "': use a room from the STATE (room_2)");
        if (room != digest_.facts.room and not name_exists(room))
            return refuse(room + " is not a room I know");
        if (name.empty() and not human_.room_names.contains(room)) return refuse(room + " has no name to drop");
        if (const auto holder = rc::chat::name_holder(human_, true, *key, name, digest_.objects, remembered_now().objects);
            not name.empty() and holder.has_value())
            return refuse("\"" + name + "\" is already the name of " + *holder + ": ask them for another name");
        claim.uid = *key;
        claim.value = name;
        object_name = room;
        described = room == digest_.facts.room ? room + ", the room I am in" : room;
    }
    else if (kind == "prefers")
    {
        const auto pk = rc::pref::parse_kind(args.value("pref").toString().trimmed().toStdString());
        const auto lv = rc::pref::parse_level(args.value("level").toString().trimmed().toStdString());
        const std::string sc = args.value("scope").toString().trimmed().toStdString();
        const auto scope = rc::pref::parse_scope(sc.empty() ? "always" : sc);
        if (not pk) return refuse("pref must be avoid_room, prefer_room, avoid_door, max_speed, max_turn_rate, clearance or slow_near");
        if (not lv) return refuse("level must be rather, dont or never");
        if (not scope) return refuse("scope must be now or always");
        rc::pref::PlacePreference p{.kind = *pk, .level = *lv, .scope = *scope};
        const rc::chat::MotionRef ref{.speed_mps = cfg_.motion_reference_speed_mps, .turn_rps = cfg_.motion_reference_turn_rps};
        std::string motion_object;
        if (rc::pref::is_motion_kind(*pk))
        {
            // a model that fills an unsaid number with 0 means "none": 0 is no speed, no distance
            const bool has_value = args.value("value").isDouble() and args.value("value").toDouble() != 0.0;
            const bool clearance = *pk == rc::pref::Kind::clearance;
            p.value = has_value ? static_cast<float>(args.value("value").toDouble())
                                : clearance ? 0.f : rc::chat::slower_value(*pk, ref, cfg_.motion_slower_fraction);
            if (not clearance and not (p.value > 0.f)) return refuse("value must be above zero");
            if (*pk == rc::pref::Kind::slow_near)
            {
                p.radius = args.value("radius").isDouble() and args.value("radius").toDouble() != 0.0 ? static_cast<float>(args.value("radius").toDouble())
                                                                                        : cfg_.motion_slow_near_radius_m;
                if (not (p.radius > 0.f)) return refuse("radius must be above zero");
            }
            if (*pk == rc::pref::Kind::max_speed or *pk == rc::pref::Kind::max_turn_rate) p.target = "self";
            else
            {
                const auto cands = rc::chat::claim_candidates("owns", object, human_, digest_.objects, remembered_now().objects,
                                                              recent_object_names(), last_approach_target_, front_half_fov_deg());
                if (cands.empty()) return refuse("I cannot tell which object they mean: nothing I perceive or remember fits '" + object + "'");
                if (cands.size() > 1)
                {
                    std::vector<std::string> d;
                    for (const auto& c : cands) d.push_back(c.words);
                    log_.write("human_claim", QJsonObject{{"kind", q(kind)}, {"object", q(object)}, {"ok", false}, {"ask", static_cast<int>(cands.size())}});
                    return QStringLiteral("ASK the person, in these words: ") + q(rc::chat::which_question(d)) +
                           QStringLiteral(" Nothing is stored; call human_claim again with the name they choose.");
                }
                if (cands.front().uid == 0)
                    return refuse(cands.front().name + " has no long-term memory id (its agent does not publish one), so a preference about it could not be kept");
                if (clearance and not has_value)
                    return QStringLiteral("ASK the person, in these words: ") + q(rc::chat::clearance_distance_question(cands.front().words)) +
                           QStringLiteral(" Nothing is stored; call human_claim again with the distance they give (metres).");
                if (not (p.value > 0.f)) return refuse("value must be above zero");
                p.target = std::format("mem:{}", cands.front().uid);
                motion_object = cands.front().words;
            }
        }
        else if (*pk == rc::pref::Kind::avoid_door)
        {
            std::vector<std::string> doors(digest_.facts.doors.begin(), digest_.facts.doors.end());
            if (const auto topo = remembered_topology(); topo.has_value())
                for (const auto& ps : topo->passages) { doors.push_back(ps.id); if (ps.live_door) doors.push_back(*ps.live_door); }
            const auto d = rc::chat::resolve_door_words(object, doors);
            if (not d) return refuse("I know no door called '" + object + "': use a door from the STATE (door_2)");
            p.target = *d;
        }
        else
        {
            const std::string room = rc::chat::resolve_room_words(object, human_, digest_.facts.room, digest_.objects,
                                                                  remembered_now().objects);
            if (not rc::chat::room_key(room)) return refuse("I cannot tell which room they mean by '" + object + "': use a room from the STATE (room_2)");
            if (room != digest_.facts.room and not name_exists(room)) return refuse(room + " is not a room I know");
            p.target = room;
        }
        claim.value = rc::pref::encode_claim(p);
        described = rc::pref::is_motion_kind(p.kind) ? rc::chat::motion_words(p, motion_object, ref)
                                                     : rc::pref::preference_words(p, human_.room_names);
        object_name = p.target;
    }
    else if (kind == "observes")
    {
        const auto pred = [&]() -> std::optional<rc::reported::Predicate>
        {
            const std::string w = args.value("predicate").toString().trimmed().toLower().toStdString();
            for (const auto p : {rc::reported::Predicate::door_open, rc::reported::Predicate::door_shut,
                                 rc::reported::Predicate::gone, rc::reported::Predicate::moved})
                if (w == rc::reported::predicate_name(p)) return p;
            return std::nullopt;
        }();
        if (not pred) return refuse("predicate must be door_open, door_shut, gone or moved");
        rc::reported::Report rep{.predicate = *pred};
        if (rc::reported::family_of(*pred) == rc::reported::Family::door)
        {
            // Only a live door node of the current room: the only doors door_concept folds and scores (I2, final review).
            const std::vector<std::string> live(digest_.facts.doors.begin(), digest_.facts.doors.end());
            std::vector<std::string> known = live;
            if (const auto topo = remembered_topology(); topo.has_value())
                for (const auto& ps : topo->passages) { known.push_back(ps.id); if (ps.live_door) known.push_back(*ps.live_door); }
            const auto d = rc::chat::resolve_reported_door(object, live, known);
            if (not d.refusal.empty()) return refuse(d.refusal);
            rep.target = d.target;
            described = d.target;
            object_name = d.target;
        }
        else
        {
            const std::string ref = rc::chat::resolve_given(object, human_, digest_.objects, remembered_now().objects).value_or(object);
            const auto r = rc::chat::resolve_reported_object(ref, human_, digest_.objects, remembered_now().objects,
                                                             recent_object_names(), last_approach_target_, front_half_fov_deg());
            if (not r.refusal.empty()) return refuse(r.refusal);
            if (not r.cand.has_value())
            {
                log_.write("human_claim", QJsonObject{{"kind", q(kind)}, {"object", q(object)}, {"ok", false}, {"ask", static_cast<int>(r.ask.size())}});
                return QStringLiteral("ASK the person, in these words: ") + q(rc::chat::which_question(r.ask)) +
                       QStringLiteral(" Nothing is stored; call human_claim again with the name they choose.");
            }
            rep.target = "mem:" + std::to_string(r.cand->uid);
            claim.uid = r.cand->uid;
            object_name = r.cand->name;
            const std::string tail = r.cand->words.starts_with(r.cand->name + ", ") ? r.cand->words.substr(r.cand->name.size() + 2) : std::string{};
            described = tail.empty() ? r.cand->name : r.cand->name + " (" + tail + ")";
        }
        claim.value = rc::reported::encode_claim(rep);
    }
    else if (kind == "forget" and name.starts_with("pref:"))
    {
        const auto it = std::ranges::find_if(prefs_, [&](const rc::pref::PlacePreference& p) { return rc::pref::pref_identity_key(p) == name; });
        if (it == prefs_.end()) return refuse("I have no preference '" + name + "': call what_i_learned for the keys");
        claim.value = name;
        described = "you asked me to " + rc::pref::preference_words(*it, human_.room_names);
        object_name = described;
    }
    else if (kind == "forget")
    {
        if (std::ranges::find(beliefs_, name, &rc::chat::BeliefFacts::key) == beliefs_.end())
            return refuse("I have not learned '" + name + "': call what_i_learned for the keys");
        claim.value = name;
        std::string obj;
        if (name.starts_with("gets_moved:"))
        {
            std::uint64_t uid = 0;
            std::from_chars(name.data() + 11, name.data() + name.size(), uid);
            for (const auto& o : remembered_now().objects) if (o.uid == uid) obj = o.name;
        }
        described = rc::chat::belief_words(name, obj);
        object_name = described;
    }
    else return refuse("kind must be name, owns, disowns, forget, names, names_room, prefers or observes");
    const std::string readback = rc::chat::claim_readback(claim, described);
    pending_claim_ = ClaimCard{.claim = claim, .readback = readback, .object_name = object_name, .serial = ++card_serial_,
                               .turn = user_turn_};
    log_.write("claim_card", QJsonObject{{"card", static_cast<qint64>(card_serial_)}, {"kind", q(kind)}, {"text", q(readback)},
                                         {"uid", QString::number(claim.uid)}});
    window_->append_card(last_user_text_, q(readback));
    return QStringLiteral("SHOWN to the person as a question: \"%1\" Nothing is stored unless they answer yes. Ask them "
                          "to answer yes or no; do NOT say it is stored or remembered.").arg(q(readback));
}

void ChatSession::say_now(const std::string& text)
{
    window_->begin_assistant();
    window_->append_token(q(text));
    window_->end_assistant();
    push_history({{"role", "assistant"}, {"content", q(text)}});
}

std::string ChatSession::place_of(const rc::chat::OpenQuestion& qn, rc::chat::P2 xy) const
{
    std::int64_t key = -1;
    if (qn.room.starts_with("room_"))
        std::from_chars(qn.room.data() + 5, qn.room.data() + qn.room.size(), key);
    std::vector<rc::chat::P2> poly;
    std::vector<std::pair<std::string, rc::chat::P2>> doors;
    const auto rt = G_->get_rt_api();
    for (const auto& rn : G_->get_nodes_by_type("room"))
    {
        if (G_->get_attrib_by_name<room_id_att>(rn) != std::optional<std::uint64_t>(static_cast<std::uint64_t>(key))) continue;
        const auto px = G_->get_attrib_by_name<delimiting_polygon_x_att>(rn);
        const auto py = G_->get_attrib_by_name<delimiting_polygon_y_att>(rn);
        if (px.has_value() and py.has_value())
            for (std::size_t i = 0; i < std::min(px.value().get().size(), py.value().get().size()); ++i)
                poly.push_back({px.value().get()[i], py.value().get()[i]});
        for (const auto& d : G_->get_nodes_by_type("door"))
            if (const auto t = rt->get_translation(rn, d.id()); t.has_value())
                doors.emplace_back(d.name(), rc::chat::P2{static_cast<float>(t->x()), static_cast<float>(t->y())});
        break;
    }
    return rc::chat::place_words(xy, poly, doors);
}

// LTOM opens a question when a live object is linked to a remembered one whose old spot was seen empty. The chat says
// it as soon as nothing else is waiting (a reply, a planner, a card, a posted claim), in the ask or the report form;
// after the person's next message that is not an answer it says it once more (the away form), then stays silent.
void ChatSession::track_questions()
{
    if (G_) prefs_ = rc::pref::load_place_preferences(*G_);   // LTOM's ltom_pref_* (working graph)
    if (G_) reports_ = rc::chat::load_reports(*G_);           // LTOM's ltom_report_* (working graph too)
    if (not ltom_G_) return;
    questions_ = rc::chat::load_questions(*ltom_G_);
    beliefs_ = rc::chat::load_beliefs(*ltom_G_);
    if (raised_.has_value() and std::ranges::none_of(questions_, [&](const auto& x) { return x.stamp == raised_->stamp; }))
    {
        raised_.reset();   // LTOM closed it (answered, the link cut, or the object gone)
        reraise_due_ = false;
    }
    const bool quiet = not llm_->busy() and not planner_.has_value() and not lamp_round_.has_value() and not pending_mission_.has_value() and
                       not pending_claim_.has_value() and not posted_claim_.has_value();
    if (not quiet) return;
    const auto find_q = [&](std::uint64_t stamp) { return std::ranges::find(questions_, stamp, &rc::chat::OpenQuestion::stamp); };
    if (raised_.has_value())
    {
        if (not reraise_due_) return;
        reraise_due_ = false;
        if (const auto it = find_q(raised_->stamp); it != questions_.end() and raised_->raised == 1)
        {
            const std::string text = rc::chat::question_text(*it, rc::chat::QMode::ask, true, place_of(*it, it->old_xy), place_of(*it, it->new_xy));
            log_.write("question_raised", QJsonObject{{"stamp", QString::number(it->stamp)}, {"times", 2}, {"text", q(text)}});
            say_now(text);
            raised_->raised = 2;
        }
        return;
    }
    const auto open = std::ranges::find_if(questions_, [&](const auto& x) { return not done_questions_.contains(x.stamp); });
    if (open == questions_.end()) return;
    const auto mt = std::ranges::find(beliefs_, std::string("moves_things"), &rc::chat::BeliefFacts::key);
    const auto mode = rc::chat::choose_mode(mt == beliefs_.end() ? 0 : mt->yes, mt == beliefs_.end() ? 0 : mt->no,
                                            cfg_.question_cost_ask, cfg_.question_cost_wrong);
    const std::string text = rc::chat::question_text(*open, mode, false, place_of(*open, open->old_xy), place_of(*open, open->new_xy));
    log_.write("question_raised", QJsonObject{{"stamp", QString::number(open->stamp)}, {"times", 1},
                                              {"mode", mode == rc::chat::QMode::ask ? "ask" : "report"}, {"text", q(text)}});
    say_now(text);
    done_questions_.insert(open->stamp);
    raised_ = rc::chat::RaiseState{open->stamp, mode == rc::chat::QMode::report ? 2 : 1, mode};
}

void ChatSession::answer_question(rc::chat::Reply r, const QString& text)
{
    const auto it = std::ranges::find(questions_, raised_->stamp, &rc::chat::OpenQuestion::stamp);
    push_history({{"role", "user"}, {"content", text}});
    if (it == questions_.end()) { raised_.reset(); say_now("That question is closed now; nothing was stored."); return; }
    HumanClaim c{.kind = "moved", .value = rc::chat::moved_claim_value(r, it->stamp), .uid = it->memory_uid, .words = text.toStdString()};
    if (posted_claim_.has_value()) intention_.clear_claim();
    posted_claim_.reset();
    const auto stamp = intention_.post_claim(c);
    log_.write("question_answer", QJsonObject{{"stamp", QString::number(it->stamp)}, {"value", q(c.value)}, {"posted", stamp.has_value()}});
    if (stamp.has_value())
        posted_claim_ = PostedClaim{.claim = c, .readback = "", .object_name = it->memory_name, .stamp = *stamp,
                                    .posted_ms = static_cast<std::int64_t>(rc::provenance::now_ms())};
    raised_.reset();
    reraise_due_ = false;
    say_now(stamp.has_value() ? "Keeping it in my long-term memory…" : "I could not write it to the graph; nothing was stored.");
}

QString ChatSession::answer_what_i_learned() const
{
    const auto name_of = [this](std::uint64_t uid) -> std::string
    {
        if (not ltom_G_) return {};
        for (const auto& n : ltom_G_->get_nodes_by_type("object"))
            if (ltom_G_->get_attrib_by_name<object_uid_att>(n) == std::optional<std::uint64_t>(uid)) return n.name();
        return {};
    };
    if (not ltom_G_) return QStringLiteral("My long-term memory (ltom_agent) is not joined, so I cannot tell what I learned.");
    const std::string prefs = rc::chat::preferences_learned_text(prefs_, human_.room_names);
    const std::string reps = rc::chat::reports_learned_text(reports_, name_of);
    return q(rc::chat::learned_text(beliefs_, name_of) + (prefs.empty() ? std::string{} : "\n" + prefs) +
             (reps.empty() ? std::string{} : "\n" + reps));
}

void ChatSession::check_claim_answer()
{
    if (not posted_claim_.has_value()) return;
    const auto say = [this](const std::string& text)
    {
        window_->begin_assistant();
        window_->append_token(q(text));
        window_->end_assistant();
        if (not llm_->busy()) push_history({{"role", "assistant"}, {"content", q(text)}});
    };
    const auto now = static_cast<std::int64_t>(rc::provenance::now_ms());
    if (human_.answer_stamp == posted_claim_->stamp)
    {
        const bool ok = human_.answer == "recorded";
        log_.write("claim_answer", QJsonObject{{"stamp", static_cast<qint64>(posted_claim_->stamp)}, {"answer", q(human_.answer)}});
        say(ok ? rc::chat::claim_recorded_words(posted_claim_->claim, posted_claim_->object_name)
               : "I could not keep it: " + (human_.answer.starts_with("rejected: ") ? human_.answer.substr(10) : human_.answer) + ".");
    }
    else if (rc::chat::claim_answer_overdue(posted_claim_->posted_ms, now))
    {
        log_.write("claim_answer", QJsonObject{{"stamp", static_cast<qint64>(posted_claim_->stamp)}, {"answer", "none (timeout)"}});
        say("My long-term memory (ltom_agent) is not answering; nothing was stored.");
    }
    else return;
    intention_.clear_claim();
    posted_claim_.reset();
}

QString ChatSession::do_track_person(const QJsonObject& args)
{
    const std::string asked = args.value("person").toString().trimmed().toStdString();
    const auto refuse = [&](const std::string& why)
    {
        log_.write("track_person", QJsonObject{{"person", q(asked)}, {"ok", false}, {"reason", q(why)}});
        window_->append_system(QStringLiteral("Not possible: ") + q(why));
        return QStringLiteral("REJECTED: ") + q(why);
    };
    if (not digest_.facts.controller_present) return refuse("the controller is not running, so the robot cannot turn");
    std::vector<std::string> people;
    for (const auto& o : digest_.objects)
        if (o.in_current_room and o.name.starts_with("person_")) people.push_back(o.name);
    const std::string said = last_user_text_.toStdString();
    const auto who = pick_person(people, asked, said);
    if (not who.has_value()) return refuse(who.error());
    if (not G_->get_node("aff_" + *who + "_track").has_value()) return refuse(*who + " cannot be kept in view now (they offer no track)");
    std::optional<double> seconds;   // a number, or a string holding one
    if (const auto v = args.value("seconds"); v.isDouble()) seconds = v.toDouble();
    else if (v.isString() and not v.toString().trimmed().isEmpty())
        seconds = parse_number(v.toString().trimmed().toStdString()).value_or(std::nan(""));
    if (seconds == 0.0) seconds.reset();   // how the model writes "not said"
    auto m = track_mission(*who, seconds);
    if (not m.has_value()) return refuse(m.error());
    m->request = last_user_text_.toStdString();
    if (not asks_to_be_watched(said))
    {
        // The model chose this, the person's words do not say it: nobody is watched without their yes.
        pending_mission_ = MissionCard{.mission = *m, .serial = ++card_serial_, .turn = user_turn_};
        const QString shown = q(rc::mission::print_text(*m)).trimmed();
        log_.write("mission_card", QJsonObject{{"card", static_cast<qint64>(card_serial_)}, {"text", shown}, {"origin", "track_person"}});
        window_->append_card(last_user_text_, shown);
        return QStringLiteral("NOT STARTED: a card is shown and waits for the person's yes. Ask them, in their language, whether "
                              "you should keep %1 in view.").arg(q(*who));
    }
    log_.write("track_person", QJsonObject{{"person", q(*who)}, {"ok", true}, {"seconds", seconds.value_or(0.0)}});
    if (not send_command(rc::mission::encode_json(*m), "llm")) return QStringLiteral("FAILED: could not write the mission to the graph.");
    // No ready-made sentence here: given one, the model repeats it to the next request instead of calling the tool.
    return QStringLiteral("OK: started. The robot keeps %1 in view by turning on the spot%2, or until they say stop. Tell them that "
                          "in one short sentence, in their language.")
        .arg(q(*who), seconds.has_value() ? QStringLiteral(" for %1 s").arg(*seconds) : QString{});
}

bool ChatSession::watching_now() const
{
    if (not G_) return false;
    return std::ranges::any_of(G_->get_nodes_by_type("affordance"), [this](const DSR::Node& n)
    {
        return n.name().starts_with("aff_person_") and n.name().ends_with("_track")
               and G_->get_attrib_by_name<active_att>(n).value_or(false);
    });
}

QString ChatSession::do_go_around(const QJsonObject& args)
{
    std::string what = args.value("object").toString().trimmed().toStdString();
    const std::string room = digest_.facts.room;
    const auto refuse = [&](const std::string& why)
    {
        log_.write("go_around", QJsonObject{{"object", q(what)}, {"ok", false}, {"reason", q(why)}});
        window_->append_system(QStringLiteral("Not possible: ") + q(why));
        return QStringLiteral("REJECTED: ") + q(why);
    };
    if (not digest_.facts.controller_present) return refuse("the controller is not running, so the robot cannot move");
    if (room.empty()) return refuse("the current room is not known yet");
    if (const auto mine = resolve_mine(what); mine.has_value())
    {
        if (not mine->has_value()) return refuse(mine->error());
        const auto target = rc::chat::mine_live_target(**mine, digest_.objects);
        if (not target.has_value()) return refuse(target.error());
        what = *target;
    }
    const auto o = pick_object(digest_.objects, what);
    if (not o.has_value()) return refuse(o.error());
    const auto left = parse_around_direction(args.value("direction").toString().toStdString());
    if (not left.has_value())
        return refuse("'" + args.value("direction").toString().toStdString() + "' is not a direction: left or right");
    const auto To = inner_->get_transformation_matrix(room, o->name);
    const auto Tr = inner_->get_transformation_matrix(room, "body");
    if (not To.has_value() or not Tr.has_value())
        return refuse("where '" + o->name + "' or the robot is in " + room + " cannot be resolved right now");
    std::vector<ApproachSide> sides;   // the object's own standpoints, when it offers them (do_approach)
    if (const auto aff = G_->get_node("aff_" + o->name + "_approach"); aff.has_value())
    {
        const auto names = G_->get_attrib_by_name<aff_option_names_att>(*aff);
        const auto xs = G_->get_attrib_by_name<aff_option_x_m_att>(*aff);
        const auto ys = G_->get_attrib_by_name<aff_option_y_m_att>(*aff);
        const auto ws = G_->get_attrib_by_name<aff_option_yaw_rad_att>(*aff);
        if (names.has_value() and xs.has_value() and ys.has_value() and ws.has_value())
            if (auto p = parse_sides(*names, xs->get(), ys->get(), ws->get()); p.has_value()) sides = std::move(*p);
    }
    auto m = go_around_mission(o->name, room, {To->translation().x(), To->translation().y()},
                               {Tr->translation().x(), Tr->translation().y()}, sides, *left);
    if (not m.has_value()) return refuse(m.error());   // no ring of its own: only the sides the object offers
    m->request = last_user_text_.toStdString();
    log_.write("go_around", QJsonObject{{"object", q(o->name)}, {"ok", true}, {"stops", int(m->steps.size())},
                                        {"left", *left}});
    if (not send_command(rc::mission::encode_json(*m), "llm")) return QStringLiteral("FAILED: could not write the mission to the graph.");
    return QStringLiteral("OK: mission 'go around %1' sent: %2 stops at the sides it offers, setting off to the robot's %3 and ending back "
                          "at the first; a stop it cannot reach is skipped. The chat reports progress; do not say it is done.")
        .arg(q(o->name)).arg(m->steps.size() - 1).arg(*left ? QStringLiteral("left") : QStringLiteral("right"));
}

// ── plan_mission: the planner request, its fix rounds and the card (mission_plan.h) ──────────────────────────
namespace
{
constexpr int kMaxPlanFixes = 2;   ///< planner re-asks with the checker's error, per plan_mission call
}

bool ChatSession::name_exists(std::string_view name) const
{
    if (G_ and G_->get_node(std::string(name)).has_value()) return true;
    // a remembered room (named after the legs that lead into it) or a passage of the long-term memory (topology.h)
    if (rc::chat::is_remembered(remembered_now(), name)) return true;
    if (const auto topo = remembered_topology(); topo.has_value()) return rc::chat::remembered_name(*topo, name);
    return false;
}

std::optional<rc::chat::RememberedPlace> ChatSession::remembered_place(std::string_view name) const
{
    if (G_ and G_->get_node(std::string(name)).has_value()) return std::nullopt;   // live: it offers its own approach
    for (const auto& o : remembered_now().objects)
        if (o.name == name and not o.room.empty())
            return rc::chat::RememberedPlace{.pose = {.room = o.room, .x = o.x, .y = o.y},
                                             .view_steps = rc::chat::view_steps(o, cfg_.look_wait_s)};
    return std::nullopt;
}

bool ChatSession::remembered_goto_card(const std::string& name, const QString& text)
{
    if (G_ and G_->get_node(name).has_value()) return false;   // live: the planner's ordinary approach
    const auto mem = remembered_now();
    const auto it = std::ranges::find(mem.objects, name, &rc::chat::RememberedObject::name);
    if (it == mem.objects.end() or it->room.empty()) return false;
    std::vector<std::string> legs;
    if (it->room != digest_.facts.room)
    {
        const auto topo = remembered_topology();
        if (topo.has_value()) legs = rc::chat::legs_to(*topo, digest_.facts.room, it->room, prefs_);
        if (legs.empty()) return false;   // no known way into its room: the model explains, or asks
    }
    const std::string mission_text = rc::chat::remembered_goto_text(*it, legs, cfg_.look_wait_s);
    // held to the planner's own check: a recipe that does not pass is a bug here, logged, and the model takes over
    auto m = check_planned(mission_text, [this](std::string_view n) { return name_exists(n); },
                           [this](std::string_view n) { return remembered_place(n); });
    if (not m.has_value())
    {
        log_.write("remembered_goto_refused", QJsonObject{{"name", q(name)}, {"text", q(mission_text)}, {"error", q(m.error())}});
        return false;
    }
    m->request = text.toStdString();
    rewrite_passages(*m);
    pending_mission_ = MissionCard{.mission = *m, .serial = ++card_serial_, .turn = user_turn_};
    const std::string shown = rc::mission::print_text(*m);
    log_.write("mission_card", QJsonObject{{"card", static_cast<qint64>(card_serial_)}, {"text", q(shown)},
                                           {"origin", "remembered_goto"}});
    const QString reply = QStringLiteral("I last saw %1 in %2, %3; it may have moved, so I will go and look. "
                                         "Say yes to start.")
                              .arg(q(name), q(it->room),
                                   q(it->last_seen_ms > 0 ? rc::chat::age_words(mem.now_ms - it->last_seen_ms)
                                                          : std::string("at a time I do not know")));
    // no planner to route around an avoided place here: the person is asked on the card (spec §3)
    const auto pref_q = rc::chat::preference_conflict(*m, prefs_, human_.room_names);
    window_->append_card(text, q((pref_q ? *pref_q + "\n" : std::string{}) + shown).trimmed());
    window_->begin_assistant();
    window_->append_token(pref_q ? q(*pref_q) + QStringLiteral(" ") + reply : reply);
    window_->end_assistant();
    push_history({{"role", "user"}, {"content", text}});
    push_history({{"role", "assistant"}, {"content", reply}});
    return true;
}

QString ChatSession::queue_planner(const QJsonObject& args)
{
    const QString request = args.value("request").toString().trimmed();
    const auto refuse = [&](const QString& why)
    {
        log_.write("plan_mission", QJsonObject{{"request", request}, {"ok", false}, {"reason", why}});
        return QStringLiteral("REJECTED: ") + why;
    };
    if (planner_.has_value()) return refuse(QStringLiteral("one mission at a time: a plan is already being written"));
    if (request.isEmpty()) return refuse(QStringLiteral("the request is empty: pass what the person asked for"));
    if (not digest_.facts.controller_present) return refuse(QStringLiteral("the controller is not running, so no mission can run"));
    planner_ = PlannerJob{.request = request, .request_text = last_user_text_, .turn = user_turn_, .from_wake = wake_turn_};
    log_.write("plan_mission", QJsonObject{{"request", request}, {"ok", true}});
    return {};
}

// ★ The planner sees ONLY the mission skills, the STATE and the request (the eval's layout, check_llm_missions.py):
//   none of the chat's history, rules or tools, so what it writes is what tests/check_llm_missions.py measures.
void ChatSession::run_planner()
{
    if (not planner_.has_value())   // dropped meanwhile (the person spoke, Esc, new conversation)
    {
        if (not llm_->busy()) window_->set_busy(false);   // a message that went to the model keeps its own indicator
        return;
    }
    QString skills;
    for (const char* name : {"missions", "doors", "exploring"})
        if (const auto it = std::ranges::find(skills_, std::string(name), &rc::chat::Skill::name); it != skills_.end())
            skills += (skills.isEmpty() ? QString{} : QStringLiteral("\n\n")) + q(it->body).trimmed();
    if (skills.isEmpty())
    {
        finish_planner(QStringLiteral("REJECTED: the mission skills are not loaded (etc/skills/missions.md)"));
        return;
    }
    const QString state = planner_state();
    QJsonArray msgs{QJsonObject{{"role", "system"}, {"content", skills}},
                    QJsonObject{{"role", "system"}, {"content", state}},
                    QJsonObject{{"role", "user"}, {"content", q(planner_request(planner_->request_text.toStdString(),
                                                                                planner_->request.toStdString(),
                                                                                planner_->from_wake))}}};
    for (const auto& m : planner_->rounds) msgs.append(m);
    planner_->reply.clear();
    const QString model = llm_->planner_model();
    log_.write("planner_request", QJsonObject{{"model", model}, {"request", planner_->request},
                                              {"said", planner_->from_wake ? QString{} : planner_->request_text},
                                              {"fixes", planner_->fixes},
                                              // what the planner was told: a plan is judged against this, not a guess
                                              // (live 2026-11-10 the log could not show whether it had the poses)
                                              {"state", state}});
    const bool ok = llm_->chat(msgs, {}, LlmClient::Callbacks{
        .on_token = [this](const QString& tok) { if (planner_.has_value()) planner_->reply += tok; },
        .on_tool_calls = {},
        .on_done = [this](const ChatStats& st)
        {
            if (not planner_.has_value()) return;   // resolved meanwhile (drop_planner)
            log_.write("planner_response", QJsonObject{{"content", planner_->reply}, {"wall_ms", st.wall_ms},
                                                       {"eval_count", static_cast<qint64>(st.eval_count)},
                                                       {"done_reason", st.done_reason}});
            on_planned(strip_think(planner_->reply));
        },
        .on_error = [this](const QString& err)
        {
            if (not planner_.has_value()) return;
            log_.write("error", QJsonObject{{"where", "planner"}, {"msg", err}});
            if (err == "cancelled")
            {
                window_->append_system(QStringLiteral("(planning cancelled)"));
                finish_planner(QStringLiteral("REJECTED: the person cancelled the planning"), false);
                return;
            }
            finish_planner(QStringLiteral("REJECTED: the planner failed: ") + err);
        },
    }, RequestOptions{.model = model, .temperature = 0.0, .stream = false});
    if (not ok) finish_planner(QStringLiteral("REJECTED: the model is busy"));
}

void ChatSession::on_planned(const QString& reply)
{
    if (not planner_.has_value() or not plan_still_wanted(planner_->turn, user_turn_)) return;   // a late reply: no card
    const std::string text = reply.toStdString();
    if (const auto question = planned_ask(text); question.has_value())
    {
        finish_planner(QStringLiteral("ASK: ") + q(*question));
        return;
    }
    auto m = check_planned(text, [this](std::string_view n) { return name_exists(n); },
                           [this](std::string_view n) { return remembered_place(n); });
    const auto send_back = [&](const std::string& error)
    {
        log_.write("planner_refused", QJsonObject{{"error", q(error)}, {"fixes", planner_->fixes}});
        if (planner_->fixes >= kMaxPlanFixes)
        {
            finish_planner(QStringLiteral("REJECTED: ") + q(error));
            return;
        }
        ++planner_->fixes;
        planner_->rounds.append(QJsonObject{{"role", "assistant"}, {"content", reply}});
        planner_->rounds.append(QJsonObject{{"role", "user"}, {"content",
            QStringLiteral("That mission was refused: %1. Write the whole mission again, fixed. Output ONLY the mission "
                           "text, or one ask: line.").arg(q(error))}});
        QTimer::singleShot(0, &ctx_, [this]() { run_planner(); });   // after this callback, like the first request
    };
    if (not m.has_value()) { send_back(m.error()); return; }
    // The person's place preferences (spec §3): a plan into an avoided place goes back to the planner unless the request
    // names that place; then the person is asked, on the card, and their yes runs it unchanged.
    const auto pref = rc::chat::preference_decision(*m, prefs_, human_.room_names, planner_->request_text.toStdString());
    if (pref.kind == rc::chat::PrefDecision::Kind::fix) { send_back(pref.text); return; }
    m->request = planner_->request_text.toStdString();
    // A plan written in answer to a failure's wake (its own turn, or the person's answer to an ASK) repairs that
    // mission: the card carries its key, and EM links the two. Any later plan is a new subject.
    if (not fix_key_.empty() and fix_still_open(fix_turn_, user_turn_)) m->fixes = fix_key_;
    fix_key_.clear();
    if (pending_mission_.has_value())   // a repair round planned again while the first card waits
    {
        log_.write("mission_card_replaced", QJsonObject{{"card", static_cast<qint64>(pending_mission_->serial)}});
        window_->append_system(QStringLiteral("(replaced the previous plan)"));
    }
    rewrite_passages(*m);
    pending_mission_ = MissionCard{.mission = *m, .serial = ++card_serial_, .turn = user_turn_};
    // ★ The card shows the mission AS IT WILL RUN (printed back from the checked IR), never the model's raw reply.
    const std::string shown = rc::mission::print_text(*m);
    log_.write("mission_card", QJsonObject{{"card", static_cast<qint64>(card_serial_)}, {"text", q(shown)},
                                           {"fixes", planner_->fixes}, {"pref_question", q(pref.text)}});
    if (pref.kind == rc::chat::PrefDecision::Kind::ask)
    {
        window_->append_card(planner_->request, q(pref.text + "\n" + shown).trimmed());
        finish_planner(QStringLiteral("OK: card shown; it asks the person, in these words: \"%1\" Say that to them; their "
                                      "yes runs the mission (the preference stays). It shows:\n").arg(q(pref.text)) + q(shown).trimmed());
        return;
    }
    window_->append_card(planner_->request, q(shown).trimmed());
    finish_planner(QStringLiteral("OK: card shown; wait for the person's yes. It shows:\n") + q(shown).trimmed());
}

QString ChatSession::planner_state() const
{
    // ★ The planner has no tools: the way to a remembered room is given to it, legs in order (topology.h ways_line), and
    //   the STATE's "(call route_to …)" is dropped from its copy (planner_state_text, final review I6).
    std::string ways;
    if (const auto topo = remembered_topology(); topo.has_value()) ways = rc::chat::ways_line(*topo, digest_.facts.room, prefs_);
    if (const auto places = rc::chat::remembered_places_line(remembered_now()); not places.empty())
        ways += (ways.empty() ? "" : "\n") + places;
    return q(rc::chat::planner_state_text(state_message().toStdString(), ways));
}

void ChatSession::drop_planner(const QString& result)
{
    if (not planner_.has_value()) return;
    const QString request = planner_->request;
    planner_.reset();   // before cancel(): the request's on_error then finds no job
    if (llm_->busy()) llm_->cancel();
    window_->set_busy(false);
    log_.write("query", QJsonObject{{"tool", "plan_mission"}, {"args", QJsonObject{{"request", request}}}, {"result", result}});
    push_history({{"role", "tool"}, {"tool_name", "plan_mission"}, {"content", result}});
}

void ChatSession::finish_planner(const QString& result, bool speak)
{
    if (not planner_.has_value()) return;
    const PlannerJob job = *std::move(planner_);
    planner_.reset();
    window_->set_busy(false);
    log_.write("query", QJsonObject{{"tool", "plan_mission"}, {"args", QJsonObject{{"request", job.request}}}, {"result", result}});
    push_history({{"role", "tool"}, {"tool_name", "plan_mission"}, {"content", result}});
    // Always a follow-up: whatever the model said before its call cannot tell the person an ASK or a REJECTED.
    if (speak) after_tool_round(false, job.image);
}

// ── sim_door: the simulator opens / closes a door (sim_door.h, tools/sim_door.py) ────────────────────────────────

bool ChatSession::sim_door_available() const
{
    if (cfg_.sim_door_endpoint.empty()) return false;
    const auto robots = G_->get_nodes_by_type("robot");
    return not robots.empty() and G_->get_attrib_by_name<robot_gt_x_att>(robots.front()).has_value();
}

QString ChatSession::do_sim_door(const QJsonObject& args)
{
    const QString action = args.value("action").toString().trimmed().toLower();
    std::string door = args.value("door").toString().trimmed().toLower().toStdString();
    const std::string room = digest_.facts.room;
    const auto refuse = [&](const std::string& why)
    {
        log_.write("sim_door", QJsonObject{{"args", args}, {"ok", false}, {"reason", q(why)}});
        return QStringLiteral("REJECTED: ") + q(why);
    };
    if (not sim_door_available()) return refuse("there is no simulator to move doors (this is the real robot)");
    if (sim_door_proc_.state() != QProcess::NotRunning)
        return refuse("still waiting for the simulator about " + sim_door_what_.toStdString());
    if (action != "open" and action != "close") return refuse("action must be open or close");
    if (room.empty()) return refuse("the current room is not known yet");
    if (door.empty() or door == "nearest" or door == "the door" or door == "door")
    {
        if (not digest_.facts.nearest_door.has_value()) return refuse("no door of " + room + " is known");
        door = *digest_.facts.nearest_door;
    }
    if (std::ranges::find(digest_.facts.doors, door) == digest_.facts.doors.end())
        return refuse("'" + door + "' is not a door of " + room + " (the current room)");
    const auto robots = G_->get_nodes_by_type("robot");
    const auto gx = G_->get_attrib_by_name<robot_gt_x_att>(robots.front());
    const auto gy = G_->get_attrib_by_name<robot_gt_y_att>(robots.front());
    const auto ga = G_->get_attrib_by_name<robot_gt_angle_att>(robots.front());
    const auto Td = inner_->get_transformation_matrix(room, door);
    const auto Tr = inner_->get_transformation_matrix(room, "body");
    if (not gx.has_value() or not gy.has_value() or not ga.has_value() or not Td.has_value() or not Tr.has_value())
        return refuse("where " + door + " or the robot is cannot be resolved right now");
    const Eigen::Vector2d w = room_point_in_world({Td->translation().x(), Td->translation().y()}, Tr->matrix(),
                                                  gx.value(), gy.value(), ga.value());
    sim_door_what_ = action + " " + q(door);
    sim_door_proc_.setProgram(QStringLiteral("python3"));
    sim_door_proc_.setArguments({q(cfg_.sim_door_script), action, QString::number(w.x(), 'f', 3),
                                 QString::number(w.y(), 'f', 3), QString::number(cfg_.sim_door_match_max_m, 'f', 2),
                                 q(cfg_.sim_door_endpoint)});
    sim_door_proc_.start();
    log_.write("sim_door", QJsonObject{{"args", args}, {"ok", true}, {"door", q(door)}, {"world_x", w.x()}, {"world_y", w.y()}});
    window_->append_system(QStringLiteral("simulator — %1").arg(sim_door_what_));
    return QStringLiteral("OK: asked the simulator to %1 %2. The chat tells the person when it answers; do not say it "
                          "is done.").arg(action, q(door));
}

void ChatSession::on_sim_door_done(int code)
{
    const QJsonObject r = QJsonDocument::fromJson(sim_door_proc_.readAllStandardOutput().trimmed()).object();
    QString msg;
    if (r.value("ok").toBool())
        msg = QStringLiteral("the simulator is moving it (%1, %2 m from where the map has it); it takes a few seconds")
                  .arg(r.value("id").toString()).arg(r.value("dist_m").toDouble(), 0, 'f', 2);
    else if (r.contains("refusal"))
        msg = QStringLiteral("the simulator refused (%1)").arg(r.value("refusal").toString());
    else if (r.contains("error"))
        msg = QStringLiteral("not done: ") + r.value("error").toString();
    else
        msg = QStringLiteral("not done: the helper failed (exit %1): %2")
                  .arg(code).arg(QString::fromUtf8(sim_door_proc_.readAllStandardError()).trimmed().right(200));
    log_.write("sim_door_done", QJsonObject{{"what", sim_door_what_}, {"result", r}, {"exit", code}});
    window_->append_system(QStringLiteral("simulator — %1: %2").arg(sim_door_what_, msg));
    push_history({{"role", "tool"}, {"tool_name", "sim_door"}, {"content", sim_door_what_ + ": " + msg}});
}

// ── switch_lamp: the bedside lamps (tools/sim_light.py, the bridge's LightControl) ──────────────────────────────

static const QString kLampAsked = QStringLiteral("OK: asked for ");   // how the result of a call still in flight starts

bool ChatSession::sim_light_available() const
{
    if (cfg_.sim_light_endpoint.empty()) return false;
    const auto robots = G_->get_nodes_by_type("robot");
    return not robots.empty() and G_->get_attrib_by_name<robot_gt_x_att>(robots.front()).has_value();
}

QString ChatSession::do_switch_lamp(const QJsonObject& args)
{
    const QString action = args.value("action").toString().trimmed().toLower();
    QString lamp = args.value("lamp").toString().trimmed().toLower();
    if (lamp.isEmpty()) lamp = "both";
    const auto refuse = [&](const QString& why)
    {
        log_.write("switch_lamp", QJsonObject{{"args", args}, {"ok", false}, {"reason", why}});
        return QStringLiteral("REJECTED: ") + why;
    };
    if (not sim_light_available()) return refuse("there is no lamp I can switch here");
    if (sim_light_proc_.state() != QProcess::NotRunning) return refuse("still waiting about the " + sim_light_what_);
    if (action != "on" and action != "off") return refuse("action must be on or off");
    if (lamp != "left" and lamp != "right" and lamp != "both") return refuse("lamp must be left, right or both");
    sim_light_what_ = (lamp == "both" ? QStringLiteral("both lamps ") : lamp + " lamp ") + action;
    sim_light_proc_.setProgram(QStringLiteral("python3"));
    sim_light_proc_.setArguments({q(cfg_.sim_light_script), action, lamp, q(cfg_.sim_light_endpoint)});
    sim_light_proc_.start();
    log_.write("switch_lamp", QJsonObject{{"args", args}, {"ok", true}});
    return kLampAsked + QStringLiteral("%1, no answer yet.").arg(sim_light_what_);
}

void ChatSession::on_sim_light_done(int code)
{
    const QJsonObject r = QJsonDocument::fromJson(sim_light_proc_.readAllStandardOutput().trimmed()).object();
    QString msg;
    if (r.value("ok").toBool()) msg = QStringLiteral("done");
    else if (r.contains("error")) msg = QStringLiteral("not done: ") + r.value("error").toString();
    else
        msg = QStringLiteral("not done: the helper failed (exit %1): %2")
                  .arg(code).arg(QString::fromUtf8(sim_light_proc_.readAllStandardError()).trimmed().right(200));
    log_.write("switch_lamp_done", QJsonObject{{"what", sim_light_what_}, {"result", r}, {"exit", code}});
    window_->append_system(QStringLiteral("%1: %2").arg(sim_light_what_, msg));
    (void)settle_tool_result(history_, "switch_lamp", kLampAsked, sim_light_what_ + ": " + msg);
    if (not lamp_round_.has_value()) return;
    const LampRound round = *std::exchange(lamp_round_, std::nullopt);
    window_->set_busy(false);
    after_tool_round(round.had_words and r.value("ok").toBool(), round.image);   // a failure is always told in words
}

// ─── the side canvas (canvas_runner.h / canvas_snapshot.h / canvas_panel.h) ──────────────────────────────────────

QStringList ChatSession::canvas_library() const
{
    QStringList names;
    for (const QString& dir : {canvas_runner_.canvas_dir() + "/stock", canvas_library_dir()})
        for (const QFileInfo& f : QDir(dir).entryInfoList({"*.py"}, QDir::Files, QDir::Name))
            if (not names.contains(f.completeBaseName()) and f.completeBaseName() != "table")   // the table tool's
                names.append(f.completeBaseName());
    if (not names.contains("plan")) names.append("plan");     // not a script: the plan page of the canvas
    if (not names.contains("model")) names.append("model");   // not a script: the 3-D page (canvas_model.h)
    if (not names.contains("lidar")) names.append("lidar");   // not a script: the point-cloud page (canvas_lidar.h)
    return names;
}

std::optional<CanvasJob> ChatSession::library_job(const QString& name, const QStringList& args) const
{
    for (const QString& dir : {canvas_runner_.canvas_dir() + "/stock", canvas_library_dir()})
    {
        const QString path = dir + "/" + name + ".py";
        QFile f(path);
        if (not f.open(QIODevice::ReadOnly | QIODevice::Text)) continue;
        CanvasJob job{.title = name, .script_path = path, .args = args, .source = QString::fromUtf8(f.readAll())};
        if (dir == canvas_library_dir())   // last use = the file's mtime: what a later clean-up of unused scripts reads
            if (QFile used(path); used.open(QIODevice::Append)) used.setFileTime(QDateTime::currentDateTime(), QFileDevice::FileModificationTime);
        job.wants_images = job.source.contains("image(");
        job.wants_graph = job.source.contains("graph(");
        return job;
    }
    return std::nullopt;
}

void ChatSession::write_canvas_inputs(const CanvasJob& job)
{
    const QSize sz = window_->canvas()->drawing_size();
    const QJsonObject snap = build_canvas_snapshot(*G_, *inner_, digest_, mission_progress_, cfg_.robot_radius_m,
                                                   SnapshotSize{std::max(sz.width(), 320), std::max(sz.height(), 240)});
    if (not write_canvas_snapshot(canvas_runner_.run_dir(), snap))
        std::println("[language_agent] canvas: cannot write the snapshot in {}", canvas_runner_.run_dir().toStdString());
    // Camera frames only for a script that reads them (encoding a 360 frame every second is not free).
    for (const auto& [cam, file] : {std::pair{Camera::front, "/zed.jpg"}, std::pair{Camera::pano, "/ricoh.jpg"}})
    {
        const std::string path = (canvas_runner_.run_dir() + file).toStdString();
        if (const auto fr = job.wants_images ? cameras_.grab(cam) : std::expected<GrabbedFrame, std::string>(
                                                                         std::unexpected(std::string())); fr.has_value())
            cv::imwrite(path, fr->bgr, {cv::IMWRITE_JPEG_QUALITY, 90});
        else QFile::remove(QString::fromStdString(path));   // no stale frame from an earlier run
    }
    // The whole graph only for a script that reads it (graph() in rcanvas.py).
    if (job.wants_graph)
    {
        std::map<std::uint32_t, std::string> agent_names;
        for (const auto& a : system_.agents()) agent_names[a.id] = a.name;
        write_canvas_json(canvas_runner_.run_dir(), QStringLiteral("graph.json"), build_canvas_graph(*G_, agent_names));
    }
    else QFile::remove(canvas_runner_.run_dir() + QStringLiteral("/graph.json"));
}

namespace
{
// The stock camera drawing is the frame itself: shown straight from CameraGrabber's deep copy, no Python, so a live
// camera runs at the canvas period instead of at a script's start-up cost.
std::optional<Camera> stock_camera(const CanvasJob& job)
{
    if (not job.script_path.endsWith(QStringLiteral("/stock/camera.py"))) return std::nullopt;
    const QString a = job.args.isEmpty() ? QString() : job.args.front().toLower();
    return a == "ricoh" or a == "360" or a == "pano" ? Camera::pano : Camera::front;
}

QImage to_qimage(const cv::Mat& bgr)
{
    return QImage(bgr.data, bgr.cols, bgr.rows, static_cast<qsizetype>(bgr.step), QImage::Format_BGR888).copy();
}
}   // namespace

QString ChatSession::draw_now(CanvasJob job, bool savable)
{
    canvas_stop();            // the previous drawing's live worker, camera or lidars
    window_->show_canvas();   // first, so the snapshot carries the panel's real size
    if (const auto cam = stock_camera(job); cam.has_value())
    {
        auto frame = cameras_.grab(*cam);
        log_.write("draw", QJsonObject{{"title", job.title}, {"camera", int(*cam)}, {"live", job.live},
                                       {"ok", frame.has_value()}, {"error", frame.has_value() ? QString() : q(frame.error())}});
        if (not frame.has_value())
        {
            window_->canvas()->show_message(job.title, q(frame.error()));
            return q(frame.error());
        }
        window_->canvas()->show_drawing(job.title, to_qimage(frame->bgr), job.live, job.source, false);
        canvas_camera_ = cam;
        canvas_job_ = std::move(job);
        canvas_savable_ = false;
        canvas_live_ = canvas_job_.live;
        return {};
    }
    canvas_camera_.reset();
    write_canvas_inputs(job);
    const CanvasRunResult r = canvas_runner_.run_blocking(job);
    log_.write("draw", QJsonObject{{"title", job.title}, {"script", job.script_path}, {"args", job.args.join(' ')},
                                   {"live", job.live}, {"ok", r.ok}, {"ms", r.ms}, {"error", r.error}});
    if (not r.ok)
    {
        window_->canvas()->show_message(job.title, QStringLiteral("Could not draw it: ") + r.error);
        return r.error;
    }
    window_->canvas()->show_drawing(job.title, r.image, job.live, job.source, savable);
    canvas_job_ = std::move(job);
    canvas_savable_ = savable;
    canvas_live_ = canvas_job_.live;
    if (savable) auto_save_canvas_script();   // every model-written drawing that ran is kept (owner 12-19)
    return {};
}

void ChatSession::tick_canvas()
{
    if (not window_ or not window_->canvas_visible()) return;
    if (not canvas_live_ and not canvas_lidar_) return;
    if (canvas_lidar_)
    {
        lidars_.retry();   // a subscriber that is not up yet (self-throttled); keeps the chosen sensors
        if (lidars_.poll(*inner_))
        {
            window_->canvas()->update_lidar(lidars_.cloud(0), lidars_.cloud(1), lidars_.stamp_ms(), q(lidars_.status()));
            if (not lidar_logged_)
            {
                lidar_logged_ = true;
                log_.write("lidar_first_frame", QJsonObject{{"status", q(lidars_.status())}});
                std::println("[language_agent] canvas: first LiDAR frame — {}", lidars_.status());
            }
        }
        return;
    }
    if (canvas_camera_.has_value())
    {
        if (auto frame = cameras_.grab(*canvas_camera_); frame.has_value())
            window_->canvas()->update_image(to_qimage(frame->bgr));
        return;
    }
    if (canvas_runner_.running()) return;   // the previous redraw is still drawing: skip this tick
    write_canvas_inputs(canvas_job_);
    canvas_runner_.redraw(canvas_job_, [this](CanvasRunResult r)
    {
        if (not canvas_live_) return;
        if (r.ok) { window_->canvas()->update_image(r.image); return; }
        // A live drawing that starts failing (a camera gone, a room with no polygon yet…): stop, say why, don't spin.
        canvas_live_ = false;
        window_->canvas()->set_live(false);
        window_->append_system(QStringLiteral("canvas: the live drawing stopped — ") + r.error.section('\n', 0, 0));
        log_.write("draw_live_failed", QJsonObject{{"title", canvas_job_.title}, {"error", r.error}});
    });
}

void ChatSession::canvas_stop()
{
    canvas_live_ = false;
    canvas_runner_.kill();
    canvas_camera_.reset();
    if (canvas_lidar_) lidars_.release();
    canvas_lidar_ = false;
}

QString ChatSession::show_lidar(const std::string& which_raw)
{
    std::string which = which_raw;
    std::ranges::transform(which, which.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    std::vector<std::string> sensors;
    if (which.find("helios") != std::string::npos or which == "top" or which == "upper") sensors = {"helios"};
    else if (which.find("bpearl") != std::string::npos or which == "dome" or which == "lower") sensors = {"bpearl"};
    canvas_stop();
    lidars_.want(sensors);
    const bool any = G_->get_node("helios").has_value() or G_->get_node("bpearl").has_value();
    log_.write("draw_lidar", QJsonObject{{"which", q(which)}, {"sensor_nodes", any}});
    if (not any) return QStringLiteral("ERROR: the robot has no 3-D LiDAR nodes (helios / bpearl) in the graph");
    canvas_lidar_ = true;
    lidar_logged_ = false;
    window_->show_canvas();
    window_->canvas()->show_lidar(sensors.empty() ? QStringLiteral("3-D LiDARs: helios + bpearl")
                                                  : QStringLiteral("3-D LiDAR: %1").arg(q(sensors.front())),
                                  QStringLiteral("robot frame · helios and bpearl in two colours · waiting for points…"));
    return QStringLiteral("OK: the %1 point cloud is on the canvas, live, in the robot's frame; the person can turn it "
                          "with the mouse.").arg(sensors.empty() ? QStringLiteral("3-D LiDARs'") : q(sensors.front()));
}

QString ChatSession::show_model(const std::string& what)
{
    const auto m = find_model(*G_, digest_.objects, what);
    log_.write("draw_model", QJsonObject{{"what", q(what)}, {"ok", m.has_value()},
                                         {"result", q(m.has_value() ? m->description : m.error())}});
    if (not m.has_value()) return QStringLiteral("ERROR: ") + q(m.error());
    canvas_stop();
    window_->show_canvas();
    window_->canvas()->show_model(QStringLiteral("3-D model: %1").arg(q(m->node)), m->triangles, q(m->description));
    return QStringLiteral("OK: the 3-D model of %1 is on the canvas (%2 triangles; the person can turn it with the mouse).")
        .arg(q(m->node)).arg(m->triangles.size() / 3);
}

void ChatSession::show_request(const ShowRequest& r, const QString& text)
{
    log_.write("fast_path", QJsonObject{{"kind", "show"}, {"what", int(r.kind)}, {"arg", q(r.arg)}});
    push_history({{"role", "user"}, {"content", text}});
    QString reply;
    if (r.kind == ShowRequest::Kind::hide)
    {
        canvas_stop();
        window_->hide_canvas();
        reply = QStringLiteral("Canvas closed.");
    }
    else if (r.kind == ShowRequest::Kind::plan)
    {
        canvas_stop();
        window_->show_canvas();
        window_->canvas()->show_plan();
        reply = window_->canvas()->plan()->has_mission() ? QStringLiteral("The mission plan is on the canvas.")
                                                          : QStringLiteral("No mission yet: the canvas shows an empty plan.");
    }
    else if (r.kind == ShowRequest::Kind::lidar)
    {
        const QString res = show_lidar(r.arg);
        reply = res.startsWith("OK") ? QStringLiteral("Showing the %1 on the canvas, live (drag to turn it).")
                                           .arg(r.arg.empty() ? QStringLiteral("3-D LiDARs") : q(r.arg))
                                     : QStringLiteral("I cannot show the LiDARs: ") + res.mid(7);
    }
    else if (r.kind == ShowRequest::Kind::model)
    {
        const QString res = show_model(r.arg);
        reply = res.startsWith("OK") ? QStringLiteral("Showing the 3-D model of %1 on the canvas (drag to turn it).")
                                           .arg(r.arg == "robot" ? QStringLiteral("the robot") : q(r.arg))
                                     : QStringLiteral("I cannot show that model: ") + res.mid(7);
    }
    else if (r.kind == ShowRequest::Kind::graph)
    {
        auto job = library_job("graph", r.arg.empty() ? QStringList{} : QStringList{q(r.arg)});
        if (not job.has_value()) reply = QStringLiteral("I cannot draw: the stock canvas scripts are missing.");
        else
        {
            job->title = r.arg.empty() ? QStringLiteral("working memory graph")
                                       : QStringLiteral("working memory around %1").arg(q(r.arg));
            const QString title = job->title;
            const QString err = draw_now(std::move(*job), false);
            reply = err.isEmpty() ? QStringLiteral("Showing the %1 on the canvas.").arg(title)
                                  : QStringLiteral("I could not draw the %1: %2").arg(title, err.trimmed().section('\n', -1));
        }
    }
    else
    {
        const bool cam = r.kind == ShowRequest::Kind::camera;
        auto job = library_job(cam ? "camera" : "layout", cam ? QStringList{q(r.arg)} : QStringList{});
        if (not job.has_value()) reply = QStringLiteral("I cannot draw: the stock canvas scripts are missing.");
        else
        {
            job->title = cam ? (r.arg == "zed" ? QStringLiteral("front camera (ZED)") : QStringLiteral("360 camera (Ricoh)"))
                             : QStringLiteral("room layout");
            job->live = true;
            const QString title = job->title;
            const QString err = draw_now(std::move(*job), false);
            reply = err.isEmpty() ? QStringLiteral("Showing the %1 on the canvas.").arg(title)
                                  : QStringLiteral("I could not draw the %1: %2").arg(title, err.section('\n', 0, 0));
        }
    }
    window_->append_system(reply);
    push_history({{"role", "assistant"}, {"content", reply}});
}

QString ChatSession::do_draw(const QString& tool, const QJsonObject& args)
{
    const QString stock = tool == "show" ? args.value("name").toString().trimmed() : QString();
    const QString script = tool == "draw" ? args.value("script").toString() : QString();
    QString title = args.value("title").toString().trimmed();
    // live: as asked; unasked, a stock camera/layout is live (it is a view of now), a script draws once.
    const QJsonValue lv = args.value("live");
    const bool live = lv.isBool() ? lv.toBool()
                      : lv.isString() ? lv.toString() == QStringLiteral("true")
                                      : (stock == "camera" or stock == "layout" or stock == "overlay");
    // show's args, without the drawing's name glued in front ("overlay:refrigerator_26", canvas_commands.h show_args)
    const QString show_arg = tool == "show" ? q(rc::chat::show_args(stock.toLower().toStdString(),
                                                                    args.value("args").toString().toStdString()))
                                            : args.value("args").toString();
    const QStringList extra = show_arg.split(' ', Qt::SkipEmptyParts);
    const auto fail = [this](const QString& why)
    {
        draw_failed_ = true;
        return QStringLiteral("ERROR: ") + why;
    };
    if (stock == "lidar")
    {
        // One sensor only when the PERSON named it: qwen3-vl passes 'helios' for "let me see the lidar points" 5/5,
        // whatever the tool description says, and the person then sees half the robot's LiDAR without asking.
        QString which = show_arg.trimmed().toLower();
        QString asked;
        for (auto it = history_.rbegin(); it != history_.rend(); ++it)
            if (it->value("role").toString() == "user") { asked = it->value("content").toString().toLower(); break; }
        if (not which.isEmpty() and not asked.contains(which)) which.clear();
        return show_lidar(which.toStdString());
    }
    if (stock == "model")
    {
        const QString res = show_model(show_arg.trimmed().toStdString());
        if (res.startsWith("ERROR")) draw_failed_ = false;   // not a script to fix: the model just reports it
        return res;
    }
    if (stock == "plan")
    {
        canvas_stop();
        window_->show_canvas();
        window_->canvas()->show_plan();
        return QStringLiteral("OK: the mission plan is on the canvas.");
    }
    CanvasJob job;
    bool savable = false;
    if (not script.trimmed().isEmpty())
    {
        const QString path = canvas_runner_.run_dir() + QStringLiteral("/script.py");
        QFile f(path);
        if (not f.open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text))
            return fail(QStringLiteral("cannot write the script: ") + f.errorString());
        f.write(script.toUtf8());
        f.close();
        job = CanvasJob{.title = title.isEmpty() ? QStringLiteral("drawing") : title, .script_path = path, .args = extra,
                        .source = script, .live = live, .wants_images = script.contains("image("),
                        .wants_graph = script.contains("graph(")};
        savable = true;
    }
    else if (not stock.isEmpty())
    {
        auto j = library_job(stock, extra);
        if (not j.has_value())
            return fail(QStringLiteral("no ready-made drawing '%1'; known: %2").arg(stock, canvas_library().join(", ")));
        job = std::move(*j);
        job.live = live;
        if (not title.isEmpty()) job.title = title;
    }
    else return fail(tool == "show" ? QStringLiteral("give the name of a ready-made drawing")
                                    : QStringLiteral("give the Python source in script"));
    const QString shown = job.title;
    const QString err = draw_now(std::move(job), savable);
    if (not err.isEmpty())
    {
        window_->append_system(QStringLiteral("canvas: the drawing failed"));
        return fail(err);
    }
    window_->append_system(QStringLiteral("canvas: %1%2").arg(shown, live ? QStringLiteral(" (live)") : QString()));
    return QStringLiteral("OK: '%1' is drawn on the canvas beside the chat%2.")
        .arg(shown, live ? QStringLiteral(", redrawn continuously") : QString());
}

QString ChatSession::do_table(const QJsonObject& args)
{
    // stock/table.py draws {title, header, rows} with rcanvas.draw_table: the model gives the words, never a script
    const QString title = args.value("title").toString().trimmed();
    const QJsonObject spec{{"title", title}, {"header", args.value("header")}, {"rows", args.value("rows")}};
    auto job = library_job("table", {QString::fromUtf8(QJsonDocument(spec).toJson(QJsonDocument::Compact))});
    if (not job.has_value()) return QStringLiteral("ERROR: the stock canvas scripts are missing.");
    job->title = title.isEmpty() ? QStringLiteral("table") : title;
    const QString shown = job->title;
    if (const QString err = draw_now(std::move(*job), false); not err.isEmpty())
    {
        window_->append_system(QStringLiteral("canvas: the table failed"));
        draw_failed_ = true;
        return QStringLiteral("ERROR: ") + err.trimmed().section('\n', -1);
    }
    window_->append_system(QStringLiteral("canvas: ") + shown);
    return QStringLiteral("OK: the table '%1' is on the canvas beside the chat.").arg(shown);
}

QString ChatSession::canvas_library_dir() const
{
    QString d = q(cfg_.canvas_library_dir);
    if (d.startsWith("~/")) d = QDir::homePath() + d.mid(1);
    return QFileInfo(d).absoluteFilePath();
}

namespace
{
/// The script body without the "# <title> — saved from the chat canvas <date>" header a library file carries.
QString script_body(const QString& src)
{
    if (src.startsWith("# ") and src.section('\n', 0, 0).contains(" — saved from the chat canvas ")) return src.section('\n', 1);
    return src;
}
}   // namespace

QString ChatSession::write_library_script(const QString& name, bool replace)
{
    const QString dir = canvas_library_dir();
    QDir().mkpath(dir);
    const QString body = script_body(canvas_job_.source);
    QString chosen = name;
    for (int k = 2; not replace and QFile::exists(dir + "/" + chosen + ".py"); ++k)
    {
        QFile old(dir + "/" + chosen + ".py");
        if (old.open(QIODevice::ReadOnly | QIODevice::Text) and script_body(QString::fromUtf8(old.readAll())) == body)
        {   // the same script again: keep the file, mark it used
            old.close();
            old.open(QIODevice::Append);
            old.setFileTime(QDateTime::currentDateTime(), QFileDevice::FileModificationTime);
            return chosen;
        }
        chosen = name.left(37) + "_" + QString::number(k);
    }
    QFile f(dir + "/" + chosen + ".py");
    if (not f.open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text)) return {};
    f.write(QStringLiteral("# %1 — saved from the chat canvas %2\n")
                .arg(canvas_job_.title, QDateTime::currentDateTime().toString(Qt::ISODate)).toUtf8());
    f.write(body.toUtf8());
    log_.write("draw_saved", QJsonObject{{"name", chosen}, {"title", canvas_job_.title}, {"dir", dir}});
    return chosen;
}

bool ChatSession::is_reserved_canvas_name(const QString& name) const
{
    return QFile::exists(canvas_runner_.canvas_dir() + "/stock/" + name + ".py") or name == "plan" or name == "model" or name == "lidar";
}

void ChatSession::auto_save_canvas_script()
{
    QString name = q(canvas_script_name(canvas_job_.title.toStdString()));
    if (name.isEmpty()) name = QStringLiteral("drawing");
    if (is_reserved_canvas_name(name)) name += QStringLiteral("_mine");
    const QString kept = write_library_script(name, false);
    if (not kept.isEmpty()) window_->append_system(QStringLiteral("canvas: kept as '%1'").arg(kept));
}

QString ChatSession::save_canvas_script(const QString& raw)
{
    const auto said = [this](const QString& line) { window_->append_system(QStringLiteral("canvas: ") + line); return line; };
    const QString name = q(canvas_script_name(raw.toStdString()));
    if (name.isEmpty()) return said(QStringLiteral("FAILED: give a name of letters, digits or _"));
    if (canvas_job_.source.isEmpty()) return said(QStringLiteral("FAILED: the canvas shows no script-drawn picture to save"));
    if (is_reserved_canvas_name(name)) return said(QStringLiteral("FAILED: '%1' is a ready-made drawing; choose another name").arg(name));
    if (write_library_script(name, true).isEmpty()) return said(QStringLiteral("FAILED: cannot write to ") + canvas_library_dir());
    return said(QStringLiteral("OK: saved as '%1'; show it by that name next time").arg(name));
}

QString ChatSession::do_look(const QJsonObject& args)
{
    const QString arg = args.value("camera").toString();
    const auto front = look_camera_is_front(arg);
    if (not front.has_value())
    {
        log_.write("look", QJsonObject{{"camera", arg}, {"ok", false}, {"reason", "unknown camera"}});
        return QStringLiteral("ERROR: unknown camera '%1' — use 'front' or '360'.").arg(arg);
    }
    const Camera cam = *front ? Camera::front : Camera::pano;
    auto frame = cameras_.grab(cam);
    if (not frame.has_value())
    {
        log_.write("look", QJsonObject{{"camera", arg}, {"ok", false}, {"reason", q(frame.error())}});
        window_->append_system(QStringLiteral("look: ") + q(frame.error()));
        return QStringLiteral("ERROR: ") + q(frame.error());
    }
    const int side = cam == Camera::front ? cfg_.look_max_side : cfg_.look_max_side_360;
    const auto img = prepare_image(frame->bgr, side, cfg_.look_jpeg_quality);
    if (not img.has_value())
    {
        log_.write("look", QJsonObject{{"camera", arg}, {"ok", false}, {"reason", "encode failed"}});
        return QStringLiteral("ERROR: camera not available: the frame could not be encoded.");
    }
    const QByteArray jpeg(reinterpret_cast<const char*>(img->jpeg.data()), static_cast<qsizetype>(img->jpeg.size()));
    const QString label = q(frame->label);
    look_jpeg_ = jpeg;
    log_.write("look", QJsonObject{{"camera", arg}, {"ok", true}, {"label", label}, {"age_ms", static_cast<qint64>(frame->age_ms)},
                                   {"src_w", frame->bgr.cols}, {"src_h", frame->bgr.rows}, {"w", img->width},
                                   {"h", img->height}, {"jpeg_bytes", static_cast<qint64>(img->jpeg.size())}});
    window_->append_system(QStringLiteral("looking through the %1 (%2x%3, %4 ms old)")
                               .arg(label).arg(img->width).arg(img->height).arg(frame->age_ms));
    return look_tool_result(label, frame->age_ms, img->width, img->height);
}

QString ChatSession::dispatch(const ToolCall& call, const char* origin, QString* reply)
{
    QString sink;
    QString& say = reply != nullptr ? *reply : sink;
    const GateResult r = validate(call, digest_.facts, cfg_.limits);
    log_.write("gate", QJsonObject{{"origin", origin}, {"tool", q(call.name)}, {"door", q(call.door)},
                                   {"distance_m", call.distance_m}, {"turn_deg", call.turn_deg}, {"ok", r.ok},
                                   {"command", q(r.command)}, {"reason", q(r.reason)}});
    if (not r.ok)
    {
        window_->append_system(QStringLiteral("Not possible: ") + q(r.reason));
        say = QStringLiteral("I can't do that: %1.").arg(q(r.reason));
        return QStringLiteral("REJECTED: ") + q(r.reason);
    }
    if (not r.reason.empty()) window_->append_system(q(r.reason));
    const bool sent = send_command(r.command, origin);
    say = sent ? QStringLiteral("Sent '%1' to the controller.").arg(q(r.command))
               : QStringLiteral("I could not send '%1'.").arg(q(r.command));
    return sent ? QStringLiteral("OK: '%1' sent to the controller.").arg(q(r.command))
                : QStringLiteral("FAILED: could not write the command to the graph.");
}

bool ChatSession::send_command(const std::string& command, const char* origin)
{
    const auto stamp = intention_.send(command);
    log_.write("intention_write", QJsonObject{{"command", q(command)}, {"origin", origin}, {"ok", stamp.has_value()},
                                              {"stamp", static_cast<qint64>(stamp.value_or(0))}});
    if (not stamp.has_value())
    {
        window_->append_system(QStringLiteral("Could not write the command '%1' to the graph.").arg(q(command)));
        return false;
    }
    sent_command_ = command;
    sent_stamp_ = *stamp;
    sent_this_turn_ = true;
    if (command.starts_with("move ") or command.starts_with("turn ")) last_relative_ = command;
    seen_state_ = "waiting";
    seen_step_.clear();
    seen_event_.clear();
    warned_unarmed_ = warned_unacked_ = reported_end_ = false;
    window_->append_system(QStringLiteral("→ sent to the controller: %1").arg(q(display_command(command))));
    std::println("[language_agent] command '{}' sent ({})", command, origin);
    return true;
}

// ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
// The controller's report on the last command, every 250 ms.
void ChatSession::tick_status()
{
    // Wakes queued on an EARLIER tick: by now the command's own end (robot_status, below) is in the history before the
    // wake, never after the model has been asked.
    drain_wakes();
    {   // whatever the mission's source: chat, remote_cmd.txt, the panel
        auto u = mission_watch_.poll();
        if (u.mission.has_value())
        {
            mission_progress_ = {};   // a new mission: the old one's progress is not its
            mission_ir_ = u.mission->first;
        }
        if (window_ and u.mission.has_value()) window_->set_plan(u.mission->first, QString::fromStdString(u.mission->second));
        if (u.progress.has_value()) on_mission_progress(*u.progress);   // + the STATE's mission line (ask_model)
        if (window_ and u.progress.has_value()) window_->set_plan_progress(*u.progress);
    }
    if (sent_command_.empty()) return;
    const IntentionStatus s = intention_.read();
    if (s.command != sent_command_ or s.stamp != sent_stamp_) return;   // our node was re-created
    // Until the controller reports on THIS stamp, s.state is "" (intention_node.cpp read()).
    const std::string state = s.state.empty() ? std::string("waiting") : s.state;
    const auto parts = split_bar(s.bt_state);
    const std::string step = parts.size() > 0 ? parts[0] : "";
    const std::string event = parts.size() > 1 ? parts[1] : "";
    const bool unarmed = parts.size() > 2 and parts[2] == "driving=off";

    if (state == "waiting" and not warned_unacked_ and rc::provenance::now_ms() - sent_stamp_ > 3000)
    {
        warned_unacked_ = true;
        window_->append_robot(controller_present_ ? "the controller has not picked the command up yet"
                                                  : "no controller is running to pick the command up");
        log_.write("intention_unacked", QJsonObject{{"command", q(display_command(sent_command_))}});
    }
    if (state == seen_state_ and step == seen_step_ and event == seen_event_) return;
    log_.write("intention_state", QJsonObject{{"command", q(display_command(sent_command_))}, {"state", q(state)}, {"bt_state", q(s.bt_state)}});

    // A mission (the chat's JSON) and the words about one (pause / unpause / cancel / resume) are told by the
    // progress lines of controller_mission (on_mission_progress); this node only repeats them, under the word's name.
    const bool about_mission = sent_command_.starts_with('{');
    const bool mission_word = sent_command_ == "pause" or sent_command_ == "unpause" or sent_command_ == "cancel"
                              or sent_command_ == "resume";
    if (mission_word)
    {
        // Only a refusal is news: the word was not taken (the mission ended meanwhile), the mission's own end is not.
        if (not reported_end_ and state.starts_with("failed") and not mission_progress_.status.starts_with("failed"))
        {
            reported_end_ = true;
            QString line = QStringLiteral("'%1' refused").arg(q(sent_command_));
            if (const auto bar = state.find('|'); bar != std::string::npos) line += " — " + q(state.substr(bar + 1));
            window_->append_robot(line);
        }
    }
    else if (state == "in_progress")
    {
        if (not about_mission and (step != seen_step_ or event != seen_event_))
        {
            QString line = q(step);
            if (not event.empty() and event != seen_event_) line += " — " + q(event);
            window_->append_robot(line);
        }
        if (unarmed and not warned_unarmed_)
        {
            warned_unarmed_ = true;
            window_->append_robot("the base is not armed: press Run in the controller window to let it drive");
        }
    }
    else if (not reported_end_ and (state == "completed" or state == "aborted" or state.starts_with("failed")))
    {
        reported_end_ = true;
        // stop / uncross END in "aborted" by design — that is their success, not a failure.
        const bool halt = sent_command_ == "stop" or sent_command_ == "uncross";
        const std::string shown = display_command(sent_command_);
        QString line = halt and state == "aborted" ? QStringLiteral("'%1' done").arg(q(shown))
                                                     : QStringLiteral("'%1' %2").arg(q(shown), q(state));
        if (not event.empty()) line += " — " + q(event);
        // A mission's end is already in the window as its progress lines (✓ / ✗ / ■): only the model is told here.
        // ★ Except a mission the controller REFUSED before its first step (final review I2): it has no progress lines
        //   at all, so the line is shown and the model is woken to tell the person (it said nothing about it yet).
        const auto refused = about_mission ? mission_refused_note(state, step, sent_title()) : std::nullopt;
        if (not about_mission or refused.has_value()) window_->append_robot(line);
        if (refused.has_value())
        {
            log_.write("wake_queued", QJsonObject{{"kind", "refused"}, {"note", q(*refused)}});
            wakes_.push(*refused);
        }
        push_history({{"role", "tool"}, {"tool_name", "robot_status"},
                      {"content", q(robot_status_text(shown, state, event))}});
    }
    seen_state_ = state;
    seen_step_ = step;
    seen_event_ = event;
}

void ChatSession::on_mission_progress(rc::mission::Progress now)
{
    rc::mission::Progress before = std::exchange(mission_progress_, now);
    if (before.serial != now.serial) before = {};   // another mission's snapshot is no baseline for this one
    // A mission already under way (or over) when this chat started is a baseline, not news: no lines, no wakes.
    if (not mission_primed_)
    {
        mission_primed_ = true;
        if (now.status.empty() or (now.t0 != 0 and now.t0 < start_ms_)) return;   // t0 = 0: started, not ticked yet
    }
    if (not window_) return;
    for (const auto& line : progress_lines(before, now, mission_ir_)) window_->append_robot(q(line));
    // ★ Only the chat's own missions wake the model: one from remote_cmd.txt or the panel is shown, never talked about.
    if (now.source != "chat") return;
    const auto queue = [this, &now](std::string kind, std::string note, std::string fixes = {})
    {
        log_.write("wake_queued", QJsonObject{{"kind", q(kind)}, {"mission", static_cast<qint64>(now.serial)}, {"note", q(note)}});
        wakes_.push(std::move(note), std::move(fixes));
    };
    // A watch's firings (spec 2026-11-14): one report wake per new object, its report text naming that object.
    auto topics = new_reports(before, now, mission_ir_);
    for (auto& w : new_watch_reports(before, now, mission_ir_)) topics.push_back(std::move(w.topic));
    if (not topics.empty())
    {
        // ★ The snapshot is taken NOW, as the step runs: the robot goes on moving while the model writes (spec §5.3).
        tick_digest();
        const std::string room = physical_room();
        auto objects = digest_.objects;
        if (room != digest_.facts.room)   // the first visit of a proto-room: `current` still names the room left
            for (auto& o : objects) o.in_current_room = not room.empty() and o.room == room;
        const std::string seen = answer_find_objects(std::move(objects), "", room);
        const auto skipped = skipped_steps(now, mission_ir_);   // a skipped go_to must not become "I have arrived"
        for (const auto& topic : topics) queue("report", report_wake(topic, room, seen, skipped));
    }
    if (now.status.starts_with("failed|") and not before.status.starts_with("failed|"))
        if (const auto note = failure_wake(now, mission_ir_); note.has_value())
            queue("failure", *note, std::format("m{}", now.serial));
    if (now.status == "completed" and before.status != "completed") queue("summary", summary_wake(now, mission_ir_));
}

// passage refs into remembered rooms → room refs, the form the controller can resolve after an eviction (passage_refs.h)
void ChatSession::rewrite_passages(rc::mission::Mission& m)
{
    if (const int n = rc::chat::doors_to_rooms(m.steps, digest_.facts.doors); n > 0)
        log_.write("doors_to_rooms", QJsonObject{{"n", n}});
    const auto topo = remembered_topology();
    if (not topo.has_value()) return;
    if (const int n = rc::chat::passages_to_rooms(m.steps, *topo); n > 0)
        log_.write("passages_to_rooms", QJsonObject{{"n", n}});
}

void ChatSession::drain_wakes()
{
    // ★ Never while a model request or a planner job is in flight: a wake is not the person speaking, so it must not
    //   resolve a plan (on_user_text's rule) nor interleave with a tool round.
    auto turn = next_idle_turn(held_, wakes_, llm_->busy() or planner_.has_value() or lamp_round_.has_value());
    if (not turn.has_value()) return;
    if (turn->from_person)
    {
        log_.write("user_unheld", QJsonObject{{"text", q(turn->text)}});
        wake_turn_ = false;
        draw_repairs_ = 0;
        lost_answers_ = 0;
        followup_plan_taken_ = claim_repaired_ = sent_this_turn_ = false;
        if (not ollama_ok_) ping_llm();
        push_history({{"role", "user"}, {"content", q(turn->text)}});
        ask_model(false);
        return;
    }
    const std::optional<std::string> note = std::move(turn->text);
    if (not wakes_.last_fixes().empty())
    {
        fix_key_ = wakes_.last_fixes();
        fix_turn_ = user_turn_;
    }
    log_.write("wake", QJsonObject{{"note", q(*note)}, {"fixes", q(wakes_.last_fixes())}});
    draw_repairs_ = 0;
    lost_answers_ = 0;
    if (not ollama_ok_) ping_llm();
    wake_turn_ = true;
    push_history({{"role", "user"}, {"content", q(wake_message(*note))}});
    ask_model(false);
}

std::string ChatSession::physical_room() const
{
    // ★ The SAME rule as the controller's `bind` (room_resolve.h physical_room, final review I1): the room whose robot
    //   RT is still LIVE is where the pose is being published, i.e. where the robot is, even while ltsm's `current`
    //   names the room it has just left. Otherwise the identity rule (= the digest's room).
    if (not G_) return digest_.facts.room;
    const std::string here = rc::room::physical_room_name(*G_);
    return here.empty() ? digest_.facts.room : here;
}

std::string ChatSession::sent_title() const
{
    const auto m = rc::mission::decode_json(sent_command_);
    return m.has_value() and not m->title.empty() ? m->title : std::string("the mission");
}

void ChatSession::mission_control(const MissionControl& act, const QString& text)
{
    QString reply = q(act.reply);
    log_.write("fast_path", QJsonObject{{"kind", "mission_control"}, {"status", q(mission_progress_.status)},
                                        {"word", q(act.word)}});
    if (not act.word.empty() and not send_command(act.word, "fast_path"))
        reply = QStringLiteral("I could not send '%1' to the controller.").arg(q(act.word));
    window_->begin_assistant();
    window_->append_token(reply);
    window_->end_assistant();
    push_history({{"role", "user"}, {"content", text}});
    push_history({{"role", "assistant"}, {"content", reply}});
}

// ── agent_control: start / stop / restart a fleet agent (fleet_control.h) ────────────────────────────────────────

namespace
{
const std::filesystem::path kProc{"/proc"};
std::int64_t fleet_now() { return static_cast<std::int64_t>(rc::provenance::now_ms()); }
}   // namespace

QString ChatSession::agent_log(const std::string& agent) const
{
    return QDir(q(cfg_.fleet_log_dir)).absoluteFilePath(q(agent) + QStringLiteral(".log"));
}

std::filesystem::path ChatSession::fleet_lock_path() const
{
    return not cfg_.fleet_lock.empty() ? std::filesystem::path(cfg_.fleet_lock)
               : std::filesystem::path(qEnvironmentVariable("XDG_RUNTIME_DIR", QStringLiteral("/tmp")).toStdString()) / "ai_fleet_tour.lock";
}

QString ChatSession::do_agent_control(const QJsonObject& args)
{
    const auto action = fleet::parse_action(args.value("action").toString().toStdString());
    const auto reply = [&](const QString& out)
    {
        log_.write("agent_control", QJsonObject{{"args", args}, {"result", out}});
        return out;
    };
    if (not action.has_value()) return reply(QStringLiteral("refused: action must be start, stop or restart"));
    if (fleet_op_.has_value())
        return reply(QStringLiteral("refused: still busy with %1 %2; wait until the chat tells it is done")
                         .arg(q(std::string(fleet::to_string(fleet_op_->action()))), q(fleet_op_->agent())));
    const auto agent = fleet::resolve_agent(args.value("agent").toString().toStdString(), fleet_policy_.agents);
    if (not agent.has_value()) return reply(QStringLiteral("refused: ") + q(agent.error()));
    const auto pids = fleet::find_pids(kProc, *agent);
    const std::int64_t now = fleet_now();
    const bool confirmed = fleet_confirmations_.confirmed(*action, *agent, user_turn_, now);
    const auto d = fleet::decide(*action, *agent, fleet_policy_, fleet::tour_running(fleet_lock_path(), kProc), not pids.empty(),
                                 confirmed);
    if (d.kind == fleet::Decision::Kind::refuse) return reply(QStringLiteral("refused: ") + q(d.text));
    // ★ No OK for a launch that cannot happen (live 2026-10-24): checked before the person is asked to confirm a
    //   restart, and before its SIGTERM.
    if (*action != fleet::Action::stop)
        if (const auto missing = fleet::missing_executable(fleet::agent_executable(cfg_.fleet_dir, *agent)))
            return reply(QStringLiteral("NOT DONE: ") + q(*missing) +
                         QStringLiteral(". Tell the person it cannot be started from the chat; do not say it is starting."));
    if (d.kind == fleet::Decision::Kind::ask)
    {
        fleet_confirmations_.ask(*action, *agent, user_turn_, now);
        return reply(QStringLiteral("NOT DONE: ask the person \"%1\" and call agent_control again with the same "
                                    "arguments only if they answer yes.").arg(q(d.text)));
    }
    if (*action != fleet::Action::start)
        for (int pid : pids) ::kill(pid, SIGTERM);   // never SIGKILL (fleet_control.h)
    fleet_op_.emplace(*action, *agent, now);
    window_->append_system(QStringLiteral("agents — %1 %2").arg(q(std::string(fleet::to_string(*action))), q(*agent)));
    if (const auto end = tick_fleet(); end.has_value())   // over at once (a failed launch, a stop already done)
        return reply((end->ok ? QStringLiteral("OK: ") : QStringLiteral("NOT DONE: ")) + q(end->note));
    fleet_timer_.start(250);   // the outcome takes seconds: a quarter-second look is enough
    const QString what = *action == fleet::Action::stop    ? QStringLiteral("SIGTERM sent to %1")
                         : *action == fleet::Action::start ? QStringLiteral("starting %1")
                                                           : QStringLiteral("restarting %1");
    return reply(QStringLiteral("OK: ") + what.arg(q(*agent)) +
                 QStringLiteral(". You will be told how it ended (a robot event); until then do not say it is running or "
                                "has stopped."));
}

std::optional<ChatSession::FleetEnd> ChatSession::tick_fleet()
{
    if (not fleet_op_.has_value())
    {
        fleet_timer_.stop();
        return std::nullopt;
    }
    const std::int64_t now = fleet_now();
    const std::string agent = fleet_op_->agent();
    const bool alive = not fleet::find_pids(kProc, agent).empty();
    bool up = false;
    if (fleet_op_->launched_ms() > 0)
        for (const auto& a : system_.agents())
            up = up or (a.name == agent and fleet::started_since(a, now - fleet_op_->launched_ms()));
    auto step = fleet_op_->tick(now, alive, up);
    bool ok = step.done and (step.report.find(" is up") != std::string::npos or
                             step.report.find("has stopped") != std::string::npos);
    if (step.launch and not launch_agent(agent))
    {
        step.done = true;
        ok = false;
        step.report = agent + " could not be launched from " + fleet::agent_executable(cfg_.fleet_dir, agent).string() + ".";
    }
    if (not step.done) return std::nullopt;
    QString msg = QStringLiteral("agents — ") + q(step.report);
    const QString log = ok ? QString{} : agent_log(agent);
    if (not ok) msg += QStringLiteral(" Its log: ") + log;
    log_.write("agent_control_done", QJsonObject{{"agent", q(agent)}, {"ok", ok}, {"report", msg}});
    window_->append_system(msg);
    const fleet::Action action = fleet_op_->action();
    fleet_op_.reset();
    fleet_timer_.stop();
    return FleetEnd{.ok = ok, .note = fleet::control_done_note(action, agent, ok, step.report, log.toStdString()), .agent = agent};
}

bool ChatSession::launch_agent(const std::string& agent)
{
    const auto path = fleet::agent_executable(cfg_.fleet_dir, agent);
    const QString exe = q(path.string());
    const QDir dir(q(path.parent_path().parent_path().string()));   // <agent>/, where etc/config.toml is
    if (not QFileInfo(exe).isExecutable()) return false;
    QDir().mkpath(q(cfg_.fleet_log_dir));
    QProcess p;
    p.setProgram(QStringLiteral("setsid"));   // its own session, as the tour scripts start it: it outlives the chat
    p.setArguments({exe, QStringLiteral("etc/config.toml")});
    p.setWorkingDirectory(dir.absolutePath());
    p.setStandardInputFile(QProcess::nullDevice());
    p.setStandardOutputFile(agent_log(agent), QIODevice::Append);
    p.setStandardErrorFile(agent_log(agent), QIODevice::Append);
    return p.startDetached();
}


void ChatSession::poll_test_inbox()
{
    if (cfg_.test_inbox.empty()) return;
    QFile f(q(cfg_.test_inbox));
    if (not f.exists()) return;
    if (inbox_offset_ < 0 or f.size() < inbox_offset_) { inbox_offset_ = f.size(); return; }   // start at the end; a truncated file restarts
    if (f.size() == inbox_offset_ or not f.open(QIODevice::ReadOnly)) return;
    f.seek(inbox_offset_);
    const QByteArray chunk = f.readAll();
    const qsizetype last_nl = chunk.lastIndexOf('\n');
    if (last_nl < 0) return;   // a partial line: wait for its newline
    inbox_offset_ += last_nl + 1;
    for (const QByteArray& line : chunk.left(last_nl).split('\n'))
        if (const QString t = QString::fromUtf8(line).trimmed(); not t.isEmpty())
        {
            log_.write("test_inbox", QJsonObject{{"text", t}});
            on_user_text(t);
        }
}
}
