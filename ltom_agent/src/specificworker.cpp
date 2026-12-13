/** SpecificWorker -- ltom_agent. See specificworker.h. */

#include "specificworker.h"
#include "../../common/viewers/graph_pan.h"
#include "thumbnail_view.h"

#include <QDialog>
#include <QVBoxLayout>

#include "../../common/config_report/config_read.h"   // rc::cfg::Reader (SHARED)
#include "graph_sightings.h"
#include "recall_select.h"
#include "../../common/room_resolve/room_resolve.h"
#include "../../common/owned_nodes/owned_nodes.h"
#include "repertory_io.h"

#include <QCoreApplication>
#include <QTimer>

#include <chrono>
#include <cstdio>
#include <cstdlib>   // std::_Exit -- crash-free terminal shutdown
#include <iostream>
#include <print>
#include <utility>
#include <thread>

#include <dsr/api/dsr_api.h>

// --- Constructor / Destructor ---

SpecificWorker::SpecificWorker(const ConfigLoader& configLoader, TuplePrx tprx, bool startup_check)
    : GenericWorker(configLoader, tprx), startup_check_flag(startup_check)
{
    if (startup_check_flag)
    {
        this->startup_check();
        return;
    }

    int period = 0;
    rc::cfg::Reader(configLoader, "ltom_agent").req("Period.Compute", period,
            "GRAFCET step period (ms) for every state of this agent's state machine");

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
    std::print("ltom_agent: SpecificWorker destroyed.\n");
}

void SpecificWorker::request_shutdown()
{
    if (shutting_down_.exchange(true))
        return;
    if (repertory_ and (repertory_->dirty() or book_.dirty())) save_now("exit");   // persist BEFORE the node cleanup / graph reset (nothing changed: keep .prev a real older generation)
    cleanup_owned_nodes();     // our presence agent node on the live graph, through the shared coordinator ([Owns])
}

void SpecificWorker::terminal_shutdown()
{
    static std::atomic<bool> terminating{false};
    if (terminating.exchange(true))
        return;
    // Crash-free terminal exit (matches the fleet): cleanup, clean DDS teardown of every graph, then _Exit instead of
    // returning into the Ice communicator teardown + static destruction, whose cross-TU order aborts.
    request_shutdown();
    for (const auto& [name, g] : Graphs)
        if (g)
        {
            try { g->reset(); }
            catch (...) {}
        }
    std::cout.flush();
    std::cerr.flush();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));   // let the del-deltas reach peers
    std::_Exit(EXIT_SUCCESS);
}

// --- Initialisation ---

void SpecificWorker::initialize()
{
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::print("ltom_agent: initialize()\n");
    GenericWorker::initialize();
    if (const auto v = graph_viewers.find("ltom"); v != graph_viewers.end() and v->second)
        if (auto* gv = qobject_cast<DSR::GraphViewer*>(v->second->get_widget(DSR::DSRViewer::view::graph)))
        {
            rc::viewers::keep_pannable(gv);
            connect(gv, &DSR::GraphViewer::view_data_signal, this,
                    [this](std::uint64_t id, const std::string&) { show_thumbnails(id); }, Qt::QueuedConnection);
        }

    const auto graph_named = [this](const std::string& key) { const auto it = Graphs.find(key); return it == Graphs.end() ? nullptr : it->second; };
    const auto G_dsr = graph_named("dsr");
    const auto G_memory = graph_named("ltom");
    if (not G_dsr or not G_memory)
        qFatal("ltom_agent needs [Agent.dsr] (the live graph, domain 0) and [Agent.ltom] (the memory graph, domain 5)");
    if (G.get() != G_dsr.get())
        qFatal("G does not alias the \"dsr\" graph: the [Agent.*] sub-tables are read in sorted order, \"dsr\" must stay first");
    if (not G_memory->get_node("root").has_value())
        qFatal("the memory graph has no \"root\" node: check ltom_root.json and that the agent runs from its component root");

    // Heavy payloads are never read here.
    G->set_ignored_attributes<cam_rgb_att, cam_depth_att, laser_X_att, laser_Y_att, laser_Z_att>();

    presence_coordinator_.configure(configLoader, G, static_cast<std::uint32_t>(agent_id));
    presence_coordinator_.attach_state_machine(&statemachine);
    presence_coordinator_.set_transition_hooks({
        .request_presence_ready = [this]() { emit presenceReady(); },
        .request_presence_lost  = [this]() { emit presenceLost(); },
    });
    presence_coordinator_.set_peer_hooks({
        .on_peer_restarted = [](std::uint32_t id) { qInfo() << "[Presence] peer" << id << "restarted"; },
    });
    presence_coordinator_.set_lifecycle_hooks({
        .on_waiting_enter   = []() { qInfo("[SM] -> Waiting"); },
        .on_operating_enter = [this]()
        {
            operating_ = true;
            qInfo("[SM] -> Operating");
            if (not std::exchange(recall_swept_on_operating_, true)) sweep_stale_recalls();
        },
        .on_operating_loop  = [this]() { compute(); },
        .on_degraded_enter  = [this]()
        {
            operating_ = false;
            if (shutting_down_) return;
            // Debounce (CLAUDE.md): with no required peer this should never fire, but if [Presence] ever gains one,
            // a transient flap must not tear the agent down.
            qInfo("[SM] -> Degraded: required peer lost -- %d ms grace before shutdown", REQUIRED_LOSS_GRACE_MS);
            QTimer::singleShot(REQUIRED_LOSS_GRACE_MS, this, [this]()
            {
                if (shutting_down_) return;
                if (presence_coordinator_.all_required_ready())
                { qInfo("[SM] required peers recovered during grace -- staying alive"); return; }
                qWarning("[SM] required peer still missing after grace -- shutting down cleanly");
                terminal_shutdown();
            });
        },
    });
    presence_coordinator_.start();

    QObject::connect(QCoreApplication::instance(), &QCoreApplication::aboutToQuit,
                     this, &SpecificWorker::terminal_shutdown, Qt::UniqueConnection);

    // -- [LTOM] config. The poll period is Period.Compute (compute() runs once per Operating step) --
    const rc::cfg::Reader r(configLoader, "ltom_agent");
    params_.owner_grace_ms = r.i("LTOM.owner_grace_ms", 3000,
            "owner absence shorter than this is a flap; = presence heartbeat_timeout_ms");
    params_.save_period_s  = r.i("LTOM.save_period_s", 30, "repertory save period (s)");
    params_.repertory_path = r.s("LTOM.repertory_path", "etc/ltom_repertory.json", "repertory store of record");
    params_.csv_path       = r.s("LTOM.csv_path", "etc/ltom_repertory.csv", "repertory CSV for inspection");
    params_.classes        = r.v<std::string>("LTOM.classes", {"chair", "table", "bottle", "cabinet", "refrigerator", "hood", "nightstand", "bed", "toilet"},
            "object classes in scope (name prefix <class>_ and an object_uid)");
    params_.manifest_dir = r.s("LTOM.manifest_dir", "../common/concept_manifest",
            "class manifests (<class>.concept.toml): the footprint prior the one-vs-two merge of stored duplicates reads");
    class_footprints_ = ltom::load_class_footprints(params_.manifest_dir, params_.classes);
    std::println("[ltom] footprint prior for {} of {} classes from {} (others are never merged)", class_footprints_.size(),
                 params_.classes.size(), params_.manifest_dir);
    params_.recall_classes = r.v<std::string>("LTOM.recall_classes", {"chair", "table", "bottle", "cabinet", "refrigerator", "hood", "nightstand", "bed", "toilet"},
            "classes whose remembered, absent members are offered as ltom_recall_<uid> nodes in the current room");
    std::println("[ltom] config: owner grace {} ms, save {} s, {} class(es), repertory {}",
                 params_.owner_grace_ms, params_.save_period_s, params_.classes.size(),
                 params_.repertory_path);

    repertory_ = std::make_unique<ltom::Repertory>(params_.owner_grace_ms);
    const auto res = ltom::load_repertory(params_.repertory_path, *repertory_, &book_);
    repertory_->close_open_lives_as_gap();   // our own downtime is a gap, never a death
    save_blocked_ = res == ltom::LoadResult::blocked;
    if (save_blocked_)
        std::println(stderr, "⚠⚠ [ltom] a bad repertory file could not be moved aside: NOT SAVING until it is removed and the agent restarted");
    const char* how = res == ltom::LoadResult::loaded ? "loaded" : res == ltom::LoadResult::loaded_prev ? "loaded from .prev"
                    : res == ltom::LoadResult::missing ? "no file, starting empty"
                    : res == ltom::LoadResult::blocked ? "BAD FILE NOT MOVED ASIDE, saving disabled" : "UNREADABLE, starting empty";
    std::println("[ltom] repertory {}: {} ({} entries)", params_.repertory_path, how, repertory_->entries().size());
    std::println("[ltom] human at the chat: {}, {} thing(s) owned", book_.name().value_or("name not known"), book_.owned().size());
    G_memory_ = G_memory;
    memory_graph_ = std::make_unique<ltom::MemoryGraph>(G_memory);
    memory_graph_->sync(repertory_->entries(), {});     // retained objects show at once, fleet or no fleet
    human_graph_ = std::make_unique<ltom::HumanGraph>(G_memory);
    human_graph_->sync(book_, std::nullopt, repertory_.get());
    human_graph_->sync_questions(repertory_->questions());
    recall_pub_ = std::make_unique<ltom::RecallPublisher>(G);
    pref_pub_ = std::make_unique<ltom::PrefPublisher>(G);
    report_pub_ = std::make_unique<ltom::ReportPublisher>(G);
    sweep_stale_recalls();   // may run before leaked nodes finish syncing; the first Operating entry sweeps again
    inner_eigen_ = G->get_inner_eigen_api();   // once, on the main thread, after the graph is up

    rc::cfg::exempt_generated_prefixes();
    rc::cfg::registry().declare_complete("ltom_agent");
    rc::cfg::Reader(configLoader, "ltom_agent").publish("etc/config_effective.csv");
}

bool SpecificWorker::save_now(const char* why)
{
    if (not repertory_ or save_blocked_) return false;
    const bool ok = ltom::save_repertory(params_.repertory_path, *repertory_, &book_) and ltom::write_csv(params_.csv_path, *repertory_);
    if (ok) { repertory_->clear_dirty(); book_.clear_dirty(); }
    last_save_ = std::chrono::steady_clock::now();
    std::println("[ltom] saved ({}): {} entries{}", why, repertory_->entries().size(), ok ? "" : " -- WRITE FAILED");
    return ok;
}

void SpecificWorker::compute()
{
    if (not operating_ or shutting_down_ or not repertory_ or not inner_eigen_) return;

    const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();   // same clock as timestamp_creation
    const auto view = ltom::read_graph(*G, *inner_eigen_, params_.classes);
    const auto ch = repertory_->observe(view.alive, view.owners_present, view.present, now_ms);

    const auto log = [this](const char* what, const std::vector<std::uint64_t>& uids)
    {
        for (const auto uid : uids)
        {
            const auto& e = repertory_->entries().at(uid);
            const auto room = e.keyframes.empty() ? std::int64_t{-1} : e.keyframes.back().room_key;
            std::println("[ltom] {} {} uid={} room {}", what, e.name, uid, room);
        }
    };
    log("born", ch.born);
    log("reopened", ch.reopened);
    log("died", ch.died);
    log("owner_exit", ch.owner_exited);
    if (not ch.died.empty() or not ch.owner_exited.empty())   // FM1: a memory that just ended may be one already stored
        for (const auto& [keep, drop] : ltom::collapse_duplicates(*repertory_, class_footprints_))
            std::println("[ltom] merged uid={} into uid={} (same object: P(one) > 1/2)", drop, keep);

    for (auto& t : view.thumbs) repertory_->merge_thumb(t.key, t.bin, t.score, std::move(t.jpeg));
    if (memory_graph_) memory_graph_->sync(repertory_->entries(), view.present);

    // The human at the chat: the chat posts a claim only after the person's yes; LTOM records it and answers.
    // A claim stays up until the chat sees the answer, so it is read every cycle: applied and answered ONCE per stamp.
    // "recorded" is answered only after the file was written (an unsaved fact would be gone at the next restart);
    // a failed write is retried at the save period, not every cycle.
    if (const auto claim = ltom::read_claim(*G); claim.has_value() and claim->stamp != logged_claim_stamp_)
    {
        logged_claim_stamp_ = claim->stamp;
        const auto applied = book_.apply(*claim, *repertory_, now_ms);
        const bool saved = not book_.dirty() or save_now("human");
        last_answer_ = ltom::answer_after_save(applied, saved);
        std::println("[ltom] human claim {} -> {}", ltom::claim_kind_name(claim->kind), last_answer_->text);
    }
    if (human_graph_)
    {
        human_graph_->sync(book_, last_answer_, repertory_.get());
        human_graph_->sync_questions(repertory_->questions());   // changed object: what LTOM asks the person
    }

    // Reported evidence (2026-12-11): score the open reports from the robot's own later evidence (a door's own measurement, LTOM's
    // own events on a remembered object), fold the still-open ones about remembered objects into their existence, and publish them.
    {
        const int scored = ltom::score_door_reports(*G, book_) + ltom::score_object_reports(book_, *repertory_);
        if (scored > 0 and book_.dirty()) save_now("report outcome");
        ltom::apply_object_reports(book_, *repertory_);
        if (report_pub_) report_pub_->sync(book_);
    }

    // Place preferences (2026-12-08): the person's active ones, on the WORKING graph for the controller and the chat.
    // A "for now" preference lives as long as the chat does: no chat_intention node = the chat is gone.
    if (pref_pub_)
    {
        if (not G->get_node("chat_intention").has_value()) book_.drop_session_preferences();
        pref_pub_->sync(book_.active_preferences(),
                        [this](std::uint64_t uid) { return repertory_->live_name_for_memory(uid); });
    }

    // Recall nodes: the remembered, absent members of the offered classes, in the room the robot is in now.
    if (recall_pub_)
    {
        const auto room = rc::room::current_room(*G);
        const auto room_node = room ? G->get_node(*room) : std::nullopt;
        const auto key = room_node ? ltom::room_key_of(*G, *room_node) : std::nullopt;
        // RO1: ltom STATES every room it can be in: a proto room or one with no memory key offers nothing, and says so (a concept
        // agent waiting on the statement is never left waiting).
        recall_pub_->sync(ltom::recall_room(*G, room),
                          key and ltom::recall_room(*G, room).has_value()
                              ? ltom::select_recalls(*repertory_, *key, view.present, params_.recall_classes)
                              : std::vector<ltom::Recall>{},
                          room);
    }

    if ((repertory_->dirty() or book_.dirty()) and std::chrono::steady_clock::now() - last_save_ >= std::chrono::seconds(params_.save_period_s))
        save_now("period");
}

// "View data" on a node of the memory window: the object's retained views.
void SpecificWorker::show_thumbnails(std::uint64_t id)
{
    if (shutting_down_ or not G_memory_ or not repertory_) return;
    const auto node = G_memory_->get_node(id);
    if (not node or node->type() != "object") return;
    const auto entry = std::ranges::find_if(repertory_->entries(), [&](const auto& kv) { return kv.second.name == node->name(); });
    if (entry == repertory_->entries().end()) return;
    if (thumbnail_popup_) thumbnail_popup_->close();
    const auto window = windows.find("ltom");
    thumbnail_popup_ = new QDialog(window != windows.end() ? window->second.get() : nullptr);
    thumbnail_popup_->setAttribute(Qt::WA_DeleteOnClose);
    thumbnail_popup_->setWindowTitle(QString::fromStdString(node->name()));
    (new QVBoxLayout(thumbnail_popup_))->addWidget(ltom::make_thumbnail_view(entry->second, thumbnail_popup_));
    thumbnail_popup_->show();
}

// A crashed or SIGKILLed previous run leaves its recall nodes behind (CLAUDE.md "Startup stale-sweep").
void SpecificWorker::sweep_stale_recalls()
{
    rc::owned::remove_instance_nodes(*G, ltom::kRecallSpec);
    rc::owned::remove_instance_nodes(*G, ltom::kStatementSpec);   // RO1: a stale "offers resolved" would vouch for a dead ltom
    rc::owned::remove_instance_nodes(*G, ltom::kReportSpec);   // LTOM republishes the open ones from its file
    rc::owned::remove_instance_nodes(*G, ltom::kPrefSpec);   // LTOM republishes the active ones from its file
}

void SpecificWorker::emergency() {}

void SpecificWorker::restore() {}

int SpecificWorker::startup_check()
{
    std::cout << "Startup check" << std::endl;
    QTimer::singleShot(200, QCoreApplication::instance(), SLOT(quit()));
    return 0;
}
