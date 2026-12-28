#include "../../common/human_appearance.h"
#include <QJsonArray>
#include "../../common/human_shadow.h"
#include "../../common/human_recognition.h"
#include <QDateTime>
#include <set>
#include <QVector3D>
#include <cmath>
#include <numbers>
#include <algorithm>
/** SpecificWorker -- lthm_agent. See specificworker.h. */

#include "specificworker.h"
#include "../../common/config_report/config_read.h"   // rc::cfg::Reader (SHARED)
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
#include <dsr/api/dsr_rt_api.h>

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
    rc::cfg::Reader(configLoader, "lthm_agent").req("Period.Compute", period,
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
    std::print("lthm_agent: SpecificWorker destroyed.\n");
}

void SpecificWorker::request_shutdown()
{
    if (shutting_down_.exchange(true))
        return;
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
    std::print("lthm_agent: initialize()\n");
    const int domain = configLoader.get<int>("Agent.lthm.domain");
    if (domain <= 0 || domain == configLoader.get<int>("Agent.dsr.domain"))
        qFatal("LTHM requires a dedicated positive DDS domain");
    shadow_=rc::cfg::Reader(configLoader,"lthm_agent").b("Memory.Shadow",false,
        "Compare human shadow fits and return isolated limb priors");
    memory_ = std::make_unique<lthm::Memory>(qEnvironmentVariable("LTHM_DB"),
        configLoader.get<int>("Memory.gap_ms"), configLoader.get<int>("Memory.group_ms"));
    GenericWorker::initialize();
    const auto graph_named = [this](const std::string& key) { const auto it = Graphs.find(key); return it == Graphs.end() ? nullptr : it->second; };
    const auto G_dsr = graph_named("dsr");
    const auto G_memory = graph_named("lthm");
    if (not G_dsr or not G_memory)
        qFatal("lthm_agent needs [Agent.dsr] (the live graph, domain 0) and [Agent.lthm] (the memory graph, domain 7)");
    if (G.get() != G_dsr.get())
        qFatal("G does not alias the \"dsr\" graph: the [Agent.*] sub-tables are read in sorted order, \"dsr\" must stay first");
    if (not G_memory->get_node("root").has_value())
        qFatal("the memory graph has no \"root\" node: check lthm_root.json and that the agent runs from its component root");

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
}

void SpecificWorker::emergency() {}

void SpecificWorker::restore() {}

int SpecificWorker::startup_check()
{
    std::cout << "Startup check" << std::endl;
    QTimer::singleShot(200, QCoreApplication::instance(), SLOT(quit()));
    return 0;
}

void SpecificWorker::compute()
{
    if (!operating_ || shutting_down_) return;
    try
    {
        if (const auto skeleton = G->get_node("skeleton"))
        {
            const auto frame = G->get_attrib_by_name<skeleton_frame_id_att>(*skeleton);
            const auto ids = G->get_attrib_by_name<skeleton_ids_att>(*skeleton);
            const auto count = G->get_attrib_by_name<skeleton_count_att>(*skeleton);
            // Skip the retained frame at join and repeated samples.
            if (frame && ids && count && frame_ && *frame > *frame_)
            {
                std::set<int> visible;
                const auto& tracks = ids->get();
                for (int i = 0; i < *count && i < int(tracks.size()); ++i)
                    visible.insert(std::lround(tracks[i]));
                std::vector<lthm::Observation> people;
                const auto rt = G->get_rt_api();
                for (const auto& person : G->get_nodes_by_type("person"))
                {
                    const auto id = G->get_attrib_by_name<person_id_att>(person);
                    if (!id || !visible.contains(*id) ||
                        !G->get_attrib_by_name<human_detection_alive_att>(person).value_or(false))
                        continue;
                    QJsonObject metrics{{"frame", *frame}};
                    if (shadow_ && std::count(tracks.begin(),tracks.end(),float(*id))==1)
                        if (auto t=G->get_attrib_by_name<skeleton_timestamp_ms_att>(*skeleton); t && *t)
                            metrics["capture_ms"]=qint64(*t);
                    // Match only the exact pose frame and an unambiguous tracker key.
                    if (auto views = G->get_attrib_by_name<skeleton_dinov3_s16_att>(*skeleton);
                        views && std::count(tracks.begin(),tracks.end(),float(*id)) == 1)
                    {
                        constexpr size_t stride = 387;
                        for (size_t j=0; j+stride<=views->size(); j+=stride)
                            if ((*views)[j]==*frame && (*views)[j+1]==*id)
                            {
                                QJsonArray vector;
                                for (size_t k=j+3; k<j+stride; ++k) vector.append((*views)[k]);
                                metrics["dinov3"] = vector;
                                metrics["view_quality"] = (*views)[j+2];
                                if (auto hs=G->get_attrib_by_name<skeleton_region_hs_att>(*skeleton))
                                    for (size_t r=0;r+194<=hs->size();r+=194)
                                        if ((*hs)[r]==*frame && (*hs)[r+1]==*id)
                                        {
                                            QJsonArray bins;
                                            for (size_t k=r+2;k<r+194;++k) bins.append((*hs)[k]);
                                            metrics["region_hs"]=bins;
                                            break;
                                        }
                            }
                    }
                    if (auto bones = G->get_attrib_by_name<human_bones_m_att>(person))
                    {
                        QJsonArray lengths;
                        for (float v : *bones) lengths.append(v);
                        metrics["bones_m"] = lengths;
                    }
                    auto add = [&](const char* key, auto v) {
                        if (v && std::isfinite(*v)) metrics[key] = *v;
                    };
                    add("generation", G->get_attrib_by_name<model_generation_att>(person));
                    add("confidence", G->get_attrib_by_name<human_detection_confidence_att>(person));
                    add("uncertainty", G->get_attrib_by_name<model_uncertainty_att>(person));
                    add("energy", G->get_attrib_by_name<free_energy_att>(person));
                    if (auto posture = G->get_attrib_by_name<human_posture_att>(person))
                        metrics["posture"] = QString::fromStdString(*posture);
                    if (auto motion = G->get_attrib_by_name<human_motion_att>(person))
                        metrics["motion"] = QString::fromStdString(*motion);
                    if (auto speed = G->get_attrib_by_name<human_speed_mps_att>(person); speed && *speed >= 0)
                        metrics["speed_mps"] = *speed;
                    // human_concept publishes BODY_18 joints in room coordinates.
                    if (auto mesh = G->get_attrib_by_name<mesh_vertices_att>(person);
                        mesh && mesh->get().size() == 54)
                    {
                        const auto& xyz = mesh->get();
                        auto joint = [&](int i) {
                            return QVector3D(xyz[3*i],xyz[3*i+1],xyz[3*i+2]);
                        };
                        auto angle = [&](const char* key, QVector3D a, QVector3D b) {
                            if (!(a.length() > .05f && b.length() > .05f)) return;
                            const float dot = QVector3D::dotProduct(a.normalized(), b.normalized());
                            if (std::isfinite(dot))
                                metrics[key] = std::acos(std::clamp(dot,-1.f,1.f)) * 180.0 / std::numbers::pi;
                        };
                        angle("right_knee_deg", joint(8)-joint(9), joint(10)-joint(9));
                        angle("left_knee_deg", joint(11)-joint(12), joint(13)-joint(12));
                        angle("torso_deg", joint(1)-(joint(8)+joint(11))*.5f, QVector3D(0,0,1));
                    }
                    QStringList rooms;
                    std::optional<Eigen::Vector3d> position;
                    for (const auto& edge : G->get_edges_to_id(person.id()))
                        if (edge.type() == "RT")
                            if (auto parent = G->get_node(edge.from()); parent && parent->type() == "room")
                            {
                                rooms << QString::fromStdString(parent->name());
                                // Timestamp zero selects the newest entry in the RT history.
                                position = rt->get_translation(*parent, person.id(), 0);
                            }
                    if (rooms.size() == 1 && position && position->allFinite())
                    {
                        metrics["x_m"] = position->x();
                        metrics["y_m"] = position->y();
                        metrics["z_m"] = position->z();
                    }
                    people.push_back({QString::number(person.id()), QString::number(*id),
                                      rooms.size() == 1 ? rooms.front() : QString{}, metrics});
                }
                lthm::print_rows(memory_->observe(QDateTime::currentMSecsSinceEpoch(), people));
            }
            frame_ = frame;
        }

        if (shadow_) {
            try {
                memory_->ingestShadow(rc::shadow::read("fits"));
                if (!rc::shadow::write("priors",memory_->shadowPriors(QDateTime::currentMSecsSinceEpoch())))
                    qWarning()<<"Unable to write LTHM shadow priors";
            } catch (const std::exception &e) { qWarning()<<"LTHM shadow skipped"<<e.what(); }
        }
        const auto now = std::chrono::steady_clock::now();
        if (now < refresh_) return;
        refresh_ = now + std::chrono::seconds(2);
        lthm::print_rows(memory_->currentIdentities(QDateTime::currentMSecsSinceEpoch()));
        auto& graph = Graphs.at("lthm");
        const auto root = graph->get_node("root");
        if (!root) return;
        for (const auto& profile : memory_->list("profiles"))
        {
            const auto id = profile["id"].toInteger();
            const auto key = "lthm_person_" + std::to_string(id);
            const auto name = profile["name"].toString().toStdString();
            auto node = graph->get_node(key);
            if (!node)
            {
                auto p = DSR::Node::create<person_node_type>(key);
                graph->add_or_modify_attrib_local<person_name_att>(p, name);
                graph->add_or_modify_attrib_local<pos_x_att>(p, float(id) * 150.f);
                graph->add_or_modify_attrib_local<pos_y_att>(p, 150.f);
                if (!graph->insert_node(p)) continue;
                node = graph->get_node(key);
                if (!node) continue;
            }
            else if (auto old = graph->get_attrib_by_name<person_name_att>(*node); !old || old->get() != name)
            {
                graph->add_or_modify_attrib_local<person_name_att>(*node, name);
                graph->update_node(*node);
            }
            if (!graph->get_edge(root->id(), node->id(), "has"))
                graph->insert_or_assign_edge(DSR::Edge::create<has_edge_type>(root->id(), node->id()));
        }
    }
    catch (const std::exception& e) { qWarning() << "LTHM:" << e.what(); }
}
