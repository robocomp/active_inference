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
#include "genericworker.h"

#include <QSettings>

// ##################################################################################################
// ⚠ THIS GENERATED FILE HAS BEEN HAND-PATCHED. DO NOT RE-RUN robocompdsl WITHOUT RE-APPLYING IT.
//
// generated/ is not in robocompdsl's avoid_overwrite list (templateCPP/templatecpp.py:20-23), so a
// regeneration silently reverts the change below and re-arms a bug that damages the SHARED graph.
//
// The patch: ~GenericWorker() had a body that deletes every "grid"-typed node from every graph.
// See the comment on the destructor for why that is destructive for this particular agent.
// ##################################################################################################
/**
* \brief Default constructor
*/
GenericWorker::GenericWorker(const ConfigLoader& configLoader, TuplePrx tprx) : QObject()
{

    this->configLoader = configLoader;
    if (!this->configLoader.get<bool>("Component.Debug.Verbose")) {
        std::cout << "\033[32mINFO\033[0m Verbose mode is disabled" << std::endl;
        qInstallMessageHandler([](QtMsgType type, const QMessageLogContext& context, const QString& msg) {
                switch (type) {
                    case QtDebugMsg:   break; // Suppress qDebug()
                    case QtInfoMsg:    qInfo().noquote() << msg; break;
                    case QtWarningMsg: qWarning().noquote() << msg; break;
                    case QtCriticalMsg: qCritical().noquote() << msg; break;
                    case QtFatalMsg:   qFatal("%s", msg.toUtf8().constData()); break;
                    default: qInfo().noquote() << msg; break;
                }});
    }

    states["Initialize"] = std::make_unique<GRAFCETStep>("Initialize", BASIC_PERIOD, nullptr, std::bind(&GenericWorker::initialize, this));
    states["Compute"] = std::make_unique<GRAFCETStep>("Compute", configLoader.get<int>("Period.Compute"), std::bind(&GenericWorker::compute, this));
    states["Emergency"] = std::make_unique<GRAFCETStep>("Emergency", configLoader.get<int>("Period.Emergency"), std::bind(&GenericWorker::emergency, this));
    states["Restore"] = std::make_unique<GRAFCETStep>("Restore", BASIC_PERIOD, nullptr, std::bind(&GenericWorker::restore, this));

    states["Initialize"]->addTransition(states["Initialize"].get(), SIGNAL(entered()), states["Compute"].get());
    states["Compute"]->addTransition(this, SIGNAL(goToEmergency()), states["Emergency"].get());
    states["Emergency"]->addTransition(this, SIGNAL(goToRestore()), states["Restore"].get());
    states["Restore"]->addTransition(states["Restore"].get(), SIGNAL(entered()), states["Compute"].get());

    statemachine.addState(states["Initialize"].get());
    statemachine.addState(states["Compute"].get());
    statemachine.addState(states["Emergency"].get());
    statemachine.addState(states["Restore"].get());

    statemachine.setInitialState(states["Initialize"].get());

    connect(&hibernationChecker, SIGNAL(timeout()), this, SLOT(hibernationCheck()));


    agent_name = this->configLoader.get<std::string>("Agent.name");
    agent_id = this->configLoader.get<int>("Agent.id");

}

/**
* \brief Default destructor
*/
GenericWorker::~GenericWorker()
{
    save_window_settings();
    // ############################################################################################
    // HAND-PATCHED. The generated body was:
    //
    //     for (auto& [name, graphPtr] : Graphs)
    //         for (auto grid : graphPtr->get_nodes_by_type("grid"))
    //             graphPtr->delete_node(grid);
    //
    // i.e. on shutdown it deletes EVERY node of type "grid" from EVERY graph it holds. One of this
    // agent's graphs is the LIVE shared working graph, and residual_concept publishes a node NAMED
    // "residual" whose TYPE is still grid_node_type (residual_concept/src/specificworker.cpp:1683).
    // So the stock destructor would silently delete another agent's live node out of the shared
    // graph every time lthm_agent is stopped -- a node this agent neither created nor owns.
    //
    // lthm_agent creates no "grid" nodes and owns nothing to reap here, so the body is empty.
    // Deleting only what you created is the fleet's ownership rule; see CONCEPT_AGENT_LIFECYCLE.md
    // and common/owned_nodes/owned_nodes.h.
    //
    // ⚠ generated/ is NOT in robocompdsl's avoid_overwrite list (templateCPP/templatecpp.py:20-23),
    // so RE-RUNNING THE GENERATOR RESTORES THE DESTRUCTIVE VERSION. Re-apply this patch if you do.
    // ############################################################################################
}
void GenericWorker::killYourSelf()
{
    qDebug("Killing myself");
    emit kill();
}

/**
* \brief Change compute period of state
* @param state name of state
* @param period Period in ms
*/
void GenericWorker::setPeriod(const std::string& state, int period)
{
    auto it = states.find(state);
    if (it != states.end() && it->second != nullptr)
    {
        it->second->setPeriod(period);
        std::cout << "Period for state " << state << " changed to " << period << "ms" << std::endl << std::flush;
    }
    else
        std::cerr << "No change in the period, the state is not valid or not configured."<< std::endl;
}

int GenericWorker::getPeriod(const std::string& state)
{
    auto it = states.find(state);

    if (it == states.end() || it->second == nullptr)
    {
        std::cerr << "Invalid or unconfigured state: " << state << std::endl;
        return -1;
    }
    return it->second->getPeriod();
}

void GenericWorker::hibernationCheck()
{
    //Time between activity to activate hibernation
    static const int HIBERNATION_TIMEOUT = 5000;

    static std::chrono::high_resolution_clock::time_point lastWakeTime = std::chrono::high_resolution_clock::now();
    static int originalPeriod;
    static bool isInHibernation = false;

    // Update lastWakeTime by calling a function
    if (hibernation)
    {
        hibernation = false;
        lastWakeTime = std::chrono::high_resolution_clock::now();

        // Restore period
        if (isInHibernation)
        {
            this->setPeriod("Compute", originalPeriod);
            isInHibernation = false;
        }
    }

    auto now = std::chrono::high_resolution_clock::now();
    auto elapsedTime = std::chrono::duration_cast<std::chrono::milliseconds>(now - lastWakeTime);

    //HIBERNATION_TIMEOUT exceeded, change period
    if (elapsedTime.count() > HIBERNATION_TIMEOUT && !isInHibernation)
    {
        isInHibernation = true;
        originalPeriod = this->getPeriod("Compute");
        this->setPeriod("Compute", 500);
    }
}

void GenericWorker::hibernationTick(){
    hibernation = true;
}

std::shared_ptr<DSR::DSRViewer> GenericWorker::setupViewer(std::shared_ptr<DSR::DSRGraph> graph, const std::string& prefix, QMainWindow* parent)
{
    int current_opts = 0;
    DSR::DSRViewer::view main = DSR::DSRViewer::view::none;
    using opts = DSR::DSRViewer::view;

    // Estructura de datos para iterar las opciones (más limpio que muchos IFs)
    const std::vector<std::pair<std::string, opts>> options = {
        {"tree", opts::tree}, {"graph", opts::graph},
        {"2d", opts::scene}
    };

    for (const auto& [suffix, flag] : options) {
        if (this->configLoader.get<bool>(prefix + "." + suffix)) {
            current_opts |= flag;
            if (suffix == "graph") main = opts::graph;
        }
    }
    if (current_opts!=0)
        return std::make_shared<DSR::DSRViewer>(parent, graph, current_opts, main);
    else
        return nullptr;
};

void GenericWorker::initialize(){
    // Defer graph attachment until after domain validation and skip it for --startup-check.
    // Create graph
    auto surNames = configLoader.getSurNames("Agent");
    if (surNames.empty()) {
        int domain = this->configLoader.exists("Agent.domain") ? this->configLoader.get<int>("Agent.domain") : 0;
        auto [it, inserted] = Graphs.emplace("", std::make_shared<DSR::DSRGraph>(0, agent_name, agent_id,
                                        this->configLoader.get<std::string>("Agent.configFile"),
                                        true, domain));
        std::cout << "Graph loaded" << std::endl;
        G = it->second;
    }
    else {
        std::cout << "Multiple graphs found: " << surNames.size() << std::endl;
        for (std::string_view surName : surNames) {
            std::string name{surName};
            std::string prefix = "Agent." + name;

            Graphs.emplace(name, std::make_shared<DSR::DSRGraph>(0, agent_name, agent_id,
                                            configLoader.get<std::string>(prefix + ".configFile"),
                                            true,
                                            configLoader.get<int>(prefix + ".domain")));
            std::cout << "Graph " << name << " loaded" << std::endl;
        }
        G = Graphs.at(std::string(surNames.front()));
    }
    for (const auto& [name, Graph] : Graphs) {
        std::unique_ptr<QMainWindow> window = std::make_unique<QMainWindow>();
        window->setWindowTitle(QString("%1-%2|%3").arg(QString::fromStdString(agent_name)).arg(agent_id).arg(QString::fromStdString(name)));

        std::string prefix = "Agent";
        if (Graphs.size()>1)
            prefix += "." +name;

        std::shared_ptr<DSR::DSRViewer> viewer = setupViewer(Graph, prefix, window.get());
        if (viewer){
            graph_viewers.emplace(name, std::move(viewer));
            windows.emplace(name, std::move(window));
        }
    }

    if (auto *application = QCoreApplication::instance(); application != nullptr)
    {
        QObject::connect(application, &QCoreApplication::aboutToQuit, this, [this]() {
            save_window_settings();
        });
    }

    QTimer::singleShot(0, this, [this]() {
        restore_window_settings();
    });
};

    void GenericWorker::restore_window_settings()
    {
        QSettings settings(QStringLiteral("RoboComp"), QString::fromStdString(agent_name));

        for (const auto &[name, window] : windows)
        {
            if (window == nullptr)
                continue;

            settings.beginGroup(settings_group_name(name, agent_id));

            const QByteArray geometry = settings.value(QStringLiteral("geometry")).toByteArray();
            if (!geometry.isEmpty())
                window->restoreGeometry(geometry);

            const QByteArray state = settings.value(QStringLiteral("state")).toByteArray();
            if (!state.isEmpty())
                window->restoreState(state, kWindowStateVersion);

            settings.endGroup();
        }
    }

    void GenericWorker::save_window_settings() const
    {
        QSettings settings(QStringLiteral("RoboComp"), QString::fromStdString(agent_name));

        for (const auto &[name, window] : windows)
        {
            if (window == nullptr)
                continue;

            settings.beginGroup(settings_group_name(name, agent_id));
            settings.setValue(QStringLiteral("geometry"), window->saveGeometry());
            settings.setValue(QStringLiteral("state"), window->saveState(kWindowStateVersion));
            settings.endGroup();
        }

        settings.sync();
    }

    QString GenericWorker::settings_group_name(const std::string& graph_name, int agent_id)
    {
        const QString graph_suffix = graph_name.empty() ? QStringLiteral("default")
                                                        : QString::fromStdString(graph_name);
        return QStringLiteral("windows/%1/%2").arg(agent_id).arg(graph_suffix);
    }
