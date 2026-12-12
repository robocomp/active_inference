/*
 * SpecificWorker -- ltom_agent (2026-11-01). Long-term object memory. An OBSERVER that offers ltom_recall_* metaconcept nodes: it never writes an object node,
 * never decides identity, and no concept agent requires it.
 *
 * Task 1 (skeleton): joins the live graph (domain 0), publishes its agent node "ltom_agent 28" through the shared
 * presence coordinator (nothing required), reads its [LTOM] config, computes nothing, and exits cleanly on
 * SIGTERM/SIGINT (never kill -9). Later tasks add the observe / consolidate / persist logic in compute().
 *
 * TWO graphs: [Agent.dsr] (G, the live graph, domain 0) and [Agent.ltom] (the memory graph, domain 5, shown in the viewer).
 */

#ifndef SPECIFICWORKER_H
#define SPECIFICWORKER_H

#include <genericworker.h>

#include "../../common/agent_presence_coordinator/agent_presence_coordinator.h"

#include "repertory.h"
#include "entry_merge.h"
#include "recall_publisher.h"
#include "pref_publisher.h"
#include "report_publisher.h"
#include "memory_graph.h"
#include "human.h"
#include "human_graph.h"

#include <QDialog>
#include <QPointer>

#include <atomic>
#include <chrono>
#include <memory>
#include <string>
#include <vector>

class SpecificWorker : public GenericWorker
{
Q_OBJECT
public:
    SpecificWorker(const ConfigLoader& configLoader, TuplePrx tprx, bool startup_check);
    ~SpecificWorker();

public slots:
    void initialize();
    void compute();
    void emergency();
    void restore();
    int  startup_check();

private:
    // -- Presence protocol (CLAUDE.md "Presence protocol") --
    void waiting_enter();
    void waiting_loop();
    void operating_enter();
    void operating_loop();
    void degraded_enter();
    void degraded_loop();
    void cleanup_owned_nodes();
    void request_shutdown();
    void terminal_shutdown();
    static constexpr int REQUIRED_LOSS_GRACE_MS = 3000;

    // -- [LTOM] config (read in initialize()). The poll period is Period.Compute (one source of truth) --
    struct Params
    {
        int owner_grace_ms = 3000;
        int save_period_s = 30;
        std::string repertory_path = "etc/ltom_repertory.json";
        std::string csv_path = "etc/ltom_repertory.csv";
        std::vector<std::string> classes;
        std::string manifest_dir = "../common/concept_manifest";
        std::vector<std::string> recall_classes;   // classes whose remembered, absent members are offered as recall nodes
    };
    Params params_;

    // -- observe / consolidate / persist (Tasks 2-4) --
    bool save_now(const char* why);   ///< false when blocked or the write failed
    std::unique_ptr<ltom::Repertory> repertory_;
    ltom::ClassFootprints class_footprints_;   // FM1: the classes' footprint priors (manifests) for the duplicate merge
    std::unique_ptr<DSR::InnerEigenAPI> inner_eigen_;   // created ONCE in initialize(), on the main thread (owns the ts==0 cache)
    std::unique_ptr<ltom::RecallPublisher> recall_pub_;
    std::unique_ptr<ltom::PrefPublisher> pref_pub_;
    std::unique_ptr<ltom::ReportPublisher> report_pub_;
    std::unique_ptr<ltom::MemoryGraph> memory_graph_;   // the window onto the repertory (domain 5)
    std::shared_ptr<DSR::DSRGraph> G_memory_;
    // The human at the chat (spec 2026-11-11-human-model): kept in the repertory file, shown as human_1 on G_memory_.
    ltom::HumanBook book_;
    std::optional<ltom::Answer> last_answer_;            // LTOM's answer to the chat's last claim
    std::uint64_t logged_claim_stamp_ = 0;               // the claim already logged (the chat leaves it up until answered)
    std::unique_ptr<ltom::HumanGraph> human_graph_;
    QPointer<QDialog> thumbnail_popup_;
    void show_thumbnails(std::uint64_t id);
    bool recall_swept_on_operating_ = false;            // the post-sync stale sweep runs once, on the first Operating entry
    void sweep_stale_recalls();
    bool save_blocked_ = false;                         // load could not move a bad file aside: never save over the good copy
    bool operating_ = false;                            // compute() polls only while the presence SM is Operating
    std::chrono::steady_clock::time_point last_save_{std::chrono::steady_clock::now()};

    bool startup_check_flag = false;
    bool owned_nodes_cleaned_ = false;
    std::atomic<bool> shutting_down_{false};
    AgentPresenceCoordinator presence_coordinator_;

signals:
    void presenceReady();
    void presenceLost();
};

#endif // SPECIFICWORKER_H
