#ifndef SPECIFICWORKER_H
#define SPECIFICWORKER_H

#include <genericworker.h>
#include "memory.h"

#include "../../common/agent_presence_coordinator/agent_presence_coordinator.h"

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
    std::unique_ptr<lthm::Memory> memory_;
    bool shadow_ = false;
    std::optional<int> frame_;
    std::chrono::steady_clock::time_point refresh_{};
    bool operating_ = false;
    bool startup_check_flag = false;
    bool owned_nodes_cleaned_ = false;
    std::atomic<bool> shutting_down_{false};
    AgentPresenceCoordinator presence_coordinator_;

signals:
    void presenceReady();
    void presenceLost();
};

#endif // SPECIFICWORKER_H
