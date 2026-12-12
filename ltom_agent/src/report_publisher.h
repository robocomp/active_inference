// Reported evidence in LTOM (spec 2026-12-08-reported-evidence-design.md §2, §4): what the person said about a door or a
// remembered object is published as one `metaconcept` `ltom_report_<stamp>` per report that is open (or was scored this
// session), under `root` by a `has` edge (no RT: a report has no pose), attributes report_* (cortex dsr_attr_name.h).
// Also here: scoring a report from the robot's own later evidence, and folding the open reports about REMEMBERED objects into
// Entry::report_logit (read by RecallPublisher). Main thread only.
#pragma once
#include "human.h"
#include "repertory.h"
#include "../../common/owned_nodes/owned_nodes.h"

#include <dsr/api/dsr_api.h>

#include <memory>
#include <set>
#include <string>

namespace ltom
{
inline const rc::owned::Spec kReportSpec{.agent = "ltom_agent", .name_prefix = "ltom_report_", .node_types = {"metaconcept"},
                                         .legacy_parent_types = {}, .affordance_prefix = {}};

/// What a report is worth now, in nats: the speaker's CURRENT reliability for its family against the generic prior.
double report_llr_of(const HumanBook& book, const ReportRecord& r);

class ReportPublisher
{
public:
    explicit ReportPublisher(std::shared_ptr<DSR::DSRGraph> G);
    /// Make the graph hold exactly the book's open reports (plus those scored since this publisher saw them open). `report_llr`
    /// is recomputed from the current reliability on every call. Writes only on change; touches only ltom_report_* nodes.
    void sync(const HumanBook& book);

private:
    std::shared_ptr<DSR::DSRGraph> G_;
    std::set<std::uint64_t> seen_open_;   // stamps this session saw open: their scored form stays on the graph
    std::set<std::string> warned_;
    void warn_once(const std::string& name, const char* what);
};

/// door_concept scores a door report on the door node (door_report_stamp / door_report_outcome). Each stamp scores once.
/// Returns how many reports were newly scored.
int score_door_reports(DSR::DSRGraph& G, HumanBook& book);

/// LTOM's own events about a remembered object (`gone|mem:<uid>`, `moved|mem:<uid>`), only those after the person spoke:
/// re-identified live (continued): gone scores 0, moved scores 1 when it is at a different place than remembered, else 0;
/// the robot's own look finds it absent (Entry::gone): both score 1. Returns how many were newly scored.
int score_object_reports(HumanBook& book, const Repertory& r);

/// Entry::report_logit = minus the sum of the LLRs of that object's OPEN gone/moved reports (a scored report is released:
/// the robot's own evidence has replaced it); 0 for every other entry.
void apply_object_reports(const HumanBook& book, Repertory& r);
}
