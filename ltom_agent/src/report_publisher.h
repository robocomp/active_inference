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

/// LTOM's own evidence about a remembered object (`gone|mem:<uid>`, `moved|mem:<uid>`), only after the person spoke, and only
/// PERCEPTION (C1, final review): (a) the memory's own uid lived again after the report and that life is over: gone -> 1 - the
/// owner's stated P(exists), moved -> P(different place) (1 - exp(-chi2/2) of the displacement, 1 in another room) of where it
/// was last seen against where it was remembered; (b) else a perception link (Move::seen_prob) to a live object whose life is
/// over: gone -> 1 - p, moved -> p * P(different place). The person's yes (Move::confirmed) and no (Entry::gone) score nothing.
/// Returns how many were newly scored.
int score_object_reports(HumanBook& book, const Repertory& r);

/// Entry::report_logit = minus the sum of the LLRs of that object's OPEN gone/moved reports (a scored report is released:
/// the robot's own evidence has replaced it); 0 for every other entry.
void apply_object_reports(const HumanBook& book, Repertory& r);
}
