#include "report_publisher.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <map>
#include <print>
#include <string_view>

namespace ltom
{
namespace
{
constexpr std::string_view kPrefix = "ltom_report_";
constexpr std::string_view kMem = "mem:";

std::string name_of(std::uint64_t stamp) { return std::string(kPrefix) + std::to_string(stamp); }

std::optional<std::uint64_t> memory_uid(std::string_view target)
{
    if (not target.starts_with(kMem)) return std::nullopt;
    target.remove_prefix(kMem.size());
    std::uint64_t uid = 0;
    const auto [end, ec] = std::from_chars(target.data(), target.data() + target.size(), uid);
    if (ec != std::errc{} or end != target.data() + target.size()) return std::nullopt;
    return uid;
}

bool is_object_report(const ReportRecord& r)
{
    return r.report.predicate == rc::reported::Predicate::gone or r.report.predicate == rc::reported::Predicate::moved;
}

// P(the live object is at a different place than remembered): 1 in another room, else the 2-dof chi2 CDF of the floor
// displacement against the two estimates' own variances, 1 - exp(-chi2/2). Soft, no cutoff.
double p_different_place(const Keyframe& from, const Keyframe& to)
{
    if (from.room_key != to.room_key) return 1.0;
    const auto term = [](double d, double v) { return v > 0 ? d * d / v : (d == 0 ? 0.0 : INFINITY); };
    const auto& a = from.pose;
    const auto& b = to.pose;
    const double chi2 = term(a.x - b.x, a.vx + b.vx) + term(a.y - b.y, a.vy + b.vy);
    return 1.0 - std::exp(-chi2 / 2.0);
}
}   // namespace

double report_llr_of(const HumanBook& book, const ReportRecord& r)
{
    const auto fam = rc::reported::family_of(r.report.predicate);
    return rc::reported::report_llr(family_reliability(book.human().reports, fam));
}

ReportPublisher::ReportPublisher(std::shared_ptr<DSR::DSRGraph> G) : G_(std::move(G)) {}

void ReportPublisher::warn_once(const std::string& name, const char* what)
{
    if (warned_.insert(name + "|" + what).second) std::println(stderr, "[ltom] report node {}: {}", name, what);
}

void ReportPublisher::sync(const HumanBook& book)
{
    struct Want { const ReportRecord* rec; float llr; };
    std::map<std::string, Want> want;
    for (const auto& r : book.human().reports)
    {
        if (r.stamp == 0) continue;
        if (is_open(r)) seen_open_.insert(r.stamp);
        // open, or scored since this session saw it open; a superseded report is closed unscored: its node goes (it stops folding)
        if (is_open(r) or (r.outcome.has_value() and seen_open_.contains(r.stamp)))
            want.insert_or_assign(name_of(r.stamp), Want{&r, static_cast<float>(report_llr_of(book, r))});
    }
    std::set<std::string> held;
    for (auto& n : G_->get_nodes_by_type("metaconcept"))
    {
        if (not n.name().starts_with(kPrefix)) continue;
        const auto it = want.find(n.name());
        if (it == want.end() or held.contains(n.name())) { G_->delete_node(n.id()); continue; }
        held.insert(n.name());
        const auto& [rec, llr] = it->second;
        bool changed = false;
        if (G_->get_attrib_by_name<report_llr_att>(n) != std::optional<float>{llr})
        {
            G_->add_or_modify_attrib_local<report_llr_att>(n, llr);
            changed = true;
        }
        if (rec->outcome.has_value() and G_->get_attrib_by_name<report_outcome_att>(n) != rec->outcome)
        {
            G_->add_or_modify_attrib_local<report_outcome_att>(n, *rec->outcome);
            changed = true;
        }
        if (changed and not G_->update_node(n)) warn_once(n.name(), "update_node failed");
    }
    for (const auto& [name, w] : want)
    {
        if (held.contains(name)) continue;
        const auto root = G_->get_node("root");
        if (not root) { warn_once(name, "no root node"); return; }
        auto n = DSR::Node::create<metaconcept_node_type>(name);
        G_->add_or_modify_attrib_local<parent_att>(n, root->id());
        G_->add_or_modify_attrib_local<level_att>(n, 1);
        G_->add_or_modify_attrib_local<report_predicate_att>(n, std::string(rc::reported::predicate_name(w.rec->report.predicate)));
        G_->add_or_modify_attrib_local<report_target_att>(n, w.rec->report.target);
        G_->add_or_modify_attrib_local<report_llr_att>(n, w.llr);
        G_->add_or_modify_attrib_local<report_words_att>(n, w.rec->said.words);
        G_->add_or_modify_attrib_local<report_said_ms_att>(n, static_cast<std::uint64_t>(w.rec->said.t_ms));
        if (w.rec->outcome.has_value()) G_->add_or_modify_attrib_local<report_outcome_att>(n, *w.rec->outcome);
        const auto id = G_->insert_node(n);
        if (not id) { warn_once(name, "insert_node failed"); continue; }
        G_->insert_or_assign_edge(DSR::Edge::create<has_edge_type>(root->id(), *id));
    }
}

int score_door_reports(DSR::DSRGraph& G, HumanBook& book)
{
    int scored = 0;
    for (auto& n : G.get_nodes_by_type("object"))
    {
        if (not n.name().starts_with("door")) continue;
        const auto stamp = G.get_attrib_by_name<door_report_stamp_att>(n);
        const auto outcome = G.get_attrib_by_name<door_report_outcome_att>(n);
        if (not stamp or not outcome) continue;
        if (not std::isfinite(*outcome) or *outcome < 0.f or *outcome > 1.f) continue;   // a soft count is in [0, 1]
        // M2: the stamp must name a DOOR report (a door's measurement says nothing about an object report).
        const auto& rs = book.human().reports;
        const auto rec = std::ranges::find(rs, *stamp, &ReportRecord::stamp);
        if (rec == rs.end() or rc::reported::family_of(rec->report.predicate) != rc::reported::Family::door) continue;
        if (book.score_report(*stamp, *outcome)) ++scored;
    }
    return scored;
}

namespace
{
// The latest keyframe of `e` (its last known place); nullopt = never placed.
std::optional<Keyframe> last_keyframe(const Entry& e)
{
    if (e.keyframes.empty()) return std::nullopt;
    return *std::ranges::max_element(e.keyframes, {}, &Keyframe::t_ms);
}

// Where the memory was when the person spoke: its latest keyframe before said_ms (nullopt = it had none then).
std::optional<Keyframe> remembered_at(const Entry& e, std::int64_t said_ms)
{
    std::optional<Keyframe> best;
    for (const Keyframe& k : e.keyframes)
        if (k.t_ms <= said_ms and (not best.has_value() or k.t_ms > best->t_ms)) best = k;
    return best;
}

// A life that began or ran after the person spoke and is now over: perception's last word on it is final.
bool ended_after(const Entry& e, std::int64_t said_ms)
{
    return not e.lives.empty() and e.lives.back().end != End::alive and e.lives.back().last_seen_ms >= said_ms;
}

// The robot's own outcome for one open object report, or nullopt while perception has not finished speaking.
//  (a) The memory's OWN uid lived again after the report: gone -> 1 - the owner's stated P(exists) at the end of that life;
//      moved -> P(different place) of where it was seen last against where it was remembered when the person spoke.
//  (b) Else, a perception link to a live object whose life is over: soft with the link's PERCEPTUAL p (seen_prob):
//      gone -> 1 - p; moved -> p * P(different place). The person's yes/no to LTOM's question never enters (it is a claim).
std::optional<double> object_outcome(const ReportRecord& rec, const Entry& e, const Repertory& r)
{
    const bool gone = rec.report.predicate == rc::reported::Predicate::gone;
    const auto was = remembered_at(e, rec.said.t_ms);
    if (ended_after(e, rec.said.t_ms))
    {
        if (gone) return e.exist_prob.has_value() ? std::optional<double>{1.0 - *e.exist_prob} : std::nullopt;
        const auto now = last_keyframe(e);
        if (not was.has_value() or not now.has_value()) return std::nullopt;
        return p_different_place(*was, *now);
    }
    if (not e.continued_by.has_value() or e.moves.empty()) return std::nullopt;
    const Move& mv = e.moves.back();
    if (not mv.seen_prob.has_value()) return std::nullopt;
    const auto live = r.entries().find(mv.live_uid);
    if (live == r.entries().end() or not ended_after(live->second, rec.said.t_ms)) return std::nullopt;
    const double p_link = *mv.seen_prob;
    if (gone) return 1.0 - p_link;
    const Keyframe to = last_keyframe(live->second).value_or(mv.to);
    return p_link * p_different_place(was.value_or(mv.from), to);
}
}   // namespace

int score_object_reports(HumanBook& book, const Repertory& r)
{
    // Collect first: scoring edits the book's records.
    std::vector<std::pair<std::uint64_t, double>> done;
    for (const auto& rec : book.human().reports)
    {
        if (not is_open(rec) or rec.stamp == 0 or not is_object_report(rec)) continue;
        const auto uid = memory_uid(rec.report.target);
        if (not uid) continue;
        const auto it = r.entries().find(*uid);
        if (it == r.entries().end()) continue;
        // The person's own "no" (Entry::gone) and "yes" (Move::confirmed) are their word, not the robot's look: neither scores.
        if (const auto o = object_outcome(rec, it->second, r); o.has_value()) done.emplace_back(rec.stamp, *o);
    }
    int scored = 0;
    for (const auto& [stamp, outcome] : done) scored += book.score_report(stamp, outcome) ? 1 : 0;
    return scored;
}

void apply_object_reports(const HumanBook& book, Repertory& r)
{
    std::map<std::uint64_t, double> logit;
    for (const auto& rec : book.human().reports)
    {
        if (not is_open(rec) or not is_object_report(rec)) continue;   // one open report per target (I3): one fold
        if (const auto uid = memory_uid(rec.report.target)) logit[*uid] -= report_llr_of(book, rec);
    }
    for (const auto& [uid, e] : r.entries())
    {
        const auto it = logit.find(uid);
        const double want = it == logit.end() ? 0.0 : it->second;
        if (e.report_logit != want) r.set_report_logit(uid, want);
    }
}
}
