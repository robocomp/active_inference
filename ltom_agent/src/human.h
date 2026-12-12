// HumanBook: pure model of the ONE human at the chat — their name and the objects they own (no DSR, no Qt).
// Spec: docs/superpowers/specs/2026-11-11-human-model-design.md. Every fact carries when it was said and the exact
// words; a name change and a retraction are kept as history, never deleted.
#pragma once
#include <cstdint>
#include <map>

#include "../../common/preferences/place_preferences.h"
#include "../../common/reported/reported.h"
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ltom
{
class Repertory;

struct Said { std::int64_t t_ms = 0; std::string words; };
struct Ownership
{
    std::uint64_t object_uid = 0;      // the repertory's stable id; chair_N is display only
    std::string cls, name_when_said;
    Said said;                         // confirmed in the chat before it is stored
    std::optional<Said> retracted;     // "that's not my chair": history, never deleted
};
// A belief learned from the person's answers (spec 2026-11-15-changed-object): dated records with their words, never
// a bare number. Keys: "moves_things" (the person moves things), "gets_moved:<memory uid>" (this object gets moved).
// forgotten: dated "forget that" requests; the records are dropped, the request is kept.
struct BeliefRecord { Said said; bool yes = false; std::uint64_t object_uid = 0; };
struct Belief { std::string key; std::vector<BeliefRecord> records; std::vector<Said> forgotten; };
struct NameRecord { std::string value; Said said; };
// A name the person gave to an object (id = the memory uid) or to a room (id = the room key, room_<key>) (2026-12-08).
// History, never deleted: the last record for (target, id) is the current name; an empty value removes it.
enum class Target { object, room };
struct GivenName { Target target = Target::object; std::uint64_t id = 0; std::string value; Said said; };
// A place preference the person stated ("never go into the bathroom", 2026-12-08): history, never deleted; the latest
// record per (kind, target) is the one in force unless retracted ("forget that"). Scope `now` records live only until
// the chat goes away and are never saved.
struct PrefRecord { rc::pref::PlacePreference pref; Said said; std::optional<Said> retracted; };
// What the person reported about a door or an object ("door_2 is shut", 2026-12-11): history, never deleted. outcome is
// the soft score (0..1) of the report once the robot has checked it; absent while open. The speaker's reliability is
// recomputed from these records (family_reliability), never stored. superseded_by: the stamp of a newer report by the same
// person on the same (family, target) that replaced this one while it was open (I3, final review): the person repeating an
// observation is not a second independent report, so this one is closed UNSCORED and stops folding (0 = not superseded).
struct ReportRecord { rc::reported::Report report; Said said; std::optional<float> outcome; std::uint64_t stamp = 0;
                     std::uint64_t superseded_by = 0; };
/// Open = still waiting for the robot's own check: it folds into the belief and can be scored.
inline bool is_open(const ReportRecord& r) { return not r.outcome.has_value() and r.superseded_by == 0; }
struct Human
{
    std::string id = "human_1", role = "developer";
    std::vector<NameRecord> names;     // last = current; earlier = history
    std::vector<Ownership> things;
    std::vector<Belief> beliefs;
    std::vector<GivenName> given;
    std::vector<PrefRecord> preferences;
    std::vector<ReportRecord> reports;
};
enum class ClaimKind { name, owns, disowns, moved, forget, names, names_room, prefers, observes };
// moved: value "yes|no|unknown:<question stamp>", object_uid = the memory asked about. forget: value = belief key.
// names: value = the given name ("" removes it), object_uid = the memory. names_room: the same, object_uid = the room key.
// observes: value = rc::reported::encode_claim ("door_shut|door_2", "gone|mem:41").
// prefers: value = rc::pref::encode_claim ("avoid_room|room_3|never|always"). forget "pref:<kind>:<target>" retracts one.
struct Claim { ClaimKind kind = ClaimKind::name; std::string value; std::uint64_t object_uid = 0; std::string words; std::uint64_t stamp = 0; };
struct Answer { std::uint64_t stamp = 0; std::string text; };   // "recorded" | "rejected: <reason>"

// "recorded" is said only when the file was written (review I4): an unsaved fact would be gone at the next restart.
inline Answer answer_after_save(Answer a, bool saved)
{
    if (a.text == "recorded" and not saved)
        a.text = "rejected: my memory file could not be written, so I would forget it when I restart";
    return a;
}

std::optional<ClaimKind> parse_claim_kind(std::string_view s);
const char* claim_kind_name(ClaimKind k);
// A given name as compared (never as stored): language_agent's norm_name (name_norm.h), so the chat and the memory
// apply one rule: "The Reading  Chair" == "reading chair", "la cocina" == "cocina".
std::string name_norm(std::string_view s);
// The speaker's reliability for one family: the generic prior plus the scored outcomes of that family's records.
rc::reported::Reliability family_reliability(std::span<const ReportRecord> reports, rc::reported::Family f);

class HumanBook
{
public:
    const Human& human() const { return human_; }
    std::optional<std::string> name() const;
    std::vector<const Ownership*> owned() const;
    std::optional<std::string> given_name(Target t, std::uint64_t id) const;
    std::map<std::uint64_t, std::string> given_names(Target t) const;   // current names only
    std::vector<rc::pref::PlacePreference> active_preferences() const;  // latest per (kind, target), not retracted
    void drop_session_preferences();                                    // the chat is gone: scope `now` ends
    // Repertory is written by a moved claim (the link is confirmed or cut, the question closed).
    Answer apply(const Claim& c, Repertory& r, std::int64_t now_ms);
    // The robot's own check of an open report (reported evidence): the first outcome for `stamp` is kept, a later one for the
    // same stamp changes nothing. True when it was newly scored.
    bool score_report(std::uint64_t stamp, double outcome);
    void set(Human h);
    bool dirty() const { return dirty_; }
    void clear_dirty() { dirty_ = false; }

private:
    Belief& belief(std::string_view key);
    Human human_;
    std::optional<Answer> last_;       // the last applied claim's answer (same stamp ⇒ same answer, no re-apply)
    bool dirty_ = false;
};
}
