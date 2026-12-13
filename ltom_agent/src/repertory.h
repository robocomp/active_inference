// Repertory: pure model of the long-term object memory (no DSR, no Qt).
// Entries are keyed by object_uid; each has lives (born..end), pose keyframes and the last sizes seen.
#pragma once
#include <optional>
#include <cstdint>
#include <algorithm>
#include <map>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ltom
{
struct Pose2 { double x = 0, y = 0, yaw = 0; double vx = 0, vy = 0, vyaw = 0; };   // room frame, m/rad; variances

// The identity link a concept agent publishes on a live object (same_as_uid / same_as_prob / left_spot_prob): the live
// object is believed to be the remembered `memory_uid`, moved (common/recall_match/identity_link.h).
struct LinkObs { std::uint64_t memory_uid = 0; float same_prob = 0.f, left_spot_prob = 0.f; };

struct Sighting
{
    std::uint64_t uid = 0;
    std::string cls, name;
    std::int64_t room_key = -1;
    Pose2 pose;
    float w = 0, d = 0, h = 0;
    float room_area_m2 = 0;   // the room's outline area (m2); 0 = no outline published yet
    std::int64_t born_ms = 0;
    std::string color_name;   // the owner's colour name (color_name attr); "" = not measured
    float color_prob = 0;
    std::optional<float> exist_prob;   // the owner's P(exists) (obj_exist_prob); nullopt = not stated
    std::optional<LinkObs> link;       // the owner's identity link; nullopt = none published
};

enum class End { alive, death, owner_exit, gap };

inline const char* end_name(End e)
{
    switch (e)
    {
        case End::alive: return "alive";
        case End::death: return "death";
        case End::owner_exit: return "owner_exit";
        case End::gap: return "gap";
    }
    return "alive";
}

struct Life { std::int64_t born_ms = 0, first_seen_ms = 0, last_seen_ms = 0, end_ms = -1; End end = End::alive; };
struct Keyframe { std::int64_t t_ms = 0, room_key = -1; Pose2 pose; };
// A move the memory holds (owner's choice B, spec 2026-11-15-changed-object): the memory continues as a live object
// elsewhere. `from` is the memory's last keyframe when linked, `to` the live object's. Confirmed = the owner said yes.
// question_stamp: the open question about this move (0 = none open); asked: a question about it was answered or closed,
// so it is never asked again (one question per change).
// seen_prob: what PERCEPTION last said about the link (the owner's same_prob), whatever the person answered: confirm_link
// forces prob = 1, so prob is the person's word once confirmed and seen_prob is the robot's own look (it scores the person's
// reports, report_publisher.h). nullopt = never stated (an older file).
struct Move { std::int64_t t_ms = 0; std::uint64_t live_uid = 0; Keyframe from, to; bool confirmed = false; float prob = 0.f;
              std::uint64_t question_stamp = 0; bool asked = false; std::optional<float> seen_prob; };
// The owner said the live object was NOT this memory: it is gone from that room (kept, so it can match elsewhere).
struct GoneFromRoom { std::int64_t t_ms = 0, room_key = -1; std::string words; };
struct Thumbnail { float score = 0.f; std::vector<std::uint8_t> jpeg; };

struct Entry
{
    std::uint64_t uid = 0;
    std::string cls, name;
    float w = 0, d = 0, h = 0;
    std::string color_name;   // latest measured name ("" = never measured); the owner's belief is already the fusion
    float color_prob = 0;
    // What the memory is worth: the owner's LATEST stated P(exists) (FM1) = its belief at the end of the object's life, which is
    // what a memory of it should carry. It is the posterior, so later evidence about the same entry (a later life of the uid, an
    // absence at recall) revises it. It was a time-average over every sighting (RO3), which stored hood_31 (died at p 0.05) at
    // 0.400: an average of a belief over time is how long the owner believed, not what it believed last. The duplicates that
    // RO3's average was protecting against (a real chair ending on a dip, re-born under a new uid) are now collapsed by
    // collapse_duplicates (entry_merge.h). nullopt = never stated (older file, or an owner that does not publish it).
    std::optional<float> exist_prob;
    double exist_sum = 0.0;          // the statements seen so far (sum of P(exists)) and how many: bookkeeping only, since FM1
    std::int64_t exist_n = 0;        // exist_prob is the latest statement, not exist_sum / exist_n
    std::int64_t n_sightings = 0;
    std::vector<Life> lives;
    std::vector<Keyframe> keyframes;
    std::map<int, Thumbnail> thumbs;   // viewing-angle bin -> the best view of the object from there
    std::optional<std::uint64_t> continued_by;   // on a memory: the live uid it continues as (an open or confirmed move)
    std::optional<std::uint64_t> continues;      // on the live uid's entry: the memory it continues
    std::vector<Move> moves;                     // on the memory; the last one is the current link while continued_by is set
    std::vector<GoneFromRoom> gone;
    // On a live uid's entry: the owner said they did not move it (their "no"). The owner is the only one who moves
    // things, so it is NEW: no memory may continue it, whichever the chair agent's MAP names next (moved_chair_4).
    bool said_new = false;
    // What the person's open reports about this REMEMBERED object add to its existence log-odds, in nats (negative: "it is gone",
    // "it moved"). Recomputed from the HumanBook every cycle (report_publisher.h apply_object_reports), never persisted; it is 0
    // again once the robot's own look has scored the report.
    double report_logit = 0;
    // The object frame the stored yaws and thumbnail bins are in (K2b, 2026-11-25). "" = as its producer wrote it, unstated.
    // kYawBackPlusY = +y is the object's BACK (the countable convention); written by the one-time chair migration
    // (yaw_migration.h), which also uses it to stay idempotent. Absent in older files.
    std::string yaw_convention;
};
inline constexpr std::string_view kYawBackPlusY = "back_plus_y";

// A question to the person about a move (derived from the open Move; persisted with it). again = the memory already
// holds a confirmed move (directly, or through the memory it continues).
struct Question { std::uint64_t stamp = 0; std::uint64_t memory_uid = 0, live_uid = 0; std::int64_t room_key = -1;
                  Keyframe old_kf, new_kf; bool again = false; };

struct Changes { std::vector<std::uint64_t> born, reopened, died, owner_exited; };

inline std::uint32_t owner_of(std::uint64_t uid) { return static_cast<std::uint32_t>(uid >> 40); }

// chi2_3(0.99). A record is a binary act, so some decision rule is unavoidable; this one scales with the
// estimate's own uncertainty (sum of both covariances) rather than a metric cutoff. Flagged in the plan.
constexpr double kKeyframeChi2 = 11.34;

// The owner said this memory was not the object seen in `room_key`: gone from it since its last keyframe there.
// A later keyframe in that room outdates the record (it was seen there again).
inline bool gone_from(const Entry& e, std::int64_t room_key)
{
    if (e.keyframes.empty()) return false;
    std::int64_t last_t = e.keyframes.front().t_ms;
    for (const Keyframe& k : e.keyframes) last_t = std::max(last_t, k.t_ms);
    for (const GoneFromRoom& g : e.gone)
        if (g.room_key == room_key and g.t_ms >= last_t) return true;
    return false;
}

class Repertory
{
public:
    explicit Repertory(std::int64_t owner_grace_ms) : grace_ms_(owner_grace_ms) {}

    // `present` = every in-scope uid on the graph, resolvable or not. A uid present but absent from `alive` is HELD
    // (no information is not absence): no update, no end, no pending.
    Changes observe(std::span<const Sighting> alive, const std::set<std::uint32_t>& owners_present,
                    const std::set<std::uint64_t>& present, std::int64_t now_ms);
    void close_open_lives_as_gap();     // at load: every alive life -> End::gap, end_ms = last_seen_ms
    const std::map<std::uint64_t, Entry>& entries() const { return entries_; }
    void set_report_logit(std::uint64_t uid, double logit)   // derived state: marks nothing dirty
    { if (const auto it = entries_.find(uid); it != entries_.end()) it->second.report_logit = logit; }
    void insert_loaded(Entry e);        // the loader's door; marks nothing dirty
    void merge_thumb(std::uint64_t uid, int bin, float score, std::vector<std::uint8_t> jpeg);   // keeps the better view; a uid not in memory is ignored
    // FM1: `dropped` is the same object as `survivor` (entry_merge.h decided it): its history, keyframes, views and sightings
    // join the survivor's, the survivor keeps the later belief, and the dropped uid leaves the memory.
    void absorb(std::uint64_t survivor, std::uint64_t dropped);
    // The room's outline area as last published (FM1): the density the one-vs-two comparison needs. nullopt = never seen with an outline.
    std::optional<float> room_area(std::int64_t room_key) const
    { const auto it = room_area_.find(room_key); return it == room_area_.end() ? std::nullopt : std::optional<float>{it->second}; }
    // The live node that continues memory `mem_uid` right now: the live uid it is linked to (`continued_by`) when that is on the
    // graph, else the memory's own uid when that is. "" = not live. The one association ltom_recall_* and the links already use.
    std::string live_name_for_memory(std::uint64_t mem_uid) const;
    bool dirty() const { return dirty_; }
    void clear_dirty() { dirty_ = false; }

    // The identity link (spec 2026-11-15-changed-object). record: both sides + an unconfirmed Move (from = the
    // memory's last keyframe, to = the live object's). confirm: the owner's yes. cut: the link is undone and its
    // unconfirmed Move dropped; with the owner's words (their "no") the memory is also marked gone from its room.
    void record_link(std::uint64_t memory_uid, std::uint64_t live_uid, std::int64_t now_ms, float prob = 0.f);
    void confirm_link(std::uint64_t memory_uid);
    void cut_link(std::uint64_t memory_uid, std::int64_t now_ms, std::string words);
    // Open questions, keyed by stamp. One opens when a held, unconfirmed link's sighting says the old spot is empty
    // (left_spot_prob > 1/2, the MAP of that binary) and its move was never asked; it closes when answered, when the
    // link is cut, or when the live object's life ends.
    std::map<std::uint64_t, Question> questions() const;
    // Closes the question `stamp` on `memory_uid`'s move; false when it is not open (stale, answered, or no link).
    bool close_question(std::uint64_t memory_uid, std::uint64_t stamp);

private:
    void tend_links(std::span<const Sighting> alive, std::int64_t now_ms);
    // asked = false when the live object only left with its owner (an agent restart): the move is asked when it is back.
    void close_questions_of_live(std::uint64_t live_uid, bool asked);
    struct Pending { std::int64_t vanish_ms; };
    std::int64_t grace_ms_;
    std::map<std::uint64_t, Entry> entries_;
    std::map<std::uint64_t, Pending> pending_;
    std::map<std::int64_t, float> room_area_;
    std::map<std::uint64_t, std::string> live_names_;   // the resolvable live uids of the last observe() -> node name
    bool dirty_ = false;
};
}
