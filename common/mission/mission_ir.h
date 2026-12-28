#pragma once
/*
 * mission_ir.h — the GROUNDED mission: the language language_agent and the controller speak (2026-10-17).
 * Design: language_agent/docs/mission_language_2026-10-13.md, §7 (extensibility, limits, syntax, v1 reservations).
 *
 * The IR is the step tree AFTER resolution: every reference is a node name, a passage id, an anchor or a pose; every
 * predicate names a graph fact and, when it is a probability, carries the decision boundary the user stated. The LLM
 * never writes it; the controller never sees anything less grounded. It travels as JSON in chat_intention's
 * `current_intention` (mission_json.h) and is shown to people as a DSL (mission_text.h). Both syntaxes are
 * driven by the registry below, so an op cannot exist in one place and not another.
 *
 * ★ THE IR STATES GOALS OVER OUTCOMES AND BELIEFS; OBJECT-SPECIFIC ACTIONS BELONG TO THE PRODUCERS (§7.1, §7.6).
 *   Which action is possible on which object, with what preconditions and expected information gain, is the
 *   producer's knowledge (the affordance protocol); which offer to take is the selector's choice. An op is justified
 *   only by a controller mechanism the selector cannot reach through a goal prior (point target, relative motion,
 *   wait, …). So a new concept agent is reachable without an IR change, and so is exploring an UNKNOWN object by
 *   manipulating it — the mission says `learn obj_12 until gain < x`, never which push or grasp to try.
 *   `cross` and `open` are LEGACY by this rule: door-specific verbs kept for Phase 1, to be replaced by
 *   `achieve in_room(R)` / `achieve door_open(D)` with door_concept owning the sequence (L4).
 *
 * ★ COMPATIBILITY (§7.1): an unknown op / ref kind / predicate rejects the WHOLE mission before anything moves; an
 *   unknown optional field is ignored; a field listed in `requires_fields` that this build does not know rejects;
 *   `v` must equal kVersion.
 *
 * ★ v1 RESERVATIONS (§7.4): step ids, `prefs` and (beyond `cross`/node refs) bindings are in the format so adding bindings,
 *   for_each and preferences later does not change the wire; v1's validate() refuses them as `unsupported:<name>`.
 *
 * ★ TERMINATION IS CHECKED BEFORE RUNNING: every loop carries a budget (repeat-until needs budget_s, explore needs
 *   budget_s). A `wait until` may still last until the person answers — `resume` ends it (§7.5).
 *
 * Pure: no graph, no Qt.
 */

#include <cstdint>
#include <format>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "mission_time.h"

namespace rc::mission
{

inline constexpr int kVersion = 1;

// ── Types ─────────────────────────────────────────────────────────────────────────────────────────────────────────

/// A pose in a room's frame, with its xy uncertainty (an anchor carries σ so the arrival tolerance can follow it).
struct Pose
{
    std::string room;
    double x = 0, y = 0, yaw = 0, sigma_xy = 0;
    bool operator==(const Pose&) const = default;
};

/// A grounded reference.
struct Ref
{
    enum class Kind
    {
        Node,      ///< a live node, by name: door_27, room_2, table_1
        Passage,   ///< "the live door of the room I am in that faces this passage" — resolved by the controller on arrival
        Anchor,    ///< a named pose: in Mission::anchors, or captured by an earlier `anchor` step
        Pose,      ///< an explicit pose in a room frame
        Var,       ///< a name bound by an earlier `cross … bind=NAME`; accepted where a node is (v1: rooms only)
    };
    Kind kind = Kind::Node;
    std::string name{};   ///< node name · passage id · anchor name · variable name
    std::string from{};   ///< Passage: the room the robot is in when the face is resolved
    Pose pose{};          ///< Pose
    bool operator==(const Ref&) const = default;
};

[[nodiscard]] constexpr std::uint8_t kind_bit(Ref::Kind k) { return std::uint8_t(1u << unsigned(k)); }

/// A decision on a probability, in the user's own terms ("if it is shut" → door_open lt 0.5).
struct Comparison
{
    enum class Op { Ge, Lt };
    Op op = Op::Ge;
    double value = 0.5;
    bool operator==(const Comparison&) const = default;
};

/// A predicate over beliefs. Probabilistic ones carry `cmp`; fact ones must not.
struct Pred
{
    std::string name{};
    std::map<std::string, Ref, std::less<>> refs{};
    std::optional<Comparison> cmp{};
    bool operator==(const Pred&) const = default;
};

using Value = std::variant<double, std::int64_t, std::string, Ref, Pred>;

/// What a failed step does to its parent. Default: the failure propagates (abort).
struct OnFail
{
    enum class Kind { Abort, Skip, Retry };
    Kind kind = Kind::Abort;
    int retries = 0;   ///< Retry: further attempts after the first
    bool operator==(const OnFail&) const = default;
};

struct Step
{
    std::string id{};   ///< unique in the mission ("1", "2.3"); what progress, bind and replies refer to
    std::string op{};
    std::map<std::string, Value, std::less<>> args{};
    std::vector<Step> steps{};   ///< body of a composite op
    OnFail on_fail{};
    std::optional<std::string> bind{};   ///< names the room this step lands in; v1 accepts it on `cross` only

    bool operator==(const Step&) const = default;

    template <class T>
    [[nodiscard]] std::optional<T> get(std::string_view key) const
    {
        const auto it = args.find(key);
        if (it == args.end()) return std::nullopt;
        if (const T* v = std::get_if<T>(&it->second)) return *v;
        return std::nullopt;
    }
    [[nodiscard]] std::optional<double> number(std::string_view k) const { return get<double>(k); }
    [[nodiscard]] std::optional<std::int64_t> integer(std::string_view k) const { return get<std::int64_t>(k); }
    [[nodiscard]] std::optional<std::string> string(std::string_view k) const { return get<std::string>(k); }
    [[nodiscard]] std::optional<Ref> ref(std::string_view k) const { return get<Ref>(k); }
    [[nodiscard]] std::optional<Pred> pred(std::string_view k) const { return get<Pred>(k); }
    [[nodiscard]] bool has(std::string_view k) const { return args.contains(k); }
};

struct Mission
{
    int v = kVersion;
    std::string title;
    std::map<std::string, Pose, std::less<>> anchors;
    std::map<std::string, double, std::less<>> prefs;   ///< RESERVED (§7.2 L4): must be empty in v1
    std::vector<std::string> requires_fields;            ///< fields whose meaning this build must know
    /// What a give-up is worth TO THE CALLER (CD2, controller/src/stall_giveup.h): set only by a caller that really
    /// replans a failed step — "I get a success some replan_s robot-seconds after a failure". Absent = the caller does
    /// not replan (today's leg runners end the tour), so a give-up is worth nothing beyond the time it frees.
    /// Text: `replan 73s`; JSON: "replan_s".
    std::optional<double> replan_s;
    // PROVENANCE (2026-10-23), not behaviour: the interpreter never reads them; the episodic memory stores them so
    // successful missions can later be distilled into reusable procedures. Absent ("") = not known. Not in the text form.
    std::string request;   ///< the person's words that led to this mission
    std::string fixes;     ///< controller mission key ("m12") of the failed mission this one repairs
    std::vector<Step> steps;
    bool operator==(const Mission&) const = default;
};

/// Why a mission was refused. status() is what the controller puts after `failed|` on the edge.
struct Error
{
    std::string code{};    ///< malformed · unsupported_version · unsupported · missing_field · bad_type · bad_value · duplicate_id · unbound · unbound
    std::string name{};    ///< unsupported: what was not supported (fly · ref:region · pred:battery_low · bind · speed)
    std::string where{};   ///< "step 2.1 door"
    std::string text{};    ///< for people and logs
    [[nodiscard]] std::string status() const { return code == "unsupported" ? code + ":" + name : code; }
    [[nodiscard]] std::string message() const
    {
        return std::format("{}{}{}", status(), where.empty() ? "" : " at " + where, text.empty() ? "" : ": " + text);
    }
};

// ── Registry: the single source of the schema, validation, dispatch and DSL ──────────────────────────────────────

enum class FieldType { Number, Integer, String, Ref, Pred };

/// What a step occupies while it runs, as a SET: at most one running step owns each resource (a future `parallel`
/// relies on it, §7.4). Manipulation claims the arm and gripper separately from the base (§7.6). A composite claims
/// what its body claims (claims_of); an op that claims nothing either completes at once (instant) or observes.
using Resources = std::uint8_t;
inline constexpr Resources kNone = 0, kBase = 1u << 0, kArm = 1u << 1, kGripper = 1u << 2;

struct FieldSpec
{
    std::string_view name;
    FieldType type;
    bool required = false;
    std::uint8_t ref_kinds = 0;   ///< Ref fields: the kinds accepted
    bool positive = false;        ///< Number fields: must be > 0
    bool positional = false;      ///< DSL: may be written without `name=` (declaration order, before keywords)
};

struct OpSpec
{
    std::string_view name;
    Resources claims;   ///< what the step owns while it runs (kNone for composites: see claims_of)
    bool instant;       ///< completes in the cycle it starts (say, anchor, stop)
    bool has_body;
    std::vector<FieldSpec> fields;
    std::optional<Error> (*check)(const Step&) = nullptr;   ///< constraints across fields
};

struct PredSpec
{
    std::string_view name;
    bool probabilistic;   ///< a belief with a probability → needs the boundary; else a fact → must not have one
    std::vector<FieldSpec> fields;
};

namespace detail
{
inline Error err(std::string code, const Step& s, std::string_view field, std::string text)
{
    return {.code = std::move(code), .where = std::format("step {}{}{}", s.id, field.empty() ? "" : " ", field),
            .text = std::move(text)};
}

inline std::optional<Error> check_repeat(const Step& s)
{
    if (s.has("times") == s.has("until"))
        return err("bad_value", s, "", "repeat needs exactly one of times / until");
    if (s.has("until") and not s.has("budget_s"))
        return err("missing_field", s, "budget_s", "repeat-until needs a budget so it terminates");
    if (const auto n = s.integer("times"); n.has_value() and *n < 1) return err("bad_value", s, "times", "must be >= 1");
    return std::nullopt;
}
inline std::optional<Error> check_wait(const Step& s)
{
    if (not s.has("s") and not s.has("until") and not s.has("at"))
        return err("bad_value", s, "", "wait for what? give s, until or at");
    // `at` is ABSOLUTE (mission_time.h): a bare "18:00" is grounded by language_agent before it gets here.
    if (const auto at = s.string("at"); at.has_value() and not parse_iso(*at).has_value())
        return err("bad_value", s, "at", "needs a local date-time with its offset, e.g. 2026-11-14T18:00:00+01:00");
    return std::nullopt;
}
inline std::optional<Error> check_watch(const Step& s)
{
    if (const auto t = s.string("then"); t.has_value() and *t != "continue" and *t != "stop")
        return err("bad_value", s, "then", "a watch ends with continue (react and carry on) or stop");
    return std::nullopt;
}
inline std::optional<Error> check_if(const Step& s)
{
    if (s.steps.size() > 2) return err("bad_value", s, "steps", "an if has its then and at most one else");
    for (const auto& k : s.steps)
        if (k.op != "seq") return err("bad_value", s, "steps", "an if's branches are seq steps");
    return std::nullopt;
}
inline std::optional<Error> check_move(const Step& s)
{
    if (not s.has("distance_m") and not s.has("turn_deg"))
        return err("bad_value", s, "", "move needs distance_m and/or turn_deg");
    return std::nullopt;
}

constexpr std::uint8_t kDoor = kind_bit(Ref::Kind::Node) | kind_bit(Ref::Kind::Passage);
constexpr std::uint8_t kNode = kind_bit(Ref::Kind::Node);
constexpr std::uint8_t kPlace = kind_bit(Ref::Kind::Anchor) | kind_bit(Ref::Kind::Pose);
}   // namespace detail

/// Phase-1 ops (doc §6.2 + amendment 3). Adding an op = one entry here + its interpreter case — and first ask
/// whether it is a goal a producer could serve instead (§7.6).
inline const std::vector<OpSpec>& ops()
{
    using enum FieldType;
    using namespace detail;
    static const std::vector<OpSpec> table = {
        {.name = "seq", .claims = kNone, .instant = false, .has_body = true, .fields = {}},
        {.name = "repeat", .claims = kNone, .instant = false, .has_body = true,
         .fields = {{.name = "times", .type = Integer, .positional = true},
                    {.name = "until", .type = Pred},
                    {.name = "budget_s", .type = Number, .positive = true}},
         .check = check_repeat},
        // LEGACY door verbs (§7.6): kept for Phase 1; `achieve` + door_concept's offers replace them.
        {.name = "cross", .claims = kBase, .instant = false, .has_body = false,
         .fields = {{.name = "door", .type = Ref, .required = true, .ref_kinds = kDoor, .positional = true},
                    {.name = "expect", .type = String}}},
        {.name = "open", .claims = kBase, .instant = false, .has_body = false,
         .fields = {{.name = "door", .type = Ref, .required = true, .ref_kinds = kDoor, .positional = true}}},
        // `close <door>` (2026-11-01, user: "the plan triggers the close affordance", not the door passage): claims
        // door_concept's close affordance of that door — offered while it is open and the robot is within reach and clear
        // of its swing. A relation names the door like `cross`: `close room_1` = this room's door that leads to room_1.
        {.name = "close", .claims = kBase, .instant = false, .has_body = false,
         .fields = {{.name = "door", .type = Ref, .required = true, .ref_kinds = kDoor, .positional = true}}},
        {.name = "go_to", .claims = kBase, .instant = false, .has_body = false,
         .fields = {{.name = "to", .type = Ref, .required = true, .ref_kinds = kPlace, .positional = true},
                    {.name = "standoff_m", .type = Number, .positive = true}}},
        // An object's ONE approach affordance (common/pragmatic_affordance/object_approach.h), optionally from a side the
        // object offers (its aff_option_names). The object proposes where to stand; go_to keeps poses only.
        {.name = "approach", .claims = kBase, .instant = false, .has_body = false,
         .fields = {{.name = "object", .type = Ref, .required = true, .ref_kinds = kNode, .positional = true},
                    {.name = "side", .type = String}}},
        // Keep facing a person (their aff_<person>_track). Only an order takes it — never the robot by itself. It ends when its
        // time is over, when somebody stops it, or — failed, `lost` — when the person can no longer be found by looking.
        {.name = "track", .claims = kBase, .instant = false, .has_body = false,
         .fields = {{.name = "person", .type = Ref, .required = true, .ref_kinds = kNode, .positional = true},
                    {.name = "budget_s", .type = Number, .positive = true}}},
        {.name = "explore", .claims = kBase, .instant = false, .has_body = false,
         .fields = {{.name = "room", .type = Ref, .required = true, .ref_kinds = kNode, .positional = true},
                    {.name = "until", .type = Pred},
                    {.name = "budget_s", .type = Number, .required = true, .positive = true}}},
        // `at` (2026-11-14, tense spec §1): ends at that wall-clock time (Host::wall_ms) — "at 18:00 go to room 3".
        {.name = "wait", .claims = kBase, .instant = false, .has_body = false,
         .fields = {{.name = "s", .type = Number, .positive = true}, {.name = "until", .type = Pred},
                    {.name = "at", .type = String}},
         .check = check_wait},
        {.name = "say", .claims = kNone, .instant = true, .has_body = false,
         .fields = {{.name = "text", .type = String, .required = true, .positional = true}}},
        // What the mission found, for the reply (the model reads it back): free text, no resource, instant.
        {.name = "report", .claims = kNone, .instant = true, .has_body = false,
         .fields = {{.name = "text", .type = String, .required = true, .positional = true}}},
        {.name = "anchor", .claims = kNone, .instant = true, .has_body = false,
         .fields = {{.name = "name", .type = String, .required = true, .positional = true}}},
        {.name = "move", .claims = kBase, .instant = false, .has_body = false,
         .fields = {{.name = "distance_m", .type = Number}, {.name = "turn_deg", .type = Number}},
         .check = check_move},
        {.name = "stop", .claims = kNone, .instant = true, .has_body = false, .fields = {}},
        // watch (spec 2026-11-14 triggers-and-conditionals): its body is the REACTION; its scope is the rest of the
        // enclosing sequence. `each` names the object that made it fire, visible as $NAME in the body only.
        {.name = "watch", .claims = kNone, .instant = false, .has_body = true,
         .fields = {{.name = "when", .type = Pred, .required = true, .positional = true},
                    {.name = "then", .type = String, .required = true, .positional = true},
                    {.name = "each", .type = String}},
         .check = check_watch},
        // if: evaluated once on entry; steps = the then seq and an optional else seq
        {.name = "if", .claims = kNone, .instant = false, .has_body = true,
         .fields = {{.name = "cond", .type = Pred, .required = true, .positional = true}},
         .check = check_if},
    };
    return table;
}

/// Phase-1 predicates. Adding one = one entry here + its evaluator.
inline const std::vector<PredSpec>& preds()
{
    using enum FieldType;
    using namespace detail;
    static const std::vector<PredSpec> table = {
        // explored(room): room_concept's `room_explored_p` on the room node (Task 5, room_concept/src/room_explored.h)
        // = the room's BOUNDARY has been seen (continuing to survey it no longer pays) — NOT its interior or its objects.
        // Preference odds (a Luce ratio), not a calibrated probability. Absent = never assessed = unknown.
        {.name = "explored", .probabilistic = true,
         .fields = {{.name = "room", .type = Ref, .required = true, .ref_kinds = kNode}}},
        {.name = "in_room", .probabilistic = false,   // rc::room::current_room == room
         .fields = {{.name = "room", .type = Ref, .required = true, .ref_kinds = kNode}}},
        {.name = "door_open", .probabilistic = true,  // door_open_prob
         .fields = {{.name = "door", .type = Ref, .required = true, .ref_kinds = kDoor}}},
        // seen(what): an object of that class (chair) or that node (chair_34) APPEARS after the step watching it
        // started. A fact over a set (Host::matches); the interpreter computes "appears" as a difference.
        {.name = "seen", .probabilistic = false,
         .fields = {{.name = "what", .type = Ref, .required = true, .ref_kinds = kNode}}},
    };
    return table;
}

[[nodiscard]] inline const OpSpec* op_spec(std::string_view name)
{
    for (const auto& s : ops())
        if (s.name == name) return &s;
    return nullptr;
}
[[nodiscard]] inline const PredSpec* pred_spec(std::string_view name)
{
    for (const auto& s : preds())
        if (s.name == name) return &s;
    return nullptr;
}

/// What a step owns while it runs: its op's claims, plus everything its body claims.
[[nodiscard]] inline Resources claims_of(const Step& s)
{
    const OpSpec* spec = op_spec(s.op);
    Resources r = spec != nullptr ? spec->claims : kNone;
    for (const auto& child : s.steps) r |= claims_of(child);
    return r;
}

/// Every field name this build understands (what `requires_fields` is checked against).
[[nodiscard]] inline bool known_field(std::string_view name)
{
    for (const auto k : {"id", "op", "steps", "on_fail", "bind"})
        if (name == k) return true;
    for (const auto& o : ops())
        for (const auto& f : o.fields)
            if (f.name == name) return true;
    for (const auto& p : preds())
        for (const auto& f : p.fields)
            if (f.name == name) return true;
    return false;
}

// ── Validation ────────────────────────────────────────────────────────────────────────────────────────────────────

namespace detail
{
inline bool type_matches(const Value& v, FieldType t)
{
    switch (t)
    {
        case FieldType::Number: return std::holds_alternative<double>(v);
        case FieldType::Integer: return std::holds_alternative<std::int64_t>(v);
        case FieldType::String: return std::holds_alternative<std::string>(v);
        case FieldType::Ref: return std::holds_alternative<rc::mission::Ref>(v);
        case FieldType::Pred: return std::holds_alternative<rc::mission::Pred>(v);
    }
    return false;
}

class Validator
{
public:
    explicit Validator(const Mission& m)
    {
        for (const auto& [name, _] : m.anchors) anchors_.insert(name);
    }

    std::optional<Error> steps(const std::vector<Step>& list)
    {
        for (std::size_t i = 0; i < list.size(); ++i)
        {
            if (list[i].op == "watch" and i + 1 == list.size())
                return err("bad_value", list[i], "", "a watch needs steps after it to watch");
            if (auto e = step(list[i]); e.has_value()) return e;
        }
        return std::nullopt;
    }

private:
    std::set<std::string, std::less<>> ids_, anchors_, vars_;   // vars_: `bind` names, in pre-order

    std::optional<Error> step(const Step& s)
    {
        if (s.id.empty()) return err("missing_field", s, "id", "every step has an id");
        if (not ids_.insert(s.id).second) return err("duplicate_id", s, "", "step ids must be unique");
        const OpSpec* spec = op_spec(s.op);
        if (spec == nullptr) return unsupported(s.op, s);
        if (s.bind.has_value() and s.op != "cross") return unsupported("bind", s);   // only a cross binds (the room it lands in)
        for (const auto& f : spec->fields)
            if (auto e = field(s, f, s.args); e.has_value()) return e;
        if (spec->has_body and s.steps.empty()) return err("bad_value", s, "steps", s.op + " needs a body");
        if (not spec->has_body and not s.steps.empty()) return err("bad_value", s, "steps", s.op + " takes no body");
        if (s.on_fail.kind == OnFail::Kind::Retry and s.on_fail.retries < 1)
            return err("bad_value", s, "on_fail", "retry needs >= 1");
        if (spec->check != nullptr)
            if (auto e = spec->check(s); e.has_value()) return e;
        if (s.bind.has_value()) vars_.insert(*s.bind);   // visible to later steps only, never to its own fields
        if (s.op == "anchor") anchors_.insert(*s.string("name"));   // defined from here on, in execution order
        // a watch's `each` is bound inside its reaction body only
        const auto each = s.op == "watch" ? s.string("each") : std::nullopt;
        const bool added = each.has_value() and vars_.insert(*each).second;
        auto body = steps(s.steps);
        if (added) vars_.erase(*each);
        return body;
    }

    template <class Args>
    std::optional<Error> field(const Step& s, const FieldSpec& f, const Args& args)
    {
        const auto it = args.find(f.name);
        if (it == args.end())
        {
            if (f.required) return err("missing_field", s, f.name, "required");
            return std::nullopt;
        }
        if (not type_matches(it->second, f.type)) return err("bad_type", s, f.name, "wrong type");
        if (f.positive)
            if (const double* d = std::get_if<double>(&it->second); d != nullptr and not(*d > 0))
                return err("bad_value", s, f.name, "must be > 0");
        if (const auto* r = std::get_if<rc::mission::Ref>(&it->second)) return ref(s, f, *r);
        if (const auto* p = std::get_if<rc::mission::Pred>(&it->second)) return pred(s, f.name, *p);
        return std::nullopt;
    }

    std::optional<Error> ref(const Step& s, const FieldSpec& f, const rc::mission::Ref& r)
    {
        if (r.kind == Ref::Kind::Var)
        {
            if ((f.ref_kinds & kNode) == 0) return unsupported("var", s);   // a variable only stands for a node
            if (not vars_.contains(r.name))
                return err("unbound", s, f.name, "$" + r.name + " is not bound by an earlier step");
            return std::nullopt;
        }
        if ((f.ref_kinds & kind_bit(r.kind)) == 0) return err("bad_value", s, f.name, "this kind of reference is not accepted here");
        if (r.kind == Ref::Kind::Passage and r.from.empty())
            return err("missing_field", s, f.name, "a passage reference needs `from`");
        if (r.kind == Ref::Kind::Pose and r.pose.room.empty())
            return err("missing_field", s, f.name, "a pose needs its room");
        if (r.kind != Ref::Kind::Pose and r.name.empty()) return err("missing_field", s, f.name, "empty reference");
        if (r.kind == Ref::Kind::Anchor and not anchors_.contains(r.name))
            return err("bad_value", s, f.name, std::format("anchor '{}' is not defined before this step", r.name));
        return std::nullopt;
    }

    std::optional<Error> pred(const Step& s, std::string_view field_name, const rc::mission::Pred& p)
    {
        const PredSpec* spec = pred_spec(p.name);
        if (spec == nullptr) return unsupported("pred:" + p.name, s);
        for (const auto& f : spec->fields)
        {
            const auto it = p.refs.find(f.name);
            if (it == p.refs.end())
            {
                if (f.required) return err("missing_field", s, f.name, std::format("{} needs it", p.name));
                continue;
            }
            if (auto e = ref(s, f, it->second); e.has_value()) return e;
        }
        if (spec->probabilistic and not p.cmp.has_value())
            return err("missing_field", s, field_name, p.name + " is a probability: state the decision (ge / lt)");
        if (not spec->probabilistic and p.cmp.has_value())
            return err("bad_value", s, field_name, p.name + " is a fact: it takes no ge / lt");
        if (p.cmp.has_value() and not(p.cmp->value >= 0.0 and p.cmp->value <= 1.0))
            return err("bad_value", s, field_name, "a probability boundary is in [0, 1]");
        return std::nullopt;
    }

    static Error unsupported(std::string name, const Step& s)
    {
        return {.code = "unsupported", .name = std::move(name), .where = std::format("step {}", s.id),
                .text = "not supported by this build"};
    }
};
}   // namespace detail

/// Check a mission against the registry and the v1 rules. nullopt = it may run.
[[nodiscard]] inline std::optional<Error> validate(const Mission& m)
{
    if (m.v != kVersion)
        return Error{.code = "unsupported_version", .text = std::format("mission v{}, this build speaks v{}", m.v, kVersion)};
    if (not m.prefs.empty()) return Error{.code = "unsupported", .name = "prefs", .text = "reserved for a later version"};
    for (const auto& f : m.requires_fields)
        if (not known_field(f)) return Error{.code = "unsupported", .name = f, .text = "required field not known to this build"};
    if (m.steps.empty()) return Error{.code = "bad_value", .where = "steps", .text = "a mission needs at least one step"};
    return detail::Validator(m).steps(m.steps);
}

/// Hierarchical ids ("1", "2", "2.1") for a tree built by the resolver.
inline void assign_ids(std::vector<Step>& steps, const std::string& prefix = "")
{
    for (std::size_t i = 0; i < steps.size(); ++i)
    {
        steps[i].id = prefix + std::to_string(i + 1);
        assign_ids(steps[i].steps, steps[i].id + ".");
    }
}
inline void assign_ids(Mission& m) { assign_ids(m.steps); }

}   // namespace rc::mission
