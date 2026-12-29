// g++ -std=c++23 -O0 -g -Wall -Wextra -Wno-deprecated-literal-operator common/mission/mission_interpreter_test.cpp -o /tmp/mission_interpreter_test && /tmp/mission_interpreter_test
//
// The step machine (mission_interpreter.h) against a scripted host: what it starts, polls and cancels, in what order,
// and what it reports. The controller's adapter (DoorPassage, RelativeMotion, point target, selector) is not here —
// only the control flow every mission shares, so it can be checked without a robot. Missions are written in the DSL.
#include "mission_interpreter.h"
#include "mission_text.h"

#include <clocale>
#include <format>
#include <map>
#include <print>
#include <string>
#include <vector>

namespace
{
int failures = 0, checks = 0;

void check(bool ok, int line, std::string_view what)
{
    ++checks;
    if (not ok)
    {
        ++failures;
        std::println("FAIL line {}: {}", line, what);
    }
}
#define CHECK(x) check((x), __LINE__, #x)

using namespace rc::mission;

/// Records every call; the test scripts what each leaf and predicate reports.
struct FakeHost final : Host
{
    std::vector<std::string> log;                  // "start 1:cross door_27", "cancel 2:explore room_2", "say hi", "halt"
    std::vector<Step> started;                     // the steps start() received (anchors resolved)
    std::map<std::string, LeafStatus> leaf;        // by step id; absent = Running
    std::map<std::string, std::string> refuse;     // by step id: start() refuses with this reason
    std::map<std::string, double> belief;          // by predicate text (pred_text); absent = unknown
    std::optional<Pose> where = Pose{.room = "room_1", .x = 1, .y = 2, .yaw = 0.5, .sigma_xy = 0.1};
    std::optional<std::string> room = "room_1";    // the room the robot is in now
    std::vector<std::string> evaled;               // pred_text of every predicate eval() saw
    std::int64_t wall = 0;                         // wall_ms(): the clock `wait at=` reads
    std::map<std::string, std::vector<std::string>> present;   // matches(): by the `what` of seen(what), the nodes there now
    std::map<std::string, bool> busy;              // interruptible(): by step id, true = it must not be interrupted now

    std::optional<std::string> start(const Step& s) override
    {
        log.push_back("start " + s.id + ":" + s.op);
        started.push_back(s);
        if (const auto it = refuse.find(s.id); it != refuse.end()) return it->second;
        leaf.erase(s.id);   // a new attempt starts Running
        return std::nullopt;
    }
    LeafStatus poll(const Step& s) override
    {
        const auto it = leaf.find(s.id);
        return it == leaf.end() ? LeafStatus{} : it->second;
    }
    void cancel(const Step& s) override { log.push_back("cancel " + s.id + ":" + s.op); }
    void say(const std::string& text) override { log.push_back("say " + text); }
    void halt() override { log.push_back("halt"); }
    std::optional<Pose> pose() override { return where; }
    std::int64_t wall_ms() override { return wall; }
    std::optional<std::string> current_room() override { return room; }
    void on_bind(const std::string& name, const std::string& r) override { log.push_back("bind " + name + "=" + r); }
    std::optional<double> eval(const Pred& p) override
    {
        evaled.push_back(text_detail::pred_text(Pred{.name = p.name, .refs = p.refs}));
        const auto it = belief.find(text_detail::pred_text(Pred{.name = p.name, .refs = p.refs}));
        return it == belief.end() ? std::nullopt : std::optional<double>(it->second);
    }

    std::vector<std::string> matches(const Pred& p) override
    {
        const auto w = p.refs.find("what");
        if (p.name != "seen" or w == p.refs.end()) return {};
        const auto it = present.find(w->second.name);
        return it == present.end() ? std::vector<std::string>{} : it->second;
    }

    std::map<std::string, bool> busy_restart;      // interruptible(): true = it may end now but must not be restarted
    bool interruptible(const Step& s, bool restart) override { return not busy[s.id] and not (restart and busy_restart[s.id]); }

    void done(const std::string& id) { leaf[id] = {.state = LeafState::Succeeded}; }
    void fail(const std::string& id, std::string why) { leaf[id] = {.state = LeafState::Failed, .detail = std::move(why)}; }
    int count(std::string_view entry) const { return int(std::ranges::count(log, std::string(entry))); }
};

Mission parse(std::string_view text)
{
    auto m = parse_text(text);
    if (not m.has_value()) std::println("  parse: {}", m.error().message());
    return m.value_or(Mission{});
}

using S = Interpreter::State;

/// "1 a1 i0 running" / "1 a1 i0 failed unreachable @10": one transition, compact, so a whole sequence is one CHECK.
std::string tx(const Interpreter::StepTransition& t)
{
    static constexpr const char* kNames[] = {"pending", "running", "satisfied", "failed", "skipped", "cancelled"};
    std::string out = std::format("{} {} a{} i{} {}", t.id, t.op, t.attempt, t.iteration, kNames[int(t.state)]);
    if (not t.outcome.empty()) out += " " + t.outcome;
    return out + std::format(" @{}", t.t);
}
std::vector<std::string> txs(Interpreter& in)
{
    std::vector<std::string> out;
    for (const auto& t : in.take_transitions()) out.push_back(tx(t));
    return out;
}

/// on_fail retry: every attempt is its own pair of transitions, and the failed one carries its outcome.
void test_transitions_per_attempt()
{
    FakeHost h;
    Interpreter in(h);
    in.start(parse("mission\n  cross door_27 retry=1\n"), 0);
    CHECK(in.take_transitions().empty());   // nothing has started before the first tick
    in.tick(0);
    CHECK((txs(in) == std::vector<std::string>{"1 cross a1 i0 running @0"}));
    h.fail("1", "unreachable");
    in.tick(10);
    CHECK((txs(in) == std::vector<std::string>{"1 cross a1 i0 failed unreachable @10", "1 cross a2 i0 running @10"}));
    in.tick(15);
    CHECK(in.take_transitions().empty());   // still running: no news
    h.done("1");
    in.tick(20);
    CHECK((txs(in) == std::vector<std::string>{"1 cross a2 i0 satisfied satisfied @20"}));
    CHECK(in.state() == S::Completed);
}

/// repeat: each iteration of the repeat is its own pair; the body's steps carry the iteration they ran in.
void test_transitions_per_iteration()
{
    FakeHost h;
    Interpreter in(h);
    in.start(parse("mission\n  repeat 2\n    cross door_1\n"), 0);
    in.tick(0);
    CHECK((txs(in) == std::vector<std::string>{"1 repeat a1 i0 running @0", "1.1 cross a1 i0 running @0"}));
    h.done("1.1");
    in.tick(10);
    CHECK((txs(in) == std::vector<std::string>{"1.1 cross a1 i0 satisfied satisfied @10",
                                               "1 repeat a1 i0 satisfied satisfied @10",
                                               "1 repeat a1 i1 running @10", "1.1 cross a1 i1 running @10"}));
    h.done("1.1");
    in.tick(20);
    CHECK((txs(in) == std::vector<std::string>{"1.1 cross a1 i1 satisfied satisfied @20",
                                               "1 repeat a1 i1 satisfied satisfied @20"}));
    CHECK(in.state() == S::Completed);
}

/// skip, cancel and supersede close what they end, once each; a refusal opens and closes in the same tick.
void test_transitions_close_every_open_step()
{
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  open door_19 on_fail=skip\n"), 0);
        in.tick(0);
        h.fail("1", "door_wont_open");
        in.tick(10);
        CHECK((txs(in) == std::vector<std::string>{"1 open a1 i0 running @0", "1 open a1 i0 skipped door_wont_open @10"}));
    }
    {
        FakeHost h;
        Interpreter in(h);
        h.refuse["1"] = "passage_unresolved";
        in.start(parse("mission\n  cross door_9\n"), 0);
        in.tick(0);
        CHECK((txs(in) == std::vector<std::string>{"1 cross a1 i0 running @0", "1 cross a1 i0 failed passage_unresolved @0"}));
    }
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  seq\n    explore room_2 budget_s=60s\n"), 0);
        in.tick(0);
        txs(in);
        in.start(parse("mission\n  say hi\n"), 5);   // supersedes: the old steps close before the new mission ticks
        CHECK((txs(in) == std::vector<std::string>{"1.1 explore a1 i0 cancelled superseded @5",
                                                   "1 seq a1 i0 cancelled superseded @5"}));
    }
}
/// The outcome steps() reports for step `id` ("" = no such step).
std::string outcome_of(const Interpreter& in, std::string_view id)
{
    for (const auto& v : in.steps())
        if (v.id == id) return v.outcome;
    return {};
}
Interpreter::StepState state_of(const Interpreter& in, std::string_view id)
{
    for (const auto& v : in.steps())
        if (v.id == id) return v.state;
    return Interpreter::StepState::Pending;
}

// ── if (triggers-and-conditionals 2026-11-14): evaluated once on entry ──────────────────────────────────────────
constexpr const char* kIfElse = "mission\n  if door_open(door_1)<0.5\n    open door_1\n  else\n    cross door_1\n";

void if_true_runs_then()
{
    FakeHost h;
    h.belief["door_open(door_1)"] = 0.2;
    Interpreter in(h);
    in.start(parse(kIfElse), 0);
    in.tick(0);
    CHECK(h.count("start 1.1.1:open") == 1 and h.count("start 1.2.1:cross") == 0);
    h.done("1.1.1");
    in.tick(10);
    CHECK(in.state() == S::Completed);
    CHECK(state_of(in, "1.2") == Interpreter::StepState::Skipped);
}
void if_false_runs_else()
{
    FakeHost h;
    h.belief["door_open(door_1)"] = 0.9;
    Interpreter in(h);
    in.start(parse(kIfElse), 0);
    in.tick(0);
    CHECK(h.count("start 1.2.1:cross") == 1 and h.count("start 1.1.1:open") == 0);
    CHECK(state_of(in, "1.1") == Interpreter::StepState::Skipped);
    h.done("1.2.1");
    in.tick(10);
    CHECK(in.state() == S::Completed);
}
void if_false_no_else_satisfied()
{
    FakeHost h;
    h.belief["door_open(door_1)"] = 0.9;
    Interpreter in(h);
    in.start(parse("mission\n  if door_open(door_1)<0.5\n    open door_1\n  say done\n"), 0);
    in.tick(0);
    CHECK(h.count("start 1.1.1:open") == 0 and h.count("say done") == 1);
    CHECK(outcome_of(in, "1") == "else-none");
    CHECK(in.state() == S::Completed);
}
void if_unknown_fails_cannot_evaluate()
{
    {
        FakeHost h;   // no belief about door_1
        Interpreter in(h);
        in.start(parse(kIfElse), 0);
        in.tick(0);
        CHECK(in.state() == S::Failed and outcome_of(in, "1") == "cannot_evaluate:door_open");
        CHECK(h.count("start 1.1.1:open") == 0 and h.count("start 1.2.1:cross") == 0);
    }
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  if door_open(door_1)<0.5 on_fail=skip\n    open door_1\n  say next\n"), 0);
        in.tick(0);
        CHECK(state_of(in, "1") == Interpreter::StepState::Skipped and h.count("say next") == 1);
    }
}

// ── seen() in an until: a node that APPEARS after the step started ──────────────────────────────────────────────
void explore_until_seen_new_object()
{
    FakeHost h;
    h.present["bottle"] = {"bottle_3"};   // known before the step starts: not "seen"
    Interpreter in(h);
    in.start(parse("mission\n  explore room_1 until=seen(bottle) budget_s=60s\n"), 0);
    in.tick(0);
    in.tick(10);
    CHECK(in.state() == S::Running);
    h.present["bottle"] = {"bottle_3", "bottle_7"};
    in.tick(20);
    CHECK(in.state() == S::Completed and outcome_of(in, "1") == "until");
    CHECK(h.count("cancel 1:explore") == 1);
}
void until_seen_never_holds_budget_ends()
{
    FakeHost h;   // the host matches nothing (an old controller): the budget still ends it
    Interpreter in(h);
    in.start(parse("mission\n  explore room_1 until=seen(bottle) budget_s=60s\n"), 0);
    in.tick(0);
    in.tick(60'001);
    CHECK(in.state() == S::Failed and outcome_of(in, "1") == "budget_exhausted");
}
// ── watch (triggers-and-conditionals 2026-11-14) ─────────────────────────────────────────────────────────────────
std::vector<std::string> fired_of(const Interpreter& in, std::string_view id)
{
    for (const auto& v : in.steps())
        if (v.id == id) return v.fired;
    return {};
}
constexpr const char* kWatchChairs =
    "mission\n  watch seen(chair) continue each=c\n    report \"the colour of $c\"\n  cross door_22 expect=room_3\n";

void watch_ignores_known_objects()
{
    FakeHost h;
    h.present["chair"] = {"chair_34"};
    h.belief["in_room(room_3)"] = 1;
    Interpreter in(h);
    in.start(parse(kWatchChairs), 0);
    in.tick(0);
    in.tick(10);
    h.done("2");
    in.tick(20);
    CHECK(in.state() == S::Completed and fired_of(in, "1").empty());
}
void watch_continue_report_every_new()
{
    FakeHost h;
    h.belief["in_room(room_3)"] = 1;
    Interpreter in(h);
    in.start(parse(kWatchChairs), 0);
    in.tick(0);
    h.present["chair"] = {"chair_51"};
    in.tick(10);
    h.present["chair"] = {"chair_51", "chair_52"};
    in.tick(20);
    CHECK((fired_of(in, "1") == std::vector<std::string>{"chair_51", "chair_52"}));
    CHECK(h.count("cancel 2:cross") == 0 and h.count("start 2:cross") == 1);
    h.done("2");
    in.tick(30);
    CHECK(in.state() == S::Completed);
}
void watch_class_fires_once_per_object()
{
    FakeHost h;
    h.belief["in_room(room_3)"] = 1;
    Interpreter in(h);
    in.start(parse(kWatchChairs), 0);
    in.tick(0);
    h.present["chair"] = {"chair_51"};
    in.tick(10);
    h.present["chair"] = {};
    in.tick(20);
    h.present["chair"] = {"chair_51"};
    in.tick(30);
    CHECK((fired_of(in, "1") == std::vector<std::string>{"chair_51"}));
}
/// Owner 2026-11-15: a class watch ignores every object it knew when it started, even one that is dropped from the
/// map and seen again; a NODE watch (seen(chair_34)) still fires when that node reappears (spec: "appears, or reappears").
void watch_known_object_reborn_class_ignores_node_fires()
{
    FakeHost h;
    h.present["chair"] = {"chair_34"};
    h.present["chair_34"] = {"chair_34"};
    Interpreter in(h);
    in.start(parse("mission\n  watch seen(chair) continue each=c\n    say \"$c\"\n"
                   "  watch seen(chair_34) continue\n    say again\n  explore room_1 budget_s=300s\n"),
             0);
    in.tick(0);
    h.present["chair"] = {};
    h.present["chair_34"] = {};
    in.tick(10);   // removed for absence
    h.present["chair"] = {"chair_34"};
    h.present["chair_34"] = {"chair_34"};
    in.tick(20);   // re-born under the same name
    CHECK(fired_of(in, "1").empty() and h.count("say chair_34") == 0);
    CHECK((fired_of(in, "2") == std::vector<std::string>{"chair_34"}));
}
void watch_continue_moving_body_pauses_and_resumes()
{
    FakeHost h;
    h.belief["in_room(room_3)"] = 1;
    Interpreter in(h);
    in.start(parse("mission\n  watch seen(chair) continue each=c\n    approach $c\n  cross door_22 expect=room_3\n"), 0);
    in.tick(0);
    CHECK(h.count("start 2:cross") == 1);
    h.present["chair"] = {"chair_51"};
    in.tick(10);
    CHECK(h.count("cancel 2:cross") == 1 and h.count("start 1.1:approach") == 1);
    CHECK(not h.started.empty() and h.started.back().ref("object")->name == "chair_51");
    h.done("1.1");
    in.tick(20);
    CHECK(h.count("start 2:cross") == 2);
    for (const auto& v : in.steps())
        if (v.id == "2") CHECK(v.attempt == 1);
    h.done("2");
    in.tick(30);
    CHECK(in.state() == S::Completed);
}
void watch_queue_in_order()
{
    FakeHost h;
    h.belief["in_room(room_3)"] = 1;
    Interpreter in(h);
    in.start(parse("mission\n  watch seen(chair) continue each=c\n    approach $c\n  cross door_22 expect=room_3\n"), 0);
    in.tick(0);
    h.present["chair"] = {"chair_51", "chair_52"};
    in.tick(10);
    CHECK(h.count("start 1.1:approach") == 1 and h.started.back().ref("object")->name == "chair_51");
    h.done("1.1");
    in.tick(20);
    CHECK(h.count("start 1.1:approach") == 2 and h.started.back().ref("object")->name == "chair_52");
    h.done("1.1");
    in.tick(30);
    CHECK(h.count("start 2:cross") == 2);   // the scope resumes once the queue is empty
    CHECK((fired_of(in, "1") == std::vector<std::string>{"chair_51", "chair_52"}));
}
void watch_stop_cancels_scope_mission_completes()
{
    FakeHost h;
    Interpreter in(h);
    in.start(parse("mission\n  watch seen(bottle) stop each=b\n    report \"where $b is\"\n"
                   "  explore room_1 budget_s=300s\n  say after\n"),
             0);
    in.tick(0);
    CHECK(h.count("start 2:explore") == 1);
    h.present["bottle"] = {"bottle_7"};
    in.tick(10);
    CHECK(h.count("cancel 2:explore") == 1 and h.count("say after") == 0);
    CHECK(state_of(in, "2") == Interpreter::StepState::Cancelled and outcome_of(in, "2") == "watch:seen");
    CHECK(state_of(in, "1.1") == Interpreter::StepState::Satisfied);
    CHECK(in.state() == S::Completed and in.status() == "completed");
}
void watch_in_repeat_rearms()
{
    FakeHost h;
    Interpreter in(h);
    in.start(parse("mission\n  repeat 2\n    watch seen(chair) continue each=c\n      report \"$c\"\n    wait s=1s\n"), 0);
    in.tick(0);
    h.present["chair"] = {"chair_51"};
    in.tick(500);
    CHECK((fired_of(in, "1.1") == std::vector<std::string>{"chair_51"}));
    in.tick(1'000);   // iteration 1 ends; iteration 2 re-arms with chair_51 in its baseline
    in.tick(1'100);
    in.tick(1'500);
    CHECK(fired_of(in, "1.1").empty());   // re-armed: chair_51 was there when iteration 2 began
    h.present["chair"] = {"chair_51", "chair_60"};
    in.tick(1'600);
    CHECK((fired_of(in, "1.1") == std::vector<std::string>{"chair_60"}));
}
void watch_scope_ends_with_siblings()
{
    FakeHost h;
    h.belief["in_room(room_3)"] = 1;
    Interpreter in(h);
    in.start(parse("mission\n  seq\n    watch seen(chair) continue each=c\n      say \"$c\"\n    cross door_22 expect=room_3\n"
                   "  wait s=5s\n"),
             0);
    in.tick(0);
    h.done("1.2");
    in.tick(10);
    CHECK(state_of(in, "1.1") == Interpreter::StepState::Satisfied);
    h.present["chair"] = {"chair_70"};
    in.tick(20);
    CHECK(fired_of(in, "1.1").empty() and h.count("say chair_70") == 0);
}
/// Room review I1: a cross past its approach must not be interrupted (a restart begins at Approach and would drive the
/// robot back out of the doorway): the firing waits in the queue until the leaf is interruptible or has ended.
void watch_waits_while_leaf_not_interruptible()
{
    for (const char* mode : {"continue", "stop"})
    {
        FakeHost h;
        h.belief["in_room(room_3)"] = 1;
        h.belief["in_room(room_2)"] = 1;
        Interpreter in(h);
        in.start(parse(std::format("mission\n  watch seen(chair) {} each=c\n    approach $c\n"
                                   "  cross door_22 expect=room_3\n  cross door_1 expect=room_2\n", mode)),
                 0);
        in.tick(0);
        h.busy["2"] = true;   // in the doorway
        h.present["chair"] = {"chair_51"};
        in.tick(10);
        CHECK(h.count("cancel 2:cross") == 0 and h.count("start 1.1:approach") == 0);
        CHECK((fired_of(in, "1") == std::vector<std::string>{"chair_51"}));   // noticed, not yet acted on
        h.done("2");
        in.tick(20);   // the cross ends: the reaction runs before the next cross starts
        CHECK(h.count("start 1.1:approach") == 1 and h.count("start 3:cross") == 0);
    }
}
/// Final review F2: a firing held behind the scope's LAST leaf (not interruptible) runs once that leaf ends, before
/// the scope closes; it is not dropped.
void watch_queue_drains_before_scope_ends()
{
    FakeHost h;
    h.belief["in_room(room_3)"] = 1;
    Interpreter in(h);
    in.start(parse("mission\n  watch seen(chair) continue each=c\n    approach $c\n  cross door_22 expect=room_3\n"), 0);
    in.tick(0);
    h.busy["2"] = true;
    h.present["chair"] = {"chair_1"};
    in.tick(10);
    CHECK(h.count("start 1.1:approach") == 0);
    h.done("2");   // still not interruptible as it ends (a passage at Done, F1): the queue drains after it
    in.tick(20);
    CHECK(h.count("start 1.1:approach") == 1 and in.state() == S::Running);
    h.done("1.1");
    in.tick(30);
    CHECK(in.state() == S::Completed);
}
/// Room re-review of F1: a passage that has succeeded (surveying a provisional room) must not be RESTARTED, but a stop
/// watch only ends it — that goes through at once instead of waiting through the survey; a moving continue waits.
void watch_stop_goes_through_where_restart_waits()
{
    for (const char* mode : {"stop", "continue"})
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse(std::format("mission\n  watch seen(bottle) {} each=b\n    approach $b\n  cross door_22\n", mode)), 0);
        in.tick(0);
        h.busy_restart["2"] = true;   // at Done, surveying the room it crossed into
        h.present["bottle"] = {"bottle_7"};
        in.tick(10);
        const bool stop = std::string_view(mode) == "stop";
        CHECK(h.count("cancel 2:cross") == (stop ? 1 : 0) and h.count("start 1.1:approach") == (stop ? 1 : 0));
    }
}
/// Final review F3: one driver at a time — while one watch's moving reaction runs, another watch's moving reaction
/// waits for it.
void two_watches_one_driver()
{
    FakeHost h;
    Interpreter in(h);
    in.start(parse("mission\n  watch seen(chair) continue each=c\n    approach $c\n"
                   "  watch seen(table) continue each=t\n    approach $t\n  explore room_1 budget_s=300s\n"),
             0);
    in.tick(0);
    h.present["table"] = {"table_6"};
    in.tick(10);
    CHECK(h.count("start 2.1:approach") == 1);
    h.present["chair"] = {"chair_1"};
    in.tick(20);
    CHECK(h.count("start 1.1:approach") == 0);   // the table's approach still drives
    h.done("2.1");
    in.tick(30);
    in.tick(40);
    CHECK(h.count("start 1.1:approach") == 1);
}
/// Final review F5: `$NAME` is substituted in a say text (spec "Settled", first bullet).
void watch_say_substitutes_each()
{
    FakeHost h;
    Interpreter in(h);
    in.start(parse("mission\n  watch seen(chair) continue each=c\n    say \"I see $c\"\n  explore room_1 budget_s=300s\n"), 0);
    in.tick(0);
    h.present["chair"] = {"chair_51"};
    in.tick(10);
    CHECK(h.count("say I see chair_51") == 1);
}
/// Final review F7: a reaction step that fails (no on_fail given) is skipped; the mission carries on
/// ("approach every chair on the way" with one unreachable chair still reaches the room).
void watch_failed_reaction_is_skipped()
{
    FakeHost h;
    Interpreter in(h);
    in.start(parse("mission\n  watch seen(chair) continue each=c\n    approach $c\n  explore room_1 budget_s=300s\n"), 0);
    in.tick(0);
    h.present["chair"] = {"chair_1"};
    in.tick(10);
    CHECK(h.count("start 1.1:approach") == 1);
    h.fail("1.1", "unreachable");
    in.tick(20);
    CHECK(state_of(in, "1.1") == Interpreter::StepState::Skipped and in.state() == S::Running);
    in.tick(30);
    CHECK(h.count("start 2:explore") == 2);   // the interrupted explore resumes
}
}   // namespace

// track (2026-12-27): the robot keeps facing a person until its time is over, somebody stops it, or the person is lost.
void track_lasts_until_its_time_or_the_loss()
{
    {   // its time over is what was asked: satisfied, the base freed, and the mission goes on
        FakeHost h;
        Interpreter in{h};
        in.start(parse("mission\n  track person_0 budget_s=60s\n  say done\n"), 0);
        in.tick(0);
        in.tick(59'900);
        CHECK(in.state() == S::Running and h.count("cancel 1:track") == 0);
        in.tick(60'000);
        in.tick(60'050);
        CHECK(h.count("cancel 1:track") == 1 and h.count("say done") == 1 and in.state() == S::Completed);
    }
    {   // no time given: it lasts
        FakeHost h;
        Interpreter in{h};
        in.start(parse("mission\n  track person_0\n  say done\n"), 0);
        in.tick(0);
        in.tick(3'600'000);
        CHECK(in.state() == S::Running and h.count("cancel 1:track") == 0 and h.count("say done") == 0);
    }
    {   // the person was lost: the step fails and says so, and what came after it does not happen
        FakeHost h;
        Interpreter in{h};
        in.start(parse("mission\n  track person_0 budget_s=60s\n  cross door_1\n"), 0);
        in.tick(0);
        h.fail("1", "lost");
        in.tick(10'000);
        in.tick(10'050);
        CHECK(in.state() == S::Failed and in.status() == "failed|1|lost" and h.count("start 2:cross") == 0);
    }
}

int main()
{
    std::setlocale(LC_ALL, "");

    // ── seq: one leaf at a time, in order; instant steps run in the same tick as the step before them ──────────────
    {
        FakeHost h;
        Interpreter in(h);
        CHECK(not in.start(parse("mission\n  cross door_27\n  say there\n  move distance_m=0.5\n"), 0).has_value());
        CHECK(in.state() == S::Running);
        in.tick(0);
        CHECK(h.log == std::vector<std::string>{"start 1:cross"});
        CHECK(in.status() == "in_progress");
        CHECK(in.progress().starts_with("1:cross door_27|running"));
        in.tick(100);
        CHECK(h.log.size() == 1);   // still running: nothing new
        h.done("1");
        in.tick(200);
        CHECK((h.log == std::vector<std::string>{"start 1:cross", "say there", "start 3:move"}));
        h.done("3");
        in.tick(300);
        CHECK(in.state() == S::Completed);
        CHECK(in.status() == "completed");
        const auto v = in.steps();
        CHECK(v.size() == 3 and v[0].state == Interpreter::StepState::Satisfied and v[0].t0 == 0 and v[0].t1 == 200);
        in.tick(400);
        CHECK(h.log.size() == 3);   // a finished mission does nothing more
    }

    // ── A refusal or a failure stops the mission at that step; later steps never start ────────────────────────────
    {
        FakeHost h;
        Interpreter in(h);
        h.refuse["1"] = "door 'door_9' is not in the graph";
        CHECK(not in.start(parse("mission\n  cross door_9\n  say never\n"), 0).has_value());
        in.tick(0);
        CHECK(in.state() == S::Failed);
        CHECK(in.status() == "failed|1|door 'door_9' is not in the graph");
        CHECK(h.count("say never") == 0);
    }
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  seq\n    open door_19\n    cross door_19\n"), 0);
        in.tick(0);
        h.fail("1.1", "door_wont_open");
        in.tick(10);
        CHECK(in.status() == "failed|1.1|door_wont_open");   // the step that failed, not its parent
        CHECK(h.count("start 1.2:cross") == 0);
    }

    // ── on_fail: retry restarts the step, skip carries on, abort (the default) propagates ──────────────────────────
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  cross door_27 retry=2\n  say through\n"), 0);
        in.tick(0);
        h.fail("1", "unreachable");
        in.tick(10);
        CHECK(h.count("start 1:cross") == 2);
        CHECK(in.steps()[0].attempt == 2);
        h.fail("1", "unreachable");
        in.tick(20);
        CHECK(h.count("start 1:cross") == 3);
        h.done("1");
        in.tick(30);
        CHECK(in.state() == S::Completed and h.count("say through") == 1);
    }
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  cross door_27 retry=1\n"), 0);
        in.tick(0);
        h.fail("1", "unreachable");
        in.tick(10);
        h.fail("1", "unreachable");
        in.tick(20);
        CHECK(in.status() == "failed|1|unreachable");
        CHECK(h.count("start 1:cross") == 2);   // the first try + 1 retry, no more
    }
    // ── why a step waits, and what the last attempt failed with, reach the progress (chat 2026-11-12: `cross room_3`
    //    explored room_1 for minutes and the person was told only "started" / "attempt 2/3") ──────────────────────
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  cross door_27 retry=2\n"), 0);
        in.tick(0);
        CHECK(in.steps()[0].note.empty() and in.steps()[0].after.empty());
        h.leaf["1"] = {.state = LeafState::Running, .detail = "no door I know of in room_1 leads to room_3 yet"};
        in.tick(10);
        CHECK(in.steps()[0].note == "no door I know of in room_1 leads to room_3 yet");
        CHECK(in.progress().find("waiting: no door I know of in room_1 leads to room_3 yet") != std::string::npos);
        h.fail("1", "door_unresolved");
        in.tick(20);   // attempt 2: the note is gone (a new attempt), the reason for the retry stays
        CHECK(in.steps()[0].attempt == 2 and in.steps()[0].note.empty() and in.steps()[0].after == "door_unresolved");
        CHECK(in.progress().find("attempt 2/3 after door_unresolved") != std::string::npos);
        h.leaf["1"] = {.state = LeafState::Running, .detail = "a|b"};
        in.tick(30);
        CHECK(in.progress().find("a|b") == std::string::npos);   // a '|' would break the bt_state fields
        h.done("1");
        in.tick(40);
        CHECK(in.steps()[0].note.empty());
    }
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  open door_19 on_fail=skip\n  say anyway\n"), 0);
        in.tick(0);
        h.fail("1", "door_wont_open");
        in.tick(10);
        CHECK(in.state() == S::Completed and h.count("say anyway") == 1);
        CHECK(in.steps()[0].state == Interpreter::StepState::Skipped and in.steps()[0].outcome == "door_wont_open");
    }
    {   // a composite retries as a whole: its body starts again from the first step
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  seq retry=1\n    open door_19\n    cross door_19\n"), 0);
        in.tick(0);
        h.done("1.1");
        in.tick(10);
        h.fail("1.2", "cross_unreachable");
        in.tick(20);
        CHECK(h.count("start 1.1:open") == 2);
    }

    // ── repeat times: the body N times, in order ───────────────────────────────────────────────────────────────────
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  repeat 2\n    cross door_1\n    cross door_2\n"), 0);
        for (std::uint64_t t = 0; t < 10 and in.state() == S::Running; ++t)
        {
            in.tick(t * 10);
            if (not h.started.empty()) h.done(h.started.back().id);
        }
        CHECK((h.log == std::vector<std::string>{"start 1.1:cross", "start 1.2:cross", "start 1.1:cross", "start 1.2:cross"}));
        CHECK(in.state() == S::Completed);
    }

    // ── repeat until: checked before every iteration; the budget ends it, cancelling what runs ─────────────────────
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  repeat until=in_room(room_2) budget_s=60s\n    cross door_1\n"), 0);
        h.belief["in_room(room_2)"] = 0;
        in.tick(0);
        h.done("1.1");
        in.tick(10);
        CHECK(h.count("start 1.1:cross") == 2);
        h.belief["in_room(room_2)"] = 1;
        h.done("1.1");
        in.tick(20);
        CHECK(in.state() == S::Completed and h.count("start 1.1:cross") == 2);
    }
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  repeat until=in_room(room_2) budget_s=60s\n    cross door_1\n"), 0);
        in.tick(0);
        in.tick(59'999);
        CHECK(in.state() == S::Running);
        in.tick(60'000);
        CHECK(in.status() == "failed|1|budget_exhausted");
        CHECK(h.count("cancel 1.1:cross") == 1);
    }
    {   // a body that never waits does not spin: one iteration per tick
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  repeat until=in_room(room_2) budget_s=1s\n    say again\n"), 0);
        in.tick(0);
        CHECK(h.count("say again") == 1);
        in.tick(10);
        CHECK(h.count("say again") == 2);
    }

    // ── explore: until ends it early, the budget ends it; with an until unmet the budget is a failure ──────────────
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  explore room_2 budget_s=30s\n"), 0);
        in.tick(0);
        in.tick(29'000);
        CHECK(in.state() == S::Running);
        in.tick(30'000);
        CHECK(in.state() == S::Completed and h.count("cancel 1:explore") == 1);   // "explore for 30 s" is done
    }
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  explore room_2 until=explored(room_2)>=0.9 budget_s=30s\n"), 0);
        h.belief["explored(room_2)"] = 0.5;
        in.tick(0);
        h.belief["explored(room_2)"] = 0.9;
        in.tick(1000);
        CHECK(in.state() == S::Completed and h.count("cancel 1:explore") == 1);
    }
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  explore room_2 until=explored(room_2)>=0.9 budget_s=30s\n"), 0);
        in.tick(0);   // the belief is unknown: never satisfied
        in.tick(30'000);
        CHECK(in.status() == "failed|1|budget_exhausted");
    }
    {   // already true before it starts: nothing to do, and nothing is started
        FakeHost h;
        Interpreter in(h);
        h.belief["explored(room_2)"] = 0.95;
        in.start(parse("mission\n  explore room_2 until=explored(room_2)>=0.9 budget_s=30s\n"), 0);
        in.tick(0);
        CHECK(in.state() == S::Completed and h.count("start 1:explore") == 0);
    }

    // ── wait at= (tense spec 2026-11-14 §1): ends at a WALL-clock time, says how long is left; a past time ends at once ──
    {
        const std::string at = "2026-11-14T18:00:00+01:00";   // = 17:00:00Z
        const std::int64_t t_at = *parse_iso(at);
        FakeHost h;
        h.wall = t_at - 42 * 60'000;
        Interpreter in(h);
        CHECK(not in.start(parse("mission\n  wait at=\"" + at + "\"\n  say \"go\"\n"), 0).has_value());
        in.tick(0);
        CHECK(h.count("start 1:wait") == 1 and in.state() == S::Running);
        CHECK(in.steps()[0].note == "until 18:00 (in 42 min)");
        h.wall = t_at - 1;
        in.tick(600'000);                 // the steady clock is not what it reads
        CHECK(in.state() == S::Running and in.steps()[0].note == "until 18:00 (in 1 min)");
        h.wall = t_at;
        in.tick(600'010);
        CHECK(in.state() == S::Completed and h.count("say go") == 1 and h.count("cancel 1:wait") == 1);
    }
    {
        FakeHost h;
        h.wall = *parse_iso("2026-11-14T19:00:00+01:00");   // already past
        Interpreter in(h);
        in.start(parse("mission\n  wait at=\"2026-11-14T18:00:00+01:00\"\n"), 0);
        in.tick(0);
        CHECK(in.state() == S::Completed);
    }
    {
        FakeHost h;
        h.wall = *parse_iso("2026-11-14T08:00:00+01:00");
        h.belief["door_open(door_1)"] = 0.9;                 // until still ends it early
        Interpreter in(h);
        in.start(parse("mission\n  wait at=\"2026-11-14T18:00:00+01:00\" until=door_open(door_1)>=0.8\n"), 0);
        in.tick(0);
        CHECK(in.state() == S::Completed);
        FakeHost h2;
        h2.wall = *parse_iso("2026-11-14T08:00:00+01:00");
        Interpreter in2(h2);
        in2.start(parse("mission\n  wait at=\"2026-11-15T09:30:00+01:00\"\n"), 0);
        in2.tick(0);
        CHECK(in2.steps()[0].note == "until 09:30 on 2026-11-15 (in 26 h)");
    }

    // ── wait: s elapses, or until holds (a `<` boundary too), or the person says resume ────────────────────────────
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  wait s=5s\n"), 0);
        in.tick(0);
        CHECK(h.count("start 1:wait") == 1);   // the host holds the base, armed
        in.tick(4'999);
        CHECK(in.state() == S::Running);
        in.tick(5'000);
        CHECK(in.state() == S::Completed and h.count("cancel 1:wait") == 1);
    }
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  wait until=door_open(door_19)<0.5\n"), 0);
        h.belief["door_open(door_19)"] = 0.8;
        in.tick(0);
        in.tick(100);
        CHECK(in.state() == S::Running);
        h.belief["door_open(door_19)"] = 0.2;
        in.tick(200);
        CHECK(in.state() == S::Completed);
    }
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  wait until=in_room(room_2)\n  say thanks\n"), 0);
        CHECK(not in.resume(0));   // nothing is waiting yet: the first tick has not run
        in.tick(0);
        CHECK(in.resume(50));
        in.tick(100);
        CHECK(in.state() == S::Completed and h.count("say thanks") == 1);
        CHECK(in.steps()[0].outcome == "resumed");
    }
    {   // resume ends only a wait, never another step
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  cross door_1\n"), 0);
        in.tick(0);
        CHECK(not in.resume(10));
        CHECK(in.state() == S::Running);
    }

    // ── anchors: captured at the step, resolved to a pose before the host sees them ───────────────────────────────
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\nanchor start = pose:room_1(0.4, -1.1, 1.5, 0.05)\n  anchor here\n  go_to anchor:here\n"
                       "  go_to anchor:start standoff_m=0.8m\n"), 0);
        in.tick(0);
        CHECK(h.started.size() == 1);
        const auto to = h.started[0].ref("to");
        CHECK(to.has_value() and to->kind == Ref::Kind::Pose and to->pose == *h.where);
        h.done("2");
        h.where->x = 9;   // the robot moved: the anchor keeps the pose it had at the step
        in.tick(10);
        const auto start = h.started.back().ref("to");
        CHECK(start.has_value() and start->kind == Ref::Kind::Pose and start->pose.x == 0.4 and start->pose.y == -1.1);
        CHECK(h.started.back().number("standoff_m") == 0.8);   // other fields pass through
    }
    {
        FakeHost h;
        Interpreter in(h);
        h.where.reset();
        in.start(parse("mission\n  anchor here\n  go_to anchor:here\n"), 0);
        in.tick(0);
        CHECK(in.status() == "failed|1|no_pose");
    }

    // ── cross expect: the passage finishing is not enough, the robot must be in that room ──────────────────────────
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  cross door_27 expect=room_2\n"), 0);
        in.tick(0);
        h.belief["in_room(room_2)"] = 0;
        h.done("1");
        in.tick(10);
        CHECK(in.status() == "failed|1|wrong_room");
    }
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  cross door_27 expect=room_2\n"), 0);
        in.tick(0);
        h.belief["in_room(room_2)"] = 1;
        h.done("1");
        in.tick(10);
        CHECK(in.state() == S::Completed);
    }

    // ── stop is a step that halts the base; the mission goes on ───────────────────────────────────────────────────
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  stop\n  say stopped\n"), 0);
        in.tick(0);
        CHECK((h.log == std::vector<std::string>{"halt", "say stopped"}) and in.state() == S::Completed);
    }

    // ── cancel: what runs is cancelled; the edge reports why; a new start supersedes ──────────────────────────────
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  seq\n    explore room_2 budget_s=60s\n"), 0);
        in.tick(0);
        in.cancel("stopped_by_user", 10);
        CHECK(in.state() == S::Aborted and in.status() == "aborted|stopped_by_user");
        CHECK(h.count("cancel 1.1:explore") == 1);
        CHECK(in.steps()[1].state == Interpreter::StepState::Cancelled);
        in.tick(20);
        CHECK(h.count("start 1.1:explore") == 1);
    }
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission \"a\"\n  cross door_1\n"), 0);
        in.tick(0);
        CHECK(not in.start(parse("mission \"b\"\n  cross door_2\n"), 10).has_value());
        CHECK(h.count("cancel 1:cross") == 1);
        CHECK(in.title() == "b" and in.state() == S::Running);
        bool superseded = false;
        for (const auto& e : in.take_events()) superseded = superseded or e.find("superseded") != std::string::npos;
        CHECK(superseded);
    }

    // ── an invalid mission is refused before anything moves, and a running one is left alone ──────────────────────
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  cross door_1\n"), 0);
        in.tick(0);
        Mission bad = parse("mission\n  stop\n");
        bad.steps[0].op = "fly";
        const auto e = in.start(bad, 10);
        CHECK(e.has_value() and e->status() == "unsupported:fly");
        CHECK(in.state() == S::Running and h.count("cancel 1:cross") == 0);
    }

    // ── progress text: where it is, in what state, and the last thing that happened ───────────────────────────────
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  repeat 2\n    cross passage:passage_0@room_2 retry=1\n"), 0);
        in.tick(0);
        h.fail("1.1", "unreachable");
        in.tick(10);
        const std::string p = in.progress();
        CHECK(p.starts_with("1.1:cross passage:passage_0@room_2|running"));
        CHECK(p.find("attempt 2/2") != std::string::npos);
        CHECK(p.find("iteration 1/2") != std::string::npos);
        CHECK(not in.take_events().empty() and in.take_events().empty());   // drained once
    }

    // ── steps(): a repeat reports how many iterations it has finished ─────────────────────────────────────────────
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  repeat 3\n    cross door_1\n"), 0);
        in.tick(0);
        CHECK(in.steps().at(0).id == "1" and in.steps().at(0).iteration == 0);
        h.done("1.1");
        in.tick(10);
        CHECK(in.steps().at(0).iteration == 1);
        CHECK(in.steps().at(1).id == "1.1" and in.steps().at(1).state == Interpreter::StepState::Running);   // iteration 2 began
    }

    // ── a cancel names its outcome on every step it closes, and the serial counts missions ────────────────────────
    {
        FakeHost h;
        Interpreter in(h);
        CHECK(in.serial() == 0);
        in.start(parse("mission\n  repeat 2\n    cross door_1\n"), 0);
        CHECK(in.serial() == 1);
        in.tick(0);
        in.cancel("stopped_by_user", 5);
        CHECK(in.steps().at(0).state == Interpreter::StepState::Cancelled and in.steps().at(0).outcome == "stopped_by_user");
        CHECK(in.steps().at(1).state == Interpreter::StepState::Cancelled and in.steps().at(1).outcome == "stopped_by_user");
        CHECK(in.span().first == 0 and in.span().second == 5);
        in.start(parse("mission\n  say hi\n"), 10);
        CHECK(in.serial() == 2);
    }

    // ── report is satisfied at once, with no host call; cross bind=NAME binds $NAME to the room entered ──────────
    {
        FakeHost h;
        Interpreter in(h);
        CHECK(not in.start(parse("mission\n  cross door_1 bind=next\n  explore $next budget_s=5s\n  report \"x\"\n"), 0).has_value());
        in.tick(0);
        CHECK(h.log == std::vector<std::string>{"start 1:cross"});
        h.room = "room_2";
        h.done("1");
        in.tick(10);
        CHECK(h.started.size() == 2 and h.started.back().op == "explore");
        CHECK(h.count("bind next=room_2") == 1);   // the host hears what was latched (the controller logs it)
        const auto room = h.started.back().ref("room");
        CHECK(room.has_value() and room->name == "room_2" and room->kind == Ref::Kind::Node);
        in.tick(5010);
        CHECK(in.steps().at(2).state == Interpreter::StepState::Satisfied);
        CHECK(h.count("start 3:report") == 0);
        CHECK(in.state() == S::Completed);
    }
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  cross door_1 bind=next\n  explore $next budget_s=5s\n"), 0);
        in.tick(0);
        h.room = std::nullopt;
        h.done("1");
        in.tick(10);
        CHECK(in.status() == "failed|1|no_room");
        CHECK(h.started.size() == 1);
    }
    // a $NAME inside a predicate ref is substituted before the host evaluates it
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  cross door_1 bind=next\n  wait until=in_room($next) s=5\n"), 0);
        in.tick(0);
        h.room = "room_2";
        h.done("1");
        in.tick(10);
        in.tick(20);
        CHECK(not h.evaled.empty() and h.evaled.back() == text_detail::pred_text(Pred{.name = "in_room", .refs = {{"room", Ref{.kind = Ref::Kind::Node, .name = "room_2"}}}}));
        CHECK(h.evaled.empty() or h.evaled.back().find("$") == std::string::npos);
    }

    // ── pause / unpause: the running leaf is cancelled, the clocks freeze, the step restarts whole and without a retry ──
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  explore room_1 budget_s=10s\n"), 0);
        in.tick(0);
        CHECK(in.pause(3000));
        CHECK(h.count("cancel 1:explore") == 1);
        CHECK(in.status() == "paused|1" and in.paused());
        CHECK(in.progress().starts_with("1:explore"));
        in.tick(60000);
        CHECK(in.steps()[0].state == Interpreter::StepState::Running);
        CHECK(h.count("start 1:explore") == 1);
        CHECK(in.unpause(60000) and not in.paused());
        in.tick(60000);
        CHECK(h.count("start 1:explore") == 2);
        in.tick(69000);
        CHECK(in.state() == S::Running);
        in.tick(70000);
        CHECK(in.state() == S::Completed);
        CHECK(in.steps()[0].attempt == 1);
        CHECK(not in.unpause(70000));
    }
    {
        FakeHost h;
        Interpreter in(h);
        CHECK(not in.pause(0));
        in.start(parse("mission\n  explore room_1 budget_s=10s\n"), 0);
        in.tick(0);
        CHECK(in.pause(1));
        CHECK(not in.pause(2));
    }
    {
        FakeHost h;
        Interpreter in(h);
        in.start(parse("mission\n  explore room_1 budget_s=10s\n"), 0);
        in.tick(0);
        in.pause(5);
        in.cancel("cancelled", 6);
        CHECK(in.status() == "aborted|cancelled" and not in.paused());
    }

    test_transitions_per_attempt();
    test_transitions_per_iteration();
    test_transitions_close_every_open_step();

    if_true_runs_then();
    if_false_runs_else();
    if_false_no_else_satisfied();
    if_unknown_fails_cannot_evaluate();
    explore_until_seen_new_object();
    until_seen_never_holds_budget_ends();
    watch_ignores_known_objects();
    watch_continue_report_every_new();
    watch_class_fires_once_per_object();
    watch_known_object_reborn_class_ignores_node_fires();
    watch_continue_moving_body_pauses_and_resumes();
    watch_queue_in_order();
    watch_stop_cancels_scope_mission_completes();
    watch_in_repeat_rearms();
    watch_scope_ends_with_siblings();
    watch_waits_while_leaf_not_interruptible();
    watch_queue_drains_before_scope_ends();
    two_watches_one_driver();
    watch_stop_goes_through_where_restart_waits();
    watch_say_substitutes_each();
    watch_failed_reaction_is_skipped();
    track_lasts_until_its_time_or_the_loss();

    std::println("mission_interpreter_test: {} checks, {} failures", checks, failures);
    return failures == 0 ? 0 : 1;
}
