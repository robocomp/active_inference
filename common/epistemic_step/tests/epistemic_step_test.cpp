// epistemic_step_test.cpp — G6 through rc::epistemic::step: a blocked standpoint (p_stand = 0) is published at gain 0, a free one at the
// planner's gain, and a proposal with no p_stand is untouched. EG1: there is no verification floor; a completed look's hold publishes
// 0 and nothing raises it again.
// The step is a template over the instance and the graph, so a stand-in instance with a recording affordance and a stand-in graph run
// the REAL step(); the affordance node id stays 0, so the graph is never asked anything.
#include <cstdio>
#include <cstdint>

#include "../epistemic_step.h"

static int fails = 0;
#define CHECK(cond, msg) do { const bool ok_ = (cond); std::printf("  %-66s %s\n", msg, ok_ ? "ok" : "FAIL"); if (not ok_) ++fails; } while (0)

namespace
{
struct FakeAffordance
{
    rc::AffordanceTarget last; int updates = 0, holds = 0;
    std::uint64_t node_id() const { return 0; }
    void hold_offered() { ++holds; }
    void update(const rc::AffordanceTarget& t, bool) { last = t; ++updates; }
};
struct FakeGraph
{
    std::optional<int> get_node(std::uint64_t) { return std::nullopt; }
    template <class Att> std::optional<bool> get_attrib_by_name(const int&) { return std::nullopt; }
};
struct FakeInst { int epistemic_cooldown = 0; bool epistemic_pending = false; std::string node_name = "fake"; FakeAffordance affordance; };
struct ProposalWith { float epistemic_target_x_m = 1, epistemic_target_y_m = 2, epistemic_target_yaw_rad = 0.5f, epistemic_gain = 0.0f;
                      bool valid = true; float p_stand = 1.0f; };
struct ProposalWithout { float epistemic_target_x_m = 1, epistemic_target_y_m = 2, epistemic_target_yaw_rad = 0.5f, epistemic_gain = 0.0f;
                         bool valid = true; };
// ET1: an instance whose cooldown is a TIME in nominal periods (countable_concept)
struct FakeInstF { float epistemic_cooldown = 0.0f; bool epistemic_pending = false; std::string node_name = "fakeF"; FakeAffordance affordance; };
// calls of step() at tick_span until the cooldown has run out
template <class I>
int calls_to_expire(I& inst, float cooldown, float span)
{
    inst.epistemic_cooldown = cooldown;
    rc::epistemic::StepInputs in; in.tick_span = span;
    rc::epistemic::StepHooks<ProposalWithout> hooks; hooks.compute = []() -> std::optional<ProposalWithout> { return std::nullopt; };
    FakeGraph graph;
    int n = 0;
    while (inst.epistemic_cooldown > 0 and n < 10000) { rc::epistemic::step(inst, graph, in, hooks); ++n; }
    return n;
}
template <class P>
float run(float gain, float p, FakeInst& inst)
{
    P prop; prop.epistemic_gain = gain;
    if constexpr (requires { prop.p_stand; }) prop.p_stand = p;
    rc::epistemic::StepInputs in;
    rc::epistemic::StepHooks<P> hooks; hooks.compute = [&]() -> std::optional<P> { return prop; };
    FakeGraph graph;
    rc::epistemic::step(inst, graph, in, hooks);
    return inst.affordance.last.gain;
}
}

int main()
{
    std::printf("epistemic_step_test\n");
    { FakeInst i; CHECK(run<ProposalWith>(0.0f, 0.0f, i) == 0.0f and i.affordance.updates == 1,
                        "blocked standpoint: published at gain 0 (not skipped)"); }
    { FakeInst i; CHECK(run<ProposalWith>(0.3f, 0.0f, i) == 0.0f, "blocked, raw gain 0.3: 0"); }
    { FakeInst i; CHECK(run<ProposalWith>(0.3f, 1.0f, i) == 0.3f, "free standpoint: the planner's gain"); }
    { FakeInst i; CHECK(run<ProposalWithout>(0.3f, 1.0f, i) == 0.3f, "a proposal without p_stand is untouched"); }
    // K3: p_stand is a probability; it scales the published gain once
    { FakeInst i; CHECK(run<ProposalWith>(0.8f, 0.25f, i) == 0.2f, "K3: P(stand) 0.25: published 0.8 x 0.25 once"); }
    // EG1: the post-completion hold publishes 0, whatever the planner offers (the existence term included) — nothing restores it
    { FakeInst i; i.epistemic_cooldown = 5; CHECK(run<ProposalWith>(0.69f, 1.0f, i) == 0.0f, "EG1: in the hold, a 0.69-nat offer publishes 0"); }
    { FakeInst i; i.epistemic_cooldown = 1;
      CHECK(run<ProposalWith>(0.69f, 1.0f, i) == 0.69f, "EG1: the hold's last tick has run out: the offer is back at the planner's gain"); }
    // ET1: a float cooldown counts down by tick_span (time in nominal periods); an int one by 1 per call, as before
    { FakeInstF f; CHECK(calls_to_expire(f, 200.0f, 2.0f) == 100, "ET1: 200 nominal periods at 5 Hz (span 2): 100 calls"); }
    { FakeInstF f; CHECK(calls_to_expire(f, 200.0f, 0.5f) == 400, "ET1: 200 nominal periods at 20 Hz (span 0.5): 400 calls"); }
    { FakeInst i;  CHECK(calls_to_expire(i, 200, 2.0f) == 200, "ET1: an int cooldown ignores tick_span (1 per call)"); }
    std::printf("%s (%d failed)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
