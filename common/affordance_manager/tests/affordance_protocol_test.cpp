#include <bit>
#include "../affordance_manager.h"
#include "../update_if_live.h"

#include <dsr/api/dsr_api.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace
{
struct TestFailure
{
    bool failed = false;

    void expect(bool condition, const std::string &message)
    {
        if (condition)
            return;

        failed = true;
        std::cerr << "[FAIL] " << message << '\n';
    }
};

struct GraphFixture
{
    std::shared_ptr<DSR::DSRGraph> graph;
    std::uint64_t room_id = 0;
};

GraphFixture create_graph_fixture()
{
    GraphFixture fixture;
    static int fixture_index = 0;
    const auto graph_name = "affordance_protocol_test_" + std::to_string(fixture_index);
    const auto agent_id = 919 + fixture_index;
    const auto domain_id = static_cast<int8_t>(40 + fixture_index);
    ++fixture_index;

    fixture.graph = std::make_shared<DSR::DSRGraph>(graph_name,
                                                    agent_id,
                                                    std::string(AFFORDANCE_TEST_SHADOW_JSON),
                                                    true,
                                                    domain_id,
                                                    DSR::Queue);

    DSR::Node room = DSR::Node::create<room_node_type>(graph_name + "_room");
    fixture.graph->add_or_modify_attrib_local<level_att>(room, 1);
    const auto room_id = fixture.graph->insert_node(room);
    if (!room_id.has_value())
        throw std::runtime_error("could not insert test room node");
    fixture.room_id = room_id.value();
    return fixture;
}

std::optional<DSR::Node> get_required_node(const std::shared_ptr<DSR::DSRGraph> &graph, const std::string &name, TestFailure &failure)
{
    const auto node_opt = graph->get_node(name);
    failure.expect(node_opt.has_value(), "missing node '" + name + "'");
    return node_opt;
}

void expect_protocol_state(const std::shared_ptr<DSR::DSRGraph> &graph,
                           const std::string &name,
                           bool expected_active,
                           bool expected_pending,
                           TestFailure &failure)
{
    const auto node_opt = get_required_node(graph, name, failure);
    if (!node_opt.has_value())
        return;

    const bool active = graph->get_attrib_by_name<active_att>(node_opt.value()).value_or(false);
    const bool pending = graph->get_attrib_by_name<epistemic_pending_att>(node_opt.value()).value_or(false);
    failure.expect(active == expected_active,
                   "unexpected active flag for '" + name + "': expected=" + std::to_string(expected_active) + " actual=" + std::to_string(active));
    failure.expect(pending == expected_pending,
                   "unexpected pending flag for '" + name + "': expected=" + std::to_string(expected_pending) + " actual=" + std::to_string(pending));
}

void test_multi_producer_claim_order(TestFailure &failure)
{
    auto [graph, room_id] = create_graph_fixture();

    rc::AffordanceManager room_producer{"room_concept_affordance"};
    rc::AffordanceManager table_producer{"table_concept_affordance"};
    rc::AffordanceManager controller;

    failure.expect(room_producer.publish_target(graph, room_id, 1.f, 1.f, 0.1f, 0.4f), "room producer failed to publish target");
    failure.expect(table_producer.publish_target(graph, room_id, 2.f, 2.f, 0.2f, 0.9f), "table producer failed to publish target");

    expect_protocol_state(graph, "room_concept_affordance", false, true, failure);
    expect_protocol_state(graph, "table_concept_affordance", false, true, failure);

    const auto first = controller.select_target(graph);
    failure.expect(first.has_value(), "controller did not select any affordance");
    if (first.has_value())
        failure.expect(first->node_name == "table_concept_affordance", "controller did not pick highest-gain affordance first");

    expect_protocol_state(graph, "table_concept_affordance", true, true, failure);
    expect_protocol_state(graph, "room_concept_affordance", false, true, failure);
    failure.expect(table_producer.is_executing(graph), "table affordance should be executing after claim");
    failure.expect(!room_producer.is_executing(graph), "room affordance should remain offered while table is executing");

    controller.mark_reached(graph, rc::affordance::Outcome::Satisfied);

    expect_protocol_state(graph, "table_concept_affordance", false, false, failure);
    const auto second = controller.select_target(graph);
    failure.expect(second.has_value(), "controller did not continue with remaining offered affordance");
    if (second.has_value())
        failure.expect(second->node_name == "room_concept_affordance", "controller did not pick remaining room affordance second");

    expect_protocol_state(graph, "room_concept_affordance", true, true, failure);
    controller.mark_reached(graph, rc::affordance::Outcome::Satisfied);
    expect_protocol_state(graph, "room_concept_affordance", false, false, failure);
}

void test_republish_same_node_after_completion(TestFailure &failure)
{
    auto [graph, room_id] = create_graph_fixture();

    rc::AffordanceManager room_producer{"room_concept_affordance"};
    rc::AffordanceManager controller;

    failure.expect(room_producer.publish_target(graph, room_id, 1.f, 1.f, 0.0f, 0.3f), "initial affordance publish failed");
    const auto first = controller.select_target(graph);
    failure.expect(first.has_value(), "controller failed to claim first affordance");
    controller.mark_reached(graph, rc::affordance::Outcome::Satisfied);
    expect_protocol_state(graph, "room_concept_affordance", false, false, failure);

    failure.expect(room_producer.publish_target(graph, room_id, 4.f, 5.f, 0.7f, 0.8f), "republish on same affordance node failed");
    expect_protocol_state(graph, "room_concept_affordance", false, true, failure);

    const auto second = controller.select_target(graph);
    failure.expect(second.has_value(), "controller failed to reclaim republished affordance");
    if (second.has_value())
    {
        failure.expect(second->node_name == "room_concept_affordance", "controller selected wrong affordance on republish");
        failure.expect(std::abs(second->room_pos.x() - 4.f) < 1e-4f && std::abs(second->room_pos.y() - 5.f) < 1e-4f,
                       "controller did not observe updated target coordinates after republish");
        failure.expect(std::abs(second->yaw_rad - 0.7f) < 1e-4f, "controller did not observe updated yaw after republish");
        failure.expect(std::abs(second->epistemic_gain - 0.8f) < 1e-4f, "controller did not observe updated gain after republish");
    }
}

void test_invalid_state_is_not_claimed(TestFailure &failure)
{
    auto [graph, room_id] = create_graph_fixture();

    rc::AffordanceManager room_producer{"room_concept_affordance"};
    rc::AffordanceManager controller;

    failure.expect(room_producer.publish_target(graph, room_id, 1.f, 2.f, 0.3f, 0.5f), "producer failed to publish affordance for invalid-state test");

    const auto node_opt = get_required_node(graph, "room_concept_affordance", failure);
    if (!node_opt.has_value())
        return;

    auto node = node_opt.value();
    graph->add_or_modify_attrib_local<active_att>(node, true);
    graph->add_or_modify_attrib_local<epistemic_pending_att>(node, false);
    graph->update_node(node);

    const auto selection = controller.select_target(graph);
    failure.expect(!selection.has_value(), "controller should ignore invalid affordance state active=true,pending=false");
    failure.expect(!room_producer.is_executing(graph), "producer should not report invalid state as executing");

    failure.expect(room_producer.publish_target(graph, room_id, 6.f, 7.f, 0.9f, 0.6f), "producer failed to recover from invalid state by republishing");
    const auto recovered = controller.select_target(graph);
    failure.expect(recovered.has_value(), "controller failed to claim affordance after valid republish");
}

void test_completion_event_is_consumed_once(TestFailure &failure)
{
    auto [graph, room_id] = create_graph_fixture();

    rc::AffordanceManager room_producer{"room_concept_affordance"};
    rc::AffordanceManager controller;

    failure.expect(room_producer.publish_target(graph, room_id, 1.f, 1.f, 0.1f, 0.4f), "producer failed to publish affordance for completion-event test");
    const auto first = controller.select_target(graph);
    failure.expect(first.has_value(), "controller failed to claim affordance for completion-event test");

    room_producer.monitor_execution(graph);
    failure.expect(!room_producer.consume_completion_event(), "completion event should not be raised while affordance is still executing");

    controller.mark_reached(graph, rc::affordance::Outcome::Satisfied);
    room_producer.monitor_execution(graph);
    failure.expect(room_producer.consume_completion_event(), "producer did not observe completion event after controller finished affordance");
    failure.expect(!room_producer.consume_completion_event(), "completion event should be consumable only once");
}

// The claim observer (the controller's episodic journal): Start once per claimed (affordance, epoch), End
// "preempted" when the claim moves to another affordance or is released, End <outcome> on mark_reached.
void claim_observer_start_preempt_outcome(TestFailure &failure)
{
    auto [graph, room_id] = create_graph_fixture();
    // publish_executing writes from OUR agent node; a bare test graph may not have one yet.
    if (not rc::AffordanceManager::own_agent_node_id(graph).has_value())
    {
        DSR::Node agent = DSR::Node::create<agent_node_type>("claim_observer_test_agent");
        graph->add_or_modify_attrib_local<agent_id_att>(agent, static_cast<std::uint32_t>(graph->get_agent_id()));
        graph->add_or_modify_attrib_local<level_att>(agent, 0);
        failure.expect(graph->insert_node(agent).has_value(), "could not insert the test agent node");
    }
    rc::AffordanceManager a_producer{"aff_table_epistemic"};
    rc::AffordanceManager b_producer{"aff_door_cross"};
    rc::AffordanceManager controller;
    failure.expect(a_producer.publish_target(graph, room_id, 1.f, 1.f, 0.f, 0.4f), "producer A failed to publish");
    failure.expect(b_producer.publish_target(graph, room_id, 2.f, 2.f, 0.f, 0.9f), "producer B failed to publish");
    const auto a = graph->get_node("aff_table_epistemic");
    const auto b = graph->get_node("aff_door_cross");
    failure.expect(a.has_value() and b.has_value(), "affordance nodes missing");
    if (not a.has_value() or not b.has_value()) return;
    {   // B carries a pragmatic kind; A has none (the epistemic look-at-it offer)
        auto n = b.value();
        graph->add_or_modify_attrib_local<aff_kind_att>(n, std::string("cross"));
        graph->update_node(n);
    }

    std::vector<rc::AffordanceManager::ClaimEvent> events;
    controller.set_claim_observer([&events](const rc::AffordanceManager::ClaimEvent &e) { events.push_back(e); });
    using K = rc::AffordanceManager::ClaimEvent::Kind;

    failure.expect(controller.publish_executing(graph, a->id(), 3, 1.f, 1.f, 0.f), "claim A failed");
    failure.expect(controller.publish_executing(graph, a->id(), 3, 1.1f, 1.f, 0.f), "re-claim A (moved pose) failed");
    failure.expect(events.size() == 1, "same (affordance, epoch) must fire one Start, got " + std::to_string(events.size()));
    if (events.size() >= 1)
    {
        const auto &e = events[0];
        failure.expect(e.kind == K::Start and e.affordance == "aff_table_epistemic" and e.epoch == 3,
                       "first event must be Start A epoch 3");
        failure.expect(std::abs(e.gain - 0.4f) < 1e-5f, "Start A must quote the advertised gain");
        failure.expect(e.kind_label == "epistemic", "a node with no aff_kind is the epistemic offer, got '" + e.kind_label + "'");
        failure.expect(e.target == graph->get_node(room_id)->name() and e.target_type == "room",
                       "target must be the affordance's parent, got '" + e.target + "'/'" + e.target_type + "'");
        failure.expect(not e.producer.empty(), "producer must name the agent that created the node");
        failure.expect(e.contract.find("\"policy\":\"reach\"") != std::string::npos, "contract JSON must carry the policy: " + e.contract);
    }

    failure.expect(controller.publish_executing(graph, b->id(), 7, 2.f, 2.f, 0.f), "claim B failed");
    failure.expect(events.size() == 3, "switching claims must fire End A + Start B, got " + std::to_string(events.size()));
    if (events.size() == 3)
    {
        failure.expect(events[1].kind == K::End and events[1].affordance == "aff_table_epistemic"
                       and events[1].outcome == "preempted", "second event must be End A preempted");
        failure.expect(events[2].kind == K::Start and events[2].affordance == "aff_door_cross" and events[2].epoch == 7
                       and events[2].kind_label == "cross", "third event must be Start B (kind cross)");
    }
    failure.expect(controller.publish_executing(graph, b->id(), 7, 2.f, 2.f, 0.f), "republish B failed");
    failure.expect(events.size() == 3, "republishing the same claim must fire nothing");

    // mark_reached stamps its outcome only on the claim it completes: the selector takes A (B is pragmatic, never
    // taken by default), so claiming it makes A the current affordance.
    const auto sel = controller.select_target(graph);
    failure.expect(sel.has_value() and sel->node_name == "aff_table_epistemic", "the selector should hold A");
    failure.expect(controller.publish_executing(graph, a->id(), 3, 1.f, 1.f, 0.f), "claim the selected A failed");
    failure.expect(events.size() == 5 and events[3].outcome == "preempted" and events[4].kind == K::Start,
                   "claiming A must end B preempted and start A");
    controller.mark_reached(graph, rc::affordance::Outcome::Satisfied);
    failure.expect(events.size() == 6 and events.back().kind == K::End and events.back().affordance == "aff_table_epistemic"
                   and events.back().outcome == "satisfied", "mark_reached must fire End A satisfied");
    controller.mark_reached(graph, rc::affordance::Outcome::Satisfied);
    failure.expect(events.size() == 6, "a second mark_reached with no open claim must fire nothing");

    // An ABANDONED claim (clear_current: a click target or a mission took the base) is preempted, never stamped
    // with the outcome of whatever mark_reached completes next.
    failure.expect(controller.publish_executing(graph, a->id(), 5, 1.f, 1.f, 0.f), "claim A for the abandon case failed");
    controller.clear_current();
    controller.mark_reached(graph, rc::affordance::Outcome::Unreachable);
    failure.expect(events.size() == 8 and events.back().kind == K::End and events.back().affordance == "aff_table_epistemic"
                   and events.back().outcome == "preempted",
                   "mark_reached after clear_current must end the abandoned claim 'preempted', got '"
                   + (events.empty() ? std::string() : events.back().outcome) + "'");

    failure.expect(controller.publish_executing(graph, a->id(), 4, 1.f, 1.f, 0.f), "claim A again failed");
    controller.release_execution_claim(graph);
    failure.expect(events.size() == 10 and events.back().kind == K::End and events.back().outcome == "preempted",
                   "releasing a claim must fire End preempted");

    // An executing edge persisted from a previous run (same affordance, epoch and pose): the new run still reports it.
    failure.expect(controller.publish_executing(graph, a->id(), 6, 1.f, 1.f, 0.f), "claim A epoch 6 failed");
    rc::AffordanceManager next_run;
    std::vector<rc::AffordanceManager::ClaimEvent> next_events;
    next_run.set_claim_observer([&next_events](const rc::AffordanceManager::ClaimEvent &e) { next_events.push_back(e); });
    failure.expect(next_run.publish_executing(graph, a->id(), 6, 1.f, 1.f, 0.f), "next run's re-claim failed");
    failure.expect(next_events.size() == 1 and next_events[0].kind == K::Start and next_events[0].epoch == 6,
                   "an unchanged persisted edge must still fire Start once in a new run");

    // A PRE-ROLLOUT producer (no epoch, e.g. afford_room): the controller drives it without an `executing` edge, and
    // note_claim still reports it — live 2026-10-18, a whole day of afford_room drives was missing from the journal.
    rc::AffordanceManager consumer;
    std::vector<rc::AffordanceManager::ClaimEvent> ev0;
    consumer.set_claim_observer([&ev0](const rc::AffordanceManager::ClaimEvent &e) { ev0.push_back(e); });
    consumer.note_claim(graph, b->id(), 0);
    consumer.note_claim(graph, b->id(), 0);
    failure.expect(ev0.size() == 1 and ev0[0].kind == K::Start and ev0[0].epoch == 0
                   and ev0[0].affordance == "aff_door_cross", "an epoch-0 claim must fire one Start, epoch 0");
    consumer.note_claim(graph, a->id(), 0);
    failure.expect(ev0.size() == 3 and ev0[1].kind == K::End and ev0[1].outcome == "preempted" and ev0[2].kind == K::Start,
                   "moving an epoch-0 claim must end the old one preempted and start the new one");
    consumer.release_execution_claim(graph);
    failure.expect(ev0.size() == 4 and ev0.back().kind == K::End and ev0.back().outcome == "preempted",
                   "releasing an epoch-0 claim must end it");
    consumer.note_claim(graph, 0, 0);
    failure.expect(ev0.size() == 4, "no affordance (id 0) is no claim");
}
// A CONSUMER's release must free the claim it holds (live 2026-10-18: `stop` during a door crossing left
// aff_door_1_cross Executing with nobody driving it; the next `cross door_1` found nothing eligible and stalled).
// release_execution_claim used to look only at the PRODUCER's managed node, which a consumer (the controller,
// constructed with no managed name) does not have — so it released nothing, ever.
void consumer_release_frees_its_claim(TestFailure &failure)
{
    auto [graph, room_id] = create_graph_fixture();
    rc::AffordanceManager producer{"door_cross_affordance"};
    rc::AffordanceManager controller;

    failure.expect(producer.publish_target(graph, room_id, 1.f, 1.f, 0.f, 0.5f), "producer failed to publish");
    failure.expect(controller.select_target(graph).has_value(), "controller did not claim the offered affordance");
    expect_protocol_state(graph, "door_cross_affordance", true, true, failure);   // Executing
    failure.expect(controller.release_execution_claim(graph), "release must report that it freed the claim");
    expect_protocol_state(graph, "door_cross_affordance", false, true, failure);  // Offered again

    // ABANDONED first (clear_current: a click target, a mission or a stop took the base), released after: the
    // claim is still the consumer's to free, not left Executing for the producer to wait out.
    failure.expect(controller.select_target(graph).has_value(), "controller did not re-claim");
    expect_protocol_state(graph, "door_cross_affordance", true, true, failure);
    controller.clear_current();
    failure.expect(controller.release_execution_claim(graph), "release after clear_current must free the abandoned claim");
    expect_protocol_state(graph, "door_cross_affordance", false, true, failure);
    failure.expect(not controller.release_execution_claim(graph), "a second release has nothing left to free");
}

// ★ Task 3e (3) — rtD1h leg 5: the cross was handed back Unreachable, the passage switched to `approach` before the deferred
// report ran, and mark_reached stamped `unreachable` on the APPROACH (the claim current by then) while the cross stayed
// Executing with nobody driving it. A hand-back completes the node it NAMES, whatever the current claim has become.
void hand_back_completes_the_named_claim(TestFailure &failure)
{
    auto [graph, room_id] = create_graph_fixture();
    rc::AffordanceManager approach{"aff_d_approach"};
    rc::AffordanceManager cross{"aff_d_cross"};
    rc::AffordanceManager controller;
    failure.expect(approach.publish_target(graph, room_id, 1.f, 1.f, 0.f, 0.5f), "approach publish failed");
    failure.expect(cross.publish_target(graph, room_id, 2.f, 1.f, 0.f, 0.5f), "cross publish failed");

    controller.set_required_name("aff_d_cross");
    const auto c = controller.select_target(graph);
    failure.expect(c.has_value() and c->node_name == "aff_d_cross", "the required cross must be claimed");
    const std::uint64_t cross_id = c.has_value() ? c->node_id : 0;
    expect_protocol_state(graph, "aff_d_cross", true, true, failure);

    // (a) the claim is still current: the named completion is the ordinary one
    failure.expect(controller.complete_claim(graph, cross_id, rc::affordance::Outcome::Unreachable),
                   "completing the current claim by name must succeed");
    expect_protocol_state(graph, "aff_d_cross", false, false, failure);
    if (const auto n = graph->get_node("aff_d_cross"); n.has_value())
        failure.expect(rc::affordance::read_outcome(n.value()) == rc::affordance::Outcome::Unreachable,
                       "the cross must carry the Unreachable outcome");

    // (b) the current claim has MOVED on (the session dropped the cross, the passage required the approach and the
    //     selector claimed it) before the deferred report runs: the named node is completed, the approach untouched
    failure.expect(cross.publish_target(graph, room_id, 2.5f, 1.f, 0.f, 0.5f), "cross re-publish failed");
    const auto c2 = controller.select_target(graph);
    failure.expect(c2.has_value() and c2->node_name == "aff_d_cross", "the re-offered cross must be claimed");
    controller.clear_current();
    controller.set_required_name("aff_d_approach");
    const auto a = controller.select_target(graph);
    failure.expect(a.has_value() and a->node_name == "aff_d_approach", "the approach must be claimed");
    failure.expect(controller.complete_claim(graph, cross_id, rc::affordance::Outcome::Unreachable),
                   "completing a claim that is no longer current must still complete IT");
    expect_protocol_state(graph, "aff_d_cross", false, false, failure);
    expect_protocol_state(graph, "aff_d_approach", true, true, failure);   // still Executing, no outcome stamped
    if (const auto n = graph->get_node("aff_d_approach"); n.has_value())
        failure.expect(rc::affordance::read_outcome(n.value()) == rc::affordance::Outcome::None,
                       "the approach must not receive the cross's outcome");
    failure.expect(controller.current_name() == "aff_d_approach", "the current claim must stay the approach");

    // (c) a node that is not ours to complete (Offered, nobody claimed it) is left alone
    failure.expect(cross.publish_target(graph, room_id, 3.f, 1.f, 0.f, 0.5f), "cross re-publish failed");
    failure.expect(not controller.complete_claim(graph, cross_id, rc::affordance::Outcome::Unreachable),
                   "an Offered node is no claim of ours: nothing to complete");
    expect_protocol_state(graph, "aff_d_cross", false, true, failure);
}

// ★ Task 3e (4) — rtD1h leg 5: the selector never released a claim its required-name filter removed from the contest (the
// keep-current branch looks only among the eligible), so the cross stayed Executing for 7 min with no driver.
// Ownership invariant: an Executing node always has a driver — a claim the filter excludes is released.
void selector_releases_a_claim_its_filter_excludes(TestFailure &failure)
{
    auto [graph, room_id] = create_graph_fixture();
    rc::AffordanceManager approach{"aff_e_approach"};
    rc::AffordanceManager cross{"aff_e_cross"};
    rc::AffordanceManager controller;
    failure.expect(approach.publish_target(graph, room_id, 1.f, 1.f, 0.f, 0.5f), "approach publish failed");
    failure.expect(cross.publish_target(graph, room_id, 2.f, 1.f, 0.f, 0.5f), "cross publish failed");

    controller.set_required_name("aff_e_cross");
    failure.expect(controller.select_target(graph).has_value(), "the cross must be claimed");
    expect_protocol_state(graph, "aff_e_cross", true, true, failure);

    // a name nothing carries, EXTENDING the claim's (DoorPassage::kClearingSuffix): the claim is driven outside the contest
    // (past the room switch) — held, never released, nothing selected
    controller.set_required_name("aff_e_cross#through");
    failure.expect(not controller.select_target(graph).has_value(), "nothing is selectable while clearing");
    expect_protocol_state(graph, "aff_e_cross", true, true, failure);
    failure.expect(controller.current_name() == "aff_e_cross", "the held claim stays current while clearing");

    // the required name moves to ANOTHER affordance: the excluded claim is released (Offered again), the new one claimed
    controller.set_required_name("aff_e_approach");
    const auto a = controller.select_target(graph);
    failure.expect(a.has_value() and a->node_name == "aff_e_approach", "the approach must be claimed");
    expect_protocol_state(graph, "aff_e_cross", false, true, failure);
    expect_protocol_state(graph, "aff_e_approach", true, true, failure);

    // a required name that is NOT on offer at all still releases the excluded claim (nothing selected, nothing orphaned)
    controller.set_required_name("aff_e_open");
    failure.expect(not controller.select_target(graph).has_value(), "an absent required node selects nothing");
    expect_protocol_state(graph, "aff_e_approach", false, true, failure);

    // the room scope excludes the claim the same way
    controller.set_required_name("");
    rc::AffordanceManager other_room_producer{"aff_e_look"};
    failure.expect(other_room_producer.publish_target(graph, room_id, 1.f, 2.f, 0.f, 5.f), "look publish failed");
    const auto l = controller.select_target(graph);
    failure.expect(l.has_value() and l->node_name == "aff_e_look", "the look must be claimed in the open contest");
    controller.set_room_scope("some_other_room");
    (void)controller.select_target(graph);
    expect_protocol_state(graph, "aff_e_look", false, true, failure);
}

// ★ Task 3e fix round 1 (M-1): complete_claim completes only OUR claim — a node another consumer is executing is not ours, however
// it is named; and a completion by name is remembered as the last completed request (the just-completed rule sees it).
void complete_claim_checks_ownership(TestFailure &failure)
{
    auto [graph, room_id] = create_graph_fixture();
    rc::AffordanceManager x{"aff_f_x"};
    rc::AffordanceManager y{"aff_f_y"};
    rc::AffordanceManager controller, other_consumer;
    failure.expect(x.publish_target(graph, room_id, 1.f, 1.f, 0.f, 0.5f), "x publish failed");
    failure.expect(y.publish_target(graph, room_id, 2.f, 1.f, 0.f, 0.5f), "y publish failed");
    other_consumer.set_required_name("aff_f_x");
    const auto ox = other_consumer.select_target(graph);
    failure.expect(ox.has_value() and ox->node_name == "aff_f_x", "the other consumer must claim x");
    controller.set_required_name("aff_f_y");
    failure.expect(controller.select_target(graph).has_value(), "the controller must claim y");
    failure.expect(not controller.complete_claim(graph, ox.has_value() ? ox->node_id : 0, rc::affordance::Outcome::Unreachable),
                   "a node another consumer executes is not ours to complete");
    expect_protocol_state(graph, "aff_f_x", true, true, failure);
    // ours, abandoned, completed by name while y is current: remembered as the last completed request
    const auto yid = graph->get_node("aff_f_y").has_value() ? graph->get_node("aff_f_y")->id() : 0;
    controller.clear_current();
    controller.set_required_name("");
    failure.expect(controller.complete_claim(graph, yid, rc::affordance::Outcome::Satisfied), "our abandoned claim is ours to complete");
    expect_protocol_state(graph, "aff_f_y", false, false, failure);
    other_consumer.mark_reached(graph, rc::affordance::Outcome::Satisfied);   // x done: out of the way
    rc::AffordanceManager z{"aff_f_z"};
    failure.expect(z.publish_target(graph, room_id, 3.f, 1.f, 0.f, 0.1f), "z publish failed");   // a weaker alternative
    failure.expect(y.publish_target(graph, room_id, 2.f, 1.f, 0.f, 0.5f), "y re-publish failed");   // the same request, re-offered
    const auto next = controller.select_target(graph);
    failure.expect(next.has_value() and next->node_name == "aff_f_z",
                   "the request just completed by name must not be handed straight back (just-completed rule)");
}

// ★ Task 3e fix round 1 (M-2, M-3): the release covers EVERY filter — the pragmatic filter of the open contest and the zero-gain
// filter — and a current claim whose node is GONE is forgotten (no stale current id survives the selection).
void selector_release_every_filter_and_missing_node(TestFailure &failure)
{
    auto [graph, room_id] = create_graph_fixture();
    rc::AffordanceManager prag{"aff_g_cross"};
    rc::AffordanceManager epi{"aff_g_look"};
    rc::AffordanceManager controller;
    failure.expect(prag.publish_target(graph, room_id, 1.f, 1.f, 0.f, 0.5f), "pragmatic publish failed");
    if (auto n = graph->get_node("aff_g_cross"); n.has_value())
    { graph->add_or_modify_attrib_local<aff_kind_att>(n.value(), std::string("cross")); graph->update_node(n.value()); }
    controller.set_required_name("aff_g_cross");
    failure.expect(controller.select_target(graph).has_value(), "the required pragmatic node must be claimed");
    controller.set_required_name("");   // the passage ended without completing it: the open contest drops pragmatic nodes
    (void)controller.select_target(graph);
    expect_protocol_state(graph, "aff_g_cross", false, true, failure);
    failure.expect(controller.current_name().empty(), "the excluded pragmatic claim is no longer current");

    failure.expect(epi.publish_target(graph, room_id, 1.f, 2.f, 0.f, 0.7f), "look publish failed");
    const auto l = controller.select_target(graph);
    failure.expect(l.has_value() and l->node_name == "aff_g_look", "the look must be claimed");
    if (auto n = graph->get_node("aff_g_look"); n.has_value())   // its gain falls to 0 while executing: out of the open contest
    { graph->add_or_modify_attrib_local<epistemic_gain_att>(n.value(), 0.f); graph->update_node(n.value()); }
    (void)controller.select_target(graph);
    expect_protocol_state(graph, "aff_g_look", false, true, failure);

    // missing node: claimed, then deleted by its producer — the selection forgets it
    if (auto n = graph->get_node("aff_g_look"); n.has_value())
    { graph->add_or_modify_attrib_local<epistemic_gain_att>(n.value(), 0.9f); graph->update_node(n.value()); }
    failure.expect(controller.select_target(graph).has_value(), "the look must be claimed again");
    failure.expect(controller.current_name() == "aff_g_look", "the look is current");
    if (auto n = graph->get_node("aff_g_look"); n.has_value()) graph->delete_node(n->id());
    (void)controller.select_target(graph);
    failure.expect(controller.current_name().empty(), "a current claim whose node is gone must be forgotten");
}

// ★ A PARAMETERISED AFFORDANCE (2026-10-18): one `approach` node lists its sides as options (aff_option_*, the default
//   first). A consumer that requires an option drives to THAT option's pose and names it on its executing edge; an
//   option the producer does not list is not on offer; no option = the node's own target, the default.
void required_option_selects_its_pose_and_names_it_on_the_claim(TestFailure &failure)
{
    auto [graph, room_id] = create_graph_fixture();
    if (not rc::AffordanceManager::own_agent_node_id(graph).has_value())
    {
        DSR::Node agent = DSR::Node::create<agent_node_type>("option_test_agent");
        graph->add_or_modify_attrib_local<agent_id_att>(agent, static_cast<std::uint32_t>(graph->get_agent_id()));
        graph->add_or_modify_attrib_local<level_att>(agent, 0);
        failure.expect(graph->insert_node(agent).has_value(), "could not insert the test agent node");
    }
    rc::AffordanceManager producer{"aff_table_1_approach"};
    failure.expect(producer.publish_target(graph, room_id, 1.f, 1.f, 0.f, 0.3f), "producer failed to publish");
    auto n = graph->get_node("aff_table_1_approach");
    failure.expect(n.has_value(), "approach node missing");
    if (not n.has_value()) return;
    graph->add_or_modify_attrib_local<aff_kind_att>(*n, std::string("approach"));
    graph->add_or_modify_attrib_local<aff_option_names_att>(*n, std::string("xn,yp"));
    graph->add_or_modify_attrib_local<aff_option_x_m_att>(*n, std::vector<float>{1.f, 3.f});
    graph->add_or_modify_attrib_local<aff_option_y_m_att>(*n, std::vector<float>{1.f, 4.f});
    graph->add_or_modify_attrib_local<aff_option_yaw_rad_att>(*n, std::vector<float>{0.f, -1.5f});
    graph->update_node(*n);
    const auto id = n->id();
    const auto edge_option = [&]() -> std::optional<std::string>
    {
        for (const auto &e : graph->get_edges_to_id(id))
            if (e.type() == "executing") return graph->get_attrib_by_name<executing_option_att>(e);
        return std::nullopt;
    };

    {   // an option the producer does not list is not on offer: nothing is selected, nothing claimed
        rc::AffordanceManager controller;
        controller.set_required_name("aff_table_1_approach", "back");
        failure.expect(not controller.select_target(graph).has_value(), "an unlisted option must not be selected");
        expect_protocol_state(graph, "aff_table_1_approach", false, true, failure);
    }
    {   // the listed option: its pose, and its name on the claim
        rc::AffordanceManager controller;
        controller.set_required_name("aff_table_1_approach", "yp");
        const auto t = controller.select_target(graph);
        failure.expect(t.has_value(), "the required option was not selected");
        if (t.has_value())
            failure.expect(std::abs(t->room_pos.x() - 3.f) < 1e-4f and std::abs(t->room_pos.y() - 4.f) < 1e-4f
                           and std::abs(t->yaw_rad + 1.5f) < 1e-4f, "the target is not the option's pose");
        failure.expect(controller.publish_executing(graph, id, 1, 3.f, 4.f, -1.5f), "claim failed");
        failure.expect(edge_option() == std::optional<std::string>("yp"), "the claim does not name the option");
        failure.expect(controller.release_execution_claim(graph), "release failed");
    }
    {   // no option: the node's own target (the default), and the claim names none
        rc::AffordanceManager controller;
        controller.set_required_name("aff_table_1_approach");
        const auto t = controller.select_target(graph);
        failure.expect(t.has_value() and std::abs(t->room_pos.x() - 1.f) < 1e-4f, "without an option the default pose is the target");
        failure.expect(controller.publish_executing(graph, id, 1, 1.f, 1.f, 0.f), "default claim failed");
        const auto o = edge_option();
        failure.expect(not o.has_value() or o->empty(), "a claim without an option must not name one");
    }
}
} // namespace

// Task X: a proto room's boxed-in handoff used to publish gain 0 and the selector's `not gain > 0` filter dropped the
// only offer ("NONE ELIGIBLE"). The offer now carries the candidate's own gain: alone, it is selected.
void boxed_in_room_offer_is_selected_when_alone(TestFailure &failure)
{
    auto [graph, room_id] = create_graph_fixture();
    rc::AffordanceManager room_producer{"room_concept_affordance"};
    rc::AffordanceManager controller;
    failure.expect(room_producer.publish_target(graph, room_id, 3.f, 1.f, 0.f, 0.f), "publish gain 0 failed");
    failure.expect(not controller.select_target(graph).has_value(), "a gain-0 offer must not be selected");
    failure.expect(room_producer.publish_target(graph, room_id, 3.f, 1.f, 0.f, 1.4f), "publish gain>0 failed");
    const auto sel = controller.select_target(graph);
    failure.expect(sel.has_value() and sel->node_name == "room_concept_affordance",
                   "a boxed-in afford_room with a real gain must be selected when alone");
}

// names_ltsm6 (2026-11-15): the producer deleted aff_door_1_open between the controller's get_node and its update_node; cortex
// threw "is deleted" and the controller aborted. A write on a node deleted meanwhile is `false`, never an exception.
void write_on_a_deleted_affordance_is_false(TestFailure &failure)
{
    auto fixture = create_graph_fixture();
    auto &graph = fixture.graph;
    DSR::Node aff = DSR::Node::create<affordance_node_type>("aff_door_x_open");
    graph->add_or_modify_attrib_local<parent_att>(aff, fixture.room_id);
    graph->add_or_modify_attrib_local<level_att>(aff, 2);
    const auto id = graph->insert_node(aff);
    failure.expect(id.has_value(), "insert the affordance");
    auto held = graph->get_node(id.value());   // the consumer's copy, read before the delete lands
    failure.expect(held.has_value(), "read it");
    graph->add_or_modify_attrib_local<active_att>(*held, true);
    failure.expect(rc::affordance::update_if_live(*graph, *held), "a live node is written");
    graph->delete_node(id.value());             // the producer withdraws it
    bool raw_threw = false;   // the premise: cortex's own update_node THROWS here (what aborted the controller)
    try { (void)graph->update_node(*held); } catch (const std::runtime_error&) { raw_threw = true; }
    failure.expect(raw_threw, "premise: update_node on a deleted node throws");
    bool threw = false, wrote = true;
    try { wrote = rc::affordance::update_if_live(*graph, *held); } catch (...) { threw = true; }
    failure.expect(not threw, "a write on a deleted affordance must not throw");
    failure.expect(not wrote, "…and must report that nothing was written");
}


// ── Named cost terms (2026-12-08, place preferences; the battery design reuses the hook) ──
static const rc::AffordanceManager::Candidate *cand(const rc::AffordanceManager &m, const std::string &name)
{
    for (const auto &c : m.last_candidates()) if (c.node_name == name) return &c;
    return nullptr;
}
void cost_term_lowers_score(TestFailure &failure)
{
    auto [graph, room_id] = create_graph_fixture();
    rc::AffordanceManager a{"aff_a"}, b{"aff_b"}, controller;
    failure.expect(a.publish_target(graph, room_id, 1.f, 1.f, 0.f, 0.9f) and b.publish_target(graph, room_id, 2.f, 2.f, 0.f, 0.9f),
                   "publish failed");
    const auto a_id = graph->get_node("aff_a")->id(), b_id = graph->get_node("aff_b")->id();
    const std::string loser = a_id < b_id ? "aff_a" : "aff_b", winner = a_id < b_id ? "aff_b" : "aff_a";
    controller.set_cost_term("pref", [loser](DSR::DSRGraph &, const DSR::Node &n, const rc::AffordanceManager::Target &)
                             { return n.name() == loser ? 3.f : 0.f; });
    const auto sel = controller.select_target(graph);
    failure.expect(sel.has_value() and sel->node_name == winner, "a 3-nat term must lose the tie-break winner the contest");
    const auto *c = cand(controller, loser);
    failure.expect(c and c->terms.size() == 1 and c->terms[0].first == "pref" and c->terms[0].second == 3.f,
                   "the candidate must carry its named term");
    failure.expect(c and c->efe_score == 0.9f - 3.f, "the term is subtracted from the score");
}
void no_terms_unchanged(TestFailure &failure)
{
    // The objects session's controller (integ/dr1-c1) and the engine-v2.1 pins rely on this: with no term registered the
    // score is BIT-IDENTICAL to gain − λ·dist (first selection: no hysteresis).
    auto [graph, room_id] = create_graph_fixture();
    rc::AffordanceManager a{"aff_a"}, b{"aff_b"}, controller;
    failure.expect(a.publish_target(graph, room_id, 1.3f, -0.7f, 0.f, 0.37f) and b.publish_target(graph, room_id, 2.9f, 2.1f, 0.f, 1.13f),
                   "publish failed");
    const Eigen::Vector2f robot{0.21f, 0.43f};
    (void)controller.select_target(graph, robot);
    const auto *ca = cand(controller, "aff_a"), *cb = cand(controller, "aff_b");
    const float lambda = 0.2f;
    const float ea = 0.37f - lambda * (Eigen::Vector2f{1.3f, -0.7f} - robot).norm();
    const float eb = 1.13f - lambda * (Eigen::Vector2f{2.9f, 2.1f} - robot).norm();
    failure.expect(ca and cb and std::bit_cast<std::uint32_t>(ca->efe_score) == std::bit_cast<std::uint32_t>(ea)
                   and std::bit_cast<std::uint32_t>(cb->efe_score) == std::bit_cast<std::uint32_t>(eb),
                   "no terms: scores must be bit-identical to gain - lambda*dist");
    failure.expect(ca and ca->terms.empty(), "no terms: none listed");
}
void term_cleared(TestFailure &failure)
{
    auto [graph, room_id] = create_graph_fixture();
    rc::AffordanceManager a{"aff_a"}, b{"aff_b"}, controller;
    failure.expect(a.publish_target(graph, room_id, 1.f, 1.f, 0.f, 0.9f) and b.publish_target(graph, room_id, 2.f, 2.f, 0.f, 0.9f),
                   "publish failed");
    const auto a_id = graph->get_node("aff_a")->id(), b_id = graph->get_node("aff_b")->id();
    const std::string first = a_id < b_id ? "aff_a" : "aff_b";
    controller.set_cost_term("pref", [first](DSR::DSRGraph &, const DSR::Node &n, const rc::AffordanceManager::Target &)
                             { return n.name() == first ? 3.f : 0.f; });
    controller.clear_cost_term("pref");
    const auto sel = controller.select_target(graph);
    failure.expect(sel.has_value() and sel->node_name == first, "a cleared term no longer counts (tie-break winner again)");
}
void room_key_of_target(TestFailure &failure)
{
    auto [graph, room_id] = create_graph_fixture();
    auto room = graph->get_node(room_id);
    graph->add_or_modify_attrib_local<room_id_att>(*room, std::uint64_t{3});
    graph->update_node(*room);
    rc::AffordanceManager a{"aff_a"};
    failure.expect(a.publish_target(graph, room_id, 1.f, 1.f, 0.f, 0.9f), "publish failed");
    const auto n = graph->get_node("aff_a");
    failure.expect(n and rc::affordance::target_room_key(*graph, *n) == std::optional<std::uint64_t>(3),
                   "the target's room key is the room_id of its room");
    failure.expect(n and rc::affordance::target_doors(*graph, *n).empty(), "no door on the chain");
}

// A lasting contract (track a person) has no completion and no timeout, and must arrive that way at the executor.
void lasting_contract_round_trips(TestFailure &failure)
{
    auto [graph, room_id] = create_graph_fixture();
    rc::AffordanceManager a{"aff_a"};
    failure.expect(a.publish_target(graph, room_id, 1.f, 1.f, 0.f, 0.5f), "publish failed");
    auto n = graph->get_node("aff_a");
    if (not n) { failure.expect(false, "aff_a is missing"); return; }

    using rc::affordance::Contract;
    rc::affordance::write_contract(*graph, *n, Contract::orient().valid("human_here_p").lasting());
    graph->update_node(*n);
    // "person" has a type default WITH clauses and a 20 s timeout: neither may come back.
    const auto c = rc::affordance::read_contract(*graph->get_node("aff_a"), "person");
    failure.expect(c.lasting, "lasting must round-trip");
    failure.expect(c.timeout_ms == 0.f and c.goal.empty(), "a lasting contract has no timeout and no clause");
    failure.expect(c.valid_attr == "human_here_p" and c.policy == rc::affordance::Policy::Orient, "valid/policy must round-trip");

    rc::affordance::write_contract(*graph, *n, Contract::reach());
    graph->update_node(*n);
    failure.expect(not rc::affordance::read_contract(*graph->get_node("aff_a"), "person").lasting, "a plain contract is not lasting");
}

// Owner's rule 2026-12-27: watching and following a person is never the robot's own choice, however good the offer looks.
void a_person_is_never_tracked_by_default(TestFailure &failure)
{
    for (const std::string kind : {"track", "follow"})
    {
        auto [graph, room_id] = create_graph_fixture();
        const auto name = "aff_person_0_" + kind;
        rc::AffordanceManager producer{name};
        rc::AffordanceManager controller;
        failure.expect(producer.publish_target(graph, room_id, 1.f, 1.f, 0.f, 5.f), "publish " + name + " failed");
        auto n = graph->get_node(name);
        if (not n) { failure.expect(false, name + " is missing"); return; }
        graph->add_or_modify_attrib_local<aff_kind_att>(*n, kind);
        graph->update_node(*n);

        failure.expect(not controller.select_target(graph).has_value(), name + " alone on offer must not be selected");
        expect_protocol_state(graph, name, false, true, failure);
        controller.set_required_name(name);
        const auto sel = controller.select_target(graph);
        failure.expect(sel.has_value() and sel->node_name == name, name + " must be selected when an order names it");
        controller.set_required_name("");
        failure.expect(not controller.select_target(graph).has_value(), name + " must stop when the order ends");
    }
}

// Asked again after the person was lost: the producer re-offers the same (constant) target, and the rule against doing the
// same thing twice in a row must not refuse the only thing the order names.
void a_lost_person_can_be_tracked_again(TestFailure &failure)
{
    auto [graph, room_id] = create_graph_fixture();
    const std::string name = "aff_person_0_track";
    rc::AffordanceManager producer{name};
    rc::AffordanceManager controller;
    failure.expect(producer.publish_target(graph, room_id, 1.f, 1.f, 0.f, 0.f), "publish failed");
    controller.set_required_name(name);
    failure.expect(controller.select_target(graph).has_value(), "the order must be taken");
    expect_protocol_state(graph, name, true, true, failure);
    controller.mark_reached(graph, rc::affordance::Outcome::Lost);
    const auto n = graph->get_node(name);
    failure.expect(n and rc::affordance::read_outcome(*n) == rc::affordance::Outcome::Lost, "the outcome must say lost");
    failure.expect(producer.publish_target(graph, room_id, 1.f, 1.f, 0.f, 0.f), "re-offer failed");
    failure.expect(controller.select_target(graph).has_value(), "the second order must be taken too");

    // stopped while executing: released, and offered again as it was
    controller.set_required_name("");
    controller.clear_current();
    failure.expect(controller.release_execution_claim(graph), "a stopped order's claim must be released");
    expect_protocol_state(graph, name, false, true, failure);
}

// An order can end while the controller drops its target in the same call (time over, "cancel", a move order, a click):
// clear_current() has then moved the claim aside. Its claim is released BY NAME, and never anybody else's.
void an_ended_order_releases_its_claim_by_name(TestFailure &failure)
{
    auto [graph, room_id] = create_graph_fixture();
    const std::string track = "aff_person_0_track", other = "aff_table_1_approach";
    rc::AffordanceManager person{track}, table{other}, controller;
    failure.expect(person.publish_target(graph, room_id, 1.f, 1.f, 0.f, 0.f), "publish failed");
    failure.expect(table.publish_target(graph, room_id, 2.f, 1.f, 0.f, 0.5f), "publish failed");
    controller.set_required_name(track);
    failure.expect(controller.select_target(graph).has_value(), "the order must be taken");
    failure.expect(not controller.release_claim_named(graph, other), "a name we do not hold releases nothing");
    expect_protocol_state(graph, track, true, true, failure);

    controller.clear_current();                                  // the target was dropped, the claim is still on the node
    expect_protocol_state(graph, track, true, true, failure);
    failure.expect(controller.release_claim_named(graph, track), "the dropped claim must be released by its name");
    expect_protocol_state(graph, track, false, true, failure);
    failure.expect(not controller.release_claim_named(graph, track), "and only once");

    // the next order is already being executed when the old one is released: it keeps its claim
    failure.expect(controller.select_target(graph).has_value(), "taken again");
    controller.clear_current();
    controller.set_required_name(other);
    failure.expect(controller.select_target(graph).has_value(), "the next order must be taken");
    controller.release_claim_named(graph, track);
    expect_protocol_state(graph, track, false, true, failure);
    expect_protocol_state(graph, other, true, true, failure);
}

int main()
{
    TestFailure failure;

    try
    {
        test_multi_producer_claim_order(failure);
        write_on_a_deleted_affordance_is_false(failure);
        test_republish_same_node_after_completion(failure);
        test_invalid_state_is_not_claimed(failure);
        test_completion_event_is_consumed_once(failure);
        claim_observer_start_preempt_outcome(failure);
        consumer_release_frees_its_claim(failure);
        hand_back_completes_the_named_claim(failure);
        selector_releases_a_claim_its_filter_excludes(failure);
        complete_claim_checks_ownership(failure);
        selector_release_every_filter_and_missing_node(failure);
        required_option_selects_its_pose_and_names_it_on_the_claim(failure);
        boxed_in_room_offer_is_selected_when_alone(failure);
        cost_term_lowers_score(failure);
        no_terms_unchanged(failure);
        term_cleared(failure);
        room_key_of_target(failure);
        lasting_contract_round_trips(failure);
        a_person_is_never_tracked_by_default(failure);
        a_lost_person_can_be_tracked_again(failure);
        an_ended_order_releases_its_claim_by_name(failure);
    }
    catch (const std::exception &e)
    {
        std::cerr << "[FAIL] exception: " << e.what() << '\n';
        return EXIT_FAILURE;
    }

    if (failure.failed)
        return EXIT_FAILURE;

    std::cout << "affordance protocol tests passed" << std::endl;
    return EXIT_SUCCESS;
}