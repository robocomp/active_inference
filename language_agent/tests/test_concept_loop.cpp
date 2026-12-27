// ConceptLoop: the owner's yes (a NEW message), the label check, the happy sequence, failures, the confirm timeout.
#include "../src/concept_loop.h"

#include <cstdio>
#include <cstdlib>

using namespace rc::chat;
using K = ConceptLoop::Action::Kind;

#define CHECK(c) do { if (not (c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

static ResidualObs cand()
{
    ResidualObs o{};
    o.id = 7; o.name = "residual_7"; o.room_name = "room_1"; o.w = 2.0f; o.d = 0.9f; o.h = 0.8f;
    return o;
}

static const std::vector<std::string> kAccepted{"sofa", "armchair", "monitor"};
static const char* kCreateOk = R"({"status":"ok","stage":"gate","reason":"","staged_dir":"/tmp/staging/sofa","class":"sofa"})";
static const char* kInstallOk = R"({"status":"ok","agent":"sofa_concept","agent_id":41,"reason":""})";

// drives the loop to the confirming stage
static void to_confirming(ConceptLoop& l)
{
    CHECK(l.on_candidate(cand(), 0).kind == K::say);
    CHECK(l.on_owner_message("yes", true, 1000).kind == K::look);
    CHECK(l.on_look_done(true, "").kind == K::ask_vlm);
    CHECK(l.on_vlm(VlmAnswer{"sofa", "a grey sofa"}, kAccepted).kind == K::run_create);
    CHECK(l.on_create(kCreateOk).kind == K::run_install);
    CHECK(l.on_install(kInstallOk).kind == K::start_agent);
    CHECK(l.on_agent_started(true).kind == K::none);
    CHECK(l.stage() == ConceptLoop::Stage::confirming);
}

static void test_question_says_where_it_is()
{
    CHECK(where_of_turn(0) == "in front of me");
    CHECK(where_of_turn(-45) == "in front of me");
    CHECK(where_of_turn(90) == "to my left");
    CHECK(where_of_turn(-100) == "to my right");
    CHECK(where_of_turn(180) == "behind me");
    CHECK(where_of_turn(-150) == "behind me");
    ConceptLoop l;
    const auto a = l.on_candidate(cand(), 0, where_of_turn(10));
    CHECK(a.kind == K::say and a.text == "There is something unexplained in front of me. Shall I find out what it is?");
}

static void test_yes_must_be_new_message()
{
    ConceptLoop l;
    const auto a = l.on_candidate(cand(), 0);
    CHECK(a.kind == K::say and a.text.find("room_1") != std::string::npos);
    CHECK(l.on_owner_message("yes", false, 500).kind == K::none);      // the same old message
    CHECK(l.stage() == ConceptLoop::Stage::asked);
    CHECK(l.on_owner_message("yes", true, fleet::kConfirmWindowMs + 1).kind == K::none);   // too late: parked
    CHECK(l.stage() == ConceptLoop::Stage::idle);
    CHECK(l.on_candidate(cand(), 90000).kind != K::say);           // parked, not raised again
    ConceptLoop m;
    m.on_candidate(cand(), 0);
    CHECK(m.on_owner_message("no, leave it", true, 100).kind == K::none);
    CHECK(m.on_candidate(cand(), 200).kind == K::none);
    ConceptLoop n;
    n.on_candidate(cand(), 0);
    CHECK(n.on_owner_message("yes", true, 100).kind == K::look);
}

static void test_empty_vocabulary_stops_before_the_vlm()
{
    ConceptLoop l;
    CHECK(l.on_no_vocabulary().kind == K::none);   // not in the vlm stage: ignored
    l.on_candidate(cand(), 0); l.on_owner_message("yes", true, 10); l.on_look_done(true, "");
    const auto a = l.on_no_vocabulary();
    CHECK(a.kind == K::report and a.text.find("nothing to ask the VLM") != std::string::npos);
    CHECK(l.stage() == ConceptLoop::Stage::failed);
}

static void test_label_not_accepted_fails_with_message()
{
    ConceptLoop l;
    l.on_candidate(cand(), 0); l.on_owner_message("yes", true, 10); l.on_look_done(true, "");
    const auto a = l.on_vlm(VlmAnswer{"potted plant", "a plant"}, kAccepted);
    CHECK(a.kind == K::report and a.text.find("potted plant") != std::string::npos);
    CHECK(l.stage() == ConceptLoop::Stage::failed);
    ConceptLoop m;
    m.on_candidate(cand(), 0); m.on_owner_message("yes", true, 10); m.on_look_done(true, "");
    const auto b = m.on_vlm(std::unexpected(std::string("no reply")), kAccepted);
    CHECK(b.kind == K::report and b.text.find("no reply") != std::string::npos);
    ConceptLoop k;
    k.on_candidate(cand(), 0); k.on_owner_message("yes", true, 10);
    const auto c = k.on_look_done(false, "not in view");
    CHECK(c.kind == K::report and c.text.find("not in view") != std::string::npos);
}

static void test_happy_path_sequence()
{
    ConceptLoop l;
    CHECK(l.on_candidate(cand(), 0).kind == K::say);
    CHECK(l.on_owner_message("yes", true, 1000).kind == K::look);
    CHECK(l.on_look_done(true, "").kind == K::ask_vlm);
    const auto cr = l.on_vlm(VlmAnswer{"  Sofa ", "a grey sofa"}, kAccepted);
    CHECK(cr.kind == K::run_create and cr.text == "sofa");
    const auto in = l.on_create(kCreateOk);
    CHECK(in.kind == K::run_install and in.text == "/tmp/staging/sofa");
    const auto st = l.on_install(kInstallOk);
    CHECK(st.kind == K::start_agent and st.text == "sofa_concept");
    CHECK(l.on_agent_started(true).kind == K::none);
    CHECK(l.on_graph(false, false, 2000).kind == K::none);
    const auto rep = l.on_graph(true, true, 3000);
    CHECK(rep.kind == K::report and rep.text.find("done") != std::string::npos);
    CHECK(l.stage() == ConceptLoop::Stage::done);
}

static void test_create_failure_reports_stage_and_reason()
{
    ConceptLoop l;
    l.on_candidate(cand(), 0); l.on_owner_message("yes", true, 10); l.on_look_done(true, "");
    l.on_vlm(VlmAnswer{"sofa", "d"}, kAccepted);
    const auto a = l.on_create(R"({"status":"failed","stage":"synthetic-fit","reason":"ANEES 9.1 > bound","staged_dir":"","class":"sofa"})");
    CHECK(a.kind == K::report and a.text.find("synthetic-fit") != std::string::npos
          and a.text.find("ANEES 9.1 > bound") != std::string::npos);
    CHECK(l.stage() == ConceptLoop::Stage::failed);
    ConceptLoop m;
    m.on_candidate(cand(), 0); m.on_owner_message("yes", true, 10); m.on_look_done(true, "");
    m.on_vlm(VlmAnswer{"sofa", "d"}, kAccepted); m.on_create(kCreateOk);
    const auto b = m.on_install(R"({"status":"failed","agent":"","agent_id":0,"reason":"id clash"})");
    CHECK(b.kind == K::report and b.text.find("id clash") != std::string::npos);
    ConceptLoop k;
    k.on_candidate(cand(), 0); k.on_owner_message("yes", true, 10); k.on_look_done(true, "");
    k.on_vlm(VlmAnswer{"sofa", "d"}, kAccepted); k.on_create(kCreateOk); k.on_install(kInstallOk);
    CHECK(k.on_agent_started(false).kind == K::report);
}

static void test_confirm_timeout_reports_and_keeps_agent()
{
    ConceptLoop l(180000);
    to_confirming(l);
    CHECK(l.on_tick(1000).kind == K::none);
    CHECK(l.on_graph(true, false, 100000).kind == K::none);
    const auto a = l.on_graph(true, false, 1000 + 180001);
    CHECK(a.kind == K::report);
    CHECK(a.text.find("dissolved") != std::string::npos and a.text.find("sofa_concept") != std::string::npos);
    CHECK(a.kind != K::none);                               // and never a stop action: the enum has none
    CHECK(l.stage() == ConceptLoop::Stage::failed);
    ConceptLoop m(180000);
    to_confirming(m);
    m.on_tick(0);
    const auto b = m.on_tick(180001);
    CHECK(b.kind == K::report and b.text.find("object") != std::string::npos);
}

static void test_done_needs_both_object_and_dissolve()
{
    ConceptLoop l;
    to_confirming(l);
    CHECK(l.on_graph(true, false, 10).kind == K::none);
    CHECK(l.on_graph(false, true, 20).kind == K::none);
    CHECK(l.stage() == ConceptLoop::Stage::confirming);
    CHECK(l.on_graph(true, true, 30).kind == K::report);
}

static void test_terminal_outcomes_park_the_node()
{
    ConceptLoop l;
    l.on_candidate(cand(), 0); l.on_owner_message("yes", true, 10); l.on_look_done(true, "");
    l.on_vlm(VlmAnswer{"sofa", "d"}, kAccepted);
    l.on_create(R"({"status":"failed","stage":"gate","reason":"x","staged_dir":"","class":"sofa"})");
    CHECK(l.on_candidate(cand(), 20).kind == K::none);
    ConceptLoop m;
    to_confirming(m);
    m.on_graph(true, true, 5);
    CHECK(m.on_candidate(cand(), 6).kind == K::none);
    ConceptLoop k(100);
    to_confirming(k);
    k.on_tick(0); k.on_tick(101);
    CHECK(k.on_candidate(cand(), 200).kind == K::none);
}

static void test_timeout_names_last_reading_only()
{
    ConceptLoop l(1000);
    to_confirming(l);
    CHECK(l.on_graph(true, false, 0).kind == K::none);
    CHECK(l.on_tick(500).kind == K::none);
    const auto a = l.on_tick(1001);
    CHECK(a.kind == K::report and a.text.find("dissolved") != std::string::npos
          and a.text.find("object") == std::string::npos);
}

static void test_parsers()
{
    CHECK(parse_vlm_answer(R"({"label":" Sofa ","description":"grey"})").value().label == "sofa");
    CHECK(not parse_vlm_answer(R"({"label":"  ","description":"x"})").has_value());
    CHECK(not parse_vlm_answer("not json").has_value());
}

int main()
{
    test_question_says_where_it_is();
    test_yes_must_be_new_message(); test_label_not_accepted_fails_with_message(); test_empty_vocabulary_stops_before_the_vlm(); test_happy_path_sequence();
    test_create_failure_reports_stage_and_reason(); test_confirm_timeout_reports_and_keeps_agent();
    test_done_needs_both_object_and_dissolve(); test_terminal_outcomes_park_the_node();
    test_timeout_names_last_reading_only(); test_parsers();
    std::printf("test_concept_loop: all passed\n");
}
