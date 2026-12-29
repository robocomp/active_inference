// ConceptLoop: the two permissions (create, validate), the trial between them, and the undo.
#include "../src/concept_loop.h"

#include <cstdio>
#include <cstdlib>

using namespace rc::chat;
using K = ConceptLoop::Action::Kind;
using S = ConceptLoop::Stage;

#define CHECK(c) do { if (not (c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

static ResidualObs cand(std::uint64_t id = 7)
{
    ResidualObs o{};
    o.id = id; o.name = "residual_7"; o.room_name = "room_1"; o.w = 2.0f; o.d = 0.9f; o.h = 0.8f;
    return o;
}
static ConceptLoop make(std::int64_t timeout = 180000)
{
    ConceptLoop l(timeout);
    l.set_vocabulary({"sofa", "chair", "armchair", "bathtub", "sink", "tv stand"}, {"armchair", "bathtub", "sink", "tv stand"});
    return l;
}
static VlmAnswer vlm(const char* label) { return {label, "d"}; }
static const char* kCreateOk = R"({"status":"ok","stage":"gate","reason":"","staged_dir":"/tmp/staging/bathtub","class":"bathtub","shape":"parts"})";
static const char* kCreateBox = R"({"status":"ok","stage":"gate","reason":"","staged_dir":"/tmp/staging/bathtub","class":"bathtub","shape":"box","error_ratio":"1.36"})";
static const char* kInstallOk = R"({"status":"ok","agent":"bathtub_concept","agent_id":41,"reason":""})";
static const char* kAccepted = R"({"status":"ok","state":"permanent","reason":"","missing":""})";
static const char* kRejected = R"({"status":"ok","state":"rejected","reason":"","missing":""})";

static void to_asked(ConceptLoop& l)
{
    CHECK(l.on_candidate(cand(), 0, "in front of me").kind == K::look);
    CHECK(l.on_look_done(true, "").kind == K::ask_vlm);
    CHECK(l.on_names(vlm("bathtub"), "bathtub", 0).kind == K::say);
    CHECK(l.stage() == S::asked);
}
static void to_trial(ConceptLoop& l, const char* created = kCreateOk)
{
    to_asked(l);
    CHECK(l.on_owner_message("yes", true, 1000).kind == K::run_create);
    CHECK(l.on_create(created).kind == K::run_install);
    const auto st = l.on_install(kInstallOk);
    CHECK(st.kind == K::start_agent and st.text == "bathtub_concept");
    CHECK(l.on_agent_started(true).kind == K::none);
    CHECK(l.stage() == S::trial);
}
static TrialFacts good()
{
    TrialFacts f;
    f.covers = f.dissolved = f.agent_alive = true;
    f.views = 2; f.size = {1.70f, 0.75f, 0.58f}; f.size_sd = 0.12f; f.times_started = 1;
    return f;
}

static void first_question()
{
    CHECK(where_of_turn(-45) == "in front of me" and where_of_turn(90) == "to my left" and where_of_turn(-100) == "to my right"
          and where_of_turn(-150) == "behind me");
    const auto ask = [](const std::expected<VlmAnswer, std::string>& v, std::optional<std::string> r, std::string_view where = "in front of me")
    {
        auto l = make();
        l.on_candidate(cand(), 0, where); l.on_look_done(true, "");
        return l.on_names(v, r, 0);
    };
    CHECK(ask(vlm("bathtub"), "bathtub").text == "There is something unexplained in front of me. I think it is a bathtub. Shall I create a concept for it?");
    CHECK(ask(vlm("armchair"), "armchair").text == "There is something unexplained in front of me. I think it is an armchair. Shall I create a concept for it?");
    CHECK(ask(vlm("sink"), "bathtub").text == "There is something unexplained in front of me. The detector calls it a bathtub, but to me it looks like a sink. Shall I create a concept for a bathtub?");
    CHECK(ask(std::unexpected(std::string("timeout")), "bathtub").text == "There is something unexplained in front of me. The detector calls it a bathtub. Shall I create a concept for it?");
    CHECK(ask(vlm("bathtub"), "bathtub", "").text.starts_with("There is something unexplained in room_1."));
}
static void no_question_without_a_name()
{
    auto l = make();
    l.on_candidate(cand(), 0, ""); l.on_look_done(true, "");
    CHECK(l.on_names(vlm("bathtub"), std::nullopt, 0).kind == K::none);         // no mask with a usable label
    CHECK(l.stage() == S::idle and l.on_candidate(cand(), 1, "").kind == K::none);   // parked
    CHECK(l.on_candidate(cand(8), 1, "").kind == K::look);                      // another cluster is not
    l.on_look_done(true, "");
    CHECK(l.on_names(vlm("none"), "bathtub", 0).kind == K::none);
    CHECK(l.on_candidate(cand(8), 2, "").kind == K::none);
    auto m = make();
    m.on_candidate(cand(), 0, "");
    CHECK(m.on_names(std::unexpected(std::string("not asked")), std::nullopt, 0).kind == K::none and m.stage() == S::idle);   // the VLM call is saved
    auto k = make();
    k.on_candidate(cand(), 0, "");
    CHECK(k.on_look_done(false, "no picture").kind == K::none and k.stage() == S::idle);   // nobody was asked, nobody is told
    CHECK(k.on_candidate(cand(), 1, "").kind == K::look);                                  // and it is looked at again
}
static void answers_to_the_first_question()
{
    { auto l = make(); to_asked(l); const auto a = l.on_owner_message("yes", true, 9); CHECK(a.kind == K::run_create and a.text == "bathtub"); }
    { auto l = make(); to_asked(l); CHECK(l.on_owner_message("yes", false, 9).kind == K::none and l.stage() == S::asked); }
    { auto l = make(); to_asked(l); CHECK(l.on_owner_message("yes", true, fleet::kConfirmWindowMs + 1).kind == K::none and l.stage() == S::idle); }
    { auto l = make(); to_asked(l); CHECK(l.on_owner_message("no", true, 9).kind == K::none and l.on_candidate(cand(), 10, "").kind == K::none); }
    { auto l = make(); to_asked(l); const auto a = l.on_owner_message("no, it is an armchair", true, 9); CHECK(a.kind == K::run_create and a.text == "armchair"); }
    { auto l = make(); to_asked(l); const auto a = l.on_owner_message("No, it's a TV stand.", true, 9); CHECK(a.kind == K::run_create and a.text == "tv stand"); }
    { auto l = make(); to_asked(l); const auto a = l.on_owner_message("no, it is a piano", true, 9);
      CHECK(a.kind == K::say and a.text == "My detector does not know the word piano, so I cannot learn it." and l.stage() == S::idle
            and l.on_candidate(cand(), 10, "").kind == K::none); }
    { auto l = make(); to_asked(l); const auto a = l.on_owner_message("no, it is a sofa", true, 9);
      CHECK(a.kind == K::say and a.text == "I already have a concept for a sofa, or cannot make one, so I leave this alone." and l.stage() == S::idle); }
}
static void failures_before_the_trial()
{
    auto l = make(); to_asked(l); l.on_owner_message("yes", true, 10);
    const auto a = l.on_create(R"({"status":"failed","stage":"synthetic-fit","reason":"ANEES 9.1 > bound","staged_dir":"","class":"bathtub"})");
    CHECK(a.kind == K::report and a.text.contains("synthetic-fit") and a.text.contains("ANEES 9.1 > bound"));
    CHECK(l.stage() == S::failed and l.on_candidate(cand(), 20, "").kind == K::none);
    auto m = make(); to_asked(m); m.on_owner_message("yes", true, 10); m.on_create(kCreateOk);
    CHECK(m.on_install(R"({"status":"failed","agent":"","agent_id":0,"reason":"id clash"})").text.contains("id clash"));
    // installed but it does not start: undone at once, and said
    auto k = make(); to_asked(k); k.on_owner_message("yes", true, 10); k.on_create(kCreateOk); k.on_install(kInstallOk);
    CHECK(k.on_agent_started(false).kind == K::run_reject);
    const auto r = k.on_concluded(kRejected);
    CHECK(r.kind == K::report and r.text.contains("did not start") and k.stage() == S::failed);
}
static void second_question()
{
    auto l = make(); to_trial(l);
    TrialFacts f = good();
    for (auto spoil : {+[](TrialFacts& x) { x.covers = false; }, +[](TrialFacts& x) { x.dissolved = false; },
                       +[](TrialFacts& x) { x.views = 1; }, +[](TrialFacts& x) { x.agent_alive = false; }})
    { TrialFacts x = f; spoil(x); CHECK(l.on_trial(x, 2000).kind == K::none); }
    const auto q = l.on_trial(f, 3000);
    CHECK(q.kind == K::say and q.text == "This is what I learned: a bathtub, 1.70 x 0.75 m and 0.58 m high. Between the places I saw it from, its longer side varied by about 12 cm; that is not how far it is from the truth. Is it right?");
    CHECK(l.stage() == S::validating and l.on_trial(f, 3001).kind == K::none);   // once
    auto m = make(); to_trial(m, kCreateBox);
    f.times_started = 3; f.size = {0.75f, 1.70f, 0.58f};
    CHECK(m.on_trial(f, 3000).text == "This is what I learned: a bathtub, 1.70 x 0.75 m and 0.58 m high. I model it as one solid box. "
                                      "Between the places I saw it from, its longer side varied by about 12 cm; that is not how far it is from the truth, and I have started it 3 times. "
                                      "In my synthetic test, its worst size was wrong by 1.36 times the error I claimed. Is it right?");
    // the reviewer's doubt about the typical size does not block the card (owner 12-28); the developer hears it here
    auto n = make(); to_trial(n, R"({"status":"ok","staged_dir":"/s","shape":"parts","size_note":"0.47 m is \"too\" high."})");
    CHECK(n.on_trial(good(), 3000).text == "This is what I learned: a bathtub, 1.70 x 0.75 m and 0.58 m high. Between the places I saw it from, its longer side varied by about 12 cm; that is not how far it is from the truth. "
                                           "The reviewer of my card doubts the typical size I started from: 0.47 m is \"too\" high. Is it right?");
}
static void answers_to_the_second_question()
{
    auto l = make(); to_trial(l); l.on_trial(good(), 2000);
    CHECK(l.on_owner_message("yes", false, 1).kind == K::none);
    for (const char* s : {"where are you?", "no idea", "go to the kitchen", "not yet"})
        CHECK(l.on_owner_message(s, true, 10'000'000).kind == K::none and l.stage() == S::validating);   // it stays open, however long
    for (const char* s : {"no", "do not keep the bathtub", "shall I keep the bathtub?", "keep the sink"})   // a bare no may answer another question by now
        CHECK(l.on_owner_message(s, true, 15'000'000).kind == K::none and l.stage() == S::validating);
    // live 12-28 and 12-29: "now it is right", and a bare "yes", said after another message, were not taken and nothing answered them
    for (const char* s : {"it is right", "Now it is right", "it's right now.", "that is correct", "yes", "Yes."})
    {
        auto d = make(); to_trial(d); d.on_trial(good(), 2000);
        CHECK(d.on_owner_message(s, true, 9).kind == K::run_accept);                                    // the very next message: a plain yes
        auto e = make(); to_trial(e); e.on_trial(good(), 2000); e.on_owner_message("go to the bathtub", true, 9);
        const auto again = e.on_owner_message(s, true, 10);                                             // later: it may be about something else
        CHECK(again.kind == K::say and again.text == "Do you mean the bathtub? Shall I keep its concept?" and e.stage() == S::validating);
        CHECK(e.on_owner_message("yes", true, 11).kind == K::run_accept);
    }
    for (const char* s : {"is it right?", "it is not right yet", "turn right", "it is to the right"})
    { auto d = make(); to_trial(d); d.on_trial(good(), 2000); CHECK(d.on_owner_message(s, true, 9).kind == K::none and d.stage() == S::validating); }
    CHECK(l.on_owner_message("Keep the bathtub.", true, 20'000'000).kind == K::run_accept and l.stage() == S::concluding);
    { auto d = make(); to_trial(d); d.on_trial(good(), 2000); CHECK(d.on_owner_message("Yes.", true, 9'000'000).kind == K::run_accept); }
    { auto d = make(); to_trial(d); d.on_trial(good(), 2000); d.on_owner_message("hello", true, 9); CHECK(d.on_owner_message("remove the bathtub", true, 10).kind == K::stop_agent); }
    const auto r = l.on_concluded(kAccepted);
    CHECK(r.kind == K::report and r.text == "The bathtub concept is permanent now. Its files are not committed: that is yours to do." and l.stage() == S::done);

    auto m = make(); to_trial(m); m.on_trial(good(), 2000);
    const auto stop = m.on_owner_message("no", true, 10);
    CHECK(stop.kind == K::stop_agent and stop.text == "bathtub_concept");
    CHECK(m.on_agent_stopped(true).kind == K::run_reject);
    const auto x = m.on_concluded(kRejected);
    CHECK(x.kind == K::report and x.text == "I have removed the bathtub concept. I will not propose it again until you ask me to create a concept for a bathtub.");
    CHECK(m.stage() == S::done and m.rejected("bathtub") and m.on_candidate(cand(), 11, "").kind == K::none);
    auto n = make(); to_trial(n); n.on_trial(good(), 2000);
    CHECK(n.on_owner_message("no, it is an armchair", true, 10).kind == K::stop_agent);
}
static void no_question_while_the_robot_moves()
{
    auto l = make(1000); to_trial(l);
    TrialFacts f = good(); f.moving = true;
    CHECK(l.on_trial(f, 0).kind == K::none and l.on_trial(f, 1000).kind == K::none and l.stage() == S::trial);
    f.moving = false;
    CHECK(l.on_trial(f, 1001).kind == K::say and l.stage() == S::validating);
    // a robot that never stops does not hold the question for ever
    auto m = make(1000); to_trial(m); f.moving = true; m.on_trial(f, 0);
    const auto q = m.on_trial(f, 1001);
    CHECK(q.text.starts_with("This is what I learned") and m.stage() == S::validating);
}
static void yes_while_the_agent_is_down()
{
    auto l = make(); to_trial(l); l.on_trial(good(), 2000);
    TrialFacts f = good(); f.agent_alive = false;
    l.on_trial(f, 2100);
    const auto a = l.on_owner_message("yes", true, 10);
    CHECK(a.kind == K::say and a.text.contains("bathtub_concept is not running") and l.stage() == S::trial);
    CHECK(l.on_trial(good(), 2200).kind == K::say);   // back again: asked again
}
static void conclusion_failures()
{
    auto l = make(); to_trial(l); l.on_trial(good(), 2000); l.on_owner_message("yes", true, 10);
    const auto a = l.on_concluded(R"({"status":"failed","state":"trial","reason":"config not writable","missing":""})");
    CHECK(a.kind == K::say and a.text.contains("config not writable") and l.stage() == S::validating);   // a yes or a no still works
    CHECK(l.on_owner_message("yes", true, 11).kind == K::run_accept);
    auto m = make(); to_trial(m); m.on_trial(good(), 2000); m.on_owner_message("no", true, 10);
    const auto s = m.on_agent_stopped(false);
    CHECK(s.kind == K::say and s.text.contains("could not stop") and m.stage() == S::validating);        // files are never moved under a live agent
}
static void trial_with_nothing_to_show()
{
    auto l = make(1000); to_trial(l);
    TrialFacts f = good(); f.dissolved = false; f.views = 1;
    CHECK(l.on_trial(f, 5000).kind == K::none and l.on_trial(f, 6000).kind == K::none);
    const auto q = l.on_trial(f, 6001);
    CHECK(q.kind == K::say and q.text == "bathtub_concept is on trial, but part of the thing is still unexplained and I have seen it from one place only. Shall I stop the trial?");
    CHECK(l.stage() == S::ask_stop and l.on_trial(good(), 6002).kind == K::none);      // one question at a time
    CHECK(l.on_owner_message("no", true, 6003).kind == K::none and l.stage() == S::trial);
    CHECK(l.on_trial(f, 99999).kind == K::none);                                       // not asked again
    CHECK(l.on_trial(good(), 100000).kind == K::say and l.stage() == S::validating);
    // live 12-28: the object was started 94 times in three minutes and the question only said "from one place only"
    auto w = make(1000); to_trial(w);
    TrialFacts lost = good(); lost.views = 1; lost.times_started = 94; w.on_trial(lost, 0);
    CHECK(w.on_trial(lost, 1001).text == "bathtub_concept is on trial, but I keep losing it: I have started it 94 times and I have seen it from one place only. Shall I stop the trial?");
    auto g = make(1000); to_trial(g); lost.covers = false; g.on_trial(lost, 0);
    CHECK(g.on_trial(lost, 1001).text == "bathtub_concept is on trial, but I keep losing it: I have started it 94 times. Shall I stop the trial?");
    auto m = make(1000); to_trial(m);
    TrialFacts none;
    m.on_trial(none, 0);
    CHECK(m.on_trial(none, 1001).text == "bathtub_concept is on trial, but it is not running. Shall I stop the trial?");
    CHECK(m.on_owner_message("yes", true, 1002).kind == K::stop_agent);
    auto k = make(1000); to_trial(k);
    none.agent_alive = true;
    k.on_trial(none, 0);
    CHECK(k.on_trial(none, 1001).text.contains("no bathtub covers the place"));
}
static void restart_during_a_trial()
{
    auto l = make();
    const TrialRecord r{.state = "trial", .cls = "bathtub", .label = "bathtub", .agent = "bathtub_concept", .run_dir = "/r", .shape = "box", .error_ratio = "1.36", .size_note = "too high"};
    const auto a = l.resume_trial(r);
    CHECK(a.kind == K::start_agent and a.text == "bathtub_concept" and l.busy());
    CHECK(l.on_candidate(cand(), 0, "").kind == K::none);
    CHECK(l.on_agent_started(true).kind == K::none and l.stage() == S::trial);
    const std::string again = l.on_trial(good(), 10).text;
    CHECK(again.contains("one solid box") and again.contains("1.36 times") and again.contains("started from: too high. Is it right?"));
    auto m = make(); m.resume_trial(r);
    const auto s = m.on_agent_started(false);                                          // a trial is not undone by a failed restart
    CHECK(s.kind == K::say and s.text.contains("did not start") and m.stage() == S::trial);
    CHECK(make().resume_trial({.state = "permanent", .cls = "a", .label = "a", .agent = "a_concept", .run_dir = "/r", .shape = "", .error_ratio = "", .size_note = ""}).kind == K::none);
}
static void asked_for_again()
{
    auto l = make(); to_asked(l); l.on_owner_message("no", true, 9);
    const auto a = l.on_request("bathtub");
    CHECK(a.kind == K::say and a.text == "All right. When I see something unexplained that could be a bathtub, I will ask you.");
    CHECK(not l.rejected("bathtub") and l.on_candidate(cand(), 10, "").kind == K::look);
    auto m = make(); m.set_rejected({"sink"});
    CHECK(m.rejected("sink")); m.on_request("sink"); CHECK(not m.rejected("sink"));
    m.set_rejected({"sink"}); CHECK(not m.rejected("sink"));                           // the old record on disk does not bring it back
    // the thing is in view: asked at once, without anything unexplained there
    auto v = make(); v.set_rejected({"mirror"});
    const auto s = v.on_request_seen("mirror", "in front of me", 0);
    CHECK(s.kind == K::say and s.text == "I see a mirror in front of me. Shall I create a concept for it?" and v.stage() == S::asked and not v.naming());
    CHECK(v.on_request_seen("sink", "", 1).text.contains("still busy with the concept of a mirror"));
    const auto y = v.on_owner_message("yes", true, 9);
    CHECK(y.kind == K::run_create and y.text == "mirror" and not v.rejected("mirror"));
    auto w = make(); w.on_request_seen("mirror", "", 0);
    CHECK(w.on_owner_message("no", true, 9).kind != K::run_create and not w.busy());
}
// "sofa_1 is an armchair": the developer names an object the robot holds as something else.
static ConceptLoop::Named seat() { return {.object = "sofa_1", .held_as = "sofa", .give = "GIVE", .back = "BACK"}; }
static void naming_a_held_object()
{
    // a concept that exists and runs: only the claim, after the yes
    auto l = make();
    auto n = seat(); n.has_concept = n.running = true;
    const auto q = l.on_named(n, "armchair", 0);
    CHECK(q.kind == K::say and q.text == "sofa_1 is an armchair, not a sofa \xE2\x80\x94 you are telling me?" and l.stage() == S::asked and l.naming());
    const auto y = l.on_owner_message("yes", true, 9);
    CHECK(y.kind == K::send_claim and y.text == "GIVE" and l.stage() == S::idle and l.on_claim_sent().kind == K::none);
    // anything but a yes: nothing is sent, nothing is made
    auto m = make(); m.on_named(n, "armchair", 0);
    CHECK(m.on_owner_message("no, it is a sink", true, 9).kind == K::none and m.stage() == S::idle and not m.naming());
    auto late = make(); late.on_named(n, "armchair", 0);
    CHECK(late.on_owner_message("yes", true, fleet::kConfirmWindowMs + 1).kind == K::none and late.stage() == S::idle);
    // it exists but does not run: the object would be left without an agent that can hold it
    n.running = false;
    const auto off = make().on_named(n, "armchair", 0);
    CHECK(off.kind == K::say and off.text == "The agent of the armchair is not running, so sofa_1 would be nobody's. Start it and tell me again.");
    // words retina does not know, and a class no concept can be made for
    CHECK(make().on_named(seat(), "piano", 0).text == "My detector does not know the word piano, so I cannot learn it.");
    CHECK(make().on_named(seat(), "chair", 0).text == "I cannot make a concept for a chair.");
    // confirming what it is held as needs no concept to be made
    auto c = make(); n.running = true;
    CHECK(c.on_named(n, "sofa", 0).text == "sofa_1 is a sofa, as I took it \xE2\x80\x94 you are telling me?");
    CHECK(c.on_owner_message("yes", true, 9).text == "GIVE");
    // busy with another concept
    auto b = make(); to_trial(b);
    CHECK(b.on_named(n, "armchair", 0).text == "I am still busy with the concept of a bathtub. Tell me again when that is over." and b.stage() == S::trial and not b.naming());
}
static void naming_makes_the_concept_first()
{
    const auto to_named_trial = [](ConceptLoop& l)
    {
        l.set_rejected({"armchair"});                                                  // naming it lifts an earlier no
        const auto q = l.on_named(seat(), "armchair", 0);
        CHECK(q.text == "sofa_1 is an armchair, not a sofa \xE2\x80\x94 you are telling me? I have no concept for an armchair. Shall I create one?");
        const auto y = l.on_owner_message("yes", true, 9);
        CHECK(y.kind == K::run_create and y.text == "armchair" and not l.rejected("armchair"));
        CHECK(l.on_create(kCreateOk).kind == K::run_install and l.on_install(kInstallOk).kind == K::start_agent);
        const auto c = l.on_agent_started(true);                                       // the claim only when somebody can hold it
        CHECK(c.kind == K::send_claim and c.text == "GIVE" and l.stage() == S::trial and l.on_claim_sent().kind == K::none and l.naming());
        CHECK(l.on_trial(good(), 10).kind == K::say and l.stage() == S::validating);
    };
    auto yes = make(); to_named_trial(yes);
    CHECK(yes.on_owner_message("yes", true, 20).kind == K::run_accept);
    CHECK(yes.on_concluded(kAccepted).kind == K::report and not yes.naming());

    auto no = make(); to_named_trial(no);                                              // the object goes back before its agent goes
    const auto b = no.on_owner_message("no", true, 20);
    CHECK(b.kind == K::send_claim and b.text == "BACK" and no.stage() == S::concluding);
    CHECK(no.on_claim_sent().kind == K::stop_agent and no.on_claim_sent().kind == K::none);
    CHECK(no.on_agent_stopped(true).kind == K::run_reject and no.on_concluded(kRejected).kind == K::report);

    auto stuck = make(); to_named_trial(stuck); stuck.on_owner_message("no", true, 20); stuck.on_claim_sent();
    CHECK(stuck.on_agent_stopped(false).kind == K::say and stuck.stage() == S::validating);
    const auto again = stuck.on_owner_message("yes", true, 30);                        // it was given back: give it again, then keep the concept
    CHECK(again.kind == K::send_claim and again.text == "GIVE" and stuck.on_claim_sent().kind == K::run_accept);

    auto f = make(); f.on_named(seat(), "armchair", 0); f.on_owner_message("yes", true, 9);   // no concept, no claim
    CHECK(f.on_create(R"({"status":"failed","stage":"draft","reason":"x"})").kind == K::report and not f.naming());
    auto d = make(); d.on_named(seat(), "armchair", 0); d.on_owner_message("yes", true, 9); d.on_create(kCreateOk); d.on_install(kInstallOk);
    CHECK(d.on_agent_started(false).kind == K::run_reject);                                   // it never started: nothing was given

    auto r = make();                                                                          // the robot restarted during the trial
    r.resume_trial({.state = "trial", .cls = "armchair", .label = "armchair", .agent = "armchair_concept", .run_dir = "/r", .shape = "", .error_ratio = "", .size_note = "",
                    .give = "GIVE", .back = "BACK"});
    CHECK(r.naming() and r.on_agent_started(true).kind == K::none and r.on_trial(good(), 10).kind == K::say);
    CHECK(r.on_owner_message("no", true, 20).text == "BACK");
}
static void parsers()
{
    CHECK(parse_vlm_answer(R"({"label":" Sofa ","description":"grey"})").value().label == "sofa");
    CHECK(not parse_vlm_answer(R"({"label":"  ","description":"x"})").has_value());
    CHECK(not parse_vlm_answer("not json").has_value());
}

int main()
{
    first_question(); no_question_without_a_name(); answers_to_the_first_question(); failures_before_the_trial(); second_question();
    answers_to_the_second_question(); no_question_while_the_robot_moves(); yes_while_the_agent_is_down(); conclusion_failures(); trial_with_nothing_to_show();
    restart_during_a_trial(); asked_for_again(); naming_a_held_object(); naming_makes_the_concept_first(); parsers();
    std::printf("test_concept_loop: all passed\n");
}
