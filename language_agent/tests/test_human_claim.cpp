// human_claim.h: the claim card's words, which card takes a yes, the answer wait. Build+run: tests/run_tests.sh
#include "../src/human_claim.h"
#include <cassert>
#include <print>

using namespace rc::chat;

int main()
{
    int checks = 0;
    ObjectFact c34{.name = "chair_34", .subtype = "chair", .room = "room_1", .in_current_room = true, .color_name = "magenta", .color_prob = 0.74f};
    c34.dist_m = 2.0; c34.bearing_deg = 4;
    ObjectFact c35{.name = "chair_35", .subtype = "chair", .room = "room_1", .in_current_room = true};
    c35.dist_m = 3.0; c35.bearing_deg = -80;
    assert(object_words(c34) == "chair_34, the magenta one ahead"); ++checks;
    assert(object_words(c35) == "chair_35, to the right"); ++checks;
    RememberedObject r{.name = "chair_36", .subtype = "chair", .room = "room_2", .color_name = "yellow"};
    assert(remembered_words(r) == "chair_36, the yellow one I remember in room_2"); ++checks;

    const auto own = claim_readback(HumanClaim{.kind = "owns", .uid = 34, .words = "that's my chair"}, object_words(c34));
    assert(own.contains("chair_34") and own.contains("magenta") and own.contains("yours?")); ++checks;
    const auto dis = claim_readback(HumanClaim{.kind = "disowns", .uid = 34}, object_words(c34));
    assert(dis.contains("NOT yours?")); ++checks;
    assert(claim_readback(HumanClaim{.kind = "name", .value = "Pablo"}, "") == "Your name is Pablo?"); ++checks;
    assert(which_question({"chair_34, the magenta one ahead", "chair_35, to the right"})
           == "Which one do you mean: chair_34, the magenta one ahead, or chair_35, to the right?"); ++checks;
    assert(which_question({"a", "b", "c"}) == "Which one do you mean: a, b, or c?"); ++checks;

    assert(newer_card_takes_the_yes(3, 5) == YesGoesTo::claim); ++checks;
    assert(newer_card_takes_the_yes(6, 5) == YesGoesTo::mission); ++checks;
    assert(not claim_answer_overdue(1000, 1000 + 4999)); ++checks;
    assert(claim_answer_overdue(1000, 1000 + 5001)); ++checks;
    assert(claim_recorded_words(HumanClaim{.kind = "name", .value = "Pablo"}, "") == "I will remember that your name is Pablo."); ++checks;
    assert(claim_recorded_words(HumanClaim{.kind = "owns", .uid = 34}, "chair_34") == "I will remember that chair_34 is yours."); ++checks;
    assert(claim_recorded_words(HumanClaim{.kind = "disowns", .uid = 34}, "chair_34") == "I will remember that chair_34 is not yours."); ++checks;
    {   // I2 + M7: which object a claim is about
        auto lv = [](std::string n, std::uint64_t uid, double b, std::string col = {}) {
            ObjectFact o{.name = std::move(n), .subtype = "chair", .room = "room_1", .in_current_room = true, .color_name = std::move(col)};
            o.dist_m = 2.0; o.bearing_deg = b; o.uid = uid; return o; };
        const std::vector<std::string> none;
        HumanFacts nobody{.role = "developer"};
        const std::vector<ObjectFact> one{lv("chair_1", 1, 3)};
        auto c = claim_candidates("owns", "my chair", nobody, one, {}, none, std::nullopt, 55);   // first-ever claim
        assert(c.size() == 1 and c[0].uid == 1); ++checks;
        HumanFacts owns1{.role = "developer", .owned_uids = {1}};
        const std::vector<ObjectFact> both{lv("chair_1", 1, 3), lv("chair_2", 2, 10)};
        c = claim_candidates("owns", "my chair", owns1, both, {}, none, std::nullopt, 55);       // a SECOND chair
        assert(c.size() == 1 and c[0].uid == 2); ++checks;
        c = claim_candidates("disowns", "my chair", owns1, both, {}, none, std::nullopt, 55);    // disown: the owned one
        assert(c.size() == 1 and c[0].uid == 1); ++checks;
        const std::vector<ObjectFact> col{lv("chair_1", 1, 3, "magenta"), lv("chair_2", 2, 10, "yellow")};
        c = claim_candidates("owns", "the magenta one", nobody, col, {}, none, std::nullopt, 55);
        assert(c.size() == 1 and c[0].name == "chair_1"); ++checks;
        c = claim_candidates("owns", "that", nobody, col, {}, none, std::nullopt, 55);
        assert(c.size() == 2); ++checks;                                                          // two in view: ask
        // I1 in a claim: disowning "my chair" whose name a live chair now carries describes the REMEMBERED one
        HumanFacts ownsA{.role = "developer", .owned_uids = {34}};
        const std::vector<RememberedObject> mem{RememberedObject{.name = "chair_34", .subtype = "chair", .room = "room_2", .uid = 34}};
        c = claim_candidates("disowns", "my chair", ownsA, {lv("chair_34", 99, 0)}, mem, none, std::nullopt, 55);
        assert(c.size() == 1 and c[0].uid == 34 and c[0].words.contains("remember")); ++checks;
    }
    // I3: one claim per model round
    assert(second_claim_this_turn(std::optional<std::uint64_t>(4), 4)); ++checks;
    assert(not second_claim_this_turn(std::optional<std::uint64_t>(3), 4)); ++checks;
    assert(not second_claim_this_turn(std::nullopt, 4)); ++checks;
    // Changed object (2026-11-15): the answer to a moved-object question, and "forget that".
    assert(claim_recorded_words(HumanClaim{.kind = "moved", .value = "yes:7"}, "chair_50") == "Thank you. I will remember that you moved chair_50."); ++checks;
    assert(claim_recorded_words(HumanClaim{.kind = "moved", .value = "no:7"}, "chair_50")
           == "Then it is a different one, and chair_50 is gone from that room. I will remember that."); ++checks;
    assert(claim_recorded_words(HumanClaim{.kind = "moved", .value = "unknown:7"}, "chair_50")
           == "All right: I will keep my guess that it is chair_50, moved."); ++checks;
    assert(claim_readback(HumanClaim{.kind = "forget", .value = "moves_things"}, "you move things") == "Forget that you move things?"); ++checks;
    assert(claim_recorded_words(HumanClaim{.kind = "forget", .value = "moves_things"}, "you move things") == "I have forgotten that you move things."); ++checks;

    // ── Given names (2026-12-08): the card, the words after recording, the STATE line, a name used as a reference ──
    {
        HumanFacts h;
        h.object_names[34] = "reading chair";
        h.room_names["room_2"] = "kitchen";
        ObjectFact live34{.name = "chair_34", .subtype = "chair", .room = "room_1", .in_current_room = true};
        live34.uid = 34;
        RememberedObject mem36{.name = "chair_36", .subtype = "chair", .room = "room_2"};
        mem36.uid = 36;
        h.object_names[36] = "blue stool";
        const std::vector<ObjectFact> live{live34};
        const std::vector<RememberedObject> rem{mem36};

        assert(claim_readback(HumanClaim{.kind = "names", .value = "reading chair", .uid = 34}, "chair_34, the magenta one ahead")
               == "Call chair_34, the magenta one ahead, \"reading chair\"?"); ++checks;
        assert(claim_readback(HumanClaim{.kind = "names", .value = "", .uid = 34}, "chair_34") == "Forget the name of chair_34?"); ++checks;
        assert(claim_readback(HumanClaim{.kind = "names_room", .value = "kitchen", .uid = 2}, "room_2, the room I am in")
               == "Call room_2, the room I am in, \"kitchen\"?"); ++checks;
        assert(claim_recorded_words(HumanClaim{.kind = "names", .value = "reading chair"}, "chair_34")
               == "I will call chair_34 \"reading chair\"."); ++checks;
        assert(claim_recorded_words(HumanClaim{.kind = "names_room", .value = ""}, "room_2") == "I have forgotten the name of room_2."); ++checks;

        assert(given_words(34, h) == ", called \"reading chair\""); ++checks;
        assert(given_words(35, h).empty()); ++checks;
        std::vector<ObjectFact> marked{live34};
        mark_owned(marked, h);
        assert(marked[0].owner == ", called \"reading chair\""); ++checks;

        // a name the person gave resolves to what it names: a live object by its uid, a remembered one, a room
        assert(resolve_given("the Reading Chair", h, live, rem) == std::optional<std::string>("chair_34")); ++checks;
        assert(resolve_given("blue stool", h, live, rem) == std::optional<std::string>("chair_36")); ++checks;
        assert(resolve_given("kitchen", h, live, rem) == std::optional<std::string>("room_2")); ++checks;
        assert(resolve_given("la cocina", h, live, rem) == std::nullopt); ++checks;   // no translation: names are as given
        assert(resolve_given("chair_34", h, live, rem) == std::nullopt); ++checks;    // an internal name is not a given one

        // the chat refuses a name another object (or room) already has, before asking (spec D6)
        assert(name_holder(h, false, 35, "Reading chair", live, rem) == std::optional<std::string>("chair_34")); ++checks;
        assert(name_holder(h, false, 34, "reading chair", live, rem) == std::nullopt); ++checks;   // its own name
        assert(name_holder(h, true, 3, "the kitchen", live, rem) == std::optional<std::string>("room_2")); ++checks;
        assert(name_holder(h, true, 3, "reading chair", live, rem) == std::nullopt); ++checks;   // rooms, objects: separate

        assert(room_key("room_2") == std::optional<std::uint64_t>(2)); ++checks;
        assert(room_key("room_x") == std::nullopt and room_key("door_2") == std::nullopt); ++checks;

        const std::string line = names_line(h, live, rem);
        assert(line.starts_with("names the person gave: ")); ++checks;
        assert(line.contains("room_2 = \"kitchen\"") and line.contains("chair_34 = \"reading chair\"")
               and line.contains("chair_36 = \"blue stool\"")); ++checks;
        assert(names_line(HumanFacts{}, live, rem).empty()); ++checks;
    }
    // ── Place preferences (2026-12-08) ──
    {
        using rc::pref::Kind; using rc::pref::Level; using rc::pref::Scope; using rc::pref::PlacePreference;
        const std::map<std::string, std::string> names{{"room_3", "bathroom"}};
        const auto card = [&](Kind k, std::string target, Level l, Scope s)
        {
            const PlacePreference p{.kind = k, .target = std::move(target), .level = l, .scope = s};
            return claim_readback(HumanClaim{.kind = "prefers", .value = rc::pref::encode_claim(p)}, rc::pref::preference_words(p, names));
        };
        // readbacks: the strength's precision is shown
        assert(card(Kind::avoid_room, "room_3", Level::never, Scope::always) == "Never go into room_3 (\"bathroom\"), always? (cost 20 nats)"); ++checks;
        assert(card(Kind::avoid_room, "room_3", Level::dont, Scope::now) == "Do not go into room_3 (\"bathroom\"), for now? (cost 5 nats)"); ++checks;
        assert(card(Kind::avoid_door, "door_2", Level::rather, Scope::always) == "Rather not use door_2, always? (cost 1 nat)"); ++checks;
        assert(card(Kind::prefer_room, "room_1", Level::rather, Scope::always) == "Rather stay in room_1, always? (cost 1 nat)"); ++checks;
        // recorded words
        const auto rec = [](Kind k, std::string target, Level l)
        {
            return claim_recorded_words(HumanClaim{.kind = "prefers",
                                                   .value = rc::pref::encode_claim({.kind = k, .target = std::move(target), .level = l})}, "");
        };
        assert(rec(Kind::avoid_room, "room_3", Level::never) == "I will not go into room_3 unless you ask me to."); ++checks;
        assert(rec(Kind::avoid_room, "room_3", Level::dont) == "I will not go into room_3 unless you ask me to."); ++checks;
        assert(rec(Kind::avoid_room, "room_3", Level::rather) == "I will avoid room_3 when I can."); ++checks;
        assert(rec(Kind::avoid_door, "door_2", Level::never) == "I will not use door_2 unless you ask me to."); ++checks;
        assert(rec(Kind::avoid_door, "door_2", Level::rather) == "I will avoid door_2 when I can."); ++checks;
        assert(rec(Kind::prefer_room, "room_1", Level::rather) == "I will stay in room_1 when I can."); ++checks;
        // room_target_resolves: a given name, "this room", "room 3"
        HumanFacts h;
        h.room_names = {{"room_3", "bathroom"}};
        assert(resolve_room_words("the bathroom", h, "room_1", {}, {}) == "room_3"); ++checks;
        assert(resolve_room_words("this room", h, "room_1", {}, {}) == "room_1"); ++checks;
        assert(resolve_room_words("", h, "room_1", {}, {}) == "room_1"); ++checks;
        assert(resolve_room_words("Room 3", h, "room_1", {}, {}) == "room_3"); ++checks;
        // door_target_must_exist
        const std::vector<std::string> doors{"door_1", "door_2"};
        assert(resolve_door_words("the door 2", doors) == std::optional<std::string>("door_2")); ++checks;
        assert(not resolve_door_words("door_7", doors).has_value()); ++checks;
        // I2 (reported evidence, final review): a door report is taken only about a LIVE door node of the current room, the only
        // doors door_concept folds and scores; a door the robot only remembers (a passage, a door elsewhere) is refused plainly.
        {
            const std::vector<std::string> live{"door_2"}, known{"door_2", "door_5", "passage_3"};
            const auto here = resolve_reported_door("the door 2", live, known);
            assert(here.target == "door_2" and here.refusal.empty()); ++checks;
            const auto far = resolve_reported_door("door_5", live, known);
            assert(far.target.empty() and far.refusal == "I can't place that door yet; tell me when we are there"); ++checks;
            assert(resolve_reported_door("passage_3", live, known).refusal == "I can't place that door yet; tell me when we are there"); ++checks;
            const auto none = resolve_reported_door("door_9", live, known);
            assert(none.target.empty() and none.refusal.starts_with("I know no door called 'door_9'")); ++checks;
        }
        // the forget card of a preference
        assert(claim_readback(HumanClaim{.kind = "forget", .value = "pref:avoid_room:room_3"}, "you asked me never to go into room_3")
               == "Forget that you asked me never to go into room_3?"); ++checks;
        // a clearance whose object is live as table_3 is forgotten by the identity key, which is what what_i_learned shows
        {
            const PlacePreference cl{.kind = Kind::clearance, .target = "table_3", .level = Level::dont, .scope = Scope::always,
                                     .said_ms = 1796731200000, .value = 1.f, .object_uid = 7};
            assert(rc::pref::pref_identity_key(cl) == "pref:clearance:mem:7"); ++checks;
            const std::string l = preferences_learned_text(std::vector{cl}, names);
            assert(l.contains("[pref:clearance:mem:7]") and not l.contains("[pref:clearance:table_3]")); ++checks;
            auto off = cl; off.target.clear();   // not live: still its own key, not "pref:clearance:"
            assert(rc::pref::pref_identity_key(off) == "pref:clearance:mem:7"); ++checks;
        }
        // what_i_learned lists each preference with when it was said, the person's words and its forget key
        {
            const std::vector<PlacePreference> ps{{.kind = Kind::avoid_room, .target = "room_3", .level = Level::never,
                                                   .scope = Scope::always, .words = "never go into the bathroom",
                                                   .said_ms = 1796731200000}};   // 2026-12-08 12:00 UTC
            const std::string l = preferences_learned_text(ps, names);
            assert(l.contains("never go into room_3 (\"bathroom\")") and l.contains("2026-12-08")
                   and l.contains("\"never go into the bathroom\"") and l.contains("pref:avoid_room:room_3")); ++checks;
            assert(preferences_learned_text({}, names).empty()); ++checks;
        }
    }
    // ── Motion preferences (2026-12-11) ──
    {
        using rc::pref::Kind; using rc::pref::Level; using rc::pref::Scope; using rc::pref::PlacePreference;
        const MotionRef ref{.speed_mps = 0.6f, .turn_rps = 1.0f};
        const auto card = [&](const PlacePreference& p, const std::string& obj = "")
        {
            return claim_readback(HumanClaim{.kind = "prefers", .value = rc::pref::encode_claim(p)}, motion_words(p, obj, ref));
        };
        const std::string a = card({.kind = Kind::max_speed, .target = "self", .level = Level::dont, .value = 0.3f});
        assert(a.contains("0.30 m/s") and a.contains("0.33") and a.contains("please don't") and a.ends_with("Keep it always?")); ++checks;
        assert(a == "You want me to move no faster than 0.30 m/s; when it saves time I may go up to 0.33 m/s (\"please don't\"). Keep it always?"); ++checks;
        const std::string b = card({.kind = Kind::max_speed, .target = "self", .level = Level::dont, .scope = Scope::now, .value = 0.9f});
        assert(b.contains("above what I can do (0.60 m/s)") and b.contains("I will stay at 0.60 m/s") and b.ends_with("Keep it for now?")); ++checks;
        const std::string c = card({.kind = Kind::clearance, .target = "mem:41", .level = Level::dont, .value = 1.0f}, "chair_36 (the yellow one)");
        assert(c == "You want me to keep about 1.00 m from chair_36 (the yellow one); when it saves time I may come as close as 0.90 m (\"please don't\"). Keep it always?"); ++checks;
        assert(clearance_distance_question("chair_36 (the yellow one)") == "How far from chair_36 (the yellow one) should I keep?"); ++checks;   // clearance_without_distance_asks
        const std::string d = card({.kind = Kind::slow_near, .target = "mem:41", .level = Level::dont, .value = 0.3f, .radius = 1.f},
                                   "chair_36 (the yellow one)");
        assert(d.contains("near chair_36 (the yellow one) move no faster than 0.30 m/s, within about 1.0 m") and d.contains("0.33")); ++checks;
        const std::string e = card({.kind = Kind::max_turn_rate, .target = "self", .level = Level::never, .value = 0.5f});
        assert(e.contains("0.50 rad/s") and e.contains("0.51") and e.contains("never")); ++checks;
        // no number said: the fraction of the reference
        assert(std::fabs(slower_value(Kind::max_speed, ref, 0.5f) - 0.30f) < 1e-6f); ++checks;
        assert(std::fabs(slower_value(Kind::max_turn_rate, ref, 0.5f) - 0.5f) < 1e-6f); ++checks;
        // the STATE line
        const std::vector<PlacePreference> ps{{.kind = Kind::max_speed, .target = "self", .level = Level::dont, .value = 0.3f}};
        assert(rc::pref::preferences_line(ps, {}).starts_with("preferences: ") and rc::pref::preferences_line(ps, {}).contains("no faster than 0.30 m/s")); ++checks;
        // recorded words
        assert(claim_recorded_words(HumanClaim{.kind = "prefers", .value = rc::pref::encode_claim(ps[0])}, "").contains("0.30 m/s")); ++checks;
    }
    {   // reported evidence (2026-12-08 spec §5): observes claims
        const std::string door = rc::reported::encode_claim({rc::reported::Predicate::door_shut, "door_2"});
        assert(claim_readback(HumanClaim{.kind = "observes", .value = door}, "door_2") == "door_2 is shut \xE2\x80\x94 you are telling me?"); ++checks;
        assert(claim_readback(HumanClaim{.kind = "observes", .value = "gone|mem:41"}, "chair_36 (the one I remember in room_2)")
               == "chair_36 (the one I remember in room_2) is gone \xE2\x80\x94 you are telling me?"); ++checks;
    }
    {
        const std::string door = rc::reported::encode_claim({rc::reported::Predicate::door_shut, "door_2"});
        assert(claim_recorded_words(HumanClaim{.kind = "observes", .value = door}, "door_2")
               == "I noted that door_2 is shut; I will weigh it, and check when I pass."); ++checks;
        assert(claim_recorded_words(HumanClaim{.kind = "observes", .value = "moved|mem:41"}, "chair_36")
               == "I noted that chair_36 has moved; I will weigh it, and check when I pass."); ++checks;
        {   // an answer about the class says which class
            const rc::reported::Report arm{rc::reported::Predicate::is_a, "sofa_1#armchair#room_1#-2.49#3.51#0.97#1.05#1"};
            assert(rc::chat::report_words(arm) == "is an armchair"); ++checks;
            assert(rc::chat::report_words({rc::reported::Predicate::is_not, "tv_stand_1#tv_stand"}) == "is not a tv stand"); ++checks;
            assert(rc::chat::report_words({rc::reported::Predicate::gone, "mem:41"}) == "is gone"); ++checks;
            const rc::chat::HumanClaim c{.kind = "observes", .value = rc::reported::encode_claim(arm)};
            assert(rc::chat::claim_recorded_words(c, "sofa_1") == "I noted that sofa_1 is an armchair."); ++checks;
        }
        assert(rc::chat::report_state_words(rc::reported::Predicate::size) == std::string("has that size")); ++checks;
    }
    {   // an object in view is refused (my own view decides); one with no memory uid is refused; a remembered one passes
        auto lv = [](std::string n, std::uint64_t uid) {
            ObjectFact o{.name = std::move(n), .subtype = "chair", .room = "room_1", .in_current_room = true};
            o.dist_m = 2.0; o.bearing_deg = 0; o.uid = uid; return o; };
        const std::vector<std::string> none;
        const HumanFacts nobody;
        RememberedObject m36{.name = "chair_36", .subtype = "chair", .room = "room_2"}; m36.uid = 36;
        RememberedObject m0{.name = "chair_40", .subtype = "chair", .room = "room_2"};
        RememberedObject m34{.name = "chair_34", .subtype = "chair", .room = "room_1"}; m34.uid = 34;
        const auto in_view = resolve_reported_object("chair_34", nobody, {lv("chair_34", 34)}, {m34}, none, std::nullopt, 55);
        assert(in_view.refusal == "I can see it now; my own view decides"); ++checks;
        auto moved = lv("chair_90", 90); moved.same_as_uid = 34; moved.same_as_prob = 0.9f;   // the live one IS the remembered one, moved
        assert(resolve_reported_object("chair_34", nobody, {moved}, {m34}, none, std::nullopt, 55).refusal == "I can see it now; my own view decides"); ++checks;
        // a different chair in view does not stop a report about a remembered one that is not live
        const auto other = resolve_reported_object("chair_36", nobody, {lv("chair_34", 34)}, {m34, m36}, none, std::nullopt, 55);
        assert(other.refusal.empty() and other.cand.has_value() and other.cand->uid == 36); ++checks;
        const auto remembered = resolve_reported_object("chair_36", nobody, {}, {m36}, none, std::nullopt, 55);
        assert(remembered.refusal.empty() and remembered.cand.has_value() and remembered.cand->uid == 36); ++checks;
        const auto by_class = resolve_reported_object("the chair", nobody, {}, {m36}, none, std::nullopt, 55);
        assert(by_class.refusal.empty() and by_class.cand.has_value() and by_class.cand->uid == 36); ++checks;
        // "the chair in the kitchen": the room phrase filters (a given name works)
        HumanFacts kit; kit.room_names = {{"room_3", "kitchen"}};
        RememberedObject m37k{.name = "chair_37", .subtype = "chair", .room = "room_3"}; m37k.uid = 37;
        const auto in_kitchen = resolve_reported_object("the chair in the kitchen", kit, {}, {m36, m37k}, none, std::nullopt, 55);
        assert(in_kitchen.refusal.empty() and in_kitchen.cand.has_value() and in_kitchen.cand->uid == 37); ++checks;
        const auto in_room2 = resolve_reported_object("chair in room_2", kit, {}, {m36, m37k}, none, std::nullopt, 55);
        assert(in_room2.cand.has_value() and in_room2.cand->uid == 36); ++checks;
        const auto none_there = resolve_reported_object("the chair in the kitchen", kit, {}, {m36}, none, std::nullopt, 55);
        assert(not none_there.refusal.empty()); ++checks;
        const auto no_uid = resolve_reported_object("chair_40", nobody, {}, {m0}, none, std::nullopt, 55);
        assert(not no_uid.refusal.empty() and no_uid.refusal.contains("no long-term memory id")); ++checks;
        const auto nothing = resolve_reported_object("chair_77", nobody, {}, {}, none, std::nullopt, 55);
        assert(not nothing.refusal.empty() and not nothing.cand.has_value()); ++checks;
        RememberedObject m37{.name = "chair_37", .subtype = "chair", .room = "room_3"}; m37.uid = 37;
        const auto two = resolve_reported_object("the chair", nobody, {}, {m36, m37}, none, std::nullopt, 55);
        assert(two.refusal.empty() and not two.cand.has_value() and two.ask.size() == 2); ++checks;
    }
    {   // what_i_learned lists the reports: unscored, then scored right / wrong
        const auto name_of = [](std::uint64_t uid) { return uid == 41 ? std::string("chair_36") : std::string{}; };
        std::vector<ReportFact> rs{
            {.predicate = "door_shut", .target = "door_2", .said_ms = 1796990400000},                      // 2026-12-11 12:00 UTC
            {.predicate = "door_shut", .target = "door_2", .said_ms = 1796990400000, .outcome = 0.9f},
            {.predicate = "door_shut", .target = "door_2", .said_ms = 1796990400000, .outcome = 0.1f},
            {.predicate = "gone", .target = "mem:41", .said_ms = 1796990400000, .outcome = 0.1f}};
        const std::string t = reports_learned_text(rs, name_of);
        assert(t.contains("you told me door_2 is shut (11 Dec); I have not looked yet")); ++checks;
        assert(t.contains("you told me door_2 is shut (11 Dec); I looked: you were right")); ++checks;
        assert(t.contains("you told me door_2 is shut (11 Dec); I looked: it was open")); ++checks;
        assert(t.contains("you told me chair_36 is gone (11 Dec); I looked: it was there")); ++checks;
        assert(reports_learned_text({}, name_of).empty()); ++checks;
    }
    std::println("test_human_claim: {} checks passed", checks);
    return 0;
}
