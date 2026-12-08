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
    std::println("test_human_claim: {} checks passed", checks);
    return 0;
}
