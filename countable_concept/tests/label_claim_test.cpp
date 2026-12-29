// Which mask slices are this class's (plan new-concepts 2, Task 2): a class whose detector label is not its name takes them by its Label.
#include "label_claim.h"
#include "countable_tracker_cycle.h"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#define CHECK(c) do { if (not (c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)
struct Slice { std::string label; int n; bool operator==(const Slice&) const = default; };

// The other way to own a mask: the person said that the thing AT THAT PLACE is of this class ("it is an armchair"), whatever retina calls it.
struct Mask { std::string label; Eigen::Vector3f centroid; std::size_t support_begin = 0, support_end = 50; };
namespace trk = rc::countable::trk;
trk::CoreParams armchair()
{
    trk::CoreParams P;
    P.concept_class = "armchair"; P.detection_noise_m = 0.35f; P.prior_footprint_m = 0.85f; P.prior_depth_m = 0.85f;
    P.merge_clutter_rate = 0.01f; P.merge_split_prob = 0.0178f; P.plaus.prior_footprint_std = 0.10f; P.plaus.prior_depth_std = 0.10f;
    return P;
}
void places()
{
    const auto P = armchair();
    const auto mm = trk::merge_model(P, 25.0f);
    const auto same = [&](const rc::MergeTrack& w, const Eigen::Vector2f& xy, std::span<const Eigen::Vector2f> look)
    { rc::DetectionView d; d.xy = xy; return trk::p_one_seed(w, d, look, mm, P) > 0.5; };
    const std::vector<rc::ClaimedPlace> at{{"room_1", "sofa", rc::place_track({"room_1", 1.0f, 2.0f, 0.3f, 0.95f, 0.9f})}};
    const auto claim = [&](std::vector<Mask> m, const std::string& room)
    {
        const int n = rc::claim_places(m, "armchair", at, room, same);
        std::string out;
        for (const auto& x : m) out += x.label + "|";
        return out + std::to_string(n);
    };
    CHECK(claim({{"sofa", {1.05f, 1.8f, 0.4f}}}, "room_1") == "armchair|1");
    CHECK(claim({{"sofa", {3.0f, 2.0f, 0.4f}}}, "room_1") == "sofa|0");                                       // 2 m away
    CHECK(claim({{"sofa", {1.05f, 1.8f, 0.4f}}}, "room_2") == "sofa|0");                                      // the same numbers in another room
    CHECK(claim({{"chair", {1.05f, 1.8f, 0.4f}}}, "room_1") == "chair|0");                                    // another label there
    CHECK(claim({{"sofa", {1.05f, 1.8f, 0.4f}, 7, 7}}, "room_1") == "sofa|0");                                // no 3D points: a direction has no place
    // two seats side by side, one of them answered: the real sofa keeps its mask, in either order
    CHECK(claim({{"sofa", {1.05f, 1.8f, 0.4f}}, {"sofa", {2.7f, 2.0f, 0.4f}}}, "room_1") == "armchair|sofa|1");
    CHECK(claim({{"sofa", {2.7f, 2.0f, 0.4f}}, {"sofa", {1.05f, 1.8f, 0.4f}}}, "room_1") == "sofa|armchair|1");
}

int main()
{
    places();
    const std::vector<Slice> seen{{"bathroom vanity", 1}, {"sink", 2}, {"bathroom vanity", 3}, {"cabinet", 4}, {"vanity", 5}};
    auto s = seen;
    CHECK(rc::claim_labels(s, "bathroom_vanity", "bathroom vanity") == 2);
    CHECK((s == std::vector<Slice>{{"bathroom_vanity", 1}, {"sink", 2}, {"bathroom_vanity", 3}, {"cabinet", 4}, {"vanity", 5}}));
    CHECK(rc::claim_labels(s, "bathroom_vanity", "bathroom vanity") == 0);   // the same packet again: nothing left to claim
    s = seen;
    CHECK(rc::claim_labels(s, "sink", "sink") == 0 and s == seen);           // Label = Class: the packet is not touched
    std::vector<Slice> none;
    CHECK(rc::claim_labels(none, "a_b", "a b") == 0);
    std::printf("label_claim_test: all passed\n");
}
