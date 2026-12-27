// Names: retina's votes on a cluster, the developer's correction, the request for a concept.
#include "../src/concept_names.h"
#include <cstdio>
#include <cstdlib>
using namespace rc::chat;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

int main()
{
    ResidualObs o; o.x = 1; o.y = 2; o.z = 0.3f; o.w = 1.6f; o.d = 0.8f; o.h = 0.6f; o.yaw = 1.5708f;   // long side along room y
    const std::vector<Eigen::Vector3f> in{{1, 2.7f, 0.3f}, {1.3f, 2, 0.1f}, {1, 1.3f, 0.5f}}, out{{1.7f, 2, 0.3f}, {1, 2, 1.0f}, {1, 2.9f, 0.3f}};
    LabelVotes v;
    CHECK(not v.top());
    v.add(o, std::vector<LabelledPoints>{{"sink", 0.99f, out}});
    CHECK(not v.top());                                             // no point inside the box
    v.add(o, std::vector<LabelledPoints>{{"bathtub", 0.5f, in}, {"sink", 0.9f, std::span(in).first(1)}});
    CHECK(v.top() == "bathtub");                                    // 1.5 against 0.9
    v.add(o, std::vector<LabelledPoints>{{"sink", 0.9f, in}});
    CHECK(v.top() == "sink");                                       // summed over frames
    LabelVotes t; t.add(o, std::vector<LabelledPoints>{{"TV", 0.5f, in}});
    CHECK(t.top() == "monitor");                                    // retina's normalisation

    const std::vector<std::string> det{"armchair", "sink", "tv stand", "sofa", "monitor"};
    CHECK(corrected_label("no, it is an armchair", det) == "armchair");
    CHECK(corrected_label("No, it's an Armchair.", det) == "armchair");
    CHECK(corrected_label("that's a sink", det) == "sink");
    CHECK(corrected_label("no, a tv stand", det) == "tv stand");
    CHECK(corrected_label("no, sofa", det) == "sofa");
    CHECK(corrected_label("no, it is a piano", det) == "piano");    // named, though retina does not know it: the caller says so
    for (const char* s : {"no", "no.", "yes", "no, leave it", "no, the other one", "where is the sofa?", "go to the sofa", "it is not a sofa", "no, it is wrong", ""})
        CHECK(not corrected_label(s, det));

    CHECK(requested_concept("Create a concept for the sink", det) == "sink");
    CHECK(requested_concept("learn the concept of a tv stand", det) == "tv stand");
    CHECK(not requested_concept("did you create a concept for the sink?", det));
    CHECK(not requested_concept("create a mission to the sink", det));
    CHECK(concept_names::with_article("armchair") == "an armchair" and concept_names::with_article("bathtub") == "a bathtub");
    std::printf("test_concept_names: all passed\n");
}
