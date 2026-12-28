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
    // the developer names something the robot already holds
    const std::vector<std::string> held{"sofa_1", "sofa_12", "cabinet_w0_base"};
    const auto named = [&](const char* s) { const auto n = named_object(s, held, det); return n ? n->object + ">" + n->label : std::string("-"); };
    CHECK(named("sofa_1 is an armchair") == "sofa_1>armchair");
    CHECK(named("Sofa_12 is an armchair, not a sofa.") == "sofa_12>armchair");
    CHECK(named("cabinet_w0_base is a TV stand") == "cabinet_w0_base>tv stand");
    CHECK(named("that is an armchair") == ">armchair" and named("this is a sink!") == ">sink" and named("that's a tv stand") == ">tv stand");
    CHECK(named("sofa_1 is a piano") == "sofa_1>piano");            // the caller says that retina does not know it
    for (const char* s : {"is sofa_1 an armchair?", "sofa_1 is not a sofa", "sofa_1 is an old armchair of mine", "that is a piano", "that is a nice sink", "that is my armchair",
                          "sofa_3 is an armchair", "go to sofa_1", "sofa_1 is gone", "it is an armchair", "yes", ""})
        CHECK(named(s) == "-");

    CHECK(concept_names::with_article("armchair") == "an armchair" and concept_names::with_article("bathtub") == "a bathtub");
    std::printf("test_concept_names: all passed\n");
}
