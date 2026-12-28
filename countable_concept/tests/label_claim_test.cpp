// Which mask slices are this class's (plan new-concepts 2, Task 2): a class whose detector label is not its name takes them by its Label.
#include "label_claim.h"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#define CHECK(c) do { if (not (c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)
struct Slice { std::string label; int n; bool operator==(const Slice&) const = default; };

int main()
{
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
