// The detector's names → the names the concept agents key on (retina/src/label_names.h).
#include "../src/label_names.h"
#include <cstdio>
#include <string>
#include <utility>

int main()
{
    int bad = 0;
    for (const auto& [in, want] : {std::pair<std::string, std::string>{"desk", "table"}, {"Desk", "table"}, {"dining table", "table"}, {"coffee table", "table"},
                                   {"range hood", "hood"}, {"tv", "monitor"}, {"tv stand", "tv stand"}, {"Chair", "chair"}, {"radiator", "radiator"}})
        if (const auto got = rc::normalized_label(in); got != want) { std::printf("FAIL %s -> %s, want %s\n", in.c_str(), got.c_str(), want.c_str()); ++bad; }
    std::printf(bad ? "test_label_names: %d FAILED\n" : "test_label_names: all passed\n", bad);
    return bad ? 1 : 0;
}
