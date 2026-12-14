// test_stall_judge.cpp — runs rc::StallJudge::self_test() (src/stall_judge.h, header-only) standalone, so the wedge
// evidence can be tested without building route_bench. Build + run (from controller/):
//   g++ -std=c++23 -O2 -Wall -Wextra -Isrc -I/usr/include/eigen3 tests/test_stall_judge.cpp -o <out> && <out>
#include <clocale>
#include <cstdio>
#include "../src/stall_judge.h"

int main()
{
    std::setlocale(LC_ALL, "");   // the agent runs under Qt's locale (CLAUDE.md); nothing here parses, but stay honest
    return rc::StallJudge::self_test() ? 0 : 1;
}
