// own_deaths.h — RO5 (STUB: records nothing yet; the test that pins it is countable_concept/tests/merge_identity_test.cpp).
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include "recall_match.h"

namespace rc
{
class OwnDeaths
{
public:
    void record(std::uint64_t, const RecallCand&) {}
    std::vector<RecallCand> with(std::uint64_t, std::vector<RecallCand> offers) { return offers; }
    void taken(std::uint64_t) {}
    std::size_t size() const { return 0; }
};

inline float pooled_log_prior(double, int) { return 0.f; }
}   // namespace rc
