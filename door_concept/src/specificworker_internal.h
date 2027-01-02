// Internal declaration for the single-instance door lifecycle event logger.
#pragma once

#include <cstdint>
#include <string>

namespace rc::door_worker_detail
{
void log_tracker_event(const char* ev, std::uint64_t id, float x, float y, const std::string& note,
                       const std::string& name = {});
}  // namespace rc::door_worker_detail
