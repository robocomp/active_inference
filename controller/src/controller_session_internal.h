// Internal declarations shared by the controller_session split files.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include <Eigen/Dense>          // Eigen::Vector2f
#include <dsr/api/dsr_api.h>    // DSR::Node

namespace rc::session_detail
{
// Contract-resolution key for an affordance's parent object node (defined in controller_session.cpp).
std::string parent_contract_key(const DSR::Node &node);
// Standpoint audit JSONL (single definition in controller_session_diagnostics.cpp: its static stream
// opens the file with trunc, so it must not be duplicated across translation units).
void audit_standpoint(std::string_view event, std::uint64_t t_ms, const Eigen::Vector2f &wire, const Eigen::Vector2f &tgt, const Eigen::Vector2f &rob, std::string_view branch, std::string_view detail, int target_new, int goal_reached, int arrival_real);
}  // namespace rc::session_detail
