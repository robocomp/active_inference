#pragma once
// arrival_completion.h — WHEN ARRIVING ALONE COMPLETES AN AFFORDANCE (2026-12-13, the close-step loop).
#include "affordance_protocol/affordance_protocol.h"

namespace rc::controller
{
/// The instant-arrival rule (controller_session.cpp, "already at this standpoint ... SATISFIED without the dwell"): a target
/// adopted while the robot already stands on it completes at once, because there is no acquisition to wait for. That premise
/// holds only when ARRIVING IS THE GOAL — a contract with no goal clause. A contract with a goal (close: the leaf seen shut;
/// cross: the crossing's progress) is about the world, and standing at its standpoint says nothing about it: it goes on to the
/// branches that wait for that goal or judge it (tourDN/DNw: every `close` claimed with the robot already clear of the swing was
/// completed on its first cycle, before door_concept saw the claim and sent the close request, as "completed without success";
/// taken again, it then waited for the leaf).
[[nodiscard]] inline bool arrival_alone_completes(const rc::affordance::Contract& c) { return c.goal.empty(); }
}  // namespace rc::controller
