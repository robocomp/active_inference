// Final-review Critical 1 (2026-12-12): the motion preferences must reach the controller in EVERY drive mode. The session
// skips read_target_in_room in MissionOnly / MissionWithAffordances / Target / Command-without-order, so the motion
// preferences may not be refreshed there; sync_world_state calls ControllerWorldModel::refresh_motion_prefs() once per
// cycle instead. This test is that per-cycle path on a REAL DSR graph and NEVER calls read_target_in_room (= a mission
// mode): a preference LTOM adds appears on the next refresh, and "forget that" (LTOM deletes the node) restores it.
// Build+run (from controller/, with the controller's own include flags; build/ must be configured once for the generated
// Ice headers):
//   g++ -std=c++23 -O0 -g -fPIC -fno-char8_t -DQT_CORE_LIB -DICE_CPP11_MAPPING -I/usr/include/x86_64-linux-gnu/qt6/QtOpenGLWidgets/ \
//       $(sed -n 's/^CXX_INCLUDES = //p' build/generated/CMakeFiles/controller.dir/flags.make) '-DSHADOW_JSON="'$PWD'/../robot_concept/shadow.json"' \
//       tests/test_motion_pref_refresh.cpp src/controller_world_model.cpp ../common/affordance_manager/affordance_manager.cpp \
//       build/generated/GenericBase.cpp build/generated/OmniRobot.cpp -o /tmp/tmpr \
//       -ldsr_api -ldsr_core -lfastcdr -lfastdds -lIce++11 $(pkg-config --libs Qt6Core Qt6Widgets Qt6Gui) && /tmp/tmpr
#include "../src/controller_world_model.h"
#include "../../common/preferences/preference_graph.h"

#include <print>

namespace
{
int failures = 0, checks = 0;
void check(bool ok, int line, std::string_view what)
{
    ++checks;
    if (not ok) { ++failures; std::println("FAIL line {}: {}", line, what); }
}
#define CHECK(x) check((x), __LINE__, #x)

// What ltom_agent's PrefPublisher writes for "move slower" (pref_publisher.cpp write()).
void add_speed_pref(DSR::DSRGraph &G, float v)
{
    auto n = DSR::Node::create<metaconcept_node_type>("ltom_pref_0");
    G.add_or_modify_attrib_local<pref_kind_att>(n, std::string("max_speed"));
    G.add_or_modify_attrib_local<pref_target_att>(n, std::string("self"));
    G.add_or_modify_attrib_local<pref_level_att>(n, std::string("dont"));
    G.add_or_modify_attrib_local<pref_scope_att>(n, std::string("always"));
    G.add_or_modify_attrib_local<pref_value_att>(n, v);
    G.insert_node(n);
}
}   // namespace

int main()
{
    const auto G = std::make_shared<DSR::DSRGraph>("motion_pref_refresh_test", 951, std::string(SHADOW_JSON), true,
                                                   static_cast<int8_t>(61), DSR::Queue);
    const auto inner = G->get_inner_eigen_api();
    ControllerParams params;
    ControllerWorldModel wm;
    wm.set_params(&params);
    wm.set_dependencies(G, inner.get());

    wm.refresh_motion_prefs();                          // a cycle with no preference
    CHECK(not wm.motion_prefs().v_pref.has_value());

    add_speed_pref(*G, 0.3f);                          // the person says "slower" mid-mission
    wm.refresh_motion_prefs();                          // the next cycle, read_target_in_room never called
    CHECK(wm.motion_prefs().v_pref.has_value() and *wm.motion_prefs().v_pref == 0.3f);

    G->delete_node("ltom_pref_0");                     // "forget that": LTOM removes the node
    wm.refresh_motion_prefs();
    CHECK(not wm.motion_prefs().v_pref.has_value());

    std::println("test_motion_pref_refresh: {}/{} checks passed", checks - failures, checks);
    return failures == 0 ? 0 : 1;
}
