# Tracked copy (CD2 round 3). Use from controller/: cmake -B build-cd2 && mkdir -p build-cd2/link build-cd2/tests &&
#   cp tools/cd2_build/link/* build-cd2/link/ && cp tools/cd2_build/tests/* build-cd2/tests/ ; then ~/.local/bin/mem_make -C build-cd2/<dir>
# CD2 test builds (the commands in each test's header), run through ~/.local/bin/mem_make.
# N5 (round 3): every compile writes its header dependencies (-MMD -MP -MF <test>.d), included at the end, so a changed
# header rebuilds exactly the tests that include it — no hand-listed header prerequisites.
DEP = -MMD -MP -MT $@ -MF $(CURDIR)/$@.d   # absolute sources and -I below, so the .d paths are absolute
C := $(abspath ../..)
Q := /usr/include/x86_64-linux-gnu/qt5
QT := -I$(Q) -I$(Q)/QtCore -I$(Q)/QtGui -I$(Q)/QtWidgets -fPIC
QT6C := $(shell pkg-config --cflags Qt6Core)
QT6L := $(shell pkg-config --libs Qt6Core)
all: mission_interpreter_test mission_text_test mission_ir_test mission_progress_test test_stall_giveup test_door_route test_vantage_action test_anchor_servo test_door_passage test_tracker_identity test_motion_verdict test_door_reach_session test_stall_judge test_planner_attrib test_control_period
test_stall_giveup: $(C)/tests/test_stall_giveup.cpp
	g++ $(DEP) -std=c++23 -O2 -Wall -Wextra -I$(C)/src $< -o $@
test_stall_judge: $(C)/tests/test_stall_judge.cpp
	g++ $(DEP) -std=c++23 -O2 -Wall -Wextra -I/usr/include/eigen3 -I$(C)/src $< -o $@
test_planner_attrib: $(C)/tests/test_planner_attrib.cpp
	g++ $(DEP) -std=c++23 -O2 -Wall -Wextra -I/usr/include/eigen3 -I$(C)/src $< -o $@
test_motion_verdict: $(C)/tests/test_motion_verdict.cpp
	g++ $(DEP) -std=c++23 -O0 -g -Wall -Wextra -Wno-missing-field-initializers -I$(C)/src $< -o $@
test_control_period: $(C)/tests/test_control_period.cpp
	g++ $(DEP) -std=c++23 -O0 -g -Wall -Wextra -I/usr/include/eigen3 -I$(C)/src $< -o $@
test_tracker_identity: $(C)/tests/test_tracker_identity.cpp
	g++ $(DEP) -std=c++23 -O2 -Wall -Wextra -Wno-missing-field-initializers -I$(C)/src -I$(C)/../common $< -o $@
test_door_route: $(C)/tests/test_door_route.cpp
	g++ $(DEP) -std=c++23 -O1 -I/usr/include/eigen3 $< -o $@
test_vantage_action: $(C)/tests/test_vantage_action.cpp
	g++ $(DEP) -std=c++23 -O1 -I/usr/include/eigen3 -I$(C)/../common -I$(C)/src $(QT) $< -o $@ -lfastdds -lfastcdr -lQt5Core
test_anchor_servo: $(C)/tests/test_anchor_servo.cpp
	g++ $(DEP) -std=c++23 -O1 -I/usr/include/eigen3 -I$(C)/../common -I$(C)/src $(QT) $< -o $@ -lfastdds -lfastcdr -lQt5Core
test_door_passage: $(C)/tests/test_door_passage.cpp
	g++ $(DEP) -std=c++23 -O0 -g -fPIC -I/usr/include/eigen3 -I$(C)/../common '-DSHADOW_JSON="$(C)/../robot_concept/shadow.json"' $(QT6C) -o $@ $< -ldsr_api -ldsr_core -lfastcdr -lfastdds $(QT6L)
test_door_reach_session: $(C)/tests/test_door_reach_session.cpp
	g++ $(DEP) -std=c++23 -O0 -g -fPIC -I/usr/include/eigen3 -I$(C)/../common -I$(C)/../door_concept/src '-DSHADOW_JSON="$(C)/../robot_concept/shadow.json"' $(QT6C) -o $@ $< -ldsr_api -ldsr_core -lfastcdr -lfastdds $(QT6L)
M := $(C)/../common/mission
mission_interpreter_test: $(M)/mission_interpreter_test.cpp
	g++ $(DEP) -std=c++23 -O0 -g -Wall -Wextra -Wno-deprecated-literal-operator $< -o $@
mission_text_test mission_ir_test mission_progress_test: %: $(M)/%.cpp
	g++ $(DEP) -std=c++23 -O0 -g -Wall -Wextra -Wno-deprecated-literal-operator -fPIC $< -o $@ $(QT6C) $(QT6L)

-include $(wildcard $(CURDIR)/*.d)
