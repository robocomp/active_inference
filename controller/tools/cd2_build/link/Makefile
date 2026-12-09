# Tracked copy (CD2 round 3). Use from controller/: cmake -B build-cd2 && mkdir -p build-cd2/link build-cd2/tests &&
#   cp tools/cd2_build/link/* build-cd2/link/ && cp tools/cd2_build/tests/* build-cd2/tests/ ; then ~/.local/bin/mem_make -C build-cd2/<dir>
# CD2: link the full controller INSIDE build-cd2 (controller_cd2), never controller/bin/controller. Run via mem_make.
B := $(abspath ..)
G := $(B)/generated
LINK := $(G)/CMakeFiles/controller.dir/link.txt
OBJS := $(shell tr -d '"' < $(LINK) | grep -o '[^ ]*\.o\b')
LIBS := ai_common_affordance ai_common_geometry ai_common_media ai_common_perception ai_common_presence ai_common_robot ai_common_ui
.PHONY: controller_cd2
controller_cd2:
	$(MAKE) -C $(B) controller_autogen $(LIBS)
	@# N5 (round 3): CMake's own `depend` step consolidates the compilers' .d files (-MD) into compiler_depend.make,
	@# with an empty rule per header (as -MP), which build.make includes — so a changed header recompiles its objects.
	@# Calling build.make object targets WITHOUT this step (rounds 1-2) left compiler_depend.make empty: no header deps.
	cd $(B) && $(MAKE) -f generated/CMakeFiles/controller.dir/build.make generated/CMakeFiles/controller.dir/depend
	cd $(B) && $(MAKE) -f generated/CMakeFiles/controller.dir/build.make $(addprefix generated/,$(OBJS))
	cd $(G) && sh $(CURDIR)/link.sh $(LINK) $(CURDIR)/controller_cd2
