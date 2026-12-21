#!/usr/bin/env bash
# usage: run.sh MODE OUT_DIR [SHARD NSHARDS]   (live sofa card and config: the concept-loop worktree, as on the 12-20 tour)
R=/home/pbustos/robocomp/components/active_inference.worktrees; V=$R/view-information/countable_concept
exec $V/tests/build/multiview "$1" $R/view-information/common/concept_manifest $R/concept-loop/sofa_concept/etc/config.tour.toml \
  $R/concept-loop/common/concept_manifest/sofa.concept.toml $V/tools/replay/helios_sensor_model_webots.txt "$2" ${3:-} ${4:-}
