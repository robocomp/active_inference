#!/bin/bash
# Standalone test of retina's ONNX-free detection post-processing: same-label dedup (detection_dedup.h) and the
# self-body explaining-away (self_body_mask.h). OpenCV + Eigen + common/robot_footprint, no ONNX, no DSR.
# -j1, tiny TUs: safe next to a live fleet.
set -e
D=$(cd "$(dirname "$0")" && pwd)
C="$D/../../common"
O=${TMPDIR:-/tmp}/retina_tests; mkdir -p "$O"
g++ -std=c++23 -O2 -Wall -Wextra -Wno-deprecated-enum-enum-conversion -I/usr/include/eigen3 -I"$C" $(pkg-config --cflags opencv4) \
    "$D/test_seg_postprocess.cpp" "$C/robot_footprint/robot_footprint.cpp" "$C/robot_footprint/mesh_hull.cpp" \
    -o "$O/test_seg_postprocess" $(pkg-config --libs opencv4)
"$O/test_seg_postprocess"
