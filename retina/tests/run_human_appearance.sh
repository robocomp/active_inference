#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
ort=${ONNXRUNTIME_ROOT:-/usr/local/onnxruntime}
mkdir -p build
g++ -std=c++23 -O2 -Isrc -I/usr/include/eigen3 -I"$ort/include" \
    tests/test_human_appearance.cpp ../common/view_atlas/view_encoder.cpp \
    $(pkg-config --cflags --libs opencv4) -L"$ort/lib" -Wl,-rpath,"$ort/lib" -lonnxruntime \
    -o build/test_human_appearance
build/test_human_appearance
