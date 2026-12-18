#!/usr/bin/env bash
# Builds the tracker and runs its unit tests. Run from the repo root:  bash scripts/build.sh
set -euo pipefail
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j
ctest --test-dir cpp/build --output-on-failure
