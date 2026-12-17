#!/usr/bin/env bash
set -euo pipefail
source_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
build_dir="${1:-$source_dir/../build}"
: "${ASCEND_HOME_PATH:?Load the existing CANN set_env.sh first}"
compiler="$(command -v bisheng)"
cmake -S "$source_dir" -B "$build_dir" \
  -DCMAKE_CXX_COMPILER="$compiler" -DCMAKE_BUILD_TYPE=Release \
  -DASCEND_HOME_PATH="$ASCEND_HOME_PATH" \
  -DQUANT_HIDDEN_SIZES="${QUANT_HIDDEN_SIZES:-3840;4096;7168;8192}"
cmake --build "$build_dir" -j "${QUANT_BUILD_JOBS:-4}"
