#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
export CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=2 CXXFLAGS=-g0 CFLAGS=-g0
export PATH="$CUDA_HOME/bin:$PATH"
cd "$R/$1/libs/non_diff_mechanism"
"$PY" -B setup.py build_ext --inplace
