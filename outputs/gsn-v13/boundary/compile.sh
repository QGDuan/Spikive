#!/usr/bin/env bash
set -e
source "$(dirname "$0")/env.sh"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" --std=c++17 -O3 -arch="${GSN13_SM:-sm_89}" -Xcompiler=-fPIC --shared trace.cu -o "$T/trace.so"
