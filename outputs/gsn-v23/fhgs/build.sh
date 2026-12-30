#!/bin/bash
set -e
source "$(dirname "$0")/env.sh"
/usr/local/cuda/bin/nvcc -O3 -arch=sm_89 -std=c++17 -Xcompiler=-fPIC --shared variation22.cu -o "$R/variation.so"
/usr/local/cuda/bin/nvcc -O3 -arch=sm_89 -std=c++17 -Xcompiler=-fPIC --shared transfer.cu -o "$R/transfer.so"
