#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env5.sh"
src=$study_root/work/interactive/corrected/libs/non_diff_mechanism
cd "$b"
mkdir -p variant/non_diff_mechanism
cp -r "$src"/{cuda_rasterizer,setup.py,ext.cpp,rasterize_points.cu,rasterize_points.h} variant/
cp "$src"/non_diff_mechanism/*.py variant/non_diff_mechanism/
ln -sfn "$src"/third_party variant/third_party
sed -i 's/^__device__ const float cos_sim_lambda = 0.85;/__device__ const float cos_sim_lambda = 0.50;/;s/^__device__ const float cos_sim_k = 100.0f;/__device__ const float cos_sim_k = 20.0f;/' variant/cuda_rasterizer/auxiliary.h
cd variant
grep '^__device__ const float cos_sim_' cuda_rasterizer/auxiliary.h
MAX_JOBS=3 TORCH_CUDA_ARCH_LIST=8.9 CUDA_HOME=/usr/local/cuda "$py" setup.py build_ext --inplace
sha256sum "$src"/non_diff_mechanism/*.so non_diff_mechanism/*.so
