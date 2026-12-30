#!/bin/bash
export r10="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$r10/../gsn-split/code/env8.sh"
export tmp10=/dev/shm/gsn10/render
export GSN7_TMP=$tmp10 GSN6_TMP=$tmp10 GSN5_TMP=$tmp10/scratch
export TMPDIR=$tmp10/tmp CUDA_CACHE_PATH=$tmp10/cuda MPLCONFIGDIR=$tmp10/mpl
export XDG_CACHE_HOME=$tmp10/xdg HF_HOME=$tmp10/hf TORCH_HOME=$tmp10/torch
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GSN7_SCALE=1 GSN7_SAM2_SIZE=large
mkdir -p "$tmp10"/{tmp,cuda,mpl,scratch} "$r10"/{render,logs,metrics}
export PYTHONPATH="$r10/../gsn-v9/code:$r10/code:$PYTHONPATH"
