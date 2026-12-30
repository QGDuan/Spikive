#!/bin/bash
export r9="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$r9/../gsn-split/code/env8.sh"
export tmp9=/dev/shm/gsn9/render
export GSN7_TMP=$tmp9 GSN6_TMP=$tmp9 GSN5_TMP=$tmp9/scratch
export TMPDIR=$tmp9/tmp CUDA_CACHE_PATH=$tmp9/cuda MPLCONFIGDIR=$tmp9/mpl
export XDG_CACHE_HOME=$tmp9/xdg HF_HOME=$tmp9/hf TORCH_HOME=$tmp9/torch
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GSN7_SCALE=1 GSN7_SAM2_SIZE=large
mkdir -p "$tmp9"/{tmp,cuda,mpl,scratch} "$r9"/{render,logs,metrics}
export PYTHONPATH="$r9/code:$PYTHONPATH"
