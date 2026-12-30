#!/usr/bin/env bash
A11="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$A11/../gsn-split/code/env8.sh"
export S11=/dev/shm/gsn11/audit
mkdir -p "$S11"/{scratch,mpl,cuda,tmp} "$A11"/metrics
export PYTHONPATH="$A11/code:$A11/../gsn-v10/code:$A11/../gsn-v9/code:$PYTHONPATH" GSN7_TMP=$S11 GSN6_TMP=$S11 GSN5_TMP=$S11/scratch TMPDIR=$S11/tmp MPLCONFIGDIR=$S11/mpl CUDA_CACHE_PATH=$S11/cuda
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
cd "$A11"
