#!/usr/bin/env bash
export Z12="$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)"
source "$Z12/../gsn-v11/code/u11.sh"
export R12=/dev/shm/gsn14/root P11_TMP=/dev/shm/gsn14/root/eval
export GSN6_TMP="$P11_TMP" GSN5_TMP="$P11_TMP/scratch"
export PYTHONPATH="$Z12/code:$PYTHONPATH" TMPDIR="$P11_TMP/tmp" CUDA_CACHE_PATH="$P11_TMP/cuda" MPLCONFIGDIR="$P11_TMP/mpl"
mkdir -p "$P11_TMP"/{tmp,cuda,mpl,ids,scratch,raw,rays,features} "$Z12"/{metrics/p11_ids,logs,checks,models}
cd "$Z12"
export LD_LIBRARY_PATH="$Z12/../../work/nvlib/lib/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
