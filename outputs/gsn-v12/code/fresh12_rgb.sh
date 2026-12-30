#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source code/env12.sh
export P11_TMP=/dev/shm/gsn12/fresh TMPDIR=/dev/shm/gsn12/fresh
export GSN6_TMP="$P11_TMP" GSN5_TMP="$P11_TMP/scratch" GSN10_LINEAR=0
export MPLCONFIGDIR="$P11_TMP/mpl" CUDA_CACHE_PATH="$P11_TMP/cuda"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$P11_TMP"/{scratch,mpl,cuda}
exec nice -n 10 "$py" -B -u code/fresh12_rgb.py "$@"
