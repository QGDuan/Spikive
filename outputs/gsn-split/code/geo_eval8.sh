#!/usr/bin/env bash
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env8.sh"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUDA_CACHE_PATH="$v/cuda" MPLCONFIGDIR="$v/mpl" GSN5_TMP="$v/score"
exec "$py" -uB "$here/geo_eval8.py" "$@"
