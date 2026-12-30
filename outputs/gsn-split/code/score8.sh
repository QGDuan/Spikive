#!/usr/bin/env bash
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/../../gsn-adaptive/code/env.sh"
export PYTHONPATH="$here:$here/../../gsn-joint/code:$here/../../gsn-online/code:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export GSN5_TMP=/dev/shm/gsn8/score
export CUDA_CACHE_PATH="$GSN5_TMP/cuda" XDG_CACHE_HOME="$GSN5_TMP/cache" MPLCONFIGDIR="$GSN5_TMP/mpl"
mkdir -p "$GSN5_TMP" "$CUDA_CACHE_PATH"
exec "$py" -B "$here/score8.py" "$@"
