#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source env.sh
source ../../gsn-adaptive/code/env.sh
export MPLCONFIGDIR="$T/mpl" XDG_CACHE_HOME="$T/cache" CUDA_CACHE_PATH="$T/cuda" OMP_NUM_THREADS=1
mkdir -p "$T/mpl"
"$py" -Bu pairs14.py "$@"
"$py" -Bu chart14.py "$@"
