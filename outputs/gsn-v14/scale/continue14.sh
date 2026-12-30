#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source env.sh
source ../../gsn-adaptive/code/env.sh
export MPLCONFIGDIR="$T/mpl" XDG_CACHE_HOME="$T/cache" CUDA_CACHE_PATH="$T/cuda" OMP_NUM_THREADS=1
export PYTHONPATH="$SD/../../gsn-v9/code:$SD/../../gsn-v11/code:$PYTHONPATH"
export GSN7_SAM_HOME="${GSN7_SAM_HOME:-$HOME/.cache/GaussianNeurons/sam}"
if [[ $1 == sam2 ]];then GSN7_SAM2_SIZE=large "$py" -B -u sam2source14.py;fi
"$py" -B -u continue14.py "$@"
