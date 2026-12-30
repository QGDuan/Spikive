#!/bin/bash
export PS15="$(cd "$(dirname "${BASH_SOURCE[0]}")"&&pwd)" PULSE=/dev/shm/gsn15/pulse
export OUT15="$(cd "$PS15"/../.. && pwd)"
source "$OUT15"/gsn-rbf-pulse/code/study_env.sh
export PYTHONPATH="$OUT15/gsn-v12/code:$OUT15/gsn-v13/boundary:$OUT15/gsn-v14/code:$OUT15/gsn-v14/scale:$OUT15/gsn-split/code:$OUT15/gsn-online/code:$PYTHONPATH"
export TMPDIR="$PULSE/tmp" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_CACHE_PATH="$PULSE/cuda" XDG_CACHE_HOME="$PULSE/cache" MPLCONFIGDIR="$PULSE/mpl" EXP_INPUT="$PULSE/../feature"
export SELF12_PHYSICAL="$PULSE/physical" SELF12_ROOT="$PULSE/heat" R12="$PULSE"
export PYTHONUNBUFFERED=1
mkdir -p "$PULSE"/{tmp,cache,mpl,cuda,heat,physical,prepared,out,build} "$PS15"/{logs,models,checks}
cd "$PS15"
