#!/usr/bin/env bash
set -eo pipefail
M="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$M/../gsn-v22/fhgs/env.sh"
export M Y=/dev/shm/gsn23 PYTHONPATH="$HERE22:$PYTHONPATH" R=/dev/shm/gsn23/optics
cd "$M"; mkdir -p "$R" "$Y"/{tmp,signals,events,record}
export TMPDIR=$Y/tmp XDG_CACHE_HOME=$Y/cache MPLCONFIGDIR=$Y/mpl CUDA_CACHE_PATH=$Y/cuda
if [[ "$1" == "build" ]];then
    /usr/local/cuda/bin/nvcc -O3 -arch=sm_89 -std=c++17 -Xcompiler=-fPIC --shared code/optical.cu -o "$R/adjoint.so"
else exec "$PY" -Bu code/optical.py "$@";fi
