#!/usr/bin/env bash
export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"
export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"
export PYTHON="${PYTHON:-python3}"
export D19="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export P="$(cd "$D19/../../.." && pwd)" R=/dev/shm/gsn19/rgb
source "$P/outputs/gsn-adaptive/code/env.sh"
export V="$P/outputs/gsn-v14" T="$P/outputs/gsn-v10" PY="$PYTHON"
export PYTHONPATH="$D19:$P/outputs/gsn-v18/rgb:$P/outputs/gsn-v17/rgb:$P/outputs/gsn-v16/render:$P/outputs/gsn-v15/code:$V/scale:$P/outputs/gsn-v9/code:$P/outputs/gsn-v11/code:$PYTHONPATH"
export TMPDIR="$R/tmp" MPLCONFIGDIR="$R/mpl" XDG_CACHE_HOME="$R/cache" CUDA_CACHE_PATH="$R/cuda" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$R"/{tmp,cache,cuda,mpl} "$D19"/{models,metrics,logs,images}
cd "$D19"
