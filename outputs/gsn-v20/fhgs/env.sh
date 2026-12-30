#!/bin/bash
export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"
export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"
export PYTHON="${PYTHON:-python3}"
export HERE20="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HERE19="$HERE20/../../gsn-v19/fhgs"
export P="$(cd "$HERE19/../../.." && pwd)" R=/dev/shm/gsn20/fhgs FBASE=/dev/shm/gsn20/fhgs
source "$P/outputs/gsn-adaptive/code/env.sh"
export V="$P/outputs/gsn-v14" T="$P/outputs/gsn-v10" PY="$PYTHON"
export PROJECT="$SPIKIVE_PROJECT"
export PYTHONPATH="$P/outputs/gsn-v18/rgb:$P/outputs/gsn-v17/rgb:$P/outputs/gsn-v16/render:$P/outputs/gsn-v15/code:$V/scale:$P/outputs/gsn-v9/code:$P/outputs/gsn-v11/code:$PYTHONPATH"
export TMPDIR="$R/tmp" MPLCONFIGDIR="$R/mpl" XDG_CACHE_HOME="$R/cache" CUDA_CACHE_PATH="$R/cuda" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_EXTENSIONS_DIR="$R/cache/ext"
mkdir -p "$R"/{tmp,cache,cuda,mpl,torch,hf,dino,rays,radio,scratch,model} "$HERE20"/{metrics,logs,models}
export PYTHONPATH="$HERE19:$PYTHONPATH"
cd "$HERE20"
