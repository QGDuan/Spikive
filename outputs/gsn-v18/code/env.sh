#!/bin/bash
export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"
export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"
export PYTHON="${PYTHON:-python3}"
export Z="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export P="$(cd "$Z/../.." && pwd)" R=/dev/shm/gsn18/root
source "$P/outputs/gsn-adaptive/code/env.sh"
export A="$P/outputs/gsn-v17" X="$P/outputs/gsn-v16" U="$P/outputs/gsn-v15" V="$P/outputs/gsn-v14" T="$P/outputs/gsn-v10" PY="$PYTHON"
export PYTHONPATH="$Z/code:$V/scale:$P/outputs/gsn-v9/code:$P/outputs/gsn-v11/code:$PYTHONPATH"
export TMPDIR="$R/tmp" MPLCONFIGDIR="$R/mpl" XDG_CACHE_HOME="$R/cache" CUDA_CACHE_PATH="$R/cuda" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$R"/{tmp,cache,cuda,mpl,mix,stage} "$Z"/{metrics,logs,receipts,models}
cd "$Z"
