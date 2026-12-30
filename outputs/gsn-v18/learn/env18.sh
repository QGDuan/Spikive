#!/bin/bash
export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"
export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"
export PYTHON="${PYTHON:-python3}"
set -eo pipefail
export L18="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export R=/dev/shm/gsn18/root LEARN18=/dev/shm/gsn18/learn PY="$PYTHON"
export PYTHONPATH="$L18/../../gsn-v16/code"
export LD_LIBRARY_PATH="$L18/../../../work/nvlib/lib/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$LEARN18/tmp" MPLCONFIGDIR="$LEARN18/mpl" XDG_CACHE_HOME="$LEARN18/cache" CUDA_CACHE_PATH="$LEARN18/cuda"
mkdir -p "$LEARN18"/{tmp,mpl,cache,cuda}
cd "$L18"
