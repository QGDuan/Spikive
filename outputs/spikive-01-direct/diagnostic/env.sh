#!/usr/bin/env bash
export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"
export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"
export PYTHON="${PYTHON:-python3}"
set -euo pipefail
export J="$(cd "$(dirname "$BASH_SOURCE")" && pwd)"
cd "$J"
export O="$(cd ../.. && pwd)" PY="$PYTHON"
export D=$SPIKIVE_DATA
export T="$O/spikive-v33" M="$D/spikive-01-direct/diagnostic"
mkdir -p "$M"/work/{cache,mpl,cuda,extensions} logs
export LD_LIBRARY_PATH="$D/gsn-v24/work/lib/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}" CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export NUMEXPR_NUM_THREADS=1 TMPDIR="$M/work" XDG_CACHE_HOME="$M/work/cache" MPLCONFIGDIR="$M/work/mpl" CUDA_CACHE_PATH="$M/work/cuda" TORCH_HOME="$M/work/cache/torch" TORCH_EXTENSIONS_DIR="$M/work/extensions"
export B="$O/spikive-0/judge" R="$D/spikive-0/judge"
