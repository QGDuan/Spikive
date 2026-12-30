#!/bin/bash
export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"
export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"
export PYTHON="${PYTHON:-python3}"
set -eo pipefail
export Q="$(cd "$(dirname "${BASH_SOURCE[0]}")/.."&&pwd)" G="$SPIKIVE_PROJECT"
export O="$(dirname "$Q")" K=$SPIKIVE_DATA/gsn-v35/${GSN35_FAMILY:-fit}
export py="$PYTHON" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="$SPIKIVE_DATA/gsn-v24/work/lib/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export R12="$K" SELF12_ROOT="$K/heat" SELF12_PHYSICAL="$K/eval" GSN7_TMP="$K/input" GSN6_TMP="$K/eval" GSN5_TMP="$K/eval/scratch" P11_TMP="$K/eval" GSN_PROJECT="$G" TMPDIR="$K/tmp"
export GSN7_SAM_HOME="$HOME/.cache/GaussianNeurons/sam" GSN7_SAM2_SIZE=large
export PYTHONPATH="$Q/code"
for src in gsn-v12 gsn-v11 gsn-v10 gsn-v9 gsn-split gsn-features gsn-joint gsn-online gsn-adaptive gsn-rbf-pulse gsn-synapse gsn-lab gsn-interactive;do export PYTHONPATH="$PYTHONPATH:$O/$src/code"; done
export PYTHONPATH="$PYTHONPATH:$O/gsn-interactive/code/frozen:$G"
unset MULTI12 SELF12_PURE_ONLY
cd "$Q"
