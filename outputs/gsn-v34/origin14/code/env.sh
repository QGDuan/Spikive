#!/bin/bash
export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"
export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"
export PYTHON="${PYTHON:-python3}"
set -eo pipefail
export R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export H="$(dirname "$R")"; export O="$(dirname "$H")" K="${W14_WORK:-$SPIKIVE_DATA/gsn-v34/origin14}" G="$SPIKIVE_PROJECT"
export W="$O/gsn-v14" W12="$O/gsn-v12" W13="$O/gsn-v13" P="$(dirname "$O")" py="$PYTHON"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export LD_LIBRARY_PATH="$SPIKIVE_DATA/gsn-v24/work/lib/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export GSN7_SAM_HOME="$HOME/.cache/GaussianNeurons/sam" GSN7_SAM2_SIZE=large GSN_PROJECT="$G"
export R12="$K" SELF12_PHYSICAL="$K/eval" SELF12_ROOT="$K/heat" P11_TMP="$K/eval" GSN6_TMP="$K/eval" GSN5_TMP="$K/eval/scratch" GSN7_TMP="$K/eval/general" TMPDIR="$K/tmp" MPLCONFIGDIR="$K/tmp/mpl" CUDA_CACHE_PATH="$K/tmp/cuda"
export PYTHONPATH="$R/code"
for source in gsn-v12 gsn-v11 gsn-v10 gsn-v9 gsn-split gsn-features gsn-joint gsn-online gsn-adaptive gsn-rbf-pulse gsn-synapse gsn-lab gsn-interactive;do export PYTHONPATH="$PYTHONPATH:$O/$source/code"; done
export PYTHONPATH="$PYTHONPATH:$O/gsn-interactive/code/frozen:$G"
mkdir -p "$K"/{learn,heat,tmp/{mpl,cuda},eval/{general,rays,scratch,features},models/{time12,end14}} "$R"/{logs,proof,models}
unset MULTI12
cd "$K"
