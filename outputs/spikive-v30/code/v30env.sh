#!/bin/bash
export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"
export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"
export PYTHON="${PYTHON:-python3}"
set -eo pipefail
v=$(cd "$(dirname "${BASH_SOURCE[0]}")/.."&&pwd)
source "$v/../gsn-v35/code/env.sh"
export V="$v" B="$Q" K="$SPIKIVE_DATA/spikive-v30/masked"
export R12="$K" SELF12_ROOT="$K/heat" SELF12_PHYSICAL="$K/eval" GSN7_TMP="$K/input" GSN6_TMP="$K/eval" GSN5_TMP="$K/eval/scratch" P11_TMP="$K/eval" TMPDIR="$V/work"
export PYTHONPATH="$V/code:$PYTHONPATH" CUDA_VISIBLE_DEVICES=0 CUDA_CACHE_PATH="$V/work/cuda" MPLCONFIGDIR="$V/work/mpl" XDG_CACHE_HOME="$V/work/cache"
cd "$V"

