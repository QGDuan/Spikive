#!/bin/bash
export J=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$J/../gsn-v20/eval/env.sh"
export PYTHONPATH="$E20:$PYTHONPATH" L=/dev/shm/gsn22
export TMPDIR="$L/tmp" MPLCONFIGDIR="$L/mpl" XDG_CACHE_HOME="$L/cache" CUDA_CACHE_PATH="$L/cuda"
mkdir -p "$L"/{tmp,cache,mpl,cuda,legacy/out} "$J"/dev
cd "$J"
