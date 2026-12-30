#!/bin/bash
set -eu
source "$(dirname "$0")/env8.sh";cd "$h"
export MPLCONFIGDIR="$v/mpl" CUDA_CACHE_PATH="$v/cuda"
mkdir -p render/multiview
"$py" -u code/multi8.py horse room lounge scan24 >logs/multiview_a.log 2>&1 &
"$py" -u code/multi8.py garden scan97 truck bonsai >logs/multiview_b.log 2>&1 &
wait
