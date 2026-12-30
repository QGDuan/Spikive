#!/bin/bash
set -eo pipefail
dir="$(cd "$(dirname "$0")" && pwd)"
source "$dir/../rgb/env.sh"
export PYTHONPATH="$Z/activation:$PYTHONPATH" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$dir"
"$PY" -Bu "$1"
