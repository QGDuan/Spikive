#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for t in sam1 sam2 dinov3 radio; do
    "$PY" -u restore_old.py "$t" |tee "logs/old_$t.log"
done
"$PY" -u old_views.py |tee logs/old.log
