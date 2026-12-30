#!/bin/bash
export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"
export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"
export PYTHON="${PYTHON:-python3}"
set -euo pipefail
cd "$(dirname "$0")/.."
H="$PWD";SRC="$(realpath ../gsn-v33)"
D=$SPIKIVE_DATA/gsn-v34
until [[ -f "$D/surface/scan63/done.json" ]]; do sleep 6; done
extra=(Horse Catepillar kitchen bicycle Barn bonsai Train Playground room stump)
bash "$SRC/code/gpu.sh" "$H/code/train.py" "${extra[@]}" >work/train2.log 2>&1
