#!/bin/bash
export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"
export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"
export PYTHON="${PYTHON:-python3}"
set -euo pipefail
cd "$(dirname "$0")/.."
H="$PWD";N=$(realpath ../gsn-v33)
for s in kitchen bicycle Barn bonsai Train Playground room stump; do
 if ! [[ -e $SPIKIVE_DATA/gsn-v34/surface/$s/done.json ]]; then
  bash "$N/code/gpu.sh" "$H/code/train.py" "$s" >>work/resume.log 2>&1
 fi
done
