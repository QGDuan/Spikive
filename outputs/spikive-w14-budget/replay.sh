#!/bin/bash
export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"
export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"
export PYTHON="${PYTHON:-python3}"
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs play/bits
pids=()
for ((i=0;i<10;i++)); do
 node --expose-gc replay.cjs "$i" 10 >logs/replay$i.log 2>&1 & pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
