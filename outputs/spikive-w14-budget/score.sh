#!/bin/bash
export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"
export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"
export PYTHON="${PYTHON:-python3}"
set -euo pipefail
cd "$(dirname "$0")"
export D="${SPIKIVE_DATA:-$SPIKIVE_DATA}" O="$(cd .. && pwd)"
export TORCH_EXTENSIONS_DIR="$D/spikive-w14-budget/work/extensions"
mkdir -p "$TORCH_EXTENSIONS_DIR"
exec ./run.sh project.py play
