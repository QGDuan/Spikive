#!/bin/bash
export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"
export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"
export PYTHON="${PYTHON:-python3}"
set -eo pipefail
cd "$(dirname "$0")/.."
P=${PY:-$PYTHON}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd ref24; bash code/compile.sh
"$P" -B code/gates.py
"$P" -B code/pool.py
"$P" -B code/fit.py
