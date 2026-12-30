#!/bin/bash
export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"
export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"
export PYTHON="${PYTHON:-python3}"
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-$PYTHON}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ -f SHA256SUMS ]]; then sha256sum --quiet -c SHA256SUMS; fi
"$PY" -Bu verify.py
"$PY" -Bu static_prepare.py
"$PY" -Bu summarize.py
"$PY" -Bu summarize.py --static
node test.cjs
"$PY" -Bu cli_check.py
