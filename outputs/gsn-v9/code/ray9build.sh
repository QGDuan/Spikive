#!/usr/bin/env bash
# Repackage the fixed archives. The shared scene does not depend on the published site.
set -eo pipefail
V="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$V/../gsn-split/code/env8.sh"
cd "$V"
export TMPDIR=/dev/shm/gsn9/ray/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR" ray metrics logs
"$py" code/ray9display.py
"$py" code/ray9vec.py
"$py" code/ray9bundle.py
"$py" code/ray9install.py
"$py" code/ray9worker.py
node --check ray/play9.js
node --check ray/decode9.js
"$py" code/ray9stats.py
if [[ "${1-}" == benchmark ]]; then
  "$py" code/ray9bench.py --init
  node code/ray9bench.cjs
  "$py" code/ray9bench.py
fi
