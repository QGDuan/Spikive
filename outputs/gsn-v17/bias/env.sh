export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"
export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"
export PYTHON="${PYTHON:-python3}"
# B-specific sandbox. Stage and all evaluation artifacts are RAM-backed.
export BIAS17="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export RAM17=/dev/shm/gsn17
export R="$RAM17/root" B17="$RAM17/bias" PY="$PYTHON"
export PYTHONPATH="$BIAS17/../../gsn-v16/code" LD_LIBRARY_PATH="$BIAS17/../../../work/nvlib/lib/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$B17/tmp"
mkdir -p "$B17/tmp"
cd "$BIAS17"
