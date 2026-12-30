export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"
export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"
export PYTHON="${PYTHON:-python3}"
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export O="$(dirname "$(dirname "$PWD")")" D=$SPIKIVE_DATA
export PY="$PYTHON" PYTHONPATH="$O/gsn-interactive/code/frozen:$SPIKIVE_PROJECT"
export LD_LIBRARY_PATH="$D/gsn-v24/work/lib/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export GSN7_SAM_HOME="$HOME/.cache/GaussianNeurons/sam" GSN7_SAM2_SIZE=large CUDA_VISIBLE_DEVICES=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$D/spikive-0/training/work"
export XDG_CACHE_HOME="$TMPDIR/cache" MPLCONFIGDIR="$TMPDIR/mpl" CUDA_CACHE_PATH="$TMPDIR/cuda" TORCH_HOME="$TMPDIR/cache/torch"
mkdir -p "$TMPDIR"/{cache,mpl,cuda}
