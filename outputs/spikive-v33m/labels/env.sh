export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"
export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"
export PYTHON="${PYTHON:-python3}"
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export M="$PWD" O="$(dirname "$(dirname "$M")")" T="$O/spikive-v33" D=$SPIKIVE_DATA
export L="$D/spikive-v33m/labels" PY="$PYTHON"
export PYTHONPATH="$O/gsn-interactive/code/frozen:$SPIKIVE_PROJECT"
export LD_LIBRARY_PATH="$D/gsn-v24/work/lib/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export GSN7_SAM_HOME="$HOME/.cache/GaussianNeurons/sam" GSN7_SAM2_SIZE=large CUDA_VISIBLE_DEVICES=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$L" XDG_CACHE_HOME="$L/cache" MPLCONFIGDIR="$L/mpl" CUDA_CACHE_PATH="$L/cuda" TORCH_HOME="$L/cache/torch"
mkdir -p "$L"/{cache,mpl,cuda}
