export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"
export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"
export PYTHON="${PYTHON:-python3}"
# Eval-only environment. Keep temp files isolated from model development.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
base="$(cd ../.. && pwd)"
export fresh14=/dev/shm/gsn14/fresh TMPDIR=/dev/shm/gsn14/fresh
export GSN10_LINEAR=0 GSN7_TMP=/dev/shm/gsn10/general GSN6_TMP="$TMPDIR" GSN5_TMP="$TMPDIR/scratch"
export MPLCONFIGDIR="$TMPDIR/mpl" CUDA_CACHE_PATH="$TMPDIR/cuda" XDG_CACHE_HOME="$TMPDIR/xdg"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$base/../work/nvlib/lib/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export py="$PYTHON"
export PYTHONPATH="$PWD/code"
for source in gsn-v12 gsn-v11 gsn-v10 gsn-v9 gsn-split gsn-features gsn-joint gsn-online gsn-adaptive gsn-rbf-pulse gsn-synapse gsn-lab gsn-interactive;do
 export PYTHONPATH="$PYTHONPATH:$base/$source/code"
done
export PYTHONPATH="$PYTHONPATH:$base/gsn-interactive/code/frozen:$SPIKIVE_PROJECT"
mkdir -p "$TMPDIR"/{scratch,mpl,cuda,xdg}
