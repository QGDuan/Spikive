# Source from any working directory. Keep the V9 decoder scratch area isolated.
export H="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$H/../gsn-split/code/env8.sh"
export S=/dev/shm/gsn9/general
mkdir -p "$H"/{code,logs,metrics,models/general9,general9/ids,general9/masks} "$S"/{tmp,scratch,score,cuda,mpl,probes,features}
export PYTHONPATH=$H/code:$PYTHONPATH GSN7_TMP=$S GSN6_TMP=$S GSN5_TMP=$S/scratch CUDA_CACHE_PATH=$S/cuda TMPDIR=$S/tmp MPLCONFIGDIR=$S/mpl MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$H"
