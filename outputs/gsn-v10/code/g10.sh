# Invoke from outputs/gsn-v10, isolate scratch from all other jobs.
export H="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$H/../gsn-split/code/env8.sh"
export S=/dev/shm/gsn10/general
mkdir -p "$H"/{code,models/general10,metrics,logs,general10/ids,general10/masks} "$S"/{tmp,scratch,score,cuda,mpl,probes,features}
export PYTHONPATH=$H/code:$H/../gsn-v9/code:$PYTHONPATH GSN7_TMP=$S GSN6_TMP=$S GSN5_TMP=$S/scratch CUDA_CACHE_PATH=$S/cuda TMPDIR=$S/tmp MPLCONFIGDIR=$S/mpl MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$H"
