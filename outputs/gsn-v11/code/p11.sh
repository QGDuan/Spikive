# Source from bash in the original workstation's experiment workspace.
export P11="$(cd "$(dirname "${BASH_SOURCE[0]}")/.."&&pwd)"
source "$P11/../gsn-split/code/env8.sh"
export P11_TMP=/dev/shm/gsn11/pulse
export GSN7_TMP=/dev/shm/gsn10/general GSN6_TMP=$P11_TMP GSN5_TMP=$P11_TMP/scratch
export PYTHONPATH=$P11/code:$P11/../gsn-v10/code:$P11/../gsn-v9/code:$PYTHONPATH
export TMPDIR=$P11_TMP/tmp CUDA_CACHE_PATH=$P11_TMP/cuda MPLCONFIGDIR=$P11_TMP/mpl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$P11_TMP"/{tmp,cuda,mpl,ids,scratch,raw,masks} "$P11"/metrics
cd "$P11"
